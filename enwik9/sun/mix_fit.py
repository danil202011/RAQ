"""Train a bitwise calibration gate through the conditional stock mixer."""
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from .adaptive import paths, offsets, qfile, root, c, replay

count = 524288*8
batch = 32768
grid = (0.,.025,.05,.075,.1,.125,.15,.175,.2,.25,.3,.4,.5,.75,1.)


def source(n):
    rows,_,base = paths(n)
    ev = np.memmap(rows/f'{c.start}.bin','<u4','r',shape=(c.size*8,3))
    q = np.memmap(base/qfile,'<f4','r',shape=(c.size*8,))
    recent = np.memmap(root/str(n)/'recent/rows','<f4','r',shape=(c.size*8,3))
    return ev,q,recent


def signals(src,i,k):
    ev,q,r=src
    region=slice(i,i+k)
    native=ev[region,1].astype(np.float64)/2**32
    # Keep logits finite even at the edge of float32 resolution.
    a=torch.tensor(np.log(native/(1-native)),device='cuda',dtype=torch.float32)
    b=torch.tensor(q[region],device='cuda').double().clamp(1e-9,1-1e-9).logit().float()
    rec=torch.tensor(r[region],device='cuda')
    depth=torch.arange(k,device='cuda')%8
    return torch.stack((a,b,rec[:,0].logit(),rec[:,1].log1p(),rec[:,2],depth),1)


class Gate(nn.Module):
    def __init__(self,adaptive):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,128),nn.SiLU(),nn.Linear(128,128),
                               nn.SiLU(),nn.Linear(128,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.adaptive=adaptive

    def forward(self,x):
        a,b,r,n,k,d=x.unbind(1)
        if not self.adaptive:
            r,n,k = r*0,n*0,k*0
        # Inputs are available before this bit, including observed prefix depth.
        f=torch.stack((a/5,b/5,r/4,n/4,k/7,d/7,a.abs()/5,b.abs()/5,
                       (a-b)/5,a.sign()*b.sign(),r.sign()*b.sign(),r.abs()/4,
                       (a-r).abs()/5,(b-r).abs()/5,(k>=5).float(),(n>0).float()),1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            delta=self.net(f).flatten().float()
        return (b+5*torch.tanh(delta/5)).clamp(-16,16)


def mixed(a,b,state,weights):
    # Recompute every expert's probability. Histories are fixed during optimization.
    diff=b-a
    static=(a[:,None]+diff[:,None]*weights).sigmoid()
    corr=(state[:,16]+state[:,17]*(diff/4).clamp(-2,2)).clamp(-1.5,1.5)
    online=(a+.1*diff+corr).sigmoid()
    return (static*state[:,:15]).sum(1)+online*state[:,15]


def fit():
    torch.manual_seed(42)
    src=source(100)
    x=torch.cat([signals(src,i,batch) for i in range(0,count,batch)])
    y=torch.tensor((src[0][:count,2]>>8)&1,dtype=torch.float32,device='cuda')
    states=torch.from_file(str(root/'states'),size=count*19,dtype=torch.float32).view(count,19).cuda()
    weights=torch.tensor(grid,device='cuda')
    error=max((mixed(a[:,0],a[:,1],s,weights)-s[:,18]).abs().max().item()
              for a,s in zip(x.split(262144),states.split(262144)))
    print('max stock probability error',error,flush=True)
    if error>2e-6:
        raise ValueError('state mismatch')
    models=[Gate(flag).cuda() for flag in (False,True)]
    models[1].load_state_dict(models[0].state_dict())
    params=list(nn.ModuleList(models).parameters())
    opt=torch.optim.AdamW(params,lr=.002,fused=True,capturable=True)
    def step():
        idx=torch.randint(count,(batch,),device='cuda')
        inputs,history,target=x[idx],states[idx],y[idx]
        opt.zero_grad(set_to_none=True)
        losses=[]
        for model in models:
            prob=mixed(inputs[:,0],model(inputs),history,weights)
            losses.append(-torch.where(target.bool(),prob,1-prob).clamp_min(1e-9).log2().mean())
        sum(losses).backward()
        opt.step()
        return torch.stack(losses).detach()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        losses=step()
    start=time.time()
    for i in range(1990):
        graph.replay()
        if (i+11)%500==0:
            print(i+11,losses.tolist(),flush=True)
    torch.cuda.synchronize()
    print('GPU replay seconds',time.time()-start,'start',start,flush=True)
    for name,m in zip(('calibrated','adaptive'),models):
        torch.save(m.state_dict(),root/f'{name}.pt')


@torch.no_grad()
def emit():
    models={}
    for name in ('calibrated','adaptive'):
        m=Gate(name=='adaptive').cuda().eval()
        m.load_state_dict(torch.load(root/f'{name}.pt',weights_only=True))
        models[name]=m
    for n in offsets:
        src=source(n)
        outputs={}
        for name in models:
            path=root/str(n)/name
            path.mkdir(exist_ok=True)
            outputs[name]=np.memmap(path/qfile,'<f4','w+',shape=(c.size*8,))
        for i in range(0,c.size*8,4*batch):
            x=signals(src,i,4*batch)
            for name,m in models.items():
                outputs[name][i:i+len(x)]=m(x).sigmoid().cpu().numpy()
        for o in outputs.values():
            o.flush()
        print('emitted',n,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='train':
        fit()
        emit()
    else:
        for n in offsets:
            replay(n,sys.argv[1])
