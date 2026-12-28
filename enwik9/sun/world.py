"""Corpus-backed predictive memory. The transformer can only score retrievals."""
import os
import sys
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import cut100 as c
from .convergence import validate
from raq2.codebooks import get_lloyd_max

dest = c.work/'curve/world'
mode_name = os.getenv('WORLD_MODE', 'original')
learned = mode_name == 'geometry'
output = dest if mode_name == 'original' else dest/mode_name
fit_end = 80_000_000
# Most recent byte is the most significant group in a 56-bit address.
powers = 256**np.arange(6, -1, -1, dtype=np.int64)


def configure(raw):
    # Recursively bisect continuation profiles on their principal direction.
    # A balanced threshold keeps all 256 byte identities distinguishable.
    counts = np.zeros(65536, np.int64)
    for i in range(1, len(raw), 1<<20):
        y = raw[i:i+(1<<20)]
        counts += np.bincount(raw[i-1:i-1+len(y)].astype(np.int32)*256+y, minlength=65536)
    profiles = torch.tensor(counts.reshape(256,256), dtype=torch.double)+.5
    profiles = (profiles/profiles.sum(1,keepdim=True)).sqrt()
    centers, _, _ = get_lloyd_max(1, 'gaussian')
    nodes = []
    def split(ids):
        if len(ids) == 1:
            return ids
        h = profiles[ids]
        v = torch.linalg.svd(h-h.mean(0), full_matrices=False).Vh[0]
        u = h @ v
        ordered = u.argsort(stable=True)
        mid = len(ids)//2
        cut = u[ordered[mid-1:mid+1]].mean()
        # Stable rank is the tie break if two continuation profiles coincide.
        quantized = centers[(u > cut).long()]
        order = quantized.argsort(stable=True) if (u > cut).sum() == mid else ordered
        nodes.append(torch.cat([v, cut.view(1)]))
        return torch.cat([split(ids[order[:mid]]),split(ids[order[mid:]])])
    inverse = split(torch.arange(256))
    torch.save(dict(planes=torch.stack(nodes), inverse=inverse),dest/'planes.pt')
    return inverse.argsort().numpy().astype(np.uint8)


def prepare():
    if c.digest(c.corpus) != 'c35d3073eeba70f22a2e08a50202b53eb95466e3e9f1f2702f6f9b3f96fd8718':
        raise ValueError('wrong transformed corpus')
    raw = np.fromfile(c.corpus, np.uint8, count=c.start)
    code = configure(raw[:fit_end])
    encoded = code[raw]
    assert np.array_equal(code.argsort().astype(np.uint8)[encoded], raw)
    encoded.tofile(dest/'addresses.u8')
    for n in (fit_end, c.start):
        # Keep the byte sequence in address order of arrival. Sort only pointers.
        keys = np.zeros(n-7, np.int64)
        for j in range(7):
            keys <<= 8
            keys |= encoded[6-j:n-1-j]
        pos = np.argsort(keys, kind='stable').astype(np.int32)+7
        pos.tofile(dest/f'{n}.idx')
        print(n, 'indexed', len(pos), flush=True)


class World:
    def __init__(self,n,stored=None):
        source = dest
        if stored is not None:
            table, codes, source = stored
            inverse = torch.tensor(table,dtype=torch.long,device='cuda')
            memory = torch.tensor(codes,device='cuda')
            self.values = inverse[memory.long()].byte()
        else:
            inverse = torch.load(dest/'planes.pt', weights_only=True)['inverse'].cuda()
        self.code = inverse.argsort()
        if stored is None and learned:
            from .plane_store import restore, path
            self.values = torch.from_numpy(restore(path)[:n]).cuda()
            memory = self.code[self.values.long()].byte()
        elif stored is None:
            memory = torch.from_file(str(dest/'addresses.u8'), size=n, dtype=torch.uint8).cuda()
            self.values = inverse[memory.long()].byte()
        if source is None:
            # Rebuild stable suffix pointers solely from the embedded address stream.
            keys = np.zeros(n-7,np.int64)
            for j in range(7):
                keys <<= 8
                keys |= codes[6-j:n-1-j]
            self.pos = torch.from_numpy(np.argsort(keys,kind='stable').astype(np.int32)+7).cuda()
        else:
            self.pos = torch.from_file(str(source/f'{n}.idx'), size=n-7, dtype=torch.int32).cuda()
        self.keys = torch.zeros(n-7, dtype=torch.long, device='cuda')
        for i in range(0,n-7,1<<20):
            p = self.pos[i:i+(1<<20)]
            k = self.keys[i:i+len(p)]
            for j in range(1,8):
                k <<= 8
                k |= memory[p-j].long()
        self.offset = torch.arange(-32,32,device='cuda')
        self.powers = torch.tensor(powers,device='cuda')
        # Back off to the whole memory's one-byte and zero-byte histograms.
        counts = torch.zeros(65536,device='cuda',dtype=torch.long)
        for i in range(1,n,1<<20):
            y = self.values[i:i+(1<<20)]
            ix = self.values[i-1:i-1+len(y)].long()*256+y.long()
            counts.scatter_add_(0,ix,torch.ones_like(ix))
        counts = counts.view(256,256).float()+.5
        self.global_prob = counts.sum(0)/counts.sum()
        self.conditional = counts/counts.sum(1,keepdim=True)

    def retrieve(self,x,similarity=None,queries=None):
        contexts = F.pad(self.code[x],(6,0)).unfold(1,7,1)
        if queries is not None:
            contexts = contexts[:,queries]
        key = contexts.flip(-1)
        key = (key*self.powers).sum(-1)
        lo = torch.searchsorted(self.keys,key)
        hi = torch.searchsorted(self.keys,key,right=True)
        # Sample across frequent exact matches, otherwise include both neighbors.
        ix = (lo+hi)//2
        ix = ix[...,None]+self.offset
        spread = lo[...,None]+((self.offset+32)*(hi-lo)[...,None])//64
        ix = torch.where((hi-lo)[...,None]>64,spread,ix).clamp(0,len(self.keys)-1)
        delta = self.keys[ix]^key[...,None]
        # Count leading shared address bits, including partial byte matches.
        bits = 56-torch.frexp(delta.double())[1].long()
        adjustment = None
        if similarity is not None:
            # First unequal byte in the two seven-byte addresses.
            shift = 48 - 8*(bits//8).clamp(max=6)
            a = (key[...,None] >> shift) & 255
            b = (self.keys[ix] >> shift) & 255
            adjustment = similarity[a,b].masked_fill(bits == 56,0.)
        return bits, self.values[self.pos[ix]].long(), adjustment


class Search(nn.Module):
    def __init__(self,world):
        super().__init__()
        self.world = world
        self.net = c.network.GPT()
        # 57 similarity classes plus two backoff choices. No byte head.
        self.net.head = nn.Linear(128,59)
        self.register_buffer('bias', torch.cat([torch.arange(57)*.22,torch.tensor([5.,6.])]))
        self.fixed = False
        self.use_metric = learned
        if learned:
            with torch.random.fork_rng(devices=[0]):
                self.planes = nn.Linear(256,64,bias=False)
            self.gain = nn.Parameter(torch.tensor(1.))
            centers, edges, _ = get_lloyd_max(2, 'gaussian')
            self.register_buffer('centers',centers)
            self.register_buffer('edges',edges)

    def geometry(self):
        # Indexing is fixed. Train reranking from byte-continuation profiles.
        profiles = self.world.conditional[self.world.code.argsort()].sqrt()
        z = F.layer_norm(self.planes(profiles).float(),(64,))
        q = self.centers[torch.bucketize(z,self.edges)] + (z-z.detach())
        q = F.normalize(q,dim=-1)
        return self.gain * (q @ q.T).float()

    def forward(self,x,queries=None):
        sim = self.geometry() if self.use_metric else None
        scores = self.net(x).float()
        if self.fixed:
            scores = torch.zeros_like(scores)
        scores = scores+self.bias
        if queries is not None:
            scores = scores[:,queries]
            y = x[:,queries+1]
            bits,values,adj = self.world.retrieve(x,sim,queries)
            x = x[:,queries]
        else:
            bits,values,adj = self.world.retrieve(x,sim)
        s = scores.gather(-1,bits)
        if adj is not None:
            s = s + adj
        weights = torch.cat([s,scores[...,57:]],-1).softmax(-1)
        prior = self.world.conditional[x]
        unigram = self.world.global_prob
        if queries is not None:
            p = (weights[...,:64]*(values==y[...,None])).sum(-1)
            p += weights[...,64]*unigram[y]+weights[...,65]*prior.gather(-1,y[...,None]).squeeze(-1)
            return -p.clamp_min(1e-30).log().mean()
        probs = weights[...,64:65]*unigram + weights[...,65:]*prior
        probs.scatter_add_(-1,values,weights[...,:64])
        return probs.clamp_min(1e-30).log()


def fit(seed):
    torch.manual_seed(seed)
    world = World(fit_end)
    model = Search(world).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
    data = torch.from_file(str(c.corpus),size=c.start,dtype=torch.uint8).cuda()
    offset = torch.arange(2048,device='cuda')
    for step in range(4500 if mode_name != 'original' else 1500):
        batch = data[torch.randint(fit_end,c.start-2048,(2,1),device='cuda')+offset].long()
        t = torch.randint(6,2047,(256,),device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss = model(batch,t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if learned and step == 0:
            assert model.planes.weight.grad.norm().item()>0
        if (step+1)%500==0:
            print(step+1,loss.item(),flush=True)
    torch.save(model.state_dict(),output/f'{seed}.pt')


@torch.no_grad()
def evaluate():
    data = torch.from_file(str(c.corpus),size=110_200_000,dtype=torch.uint8).cuda()
    world = World(c.start)
    models = []
    for seed in (1,2):
        m = Search(world).cuda().eval()
        m.load_state_dict(torch.load(output/f'{seed}.pt',weights_only=True))
        x = data[c.start:c.start+4096].view(2,2048).long()
        altered = x.clone()
        altered[:,1024:] ^= 127
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a,b = m(x),m(altered)
            torch.testing.assert_close(a[:,:1024],b[:,:1024],atol=2e-6,rtol=0)
            t = torch.arange(6,2047,17,device='cuda')
            torch.testing.assert_close(m(x,t),F.cross_entropy(a[:,t].flatten(0,1),x[:,t+1].flatten()),atol=1e-5,rtol=1e-5)
        models.append(m)
    results = {}
    for mode in (('search','fixed') if mode_name == 'original' else (('search','no_metric') if learned else ('search',))):
        for m in models:
            m.fixed = mode=='fixed'
            m.use_metric = learned and mode != 'no_metric'
        path = output/mode
        path.mkdir(exist_ok=True)
        result = c.measure(models,data,path)
        result['validation_bpb'] = validate(models,data[110_000_000-1024:110_000_000+128*1024+1])
        results[mode]=result
        (output/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    torch.set_num_threads(4)
    output.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='test':
        evaluate()
    else:
        fit(int(sys.argv[1]))
