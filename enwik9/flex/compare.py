"""Replay cmix-max-flex-1.2 native events, preserving forced bits and live intervals."""
import argparse
import os
import io
from zipfile import ZipFile
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
from enwik9.sun import shared
from enwik9.sun.mix_fit import Gate


root = Path('.experiments/flex')
run = root / os.environ.get('RAQ_FLEX_RUN', 'run')
out = root/'comparison'
chunk = 65536
total = 501032958
payload = 209331+3253057
ref_hash = 'e0bd319afbe7ce2203ae4ae88542a4c8bea9cf16bcdb0dbb9660d92aa61cb85f'
statefile = out/'checkpoint.json'


class Forecast:
    def __init__(self):
        with ZipFile(root/'transfer.zip') as f:
            params = {name: f.read(name) for name in f.namelist()}
        self.inverse = np.frombuffer(params['inverse'],np.uint8)
        self.code = self.inverse.argsort().astype(np.uint8)
        self.nets = []
        self.anchor = -1
        for seed in (1,2):
            model = shared.Shared(None).cuda().eval()
            model.load_state_dict(torch.load(io.BytesIO(params[f'{seed}.pt']),map_location='cuda',weights_only=True))
            self.nets.append(model)
        self.gate = Gate(True).cuda().eval()
        self.gate.load_state_dict(torch.load(io.BytesIO(params['adaptive.pt']),
                                             map_location='cuda',weights_only=True))

    def memory(self, data, pos):
        # Causal index. Grow geometrically, then refresh every 4 MiB.
        anchor = min(1 << (pos.bit_length()-1),pos) if pos < 4194304 else pos//4194304*4194304
        if anchor != self.anchor:
            codes=self.code[data[max(0,anchor-8388608):anchor]]
            bank=shared.w.World(len(codes),stored=(self.inverse,codes,None))
            for net in self.nets:
                net.world=bank
            self.anchor=anchor

    @torch.inference_mode()
    def prepare(self,data,start,n):
        recent=subprocess.check_output(['.experiments/adaptive/recent'],
            input=self.code.tobytes()+data[max(0,start-chunk):start+n].tobytes())
        hist=np.frombuffer(recent,np.float32).reshape(-1,8,3)[-n:]
        search=torch.empty((n,8),device="cuda",dtype=torch.float32)
        # Warm up on the first 4096 transformed bytes with unmodified Flex.
        for i in range(0,n,4096):
            pos=start+i
            cnt=min(4096,n-i)
            if pos==0:
                continue
            self.memory(data,pos)
            x=torch.tensor(data[pos-1024:pos+cnt],device='cuda',dtype=torch.long)
            x=torch.nn.functional.pad(x,(0,4096-cnt)).unfold(0,2048,1024)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=[m(x)[:,1023:2047].reshape(-1,256)[:cnt] for m in self.nets]
            freq=(((logits[0].double()+logits[1].double())*.5).softmax(-1)*2**24).floor().long()+1
            cdf=torch.nn.functional.pad(freq.cumsum(1),(1,0))
            y=torch.tensor(data[pos:pos+cnt],device='cuda',dtype=torch.long)[:,None]
            depth=torch.arange(8,device='cuda')
            width=256>>depth
            left=y//width*width
            hi=cdf.gather(1,left+width)
            q=(hi-cdf.gather(1,left+width//2)).double()/(hi-cdf.gather(1,left))
            search[i:i+cnt]=q.logit().float()
        return search,torch.tensor(hist,device="cuda")

    @torch.inference_mode()
    def finish(self,prepared,start,p):
        search,hist=prepared
        n=len(p)
        outq=np.empty((n,8),np.float32)
        depth=torch.arange(8,device='cuda')
        for i in range(0,n,4096):
            cnt=min(4096,n-i)
            if start+i==0:
                outq[i:i+cnt]=p[i:i+cnt].astype(np.float64)/2**32
                continue
            a=torch.tensor(p[i:i+cnt].astype(np.int64),device='cuda').double()/2**32
            r=hist[i:i+cnt]
            features=torch.stack((a.clamp(1e-10,1-1e-10).logit().float(),search[i:i+cnt],
                                  r[:,:,0].logit(),r[:,:,1].log1p(),r[:,:,2],
                                  depth.expand(cnt,8).float()),-1)
            outq[i:i+cnt]=self.gate(features.flatten(0,1)).sigmoid().reshape(cnt,8).cpu().numpy()
        return outq

    def __call__(self,data,start,n,p):
        return self.finish(self.prepare(data,start,n),start,p)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--until',type=int,default=total)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True)
    lib=ct.CDLL(str(root/'replay.so'))
    lib.run.argtypes=[ct.c_void_p,ct.c_uint32]+[ct.c_void_p]*6+[ct.c_bool]
    fingerprint=hashlib.sha256((root/'transfer.zip').read_bytes()).hexdigest()
    state=ct.create_string_buffer(lib.state_size())
    lib.init(state)
    info=dict(pos=0,stock=0,trial=0,bits=0)
    if statefile.exists():
        info=json.loads(statefile.read_text())
        if info.pop('transfer')!=fingerprint:
            raise ValueError('incompatible model')
        state.raw=bytes.fromhex(info.pop('state'))
    archive=(root/'archive9').read_bytes()
    if hashlib.sha256(archive).hexdigest()!=ref_hash:
        raise ValueError('release digest')
    header=archive[payload:payload+5]
    if int.from_bytes(header,'big')!=total+2**39:
        raise ValueError('reference header')
    data=np.memmap(run/'stock.cmix.temp',np.uint8,'r')
    if len(data)!=total:
        raise ValueError(f'wrong transformed length {len(data)}')
    forecast=Forecast()
    while info['pos']<min(total,args.until):
        start=info['pos']
        n=min(chunk,total-start)
        trace=run/f'trace-{start:09d}.bin'
        if not trace.exists():
            break
        p=np.fromfile(trace,np.uint32).reshape(n,8)
        q=forecast(data,start,n,p)
        buf=[np.empty(n*32+4,np.uint8) for _ in range(2)]
        sizes=np.empty(3,np.uint32)
        last=start+n==total
        status=lib.run(state,n,data[start:].ctypes.data,p.ctypes.data,q.ctypes.data,
                       buf[0].ctypes.data,buf[1].ctypes.data,sizes.ctypes.data,last)
        if status:
            raise RuntimeError(f'inversion error {status}')
        a,b,count=map(int,sizes)
        offset=payload+5+info['stock']
        if buf[0][:a].tobytes()!=archive[offset:offset+a]:
            raise ValueError(f'published archive mismatch at {start}')
        if last and offset+a!=len(archive)-8:
            raise ValueError('termination length')
        file=out/f'{start:09d}.wire'
        file.write_bytes(buf[1][:b].tobytes())
        info=dict(pos=start+n,stock=info['stock']+a,trial=info['trial']+b,bits=info['bits']+count)
        row=dict(**info,delta=info['trial']-info['stock'])
        print(json.dumps(row),flush=True)
        with (out/'results.jsonl').open('a') as f:
            print(json.dumps(row),file=f)
        tmp=statefile.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(**info,state=state.raw.hex(),transfer=fingerprint)))
        tmp.replace(statefile)


if __name__=='__main__':
    main()
