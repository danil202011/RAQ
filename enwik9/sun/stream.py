"""Small trace-free neural round trip with embedded dictionary and weights."""
import io
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from .adaptive import c, shared, root, joint
from .mix_fit import Gate

header = struct.Struct('<III')
msg = struct.Struct('<4I')


def models(book, rebuild):
    table,codes = shared.decode(io.BytesIO(book.read('prefix.bin')))
    bank = shared.w.World(c.start,stored=(table,codes,None if rebuild else joint))
    nets = [shared.Shared(bank).cuda().eval() for _ in range(2)]
    gate = Gate(True).cuda().eval()
    for model,name in zip(nets+[gate],('1.pt','2.pt','adaptive.pt')):
        model.load_state_dict(torch.load(io.BytesIO(book.read(name)),map_location='cuda',weights_only=True))
    return nets,gate,table.argsort().astype(np.uint8)


@torch.inference_mode()
def code(book,source,n,decode):
    nets,gate,addresses = models(book,decode)
    data = bytearray()
    contexts = {}
    history = b''
    # No test bytes in the search input. Start with a fixed space symbol.
    x = torch.full((1,2048),32,dtype=torch.long,device='cuda')
    with subprocess.Popen([root/'stream','d' if decode else 'c',str(n),str(len(source))],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write(source)
        proc.stdin.flush()
        for i in range(n):
            pos = i%1024 + (1024 if i>=1024 else 0)
            if i and i%1024==0:
                x.fill_(32)
                x[0,:1025]=torch.tensor(list((b' '+data)[-1025:]),device='cuda')
            elif i:
                x[0,pos]=data[-1]
            # Compute only the current lookup. All future positions are padding.
            logits=[]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for net in nets:
                    score=net.net(x)[:,pos].float()+net.bias
                    bits,vals,adj=net.world.retrieve(x,net.geometry(),torch.tensor([pos],device='cuda'))
                    rank=score.gather(1,bits[:,0])+adj[:,0]
                    weights=torch.cat((rank,score[:,57:]),1).softmax(1)
                    p=weights[:,64:65]*net.world.global_prob+weights[:,65:]*net.world.conditional[x[:,pos]]
                    p.scatter_add_(1,vals[:,0],weights[:,:64])
                    logits.append(p.flatten().double().clamp_min(1e-30).log())
            freq=(((logits[0]+logits[1])*.5).softmax(0)*2**24).floor().long()+1
            cdf=np.r_[0,freq.cpu().numpy().cumsum()]
            recent=contexts.get(history[-2:],[])
            best=0
            choices=[]
            for key,byte in recent:
                length=2
                while length<min(7,len(history),len(key)) and history[-1-length]==key[-1-length]:
                    length+=1
                if length>best:
                    best=length
                    choices=[]
                if length==best:
                    choices.append(byte)
            for d in range(8):
                query=proc.stdout.read(msg.size)
                if len(query)!=msg.size:
                    raise ValueError(f"codec stopped at byte {i}, depth {d}")
                native,index,prefix,depth=msg.unpack(query)
                if (index,depth)!=(i,d):
                    raise ValueError('query mismatch')
                width=256>>d
                low=prefix*width-256
                hi=low+width
                mid=hi-width//2
                q=(cdf[hi]-cdf[mid])/(cdf[hi]-cdf[low])
                support=sum(low<=b<hi for b in choices)
                prob=(.5+sum(mid<=b<hi for b in choices))/(support+1)
                v=[np.log(native/(2**32-native)),np.log(q/(1-q)),np.log(prob/(1-prob)),
                   np.log1p(support),best,d]
                result=gate(torch.tensor([v],dtype=torch.float32,device='cuda')).sigmoid().item()
                proc.stdin.write(struct.pack('<f',result))
                proc.stdin.flush()
            _,_,b,kind=msg.unpack(proc.stdout.read(msg.size))
            if kind!=8:
                raise ValueError('symbol missing')
            if len(history)>=2:
                key=history[-2:]
                contexts[key]=[(history,b)]+contexts.get(key,[])[:63]
            history=(history+bytes([addresses[b]]))[-7:]
            data.append(b)
        result=proc.stdout.read()
        if proc.wait()!=0:
            raise ValueError('native codec failed')
        return result


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    action,path,target=sys.argv[1:]
    if action=='pack':
        raw=Path(path).read_bytes()
        with ZipFile(target,'w') as book:
            for name in ('prefix.bin','1.pt','2.pt'):
                book.write(joint/name,name)
            book.write(root/'adaptive.pt','adaptive.pt')
        with ZipFile(target) as book:
            wire=code(book,raw,len(raw),False)
        with ZipFile(target,'a') as book:
            book.writestr('body',header.pack(len(raw),len(wire),zlib.crc32(raw))+wire)
        print('input',len(raw),'wire',len(wire),'package',Path(target).stat().st_size)
    elif action=='restore':
        with ZipFile(path) as book:
            body=book.read('body')
            n,length,crc=header.unpack_from(body)
            if len(body)!=length+header.size:
                raise ValueError('bad length')
            raw=code(book,body[header.size:],n,True)
            if len(raw)!=n or zlib.crc32(raw)!=crc:
                raise ValueError('bad reconstruction')
            Path(target).write_bytes(raw)
    else:
        raise ValueError(action)


if __name__=='__main__':
    main()
