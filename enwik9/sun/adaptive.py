"""Progressive retrieval, then training against recorded stock mixer states."""
import json
import subprocess
import sys
import numpy as np
from . import cut100 as c
from . import shared

root = c.root/'adaptive'
joint = c.work/'curve/world/joint'
offsets = (100,132,148)
qfile = f'q-{c.start}.f32'


def paths(n):
    if n==100:
        return c.work,c.corpus,joint/'search'
    base = joint/'fresh132' if n==132 else root/str(n)
    return base,base/'corpus',base/'search'


def generate(n):
    import torch
    rows,stream,dest=paths(n)
    dest.mkdir(parents=True,exist_ok=True)
    with c.corpus.open('rb') as f:
        f.seek(n*1000000-2048)
        raw=bytearray(f.read(c.size+6144))
    with stream.open('wb') as f:
        f.seek(c.start-2048)
        f.write(raw)
    with (rows/f'{c.start}.bin').open('wb') as f:
        subprocess.run([c.work/'events'],input=raw[2048:2048+c.size],stdout=f,check=True)
    table,code=shared.decode(joint/'prefix.bin')
    bank=shared.w.World(c.start,stored=(table,code,joint))
    models=[]
    for seed in (1,2):
        m=shared.Shared(bank).cuda().eval()
        m.load_state_dict(torch.load(joint/f'{seed}.pt',weights_only=True))
        models.append(m)
    data=torch.from_file(str(stream),size=c.start+c.size+4096,dtype=torch.uint8).cuda()
    return c.measure(models,data,dest,rows,stream)


def replay(n,mode):
    rows,stream,_=paths(n)
    dest=root/str(n)/mode
    subprocess.run([c.work/'mix',rows,dest,stream,c.work/'release.so',str(c.start),
                    str(c.start+c.size),*map(str,c.INITIAL),'mixed',dest/'wire',dest/'receipt.json'],check=True)
    r=json.loads((dest/'receipt.json').read_text())
    if not r['inverted'] or r['out_bytes']!=(dest/'wire').stat().st_size:
        raise ValueError('inversion failed')
    print(n,mode,r['out_bytes'],flush=True)


def recent(n):
    _,stream,base=paths(n)
    dest=root/str(n)/'recent'
    dest.mkdir(parents=True,exist_ok=True)
    with (joint/'prefix.bin').open('rb') as f:
        table=np.argsort(np.frombuffer(f.read(264)[8:],dtype=np.uint8)).astype(np.uint8).tobytes()
    with stream.open('rb') as f:
        f.seek(c.start)
        data=f.read(c.size)
    with (dest/'rows').open('wb') as f:
        subprocess.run([root/'recent'],input=table+data,stdout=f,check=True)
    hist=np.memmap(dest/'rows',np.float32,'r',shape=(c.size,8,3))
    # Perturb one bit and everything after it. Earlier predictions must match.
    changed=bytearray(data[:150000])
    changed[-1]^=1
    test=subprocess.check_output([root/'recent'],input=table+changed)
    assert hist[:len(changed)].tobytes()==test
    q=np.memmap(base/qfile,np.float32,'r',shape=(c.size,8))
    with (dest/qfile).open('wb') as f:
        for i in range(0,c.size,65536):
            h=hist[i:i+65536]
            p=q[i:i+65536]
            weight=h[:,:,1]/(h[:,:,1]+8)*.5
            (p+weight*(h[:,:,0]-p)).astype('<f4').tofile(f)
    replay(n,'recent')


if __name__=='__main__':
    if sys.argv[1]=='generate':
        generate(148)
    else:
        for n in map(int,sys.argv[1:]):
            recent(n)
