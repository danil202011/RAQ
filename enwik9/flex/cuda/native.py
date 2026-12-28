"""Run from .experiments/flex/cuda. Stop after the first active transformer rows."""
import os
from pathlib import Path
from verify import verify
import subprocess as sp
import shutil
mask=int(os.environ.get('FLEX_CUDA','63'))
span=int(os.environ.get('RAQ_ACTIVE','8192'))
if not 0<=mask<=63 or not 1<=span<=1000000:
    raise ValueError('invalid native test configuration')
base=Path.cwd()
assert base.name=='cuda' and base.parent.name=='flex'
# The metadata gate opens after the census line.
with (base.parent/'run/stock.cmix.temp').open('rb') as f:
    for _ in range(3+243425*2+1):
        if not f.readline(): raise ValueError('incomplete transformed stream')
    limit=f.tell()+span
shutil.copyfile('dictionary/english.dic','.dict')
with sp.Popen(['./service'],stdin=sp.PIPE,stdout=sp.PIPE,text=True) as server:
    try:
        if server.stdout.readline().strip()!='ready': raise RuntimeError('CUDA startup')
        with open('encode.log','wb') as log:
            sp.run(['podman','run','--rm','--network','none','--memory=12g','--memory-swap=12g',
                    '--ulimit','stack=-1:-1','-v',f'{base.parent}:/flex','-w','/flex/cuda',
                    '-e',f'FLEX_CUDA={mask}','-e',f'RAQ_ACTIVE={span}','-e',f'RAQ_LIMIT={limit}','localhost/raq-sun:18',
                    'timeout','3600','./cmix','-e','../run/stock.cmix.temp','native.prefix'],
                   stdout=log,stderr=sp.STDOUT,check=True)
    finally:
        server.communicate('\n')
print(Path('encode.log').read_text()[-300:])
verify(base,base.parent/'archive9',mask=mask)
