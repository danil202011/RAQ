"""Submit one timed pass to long.sh. Wait for a completed run without polling."""
import subprocess as sp
import sys
import signal
from pathlib import Path
mode=int(sys.argv[1])
seconds=int(sys.argv[2]) if len(sys.argv)>2 else 300
def timeout(*_):
    raise TimeoutError('Check long.log for build or runtime failure')
signal.signal(signal.SIGALRM,timeout)
signal.alarm(seconds+600)
if mode<0:
    with open('long.commands','w') as f: print(-1,0,file=f)
    sys.exit(0)
with sp.Popen(['./service'],stdin=sp.PIPE,stdout=sp.PIPE,text=True) as server:
    try:
        if server.stdout.readline().strip()!='ready': raise RuntimeError('CUDA startup failed')
        with open('long.commands','w') as f: print(mode,seconds,file=f)
        result=Path('long.done').read_text()
        print(result,flush=True)
        Path(f'long-{mode}.txt').write_text(result)
    finally:
        server.communicate('\n')
if mode:
    for ext in ['crc','wire']:
        a=Path('long-0.'+ext).read_bytes()
        b=Path(f'long-{mode}.'+ext).read_bytes()
        n=min(len(a),len(b))
        if not n or a[:n]!=b[:n]: raise RuntimeError('Diverged on '+ext)
        print(ext,n,'common bytes match')
