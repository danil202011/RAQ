"""Run from the prepared .experiments/flex/cpu directory with hybrid.sh active."""
from pathlib import Path
import subprocess as sp
import signal

def on_timeout(*args):
    raise TimeoutError("Check hy.log for a worker error")

def invoke(mode, concurrent=False):
    signal.alarm(550 if mode == 0 else 90)
    jobs=[]
    with open('commands','w') as cmd:
        if concurrent:
            for cores, exe, cwd in [('8,9','./producers','ppm-test'),
                                    ('10,11','./branches','.'),
                                    ('7','./mixbench','.')]:
                jobs.append(sp.Popen(['taskset','-c',cores,exe],cwd=cwd))
        print(mode,file=cmd)
    if mode>=0:
        with open('done') as response:
            result=response.read().split()
            if len(result)!=2 or int(result[0])!=mode:
                raise RuntimeError('invalid pipeline result')
            print('depth', mode%10 or 8, 'gpu layers',4 if mode>=10 else 3 if mode else 0,'parallel tasks',concurrent,
                  'seconds',result[1],'rows/s',round(32768/float(result[1])),flush=True)
    for job in jobs:
        if job.wait(): raise RuntimeError(job.args)
    signal.alarm(0)

signal.signal(signal.SIGALRM,on_timeout)
server=sp.Popen(['./gpu-attention'],stdout=sp.PIPE,text=True)
if server.stdout.readline().strip()!='ready':
    raise RuntimeError('GPU initialization failed')
try:
    invoke(0)
    invoke(18)
    for depth in [8,12,14,18,14,12,18,8]:
        invoke(depth)
    for mode in [18,8,14,0,18,14]:
        invoke(mode,True)
    invoke(0)
    invoke(-1)
finally:
    server.terminate()
    server.wait()
    Path('attention.sock').unlink(missing_ok=True)
