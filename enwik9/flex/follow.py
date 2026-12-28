"""Wait for atomic shard publication, waking GPU replay only for ready batches."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path('.experiments/flex')
run=root / os.environ.get('RAQ_FLEX_RUN', 'run')
out=root/'comparison'
out.mkdir(exist_ok=True)
lock=(out/'lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
total=501032958
chunk=65536
lib=ctypes.CDLL(None,use_errno=True)
fd=lib.inotify_init()
if fd<0 or lib.inotify_add_watch(fd,os.fsencode(run),0x80)<0:
    raise OSError(ctypes.get_errno(),'inotify')
checkpoint=out/'checkpoint.json'
pos=json.loads(checkpoint.read_text())['pos'] if checkpoint.exists() else 0
while pos<total:
    # Pilot first. After that, keep CUDA unloaded between 2 MiB batches.
    end=min(total,2*chunk if pos<2*chunk else (pos//(32*chunk)+1)*32*chunk)
    marker=run/f'trace-{(end-1)//chunk*chunk:09d}.bin'
    while not marker.is_file():
        os.read(fd,65536)
    subprocess.run([sys.executable,'-u','-m','enwik9.flex.compare','--until',str(end)],
                   env={**os.environ,'CUBLAS_WORKSPACE_CONFIG':':4096:8'},check=True)
    pos=json.loads(checkpoint.read_text())['pos']
    if pos!=end:
        raise RuntimeError(f'missing native events before {end}')
    if '--pilot' in sys.argv:
        break
