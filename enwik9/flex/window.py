"""Measure five minutes of new native Flex rows, including live RAQ replay."""
import ctypes as ct
import hashlib
import json
import os
import select
import time

import numpy as np
import torch

from .compare import Forecast, chunk, payload, ref_hash, root, run, total

work = root/'timed-full'
step = 4096


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lib = ct.CDLL(str(root/'window.so'))
    lib.run.argtypes = [ct.c_void_p,ct.c_uint32]+[ct.c_void_p]*6+[ct.c_bool]
    lib.decode_window.argtypes = [ct.c_void_p]*2+[ct.c_uint32]+[ct.c_void_p]*5+[ct.c_size_t]
    info = json.loads((work/'checkpoint.json').read_text())
    transfer = (root/'transfer.zip').read_bytes()
    if info['transfer'] != hashlib.sha256(transfer).hexdigest():
        raise ValueError('model changed')
    state = ct.create_string_buffer(bytes.fromhex(info['state']),lib.state_size())
    archive = (root/'archive9').read_bytes()
    if hashlib.sha256(archive).hexdigest() != ref_hash:
        raise ValueError('wrong stock archive')
    data = np.memmap(run/'stock.cmix.temp',np.uint8,'r')
    net = Forecast()
    libc = ct.CDLL(None,use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
    if fd<0 or libc.inotify_add_watch(fd,os.fsencode(run),0x182)<0:
        raise OSError(ct.get_errno(),'inotify')
    pos,off = info['pos'],info['stock']
    trial,stock = bytearray(),bytearray()
    inputs,forecasts = [],[]
    buffers = [np.empty(chunk*32+4,np.uint8) for _ in range(2)]
    sizes = np.empty(3,np.uint32)

    def advance(p,q):
        nonlocal pos,off
        status=lib.run(state,len(p),data[pos:].ctypes.data,p.ctypes.data,q.ctypes.data,
                       buffers[0].ctypes.data,buffers[1].ctypes.data,sizes.ctypes.data,False)
        if status:
            raise RuntimeError(f'inverse error {status}')
        a,b,_=map(int,sizes)
        left=payload+5+off
        if buffers[0][:a].tobytes()!=archive[left:left+a]:
            raise RuntimeError(f'archive mismatch at {pos}')
        stock.extend(buffers[0][:a])
        trial.extend(buffers[1][:b])
        off+=a
        pos+=len(p)

    def wait(seconds):
        if select.select([fd],[],[],seconds)[0]:
            os.read(fd,65536)
            return True
        return False

    # Start on a new publication boundary. Finish the previous shard while
    # native prediction begins the first timed shard.
    while True:
        path=run/f'trace-{pos:09d}.bin'
        caught_up=not path.exists()
        while not path.exists():
            if not wait(300):
                raise TimeoutError('no live Flex events')
        start=time.monotonic()
        p=np.fromfile(path,np.uint32).reshape(chunk,8)
        advance(p,net(data,pos,chunk,p))
        if caught_up:
            break
    initial=ct.create_string_buffer(state.raw,len(state))
    first=pos
    trial.clear()
    stock.clear()
    stop=start+300
    measured=0
    active=-1
    while time.monotonic()<stop:
        base=pos//chunk*chunk
        if base!=active:
            prepared=net.prepare(data,base,chunk)
            active=base
        i=pos-base
        stem=run/f'trace-{base:09d}'
        try:
            f=stem.with_suffix('.part').open('rb')
        except FileNotFoundError:
            try:
                f=stem.with_suffix('.bin').open('rb')
            except FileNotFoundError:
                wait(max(0,stop-time.monotonic()))
                continue
        with f:
            f.seek(i*32)
            part=f.read(step*32)
        if len(part)<step*32:
            wait(max(0,stop-time.monotonic()))
            continue
        p=np.frombuffer(part,np.uint32).reshape(step,8)
        q=net.finish(tuple(x[i:i+step] for x in prepared),pos,p)
        advance(p,q)
        if time.monotonic()>stop:
            break
        inputs.append(p)
        forecasts.append(q)
        measured=pos-first
        last=(len(stock),len(trial),state.raw)
    elapsed=time.monotonic()-start
    os.close(fd)
    if not measured:
        raise RuntimeError('no complete live blocks')
    a,b,end=last
    stock=bytes(stock[:a])
    trial=bytes(trial[:b])
    p=np.concatenate(inputs)
    q=np.concatenate(forecasts)
    original=data[first:first+measured]
    forced=original & np.packbits(p==0,axis=1).ravel()
    decoded=np.empty_like(forced)
    final=ct.create_string_buffer(end,len(end))
    error=lib.decode_window(initial,final,measured,p.ctypes.data,q.ctypes.data,
                            forced.ctypes.data,decoded.ctypes.data,ct.c_char_p(trial),b)
    if error or not np.array_equal(decoded,original):
        raise RuntimeError(f'window decode failed {error}')
    (work/'trial.wire').write_bytes(trial)
    (work/'stock.wire').write_bytes(stock)
    delta=b-a
    record=len(archive)
    results=dict(start=first,end=first+measured,seconds=elapsed,processed=measured,
                 throughput=measured/300,stock=a,trial=b,delta=delta,
                 forced_bits=int((p==0).sum()),stock_bpb=8*a/measured,trial_bpb=8*b/measured,
                 model=len(transfer),reference=record,reference_without_stub=record-209331,
                 estimated_payload_delta=delta*total/measured,
                 estimate_with_stock_stub=record+len(transfer)+delta*total/measured,
                 estimate_without_stub=record-209331+len(transfer)+delta*total/measured,
                 decoded=True)
    (work/'window.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
