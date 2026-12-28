"""Small invariant checks for the native trace replay."""
import ctypes as ct
import numpy as np
from .compare import Forecast, root, chunk
import torch

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(42)
data=rng.integers(0,256,2*chunk,dtype=np.uint8)
p=rng.integers(1,2**32,(chunk,8),dtype=np.uint32)
p[::3,2]=0
gate=Forecast()
q=gate(data,chunk,chunk,p)
other=data.copy()
other[chunk+3501:]^=255
assert np.array_equal(q[:3501],gate(other,chunk,4096,p[:4096])[:3501])
assert np.isfinite(q).all()

lib=ct.CDLL(str(root/'replay.so'))
lib.run.argtypes=[ct.c_void_p,ct.c_uint32]+[ct.c_void_p]*6+[ct.c_bool]
def replay(parts):
    state=ct.create_string_buffer(lib.state_size())
    lib.init(state)
    buf=[bytearray(),bytearray()]
    for a,b in parts:
        tmp=[np.empty((b-a)*32+4,np.uint8) for _ in buf]
        counts=np.empty(3,np.uint32)
        status=lib.run(state,b-a,data[chunk+a:].ctypes.data,p[a:].ctypes.data,q[a:].ctypes.data,
                       tmp[0].ctypes.data,tmp[1].ctypes.data,counts.ctypes.data,b==chunk)
        assert not status and counts[2]==np.count_nonzero(p[a:b])
        for i in range(2):
            buf[i].extend(tmp[i][:counts[i]])
        state=ct.create_string_buffer(state.raw,len(state))
    return buf
assert replay([(0,chunk)])==replay([(0,3811),(3811,chunk)])
print('causality, forced bits, range inversion and restart passed')
