"""Prepare neural features one MiB ahead, then validate actual replay bytes."""
import ctypes as ct
from time import perf_counter
import numpy as np
import torch
from ..compare import Forecast, root, run, out, chunk


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    model = Forecast()
    data = np.memmap(run/'stock.cmix.temp', np.uint8, 'r')
    lib = ct.CDLL(str(root/'replay.so'))
    lib.run.argtypes = [ct.c_void_p, ct.c_uint32] + [ct.c_void_p]*6 + [ct.c_bool]
    state = ct.create_string_buffer(lib.state_size())
    lib.init(state)
    buf = [np.empty(chunk*32+4, np.uint8) for _ in range(2)]
    sizes = np.empty(3, np.uint32)
    batch = 1 << 20
    for base in range(0, 5*batch, batch):
        torch.cuda.synchronize()
        t = perf_counter()
        queue = {i: model.prepare(data, i, chunk)
                 for i in range(base, base+batch, chunk)}
        torch.cuda.synchronize()
        split = perf_counter()
        for i, features in queue.items():
            p = np.fromfile(run/f'trace-{i:09d}.bin', np.uint32).reshape(chunk, 8)
            q = model.finish(features, i, p)
            status = lib.run(state, chunk, data[i:].ctypes.data, p.ctypes.data,
                             q.ctypes.data, buf[0].ctypes.data, buf[1].ctypes.data,
                             sizes.ctypes.data, False)
            if status or buf[1][:sizes[1]].tobytes() != (out/f'{i:09d}.wire').read_bytes():
                raise RuntimeError(f'replay mismatch at {i}')
        print(base, round(split-t, 3), round(perf_counter()-split, 3), 'verified')
        del features, queue


if __name__ == '__main__':
    main()
