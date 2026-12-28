"""Compare partitioned RAQ calibration with identical native and neural forecasts."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import torch
from ..compare import Forecast, root, run, out, chunk, payload

N = 16 << 20
data = np.memmap(run/'stock.cmix.temp', np.uint8, 'r', shape=N)
lib = ct.CDLL(str(root/'cpu/trial.so'))
lib.run.argtypes = [ct.c_void_p, ct.c_uint32] + [ct.c_void_p]*6 + [ct.c_bool]


def block(start, end, warm):
    state = ct.create_string_buffer(lib.state_size())
    lib.init(state)
    buf = [np.empty(chunk*32+4, np.uint8) for _ in range(2)]
    sizes = np.empty(3, np.uint32)
    result = [bytearray(), bytearray()]
    for i in range(max(0, start-warm), end, chunk):
        if i == start and warm:
            lib.restart_ranges(state)
        status = lib.run(state, chunk, data[i:].ctypes.data, p[i:].ctypes.data,
                         q[i:].ctypes.data, buf[0].ctypes.data, buf[1].ctypes.data,
                         sizes.ctypes.data, i+chunk == end)
        if status:
            raise RuntimeError(f'inversion failed at {i}, status {status}')
        if i >= start:
            for dest, src, n in zip(result, buf, sizes):
                dest.extend(src[:n])
    return result


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    forecast = Forecast()
    p = np.empty((N, 8), np.uint32)
    q = np.empty_like(p, dtype=np.float32)
    t = perf_counter()
    for i in range(0, N, chunk):
        p[i:i+chunk] = np.fromfile(run/f'trace-{i:09d}.bin', np.uint32).reshape(chunk, 8)
        q[i:i+chunk] = forecast(data, i, chunk, p[i:i+chunk])
    print('shared forecasts seconds', perf_counter()-t)
    for k, warm in [(1, 0), (2, 0), (4, 0), (4, 4*chunk)]:
        t = perf_counter()
        with ThreadPoolExecutor(k) as pool:
            jobs = [pool.submit(block, i, i+N//k, warm) for i in range(0, N, N//k)]
            results = [job.result() for job in jobs]
        sec = perf_counter()-t
        if k == 1:
            a, b = results[0]
            with (root/'archive9').open('rb') as f:
                f.seek(payload+5)
                assert a[:-1] == f.read(len(a)-1)
            assert b[:-1] == b''.join((out/f'{i:09d}.wire').read_bytes() for i in range(0,N,chunk))
        sizes = [sum(map(len, column))+4*(k-1) for column in zip(*results)]
        print(k, warm, *sizes, round(sec, 3))
