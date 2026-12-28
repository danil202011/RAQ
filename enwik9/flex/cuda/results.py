"""Summarize the two five-minute passes and check their common prefix."""
from pathlib import Path

root = Path('.experiments/flex/cuda')
weights = (root/'weights.c11').stat().st_size


def read(mode):
    base = root/f'long-{mode}'
    values = base.with_suffix('.txt').read_text().splitlines()[0].split()
    info = dict(zip(values[::2], values[1::2]))
    seconds = int(info['time'])
    timed = int(info['counted'])
    drained = int(info['drained'])
    if drained >= 8388608:
        raise ValueError('Reached the end of the fixture')
    wire = base.with_suffix('.wire').read_bytes()
    checks = base.with_suffix('.crc').read_bytes()
    if not wire or len(checks)*16 != drained:
        raise ValueError('Incomplete run')
    print(f'{mode=} {timed=} {seconds=} {timed/seconds:.1f} rows/s '
          f'{drained=} payload={len(wire)} B {8*len(wire)/drained:.5f} bpb '
          f'with release weights={len(wire)+weights} B')
    return timed/seconds, wire, checks


first, a, x = read(0)
second, b, y = read(1)
if len(x) > len(y):
    a, b, x, y = b, a, y, x
if not b.startswith(a) or not y.startswith(x):
    raise ValueError('Output mismatch')
print(f'{second/first-1:+.2%}, common {len(x)*16} predictions, '
      f'{len(a)} matching open-stream bytes')
