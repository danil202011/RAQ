"""Recheck a finished native test or the flushed bytes left by a crash."""
import argparse
from pathlib import Path
import re


def verify(folder, archive, partial=False, mask=None):
    stats = (folder/'encode.log').read_bytes()[-1024:]
    data = (folder/'native.prefix').read_bytes()
    if not data:
        raise ValueError('Empty native prefix')
    match = re.search(rb'emitted=(\d+)', stats)
    if not partial and not match:
        raise ValueError('Incomplete encoder log')
    size = int(match[1])+5 if match else len(data)
    if match and len(data) != size+1:
        raise ValueError('Expected exactly one prefix termination byte')
    with archive.open('rb') as ref:
        ref.seek(209331+3253057)
        expected = ref.read(size)
    if data[:size] != expected:
        first = next((i for i in range(size) if data[i:i+1] != expected[i:i+1]), size)
        raise ValueError(f'First mismatch at {first}')
    if not match:
        print(f'{len(data)} flushed bytes match. Native run incomplete.')
        return
    active = re.search(rb'active=(\d+) seconds=([0-9.]+) mask=(\d+)', stats)
    counts = re.search(rb'GPU attn=(\d+) kda=(\d+) mlp=(\d+)', stats)
    if active:
        if mask is not None and mask != int(active[3]):
            raise ValueError('Wrong CUDA mask')
        mask = int(active[3])
    if mask is not None:
        if not counts:
            raise ValueError('Missing CUDA counters')
        for bit, value in enumerate(counts.groups()):
            if bool(mask & (1 << bit)) != bool(int(value)):
                raise ValueError(f'Unexpected GPU count for bit {bit}')
    print(f'{size} bytes verified against archive9')
    if active and float(active[2]) > 0:
        print(f'Mask {mask} active bytes/s {int(active[1])/float(active[2]):.1f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--archive', type=Path, default=Path('.experiments/flex/archive9'))
    args = parser.parse_args()
    verify(args.folder, args.archive, args.partial)
