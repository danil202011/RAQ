"""Validate a restarted Flex producer before resuming the saved RAQ replay."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import sys

root = Path('.experiments/flex')
previous = root / 'run'
restart = root / 'recovery'
chunk = 65536


def identical(left, right):
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            x = a.read(1 << 20)
            if x != b.read(1 << 20):
                raise ValueError(f'Native replay diverged at {right}')
            if not x:
                break


def main():
    checkpoint = json.loads((root / 'comparison/checkpoint.json').read_text())
    pos = checkpoint['pos']
    if pos % chunk:
        raise ValueError('Expected an unfinished checkpoint on a shard boundary')
    with (root / 'comparison/recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_CLOEXEC)
        if fd < 0 or libc.inotify_add_watch(fd, os.fsencode(restart), 0x80) < 0:
            raise OSError(ctypes.get_errno(), 'inotify')
        for offset in range(0, pos, chunk):
            name = f'trace-{offset:09d}.bin'
            while not (restart / name).is_file():
                os.read(fd, 65536)
            if offset == 0:
                identical(previous/'stock.cmix.temp', restart/'stock.cmix.temp')
            identical(previous / name, restart / name)
        os.close(fd)
        print(f'Rebuilt predictions match through {pos} transformed bytes', flush=True)
        os.environ['RAQ_FLEX_RUN'] = 'recovery'
        os.execv(sys.executable, [sys.executable, '-u', '-m', 'enwik9.flex.follow'])


if __name__ == '__main__':
    main()
