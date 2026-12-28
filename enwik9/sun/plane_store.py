"""Lossless step-basis hyperplanes. Independent CPU storage experiment."""
import lzma
import struct
import numpy as np
from pathlib import Path

folder = Path('.experiments/cut100/curve/world')
path = folder/'prefix.planes'
block = 256


def save(raw):
    # For query position j the features are 1[i<=j]. We store the normal
    # as modular first differences. Dot products recover ordinal byte values.
    normals = np.diff(raw.reshape(-1, block), prepend=np.uint8(0), axis=1)
    with path.open('wb') as f:
        f.write(struct.pack('<4sII', b'PL01', block, len(raw)))
        f.write(lzma.compress(normals.tobytes(), preset=3))


def restore(source):
    with source.open('rb') as f:
        magic, width, n = struct.unpack('<4sII', f.read(12))
        if magic != b'PL01':
            raise ValueError('bad header')
        weights = np.frombuffer(lzma.decompress(f.read()), np.uint8)
        if weights.size != n:
            raise ValueError('bad length')
        return weights.reshape(-1,width).cumsum(axis=1,dtype=np.uint8).ravel()


if __name__ == '__main__':
    raw = np.fromfile('.experiments/sun/encoder/native/run/archive9.cmix.temp',np.uint8,count=100_000_000)
    save(raw)
    recovered = restore(path)
    if not np.array_equal(recovered,raw):
        raise ValueError('prefix mismatch')
    print('restored',len(raw),'planes',path.stat().st_size,
          'direct XZ',len(lzma.compress(raw.tobytes(),preset=3)))
