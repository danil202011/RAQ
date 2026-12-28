"""Check RAQ math and exercise the real range coder with fixture probabilities."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from zipfile import ZipFile

import torch
from raq2.codebooks import convex_water_filling, lloyd_quantize
from .production import INITIAL, digest


def check_tables(work):
    source = work/'test.cpp'
    source.write_text(r'''
#include "router.h"
#include <iostream>
int main() {
  raq2::Router r;
  while (std::cin >> r.energy[0] >> r.energy[1] >> r.energy[2] >> r.energy[3]) {
    r.allocate();
    for (auto b : r.bits) std::cout << b << " ";
    r.count = 4096;
    r.previous = {};
    r.power = {};
    r.cross = {};
    for (auto &x : r.residual) std::cin >> x;
    std::cout << r.finish() << "\n";
  }
}
''')
    subprocess.run(['g++', '-std=c++17', '-I', Path(__file__).resolve().parent,
                    source, '-o', work/'test'], check=True)
    torch.manual_seed(42)
    rows, expected = [], []
    for i in range(128):
        v = torch.ones(4, dtype=torch.double) if i == 0 else torch.randn(4, dtype=torch.double).mul(3).exp()
        x = torch.randn_like(v) * v.sqrt()
        bits = convex_water_filling(v, 1., 'laplace', 4)
        cell = 0
        for j, b in enumerate(bits):
            _, index = lloyd_quantize(x[j], b, v[j].sqrt(), 'laplace')
            cell = (cell << b) | index.item()
        rows.append(' '.join(map(str, v.tolist() + x.tolist())))
        expected.append(bits + [cell])
    result = subprocess.check_output([work/'test'], input='\n'.join(rows), text=True)
    if [list(map(int, row.split())) for row in result.splitlines()] != expected:
        raise ValueError('RAQ routing differs from Torch')
    print('128 Torch routing cases passed')


def check_laminar(work):
    from raq2.laminar import ProgressiveRadonWeb

    source = work/'web.cpp'
    source.write_text(r'''
#include "laminar.h"
#include <iostream>
int main() {
  for (int i = 0; i < 128; ++i) {
    laminar::Router r;
    r.count = 4096;
    std::cin >> r.power >> r.rho;
    for (int t = 0; t < 8; ++t) {
      for (auto &v : r.residual) std::cin >> v;
      std::cout << r.finish() << " ";
    }
  }
}
''')
    subprocess.run(['g++', '-std=c++17', '-I', Path(__file__).resolve().parent,
                    source, '-o', work/'web'], check=True)
    table = Path(__file__).with_name('laminar.inc').read_text()
    matrix = torch.tensor([float(v) for v in table.split('{')[1].split('}')[0].split(',')
                           if v.strip()], dtype=torch.double).reshape(4, 4)
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    web = ProgressiveRadonWeb(max_slices=4, bits_per_slice=1)
    inputs, expected, seen = [], [], set()
    for _ in range(128):
        x = torch.randn(8, 4) * torch.randn(8, 1).exp()
        packet = web.encode(x)
        centered = (x - packet.mu).reshape(8, 4)
        inputs.extend([centered.square().mean().item(), packet.rho])
        inputs.extend(torch.linalg.solve(matrix, centered.double().T).T.flatten().tolist())
        for m, bits in zip(packet.slice_counts[0].tolist(), packet.indices[0].tolist()):
            seen.add(m)
            node = 1
            for bit in bits[:m]:
                node = 2*node + bit
            expected.append(node-1)
    result = subprocess.check_output([work/'web'], input=' '.join(map(str, inputs)), text=True)
    if list(map(int, result.split())) != expected or seen != set(range(5)):
        raise ValueError('Laminar prefix mismatch or missing slice count')
    print('1024 Torch Radon prefixes passed including zero through four slices')


def check_mix(root, reader, work, fixture=False):
    stream = root/'encoder/native/run/archive9.cmix.temp'
    if fixture:
        stream = work/'fixture'
        with ZipFile('enwik9.zip') as archive, stream.open('wb') as out:
            out.seek(100_000_000)
            out.write(archive.open('enwik9').read(131072 + 8192))
        print('Using raw enwik9 fixture')
    elif digest(stream) != json.loads((root/'assembly.json').read_text())['stock_corpus_sha256']:
        raise ValueError('wrong transformed corpus')
    with ZipFile(reader) as book:
        (work/'test.so').write_bytes(book.read('readout.so'))
    subprocess.run(['g++', '-std=c++17', '-O3', root/'encoder/native/mix.cpp',
                    '-ldl', '-o', work/'mix'], check=True)
    start = 100_000_000
    size = 131072 + 8192
    with stream.open('rb') as f, (work/f'{start}.bin').open('wb') as rows:
        f.seek(start)
        for pos, byte in enumerate(f.read(size), start):
            for d in range(8):
                ctx = (256 + byte) >> (8-d)
                bit = (byte >> (7-d)) & 1
                rows.write(struct.pack('<III', pos, 0x60000000, ctx | (bit << 8)))
    (work/f'q-{start}.f32').write_bytes(struct.pack('<f', .625) * (8*size))
    subprocess.run([work/'mix', work, work, stream, work/'test.so', str(start),
                    str(start+size), *map(str, INITIAL), 'mixed', work/'out', work/'state'], check=True)
    if not json.loads((work/'state').read_text())['inverted']:
        raise ValueError('range inversion failed')
    print('Range inversion passed across a reset with fixture probabilities')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('reader', type=Path)
    parser.add_argument('--raw-fixture', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check_tables(Path(tmp))
        check_laminar(Path(tmp))
        check_mix(args.root, args.reader, Path(tmp), args.raw_fixture)
