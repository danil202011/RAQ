"""Standalone container for entropy-coded shared addresses, no torch or corpus for decode."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import subprocess
import sys
import zlib

root = Path('.experiments/prefix')
exe = root/'raq'
corpus = Path('.experiments/sun/encoder/native/run/archive9.cmix.temp')
base = Path('.experiments/cut100/curve/world')
header = struct.Struct('<4sII256s')
record = struct.Struct('<II')
block = 12_500_000


def run(op, data):
    return subprocess.run([exe,op],input=data,stdout=subprocess.PIPE,check=True).stdout


def encode(data, table, path, original_order=False):
    if len(table)!=256 or len(set(table))!=256:
        raise ValueError('bad permutation')
    using = bytes(range(256)) if original_order else bytes.maketrans(table,bytes(range(256)))
    def pack(i):
        raw = data[i:i+block]
        wire = run('baseline',raw.translate(using))
        return record.pack(len(wire),zlib.crc32(raw))+wire
    with ThreadPoolExecutor(4) as pool, path.open('wb') as f:
        f.write(header.pack(b'ORD2' if original_order else b'ORD1',len(data),block,table))
        for part in pool.map(pack,range(0,len(data),block)):
            f.write(part)


def restore(path):
    with path.open('rb') as f:
        magic,n,width,table = header.unpack(f.read(header.size))
        if magic not in (b'ORD1',b'ORD2') or len(set(table))!=256 or width!=block or n>100_000_000:
            raise ValueError('bad header')
        parts = []
        for i in range(0,n,width):
            size,crc = record.unpack(f.read(record.size))
            wire = f.read(size)
            if len(wire)!=size or wire[:8]!=b'RQ2\0'+struct.pack('>I',min(width,n-i)):
                raise ValueError('invalid block')
            parts.append((wire,crc))
        if f.read(1):
            raise ValueError('trailing data')
    def unpack(part):
        wire,crc = part
        raw = run('d',wire)
        if magic == b'ORD1':
            raw = raw.translate(table)
        if zlib.crc32(raw)!=crc:
            raise ValueError('corrupt data')
        return raw
    with ThreadPoolExecutor(4) as pool:
        return table,b''.join(pool.map(unpack,parts))


def decode(path):
    return restore(path)[1]


def addresses(path):
    inverse,raw = restore(path)
    return inverse,raw.translate(bytes.maketrans(inverse,bytes(range(256))))


def attach(raw_file, mapping, output):
    # Reuse the already verified identity-coded blocks without re-encoding.
    table = bytes(mapping)
    with raw_file.open('rb') as f:
        magic,n,width,old = header.unpack(f.read(header.size))
        if (magic != b'ORD1' or old != bytes(range(256)) or len(table)!=256
                or len(set(table))!=256):
            raise ValueError('expected identity blocks and bijective map')
        with output.open('wb') as out:
            out.write(header.pack(b'ORD2',n,width,table))
            out.write(f.read())


if __name__ == '__main__':
    if sys.argv[1]=='decode':
        sys.stdout.buffer.write(decode(Path(sys.argv[2])))
    elif sys.argv[1]=='attach':
        with (base/sys.argv[2]/'prefix.bin').open('rb') as f:
            table = f.read(264)[8:]
        attach(root/'raw.ord',table,root/(sys.argv[2]+'.mapped'))
    else:
        with corpus.open('rb') as f:
            data = f.read(100_000_000)
        for mode in sys.argv[1:]:
            path = root/(mode+'.ord')
            table = bytes(range(256))
            if mode!='raw':
                with (base/mode/'prefix.bin').open('rb') as f:
                    table = f.read(264)[8:]
            encode(data,table,path)
            print(mode,path.stat().st_size,flush=True)
            if decode(path)!=data:
                raise ValueError('wrong restored prefix')
            print(mode,'verified',flush=True)
