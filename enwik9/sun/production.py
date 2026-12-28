"""Recode Eternal Sunshine 1.0 using its native events and production GPT forecasts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

ARCHIVE = '8945a178b1d6c9d575b341b181b90cf08903e62be02d716aa940c412e3f5e064'
INITIAL = (1475069445, 1553525999)  # upstream encoder/replay.py at 100M


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inspect(root, reader):
    ref = root/'archive9'
    check(digest(ref) == ARCHIVE, 'wrong reference release')
    with zipfile.ZipFile(ref) as archive:
        files = {key: archive.read(key) for key in archive.namelist()}
    with zipfile.ZipFile(io.BytesIO(files['four-reader.zip'])) as stock, \
            zipfile.ZipFile(reader) as candidate:
        check(sorted(stock.namelist()) == sorted(candidate.namelist()), 'reader file list')
        for key in stock.namelist():
            if key != 'readout.so':
                check(stock.read(key) == candidate.read(key), f'changed reader file {key}')
        check(candidate.testzip() is None, 'reader CRC')
    return files


def package(path, files, reader, body):
    with path.open('xb') as f:
        f.write(b'#!/usr/bin/env python3\n')
        with zipfile.ZipFile(f, 'w') as archive:
            for name, value in files.items():
                if name == 'body.bin':
                    value = body
                if name == 'four-reader.zip':
                    value = reader
                info = zipfile.ZipInfo(name, (2026, 12, 7, 0, 0, 0))
                info.external_attr = (0o755 if name == 'native.dec' else 0o644) << 16
                compression = zipfile.ZIP_DEFLATED if name.endswith('.py') else zipfile.ZIP_STORED
                archive.writestr(info, value, compress_type=compression, compresslevel=9)


def recode(root, reader, files, work, destination):
    enc = root/'encoder'
    run = enc/'native/run'
    stream = run/'archive9.cmix.temp'
    forecast = enc/'forecast'
    manifest = json.loads((root/'assembly.json').read_text())
    refs = json.loads((root/'checkpoints.json').read_text())
    check(digest(stream) == manifest['stock_corpus_sha256'], 'transformed corpus mismatch')
    check(len(refs) == len(manifest['slices']) == 81, 'expected 81 sections')
    for ref in refs:
        q = ref['forecast']
        start = q['cut']
        check((run/'rows'/f'{start:09d}.bin').is_file(), f'missing native events at {start}')
        check(digest(forecast/f'q-{start}.f32') == q['q_sha256'], f'forecast mismatch at {start}')

    body = files['body.bin']
    length, weight_size = struct.unpack('<II', body[-8:])
    check(length+weight_size+8 == len(body), 'body length')
    stock = body[weight_size:-8]
    cursor = manifest['retained_opening_wire_bytes']
    candidate = bytearray(stock[:cursor])
    subprocess.run(['g++', '-std=c++17', '-O3', enc/'native/mix.cpp',
                    '-ldl', '-o', work/'mix'], check=True)
    for name, blob in [('stock', files['four-reader.zip']), ('raq', reader)]:
        with zipfile.ZipFile(io.BytesIO(blob)) as book:
            (work/f'{name}.so').write_bytes(book.read('readout.so'))
    intervals = {'stock': INITIAL, 'raq': INITIAL}
    for ref, section in zip(refs, manifest['slices'], strict=True):
        expected = section['mixed']
        start, stop = expected['start'], expected['stop']
        check((start, stop) == (ref['forecast']['cut'], ref['forecast']['end']), 'section bounds')
        for name, (lo, hi) in intervals.items():
            wire, receipt = work/'wire', work/'receipt.json'
            subprocess.run([work/'mix', run/'rows', forecast, stream, work/f'{name}.so',
                            str(start), str(stop), str(lo), str(hi), 'mixed', wire, receipt],
                           check=True)
            result = json.loads(receipt.read_text())
            chunk = wire.read_bytes()
            check(result['inverted'] and result['out_bytes'] == len(chunk), 'inversion failed')
            intervals[name] = result['lo'], result['hi']
            if name == 'stock':
                end = cursor + expected['out_bytes']
                check(chunk == stock[cursor:end], f'release mismatch at {start}')
                check(intervals[name] == (expected['lo'], expected['hi']), 'range mismatch')
                cursor = end
            else:
                candidate.extend(chunk)
        print(stop, 'cumulative payload delta', len(candidate)-cursor, flush=True)
    check(cursor+1 == length and stock[cursor] == intervals['stock'][1] >> 24, 'bad termination')
    candidate.append(intervals['raq'][1] >> 24)
    updated = body[:weight_size] + candidate + struct.pack('<II', len(candidate), weight_size)
    package(destination, files, reader, updated)
    print('candidate bytes', destination.stat().st_size, 'full restore still required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('reader', type=Path)
    parser.add_argument('--output', type=Path, help='recode when production traces are available')
    args = parser.parse_args()
    reader = args.reader.read_bytes()
    files = inspect(args.root, io.BytesIO(reader))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        reference = work/'reference'
        package(reference, files, files['four-reader.zip'], files['body.bin'])
        check(digest(reference) == ARCHIVE, 'reference packaging mismatch')
        print('exact reference rebuild', reference.stat().st_size, 'reader delta',
              len(reader)-len(files['four-reader.zip']), flush=True)
        if args.output:
            recode(args.root, reader, files, work, args.output)


if __name__ == '__main__':
    main()
