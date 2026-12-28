"""Measure trace-assisted payloads and reader sizes on five disjoint enwik9 slices."""
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT = Path('.experiments')
OUT = ROOT/'readers'
DATA = ROOT/'traces'


def main():
    release = ROOT/'sun/encoder/model/four-reader.zip'
    with ZipFile(release) as archive:
        (OUT/'release.so').write_bytes(archive.read('readout.so'))
    sizes = {'release': release.stat().st_size}
    for mode in ('upstream', 'plane', 'raq2', 'laminar'):
        with ZipFile(OUT/f'{mode}.zip') as archive:
            if archive.read('readout.so') != (OUT/f'{mode}.so').read_bytes():
                raise ValueError(f'{mode} reader mismatch')
        sizes[mode] = (OUT/f'{mode}.zip').stat().st_size
    rows = {}
    for offset in (10, 250, 500, 750, 900):
        raw = DATA/f'{offset}.raw'
        n = 1 << (20 if offset == 900 else 18)
        with (ROOT/'enwik9').open('rb') as wiki:
            wiki.seek(offset << 20)
            if raw.stat().st_size != n or raw.read_bytes() != wiki.read(n):
                raise ValueError(f'wrong input at {offset}')
        with raw.open('rb') as f:
            output = subprocess.check_output([OUT/'bench', DATA/f'{offset}.freq', OUT],
                                             stdin=f, text=True)
        row = {}
        for line in output.splitlines():
            mode, size, status = line.split()
            if status != 'verified':
                raise ValueError(line)
            row[mode] = int(size)
        if row.keys() != sizes.keys():
            raise ValueError(output)
        rows[offset] = row
        print(offset, row, flush=True)
        (ROOT/'slices.json').write_text(json.dumps(rows, indent=2))
    totals = {k: sum(row[k] for row in rows.values()) for k in sizes}
    combined = {k: totals[k]+sizes[k] for k in sizes}
    report = dict(payload=totals, reader=sizes, combined=combined, slices=rows)
    (ROOT/'measurement.json').write_text(json.dumps(report, indent=2))
    print(totals, sizes, combined, sep='\n')


if __name__ == '__main__':
    main()
