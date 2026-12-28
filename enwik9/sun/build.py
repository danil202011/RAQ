"""Build separate reference and experimental reader ZIPs without editing upstream."""
import argparse
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--production-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    mixer = args.upstream / 'mixer'
    original = args.upstream / 'encoder/model/four-reader.zip'
    for mode in (('raq2', 'laminar') if args.production_only else ('upstream', 'plane', 'routed', 'raq2', 'laminar')):
        source = (mixer if mode == 'upstream' else HERE) / 'module.cpp'
        lib = args.out / (mode+'.so')
        subprocess.run(['g++', '-std=c++17', '-Oz', '-flto', '-s', '-shared', '-fPIC',
                        '-fno-unwind-tables', '-fno-asynchronous-unwind-tables',
                        '-fno-exceptions', '-DDISAGREEMENT=0', '-I', mixer,
                        f'-DLAMINAR={int(mode == "laminar")}',
                        f'-DRAQ2_ROUTER={int(mode in ("raq2", "laminar"))}',
                        f'-DRAQ_ROUTE={int(mode in ("routed", "raq2", "laminar"))}', source, '-o', lib], check=True)
        dest = args.out / (mode+'.zip')
        with ZipFile(original) as src, ZipFile(dest, 'w') as dst:
            for info in src.infolist():
                value = lib.read_bytes() if info.filename == 'readout.so' else src.read(info)
                dst.writestr(info, value, compress_type=ZIP_DEFLATED, compresslevel=9)
        print(mode, dest.stat().st_size)
    if args.production_only:
        return
    subprocess.run(['g++', '-std=c++17', '-O3', '-march=native',
                    HERE/'bench.cpp', '-ldl', '-o', args.out/'bench'], check=True)


if __name__ == '__main__':
    main()
