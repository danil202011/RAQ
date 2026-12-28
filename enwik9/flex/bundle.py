"""Make the Flex experiment independent of mutable training outputs."""
from pathlib import Path
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED

root=Path('.experiments')
joint=root/'cut100/curve/world/joint'
bundle=root/'flex/transfer.zip'
with ZipFile(bundle,'x',ZIP_DEFLATED,compresslevel=9) as f:
    with (joint/'prefix.bin').open('rb') as p:
        f.writestr('inverse',p.read(264)[8:])
    for name in ('1.pt','2.pt'):
        f.write(joint/name,name)
    f.write(root/'adaptive/adaptive.pt','adaptive.pt')
print(bundle.stat().st_size,hashlib.sha256(bundle.read_bytes()).hexdigest())
