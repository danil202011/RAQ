"""Pack reduced GPT weights and five trace-verified stock mixer payloads."""
import json
import lzma
import struct
import subprocess
from zipfile import ZipFile

import torch
from torch.nn import functional as F
from .train_laminar import network, root, out

offsets = (10, 250, 500, 750, 900)


def pack(model):
    # named_parameters deduplicates the tied embedding and output head.
    data = bytearray()
    for p in model.parameters():
        scale = max(p.abs().max().item() / 127, 1e-12)
        data.extend(struct.pack('<f', scale))
        data.extend((p / scale).round().clamp(-127, 127).to(torch.int8).numpy().tobytes())
    return lzma.compress(data)


def unpack(blob):
    model = network.GPT().eval()
    buf = bytearray(lzma.decompress(blob))
    pos = 0
    for p in model.parameters():
        scale, = struct.unpack_from('<f', buf, pos)
        pos += 4
        q = torch.frombuffer(buf, dtype=torch.int8, count=p.numel(), offset=pos)
        p.copy_(q.view_as(p).float() * scale)
        pos += p.numel()
    if pos != len(buf):
        raise ValueError('weight length')
    return model


@torch.no_grad()
def measure(name, checkpoint):
    model = network.GPT()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    weights = pack(model)
    model = unpack(weights).cuda()
    chunks = []
    stats = {}
    for offset in offsets:
        raw = (root/f'traces/{offset}.raw').read_bytes()
        y = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long().view(-1, 128)
        bits = 0.
        trace = out/'scratch.freq'
        with trace.open('wb') as f:
            for batch in y.split(32):
                logits = model(F.pad(batch[:, :-1], (1, 0), value=32).cuda())
                freq = (logits.softmax(-1)*1_000_000).round().int().cpu()+1
                target = freq.gather(-1, batch.unsqueeze(-1)).squeeze(-1)
                bits += (freq.sum(-1).double()/target).log2().sum().item()
                freq.numpy().tofile(f)
        payload = out/'scratch.payload'
        subprocess.run([root/'readers/bench', trace, root/'readers', payload],
                       input=raw, check=True)
        chunks.append(payload.read_bytes())
        stats[offset] = dict(raw=len(raw), payload=len(chunks[-1]), gpt_bits=bits)
    header = struct.pack('<4s6I', b'LS01', len(weights), *map(len, chunks))
    path = out/f'{name}.bin'
    path.write_bytes(header + weights + b''.join(chunks))
    report = dict(weights=len(weights), header=len(header), payload=sum(map(len, chunks)),
                  total=path.stat().st_size, slices=stats,
                  gpt_bpb=sum(s['gpt_bits'] for s in stats.values()) / (2 << 20))
    (out/f'{name}.json').write_text(json.dumps(report, indent=2))
    print(name, report, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    with ZipFile(root/'sun/encoder/model/four-reader.zip') as archive:
        (root/'readers/release.so').write_bytes(archive.read('readout.so'))
    measure('baseline', out/'baseline.pt')
    measure('laminar', out/'laminar.pt')
