"""Measure only compressed text with full precision forecasting and stock mixing."""
import json
import subprocess
import torch
from torch.nn import functional as F
from .train_laminar import network, root, out


@torch.no_grad()
def encode(name, out=out, offsets=(10, 250, 500, 750, 900), checkpoint=None):
    model = network.GPT()
    model.load_state_dict(torch.load(checkpoint or out/f'{name}.pt', weights_only=True, map_location='cpu'))
    model.eval().cuda()
    dest = out/'text'/name
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    for offset in offsets:
        raw = (root/f'traces/{offset}.raw').read_bytes()
        y = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long().view(-1, 128)
        bits = 0.
        trace = dest/'scratch.freq'
        with trace.open('wb') as f:
            for batch in y.split(32):
                logits = model(F.pad(batch[:, :-1], (1, 0), value=32).cuda())
                freq = (logits.softmax(-1)*1_000_000).round().int().cpu()+1
                target = freq.gather(-1, batch.unsqueeze(-1)).squeeze(-1)
                bits += (freq.sum(-1).double()/target).log2().sum().item()
                freq.numpy().tofile(f)
        payload = dest/f'{offset}.bin'
        subprocess.run([root/'readers/bench', trace, root/'readers', payload],
                       input=raw, check=True)
        stats[offset] = dict(raw=len(raw), payload=payload.stat().st_size, gpt_bits=bits)
    report = dict(payload=sum(s['payload'] for s in stats.values()), slices=stats,
                  gpt_bpb=sum(s['gpt_bits'] for s in stats.values()) / sum(s['raw'] for s in stats.values()))
    (dest/'report.json').write_text(json.dumps(report, indent=2))
    print(name, report, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    validation = json.loads((out/'text-validation.json').read_text())
    winner = min(('early', 'weak'), key=lambda k: validation[k]['bpb'])
    for name in ('baseline', 'laminar', winner):
        encode(name)
