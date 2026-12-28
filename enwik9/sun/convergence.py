"""Measure validation curves and trace-verified payloads at fixed updates."""
import json
import sys
import math
import torch
from torch.nn import functional as F
from . import cut100 as c

points = (250, *range(500, 4501, 500))
coded = (500, 1500, 3000, 4500)


@torch.no_grad()
def validate(models, val):
    totals = torch.zeros(3, device='cuda', dtype=torch.float64)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for chunk in val.unfold(0, 2049, 1024).split(4):
            x = chunk.long()
            a, b = [m(x[:, :-1])[:, 1023:2047].float() for m in models]
            for i, z in enumerate((a, b, (a+b)/2)):
                totals[i] += F.cross_entropy(z.flatten(0, 1), x[:, 1024:2048].flatten(), reduction='sum')
    return (totals / (128*1024*math.log(2))).tolist()


def run(name, only_seed=None):
    if name not in ('baseline', 'laminar', 'depth', 'warmdepth'):
        raise ValueError(name)
    torch.set_num_threads(2)
    if c.digest(c.corpus) != 'c35d3073eeba70f22a2e08a50202b53eb95466e3e9f1f2702f6f9b3f96fd8718':
        raise ValueError('wrong corpus')
    dest = c.work/'curve'/name
    dest.mkdir(parents=True, exist_ok=True)
    with c.corpus.open('rb') as f:
        data = torch.frombuffer(bytearray(f.read(c.start+c.size+4096)), dtype=torch.uint8).cuda()
        f.seek(110_000_000-1024)
        val = torch.frombuffer(bytearray(f.read(129*1024+1)), dtype=torch.uint8).cuda()

    def save(model, seed, step):
        state = {k:v for k,v in model.state_dict().items() if k != 'lookahead'}
        torch.save(state, dest/f'{step}-{seed}.pt')

    for seed in ((only_seed,) if only_seed else (1, 2)):
        if not all((dest/f'{p}-{seed}.pt').exists() for p in points):
            c.fit(data[:c.start], seed, name != 'baseline', extra_steps=3000,
                  checkpoint=save, depth=name in ('depth', 'warmdepth'),
                  stop_loss=1000 if name == 'warmdepth' else None)
    if only_seed:
        return
    models = [c.network.GPT().cuda().eval() for _ in range(2)]
    report = {}
    for step in points:
        for i, model in enumerate(models, 1):
            model.load_state_dict(torch.load(dest/f'{step}-{i}.pt', weights_only=True))
        report[step] = dict(validation_bpb=validate(models, val))
        if step in coded:
            path = dest/str(step)
            path.mkdir(exist_ok=True)
            result = c.measure(models, data, path)
            report[step].update(payload=result['out_bytes'], test_bpb=result['gpt_bpb'])
            if step == 1500 and name in ('baseline', 'laminar'):
                report[step]['original_match'] = c.digest(path/'wire') == c.digest(c.work/name/'wire')
        (dest/'curve.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
