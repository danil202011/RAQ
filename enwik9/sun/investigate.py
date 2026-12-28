"""Loss ablations on fresh raw validation bytes, independent of benchmark slices."""
import json
import math
import torch
from torch.nn import functional as F
from .train_laminar import train, network, root, out


@torch.no_grad()
def score(model):
    model.eval().cuda()
    losses, jumps, scales = [], [], []
    hidden = []
    hook = model.nf.register_forward_hook(lambda m, x, y: hidden.append(y))
    with (root/'enwik9').open('rb') as f:
        for offset in (50, 350, 650, 850):
            f.seek(offset << 20)
            data = torch.frombuffer(bytearray(f.read(65536)), dtype=torch.uint8).long().cuda()
            for y in data.view(-1, 128).split(32):
                pred = model(F.pad(y[:, :-1], (1, 0), value=32))
                h = hidden.pop()
                jumps.append(h.diff(dim=1).square().mean())
                scales.append(h.square().mean())
                losses.append(F.cross_entropy(pred.flatten(0, 1), y.flatten()))
    hook.remove()
    return dict(bpb=torch.stack(losses).mean().item()/math.log(2),
                jump_rms=torch.stack(jumps).mean().sqrt().item(),
                hidden_rms=torch.stack(scales).mean().sqrt().item())


def evaluate(name):
    model = network.GPT()
    model.load_state_dict(torch.load(out/f'{name}.pt', weights_only=True, map_location='cpu'))
    result = score(model)
    print(name, result, flush=True)
    return result


if __name__ == '__main__':
    torch.set_num_threads(4)
    results = {}
    for name in ['baseline', 'laminar', 'weak', 'early']:
        path = out/f'{name}.pt'
        if not path.exists():
            if name in ('baseline', 'laminar'):
                raise FileNotFoundError(path)
            torch.save(train(True, .005, name == 'early'), path)
        results[name] = evaluate(name)
        (out/'text-validation.json').write_text(json.dumps(results, indent=2))
