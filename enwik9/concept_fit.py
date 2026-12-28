"""Fit four encoder-side planes with a frozen shared byte predictor."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .semantic import BLOCK, WIDTH, ByteModel, binary

TRAIN = 8 * 4096
OFFSETS = (100, 250, 500, 750)


def signs(labels):
    bits = torch.arange(4, device=labels.device)
    return 2 * ((labels[:, None] >> bits) & 1).float() - 1


def losses(model, y, bias):
    x = model.embed(F.pad(y[:, :-1], (1, 0), value=256))
    logits = model.out(model.gru(x + bias[:, None])[0])
    return F.cross_entropy(logits.transpose(1, 2), y, reduction='none').sum(1)/math.log(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('vectors', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=Path('enwik9/weights/base.pt'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--control', action='store_true', help='use byte histograms')
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(4)
    device = args.device
    with args.source.open('rb') as f:
        data = bytearray(f.read(8 << 20))
        for offset in OFFSETS:
            f.seek(offset << 20)
            data.extend(f.read(1 << 20))
    y = torch.frombuffer(data, dtype=torch.uint8).view(-1, BLOCK).long().to(device)
    if args.control:
        x = torch.zeros(len(y), 256, device=device)
        x.scatter_add_(1, y, torch.ones_like(y, dtype=torch.float))
        x = (x/BLOCK).sqrt()
    else:
        x = torch.load(args.vectors, weights_only=True).to(device)
    if len(x) != len(y):
        parser.error('reference and vector counts differ')
    mean = x[:TRAIN].mean(0)
    x = x - mean
    model = ByteModel('base')
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.to(device).requires_grad_(False)
    planes = nn.Sequential(nn.Linear(x.size(1), 4, bias=False),
                           nn.BatchNorm1d(4, affine=False)).to(device)
    adapter = nn.Parameter(torch.zeros(4, WIDTH, device=device))
    optimizer = torch.optim.AdamW([*planes.parameters(), adapter], lr=.004)
    for step in range(1500):
        ids = torch.randint(TRAIN, (64,), device=device)
        q = binary(planes(x[ids]))
        cost = losses(model, y[ids], q @ adapter).mean()
        optimizer.zero_grad(set_to_none=True)
        cost.backward()
        optimizer.step()
    planes.eval()
    with torch.no_grad():
        scale = adapter.abs().max()/127
        quant = (adapter/scale).round().to(torch.int8)
        aux = dict(mean=mean.cpu(), planes=planes.cpu().state_dict(),
                   quant=quant.cpu(), scale=scale.cpu())
        q = binary(planes(x[TRAIN:].cpu()))
        ids = ((q > 0) << torch.arange(4)).sum(1)
        aux['direct'] = ids
        costs = score(model, data[TRAIN*BLOCK:], aux, device)
        aux['costs'] = costs
        torch.save(aux, args.output)
        print('bits/block: base, direct before side cost, best before side cost')
        for c, labels in zip(costs.split(4096), ids.split(4096)):
            print(c[:, 16].mean().item(), c[torch.arange(len(c)), labels].mean().item(),
                  c.min(1).values.mean().item())


@torch.inference_mode()
def score(model, raw, aux, device):
    """Search all plane sign patterns and the null predictor at compression."""
    if not raw:
        return torch.empty(0, 17)
    y = torch.frombuffer(bytearray(raw)+bytes(-len(raw) % BLOCK),
                         dtype=torch.uint8).view(-1, BLOCK)
    model.to(device).eval()
    adapter = (aux['quant'].float()*aux['scale']).to(device)
    vectors = signs(torch.arange(16, device=device)) @ adapter
    vectors = F.pad(vectors, (0, 0, 0, 1))
    costs = []
    for batch in y.split(8):
        batch = batch.long().to(device)
        c = losses(model, batch.repeat_interleave(17, 0), vectors.repeat(len(batch), 1))
        costs.append(c.view(len(batch), 17))
    model.cpu()
    return torch.cat(costs).cpu()


if __name__ == '__main__':
    main()
