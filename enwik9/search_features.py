"""Measure candidate prediction costs and causal GRU representations."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_fit import OFFSETS, score
from .semantic import BLOCK, ByteModel


@torch.inference_mode()
def collect(source, weights, device, offset=None):
    model = ByteModel('base')
    model.load_state_dict(torch.load(weights/'base.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()
    aux = torch.load(weights/'mini.pt', map_location='cpu', weights_only=True)
    with source.open('rb') as f:
        raw = bytearray(f.read(8 << 20)) if offset is None else bytearray()
        for pos in (OFFSETS if offset is None else [offset]):
            f.seek(pos << 20)
            raw.extend(f.read(1 << 20))
    if len(raw) != (12 if offset is None else 1) << 20:
        raise ValueError('incomplete enwik9')
    states = []
    for y in torch.frombuffer(raw, dtype=torch.uint8).view(-1, BLOCK).split(64):
        h, _ = model.gru(model.embed(y.long().to(device)))
        states.append(F.normalize(h.mean(1)).cpu())
    print('GRU representations ready', flush=True)
    return dict(gru=torch.cat(states), costs=score(model, raw, aux, device))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=Path('enwik9/weights'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--offset', type=int, help='extract a single MiB at this MiB offset')
    args = parser.parse_args()
    torch.save(collect(args.source, args.weights, args.device, args.offset), args.output)
