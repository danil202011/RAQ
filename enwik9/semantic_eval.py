"""Measure the contribution of the learned codes by permuting across blocks."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .semantic import BLOCK, MODES, ByteModel, rate


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('weights', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = torch.frombuffer(bytearray(args.source.read_bytes()), dtype=torch.uint8)
    y = data.view(-1, BLOCK).long()
    for mode in MODES:
        model = ByteModel(mode).eval()
        model.load_state_dict(torch.load(args.weights / (mode+'.pt'), weights_only=True,
                                         map_location='cpu'))
        history = F.pad(y[:-1], (0, 0, 1, 0)) if model.prior else y
        q = None
        if model.concepts:
            q = torch.cat([model.concepts.encode(b) for b in history.split(128)])
            print(mode, 'distinct coarse codes', q[:, :8].unique(dim=0).size(0))
        for shuffle in range(2 if q is not None else 1):
            if shuffle:
                q = q[torch.randperm(len(y), generator=torch.Generator().manual_seed(7))]
            loss = 0.
            for i in range(0, len(y), 64):
                batch = y[i:i+64]
                x = model.embed(F.pad(batch[:, :-1], (1, 0), value=256))
                if q is not None:
                    x += model.condition(q[i:i+64])
                loss += rate(model.out(model.gru(x)[0]), batch).item()*len(batch)
            print(mode, 'shuffled' if shuffle else 'aligned', loss/len(y), flush=True)


if __name__ == '__main__':
    main()
