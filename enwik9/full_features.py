"""Generate bounded-size, restartable blocks of enwik9 evaluation traces."""
import argparse
import math
import resource
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_fit import signs
from .semantic import BLOCK, ByteModel


@torch.inference_mode()
def run(source, out, weights, batch):
    torch.set_num_threads(2)
    model = ByteModel('base')
    model.load_state_dict(torch.load(weights/'base.pt', map_location='cpu', weights_only=True))
    model.cuda().half().eval()
    aux = torch.load(weights/'mini.pt', map_location='cpu', weights_only=True)
    offsets = signs(torch.arange(16)) @ (aux['quant'].float()*aux['scale'])
    offsets = F.pad(offsets, (0, 0, 0, 1)).cuda().half()
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    size = source.stat().st_size
    if size % BLOCK:
        raise ValueError('input must be a whole number of 256-byte blocks')
    done = 0
    with source.open('rb') as f:
        for index in range(math.ceil(size/2**20)):
            path = out/f'{index:04}.pt'
            if path.exists():
                f.seek(2**20, 1)
                continue
            raw = bytearray(f.read(2**20))
            data = torch.frombuffer(raw, dtype=torch.uint8).view(-1, BLOCK).cuda().long()
            states, costs = [], []
            for y in data.split(batch):
                # Query uses exactly the block already decoded. Evaluate every
                # action to update the next block's memory after the fact.
                h, _ = model.gru(model.embed(y))
                states.append(F.normalize(h.float().mean(1)))
                prev = model.embed(F.pad(y[:, :-1], (1, 0), value=256))
                inp = (prev[:, None] + offsets[None, :, None]).flatten(0, 1)
                h, _ = model.gru(inp)
                logits = model.out(h).reshape(-1, 256)
                targets = y[:, None].expand(-1, 17, -1).reshape(-1)
                loss = F.cross_entropy(logits.float(), targets, reduction='none')
                costs.append(loss.view(len(y), 17, BLOCK).sum(2)/math.log(2))
            cost = torch.cat(costs).cpu()
            if not torch.isfinite(cost).all():
                raise ValueError('nonfinite loss')
            tmp = path.with_suffix('.tmp')
            torch.save(dict(gru=torch.cat(states).cpu(), costs=cost), tmp)
            tmp.replace(path)
            done += len(raw)
            if index < 3 or index % 20 == 19 or f.tell() == size:
                print(f.tell(), round(time.monotonic()-start, 2), 'seconds',
                      'GPU allocated', torch.cuda.max_memory_allocated(),
                      'reserved', torch.cuda.max_memory_reserved(),
                      'CPU max RSS KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=Path('enwik9/weights'))
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    run(args.source, args.output, args.weights, args.batch)
