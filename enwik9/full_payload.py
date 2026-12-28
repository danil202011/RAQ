"""Measure actual rANS payload lengths on the three causal action streams.

The interval inversion check uses the same forecast trace. This is a rate
benchmark, not a standalone decoder or a portable archive format.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
import triton
import triton.language as tl
from numba import njit
from torch.nn import functional as F

from .concept_fit import signs
from .semantic import BLOCK, ByteModel


@triton.jit
def _bounds(logits, targets, output, N: tl.constexpr):
    # Integer masses give identical cumulative endpoints for adjacent bytes.
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    scores = tl.load(logits + row*N + cols).to(tl.float32)
    target = tl.load(targets + row).to(tl.int32)
    rel = tl.exp(scores - tl.max(scores, 0))
    mass = (rel * 1048576.0 + 0.5).to(tl.int32)
    total = tl.sum(mass, 0).to(tl.int64)
    below = tl.sum(tl.where(cols < target, mass, 0), 0).to(tl.int64)
    through = below + tl.sum(tl.where(cols == target, mass, 0), 0)
    # Reserve one count for every byte.
    low = target + below*(1048576-N)//total
    high = target + 1 + through*(1048576-N)//total
    tl.store(output + 2*row, low)
    tl.store(output + 2*row + 1, high)


@njit(cache=True)
def measure(bounds, selectors):
    """Emit a byte-renormalized rANS stream and unwind it against all intervals."""
    n = len(selectors)*BLOCK
    buf = np.empty(n*3, np.uint8)
    pos = 0
    state = 1 << 23
    for i in range(n-1, -1, -1):
        row = selectors[i//BLOCK]
        low = int(bounds[row, i%BLOCK, 0])
        freq = int(bounds[row, i%BLOCK, 1])-low
        if freq < 1 or low < 0 or low+freq > (1 << 20):
            raise ValueError('bad CDF')
        while state >= freq << 11:
            buf[pos] = state & 255
            state >>= 8
            pos += 1
        state = (state//freq << 20) + state%freq + low
    size = pos + 4
    if state >= 1 << 32:
        raise ValueError('final state overflow')
    for i in range(n):
        row = selectors[i//BLOCK]
        low = int(bounds[row, i%BLOCK, 0])
        high = int(bounds[row, i%BLOCK, 1])
        slot = state & ((1 << 20)-1)
        if not low <= slot < high:
            raise ValueError('inverse interval mismatch')
        state = (high-low)*(state >> 20) + slot-low
        while state < 1 << 23:
            pos -= 1
            if pos < 0:
                raise ValueError('truncated stream')
            state = (state << 8) | int(buf[pos])
    if pos or state != 1 << 23:
        raise ValueError('bad termination')
    return size


@torch.inference_mode()
def intervals(model, offsets, raw, actions):
    # Predict identical actions on the same input just once.
    y = torch.frombuffer(raw, dtype=torch.uint8).reshape(-1, BLOCK).cuda().long()
    keys = np.arange(len(y))[:, None]*17 + actions
    unique, inverse = np.unique(keys.flatten(), return_inverse=True)
    batches = []
    for group in torch.from_numpy(unique).cuda().split(512):
        targets = y[group//17].contiguous()
        prev = F.pad(targets[:, :-1], (1, 0), value=256)
        x = model.embed(prev) + offsets[group%17, None]
        h, _ = model.gru(x)
        logits = model.out(h).contiguous()
        bounds = torch.empty((*targets.shape, 2), dtype=torch.int32, device='cuda')
        _bounds[(targets.numel(),)](logits, targets, bounds, 256, num_warps=1)
        batches.append(bounds)
    return torch.cat(batches).cpu().numpy(), inverse.reshape(keys.shape)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    model = ByteModel('base')
    model.load_state_dict(torch.load(args.weights/'base.pt', weights_only=True, map_location='cpu'))
    model.cuda().half().eval()
    adapter = torch.load(args.weights/'mini.pt', weights_only=True, map_location='cpu')
    bias = signs(torch.arange(16)) @ (adapter['quant'].float()*adapter['scale'])
    offsets = F.pad(bias, (0, 0, 0, 1)).half().cuda()
    start = time.monotonic()
    total = np.zeros(3, dtype=np.int64)
    with args.source.open('rb') as f, args.output.open('w') as log:
        for i in range(args.windows):
            raw = bytearray(f.read(1 << 20))
            if not raw:
                break
            route = args.routes/f'{i:04}.bin'
            deadline = time.monotonic()+120
            while not route.is_file() and time.monotonic() < deadline:
                time.sleep(2)
            actions = np.fromfile(route, dtype=np.uint8).reshape(-1, 2)
            if len(actions)*BLOCK != len(raw) or actions.max() > 16:
                raise ValueError('invalid route file')
            actions = np.pad(actions, ((0, 0), (1, 0)), constant_values=16)
            bounds, selectors = intervals(model, offsets, raw, actions)
            lengths = [measure(bounds, col.copy()) for col in selectors.T]
            total += lengths
            print(i, *lengths, file=log, flush=True)
            if i < 3 or i%50 == 49 or f.tell() == args.source.stat().st_size:
                print(json.dumps(dict(bytes=f.tell(), payload=total.tolist(),
                      seconds=round(time.monotonic()-start, 2),
                      rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      cuda_allocated=torch.cuda.max_memory_allocated(),
                      cuda_reserved=torch.cuda.max_memory_reserved())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('routes', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=Path('enwik9/weights'))
    parser.add_argument('--windows', type=int, default=954)
    run(parser.parse_args())
