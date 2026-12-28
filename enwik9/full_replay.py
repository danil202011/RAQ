"""Bounded-window replay of the two adaptive transition rules on enwik9."""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit

from .search import COUNT, DIM, RANK, SHORTLIST, NULL, fit_sheets
from .semantic import BLOCK

WARM = 1024
MIB = 1 << 20


@njit(cache=True)
def reconstruct(z, centers, tangent, shortlist):
    """Same causal rerank as search.retrieve, using I - T T^T for the normal."""
    labels = np.zeros(len(z), np.int64)
    states = np.empty_like(z)
    anchor = np.empty(DIM, np.float32)
    estimate = np.empty(DIM, np.float32)
    for i in range(len(z)):
        prev = states[i-1] if i else z[0]
        change = z[i]-z[max(0, i-1)]
        gate = .6/(1 + np.sum(change**2)/DIM) if i else 0.
        for j in range(DIM):
            anchor[j] = (z[i,j]+gate*prev[j])/(1+gate)
        best = np.inf
        for key in shortlist[i]:
            for j in range(DIM):
                estimate[j] = anchor[j]-centers[key,j]
            # Subtract projection onto the tangent columns.
            for k in range(RANK):
                dot = 0.
                for j in range(DIM):
                    dot += tangent[key,j,k]*(anchor[j]-centers[key,j])
                for j in range(DIM):
                    estimate[j] -= dot*tangent[key,j,k]
            cost = .1 if i and key != labels[i-1] else 0.
            for j in range(DIM):
                estimate[j] = anchor[j]-5/(6+gate)*estimate[j]
                cost += (estimate[j]-z[i,j])**2
                if i:
                    cost += .45*(estimate[j]-prev[j]-change[j])**2
            if cost < best:
                best = cost
                labels[i] = key
                states[i] = estimate
    return labels, states


@njit(cache=True)
def route(labels, state, tangent, costs, reduced):
    """One predictor at a time. Never access a cost before its action is set."""
    width = RANK if reduced else DIM
    weights = np.zeros((COUNT, width), np.int8)
    memory = np.zeros((COUNT, NULL+1))
    hits = np.zeros(COUNT)
    recent = np.zeros(NULL+1)
    probs = np.zeros(COUNT)
    features = np.zeros((COUNT, width), np.float32)
    predictions = np.full(len(labels), NULL, dtype=np.uint8)
    for i in range(len(labels)-1):
        key = labels[i]
        # Train on the previous prediction only after this plane is known.
        if i:
            for k in range(COUNT):
                err = (1. if key == k else 0.)-probs[k]
                for j in range(width):
                    w = weights[k,j] + np.rint(4*err*features[k,j])
                    weights[k,j] = max(-127, min(127, w))
        decay = min(1., 31/max(1., hits[key]))
        hits[key] = decay*hits[key]+1
        for j in range(NULL+1):
            delta = costs[i,j]-costs[i,NULL]
            recent[j] += delta
            if i >= 128:
                recent[j] -= costs[i-128,j]-costs[i-128,NULL]
            memory[key,j] = decay*memory[key,j]+delta
        # The previous state suffices to regenerate the features in deployment.
        for k in range(COUNT):
            score = 0.
            for j in range(width):
                if reduced:
                    dot = 0.
                    for d in range(DIM):
                        dot += state[i,d]*tangent[k,d,j]
                    features[k,j] = dot
                else:
                    features[k,j] = state[i,j]
                score += weights[k,j]*features[k,j]
            probs[k] = score/32
        top = probs.max()
        for k in range(COUNT):
            probs[k] = np.exp(probs[k]-top)
        probs /= probs.sum()
        best = np.inf
        for j in range(NULL+1):
            value = 0.
            prior = 8*recent[j]/min(i+1, 128)
            for k in range(COUNT):
                value += probs[k]*(memory[k,j]+prior)/(hits[k]+8)
            if value < best:
                best = value
                predictions[i+1] = j
    return predictions


def actions(x, costs):
    bank, tangent = fit_sheets(x[:WARM], with_tangents=True)
    mean, basis, centers, _ = bank
    z = ((x-mean) @ basis).contiguous()
    candidates = []
    for query in z.split(256):
        delta = query[:, None]-centers
        proj = torch.einsum('nkd,kdr->nkr', delta, tangent)
        distance = delta.square().sum(-1)-.85*proj.square().sum(-1)
        candidates.append(distance.topk(SHORTLIST, largest=False).indices)
    tangent = tangent.contiguous().numpy()
    ids, states = reconstruct(z.numpy(), centers.numpy(), tangent,
                              torch.cat(candidates).numpy())
    states = torch.from_numpy(states)
    state = (states/states.square().mean(1, keepdim=True).sqrt().clamp_min(.01)).clamp(-3,3)
    return np.stack([route(ids, state.numpy(), tangent, costs.numpy(), reduced)
                     for reduced in (False, True)], 1)


def run(folder, output, size, wait):
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    total = np.zeros(3)
    past = None
    start = time.monotonic()
    blocks = 0
    wins = 0
    for i in range((size+MIB-1)//MIB):
        path = folder / f'{i:04}.pt'
        deadline = time.monotonic()+wait
        while not path.exists() and time.monotonic()<deadline:
            time.sleep(2)
        data = torch.load(path, weights_only=True, map_location='cpu')
        costs = data['costs']
        n = len(costs)
        if n*BLOCK != min(size-i*MIB, MIB):
            raise ValueError(f'wrong trace length at {i}')
        if past is None:
            current = data
        else:
            current = {k: torch.cat((past[k], data[k])) for k in data}
        selected = actions(current['gru'], current['costs'])[-n:]
        if past is None:
            selected[:WARM] = NULL
        past = {k: v[-WARM:].clone() for k,v in current.items()}
        picked = costs.numpy()[np.arange(n)[:,None], selected]
        bits = np.array([costs[:,NULL].double().sum().item(), *picked.sum(0, dtype=np.float64)])
        wins += int(bits[2] < bits[1])
        total += bits
        blocks += n
        tmp = output / f'{i:04}.tmp'
        selected.tofile(tmp)
        tmp.replace(tmp.with_suffix('.bin'))
        report = dict(bytes=blocks*BLOCK, estimated_bytes=(total/8).tolist(),
                      windows=i+1, tangent_wins=wins, seconds=round(time.monotonic()-start, 2),
                      rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (output/'summary.json').write_text(json.dumps(report, indent=2))
        if i == 0 or i % 50 == 49 or blocks*BLOCK == size:
            print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', type=int, default=10**9)
    parser.add_argument('--wait', type=int, default=120)
    args = parser.parse_args()
    run(args.folder, args.output, args.size, args.wait)
