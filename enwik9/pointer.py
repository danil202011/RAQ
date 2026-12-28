"""Online next-plane prediction from reconstructed RAQ sheets."""
import argparse
from pathlib import Path

import torch

from .concept_fit import OFFSETS, TRAIN
from .search import COUNT, DIM, NULL, fit_sheets, online, retrieve, savings


class Pointer:
    """Four recent successors per plane plus an optional int8 linear predictor."""
    def __init__(self):
        self.links = torch.full((COUNT, 4), COUNT, dtype=torch.uint8)
        self.weights = torch.zeros(COUNT, DIM, dtype=torch.int8)

    def update(self, source, state, destination):
        # Both endpoints have been decoded before this update.
        row = self.links[source]
        self.links[source] = torch.roll(row, 1)
        self.links[source, 0] = destination
        p = self.distribution(state)
        p[destination] -= 1
        delta = (4 * p[:, None] * state).round().short()
        self.weights.copy_((self.weights.short()-delta).clamp(-127, 127))

    def distribution(self, state):
        return ((self.weights.float() @ state)/32).softmax(0)

    def lookup(self, source, state):
        row = self.links[source].long()
        counts = row.bincount(minlength=COUNT+1)[:COUNT].float()
        p = self.distribution(state)
        # One pseudo-observation from the plane decoder on a cold lookup.
        return counts, p, (counts + p)/(counts.sum()+1)


def replay(ids, states, costs, *, routes=None):
    pointer = Pointer() if routes is None else None
    # Read each destination's own action history, as opposed to the direct
    # baseline which indexes continuation losses by the source plane.
    diffs = costs.double()-costs[:, NULL:].double()
    memory = torch.zeros(COUNT, NULL+1, dtype=torch.double)
    hits = torch.zeros(COUNT)
    recent = torch.zeros(NULL+1, dtype=torch.double)
    state = (states / states.square().mean(1, keepdim=True).sqrt().clamp_min(.01)).clamp(-3, 3)
    width = 5 if routes is None else len(routes.names)
    predictions = torch.full((len(ids), width), NULL, dtype=torch.long)
    guesses = torch.full_like(predictions, -1)
    for i in range(len(ids)-1):
        key = ids[i].item()
        if i and routes is None:
            pointer.update(ids[i-1].item(), state[i-1], key)
        recent += diffs[i]
        if i >= 128:
            recent -= diffs[i-128]
        prior = recent / min(i+1, 128)
        decay = min(1., 31/max(1., hits[key].item()))
        memory[key] = decay*memory[key]+diffs[i]
        hits[key] = decay*hits[key]+1
        values = (memory+8*prior)/(hits[:, None]+8)
        if routes is not None:
            choices = routes.observe(key, state[i])
        else:
            counts, linear, hybrid = pointer.lookup(key, state[i])
            stay = torch.zeros(COUNT)
            stay[key] = 1
            ring = counts/counts.sum() if counts.sum() else stay
            hard = torch.zeros_like(linear)
            hard[linear.argmax()] = 1
            choices = torch.stack((stay, ring, linear, hybrid, hard))
        predictions[i+1] = (choices.double() @ values).argmin(1)
        guesses[i+1] = choices.argmax(1)
    return predictions, guesses


def compare(x, costs, warmup=1024):
    bank = fit_sheets(x[:warmup])
    labels, states = retrieve(x, bank, return_states=True)
    ids = labels['rerank']
    actions, guesses = replay(ids, states, costs)
    recent, direct = online(ids, costs)
    def gain(a):
        return savings(costs[warmup:], a[warmup:])
    raw_actions, _ = replay(ids, (x-bank[0]) @ bank[1], costs)
    result = {'recent': gain(recent), 'direct': gain(direct), 'raw': gain(raw_actions[:, 2])}
    for name, a in zip(('stay','ring','linear','hybrid','hard'), actions.T):
        result[name] = gain(a)
    accuracy = (guesses[warmup:] == ids[warmup:, None]).float().mean(0)
    return result, accuracy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('--embeddings', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = torch.load(args.features, weights_only=True)
    x = torch.load(args.embeddings, weights_only=True) if args.embeddings else data['gru']
    total = {}
    single = len(data['costs']) == 4096
    if len(x) != len(data['costs']):
        parser.error('representation and cost lengths must match')
    for i, offset in enumerate(('holdout',) if single else OFFSETS):
        start = 0 if single else TRAIN + 4096*i
        sl = slice(start, start+4096)
        result, accuracy = compare(x[sl], data['costs'][sl])
        for k, v in result.items():
            total[k] = total.get(k, 0.) + v
        print(offset, {k: round(v, 1) for k,v in result.items()}, accuracy, flush=True)
    print('estimated bytes saved', total)
