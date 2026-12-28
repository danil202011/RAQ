"""Learn directional coordinates on the existing RAQ sheet normals."""
import argparse
from pathlib import Path

import torch

from .concept_fit import OFFSETS, TRAIN
from .pointer import replay
from .search import COUNT, RANK, fit_sheets, retrieve, savings


class Directions:
    """Each column of U carries an incoming or outgoing signed coefficient.

    The test harness evaluates both one-way variants and their combination.
    They share updates but a one-way implementation needs just its own table.
    """
    names = ('incoming', 'outgoing', 'both')

    def __init__(self, bank):
        _, _, centers, self.normals = bank
        self.centers = centers / centers.square().mean(1, keepdim=True).sqrt().clamp_min(.01)
        self.centers = self.centers.clamp(-3, 3)
        self.incoming = torch.zeros(COUNT, RANK, dtype=torch.int8)
        self.outgoing = torch.zeros_like(self.incoming)
        self.prev = None

    @staticmethod
    def update(weights, features, probs, target):
        err = -probs
        err[target] += 1
        grad = err[:, None] * features
        if weights.ndim == 1:
            grad = grad.sum(0)
        weights.copy_((weights.short() + (4*grad).round().short()).clamp(-127, 127))

    def observe(self, key, state):
        if self.prev is not None:
            source, previous, pin, pout = self.prev
            self.update(self.incoming, self.normals.transpose(1, 2) @ previous,
                        pin, key)
            self.update(self.outgoing[source], self.centers @ self.normals[source],
                        pout, key)
        # Incoming: each destination tests the current reconstruction against
        # its own learned normal combination. Outgoing: rotate the source's
        # coefficients back to state space and score all destination centers.
        arrival = ((self.normals.transpose(1, 2) @ state)*self.incoming).sum(1)
        departure = self.centers @ (self.normals[key] @ self.outgoing[key].float())
        logits = torch.stack((arrival, departure, (arrival+departure)*.5))
        probs = (logits / 32).softmax(1)
        self.prev = key, state, probs[0], probs[1]
        return probs


def compare(x, costs, warmup=1024):
    bank, tangent = fit_sheets(x[:warmup], with_tangents=True)
    labels, states = retrieve(x, bank, return_states=True)
    ids = labels['rerank']
    actions, guesses = replay(ids, states, costs, routes=Directions(bank))
    ta, tg = replay(ids, states, costs, routes=Directions((*bank[:3], tangent)))
    actions = torch.cat((actions, ta), dim=1)
    guesses = torch.cat((guesses, tg), dim=1)
    ref, top = replay(ids, states, costs)
    actions = torch.cat((ref[:, 2:3], actions), dim=1)
    guesses = torch.cat((top[:, 2:3], guesses), dim=1)
    hits = (guesses[warmup:] == ids[warmup:, None]).float().mean(0)
    gains = [savings(costs[warmup:], a[warmup:]) for a in actions.T]
    return torch.tensor(gains), hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print('offset', 'pointer', *Directions.names, 'tangent-in tangent-out tangent-both', flush=True)
    for path in args.features:
        data = torch.load(path, weights_only=True)
        single = len(data['costs']) == 4096
        results = []
        for i, offset in enumerate((path.stem,) if single else OFFSETS):
            start = 0 if single else TRAIN + i*4096
            sl = slice(start, start+4096)
            gains, hits = compare(data['gru'][sl], data['costs'][sl])
            print(offset, gains.tolist(), 'accuracy', hits.tolist(), flush=True)
            results.append(gains)
        print('estimated bytes saved', torch.stack(results).sum(0).tolist(), flush=True)


if __name__ == '__main__':
    main()
