"""Causal RAQ-v1-style sheet retrieval for predicting the following block."""
import argparse
from pathlib import Path

import torch

from .concept_fit import OFFSETS, TRAIN

DIM = 16
RANK = 8
COUNT = 64
SHORTLIST = 6
NULL = 16


def fit_sheets(x, *, with_tangents=False):
    """Fit affine constraints U^T x = tau within each training neighborhood."""
    mean = x.mean(0)
    _, basis = torch.linalg.eigh((x-mean).T @ (x-mean))
    basis = basis[:, -DIM:]
    z = (x-mean) @ basis
    scale = z.square().mean().sqrt().clamp_min(1e-6)
    basis = basis / scale
    z = (x-mean) @ basis
    gen = torch.Generator().manual_seed(7)
    centers = z[torch.randperm(len(x), generator=gen)[:COUNT]]
    for _ in range(15):
        label = torch.cdist(z, centers).argmin(1)
        size = label.bincount(minlength=COUNT)[:, None]
        sums = torch.zeros_like(centers).index_add_(0, label, z)
        centers = torch.where(size > 0, sums / size.clamp_min(1), centers)
    # Low-variance directions constrain each sheet. High-variance tangent
    # directions retain the query's coordinates during reconstruction.
    normals, tangents = [], []
    for i, center in enumerate(centers):
        residual = z[label == i]-center
        _, axes = torch.linalg.eigh(residual.T @ residual)
        normals.append(axes[:, :RANK])
        if with_tangents:
            tangents.append(axes[:, RANK:])
    bank = mean, basis, centers, torch.stack(normals)
    return (bank, torch.stack(tangents)) if with_tangents else bank


def candidates(z, centers, normals):
    delta = z[:, None] - centers
    projected = torch.einsum('nkd,kdr->nkr', delta, normals)
    normal_sq = projected.square().sum(-1)
    point_sq = delta.square().sum(-1)
    distance = normal_sq + .15*(point_sq-normal_sq).clamp_min(0)
    return point_sq.argmin(1), distance.topk(SHORTLIST, largest=False).indices


def retrieve(x, bank, *, return_states=False):
    """Return one assignment per completed block, with no future queries."""
    mean, basis, centers, normals = bank
    z = (x-mean) @ basis
    points, shortlist = zip(*(candidates(b, centers, normals) for b in z.split(1024)))
    shortlist = torch.cat(shortlist)
    # Causal rerank. The observation anchors the unconstrained directions.
    # Solve (I + gate I + 5 U U^T) xhat = x + gate prev + 5 U tau
    # analytically using orthonormal columns, then penalize motion mismatch.
    chosen = torch.empty(len(z), dtype=torch.long)
    states = torch.empty_like(z) if return_states else None
    prev = z[0]
    last = -1
    for t, (query, ids) in enumerate(zip(z, shortlist)):
        u = normals[ids]
        change = query-z[max(0, t-1)]
        gate = .6/(1 + change.square().mean()) if t else 0.
        anchor = (query + gate*prev)/(1+gate)
        delta = (anchor-centers[ids]).unsqueeze(-1)
        normal = u @ (u.transpose(1, 2) @ delta)
        estimate = anchor - (5/(6+gate))*normal.squeeze(-1)
        cost = (estimate-query).square().sum(1)
        if t:
            cost += .45*(estimate-prev-change).square().sum(1) + .1*(ids != last)
        best = cost.argmin()
        prev = estimate[best]
        last = ids[best]
        chosen[t] = last
        if return_states:
            states[t] = prev
    ids = {'centroid': torch.cat(points), 'sheet': shortlist[:, 0], 'rerank': chosen}
    return (ids, states) if return_states else ids


def fit_actions(labels, costs):
    """Learn which of the 16 GRU adjustments or null predicts each continuation."""
    # The retrieval key at t is paired with the cost at t+1.
    diff = costs[1:] - costs[1:, NULL:NULL+1]
    total = diff.new_zeros(COUNT, NULL+1).index_add_(0, labels[:-1], diff)
    return total.argmin(1)


def predict(labels, table):
    # The initial prediction has no preceding block in this slice.
    return torch.cat((labels.new_tensor([NULL]), table[labels[:-1]]))


def savings(costs, actions):
    return float((costs[:, NULL]-costs.gather(1, actions[:, None]).flatten()).double().sum()/8)


def compare(x, costs):
    bank = fit_sheets(x[:TRAIN])
    labels = retrieve(x[:TRAIN], bank)
    tables = {k: fit_actions(v, costs[:TRAIN]) for k, v in labels.items()}
    for offset, chunk, test in zip(OFFSETS, x[TRAIN:].split(4096), costs[TRAIN:].split(4096),
                                   strict=True):
        ids = retrieve(chunk, bank)
        result = {k: savings(test, predict(v, tables[k])) for k, v in ids.items()}
        result['changed'] = (ids['sheet'] != ids['rerank']).float().mean().item()
        print(offset, {k: round(v, 3) for k, v in result.items()}, flush=True)



def online(labels, costs, window=128):
    """Use completed-block costs only. Recompute the same costs on both sides."""
    # At block t, labels[t-1] selects the prediction. Its outcome is known
    # only at t+1. Warm up on the shared prefix, without coding any actions.
    diffs = (costs[:, :NULL] - costs[:, NULL:]).double()
    running = torch.nn.functional.pad(diffs.cumsum(0), (0, 0, 1, 0))
    now = torch.arange(len(costs))
    start = (now-window).clamp_min(0)
    prior = (running[now]-running[start])/(now-start).clamp_min(1)[:, None]
    local = torch.zeros_like(prior)
    for label in labels.unique():
        idx = torch.where(labels[:-1] == label)[0] + 1
        seq = torch.nn.functional.pad(diffs[idx].cumsum(0), (0, 0, 1, 0))
        local[idx] = seq[:-1] - seq[(torch.arange(len(idx))-32).clamp_min(0)]
    def select(data):
        return torch.nn.functional.pad(data, (0, 1)).argmin(1)
    return select(prior), select(local + 8*prior)


def predictive_projection(x, costs, warmup):
    """Fit plane coordinates to predict relative costs of next-block actions."""
    # Ridge fit with a separate intercept (removed when fitting the bank).
    history = x[:warmup-1].double()
    centered = history - history.mean(0)
    target = costs[1:warmup, :NULL].double() - costs[1:warmup, NULL:].double()
    cov = centered.T @ centered
    ridge = cov.trace()/len(cov)
    directions = torch.linalg.solve(cov + ridge*torch.eye(len(cov)),
                                    centered.T @ (target-target.mean(0)))
    return ((x.double()-history.mean(0)) @ directions).float()


def replay(x, costs, warmup=1024, predictive=False):
    # The base GRU handles the first 256 KiB. Fit the bank only after those
    # bytes have been decoded. No vectors, plane IDs or table entries sent.
    if predictive:
        x = predictive_projection(x, costs, warmup)
    labels = retrieve(x, fit_sheets(x[:warmup]))
    result = {}
    for name, assignments in labels.items():
        recent, actions = online(assignments, costs)
        result[name] = savings(costs[warmup:], actions[warmup:])
    result['recent'] = savings(costs[warmup:], recent[warmup:])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('embeddings', type=Path)
    parser.add_argument('--online', action='store_true')
    parser.add_argument('--predictive', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = torch.load(args.features, weights_only=True)
    for name, x in [('GRU', data['gru']), ('MiniLM', torch.load(args.embeddings, weights_only=True))]:
        print(name, 'estimated bytes saved vs base GRU', flush=True)
        if args.online or args.predictive:
            for i, offset in enumerate(OFFSETS):
                start = TRAIN + 4096*i
                sl = slice(start, start+4096)
                result = replay(x[sl], data['costs'][sl], predictive=args.predictive)
                print(offset, {k: round(v, 2) for k, v in result.items()}, flush=True)
        else:
            compare(x, data['costs'])
