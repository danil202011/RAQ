"""Measure whether a proposed edge predicts the next byte on unseen text."""
import sys
import numpy as np


def probe(data, train):
    # Squared distance between one-hot vectors is 2 on mismatch, 0 otherwise.
    # Estimate an optimal scalar transport on the training prefix, freeze for test.
    y = np.frombuffer(data, dtype=np.uint8)
    prior = np.bincount(y[:train], minlength=256) / train
    for length in (0, 1, 2, 4, 8, 16, 32):
        last = {}
        pairs = []
        for i in range(max(length, 1), len(data)):
            key = data[i-length:i]
            j = last.get(key, i-1 if length == 0 else None)
            if j is not None:
                pairs.append((i, j))
            last[key] = i
        i, j = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        a, b = y[i], y[j]
        dot = prior @ prior
        cross = (a == b) - prior[a] - prior[b] + dot
        xx = 1 - 2 * prior[b] + dot
        yy = 1 - 2 * prior[a] + dot
        fit = i < train
        rho = cross[fit].sum() / max(xx[fit].sum(), 1e-12)
        mask = ~fit
        if not mask.any():
            continue
        residual = yy - 2 * rho * cross + rho**2 * xx
        print(f"{length:2d} coverage={mask.sum()/(len(data)-train):.3f} "
              f"copy={(a[mask]==b[mask]).mean():.3f} rho={rho:.3f} "
              f"energy reduction={1-residual[mask].sum()/yy[mask].sum():.3f}")


if __name__ == "__main__":
    data = sys.stdin.buffer.read(500_000)
    probe(data, len(data) // 2)
