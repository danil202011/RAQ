"""Fit a small, portable RAQ2 context model from a raw training prefix."""
import argparse
import sys

import torch

from raq2.codebooks import convex_water_filling, get_lloyd_max
from raq2.meta_controller import analyze_tensor
from raq2.transforms import fit_pca_basis


def fit(data, static=False):
    ids = torch.tensor(list(data), dtype=torch.long)
    counts = torch.bincount(ids[:-1] * 256 + ids[1:], minlength=65536).view(256, 256)
    # Square-root probabilities give Euclidean distances a Hellinger interpretation.
    profiles = torch.cat([torch.nn.functional.normalize(c.float().sqrt(), dim=1)
                          for c in (counts, counts.T)], dim=1)
    mu, basis, _ = fit_pca_basis(profiles[ids[::max(1, len(ids) // 4096)]])
    z = (profiles - mu) @ basis[:, :4]
    x = z[ids]
    a = ((x[1:] * x[:-1]).sum(0) / x[:-1].square().sum(0).clamp_min(1e-8)).clamp(-.98, .98)
    var = (x[1:] - a * x[:-1]).var(0, unbiased=False).clamp_min(1e-8)
    dist = analyze_tensor(x).dist
    bits = convex_water_filling(var, 1, dist)
    print(f"AR={a.tolist()} variance={var.tolist()} {dist=} {bits=}", file=sys.stderr)

    def signed(v):
        return bytes((v.round().clamp(-127, 127).long().flatten() + 128).tolist())

    # Whiten for radial scaling. Retain relative variances for the prediction gate.
    yield signed(16 * z / var.sqrt())
    yield signed(128 * a if not static else torch.zeros_like(a))
    yield bytes((255 * var / var.max()).round().clamp_min(1).long().tolist())
    yield bytes(bits)
    for b in bits:
        centers, _, _ = get_lloyd_max(b, dist)
        yield signed(32 * centers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true", help="disable AR feedback")
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw = sys.stdin.buffer.read(1 << 20)
    if len(raw) < 4096:
        raise SystemExit("Supply at least 4096 bytes of training text")
    sys.stdout.buffer.write(b"".join(fit(raw, args.static)))
