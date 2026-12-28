"""Batched experiments on disjoint suffix evidence and conditional hyperplanes."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Packed keys fit signed int64 even when the upper endpoint is 256.
ORDERS = (0, 1, 2, 3, 4, 5, 6)
D = len(ORDERS)


def contexts(raw):
    # First six symbols are supplied by the preceding block.
    windows = raw.unfold(0, D, 1)
    shifts = torch.arange(5, -1, -1, device=raw.device) * 8
    return (windows[:, :-1].long() << shifts).sum(1), windows[:, -1].long()


class Index:
    """Frozen reference block, shared by encoder and decoder."""
    def __init__(self, raw):
        ctx, y = contexts(raw)
        self.rows = [((self.key(ctx, k)) + y).sort().values for k in ORDERS]

    @staticmethod
    def key(ctx, k):
        return (ctx & ((1 << (8 * k)) - 1)) << 8

    def counts(self, ctx, prefix, shift):
        # Only the preceding bits of the current byte enter the query.
        width = 1 << shift
        start = prefix << (shift + 1)
        limits = torch.stack((start, start + width, start + 2 * width), -1)
        nested = torch.stack([
            torch.searchsorted(row, self.key(ctx, k)[..., None] + limits).diff(dim=-1)
            for k, row in enumerate(self.rows)], -2)
        # Each occurrence contributes at its longest matching suffix only.
        return torch.cat((nested[..., :-1, :] - nested[..., 1:, :],
                          nested[..., -1:, :]), -2).float()

    def examples(self, raw):
        ctx, y = contexts(raw)
        s = torch.arange(7, -1, -1, device=y.device)[None, :]
        batches = [self.counts(c[:, None], t[:, None] >> (s+1), s)
                   for c, t in zip(ctx.split(8192), y.split(8192))]
        return torch.cat(batches).flatten(0, 1), ((y[:, None] >> s) & 1).flatten().float()


def evidence(c):
    a, b = c.unbind(-1)
    n = a + b
    m = (b + .25).log() - (a + .25).log()
    return n, m


class Predictor(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode in ('graph', 'both'):
            self.edges = nn.Parameter(torch.zeros(D, 3))
        if mode in ('plane', 'both', 'fixed'):
            # One affine readout per plane. A learned mixture chooses the
            # orientation and offset from available support and agreement.
            self.planes = nn.Linear(2*D, 8)
            self.configure = nn.Sequential(nn.Linear(2*D, 24), nn.SiLU(),
                                           nn.Linear(24, 8))

    def forward(self, c):
        n, m = evidence(c)
        support = n.log1p()
        # Deepest observed suffix, or zero logit if the prefix was unseen.
        depth = ((n > 0) * torch.arange(D, device=c.device)).amax(-1, keepdim=True)
        z = m.gather(1, depth).squeeze(1)
        if self.mode == 'interpolate':
            p = .5
            for j in ORDERS:
                p = (c[:, j, 1] + p) / (n[:, j] + 1)
            return torch.logit(p, eps=1e-7)
        if self.mode in ('graph', 'both'):
            # Schur elimination of the left endpoint of a quadratic chain.
            # Precision is capped to avoid letting large low orders dominate.
            z, precision = 0., 1.
            for j in ORDERS:
                bias, rate, cut = self.edges[j].unbind()
                disagreement = (m[:, j] - z).abs()
                link = F.softplus(bias + rate * support[:, j]
                                  - F.softplus(cut)*disagreement) + .01
                transported = precision * link / (precision + link)
                weight = support[:, j].clamp(max=8)
                precision = weight + transported
                z = (weight*m[:, j] + transported*z) / precision
        if self.mode in ('plane', 'both', 'fixed'):
            features = torch.cat((m, m.sign()), -1)
            local = torch.cat((support, (m-z[:, None]).abs()), -1)
            scores = self.planes(features)
            if self.mode == 'fixed':
                return z + scores.mean(-1)
            return z + (self.configure(local).softmax(-1) * scores).sum(-1)
        return z


def train(mode, examples, epochs):
    c, y = examples
    torch.manual_seed(42)
    model = Predictor(mode).to(y.device)
    if list(model.parameters()):
        opt = torch.optim.AdamW(model.parameters(), lr=.015)
        for _ in range(epochs):
            for idx in torch.randperm(y.numel(), device=y.device).split(16384):
                opt.zero_grad()
                F.binary_cross_entropy_with_logits(model(c[idx]), y[idx]).backward()
                opt.step()
    return model.eval()


@torch.no_grad()
def frequencies(model, c):
    return (model(c).sigmoid()*65536).round().clamp(1, 65535).long()


def encode(freq, bits):
    low, high = 0, 0xffffffff
    out = bytearray()
    for p, bit in zip(freq, bits, strict=True):
        mid = low + ((high-low)*p >> 16)
        if bit:
            high = mid
        else:
            low = mid+1
        while low >> 24 == high >> 24:
            out.append(low >> 24)
            low = (low << 8) & 0xffffffff
            high = ((high << 8) & 0xffffffff) | 255
    return bytes(out) + low.to_bytes(4, 'big')


@torch.no_grad()
def causal_codec(model, index, history, size, *, source=None, payload=None):
    """Serial reference for checking one CPU model with fixed inference shape."""
    if (source is None) == (payload is None):
        raise ValueError('supply source or payload')
    decoding = payload is not None
    if decoding:
        if len(payload) < 4:
            raise ValueError('short payload')
        code = int.from_bytes(payload[:4], 'big')
        pos = 4
    low, high = 0, 0xffffffff
    result = bytearray()
    ctx = int.from_bytes(history[-6:], 'big')
    for i in range(size):
        prefix = 0
        for shift in range(7, -1, -1):
            c = index.counts(torch.tensor([ctx]), torch.tensor([prefix]), shift)
            p = frequencies(model, c).item()
            mid = low + ((high-low)*p >> 16)
            bit = int(code <= mid) if decoding else (source[i] >> shift) & 1
            prefix = 2*prefix + bit
            if bit:
                high = mid
            else:
                low = mid+1
            while low >> 24 == high >> 24:
                if decoding:
                    if pos >= len(payload):
                        raise ValueError('truncated payload')
                    code = ((code << 8) & 0xffffffff) | payload[pos]
                    pos += 1
                else:
                    result.append(low >> 24)
                low = (low << 8) & 0xffffffff
                high = ((high << 8) & 0xffffffff) | 255
        ctx = ((ctx << 8) | prefix) & ((1 << 48)-1)
        if decoding:
            result.append(prefix)
    if decoding:
        if code != low or pos != len(payload):
            raise ValueError('invalid termination')
    else:
        result.extend(low.to_bytes(4, 'big'))
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--reference', type=int, default=1 << 20)
    parser.add_argument('--size', type=int, default=1 << 17)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--verify', type=int, default=0,
                        help='round-trip this many test bytes with serial CPU inference')
    args = parser.parse_args()
    torch.set_num_threads(4)
    r, n = args.reference, args.size
    with args.file.open('rb') as f:
        f.seek(args.offset)
        raw = torch.tensor(list(f.read(r+2*n)), dtype=torch.uint8, device=args.device)
    if len(raw) != r+2*n or r < D or n < 1:
        parser.error('insufficient data')
    print(args, flush=True)
    index = Index(raw[:r])
    fit = index.examples(raw[r-6:r+n])
    test, y = index.examples(raw[r+n-6:])
    bits = y.tolist()
    if not 0 <= args.verify <= n:
        parser.error('verify must be in [0,size]')
    if args.verify:
        cpu_index = Index(raw[:r].cpu())
        history = bytes(raw[r+n-6:r+n].tolist())
        target = bytes(raw[r+n:r+n+args.verify].tolist())
    for mode in ('longest', 'interpolate', 'graph', 'fixed', 'plane', 'both'):
        model = train(mode, fit, args.epochs)
        freq = torch.cat([frequencies(model, c) for c in test.split(32768)])
        packed = encode(freq.tolist(), bits)
        if args.verify:
            model.cpu()
            stream = causal_codec(model, cpu_index, history, len(target), source=target)
            restored = causal_codec(model, cpu_index, history, len(target), payload=stream)
            if restored != target:
                raise RuntimeError(f'{mode} round trip failed')
        print(mode, len(packed), f'{8*len(packed)/n:.5f} bpb', flush=True)


if __name__ == '__main__':
    main()
