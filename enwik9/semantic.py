"""Hierarchical binary planes for conditioning a lossless byte model."""
import argparse
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

BLOCK = 256
SPAN = 64
WIDTH = 64
GLOBAL = 8
LOCAL = 2
MODES = ('base', 'fixed', 'adaptive', 'prior')


def binary(x):
    # Hard signs in both passes, straight-through gradient inside [-1,1].
    soft = x.clamp(-1, 1)
    return (torch.where(x >= 0, 1., -1.) - soft).detach() + soft


class Concepts(nn.Module):
    def __init__(self, adaptive):
        super().__init__()
        self.adaptive = adaptive
        self.embedding = nn.Embedding(256, 32)
        self.encoder = nn.Sequential(
            nn.Conv1d(32, WIDTH, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(WIDTH, WIDTH, 5, stride=2, padding=2), nn.GELU(),
            nn.AvgPool1d(SPAN // 4))
        self.norm = nn.LayerNorm(WIDTH)
        self.gnorm = nn.BatchNorm1d(GLOBAL, affine=False)
        self.qnorm = nn.BatchNorm1d(LOCAL, affine=False)
        self.global_plane = nn.Parameter(torch.randn(GLOBAL, WIDTH))
        self.local_plane = nn.Parameter(torch.randn(LOCAL, WIDTH))
        if adaptive:
            self.rotate = nn.Linear(GLOBAL, LOCAL * WIDTH, bias=False)

    def geometry(self, g):
        # The decoder can orient all local planes from the coarse bits alone.
        u = self.local_plane.expand(len(g), -1, -1)
        if self.adaptive:
            u = u + self.rotate(g).view_as(u)
        return F.normalize(u, dim=-1)

    def encode(self, y):
        h = self.norm(self.encoder(self.embedding(y).transpose(1, 2)).transpose(1, 2))
        v = F.normalize(self.global_plane, dim=-1)
        g = binary(self.gnorm(h.mean(1) @ v.T))
        residual = h - (g @ v)[:, None]
        projections = residual @ self.geometry(g).transpose(1, 2)
        offsets = binary(self.qnorm(projections.transpose(1, 2)).transpose(1, 2))
        return torch.cat((g, offsets.flatten(1)), 1)

    def reconstruct(self, codes):
        g = codes[:, :GLOBAL]
        q = codes[:, GLOBAL:].reshape(len(g), BLOCK // SPAN, LOCAL)
        u = self.geometry(g)
        coarse = g @ F.normalize(self.global_plane, dim=-1)
        # Two Jacobi-style residual corrections for the local plane constraints.
        # Similar adjacent offset vectors have stronger elastic links.
        links = .15 * (1 + (q[:, 1:] * q[:, :-1]).mean(-1, keepdim=True))
        x = q @ u
        for _ in range(2):
            force = (q - x @ u.transpose(1, 2)) @ u
            edge = links * (x[:, 1:] - x[:, :-1])
            x = x + .5 * (force + F.pad(edge, (0, 0, 0, 1))
                          - F.pad(edge, (0, 0, 1, 0)))
        return coarse[:, None] + x


class ByteModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.embed = nn.Embedding(257, WIDTH)
        self.gru = nn.GRU(WIDTH, 128, batch_first=True)
        self.out = nn.Linear(128, 256)
        self.prior = mode == 'prior'
        self.concepts = Concepts(mode in ('adaptive', 'prior')) if mode != 'base' else None

    def condition(self, codes):
        if self.concepts is None:
            return None
        return self.concepts.reconstruct(codes).repeat_interleave(SPAN, dim=1)

    def forward(self, y):
        if self.prior:
            history, y = y.split(BLOCK, dim=1)
        x = self.embed(F.pad(y[:, :-1], (1, 0), value=256))
        codes = None
        if self.concepts is not None:
            codes = self.concepts.encode(history if self.prior else y)
            x = x + self.condition(codes)
        return self.out(self.gru(x)[0]), None if self.prior else codes


def rate(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.flatten()) / math.log(2)


@torch.no_grad()
def evaluate(model, test):
    total = 0.
    symbols = []
    for y in test.split(32):
        logits, codes = model(y)
        total += rate(logits, y[:, -BLOCK:]).item() * len(y) * BLOCK
        if codes is not None:
            symbols.append(codes)
    residual = total / (len(test) * BLOCK)
    side = sum(c.numel() for c in symbols) / (len(test) * BLOCK)
    print(f'residual={residual:.5f} codes={side:.5f} total={residual+side:.5f}', flush=True)


def train(args, mode, raw, test):
    torch.manual_seed(42)
    model = ByteModel(mode).to(raw.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    generator = torch.Generator(device=raw.device).manual_seed(7)
    window = 2*BLOCK if model.prior else BLOCK
    if model.prior:
        test = torch.cat((torch.cat((raw[-BLOCK:].long()[None], test[:-1])), test), dim=1)
    offsets = torch.arange(window, device=raw.device)
    start = time.monotonic()
    for i in range(1, args.steps+1):
        ids = torch.randint(len(raw)-window+1, (args.batch, 1), device=raw.device,
                            generator=generator)
        y = raw[ids+offsets].long()
        opt.zero_grad(set_to_none=True)
        logits, _ = model(y)
        loss = rate(logits, y[:, -BLOCK:])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if i % 500 == 0 or i == args.steps or i == 100:
            print(mode, i, round(time.monotonic()-start, 1), end=' ')
            evaluate(model.eval(), test)
            model.train()
    torch.save(model.cpu().state_dict(), args.output / f'{mode}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with args.source.open('rb') as f:
        raw = torch.frombuffer(bytearray(f.read(8 << 20)), dtype=torch.uint8)
        test = torch.frombuffer(bytearray(f.read(1 << 17)), dtype=torch.uint8)
    if len(test) != 1 << 17:
        parser.error('expected 8 MiB + 128 KiB or more')
    for mode in args.modes:
        train(args, mode, raw.to(args.device), test.to(args.device).long().view(-1, BLOCK))


if __name__ == '__main__':
    main()
