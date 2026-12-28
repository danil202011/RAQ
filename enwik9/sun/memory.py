"""Causal quantized context memory over frozen cutoff models."""
import json
import sys
import os
import torch
from torch import nn
from torch.nn import functional as F
from raq2.codebooks import get_lloyd_max
from . import cut100 as c
from .convergence import validate

continuous = os.getenv('CONTINUOUS') == '1'
dest = c.work/'curve'/('continuous' if continuous else 'memory')
base = c.work/'curve/baseline'


class Memory(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.gpt = c.network.GPT().cuda()
        self.gpt.load_state_dict(torch.load(base/f'4500-{seed}.pt', weights_only=True))
        self.gpt.requires_grad_(False).eval()
        self.planes = nn.Linear(128, 64, bias=False)
        self.gate = nn.Linear(128, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)
        self.sharpness = nn.Parameter(torch.tensor(3.))
        centers, edges, _ = get_lloyd_max(2, 'gaussian')
        self.register_buffer('centers', centers)
        self.register_buffer('edges', edges)
        self.enabled = True
        self.quantized = not continuous

    @torch.no_grad()
    def features(self, x):
        g = self.gpt
        h = g.emb(x)
        for block in g.blocks:
            h = block(h, g.cs)
        h = g.nf(h)
        return h, g.head(h)

    def forward(self, x, queries=None):
        h, logits = self.features(x)
        if not self.enabled:
            return logits
        z = F.layer_norm(self.planes(h).float(), (64,))
        if self.quantized:
            q = self.centers[torch.bucketize(z, self.edges)]
            z = q + (z-z.detach())  # straight-through gradient
        z = F.normalize(z, dim=-1)
        # Key j can reveal x[j+1] only after that byte has been observed.
        t = torch.arange(1, x.shape[1], device=x.device) if queries is None else queries
        scores = (z[:, t] @ z[:, :-1].transpose(1, 2)).float()
        mask = torch.arange(x.shape[1]-1, device=x.device)[None, :] >= t[:, None]
        scores = scores * self.sharpness.clamp(1, 5).exp()
        attn = scores.masked_fill(mask, -torch.inf).softmax(-1)
        gate = self.gate(h[:, t]).float().sigmoid()
        if queries is not None:
            # Training only needs probability assigned to the true next byte.
            y = x[:, t+1]
            hits = (x[:, None, 1:] == y[:, :, None])
            recalled = (attn*hits).sum(-1, keepdim=True)
            prior = logits[:, t].float().softmax(-1).gather(-1, y.unsqueeze(-1))
            return -torch.lerp(prior, recalled, gate).clamp_min(1e-30).log().mean()
        with torch.autocast('cuda', enabled=False):
            recalled = attn @ F.one_hot(x[:, 1:], 256).float()
            prior = logits[:, 1:].float().softmax(-1)
            mixed = torch.lerp(prior, recalled, gate).clamp_min(1e-30).log()
        return torch.cat([logits[:, :1].float(), mixed], dim=1)


@torch.no_grad()
def check(model, data):
    x = data[:4096].view(2, 2048).long()
    changed = x.clone()
    changed[:, 1024:] = (changed[:, 1024:]+1)%256
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model.enabled = False
        assert torch.equal(model(x), model.gpt(x))
        model.enabled = True
        a, b = model(x), model(changed)
        assert torch.equal(a[:, :1024], b[:, :1024])
        assert not torch.equal(a[:, 1024:], b[:, 1024:])
        t = torch.arange(1, 2047, 17, device='cuda')
        torch.testing.assert_close(model(x, t), F.cross_entropy(
            a[:, t].flatten(0, 1), x[:, t+1].flatten()), atol=1e-4, rtol=1e-4)
    print('causality, disabled baseline and target-probability checks passed')


def fit(seed, data):
    torch.manual_seed(seed)
    model = Memory(seed).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=.003, fused=True)
    offsets = torch.arange(2048, device='cuda')
    assert torch.isfinite(model.sharpness)
    check(model, data)
    for step in range(1500):
        batch = data[torch.randint(len(data)-2047, (2, 1), device='cuda')+offsets].long()
        t = torch.randint(1, 2047, (128,), device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(batch, t)
        loss.backward()
        opt.step()
        if (step+1)%500 == 0:
            print(step+1, loss.item(), model.sharpness.exp().item())
    assert torch.isfinite(model.sharpness)
    check(model, data)
    torch.save({k:v for k,v in model.state_dict().items() if not k.startswith('gpt.')},
               dest/f'{seed}.pt')


def run():
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=True, parents=True)
    if c.digest(c.corpus) != 'c35d3073eeba70f22a2e08a50202b53eb95466e3e9f1f2702f6f9b3f96fd8718':
        raise ValueError('wrong transformed corpus')
    data = torch.from_file(str(c.corpus), size=110_200_000, dtype=torch.uint8).cuda()
    if len(sys.argv)>1:
        fit(int(sys.argv[1]), data[:c.start])
        return
    models = []
    for seed in (1, 2):
        m = Memory(seed).cuda().eval()
        m.load_state_dict({**m.state_dict(), **torch.load(dest/f'{seed}.pt', weights_only=True)})
        check(m, data)
        models.append(m)
    val = data[110_000_000-1024:110_000_000+128*1024+1]
    report = {}
    for mode in (('continuous',) if continuous else ('off', 'quantized', 'continuous')):
        for m in models:
            m.enabled = mode != 'off'
            m.quantized = mode == 'quantized'
        path = dest/mode
        path.mkdir(exist_ok=True)
        result = c.measure(models, data, path)
        result['validation_bpb'] = validate(models, val)
        if mode == 'off':
            assert c.digest(path/'wire') == c.digest(base/'4500/wire')
        report[mode] = result
        (dest/'comparison.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
