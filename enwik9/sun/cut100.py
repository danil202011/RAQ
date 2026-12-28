"""First transformed cutoff. Reduced GPT and local native events, upstream mixer."""
import json
import math
import subprocess
import sys
from zipfile import ZipFile

import torch
from torch.nn import functional as F
from .forecast import load
from .production import digest, INITIAL
from .train_laminar import network, root, KailathWebVelocityNet, laminar_path_elbo_terms

network.CTX = 2048
network.NH = 2  # 64 dimensions per head
work = root/'cut100'
enc = root/'sun/encoder'
corpus = enc/'native/run/archive9.cmix.temp'
start = 100_000_000
size = 2 << 20
steps = 1500


def fit(data, seed, regularized, extra_steps=0, checkpoint=None, depth=False, stop_loss=None):
    torch.manual_seed(seed)
    model = network.GPT().cuda()
    model.lookahead = torch.nn.Parameter(model.head.weight.detach().clone())
    groups = [dict(params=[p for p in model.parameters() if (p.ndim >= 2) == decay],
                   weight_decay=.1 if decay else 0.) for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=.0004, betas=(.9, .95), fused=True)
    if regularized:
        hidden = []
        # Each n1 normalizes the residual stream after the preceding block.
        taps = [b.n1 for b in model.blocks[1:]] + [model.nf] if depth else [model.nf]
        hooks = [layer.register_forward_hook(lambda m, x, y: hidden.append(y))
                 for layer in taps]
        with torch.random.fork_rng(devices=[0]):
            velocity = KailathWebVelocityNet(128, 64).cuda()
            aux = torch.optim.AdamW(velocity.parameters(), lr=.002, fused=True)
    positions = torch.arange(2049, device='cuda')
    warm = steps // 10
    for s in range(steps + extra_steps):
        if regularized and s == stop_loss:
            for hook in hooks:
                hook.remove()
            regularized = False
        lr = .0004 * ((s+1)/warm if s < warm else .1+.45*(1+math.cos(math.pi*(s-warm)/(steps-warm))))
        if s >= steps:
            # One additional cosine cycle, preserving the original first 1500 updates.
            lr = .0004 * (.1 + .45 * (1 + math.cos(math.pi * (s-steps)/extra_steps)))
        for group in opt.param_groups:
            group['lr'] = lr
        idx = torch.randint(start-2048, (2, 1), device='cuda')
        batch = data[idx+positions].long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            primary, look = model(batch[:, :-1], multi=True)
            ce = F.cross_entropy(primary.flatten(0, 1), batch[:, 1:].flatten())
            second = F.cross_entropy(look.flatten(0, 1), batch[:, 2:].flatten())
            loss = (ce + .25*second)/1.25
        if regularized:
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(10000+s)
                t = torch.randint(1, 2048, (128,), device='cuda')
                if depth:
                    # Pair adjacent normalized block outputs at identical positions.
                    path = torch.stack([h[:, t].float() for h in hidden])
                    hidden.clear()
                    ctx = path[:-1].detach().flatten(0, 1)
                    target = path[1:].flatten(0, 1)
                else:
                    h = hidden.pop().float()
                    ctx = h[:, t-1].detach()
                    target = h[:, t]
                diff, prior, _ = laminar_path_elbo_terms(
                    target-ctx, velocity, ctx, s_min=.06, collect_stats=False)
                loss = loss + .05*(diff+prior)/128
            aux.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if regularized:
            aux.step()
        if checkpoint is not None and (s == 249 or s % 500 == 499):
            checkpoint(model, seed, s+1)
        if s % 500 == 499:
            print(seed, s+1, ce.item(), flush=True)
    if regularized:
        for hook in hooks:
            hook.remove()
    del model.lookahead
    return model.eval()


@torch.no_grad()
def forecast(models, data, dest):
    geo = load(enc/'model/ltcb_fast_decode.py')._geo_cdf_k
    sys.path.insert(0, str(enc/'model'))
    codec = load(enc/'model/codec.py')
    total = torch.zeros((), dtype=torch.double, device='cuda')
    pos = torch.arange(2048, device='cuda')
    left = start//1024*1024
    with (dest/f'q-{start}.f32').open('wb') as f:
        for i in range(left, start+size, 4096):
            # At output j, the last input is byte j-1.
            windows = i + torch.arange(4, device='cuda')[:, None]*1024
            x = data[windows-1024+pos].long()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = [m(x)[:, 1023:2047].contiguous() for m in models]
            freq = torch.empty((4096, 256), device='cuda', dtype=torch.uint32)
            cdf = torch.empty((4096, 257), device='cuda', dtype=torch.uint32)
            geo[(4096,)](*logits, freq, cdf, True, num_warps=4)
            a, b = max(i, start), min(i+4096, start+size)
            freq = freq[a-i:b-i].long()
            y = data[a:b].long()
            total += (freq.sum(1).double()/freq.gather(1, y[:, None]).flatten()).log2().sum()
            codec.observed_prob(freq, y).cpu().numpy().tofile(f)
    return total.item()/size


def run(name):
    torch.set_num_threads(2)
    if digest(corpus) != 'c35d3073eeba70f22a2e08a50202b53eb95466e3e9f1f2702f6f9b3f96fd8718':
        raise ValueError('release corpus mismatch')
    dest = work/name
    if name != 'events':
        dest.mkdir(exist_ok=True)
    with corpus.open('rb') as f:
        raw = bytearray(f.read(start+size+4096))
    if name == 'events':
        with ZipFile(enc/'model/four-reader.zip') as archive:
            (work/'release.so').write_bytes(archive.read('readout.so'))
        with (work/f'{start}.bin').open('wb') as f:
            subprocess.run([work/'events'], input=raw[start:start+size], stdout=f, check=True)
        return
    data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    models = []
    for seed in (1, 2):
        path = dest/f'{seed}.pt'
        if path.exists():
            model = network.GPT().cuda().eval()
            model.load_state_dict(torch.load(path, weights_only=True))
        else:
            model = fit(data[:start], seed, name == 'laminar')
            torch.save(model.state_dict(), path)
        models.append(model)
    measure(models, data, dest)


def measure(models, data, dest, rows=None, stream=None):
    bpb = forecast(models, data, dest)
    subprocess.run([work/'mix', rows or work, dest, stream or corpus, work/'release.so', str(start),
                    str(start+size), *map(str, INITIAL), 'mixed', dest/'wire', dest/'receipt.json'],
                   check=True)
    receipt = json.loads((dest/'receipt.json').read_text())
    if not receipt['inverted'] or receipt['normal_events'] != 8*size:
        raise ValueError(receipt)
    receipt['gpt_bpb'] = bpb
    (dest/'report.json').write_text(json.dumps(receipt, indent=2))
    print(dest, receipt)
    return receipt


if __name__ == '__main__':
    run(sys.argv[1])
