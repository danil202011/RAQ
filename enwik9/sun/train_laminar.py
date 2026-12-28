"""Matched CUDA experiment on the reduced Eternal Sunshine backbone."""
from pathlib import Path
import torch
from torch.nn import functional as F
from raq2.laminar import KailathWebVelocityNet, laminar_path_elbo_terms
from .forecast import load

root = Path('.experiments')
out = root/'loss-gpu'
network = load(root/'sun/encoder/model/network.py')
network.D, network.L, network.NH = 128, 3, 4
network.CTX, network.dev = 128, 'cuda'


def train(laminar, strength=.05, early=False, seed=42, prefix_mib=8, steps=1500, innovation=False):
    torch.manual_seed(seed)
    model = network.GPT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    if laminar:
        hidden = []
        (model.blocks[1].n1 if early else model.nf).register_forward_hook(lambda m, x, y: hidden.append(y))
        with torch.random.fork_rng(devices=[0]):
            velocity = KailathWebVelocityNet(128, 64).cuda()
            aux = torch.optim.AdamW(velocity.parameters(), lr=.002)
    with (root/'enwik9').open('rb') as f:
        prefix = torch.frombuffer(bytearray(f.read(prefix_mib << 20)), dtype=torch.uint8).long().cuda()
    for step in range(steps):
        idx = torch.randint(len(prefix)-128, (16, 1), device='cuda')
        batch = prefix[idx + torch.arange(129, device='cuda')]
        logits = model(batch[:, :-1])
        ce = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        loss = ce
        if laminar:
            # Isolate all auxiliary randomness from sampling and dropout.
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(10000 + step)
                h = hidden.pop()
                t = torch.randint(1, 128, (16,), device='cuda')
                if innovation:
                    # Freeze the metric so shrinking embeddings cannot reduce loss.
                    basis = F.normalize(model.emb.weight.detach(), dim=-1) * (128 ** .5)
                    predicted = logits[:, t].softmax(-1) @ basis
                    residual = basis[batch[:, t+1]] - predicted
                    ctx = h[:, t].detach()
                else:
                    ctx = h[:, t-1].detach()
                    residual = h[:, t] - ctx
                diff, prior, _ = laminar_path_elbo_terms(
                    residual, velocity, ctx, s_min=.06, collect_stats=False)
                loss = ce + strength * (diff + prior) / 128
            aux.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if laminar:
            aux.step()
        if step % 500 == 499:
            print(step+1, ce.item(), flush=True)
    return model.state_dict()


if __name__ == '__main__':
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True)
    for name in ('baseline', 'laminar'):
        print(name, torch.cuda.get_device_name(), flush=True)
        torch.save(train(name == 'laminar'), out/f'{name}.pt')
