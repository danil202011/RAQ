"""Generate reduced Eternal Sunshine transformer traces on local enwik9 slices."""
import argparse
import importlib.util
from pathlib import Path

import torch
from torch.nn import functional as F


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('wiki', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--holdout', action='store_true', help='reuse saved model for 1 MiB at 900 MiB')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    network = load(args.upstream / 'encoder/model/network.py')
    network.D, network.L, network.NH = 128, 3, 4
    network.CTX, network.dev = 128, args.device
    model = network.GPT().to(args.device)
    with args.wiki.open('rb') as f:
        if args.holdout:
            model.load_state_dict(torch.load(args.out/'model.pt', map_location=args.device,
                                             weights_only=True))
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            prefix = torch.frombuffer(bytearray(f.read(8 << 20)), dtype=torch.uint8)
            prefix = prefix.long().to(args.device)
            for step in range(1500):
                idx = torch.randint(len(prefix)-128, (16, 1), device=args.device)
                batch = prefix[idx + torch.arange(129, device=args.device)]
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step % 500 == 499:
                    print(step+1, loss.item(), flush=True)
            torch.save(model.state_dict(), args.out/'model.pt')
        model.eval()
        with torch.no_grad():
            for offset in ((900,) if args.holdout else (10, 250, 500, 750)):
                f.seek(offset << 20)
                raw = f.read(1 << (20 if args.holdout else 18))
                (args.out/f'{offset}.raw').write_bytes(raw)
                y = torch.tensor(list(raw), device=args.device).view(-1, 128)
                with (args.out/f'{offset}.freq').open('wb') as out:
                    for part in y.split(32):
                        # A constant start marker, followed solely by past bytes.
                        logits = model(F.pad(part[:, :-1], (1, 0), value=32))
                        freq = (logits.softmax(-1)*1_000_000).round().int()+1
                        freq.cpu().numpy().tofile(out)


if __name__ == '__main__':
    main()
