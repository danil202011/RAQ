"""Two concurrent CUDA workers with independent traces and fixed held-out slices."""
import sys
import time
import torch
from .train_laminar import train, root, out
from .text_payload import encode

work = root/'scale16'
offsets = (30, 250, 500, 750, 900)


def worker(name):
    torch.set_num_threads(2)
    print(time.time(), name, torch.cuda.get_device_name(), flush=True)
    checkpoint = work/f'{name}.pt'
    if name.endswith('8'):
        checkpoint = out/f'{name[:-1]}.pt'
    elif not checkpoint.exists():
        state = train(name != 'baseline', strength=.10 if name == 'strong' else .05,
                      innovation=name == 'innovation', prefix_mib=16, steps=3000)
        torch.save(state, checkpoint)
        print(time.time(), 'trained', torch.cuda.max_memory_allocated(), flush=True)
        del state
    encode(name, work, offsets, checkpoint)
    print(time.time(), 'complete')


if __name__ == '__main__':
    worker(sys.argv[1])
