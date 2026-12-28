"""Experimental CPU archive with embedded decoder and binary concept codes."""
import argparse
import bisect
from pathlib import Path
import struct
import zlib

import numpy as np
import torch

from .semantic import BLOCK, MODES, WIDTH, ByteModel
from .runs import pack_runs, unpack_runs
from .concept_fit import signs

HEADER = struct.Struct('<4sBIII')
HALF = 1 << 31
QUARTER = HALF >> 1
TOP = 2 * HALF
LANES = 128


class Arithmetic:
    """Integer arithmetic coder with underflow rescaling."""
    def __init__(self, stream=None):
        self.lo, self.hi = 0, TOP
        self.pending = self.code = self.pos = 0
        self.decoding = stream is not None
        self.bits = [] if stream is None else np.unpackbits(np.frombuffer(stream, 'u1'))
        if self.decoding:
            for _ in range(32):
                self.read()

    def read(self):
        if self.pos >= len(self.bits):
            raise ValueError('truncated stream')
        self.code = self.code * 2 + int(self.bits[self.pos])
        self.pos += 1

    def write(self, bit):
        self.bits.append(bit)
        self.bits.extend([1-bit]*self.pending)
        self.pending = 0

    def symbol(self, cdf, value=None):
        width = self.hi-self.lo
        if self.decoding:
            scaled = ((self.code-self.lo+1)*65536-1)//width
            value = bisect.bisect_right(cdf, scaled)-1
        self.hi = self.lo + (width*cdf[value+1] >> 16)
        self.lo += width*cdf[value] >> 16
        while True:
            if self.hi <= HALF:
                offset = 0
            elif self.lo >= HALF:
                offset = HALF
            elif self.lo >= QUARTER and self.hi <= 3*QUARTER:
                offset = QUARTER
            else:
                break
            if self.decoding:
                self.code -= offset
                self.read()
            elif offset == QUARTER:
                self.pending += 1
            else:
                self.write(int(offset == HALF))
            self.lo = 2*(self.lo-offset)
            self.hi = 2*(self.hi-offset)
        return value

    def finish(self):
        self.pending += 1
        self.write(int(self.lo >= QUARTER))
        return np.packbits(self.bits).tobytes() + bytes(4)


def parameters(model):
    # The analysis network is never needed for reconstruction.
    if model.prior:
        # The decoder also runs the analysis transform on previous blocks.
        for tensor in model.state_dict().values():
            if tensor.is_floating_point():
                yield tensor
        return
    for name, tensor in model.named_parameters():
        if not name.startswith('concepts.') or name.startswith(
                ('concepts.global_plane', 'concepts.local_plane', 'concepts.rotate')):
            yield tensor


@torch.no_grad()
def archive(data, model=None, *, runs=None):
    """Both directions use the same CPU GRU steps and batch shapes."""
    torch.set_num_threads(1)
    decoding = model is None
    bias = None
    if decoding:
        magic, mode, size, crc, length = HEADER.unpack_from(data)
        if magic != b'SRQ1' or mode > len(MODES) or size > 10**9:
            raise ValueError('bad header')
        model = ByteModel(MODES[mode] if mode < len(MODES) else "base")
        start = HEADER.size + length
        weights = memoryview(zlib.decompress(data[HEADER.size:start]))
        for p in parameters(model):
            end = 4*p.numel()
            p.copy_(torch.frombuffer(bytearray(weights[:end]), dtype=torch.float32).view_as(p))
            weights = weights[end:]
        if weights:
            raise ValueError('extra parameters')
        blocks = (size + BLOCK-1)//BLOCK
        end = start + (2*blocks if mode in (1, 2) else 0)
        codes = np.unpackbits(np.frombuffer(data[start:end], 'u1')).astype('int8')
        codes = torch.from_numpy(codes.reshape(blocks, 16)*2-1).float() if mode in (1, 2) else None
        if mode == len(MODES):
            scale, length = struct.unpack_from('<fI', data, end)
            end += 8
            quant = torch.frombuffer(bytearray(data[end:end+4*WIDTH]), dtype=torch.int8)
            end += 4*WIDTH
            runs = (scale, quant.view(4, WIDTH), data[end:end+length])
            end += length
        coder = Arithmetic(data[end:])
        result = bytearray()
    else:
        size = len(data)
        crc = zlib.crc32(data)
        if size > 10**9:
            raise ValueError('input too large')
        mode = 3 if model.prior else (0 if model.concepts is None else 1 + int(model.concepts.adaptive))
        if runs is not None:
            if mode != 0:
                raise ValueError('run conditioning requires the base GRU')
            mode = len(MODES)
        weights = zlib.compress(b''.join(p.numpy().tobytes() for p in parameters(model)))
        result = bytearray(HEADER.pack(b'SRQ1', mode, size, crc, len(weights)) + weights)
        padded = bytearray(data) + bytes(-size % BLOCK)
        blocks = len(padded)//BLOCK
        y = torch.frombuffer(padded, dtype=torch.uint8).view(-1, BLOCK) if blocks else None
        coder = Arithmetic()
    if runs is not None:
        scale, quant, stream = runs
        if not decoding:
            result.extend(struct.pack('<fI', scale, len(stream)))
            result.extend(quant.numpy().tobytes())
            result.extend(stream)
        labels = torch.tensor(unpack_runs(stream, blocks), dtype=torch.long)
        bias = signs(labels) @ (quant.float()*scale)
        bias[labels == 16] = 0
    model.eval()
    # Interleave contiguous runs so each lane can see its own previous block.
    if model.prior and blocks:
        steps = (blocks + LANES-1)//LANES
        permutation = torch.arange(blocks).remainder(steps).argsort(stable=True)
        if not decoding:
            y = y[permutation]
        history = torch.zeros(LANES, BLOCK, dtype=torch.long)
    groups = (torch.arange(blocks).remainder(steps).bincount().tolist()
              if model.prior and blocks else [min(LANES, blocks-i)
                                             for i in range(0, blocks, LANES)])
    i = 0
    for count in groups:
        cond = None
        if bias is not None:
            cond = bias[i:i+count, None].expand(-1, BLOCK, -1)
        elif model.prior:
            cond = model.condition(model.concepts.encode(history[:count]))
        elif mode:
            if decoding:
                q = codes[i:i+count]
            else:
                q = model.concepts.encode(y[i:i+count].long())
                result.extend(np.packbits((q.numpy()>0)).tobytes())
            cond = model.condition(q)
        batch = torch.empty((count, BLOCK), dtype=torch.long) if decoding else y[i:i+count].long()
        prev = torch.full((count,), 256)
        hidden = None
        for t in range(BLOCK):
            x = model.embed(prev)
            if cond is not None:
                x = x + cond[:, t]
            h, hidden = model.gru(x[:, None], hidden)
            probs = model.out(h[:, 0]).softmax(-1).double()
            # Reserve one count for every byte, including rare symbols.
            cum = (probs.cumsum(1)*65280).round().long() + torch.arange(1, 257)
            cum[:, -1] = 65536
            rows = cum.tolist()
            values = [None]*count if decoding else batch[:, t].tolist()
            values = [coder.symbol([0]+row, v) for row, v in zip(rows, values)]
            if decoding:
                batch[:, t] = torch.tensor(values)
            prev = batch[:, t]
        i += count
        if model.prior:
            history = batch
        if decoding:
            result.extend(batch.byte().numpy().tobytes())
    if decoding:
        if model.prior and blocks:
            ordered = torch.frombuffer(result, dtype=torch.uint8).view(-1, BLOCK)
            result = bytearray(ordered[permutation.argsort()].numpy().tobytes())
        del result[size:]
        if zlib.crc32(result) != crc:
            raise ValueError('checksum mismatch')
    else:
        result.extend(coder.finish())
        print(f'weights={len(weights)} concepts={blocks*2 if mode in (1, 2) else 0} '
              f'run_bytes={264+len(runs[2]) if runs is not None else 0} archive={len(result)}')
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*MODES, 'decode'))
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    model = None
    if args.mode != 'decode':
        if not args.weights:
            parser.error('encoding requires --weights DIRECTORY')
        model = ByteModel(args.mode)
        model.load_state_dict(torch.load(args.weights / (args.mode+'.pt'),
                                         map_location='cpu', weights_only=True))
    raw = args.source.read_bytes()
    runs = None
    if args.adapter:
        if args.mode != 'base':
            parser.error('use --adapter with base')
        from .concept_fit import score
        aux = torch.load(args.adapter, weights_only=True, map_location='cpu')
        costs = score(model, raw, aux, args.device)
        runs = (aux['scale'].item(), aux['quant'], pack_runs(costs.numpy()))
    args.destination.write_bytes(archive(raw, model, runs=runs))


if __name__ == '__main__':
    main()
