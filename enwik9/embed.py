"""Generate encoder-only MiniLM vectors for disjoint raw byte blocks."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import BertModel

from .semantic import BLOCK


@torch.inference_mode()
def embed(folder, raw, device):
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    model = BertModel.from_pretrained(folder, local_files_only=True).eval().to(device)
    if device == 'cuda':
        model.half()
    rows = []
    for pos in range(0, len(raw), BLOCK * 128):
        chunk = raw[pos:pos + BLOCK * 128]
        texts = [chunk[i:i+BLOCK].decode('utf8', 'replace')
                 for i in range(0, len(chunk), BLOCK)]
        tokens = tokenizer.encode_batch(texts)
        ids = torch.tensor([t.ids for t in tokens], device=device)
        mask = torch.tensor([t.attention_mask for t in tokens], device=device)
        x = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        rows.append(torch.nn.functional.normalize(pooled).cpu())
    return torch.cat(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    with args.source.open('rb') as f:
        raw = f.read(8 << 20)
        for offset in (100, 250, 500, 750):
            f.seek(offset << 20)
            raw += f.read(1 << 20)
    if len(raw) != 12 << 20:
        parser.error('expected enwik9 raw file')
    vectors = embed(args.model, raw, args.device)
    print(vectors.shape)
    torch.save(vectors, args.output)
