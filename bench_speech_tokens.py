"""Предсказание первой струны Direct-200D на LibriSpeech test-clean."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from raq_codec_24k import RAQStudio24kPipeline


def extract(archive, cache):
    pipeline = RAQStudio24kPipeline(device="cpu")
    pending = []
    tags = []

    @torch.no_grad()
    def flush():
        audio = torch.from_numpy(np.stack(pending))
        mel = pipeline.vocos.feature_extractor(audio).clamp(-12, 6)
        codes, _ = pipeline.model.encode_bitstream(mel, n_stages=1, use_v3_cavity=False)
        np.savez(cache / f"{tags[0]}.npz", names=tags, codes=codes[0].numpy())
        pending.clear()
        tags.clear()

    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.name.endswith(".flac"):
                continue
            samples, sr = sf.read(io.BytesIO(tar.extractfile(item).read()), dtype="float32")
            assert sr == 16000 and samples.ndim == 1
            for start in range(0, len(samples)-63999, 64000):
                pending.append(resample_poly(samples[start:start+64000], 3, 2))
                tags.append(f"{Path(item.name).stem}_{start}")
                if len(tags) == 64:
                    flush()
                    print(item.name, flush=True)
    if tags:
        flush()
    (cache / "done").touch()


def main():
    torch.set_num_threads(5)
    torch.manual_seed(42)
    archive = Path(sys.argv[1])
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    cache = archive.parent / ("tokens_" + digest[:12])
    cache.mkdir(exist_ok=True)
    if not (cache / "done").exists():
        extract(archive, cache)
    rows = {}
    for file in sorted(cache.glob("*.npz")):
        with np.load(file) as data:
            rows.update(zip(data["names"], data["codes"]))
    speakers = sorted({key.split("-")[0] for key in rows}, key=int)
    assert len(speakers) == 40
    train_ids = speakers[::3]
    split = [[], []]
    for key in sorted(rows):
        split[int(key.split("-")[0] not in train_ids)].append(rows[key])
    train, test = map(lambda x: np.stack(x).astype('int64'), split)
    target = test[:, 1:]
    counts = np.bincount(train.ravel(), minlength=256) + 1
    pairs = np.ones((256,256))
    np.add.at(pairs, (train[:, :-1],train[:, 1:]), 1)
    prob = pairs / pairs.sum(1,keepdims=True)
    report = dict(sha256=digest, train_speakers=train_ids, test_speakers=speakers[1::3]+speakers[2::3],
                  train_seconds=len(train)*4, test_seconds=len(test)*4, predictions=target.size,
                  unigram_ppl=float(np.exp(-np.log(counts[target]/counts.sum()).mean())),
                  bigram_ppl=float(np.exp(-np.log(prob[test[:, :-1],target]).mean())))
    print(report, flush=True)
    from run_waveform_codec_bench_gpu import TinyCausalLM
    net = TinyCausalLM(256,64)
    opt = torch.optim.AdamW(net.parameters(),lr=0.003)
    tokens = torch.from_numpy(train)
    for epoch in range(5):
        for idx in torch.randperm(len(train)).split(32):
            batch = tokens[idx]
            logits = net(batch[:,:-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch+1, flush=True)
    net.eval()
    nll = 0.
    with torch.no_grad():
        for batch in torch.from_numpy(test).split(32):
            logits = net(batch[:,:-1])
            nll += torch.nn.functional.cross_entropy(logits.flatten(0,1), batch[:,1:].flatten(), reduction='sum').item()
    report['transformer_ppl'] = float(np.exp(nll/target.size))
    Path('results/speech_tokens.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['transformer_ppl'])


if __name__ == '__main__':
    main()
