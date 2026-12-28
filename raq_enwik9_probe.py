#!/usr/bin/env python3
"""A first RAQ-conditioned next-byte prediction experiment for enwik9.

This is a predictor ablation, not yet a complete lossless compressor. It:
  1. reads a bounded prefix of enwik9.zip;
  2. learns a small byte-context embedding from training bigram statistics;
  3. builds causal context vectors from the previous `history` bytes;
  4. compares unigram/bigram baselines and a learned linear next-byte model;
  5. applies a causal AR(1) innovation quantizer using RAQ's
     rate-distortion water-filling and Lloyd-Max codebooks;
  6. evaluates whether the quantized context retains next-byte information.

The RAQ API's high-level quantize() currently returns reconstructed tensors,
not a serializable symbol stream, and its parameter estimation is performed
on the supplied sequence. For this causal probe we therefore reuse RAQ's
actual scalar RD primitives (convex_water_filling + get_lloyd_max) and fit
AR(1) parameters on the training split only. The state quantization is a
function of already-known context bytes, so it is reproducible at the decoder.

Run from the root of the RAQ repository, where `raq2/` is importable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from raq2.codebooks import convex_water_filling, get_lloyd_max, quantize_e8
except ImportError as exc:  # give a useful message when run from the wrong directory
    raise SystemExit(
        "Could not import raq2. Run this script from the RAQ repository root "
        "(the directory containing raq2/) and install requirements.txt."
    ) from exc


MiB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark RAQ-conditioned causal byte prediction on enwik9."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(__file__).resolve().with_name("enwik9.zip"),
        help="Path to enwik9.zip (default: next to this script).",
    )
    parser.add_argument(
        "--member",
        default=None,
        help="ZIP member to read. By default selects a member containing 'enwik9', or the largest file.",
    )
    parser.add_argument("--train-mib", type=float, default=16.0, help="Uncompressed training prefix size in MiB.")
    parser.add_argument("--test-mib", type=float, default=4.0, help="Following test region size in MiB.")
    parser.add_argument("--train-examples", type=int, default=200_000, help="Maximum sampled training positions.")
    parser.add_argument("--test-examples", type=int, default=80_000, help="Maximum sampled test positions.")
    parser.add_argument("--train-spans", type=int, default=4, help="Number of distributed contiguous training spans.")
    parser.add_argument("--test-spans", type=int, default=2, help="Number of distributed contiguous test spans.")
    parser.add_argument("--history", type=int, default=4, help="Number of previous bytes used to construct context.")
    parser.add_argument("--embedding-dim", type=int, default=16, help="SVD embedding size per history position.")
    parser.add_argument("--state-bits", type=float, default=2.0, help="RAQ state-quantizer budget in bits per feature coordinate.")
    parser.add_argument("--dist", choices=("auto", "gaussian", "laplace"), default="auto", help="Innovation distribution for Lloyd-Max.")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs for the linear next-byte predictors.")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds for robustness averaging.")
    parser.add_argument("--temperature", action="store_true", help="Fit temperature on validation split.")
    parser.add_argument("--mode", choices=("lloydmax", "gsm-scale", "gsm-e8"), default="lloydmax", help="Quantization mode.")
    parser.add_argument("--output", type=Path, default=Path("raq_enwik9_probe.json"), help="JSON report path.")
    return parser.parse_args()


def read_zip_prefix(
    archive_path: Path,
    requested_bytes: int,
    member_name: str | None,
) -> tuple[bytes, str, int]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as zf:
        files = [info for info in zf.infolist() if not info.is_dir()]
        if not files:
            raise RuntimeError(f"No file members found in {archive_path}")

        if member_name:
            matches = [info for info in files if info.filename == member_name]
            if not matches:
                raise RuntimeError(
                    f"ZIP member {member_name!r} not found. Members: "
                    + ", ".join(info.filename for info in files[:12])
                )
            info = matches[0]
        else:
            enwik_matches = [info for info in files if "enwik9" in Path(info.filename).name.lower()]
            info = max(enwik_matches or files, key=lambda item: item.file_size)

        n_read = min(requested_bytes, info.file_size)
        print(
            f"[data] member={info.filename!r}, uncompressed={info.file_size:,} bytes, "
            f"reading_prefix={n_read:,} bytes",
            flush=True,
        )
        with zf.open(info, "r") as stream:
            payload = stream.read(n_read)

    if len(payload) < requested_bytes:
        print(
            f"[data] note: archive member ended at {len(payload):,} bytes "
            f"(requested {requested_bytes:,}).",
            flush=True,
        )
    return payload, info.filename, info.file_size


def count_bigrams(train_bytes: np.ndarray) -> np.ndarray:
    if train_bytes.size < 2:
        raise ValueError("Training region must contain at least two bytes.")
    pair_ids = train_bytes[:-1].astype(np.int64) * 256 + train_bytes[1:].astype(np.int64)
    return np.bincount(pair_ids, minlength=256 * 256).reshape(256, 256).astype(np.float64)


def make_byte_embeddings(counts: np.ndarray, dim: int) -> np.ndarray:
    """PPMI/SVD byte embeddings learned only from the training bigram matrix."""
    alpha = 0.1
    total = float(counts.sum())
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    # Explicit row/column smoothing; keep the expression stable for rare bytes.
    denominator = (row + alpha * 256.0) * (col + alpha * 256.0)
    numerator = (counts + alpha) * max(total, 1.0)
    ppmi = np.maximum(np.log(np.maximum(numerator / np.maximum(denominator, 1e-12), 1e-12)), 0.0)

    # SVD of a 256x256 matrix is cheap and deterministic on CPU.
    u, singular, _ = np.linalg.svd(ppmi, full_matrices=False)
    rank = min(dim, u.shape[1])
    embedding = u[:, :rank] * np.sqrt(np.maximum(singular[:rank], 1e-12))[None, :]
    if rank < dim:
        embedding = np.pad(embedding, ((0, 0), (0, dim - rank)))
    # Fix arbitrary SVD scale without removing relative geometric information.
    embedding = embedding.astype(np.float32)
    embedding -= embedding.mean(axis=0, keepdims=True)
    scale = embedding.std(axis=0, keepdims=True)
    embedding /= np.maximum(scale, 1e-5)
    return embedding


def make_spans(
    low: int,
    high: int,
    examples: int,
    n_spans: int,
    history: int,
) -> list[tuple[int, int]]:
    """Return [start, end) spans yielding at most `examples` supervised positions."""
    if examples <= 0 or n_spans <= 0:
        raise ValueError("Example and span counts must be positive.")
    low = max(low, 1)  # one byte before the first context is needed
    total_width = high - low
    if total_width <= history + 1:
        raise ValueError("Not enough bytes in the selected split for the requested history.")
    n_spans = min(n_spans, max(1, total_width // (history + 2)))
    block_width = total_width // n_spans
    per_span_capacity = max(0, block_width - history)
    actual = min(examples, per_span_capacity * n_spans)
    if actual <= 0:
        raise ValueError("Not enough bytes in the selected split for the requested sample count.")
    per_span = [actual // n_spans] * n_spans
    for i in range(actual % n_spans):
        per_span[i] += 1

    spans: list[tuple[int, int]] = []
    for i, n_items in enumerate(per_span):
        start = low + i * block_width
        end = int(start + n_items + history)
        spans.append((int(start), end))
    return spans


def build_examples(
    raw: np.ndarray,
    spans: Iterable[tuple[int, int]],
    embedding: np.ndarray,
    history: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build X_t, X_(t-1), next-byte labels, and previous-byte labels per span."""
    emb_dim = embedding.shape[1]
    feature_dim = emb_dim * history
    cur_parts: list[np.ndarray] = []
    prev_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    prev_byte_parts: list[np.ndarray] = []

    for start, end in spans:
        # Context endpoint t ranges from start+history-2 through end-2.
        t = np.arange(start + history - 2, end - 1, dtype=np.int64)
        all_contexts = np.empty((t.size, feature_dim), dtype=np.float32)
        for lag in range(history):
            lo = lag * emb_dim
            hi = lo + emb_dim
            all_contexts[:, lo:hi] = embedding[raw[t - lag]]

        # At each supervised position, current and previous contexts are both
        # functions exclusively of bytes already present before the target byte.
        current = all_contexts[1:]
        previous = all_contexts[:-1]
        target_positions = t[1:] + 1
        cur_parts.append(current)
        prev_parts.append(previous)
        target_parts.append(raw[target_positions].astype(np.int64))
        prev_byte_parts.append(raw[t[1:]].astype(np.int64))

    x = np.concatenate(cur_parts, axis=0)
    x_prev = np.concatenate(prev_parts, axis=0)
    y = np.concatenate(target_parts, axis=0)
    previous_byte = np.concatenate(prev_byte_parts, axis=0)
    return x, x_prev, y, previous_byte


def fit_raq_innovation_quantizer(
    x_train: np.ndarray,
    x_prev_train: np.ndarray,
    target_avg_bits: float,
    requested_dist: str,
) -> dict:
    """Fit a causal diagonal AR(1) + RAQ RD scalar quantizer on training only."""
    denominator = np.sum(x_prev_train * x_prev_train, axis=0) + 1e-8
    ar = np.sum(x_train * x_prev_train, axis=0) / denominator
    ar = np.clip(ar, -0.98, 0.98).astype(np.float32)

    innovations = x_train - ar[None, :] * x_prev_train
    variance = np.maximum(np.mean(innovations * innovations, axis=0), 1e-8)
    std = np.sqrt(variance).astype(np.float32)
    standardized = innovations / std[None, :]
    kurtosis = float(np.mean(standardized**4))
    dist = requested_dist
    if dist == "auto":
        dist = "laplace" if kurtosis > 4.0 else "gaussian"

    bit_alloc = convex_water_filling(
        torch.from_numpy(variance.astype(np.float32)),
        target_avg_bits=float(target_avg_bits),
        dist=dist,
        max_bits=6,
    )

    codebooks: list[dict] = []
    for bits in bit_alloc:
        if bits == 0:
            codebooks.append({"centroids": np.zeros(1, dtype=np.float32), "thresholds": np.empty(0, dtype=np.float32)})
        else:
            centroids, thresholds, _ = get_lloyd_max(bits, dist=dist, device=torch.device("cpu"))
            codebooks.append(
                {
                    "centroids": centroids.cpu().numpy().astype(np.float32),
                    "thresholds": thresholds.cpu().numpy().astype(np.float32),
                }
            )

    return {
        "ar": ar,
        "std": std,
        "bit_alloc": [int(value) for value in bit_alloc],
        "codebooks": codebooks,
        "dist": dist,
        "kurtosis": kurtosis,
    }


def apply_raq_innovation_quantizer(
    x: np.ndarray,
    x_prev: np.ndarray,
    quantizer: dict,
    mode: str = "lloydmax",
) -> np.ndarray:
    """Causal one-step innovation quantization; no target-byte information is used."""
    ar = quantizer["ar"]
    std = quantizer["std"]
    prediction = x_prev * ar[None, :]
    innovation = (x - prediction) / std[None, :]
    reconstructed_innovation = np.empty_like(innovation, dtype=np.float32)

    if mode == "gsm-e8":
        import torch as _t
        xi = _t.from_numpy(innovation.astype(np.float32))
        qi = quantize_e8(xi, step=1.0)
        reconstructed_innovation = qi.numpy().astype(np.float32)
    elif mode == "gsm-scale":
        # Separate magnitude (scale) codebook + sign.
        mag = np.abs(innovation)
        sign = np.sign(innovation)
        for j, bits in enumerate(quantizer["bit_alloc"]):
            book = quantizer["codebooks"][j]
            if bits == 0:
                reconstructed_innovation[:, j] = 0.0
            else:
                idx = np.searchsorted(book["thresholds"], mag[:, j], side="right")
                reconstructed_innovation[:, j] = sign[:, j] * book["centroids"][idx]
    else:
        for j, bits in enumerate(quantizer["bit_alloc"]):
            book = quantizer["codebooks"][j]
            if bits == 0:
                reconstructed_innovation[:, j] = 0.0
            else:
                indices = np.searchsorted(book["thresholds"], innovation[:, j], side="right")
                reconstructed_innovation[:, j] = book["centroids"][indices]

    return prediction + reconstructed_innovation * std[None, :]


class LinearBytePredictor(nn.Module):
    """Bigram prior plus a learned residual expert over context features."""
    def __init__(self, feature_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 256),
        )
        # Start as the exact bigram prior; training only learns a correction.
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        return prior_logits + self.body(x)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable in this PyTorch installation.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_predictor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    prior_train: np.ndarray,
    prior_test: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    label: str,
) -> dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = LinearBytePredictor(x_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    tx = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)).to(device)
    ty = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)).to(device)
    vx = torch.from_numpy(np.ascontiguousarray(x_test, dtype=np.float32)).to(device)
    vy = torch.from_numpy(np.ascontiguousarray(y_test, dtype=np.int64)).to(device)
    tprior = torch.from_numpy(np.ascontiguousarray(prior_train, dtype=np.float32)).to(device)
    vprior = torch.from_numpy(np.ascontiguousarray(prior_test, dtype=np.float32)).to(device)

    print(f"[train:{label}] {len(tx):,} examples, {x_train.shape[1]} context features + bigram prior, device={device}", flush=True)
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(tx.shape[0], device=device)
        total_loss = 0.0
        seen = 0
        for indices in permutation.split(batch_size):
            logits = model(tx[indices], tprior[indices])
            loss = F.cross_entropy(logits, ty[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            seen += len(indices)
        print(f"[train:{label}] epoch {epoch + 1}/{epochs} loss={total_loss / max(1, seen):.4f} nats", flush=True)

    model.eval()
    with torch.no_grad():
        chunks = []
        for begin in range(0, len(vx), 16384):
            end = min(begin + 16384, len(vx))
            chunks.append(model(vx[begin:end], vprior[begin:end]).cpu())
        all_logits = torch.cat(chunks, dim=0)
    vy_cpu = vy.cpu() if torch.is_tensor(vy) else torch.from_numpy(np.asarray(vy))
    n_val = max(1, len(vy_cpu) // 5)
    val_logits = all_logits[:n_val]
    val_targets = vy_cpu[:n_val]
    best_T = 1.0
    best_nll = float("inf")
    for T in [x / 100.0 for x in range(50, 201)]:
        nll = float(F.cross_entropy(val_logits / T, val_targets))
        if nll < best_nll:
            best_nll = nll
            best_T = T
    test_logits = all_logits[n_val:]
    test_targets = vy_cpu[n_val:]
    with torch.no_grad():
        total_nll = float(F.cross_entropy(test_logits / best_T, test_targets, reduction="sum"))
        correct = int(((test_logits / best_T).argmax(dim=-1) == test_targets).sum())
        probs = F.softmax(test_logits / best_T, dim=-1)
        onehot = F.one_hot(test_targets, num_classes=256).float()
        brier = float(((probs - onehot) ** 2).sum())
        seen = len(test_targets)
    nats_per_byte = total_nll / max(1, seen)
    bits_per_byte = nats_per_byte / math.log(2.0)
    return {
        "bits_per_byte": bits_per_byte,
        "perplexity": 2.0 ** bits_per_byte,
        "top1_accuracy": correct / max(1, seen),
        "brier_score": float(brier / max(1, seen)),
        "nll_nats": float(total_nll / max(1, seen)),
        "test_examples": seen,
        "temperature": float(best_T),
        "val_examples": int(n_val),
    }


def baseline_scores(
    counts: np.ndarray,
    y_test: np.ndarray,
    previous_byte: np.ndarray,
) -> dict:
    alpha = 0.1
    unigram = counts.sum(axis=0)
    unigram_prob = (unigram + alpha) / (unigram.sum() + alpha * 256.0)
    bigram_rows = counts.sum(axis=1)
    bigram_prob = (counts + alpha) / (bigram_rows[:, None] + alpha * 256.0)

    unigram_loss = -np.log2(unigram_prob[y_test]).mean()
    bigram_loss = -np.log2(bigram_prob[previous_byte, y_test]).mean()
    return {
        "unigram_bits_per_byte": float(unigram_loss),
        "unigram_perplexity": float(2.0**unigram_loss),
        "bigram_add_0_1_bits_per_byte": float(bigram_loss),
        "bigram_add_0_1_perplexity": float(2.0**bigram_loss),
    }


def main() -> int:
    args = parse_args()
    if args.history < 2:
        raise SystemExit("--history must be >= 2 so the causal AR(1) context has a previous state.")
    if args.embedding_dim < 2:
        raise SystemExit("--embedding-dim must be >= 2.")
    if not (0.0 < args.state_bits <= 6.0):
        raise SystemExit("--state-bits must be in (0, 6].")
    if args.train_mib <= 0 or args.test_mib <= 0:
        raise SystemExit("--train-mib and --test-mib must be positive.")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_bytes_n = int(args.train_mib * MiB)
    test_bytes_n = int(args.test_mib * MiB)
    raw_payload, member, member_size = read_zip_prefix(
        args.archive,
        train_bytes_n + test_bytes_n,
        args.member,
    )
    raw = np.frombuffer(raw_payload, dtype=np.uint8)
    train_end = min(train_bytes_n, raw.size)
    test_end = min(train_end + test_bytes_n, raw.size)
    if train_end < 100_000 or test_end <= train_end + args.history + 16:
        raise RuntimeError("Not enough uncompressed data. Increase --train-mib/--test-mib or check the ZIP member.")
    train_region = raw[:train_end]

    print("[1/6] counting training bigrams and building byte embeddings", flush=True)
    t0 = time.perf_counter()
    bigrams = count_bigrams(train_region)
    embedding = make_byte_embeddings(bigrams, args.embedding_dim)
    print(f"[data] bigram embedding ready in {time.perf_counter() - t0:.2f}s", flush=True)

    train_spans = make_spans(1, train_end, args.train_examples, args.train_spans, args.history)
    test_spans = make_spans(train_end, test_end, args.test_examples, args.test_spans, args.history)
    print("[2/6] building causal context examples", flush=True)
    x_train_raw, xp_train_raw, y_train, prev_byte_train = build_examples(raw, train_spans, embedding, args.history)
    x_test_raw, xp_test_raw, y_test, prev_byte_test = build_examples(raw, test_spans, embedding, args.history)

    # The same training-only affine normalization is used by both predictors
    # and by the RAQ innovation model.
    feature_mean = x_train_raw.mean(axis=0, keepdims=True)
    feature_scale = np.maximum(x_train_raw.std(axis=0, keepdims=True), 1e-4)
    x_train = ((x_train_raw - feature_mean) / feature_scale).astype(np.float32)
    xp_train = ((xp_train_raw - feature_mean) / feature_scale).astype(np.float32)
    x_test = ((x_test_raw - feature_mean) / feature_scale).astype(np.float32)
    xp_test = ((xp_test_raw - feature_mean) / feature_scale).astype(np.float32)
    del x_train_raw, xp_train_raw, x_test_raw, xp_test_raw

    print("[3/6] fitting RAQ causal AR(1) + RD water-filling quantizer", flush=True)
    quantizer = fit_raq_innovation_quantizer(x_train, xp_train, args.state_bits, args.dist)
    x_train_raq = apply_raq_innovation_quantizer(x_train, xp_train, quantizer, mode=args.mode)
    x_test_raq = apply_raq_innovation_quantizer(x_test, xp_test, quantizer, mode=args.mode)
    print(
        f"[raq] dist={quantizer['dist']}, kurtosis={quantizer['kurtosis']:.3f}, "
        f"allocated_bits={sum(quantizer['bit_alloc']) / len(quantizer['bit_alloc']):.3f}/coordinate, "
        f"active_dims={sum(b > 0 for b in quantizer['bit_alloc'])}/{len(quantizer['bit_alloc'])}",
        flush=True,
    )

    alpha = 0.1
    bigram_rows = bigrams.sum(axis=1)
    bigram_prob = (bigrams + alpha) / (bigram_rows[:, None] + alpha * 256.0)
    prior_train = np.log(np.maximum(bigram_prob[prev_byte_train], 1e-12)).astype(np.float32)
    prior_test = np.log(np.maximum(bigram_prob[prev_byte_test], 1e-12)).astype(np.float32)

    device = choose_device(args.device)
    print("[4/6] training bigram-residual and RAQ-conditioned predictors", flush=True)
    baseline = train_predictor(
        x_train, y_train, x_test, y_test, prior_train, prior_test,
        device, args.epochs, args.batch_size, args.learning_rate,
        args.seed, "bigram+raw-context",
    )
    raq_result = train_predictor(
        x_train_raq, y_train, x_test_raq, y_test, prior_train, prior_test,
        device, args.epochs, args.batch_size, args.learning_rate,
        args.seed, "bigram+raq-context",
    )

    print("[5/6] scoring unigram and bigram baselines", flush=True)
    simple = baseline_scores(bigrams, y_test, prev_byte_test)
    delta = raq_result["bits_per_byte"] - baseline["bits_per_byte"]
    report = {
        "experiment": "raq-conditioned-next-byte-prediction",
        "archive": str(args.archive.resolve()),
        "zip_member": member,
        "member_uncompressed_bytes": member_size,
        "train_region_bytes": train_end,
        "test_region_bytes": test_end - train_end,
        "train_examples": int(len(y_train)),
        "test_examples": int(len(y_test)),
        "history_bytes": args.history,
        "embedding_dim_per_history_byte": args.embedding_dim,
        "feature_dim": int(x_train.shape[1]),
        "model": "bigram log-probability prior + small MLP residual over PPMI/SVD byte-context embeddings",
        "device": str(device),
        "epochs": args.epochs,
        "state_quantizer": {
            "method": "causal diagonal AR(1) innovation + RAQ convex water-filling + Lloyd-Max",
            "target_bits_per_coordinate": args.state_bits,
            "actual_bits_per_coordinate": float(sum(quantizer["bit_alloc"]) / len(quantizer["bit_alloc"])),
            "bit_allocation": quantizer["bit_alloc"],
            "distribution": quantizer["dist"],
            "standardized_innovation_kurtosis": quantizer["kurtosis"],
            "ar_coefficients": quantizer["ar"].tolist(),
        },
        "baselines": simple,
        "bigram_plus_raw_context_predictor": baseline,
        "bigram_plus_raq_context_predictor": raq_result,
        "raq_minus_raw_bits_per_byte": float(delta),
        "raq_relative_change_percent": float(100.0 * delta / max(baseline["bits_per_byte"], 1e-12)),
        "notes": [
            "This is a predictive-feature ablation, not a finished compressor or Hutter Prize submission.",
            "RAQ quantizes a context representation derived only from already-seen bytes; actual target bytes remain untouched.",
            "The learned embedding, AR coefficients, and quantizer are fitted on training data only.",
            "No range coder or serialized model header is included yet; model overhead is not part of these scores.",
        ],
    }

    # Model/predictor overhead accounting (bytes).
    import os as _os
    overhead = {
        "embedding_bytes": int(embedding.nbytes),
        "quantizer_ar_bytes": int(quantizer["ar"].nbytes),
        "quantizer_std_bytes": int(quantizer["std"].nbytes),
        "codebook_bytes": int(sum(b["centroids"].nbytes + b["thresholds"].nbytes for b in quantizer["codebooks"])),
        "script_bytes": int(_os.path.getsize(__file__)),
    }
    report["model_overhead_bytes"] = overhead
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[6/6] complete", flush=True)
    print("\n=== TEST RESULTS (lower bits/byte is better) ===")
    print(f"Unigram:             {simple['unigram_bits_per_byte']:.4f} bits/byte")
    print(f"Bigram + add-0.1:    {simple['bigram_add_0_1_bits_per_byte']:.4f} bits/byte")
    print(f"Bigram + raw context: {baseline['bits_per_byte']:.4f} bits/byte (PPL {baseline['perplexity']:.2f})")
    print(f"Bigram + RAQ context: {raq_result['bits_per_byte']:.4f} bits/byte (PPL {raq_result['perplexity']:.2f})")
    print(f"RAQ - raw:           {delta:+.4f} bits/byte ({report['raq_relative_change_percent']:+.2f}%)")
    print(f"Report:              {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    args = parse_args()
    if getattr(args, "seeds", 1) and args.seeds > 1:
        import json, statistics
        from pathlib import Path
        deltas = []
        for s in range(args.seed, args.seed + args.seeds):
            run_args = argparse.Namespace(**vars(args))
            run_args.seed = s
            run_args.seeds = 1
            run_args.output = Path(f"raq_enwik9_probe_seed{s}.json")
            main(run_args)
            try:
                report = json.loads(run_args.output.read_text())
                deltas.append(report.get("raq_minus_raw_bits_per_byte", 0.0))
            except Exception as exc:
                print(f"Failed to read report for seed {s}: {exc}")
        if deltas:
            print("\n=== MULTI-SEED SUMMARY ===")
            print(f"Seeds: {len(deltas)}")
            print(f"RAQ-raw bits/byte: mean={statistics.mean(deltas):.4f} std={statistics.pstdev(deltas):.4f} min={min(deltas):.4f} max={max(deltas):.4f}")
        raise SystemExit(0)
    raise SystemExit(main(args))
