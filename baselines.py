"""
Comprehensive 8-bit/frame (1 uint8 byte per 20 ms = 400.0 bit/s) baseline quantizers
for head-to-head comparison against RTWQ:

1. VQ (Exact Lloyd / K-Means + cKDTree Voronoi lookup)
2. VQ-EMA (Neural Encoder + EMA Codebook 256x16 + Dead-Code Revival + Neural Decoder)
3. RVQ-EMA (2-Stage 16x16 Residual VQ + Neural Codec)
4. FSQ (Finite Scalar Quantization 8x8x4 = 256 + Neural Codec, Mentzer et al. ICLR 2024)
5. LFQ (Lookup-Free Quantization {-1,+1}^8 = 256 + Entropy Loss + Neural Codec, Yu et al. ICLR 2024)
6. BSQ (Binary Spherical Quantization on S^7, 2^8 = 256 + Neural Codec, Zhao et al. ICLR 2025)
7. Predictive-VQ (Closed-Loop Causal Latent/Spectral Predictor + 256-entry EMA Residual VQ, DPCM/TF-Codec class)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from vector_quantize_pytorch import FSQ, ResidualVQ, VectorQuantize


class LFQQuantizer(nn.Module):
    """MAGVIT-v2 Lookup-Free Quantization (Yu et al., ICLR 2024) for 8 bits (2^8 = 256)."""

    def __init__(self, entropy_weight: float = 0.05, diversity_gamma: float = 1.0, inv_temp: float = 10.0):
        super().__init__()
        self.dim = 8
        self.entropy_weight = entropy_weight
        self.diversity_gamma = diversity_gamma
        self.inv_temp = inv_temp
        bits = (2 ** torch.arange(8)).long()
        self.register_buffer("bit_weights", bits)
        # All 256 corners in {-1, +1}^8
        grid = torch.stack([((torch.arange(256) >> b) & 1).float() * 2.0 - 1.0 for b in range(8)], dim=-1)
        self.register_buffer("codebook_corners", grid)  # (256, 8)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Hard binary sign quantization in {-1, +1}^8
        q_hard = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
        q = z + (q_hard - z).detach()
        bits = (z >= 0).long()
        indices = (bits * self.bit_weights).sum(dim=-1)

        if not self.training:
            return q, indices, z.new_zeros(())

        # Soft assignment over 256 corners via Euclidean similarity for exact entropy regularization
        flat_z = z.reshape(-1, 8)
        sim = (flat_z @ self.codebook_corners.T) * (self.inv_temp / 8.0)  # (N, 256)
        prob = F.softmax(sim, dim=-1)
        per_sample_ent = -(prob * torch.log(prob.clamp_min(1e-10))).sum(dim=-1).mean()
        avg_prob = prob.mean(dim=0)
        codebook_ent = -(avg_prob * torch.log(avg_prob.clamp_min(1e-10))).sum()
        ent_loss = self.entropy_weight * (per_sample_ent - self.diversity_gamma * codebook_ent)
        commit = 0.25 * F.mse_loss(z, q_hard.detach())
        return q, indices, ent_loss + commit

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        return self.codebook_corners[indices.long()]


class BSQQuantizer(nn.Module):
    """Binary Spherical Quantization (Zhao et al., ICLR 2025) on unit sphere S^7 (2^8 = 256)."""

    def __init__(self, entropy_weight: float = 0.05, inv_temp: float = 14.0):
        super().__init__()
        self.dim = 8
        self.scale = 1.0 / math.sqrt(8.0)
        self.entropy_weight = entropy_weight
        self.inv_temp = inv_temp
        bits = (2 ** torch.arange(8)).long()
        self.register_buffer("bit_weights", bits)
        corners = torch.stack([((torch.arange(256) >> b) & 1).float() * 2.0 - 1.0 for b in range(8)], dim=-1)
        self.register_buffer("sphere_corners", corners * self.scale)  # (256, 8) on S^7

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = F.normalize(z, p=2.0, dim=-1, eps=1e-6)
        q_hard = torch.where(u >= 0, torch.full_like(u, self.scale), torch.full_like(u, -self.scale))
        q = u + (q_hard - u).detach()
        bits = (u >= 0).long()
        indices = (bits * self.bit_weights).sum(dim=-1)

        if not self.training:
            return q, indices, z.new_zeros(())

        flat_u = u.reshape(-1, 8)
        sim = (flat_u @ self.sphere_corners.T) * self.inv_temp
        prob = F.softmax(sim, dim=-1)
        per_sample_ent = -(prob * torch.log(prob.clamp_min(1e-10))).sum(dim=-1).mean()
        avg_prob = prob.mean(dim=0)
        codebook_ent = -(avg_prob * torch.log(avg_prob.clamp_min(1e-10))).sum()
        ent_loss = self.entropy_weight * (per_sample_ent - codebook_ent)
        return q, indices, ent_loss

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        return self.sphere_corners[indices.long()]


class NeuralFrameCodec(nn.Module):
    """Matched neural frame codec wrapper for VQ-EMA, RVQ-EMA, FSQ, LFQ, and BSQ."""

    def __init__(self, kind: str, in_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.kind = kind
        self.in_dim = in_dim
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, in_dim))

        if kind == "FSQ":
            self.to_q = nn.Linear(in_dim, 3)
            self.quantizer = FSQ(levels=[8, 8, 4])
            self.from_q = nn.Linear(3, in_dim)
        elif kind == "LFQ":
            self.to_q = nn.Linear(in_dim, 8)
            self.quantizer = LFQQuantizer()
            self.from_q = nn.Linear(8, in_dim)
        elif kind == "BSQ":
            self.to_q = nn.Linear(in_dim, 8)
            self.quantizer = BSQQuantizer()
            self.from_q = nn.Linear(8, in_dim)
        elif kind == "VQ-EMA":
            self.to_q = nn.Identity()
            self.quantizer = VectorQuantize(
                dim=in_dim,
                codebook_size=256,
                decay=0.99,
                commitment_weight=1.0,
                kmeans_init=True,
                threshold_ema_dead_code=2,
            )
            self.from_q = nn.Identity()
        elif kind == "RVQ-EMA":
            self.to_q = nn.Identity()
            self.quantizer = ResidualVQ(
                dim=in_dim,
                num_quantizers=2,
                codebook_size=16,
                decay=0.99,
                commitment_weight=1.0,
                kmeans_init=True,
                threshold_ema_dead_code=2,
            )
            self.from_q = nn.Identity()
        else:
            raise ValueError(f"Unknown codec kind: {kind}")

        self.decoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, in_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        if self.kind == "FSQ":
            q, ix = self.quantizer(self.to_q(z).unsqueeze(1))
            q = self.from_q(q.squeeze(1))
            ix = ix.squeeze(1)
            extra = z.new_zeros(())
        elif self.kind in ("LFQ", "BSQ"):
            q, ix, extra = self.quantizer(self.to_q(z))
            q = self.from_q(q)
        elif self.kind == "VQ-EMA":
            q, ix, extra = self.quantizer(z)
        else:
            q, ix_pair, extra = self.quantizer(z)
            ix = ix_pair[:, 0] * 16 + ix_pair[:, 1]
        out = self.decoder(q)
        return out, ix, extra

    @torch.no_grad()
    def export_lookup_table(self) -> np.ndarray:
        self.eval()
        ix = torch.arange(256, device=next(self.parameters()).device)
        if self.kind == "FSQ":
            lat = self.from_q(self.quantizer.indices_to_codes(ix))
        elif self.kind in ("LFQ", "BSQ"):
            lat = self.from_q(self.quantizer.indices_to_codes(ix))
        elif self.kind == "VQ-EMA":
            lat = self.quantizer.get_output_from_indices(ix)
        else:
            pairs = torch.stack([ix // 16, ix % 16], dim=-1).unsqueeze(0)
            lat = self.quantizer.get_output_from_indices(pairs).squeeze(0)
        table = self.decoder(lat).clamp_min(0.0).cpu().numpy().astype(np.float32)
        return table

    @torch.no_grad()
    def encode(self, x_np: np.ndarray) -> np.ndarray:
        self.eval()
        dev = next(self.parameters()).device
        arr = np.asarray(x_np, dtype=np.float32)
        orig_shape = arr.shape[:-1]
        flat = torch.from_numpy(arr.reshape(-1, self.in_dim))
        outs = []
        for s in range(0, len(flat), 4096):
            _, ix, _ = self(flat[s : s + 4096].to(dev))
            outs.append(ix.cpu())
        return torch.cat(outs, dim=0).reshape(orig_shape).numpy().astype(np.uint8)


class PredictiveVQModel(nn.Module):
    """
    Closed-Loop Causal Predictive VQ (DPCM / TF-Codec family):
      Predicts x_tilde_t from (x_hat_{t-1}, x_hat_{t-2}) via a learned causal gated AR2 predictor,
      and quantizes the 16D residual r_t = x_t - x_tilde_t with a 256-entry EMA codebook!
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim
        self.predictor = nn.Sequential(
            nn.Linear(dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, dim),
        )
        # Initialize predictor near leaky AR1 (0.75 * x_{t-1})
        with torch.no_grad():
            for p in self.predictor.parameters():
                p.mul_(0.05)
        self.register_buffer("ar_leak", torch.tensor(0.72, dtype=torch.float32))
        self.vq = VectorQuantize(
            dim=dim,
            codebook_size=256,
            decay=0.99,
            commitment_weight=0.5,
            kmeans_init=True,
            threshold_ema_dead_code=2,
        )

    def predict_next(self, prev1: torch.Tensor, prev2: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([prev1, prev2], dim=-1)
        # Contractive leaky skip guarantees closed-loop BIBO stability!
        pred = self.ar_leak * prev1 + 0.35 * torch.tanh(self.predictor(cat))
        return pred.clamp(0.0, 9.0)

    def forward_sequence(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Closed-loop sequential rollout over (B, T, D) so encoder & decoder stay 100% synchronized."""
        B, T, D = x_seq.shape
        prev1 = torch.zeros((B, D), device=x_seq.device, dtype=x_seq.dtype)
        prev2 = torch.zeros((B, D), device=x_seq.device, dtype=x_seq.dtype)
        recons = []
        indices = []
        commit_sum = x_seq.new_zeros(())

        for t in range(T):
            pred = self.predict_next(prev1, prev2)
            res = x_seq[:, t] - pred
            q_res, ix, c_loss = self.vq(res)
            x_hat = (pred + q_res).clamp_min(0.0)
            recons.append(x_hat)
            indices.append(ix)
            commit_sum = commit_sum + c_loss.mean()
            prev2 = prev1.detach() if self.training else prev1
            prev1 = x_hat.detach() if self.training else x_hat

        return torch.stack(recons, dim=1), torch.stack(indices, dim=1), commit_sum / float(T)

    @torch.no_grad()
    def encode(self, x_np: np.ndarray) -> np.ndarray:
        self.eval()
        dev = next(self.parameters()).device
        arr = np.asarray(x_np, dtype=np.float32)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        outs = []
        for s in range(0, len(arr), 512):
            tx = torch.from_numpy(arr[s : s + 512]).to(dev)
            _, ix, _ = self.forward_sequence(tx)
            outs.append(ix.cpu().numpy().astype(np.uint8))
        out = np.concatenate(outs, axis=0)
        return out[0] if single else out

    @torch.no_grad()
    def decode(self, codes_np: np.ndarray) -> np.ndarray:
        self.eval()
        dev = next(self.parameters()).device
        arr = np.asarray(codes_np, dtype=np.uint8)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        B, T = arr.shape
        codebook = self.vq.get_output_from_indices(torch.arange(256, device=dev))  # (256, D)
        tc = torch.from_numpy(arr.copy()).long().to(dev)
        prev1 = torch.zeros((B, self.dim), device=dev)
        prev2 = torch.zeros((B, self.dim), device=dev)
        recons = []
        for t in range(T):
            pred = self.predict_next(prev1, prev2)
            q_res = codebook[tc[:, t]]
            x_hat = (pred + q_res).clamp_min(0.0)
            recons.append(x_hat)
            prev2 = prev1
            prev1 = x_hat
        out = torch.stack(recons, dim=1).cpu().numpy().astype(np.float32)
        return out[0] if single else out


def train_kmeans_vq(train_seqs: List[np.ndarray], seed: int = 42) -> Tuple[Callable, Callable]:
    """Exact 256-centroid K-Means + cKDTree Voronoi lookup."""
    all_x = np.concatenate(train_seqs, axis=0).astype(np.float32)
    rng = np.random.default_rng(seed)
    if len(all_x) > 60000:
        sub = all_x[rng.choice(len(all_x), 60000, replace=False)]
    else:
        sub = all_x
    km = MiniBatchKMeans(n_clusters=256, random_state=seed, batch_size=2048, n_init=5, max_iter=150)
    km.fit(sub)
    centers = np.maximum(km.cluster_centers_.astype(np.float32), 0.0)
    # Reserve the quietest cluster explicitly at exact zero if training has silent frames
    if ((sub ** 2).sum(axis=1) <= 1e-4).any():
        quiet_idx = int((centers ** 2).sum(axis=1).argmin())
        centers[quiet_idx] = 0.0
    tree = cKDTree(centers)

    def encode_fn(x_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_np, dtype=np.float32)
        shape = arr.shape[:-1]
        ix = tree.query(arr.reshape(-1, arr.shape[-1]))[1]
        return ix.reshape(shape).astype(np.uint8)

    def decode_fn(codes_np: np.ndarray) -> np.ndarray:
        c = np.asarray(codes_np, dtype=np.uint8)
        return centers[c]

    return encode_fn, decode_fn


def train_neural_frame_baseline(
    kind: str,
    train_seqs: List[np.ndarray],
    val_seqs: List[np.ndarray],
    seed: int = 42,
    epochs: int = 30,
    lr: float = 2e-3,
    device: str | None = None,
) -> Tuple[Callable, Callable, NeuralFrameCodec]:
    """Train VQ-EMA, RVQ-EMA, FSQ, LFQ, or BSQ under matched 30-epoch AdamW protocol."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    all_tr = np.concatenate(train_seqs, axis=0).astype(np.float32)
    if len(all_tr) > 36000:
        all_tr = all_tr[rng.choice(len(all_tr), 36000, replace=False)]
    all_va = np.concatenate(val_seqs, axis=0).astype(np.float32)
    if len(all_va) > 10000:
        all_va = all_va[rng.choice(len(all_va), 10000, replace=False)]

    x_tr = torch.from_numpy(all_tr).to(dev)
    x_va = torch.from_numpy(all_va).to(dev)

    model = NeuralFrameCodec(kind, in_dim=x_tr.shape[1], hidden=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    gen = torch.Generator().manual_seed(seed)

    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for batch_ids in torch.randperm(len(x_tr), generator=gen).split(256):
            xb = x_tr[batch_ids.to(dev)]
            pred, _, extra = model(xb)
            loss = (pred - xb).square().mean() + extra.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_err = (model(x_va)[0].clamp_min(0.0) - x_va).square().mean().item()
        if val_err < best_val:
            best_val = val_err
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    table = model.export_lookup_table()

    def encode_fn(x_np: np.ndarray) -> np.ndarray:
        return model.encode(x_np)

    def decode_fn(codes_np: np.ndarray) -> np.ndarray:
        return table[np.asarray(codes_np, dtype=np.uint8)]

    return encode_fn, decode_fn, model


def train_predictive_vq(
    train_seqs: List[np.ndarray],
    val_seqs: List[np.ndarray],
    seed: int = 42,
    epochs: int = 25,
    chunk_len: int = 20,
    lr: float = 2e-3,
    device: str | None = None,
) -> Tuple[Callable, Callable, PredictiveVQModel]:
    """Train closed-loop Predictive-VQ (DPCM-EMA) on contiguous trajectory chunks."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    chunks = []
    for seq in train_seqs:
        s = np.asarray(seq, dtype=np.float32)
        if len(s) < chunk_len:
            chunks.append(np.pad(s, ((0, chunk_len - len(s)), (0, 0)), mode="edge"))
        else:
            for st in range(0, len(s) - chunk_len + 1, chunk_len // 2):
                chunks.append(s[st : st + chunk_len])
    arr = np.stack(chunks, axis=0)
    if len(arr) > 3200:
        arr = arr[rng.choice(len(arr), 3200, replace=False)]

    val_c = []
    for seq in val_seqs[: min(150, len(val_seqs))]:
        s = np.asarray(seq, dtype=np.float32)
        if len(s) >= chunk_len:
            val_c.append(s[:chunk_len])
    val_t = torch.from_numpy(np.stack(val_c, axis=0)).to(dev)
    tr_t = torch.from_numpy(arr).to(dev)

    model = PredictiveVQModel(dim=tr_t.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    gen = torch.Generator().manual_seed(seed)
    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(tr_t), generator=gen).split(128):
            xb = tr_t[ids.to(dev)]
            pred, _, extra = model.forward_sequence(xb)
            loss = (pred - xb).square().mean() + extra
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vp, _, _ = model.forward_sequence(val_t)
            verr = (vp - val_t).square().mean().item()
        if verr < best_val:
            best_val = verr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.encode, model.decode, model
