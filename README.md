# RAQ — Radon Acoustic Quantization

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Discrete neural audio codec using intersecting Multi-Rank Stiefel hyperplanes + global Block-Thomas wavefield inversion instead of VQ codebooks or FSQ grids.**  
*(Full mathematical formulation is in [`THEORY.md`](THEORY.md), [`THEORY_V2_RU.md`](THEORY_V2_RU.md), and [`THEORY_V3_RU.md`](THEORY_V3_RU.md).)*

---

## New: Studio 24 kHz Direct Haar-200D RAQ Codec (Pretrained Weights + Audio Samples)

Unlike bottleneck-autoencoder codecs that lose articulation before quantization, **RAQ Studio 24 kHz** ([`raq_codec_24k.py`](raq_codec_24k.py)) applies an exact **lossless Haar-pair transform** ($u_t = \frac{a_t+b_t}{\sqrt{2}}$ level, $v_t = \frac{b_t-a_t}{\sqrt{2}}$ intra-pair motion) on 100-bin 24 kHz mel frames (`0.000000` pre-quantization error) and quantizes the 200D state directly with **rate-scalable Multi-Rank Stiefel RAQ strings** (`1.5 / 3.0 / 6.0 / 12.0 kbps`, `256:1` down to `32:1` compression from a single checkpoint) + **Two-Sided 255-Code Cavity Search (`v3`)** + **Zero-Init Residual PostNet**.

- **Pretrained Weights (MIT License — free for commercial use, modification & redistribution):** [`checkpoints/raq_haar200d_24k_32s.pt`](checkpoints/raq_haar200d_24k_32s.pt) (`17.6 MB`)
- **Rapid Russian Tongue-Twister Audio Samples (`samples/skorogovorka/`):**
  - Original 24 kHz Source: [`samples/skorogovorka/source_24k.wav`](samples/skorogovorka/source_24k.wav)
  - **RAQ 12.0 kbps (`32:1` compression, 32 strings + v3 cavity search):** [`samples/skorogovorka/raq_12kbps_32x.wav`](samples/skorogovorka/raq_12kbps_32x.wav)
  - **RAQ 6.0 kbps (`64:1` compression, 16 strings + v3 cavity search):** [`samples/skorogovorka/raq_6kbps_64x.wav`](samples/skorogovorka/raq_6kbps_64x.wav)

### Head-to-Head vs. Official Meta EnCodec 24 kHz (Unseen 24 kHz Speech Benchmark)

| Rate | Compression (vs. 24 kHz 16-bit PCM) | Meta EnCodec 24 kHz Mel-L1 ↓ | **RAQ Haar-200D + v3 Search Mel-L1 ↓** |
|---:|---:|---:|---:|
| `1.5 kbps` (4 strings) | **`256:1`** | `0.8785` | **`0.4830`** |
| `3.0 kbps` (8 strings) | **`128:1`** | `0.7774` | **`0.3770`** |
| `6.0 kbps` (16 strings) | **`64:1`** | `0.7209` | **`0.2970`** |
| `12.0 kbps` (32 strings) | **`32:1`** | `0.6782` | **`0.2300`** |

### Studio 24 kHz CLI & Python Quickstart

```bash
pip install -r requirements.txt

# Compress any WAV/OGG/FLAC to a compact .raq bitstream (1.5, 3.0, 6.0, or 12.0 kbps)
python raq_codec_24k.py compress samples/skorogovorka/source_24k.wav out_12k.raq --kbps 12 --recon recon_12k.wav
python raq_codec_24k.py compress samples/skorogovorka/source_24k.wav out_6k.raq  --kbps 6  --recon recon_6k.wav

# Decompress .raq back to 24 kHz WAV
python raq_codec_24k.py decompress out_12k.raq decoded_24k.wav
```

```python
from raq_codec_24k import RAQStudio24kPipeline

codec = RAQStudio24kPipeline()  # auto-loads checkpoints/raq_haar200d_24k_32s.pt
codec.compress_file("samples/skorogovorka/source_24k.wav", "clip.raq", kbps=12.0)
codec.decompress_file("clip.raq", "clip_decoded.wav")
```

---

## Core Idea

Standard audio quantizers (`VQ-VAE`, `RVQ`, `SimVQ`, `FSQ`, `LFQ`, `BSQ`) store **fixed points** (centroids or grid vertices). Each 20 ms audio frame is rounded to the nearest point in the table.

**RAQ** works differently:
1. **Hyperplanes instead of points:** Each byte (`0..255`) defines a tilted **Stiefel affine hyperplane** of rank $r \in \{3, 5, 7, 8\}$ in continuous space, not a single point.
2. **Intersections across time:** Each affine slice leaves $D - r$ directions free. Temporal Continuity-PDE coupling lets measurements from neighboring frames constrain those directions, so the state reconstructed from a byte adapts continuously to its acoustic context.
3. **Global elastic wavefield:** The decoder does not reconstruct frames independently. It solves a symmetric positive-definite block-tridiagonal variational boundary-value problem in exact $O(T D^3)$ time via **Block-Thomas Cholesky elimination**—and instantly releases string tension on silence or sharp consonant bursts so attacks stay crisp.
4. **Built-in fault tolerance:** Because adjacent hyperplanes support each other along the trajectory, even if 15% of bytes are randomly dropped, neighboring planes naturally bridge the gap.

---

## Low-Bitrate Core Quantizer Benchmark (400 bit/s = 1 byte / 20 ms)

All methods below were evaluated inside the **exact same encoder/decoder** at the same raw bitrate (`400.0 bit/s`, `640:1` vs. 16 kHz PCM). Only the quantizer changes.

### 1. Shared Conv1D Spectral Codec (300 Unseen WAVs + Downstream Semantics)

| Method | Entropy ↓ | Perplexity ($2^H$) | Effective Compression ↑ | Mean MSE ↓ | LibriSpeech MSE ↓ | Wasserstein ↓ | SDR (dB) ↑ | STOI ↑ | ESTOI ↑ | ESC-50 Raw-Byte ↑ | Commands Raw-Byte ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAQ-RD (Ours)** | **5.173** | 36.1 | **990:1** | 0.0800 | 0.01389 | **0.1003** | -14.907 | 0.5780 | **0.2415** | 30.50% | 59.71% |
| **RAQ (Ours)** | 6.531 | 92.5 | 784:1 | 0.0801 | **0.01317** | 0.1147 | **-14.886** | 0.5772 | 0.2415 | **32.50%** | 50.39% |
| Predictive-VQ | 6.614 | 97.9 | 774:1 | **0.0711** | 0.01399 | 0.1129 | -15.075 | 0.5702 | 0.2353 | 26.50% | 56.60% |
| RVQ-EMA | 6.516 | 91.5 | 786:1 | 0.0880 | 0.01383 | 0.1146 | -15.518 | **0.5786** | 0.2323 | 26.00% | 58.49% |
| VQ-EMA | 6.496 | 90.3 | 788:1 | 0.0996 | 0.01546 | 0.1172 | -15.386 | 0.5682 | 0.2296 | 26.50% | 59.27% |
| LFQ | 5.670 | 50.9 | 903:1 | 0.1057 | 0.01941 | 0.1166 | -15.279 | 0.5529 | 0.2112 | 29.50% | **65.15%** |
| FSQ | 6.263 | 76.8 | 817:1 | 0.1086 | 0.01494 | 0.1132 | -15.170 | 0.5665 | 0.2231 | 22.00% | 54.50% |
| BSQ | 7.393 | **168.1** | 692:1 | 0.1008 | 0.02052 | 0.1188 | -15.908 | 0.5407 | 0.1918 | 24.50% | 59.16% |

### 2. End-to-End Raw-Waveform SEANet Codec (16 kHz, 400 bit/s)

| Method | 80-Band Mel-Loss ↓ | STFT-Loss ↓ | Δ Mel @ 15% Packet Loss ↓ | Perplexity ($2^H$) | Causal LM-PPL ↓ |
|---|---:|---:|---:|---:|---:|
| SimVQ | **1.8866** | 2.9013 | +0.1589 | 22.2 | 7.28 |
| RVQ-EMA | 1.9013 | **2.8943** | +0.1103 | 25.2 | 9.51 |
| LFQ | 1.9489 | 2.9534 | +0.1882 | 22.3 | 5.63 |
| BSQ | 1.9592 | 2.9112 | +0.1675 | 39.2 | 12.47 |
| FSQ | 2.0169 | 3.0334 | +0.1592 | **45.9** | 11.30 |
| **RAQ (Ours)** | 2.2753 | 3.2632 | **+0.0089** | 24.4 | **4.47** |

---

## Standalone Core Module & 3D Visualization

```python
import torch
from raq import RAQModel

model = RAQModel(D=16, n_sheet=223, r_sheet=11)
z = torch.randn(2, 50, 16)
compiled = model.compile_dictionary()
codes = model.encode_batch_torch(z, compiled=compiled)
z_hat = model.decode_batch_torch(codes, compiled=compiled, n_proj_sweeps=0)
```

- **Full math & complexity:** [`THEORY.md`](THEORY.md), [`THEORY_V2_RU.md`](THEORY_V2_RU.md), [`THEORY_V3_RU.md`](THEORY_V3_RU.md)
- **Interactive 3D visualizations:** [`raq_3d_visual.html`](raq_3d_visual.html), [`raq_4string_visual.html`](raq_4string_visual.html), [`raq_live_codec.html`](raq_live_codec.html)
- **Raw benchmark CSVs:** [`results/`](results/)

---

## License

Released under the **[MIT License](LICENSE)** — completely free for commercial and non-commercial use, modification, distribution, and private/public deployment (covering source code, model architecture, and pretrained weights).
