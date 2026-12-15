# RAQ — Radon Acoustic Quantization

**Discrete audio quantization with intersecting hyperplanes instead of fixed codebook points.**  
*(Full mathematical formulation is in [`THEORY.md`](THEORY.md).)*

---

## Core Idea (In Plain Words)

Standard audio quantizers (`VQ-VAE`, `RVQ`, `SimVQ`, `FSQ`, `LFQ`, `BSQ`) store **fixed points** (centroids or grid vertices). Each 20 ms audio frame is rounded to the nearest point in the table.

**RAQ** works differently:
1. **Hyperplanes instead of points:** Each byte (`0..255`) defines a tilted **hyperplane** in continuous latent space, not a single point.
2. **Intersections across time:** One hyperplane leaves room to slide, but 2–3 consecutive frames tilted at different angles **intersect** and pinpoint an exact continuous audio state that never existed in any fixed codebook.
3. **Global elastic wavefield:** The decoder does not reconstruct frames one by one. It pulls a single continuous trajectory (like an elastic string) through all hyperplane intersections at once—and instantly releases the tension on silence or sharp transients so attacks stay crisp.
4. **Built-in fault tolerance:** Because adjacent hyperplanes support each other along the trajectory, even if 15% of bytes are randomly dropped, the neighboring planes naturally bridge the gap.

---

## Benchmark Results (400 bit/s = 1 byte / 20 ms)

All methods were evaluated inside the **exact same encoder/decoder** at the same raw bitrate (`400.0 bit/s`, `640:1` vs. 16 kHz PCM). Only the quantizer changes.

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

## Strengths & Limitations

**Strengths**
- **Compression:** `RAQ-RD` reaches `990:1` (`5.173 bits/frame`) while beating `VQ-EMA`, `RVQ-EMA`, `FSQ`, `LFQ`, and `BSQ` on reconstruction quality.
- **Packet-loss resilience:** `12–21x` lower quality drop under 15% random byte loss (`Δ Mel = +0.0089`).
- **Audio-LLM & Zero-Shot Semantics:** Lowest Causal Transformer perplexity (`LM-PPL = 4.47`) and highest zero-shot `ESC-50` raw-byte accuracy (`32.50%`).

**Limitations**
- **Compute:** Encoding/training is ~10–15x slower than simple nearest-neighbor lookup (`VQ`/`FSQ`/`SimVQ`).
- **Raw phase latents:** Works best on smooth spectral/acoustic latents (e.g., `Vocos` / `iSTFT`); trails `SimVQ` and `RVQ-EMA` on raw time-domain SEANet phase latents.
- **Extreme OOD amplitude:** On loud synthetic `NSynth` notes, trails closed-loop `Predictive-VQ` on OOD MSE (`0.0800` vs. `0.0711`).

---

## Quickstart & 3D Visualization

```bash
pip install -r requirements.txt
```

```python
import torch
from raq import RAQModel

model = RAQModel(D=16, n_sheet=223, r_sheet=11)
z = torch.randn(2, 50, 16)
compiled = model.compile_dictionary()
codes = model.encode_batch_torch(z, compiled=compiled)
z_hat = model.decode_batch_torch(codes, compiled=compiled, n_proj_sweeps=0)
```

- **Full math & complexity:** [`THEORY.md`](THEORY.md)
- **Interactive 3D visualization:** [`raq_3d_visual.html`](raq_3d_visual.html)
- **Raw benchmark CSVs:** [`results/`](results/)
