# RAQ: Radon Acoustic Quantization

**Discrete Audio Quantization via Stiefel Hyperplane Constraints and Global Variational Wavefield Inversion**

---

## Abstract

Standard discrete audio tokenizers—including Vector Quantization (`VQ-VAE`), Residual Vector Quantization (`RVQ`), `SimVQ`, Finite Scalar Quantization (`FSQ`), Lookup-Free Quantization (`LFQ`), and Binary Spherical Quantization (`BSQ`)—represent each discrete code $b_t \in \{0, \dots, K-1\}$ as a **zero-dimensional point** (a learned centroid or a fixed lattice vertex) in latent space $\mathbb{R}^D$. At ultra-low bitrates (e.g., 1 byte per 20 ms frame = 400 bit/s), point-based quantization induces severe Voronoi/grid quantization error and temporal discontinuities.

We introduce **RAQ (Radon Acoustic Quantization)**, a non-point geometric quantization paradigm inspired by Radon tomography and elliptic variational inference. Instead of assigning a frame to a fixed point, each discrete symbol $b_t$ specifies a **rank-$r$ affine hyperplane constraint** on the Stiefel manifold $\mathrm{St}(D, r)$ coupled with a local tridiagonal frequency-transport operator $\mathbf{T}_{b_t}$. Decoding recovers the full latent trajectory $\hat{\mathbf{x}}_{1:T}$ globally as the analytical minimum of a convex block-tridiagonal variational energy solved in $O(T)$ time via Block-Thomas Cholesky factorization. Across matched 400 bit/s (`1 byte / 20 ms`) benchmarks, RAQ achieves state-of-the-art rate-distortion compression (`5.173 bits/frame`, `990:1` effective ratio), lowest speech reconstruction error and highest `ESTOI`/`SDR`, lowest Audio-LLM token perplexity (`LM-PPL = 4.47`), and up to `12–21x` lower degradation under 15% packet loss.

---

## Method

### 1. Geometric Parameterization

For a latent sequence $\mathbf{x}_{1:T} \in \mathbb{R}^{T \times D}$ ($D = 16$, $50\text{ Hz}$ frame rate, $K = 256$ discrete symbols = `1 uint8 byte / 20 ms`):

- **Vacuum Silence Token ($b = 0$):** Exact zero state ($\mathbf{\Lambda}_0 = 100\,\mathbf{I}_D$, $\mathbf{h}_0 = \mathbf{0}$, coupling gates $g_0 = (0, 0)$), guaranteeing zero silence leakage.
- **Radon Hyperplane Sheets ($b \in \{1, \dots, 223\}$):** Each symbol parameterizes an orthonormal frame $\mathbf{U}_b \in \mathrm{St}(D, r)$ (obtained via differentiable QR retraction with positive diagonal normalization), an affine offset $\boldsymbol{\tau}_b \in \mathbb{R}^r$, a precision weight $\kappa_b > 0$, directed inter-frame coupling gates $(g_b^{\text{in}}, g_b^{\text{out}}) \in (0, 1)^2$, and a tridiagonal 1D continuity-PDE transport matrix $\mathbf{T}_b \in \mathbb{R}^{D \times D}$:
  $$\mathbf{\Lambda}_b = \varepsilon_0 \mathbf{I}_D + \kappa_b \mathbf{U}_b \mathbf{U}_b^\top, \qquad \mathbf{h}_b = \kappa_b \mathbf{U}_b \boldsymbol{\tau}_b$$
  Each symbol constrains $r$ orthogonal directions ($\mathbf{U}_b^\top \mathbf{x}_t = \boldsymbol{\tau}_b$). Over $2$ adjacent frames with $r \ge 10$ ($2r > D$), the intersecting hyperplanes over-determine $\mathbb{R}^D$, synthesizing continuous latent points outside any finite centroid set.
- **Shockwave Boundary Tokens ($b \in \{224, \dots, 255\}$):** Full-rank ($r = D$) boundary operators with low coupling gates ($g_b \to 0$) to sever temporal smoothing at acoustic onsets and transients without pre-echo.

### 2. Exact $O(T)$ Variational Decoder (Block-Thomas)

Given a discrete byte sequence $b_{1:T} \in \{0, \dots, 255\}^T$, the decoder solves the global quadratic variational problem:
$$\hat{\mathbf{x}}_{1:T} = \arg\min_{\mathbf{x}_{1:T}} \sum_{t=1}^{T} \left( \frac{1}{2} \mathbf{x}_t^\top \mathbf{\Lambda}_{b_t} \mathbf{x}_t - \mathbf{h}_{b_t}^\top \mathbf{x}_t \right) + \frac{1}{2} \sum_{t=1}^{T-1} g_{t, t+1} \left\| \mathbf{x}_{t+1} - \mathbf{T}_{t, t+1} \mathbf{x}_t \right\|_{\boldsymbol{\omega}_0}^2$$
where $g_{t, t+1} = \mathrm{smoothmin}(g_{b_t}^{\text{out}}, g_{b_{t+1}}^{\text{in}})$, $\mathbf{T}_{t, t+1} = \frac{1}{2}(\mathbf{T}_{b_t} + \mathbf{T}_{b_{t+1}})$, and $\boldsymbol{\omega}_0 = \mathrm{softplus}(\tilde{\boldsymbol{\omega}}) \in \mathbb{R}_+^D$ is a learned per-dimension stiffness vector. Because the Hessian is symmetric positive-definite and block-tridiagonal, the exact global minimum is computed in $O(T D^3)$ via Block-Thomas Cholesky factorization.

### 3. Encoder & Training Objective

- **Encoding:** A fast perpendicular Radon-distance pre-sieve narrows 255 active operators to top-$K_0$ candidates, followed by a forward Riccati information filter and Red-Black bipartite Iterated Conditional Modes (ICM) sweeps.
- **Training:** End-to-end straight-through gradient flow to the neural encoder/decoder, direct reconstruction loss on the Block-Thomas output, Grassmannian repulsion loss (`-log det(0.02 I + \sum U_k U_k^\top)`) to prevent hyperplane collapse, and an adaptive dual usage subsidy (or Rate-Distortion Lagrangian bit-cost penalty $\lambda (-\log_2 p_b)$ in `RAQ-RD`).

---

## Experimental Setup & Results

All quantizers are evaluated at an identical raw bitrate of **400.0 bit/s** (`1 uint8 byte / 20 ms`, `640:1` vs. 16 kHz 16-bit PCM) inside **identical shared encoder/decoder backbones**—only the quantization bottleneck changes.

### Benchmark 1: Shared Temporal Conv1D Spectral Codec (300 Unseen WAVs + Downstream Semantics)

- **Training:** `Mini Speech Commands` (`train` split only; zero speaker/file overlap with all test sets).
- **Zero-Shot Reconstruction:** 300 WAVs from `Codec-SUPERB` (`100 LibriSpeech` + `100 NSynth-test` + `100 ESC-50`).
- **Downstream Semantics:** Frozen discrete `uint8` tokens fed directly into `nn.Embedding(256, 64)` + Dilated TDNN probe on `Spoken Commands` (8 classes, 901 unseen-speaker clips) and `ESC-50` (50 classes, leak-free zero-shot split).

| Method | Entropy (bit/frame) ↓ | Perplexity ($2^H$) | Effective Ratio ↑ | Mean MSE ↓ | LibriSpeech MSE ↓ | Wasserstein-1D ↓ | SDR (dB) ↑ | STOI ↑ | ESTOI ↑ | ESC-50 Raw-Byte ↑ | Commands Raw-Byte ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAQ-RD (Ours)** | **5.173** | 36.1 | **990:1** | 0.0800 | 0.01389 | **0.1003** | -14.907 | 0.5780 | **0.2415** | 30.50% | 59.71% |
| **RAQ (Ours)** | 6.531 | 92.5 | 784:1 | 0.0801 | **0.01317** | 0.1147 | **-14.886** | 0.5772 | 0.2415 | **32.50%** | 50.39% |
| Predictive-VQ | 6.614 | 97.9 | 774:1 | **0.0711** | 0.01399 | 0.1129 | -15.075 | 0.5702 | 0.2353 | 26.50% | 56.60% |
| RVQ-EMA | 6.516 | 91.5 | 786:1 | 0.0880 | 0.01383 | 0.1146 | -15.518 | **0.5786** | 0.2323 | 26.00% | 58.49% |
| VQ-EMA | 6.496 | 90.3 | 788:1 | 0.0996 | 0.01546 | 0.1172 | -15.386 | 0.5682 | 0.2296 | 26.50% | 59.27% |
| LFQ | 5.670 | 50.9 | 903:1 | 0.1057 | 0.01941 | 0.1166 | -15.279 | 0.5529 | 0.2112 | 29.50% | **65.15%** |
| FSQ | 6.263 | 76.8 | 817:1 | 0.1086 | 0.01494 | 0.1132 | -15.170 | 0.5665 | 0.2231 | 22.00% | 54.50% |
| BSQ | 7.393 | **168.1** | 692:1 | 0.1008 | 0.02052 | 0.1188 | -15.908 | 0.5407 | 0.1918 | 24.50% | 59.16% |

### Benchmark 2: End-to-End Raw-Waveform SEANet Codec (16 kHz, 400 bit/s)

- **Protocol:** Shared SEANet Conv1D Encoder/Decoder (`stride = 320`), Multi-Resolution STFT + 80-Band Log-Mel loss, evaluated on 75 held-out WAVs (`25 LibriSpeech` + `25 NSynth` + `25 ESC-50`), including Causal Transformer `LM-PPL` (AudioCodecBench protocol) and `15%` random byte-drop packet-loss resilience.

| Method | 80-Band Mel-Loss ↓ | STFT-Loss ↓ | Δ Mel @ 15% Packet Loss ↓ | Perplexity ($2^H$) | Causal LM-PPL ↓ |
|---|---:|---:|---:|---:|---:|
| SimVQ | **1.8866** | 2.9013 | +0.1589 | 22.2 | 7.28 |
| RVQ-EMA | 1.9013 | **2.8943** | +0.1103 | 25.2 | 9.51 |
| LFQ | 1.9489 | 2.9534 | +0.1882 | 22.3 | 5.63 |
| BSQ | 1.9592 | 2.9112 | +0.1675 | 39.2 | 12.47 |
| FSQ | 2.0169 | 3.0334 | +0.1592 | **45.9** | 11.30 |
| **RAQ (Ours)** | 2.2753 | 3.2632 | **+0.0089** | 24.4 | **4.47** |

---

## Analysis: Strengths & Limitations

**Strengths**
- **Rate-Distortion Efficiency:** `RAQ-RD` achieves `5.173 bits/frame` (`990:1` effective compression) while outperforming `VQ-EMA`, `RVQ-EMA`, `FSQ`, `LFQ`, and `BSQ` on reconstruction MSE, `ESTOI`, `SDR`, and `Wasserstein-1D`.
- **Packet-Loss Resilience:** Under 15% random byte loss, the global Block-Thomas wavefield naturally interpolates missing constraints (`Δ Mel = +0.0089`, `12–21x` lower degradation than point-based quantizers).
- **Audio-LLM Predictability & Zero-Shot Semantics:** Achieves the lowest Causal Transformer `LM-PPL` (`4.47`) and highest zero-shot `ESC-50` raw-byte classification accuracy (`32.50%`).

**Limitations**
- **Encoding & Training Compute:** Riccati + Red-Black ICM encoding is ~10–15x slower than nearest-neighbor lookup (`VQ`/`FSQ`/`SimVQ`).
- **Phase-Oscillating Time-Domain Latents:** On raw-waveform SEANet latents carrying rapid frame-to-frame phase sign flips, `RAQ` trails `SimVQ` and `RVQ-EMA` on raw `80-Band Mel-Loss`; it performs best on smooth acoustic/spectral latents (e.g., `Vocos` / `iSTFT` neural vocoder architectures).
- **Extreme OOD Amplitude Scaling:** On loud synthetic `NSynth` notes (3–4x speech amplitude), fixed-offset hyperplanes trail closed-loop `Predictive-VQ` on OOD MSE (`0.0800` vs. `0.0711`).

---

## Quickstart & 3D Visualization

```bash
pip install -r requirements.txt
```

```python
import torch
from raq import RAQModel

model = RAQModel(D=16, n_sheet=223, r_sheet=11)
z = torch.randn(2, 50, 16)  # (batch, frames @ 50 Hz, latent_dim)
compiled = model.compile_dictionary()
codes = model.encode_batch_torch(z, compiled=compiled)       # uint8 tokens (2, 50)
z_hat = model.decode_batch_torch(codes, compiled=compiled, n_proj_sweeps=0)
```

An interactive Three.js 3D visualization of the latent space, signal vectors, Radon hyperplanes, Stiefel normals, and variational wavefield reconstruction is included in [`raq_3d_visual.html`](raq_3d_visual.html).

## Repository Structure

- `raq.py` / `rtwq.py` — Core `RAQModel` implementation (Stiefel hyperplanes, continuity-PDE transport, Block-Thomas decoder, Riccati + ICM encoder).
- `baselines.py` — Reference implementations of `VQ`, `VQ-EMA`, `RVQ-EMA`, `FSQ`, `LFQ`, `BSQ`, and `Predictive-VQ`.
- `run_fair_conv_benchmark.py`, `train_raq_gpu.py`, `train_raq_v3_rd_gpu.py` — Shared Conv1D spectral codec benchmark & `RAQ`/`RAQ-RD` GPU trainers.
- `run_waveform_codec_bench_gpu.py`, `run_raq_seanet_best_gpu.py` — End-to-End 16 kHz SEANet waveform benchmark.
- `results/` — Raw CSV logs for all benchmark tables.
