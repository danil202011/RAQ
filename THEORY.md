# RAQ: Mathematical Formulation

The [RAQ v2 research note in Russian](THEORY_V2_RU.md) covers the 24 kHz codec, a fixed-rate search experiment and a proposed shared trajectory for successive streams. The original 400 bit/s model is described below.

## 1. Geometric Parameterization

For a latent sequence $\mathbf{x}_{1:T} \in \mathbb{R}^{T \times D}$ ($D = 16$, $50\text{ Hz}$ frame rate, $K = 256$ discrete symbols = `1 uint8 byte / 20 ms`):

- **Zero-State Silence Token ($b = 0$):** Exact zero state with high isotropic precision ($\mathbf{\Lambda}_0 = 100\,\mathbf{I}_D$, $\mathbf{h}_0 = \mathbf{0}$) and zero coupling gates ($g_0 = (0, 0)$), guaranteeing zero silence leakage.
- **Radon Hyperplane Sheets ($b \in \{1, \dots, 223\}$):** Each symbol parameterizes an orthonormal frame $\mathbf{U}_b \in \mathrm{St}(D, r)$ (obtained via differentiable QR retraction with positive diagonal normalization), an affine offset $\boldsymbol{\tau}_b \in \mathbb{R}^r$, a precision weight $\kappa_b > 0$, directed inter-frame coupling gates $(g_b^{\text{in}}, g_b^{\text{out}}) \in (0, 1)^2$, and a tridiagonal 1D continuity-PDE transport matrix $\mathbf{T}_b \in \mathbb{R}^{D \times D}$:

$$
\mathbf{\Lambda}_b = \varepsilon_0 \mathbf{I}_D + \kappa_b \mathbf{U}_b \mathbf{U}_b^\top, \qquad \mathbf{h}_b = \kappa_b \mathbf{U}_b \boldsymbol{\tau}_b
$$

  Each symbol constrains $r$ orthogonal directions ($\mathbf{U}_b^\top \mathbf{x}_t = \boldsymbol{\tau}_b$). Neighboring frames have distinct states coupled through the transport penalty. The positive regularizer makes the joint solution unique even when the affine constraints are dependent or inconsistent.
- **Shockwave Boundary Tokens ($b \in \{224, \dots, 255\}$):** Full-rank ($r = D$) boundary operators with low coupling gates ($g_b \to 0$) to sever temporal smoothing at acoustic onsets and transients without pre-echo.

## 2. Exact $O(T)$ Variational Decoder (Block-Thomas)

Given a discrete byte sequence $b_{1:T} \in \{0, \dots, 255\}^T$, the decoder solves the global quadratic variational problem:

$$
\hat{\mathbf{x}}_{1:T} = \arg\min_{\mathbf{x}_{1:T}} \sum_{t=1}^{T} \left( \frac{1}{2} \mathbf{x}_t^\top \mathbf{\Lambda}_{b_t} \mathbf{x}_t - \mathbf{h}_{b_t}^\top \mathbf{x}_t \right) + \frac{1}{2} \sum_{t=1}^{T-1} g_{t, t+1} \left(\mathbf{x}_{t+1} - \mathbf{T}_{t, t+1} \mathbf{x}_t\right)^\top \mathrm{diag}(\boldsymbol{\omega}_0) \left(\mathbf{x}_{t+1} - \mathbf{T}_{t, t+1} \mathbf{x}_t\right)
$$

where:
- $g_{t, t+1} = \mathrm{smoothmin}(g_{b_t}^{\text{out}}, g_{b_{t+1}}^{\text{in}})$ is the bilateral temporal coupling gate,
- $\mathbf{T}_{t, t+1} = \frac{1}{2}(\mathbf{T}_{b_t} + \mathbf{T}_{b_{t+1}})$ is the tridiagonal frequency-advection operator,
- $\boldsymbol{\omega}_0 = \mathrm{softplus}(\tilde{\boldsymbol{\omega}}) \in \mathbb{R}_+^D$ is a learned per-dimension stiffness vector.

Because the Hessian is symmetric positive-definite and block-tridiagonal, the exact global minimum is computed in $O(T D^3)$ via Block-Thomas Cholesky factorization.

## 3. Encoder & Training Objective

- **Encoding:** A perpendicular Radon-distance pre-sieve narrows 255 active operators to top-$K_0$ candidates, followed by a forward Riccati information filter and Red-Black bipartite Iterated Conditional Modes (ICM) sweeps.
- **Training:** End-to-end straight-through gradient flow to the neural encoder/decoder, direct reconstruction loss on the Block-Thomas output, Grassmannian repulsion loss ($-\log \det(0.02\,\mathbf{I} + \sum_k \mathbf{U}_k \mathbf{U}_k^\top)$) to prevent hyperplane collapse, and an adaptive dual usage subsidy (or Rate-Distortion Lagrangian bit-cost penalty $\lambda (-\log_2 p_b)$ in `RAQ-RD`).
