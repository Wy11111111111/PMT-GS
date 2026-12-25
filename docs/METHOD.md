# PMT-GS implementation notes

The paper's complete formal derivation is intentionally left to the manuscript. This file maps the
method to the released implementation.

## What PMT-GS changes

The Gaussian parameters (position, scale, rotation, opacity, spherical harmonics) are learned by the
original ATW-GS/3DGS pipeline. At rendering time, instead of continuing with a single transient
anti-aliased window per pixel, PMT-GS represents transmittance with **K independent persistent
components**. Each component has a mass `m_i`, mean `mu_i in R^2`, and covariance `Sigma_i in R^{2x2}`.
Their state is updated by every incoming Gaussian and is kept for the next Gaussian in the same pixel.

The final configuration uses:

```text
dmm_mode = 8        # persistent four-component path in the CUDA rasterizer
K        = 4
beta     = 0.85     # stored in the kernel's aniso_tau argument
eta      = 1.0      # dmm_eta
gamma(x1,x2,x4,x8) = (1.0, 1.0, 1.0, 1.04)   # internal-resolution coverage calibration
hybrid_window = True
```

The kernel entry point is `renderCUDA` in
[`submodules/gaussian-blending/cuda_rasterizer/forward.cu`](../submodules/gaussian-blending/cuda_rasterizer/forward.cu).
`dmm_mode=8` selects the K=4 persistent branch. `dmm_mode=0` with `hybrid_window=True` is the original
ATW-GS hybrid window used for the M0 baseline. `gaussian_blending/__init__.py` exposes the three
additional settings (`dmm_mode`, `dmm_eta`, `dmm_gamma`) in `GaussianRasterizationSettings`.

## Moment-preserving initialization (K=4)

Before occlusion composition, a parent window of mass `M`, centre `mu`, and covariance `Sigma` is
expanded to four components at

```text
mu + (±delta, ±delta),    delta = beta * sqrt(1/12)
```

with equal masses `M/4` and covariance

```text
Sigma_i = ((1 - beta^2) / 12) I.
```

Thus the four components preserve the parent's total mass, first moment (mean) and second moment
(covariance). The choice β=0.85 was frozen before the final full-test evaluation. The ablation
“w/o moment-preserving initialization” changes only this initial covariance to `(1/12) I` while
leaving masses and centres unchanged; it does not remove zeroth- or first-order matching.

## Persistent state versus immediate collapse

Each Gaussian contributes to all four component histories. In the K=4 path the components persist
across successive Gaussians; they are not merged after each Gaussian. The “w/o persistent state”
ablation (P=1) performs the raw-moment merge after every effective Gaussian,

```text
M = sum_i m_i
mu = (sum_i m_i mu_i) / M
Sigma = (sum_i m_i [Sigma_i + (mu_i - mu)(mu_i - mu)^T]) / M,
```

and then re-splits the four components for the next Gaussian. It still computes four components in
each step, so P=1 is not the same operator as K=1.

Dynamic mean/covariance ablations use fixed initial values for the respective moment instead of the
updated state; see [`RESULTS.md`](RESULTS.md) for the measured contributions.

## Coverage calibration

The exponent γ is applied to the per-splat coverage term in the window transfer. We use final
internal-γ `[1.0, 1.0, 1.0, 1.04]` at target scales x1/x2/x4/x8. The supplementary γ=1 ablation keeps
K=4 and β=0.85 unchanged. The release's default evaluation uses this frozen schedule; no per-scene or
per-view parameter tuning is performed.

## Training and evaluation separation

The released training code is the underlying ATW-GS trainer. All reported PMT-GS results use the
corresponding pretrained checkpoints and change only the rasterizer at inference. The new forward
modes are evaluated with `torch.no_grad()`. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for commands.
