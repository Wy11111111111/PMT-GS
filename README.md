<div align="center">

# PMT-GS

### Persistent Multi-Component Transmittance for Anti-Aliased Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)

</div>

## Overview

3D Gaussian Splatting is sensitive to the sampling rate. At a resolution it was not trained on, thin
structures grow thicker, edges lose contrast and gaps between leaves or slats disappear. ATW-GS
addresses this by integrating each splat over a local transmittance window while accumulating
Gaussians front-to-back, keeping one window per pixel.

**PMT-GS keeps four.** We split a pixel's transmittance into four moment-matched components and keep
their mass, mean and covariance alive through the whole Gaussian sequence. The Gaussian parameters
are unchanged: the renderer runs on the original ATW-GS checkpoint, with no fine-tuning or
per-scene parameters.

This repository contains the final renderer, the training/evaluation pipeline, all final result
tables and the qualitative figures from the project.

**Headline results** — four-scale mean, full official test sets, final checkpoint:

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Blender (8 scenes) | ATW-GS | 35.786681 | 0.981235 | 0.019571 |
| Blender (8 scenes) | **PMT-GS** | **37.245989** | **0.982285** | **0.018460** |
| Mip-NeRF 360 (9 scenes) | ATW-GS | 30.000770 | 0.897487 | 0.116533 |
| Mip-NeRF 360 (9 scenes) | **PMT-GS** | **30.381815** | **0.899833** | **0.114280** |

---

## 1. Why resolution matters

The effect is easiest to see at low sampling rate. These are the recommended Figure-1 candidates
from our Mip-NeRF 360 motivation study, rendered at **x1/8** with the same checkpoint:

![Motivation examples on bicycle, ficus and garden at x1/8](assets/fig1_motivation.jpg)

*ATW-GS, PMT-GS and ground truth for `bicycle/view_012`, `ficus/view_168` and `garden/view_016`.
At native x1 both methods are effectively tied; at x1/8 the per-view PSNR gains of PMT-GS are
+2.83, +11.92 and +2.67 dB respectively.*

The comparison with other anti-aliasing renderers tells the same story. Figure 2 shows ficus at
three resolutions:

![Ficus comparison: 3DGS, Mip-Splatting, ATW-GS, PMT-GS, GT at full, 1/4, 1/8](assets/fig2_ficus_qualitative.jpg)

*3DGS / Mip-Splatting / ATW-GS / PMT-GS / GT; red boxes mark the same ROI in every column.*

The full-test numbers confirm where the gain comes from. Both rows use the same checkpoint:

| Dataset | Metric | x1 (native) | x2 | x4 | x8 |
|---|---|---:|---:|---:|---:|
| Blender | PMT − ATW ΔPSNR | −0.000570 | +0.180759 | +1.365604 | +4.291441 |
| Mip-NeRF 360 | PMT − ATW ΔPSNR | +0.000094 | +0.031147 | +0.339532 | +1.153405 |

The renderer is nearly identical to ATW-GS at the training resolution, and separates from it as
the target resolution decreases. The same trend holds for SSIM and LPIPS (see the tables in
[`results/`](results/)).

---

## 2. What PMT-GS does inside a pixel

Each component `i` carries a mass `m_i`, a 2D mean `μ_i` and a 2×2 covariance `Σ_i`. At a split,
the parent window with mass `M`, centre `μ` and covariance `Σ` becomes

```text
δ = β √(1/12),      centres μ + (±δ, ±δ),      masses M/4,
Σ_i = ((1 − β²)/12) I,      β = 0.85.
```

The four components preserve the parent's total mass, mean and second moment. During
front-to-back composition, every component is updated independently: its mean and covariance move
with the incoming Gaussians, and its state persists to the next Gaussian instead of being collapsed
at the end of the current one. Coverage is calibrated at the target scale with
γ = `[1.0, 1.0, 1.0, 1.04]` for x1/x2/x4/x8. The final kernel setting is `dmm_mode=8`,
`β=0.85`, `dmm_eta=1.0`, `hybrid_window=True`.

### Looking inside one pixel

![Real CUDA trace stages on bicycle x1/8](assets/fig4_trace_stages.jpg)

*Figure 4 — a real CUDA trace of the final K=4 kernel on the bicycle x1/8 view. The four panels
show the target pixel's near, intermediate, far and complete shared-depth states. The last panel is
the complete rendered image.*

![Per-window RGB contributions from the real trace](assets/fig4_trace_windows.jpg)

*Accumulated foreground colour of the four persistent windows for the same trace. All four remain
active; their opacity mass sums to 0.450494 at the full image. The fixed ×4 gain in this preview is
for display only.*

The trace also lets us check whether the four-component state improves the quantity an
anti-aliased renderer is supposed to approximate. Against an N=32 fixed-projection reference, the
final PMT-GS is much closer than ATW-GS on the whole image (**51.521 vs 41.264 dB**) and on the
difficult regions: foreground **45.989 vs 35.718**, contour **41.564 vs 30.536**, high-occlusion
**46.557 vs 36.319**. That is a direct, region-resolved measurement of the integration behaviour,
not only an end-to-end image score. Data:
[`results/table3_numerical_integration.csv`](results/table3_numerical_integration.csv).

---

## 3. What each design choice contributes

Blender full test, same checkpoint, final internal-γ. ΔPSNR is relative to full PMT-GS.

| Variant | PSNR | ΔPSNR | Finding |
|---|---:|---:|---|
| Single window (K=1) | 35.965702 | −1.280287 | K1→K2 adds +0.445156, K2→K4 adds +0.835131 dB |
| Two persistent windows (K=2) | 36.410858 | −0.835132 | more components help, with diminishing returns |
| w/o moment-preserving initialization | 35.523998 | −1.721991 | the covariance shrink is essential; this ablation falls below K1 |
| w/o dynamic mean update | 35.251696 | −1.994293 | largest single drop; moving the mean is the dominant dynamic effect |
| w/o dynamic covariance update | 36.925875 | −0.320114 | covariance adds a smaller but consistent gain |
| w/o persistent state (P=1 collapse) | 36.003707 | −1.242282 | four components in one step are not enough; they must persist across Gaussians |
| **PMT-GS (full)** | **37.245989** | 0 | |
| w/o coverage calibration (γ=1) | 37.136924 | −0.109065 | small overall, almost entirely at x8 |

The three same-build full-method controls reproduce the metric to within 0.000122 dB per scene, so
the gaps are not compiler effects. The contribution is also strongly scale-dependent: removing the
dynamic mean costs −5.235825 dB at x8 but only −0.028704 dB at x1. Per-scene and per-scale deltas,
including small exceptions at x1, are in
[`results/table4_ablation_deltas.csv`](results/table4_ablation_deltas.csv).

Overall, the gain does not come from simply having four windows. It requires the moment-preserving
split, both dynamic moments, and persistence of the state across Gaussians.

---

## 4. Additional evaluation

### Multi-seed stability

We trained two additional seeds and evaluated all **8 Blender scenes × 3 seeds**, with all 200
official test views per scene per scale:

| Method | PSNR mean ± std | SSIM mean ± std | LPIPS mean ± std |
|---|---:|---:|---:|
| ATW-GS (M0) | 35.782710 ± 0.003447 | 0.981203 ± 0.000036 | 0.019590 ± 0.000017 |
| PMT-GS | **37.232376 ± 0.012412** | **0.982249 ± 0.000038** | **0.018487 ± 0.000026** |

Paired ΔPSNR for seeds 0/1/2: +1.459308, +1.448493 and +1.441196 dB. Sources:
[`results/multiseed_full8_summary.csv`](results/multiseed_full8_summary.csv) and
[`results/multiseed_full8_per_seed.csv`](results/multiseed_full8_per_seed.csv).

### Cross-model applicability

We replaced the original 2D renderer with PMT-GS on frozen checkpoints of three other base models
(Blender `lego, ship, mic`, all 200 test views × 4 scales, same checkpoint before/after):

| Base model | Original PSNR | +PMT-GS PSNR | ΔPSNR |
|---|---:|---:|---:|
| 3DGS | 24.594427 | 27.341521 | +2.747094 |
| Mip-Splatting | 31.092384 | 37.050021 | +5.957637 |
| Analytic-Splatting | 30.932783 | 37.600061 | +6.667278 |

PMT-GS improves the overall full-test PSNR on all three backbones without changing their
checkpoints. This shows that the persistent multi-component renderer can be used as an
inference-time replacement beyond the ATW-GS backbone. The full per-scale results are in:
[`results/table6_cross_model_generalization.csv`](results/table6_cross_model_generalization.csv).

### Runtime efficiency

Pure-forward CUDA Events benchmark: NVIDIA RTX PRO 6000, four development scenes × five fixed
views × four scales, 10 warm-up + 30 timed renders per view.

| Scale | PSNR at this scale | Median latency | Median FPS | Peak allocated |
|---|---:|---:|---:|---:|
| x1 800×800 | 34.024034 | 19.006 ms | 54.80 | 0.2715 GiB |
| x2 400×400 | 36.125773 | 32.972 ms | 31.05 | 0.2469 GiB |
| x4 200×200 | 38.487089 | 74.664 ms | 13.61 | 0.2391 GiB |
| x8 100×100 | 40.347061 | 217.340 ms | 4.64 | 0.2368 GiB |

Peak allocated memory stays between 0.24 and 0.27 GiB across all four target scales. Mean/P95
latency, FPS, reserved memory, and comparison configurations are in
[`results/table7_efficiency.csv`](results/table7_efficiency.csv).

---

## 5. Qualitative behaviour

![Blender lego, ship, mic at x1/8 compared across methods](assets/fig5_blender_x8.jpg)

*Figure 5 — `lego`, `ship`, `mic` at x1/8: 3DGS / Mip-Splatting / ATW-GS / PMT-GS / GT. The views
were picked from GT content statistics (edges/gradients and camera azimuth) before rendering.*

The real-world candidates in Figure 6 make the same point on Mip-NeRF 360:

![Kitchen DSCF0744 at x1/8](assets/fig6_kitchen_x8.png)

*Kitchen, DSCF0744, x1/8 — ATW-GS / PMT-GS / GT.*

<table>
<tr>
<td width="50%" align="center"><img src="assets/fig6_bonsai_x8.png" alt="Bonsai DSCF5597 x1/8"></td>
<td width="50%" align="center"><img src="assets/fig6_bonsai_DSCF5605_x8.png" alt="Bonsai DSCF5605 x1/8"></td>
</tr>
<tr><td align="center"><em>Bonsai · DSCF5597 · highest combined-gain candidate</em></td><td align="center"><em>Bonsai · DSCF5605 · second-ranked candidate</em></td></tr>
</table>

Candidates were ranked by their combined x4/x8 PSNR gain in the existing official full-test
evaluations; five candidates per scene were exported. The qualitative examples are direct model
outputs and ground truth, with nearest-neighbor crop displays and no enhancement.

---

## 6. Repository and reproduction

```text
├── arguments/, scene/, utils/, train.py, render.py   ATW-GS training pipeline
├── gaussian_renderer/                               renderer interface (+ PMT arguments)
├── submodules/gaussian-blending/                    final CUDA K=4 persistent kernel
├── tools/
│   ├── eval_blender.py       multi-scale Blender evaluation (M0 vs PMT)
│   ├── eval_mip360.py        multi-scale Mip-NeRF 360 evaluation
│   ├── summarize_eval.py     JSON → CSV
│   └── benchmark_efficiency.py
├── scripts/                 train / evaluate / benchmark wrappers
├── results/                 final tables (main, numerical, ablation, scale, cross-model, efficiency)
├── assets/                  figures shown above
├── docs/                    RESULTS.md, REPRODUCIBILITY.md, METHOD.md
└── requirements.txt, LICENSE, NOTICE.md
```

The tables in [`results/`](results/) are the final six-decimal data; [`docs/RESULTS.md`](docs/RESULTS.md)
gives their protocols and additional per-scale details.

### Pretrained checkpoints

The main 30k PLY checkpoints are attached to the
[GitHub checkpoints release](https://github.com/Wy11111111111/PMT-GS/releases/tag/checkpoints-v1.0.0).
Each file is the `point_cloud.ply` at iteration 30000 of the corresponding scene.

**Blender — T1_x1 (8 scenes)**  
[chair](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_chair_30000.ply) ·
[drums](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_drums_30000.ply) ·
[ficus](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_ficus_30000.ply) ·
[hotdog](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_hotdog_30000.ply) ·
[lego](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_lego_30000.ply) ·
[materials](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_materials_30000.ply) ·
[mic](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_mic_30000.ply) ·
[ship](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T1_x1_ship_30000.ply)

**Mip-NeRF 360 — T3a_x1 (9 scenes)**  
[bicycle](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_bicycle_30000.ply) ·
[bonsai](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_bonsai_30000.ply) ·
[counter](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_counter_30000.ply) ·
[flowers](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_flowers_30000.ply) ·
[garden](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_garden_30000.ply) ·
[kitchen](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_kitchen_30000.ply) ·
[room](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_room_30000.ply) ·
[stump](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_stump_30000.ply) ·
[treehill](https://github.com/Wy11111111111/PMT-GS/releases/download/checkpoints-v1.0.0/T3a_x1_treehill_30000.ply)

```bash
pip install torch torchvision torchaudio
pip install -r requirements.txt
export TORCH_CUDA_ARCH_LIST="12.0"   # change for your GPU
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation ./submodules/gaussian-blending
```

The exact tested environment, data layout, smoke checks and commands are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md); the implementation map is in
[`docs/METHOD.md`](docs/METHOD.md).

## License

MIT License. The base training pipeline and original window implementation are derived from
[ATW-GS](https://github.com/HanaLebeta/ATWGS); see [`NOTICE.md`](NOTICE.md) and [`LICENSE`](LICENSE).
Dataset terms remain those of the original Blender / NeRF Synthetic and Mip-NeRF 360 releases.
