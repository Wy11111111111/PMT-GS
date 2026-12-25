<div align="center">

# PMT-GS

### Persistent Multi-Component Transmittance for Anti-Aliased Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)

A research implementation of **PMT-GS**, a persistent multi-component transmittance renderer for
anti-aliased 3D Gaussian Splatting built on top of [ATW-GS](https://github.com/HanaLebeta/ATWGS).

</div>

---

## Overview

3D Gaussian Splatting degrades when test views are rendered at sampling rates not seen during training.
Window-based renderers replace the point-sampled alpha with a local transmittance window, but their
pixel state is a single transient window. PMT-GS keeps **multiple moment-matched transmittance
components per pixel** and lets their state persist through the front-to-back Gaussian sequence.

The code in this repository is the final, evaluation-time PMT-GS renderer together with the underlying
ATW-GS training pipeline. PMT-GS uses the same pretrained Gaussian checkpoint as ATW-GS: no new
geometry, no retraining, and no per-scene tuning are required.

- **K = 4** persistent components per pixel, split around the window centre with `β = 0.85`.
- **Moment-preserving initialization**: centres, masses and second moments of the four components add up
  to those of the parent window.
- **Dynamic mass / mean / covariance** are propagated through the four-component occlusion state.
- **Internal-resolution coverage calibration** γ = `[1.0, 1.0, 1.0, 1.04]` at x1/x2/x4/x8.
- Main implementation: [`submodules/gaussian-blending`](submodules/gaussian-blending); evaluation:
  [`tools/eval_blender.py`](tools/eval_blender.py), [`tools/eval_mip360.py`](tools/eval_mip360.py).

## Results

### Main benchmark — full official test sets

Reported as mean over 4 target scales (x1, x2, x4, x8) and over scenes. Blender uses 8 scenes and
200 official test views per scene per scale; Mip-NeRF 360 uses all 9 scenes and all official test views.
The same checkpoint is used for both rows in a dataset.

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Blender | ATW-GS (M0) | 35.786681 | 0.981235 | 0.019571 |
| Blender | **PMT-GS (final)** | **37.245989** | **0.982285** | **0.018460** |
| Mip-NeRF 360 | ATW-GS (M0) | 30.000770 | 0.897487 | 0.116533 |
| Mip-NeRF 360 | **PMT-GS (final)** | **30.381815** | **0.899833** | **0.114280** |

Final configuration: `dmm_mode=8`, `K=4`, `β=0.85`, internal-γ `[1,1,1,1.04]`, hybrid window on.
Data: [`results/main_results.csv`](results/main_results.csv).

### Paper figures

#### Figure 1 — Motivation: failure at unseen sampling rates

![](assets/fig1_motivation.jpg)

*Recommended Figure-1 candidates on Mip-NeRF 360 (`bicycle/view_012`, `ficus/view_168`,
`garden/view_016`) at x1/8. Each row is ATW-GS (M0), PMT-GS and Ground Truth. At the native x1
the two methods are nearly tied; the gap appears at unseen low resolutions. The Δ values are
per-view PSNR gains of PMT-GS over ATW-GS.*

#### Figure 2 — Qualitative comparison with anti-aliasing baselines

![](assets/fig2_ficus_qualitative.jpg)

*Ficus, 3DGS / Mip-Splatting / ATW-GS / PMT-GS / Ground Truth at full, 1/4 and 1/8 resolution
(red boxes mark the ROI). PMT-GS uses the same checkpoint as ATW-GS and only replaces the renderer.*

#### Figure 4 — One pixel, multiple persistent windows (real CUDA trace)

![](assets/fig4_trace_stages.jpg)

*Real trace of the final K=4 kernel on the bicycle x1/8 view. Near / intermediate / far /
complete shared-depth stages for target pixel (62, 30). The rightmost panel is the complete final
image; earlier panels are the trace stages, not separate methods.*

![](assets/fig4_trace_windows.jpg)

*Per-window accumulated foreground colour contributions for the same trace. The fixed ×4 gain is
display-only; the values themselves come from the real CUDA state. All four persistent windows
remain active (the final masses sum to 0.450494 for this target).*

#### Figure 5 — Blender multi-scale qualitative comparison

![](assets/fig5_blender_x8.jpg)

*Blender `lego`, `ship`, `mic` at x1/8: 3DGS / Mip-Splatting / ATW-GS / PMT-GS (ours) / Ground Truth.
The displayed views were selected using only GT content statistics (edges/gradients and camera
azimuth), not model metrics. See the five selected views per scene and all four scales in the
figure protocol data.*

#### Figure 6 — Real-world candidate qualitative examples

<table>
<tr>
<td width="33%" align="center"><img src="assets/fig6_kitchen_x8.png" alt="Kitchen x8 preview (DSCF0744)"></td>
<td width="33%" align="center"><img src="assets/fig6_bonsai_x8.png" alt="Bonsai x8 preview (DSCF5597)"></td>
<td width="33%" align="center"><img src="assets/fig6_bonsai_DSCF5605_x8.png" alt="Bonsai x8 preview (DSCF5605)"></td>
</tr>
<tr>
<td align="center"><em>Kitchen · DSCF0744 · top gain candidate</em></td>
<td align="center"><em>Bonsai · DSCF5597 · top gain candidate</em></td>
<td align="center"><em>Bonsai · DSCF5605 · second-ranked candidate</em></td>
</tr>
</table>

*Figure 6 candidate previews at x1/8: ATW-GS / PMT-GS / Ground Truth in each panel. Views were
ranked by the sum of their x4 and x8 PSNR gains over the existing official full-test evaluations.
The complete candidate set contains five per scene; three representative previews are shown here.
They are qualitative case studies selected for explanatory value, not a random sample.*

These figures are reproduced from our actual completed figure assets. No sharpening, denoising or
contrast enhancement is applied to any rendered result; the previews are nearest-neighbor displays
and the figure annotations are the only added decoration. Additional tables, exact protocols,
and boundary-condition/negative results are in [`docs/RESULTS.md`](docs/RESULTS.md).

### Ablation snapshot (Blender, full test, internal-γ)

| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Single window (K=1) | 35.965702 | 0.981387 | 0.019429 |
| Two persistent windows (K=2) | 36.410858 | 0.981777 | 0.019040 |
| w/o moment-preserving initialization | 35.523998 | 0.980859 | 0.021150 |
| w/o dynamic mean update | 35.251696 | 0.981069 | 0.019706 |
| w/o dynamic covariance update | 36.925875 | 0.982163 | 0.018607 |
| w/o persistent state (P=1) | 36.003707 | 0.981475 | 0.019376 |
| **PMT-GS (Ours)** | **37.245989** | **0.982285** | **0.018460** |

All numbers come from real full-test runs (8 scenes × 200 views × 4 scales, VGG LPIPS), including
the three same-build full-method controls used to rule out kernel/build bias. See
[`results/table4_ablation.csv`](results/table4_ablation.csv) and
[`docs/RESULTS.md`](docs/RESULTS.md) for the complete ablation, per-scale and boundary-condition data.

### Cross-training-scale and cross-model checks

[`results/table5_cross_training_scale.csv`](results/table5_cross_training_scale.csv) reports T2_x8,
T3b_x8 and T3c_MS for ATW-GS M0 vs final PMT-GS. The first two train only at the lowest resolution;
their overall PMT−M0 deltas are **−0.095144 dB** and **−0.020576 dB**, whereas multi-scale T3c_MS is
**+0.051391 dB**. This is reported as a boundary condition: PMT-GS benefits require training-scale
coverage.

[`results/table6_cross_model_generalization.csv`](results/table6_cross_model_generalization.csv) reports
paired zero-shot renderer replacement on 3DGS, Mip-Splatting and Analytic-Splatting checkpoints
(Blender `lego,ship,mic`, all 200 views × 4 scales):

| Base model | Original PSNR | +PMT-GS PSNR | ΔPSNR |
|---|---:|---:|---:|
| 3DGS | 24.594427 | 27.341521 | +2.747094 |
| Mip-Splatting | 31.092384 | 37.050021 | +5.957637 |
| Analytic-Splatting | 30.932783 | 37.600061 | +6.667278 |

**Nuance:** the gains are concentrated at low resolution; at native x1 all three decrease (most
strongly 3DGS). These are frozen-checkpoint, inference-time replacement results—not retrained base
models. Per-scale numbers and the exact replacement protocol are in the CSV and
[`docs/RESULTS.md`](docs/RESULTS.md).

[`results/table7_efficiency.csv`](results/table7_efficiency.csv) contains the final internal-γ timing
benchmark: latency mean/median/P95, FPS, peak allocated/reserved GPU memory and scale-matched quality
on an NVIDIA RTX PRO 6000 (CUDA Events, 10 warm-ups + 30 timed forward renders, 4 scenes × 5 fixed
views × 4 scales).

---

## Installation

Tested environment: Python 3.12, PyTorch 2.12.1+cu130, CUDA 13.0, NVIDIA RTX PRO 6000 (sm_120).
Other recent CUDA / PyTorch configurations should work with the matching `TORCH_CUDA_ARCH_LIST`.
The upstream ATW-GS code was originally tested with Python 3.10 / PyTorch 2.7.

```bash
git clone https://github.com/Wy11111111111/PMT-GS.git
cd PMT-GS

conda create -n pmtgs python=3.12 -y
conda activate pmtgs
pip install torch torchvision torchaudio
pip install -r requirements.txt

export TORCH_CUDA_ARCH_LIST="12.0"   # use your GPU's compute capability
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation ./submodules/gaussian-blending
```

The modified `gaussian-blending` CUDA extension is the PMT-GS implementation. It supports the
upstream ATW-GS window modes (`dmm_mode=0`) as well as the final PMT-GS persistent four-component
mode (`dmm_mode=8`). Its Python wrapper is at
[`submodules/gaussian-blending/gaussian_blending/__init__.py`](submodules/gaussian-blending/gaussian_blending/__init__.py).
If `gaussian_blending` was previously installed, uninstall/reinstall it so that the modified extension
is the one imported.

## Data layout

Datasets follow the standard 3DGS format. We used the official Blender (NeRF Synthetic) and
Mip-NeRF 360 downloads.

```text
data/
├── nerf_synthetic/
│   └── lego/{transforms_train.json,transforms_test.json,test/,train/}
└── mipnerf360/
    └── kitchen/{images/,sparse/,...}
output/
├── T1_x1/lego/point_cloud/iteration_30000/point_cloud.ply     # Blender base checkpoints
└── T3a_x1/kitchen/point_cloud/iteration_30000/point_cloud.ply  # Mip-NeRF 360 base checkpoints
```

Point `--data-root` / `--model-dir` / `--checkpoint` to your local paths. Checkpoints are 30k PLY
files and are not committed to Git (see [`.gitignore`](.gitignore)).

## Training

PMT-GS is applied at inference to the original ATW-GS checkpoint. The unmodified ATW-GS training
entry point is included to reproduce these base checkpoints. Main flags: `--eval --hybrid_window`;
use `--filter3d -r 4` for Mip-NeRF 360 and `--white_background` for Blender.

```bash
# one Blender scene -> output/T1_x1/lego
python train.py -m output/T1_x1/lego -s data/nerf_synthetic/lego \
    --eval --white_background --hybrid_window \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000

# one Mip-NeRF 360 scene -> output/T3a_x1/kitchen
python train.py -m output/T3a_x1/kitchen -s data/mipnerf360/kitchen \
    --eval --filter3d --hybrid_window -r 4 \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
```

Ready-to-run wrappers:

```bash
bash scripts/train_blender.sh       # all 8 Blender scenes (override SCENES/DATA_ROOT/OUT_ROOT)
bash scripts/train_mip360.sh        # all 9 Mip-NeRF 360 scenes
```

## Evaluation

A single command evaluates either the ATW-GS baseline (`--method atw`, M0) or final PMT-GS
(`--method pmt`) with the **same checkpoint**:

```bash
# Blender: x1/x2/x4/x8 = 800/400/200/100, white background
python tools/eval_blender.py --scene lego \
    --model-dir output/T1_x1/lego --method pmt --lpips \
    --output results/eval/lego_pmt.json

# Mip-NeRF 360: official COLMAP test cameras, -r 4 base, filter3d=True, black background
python tools/eval_mip360.py --scene kitchen --data-root data/mipnerf360 \
    --model-dir output/T3a_x1/kitchen --method pmt --lpips \
    --output results/eval/kitchen_pmt.json
```

The JSON output contains per-scale and mean PSNR / SSIM / VGG LPIPS, per-view values, the exact
configuration and runtime metadata. For all scenes:

```bash
bash scripts/eval_all_blender.sh    # expects output/T1_x1/<scene>; writes results/eval/blender/
bash scripts/eval_all_mip360.sh     # expects output/T3a_x1/<scene>; writes results/eval/mip360/
```

Aggregate JSONs to CSV:

```bash
python tools/summarize_eval.py results/eval/blender --output results/eval/blender/summary.csv
```

### Efficiency benchmark

```bash
bash scripts/run_benchmark.sh --scenes lego,ficus,hotdog,materials \
    --views 0,5,10,15,19 --warmup 10 --repeats 30
```

This measures pure forward latency / FPS / peak GPU memory with CUDA Events for `m0` and `pmt`.
The full final measurement, including all reported comparison configurations, is provided in
[`results/table7_efficiency.csv`](results/table7_efficiency.csv).

## Repository layout

```text
├── arguments/                 ATW-GS CLI / configuration dataclasses
├── scene/                     cameras, dataset readers, Gaussian model
├── gaussian_renderer/         differentiable rasterizer wrapper (+ PMT args)
├── utils/                     losses, SH, camera and image utilities
├── submodules/
│   ├── gaussian-blending/     CUDA PMT-GS renderer (modified ATW-GS kernel)
│   └── simple-knn/            Gaussian initialisation helper
├── tools/
│   ├── eval_blender.py        multi-scale Blender evaluation
│   ├── eval_mip360.py         multi-scale Mip-NeRF 360 evaluation
│   ├── summarize_eval.py      JSON -> CSV aggregation
│   └── benchmark_efficiency.py
├── scripts/                   training / evaluation / benchmark wrappers
├── results/                   final paper result CSVs
├── assets/                    qualitative result images
├── docs/                      results and reproducibility notes
├── train.py, render.py        upstream training / rendering entry points
└── requirements.txt, LICENSE
```

## Reproducibility notes

- Evaluation is deterministic up to normal GPU floating-point nondeterminism; common-seed runs
  therefore show tiny (≤ 1e-4 dB overall, ≤ 1.2e-4 dB per-scene) differences between same-build controls.
- PMT-GS uses **one pretrained checkpoint for every target scale**; no per-scale checkpoints or
  re-training are needed at evaluation time.
- LPIPS is VGG with `normalize=True`. PSNR / SSIM use the ATW-GS/3DGS utilities.
- We provide the completed final result tables, including **negative / boundary-condition results**
  (T2_x8 and T3b_x8, native-resolution cross-model drops), rather than only favorable subsets.
- Full setup, commands and expected numbers: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
- Full tables and discussion: [`docs/RESULTS.md`](docs/RESULTS.md).

## License and attribution

MIT License; see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md). The training pipeline and base
window renderer are derived from [ATW-GS](https://github.com/HanaLebeta/ATWGS); this repository adds
the PMT-GS persistent multi-component renderer, evaluation tools and result tables. Dataset licenses
and terms remain those of the original Blender / NeRF Synthetic and Mip-NeRF 360 releases.
