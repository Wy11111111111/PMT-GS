# Final results

All numbers below are from completed, full-test experiments, not preliminary validation runs unless
explicitly stated. The checkpoints are the original ATW-GS 30k models; PMT-GS changes only the renderer.
PSNR / SSIM are higher-is-better, LPIPS (VGG) is lower-is-better. Values are rounded for readability;
six-decimal data are in [`../results/`](../results/).

## Main benchmark (full official test sets)

Mean over four target scales (x1, x2, x4, x8) and scenes. Blender: 8 scenes, 200 official test
views/scene/scale. Mip-NeRF 360: all 9 scenes, all official test views/scene/scale.

| Dataset | Method | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| Blender | ATW-GS (M0) | 35.786681 | 0.981235 | 0.019571 |
| Blender | **PMT-GS final** | **37.245989** | **0.982285** | **0.018460** |
| Mip-NeRF 360 | ATW-GS (M0) | 30.000770 | 0.897487 | 0.116533 |
| Mip-NeRF 360 | **PMT-GS final** | **30.381815** | **0.899833** | **0.114280** |

PMT-GS final: K=4, β=0.85, mode 8, γ=[1,1,1,1.04] for x1/x2/x4/x8, hybrid window,
`dmm_eta=1.0`; Blender has `filter3d=False`, Mip-NeRF 360 has `filter3d=True` and base `-r4`.
Source CSV: [`main_results.csv`](../results/main_results.csv).

## Numerical integration (Table III)

PSNR of the rendered integral against an N=32 fixed-projection reference, by region / occlusion mask:

| Method | Full image | Foreground | Contour | High occlusion |
|---|---:|---:|---:|---:|
| M0 (single window) | 41.264 | 35.718 | 30.536 | 36.319 |
| CTW | 42.659 | 37.120 | 32.008 | 37.625 |
| K=2 persistent | 45.652 | 40.124 | 35.524 | 40.475 |
| K=4 static | 38.799 | 33.251 | 27.108 | 34.862 |
| Fixed-projection four-point | 37.796 | 32.270 | 28.497 | 32.828 |
| K=4 persistent, γ=1 | 50.648 | 45.112 | 40.772 | 45.705 |
| K=4 persistent, target-γ | 51.219 | 45.694 | 42.143 | 45.926 |
| **PMT-GS final, internal-γ** | **51.521** | **45.989** | **41.564** | **46.557** |

CSV: [`table3_numerical_integration.csv`](../results/table3_numerical_integration.csv). The reference
is a fixed-projection high-sample approximation, not a perceptual quality upper bound.

## Ablation study (Table IV)

Blender full test, 8 scenes × 200 views per scene per scale; all systems use the final internal-γ
schedule and original T1_x1 checkpoint. Values are mean over four scales and eight scenes.

| Variant | PSNR | SSIM | LPIPS | ΔPSNR vs PMT-GS |
|---|---:|---:|---:|---:|
| Single window (K=1) | 35.965702 | 0.981387 | 0.019429 | −1.280287 |
| Two persistent windows (K=2) | 36.410858 | 0.981777 | 0.019040 | −0.835132 |
| w/o moment-preserving initialization | 35.523998 | 0.980859 | 0.021150 | −1.721991 |
| w/o dynamic mean update | 35.251696 | 0.981069 | 0.019706 | −1.994293 |
| w/o dynamic covariance update | 36.925875 | 0.982163 | 0.018607 | −0.320114 |
| w/o persistent state (P=1 immediate collapse) | 36.003707 | 0.981475 | 0.019376 | −1.242282 |
| **PMT-GS (Ours)** | **37.245989** | **0.982285** | **0.018460** | 0 |
| w/o coverage calibration (γ=1; supplementary) | 37.136924 | 0.982261 | 0.018489 | −0.109065 |

Key observations from the actual runs:

- K1 → K2 is +0.445156 dB, K2 → K4 is +0.835131 dB.
- The effects are concentrated at low resolution. For example, removing dynamic mean costs
  −5.235825 dB at x8 vs −0.028704 dB at x1.
- After immediate collapse, four components remain active inside each step; that ablation is only
  +0.038005 dB above K1. Persistence **across Gaussians** accounts for the main gain.
- Three same-build full-method controls reproduce 37.245984 / 37.246007 / 37.246008 dB (max
  per-scene deviation 0.000122 dB), ruling out build/compiler bias for the main ablations.
- Small exceptions are retained: at x1 four ablations are slightly above full by 0.000571–0.026064 dB;
  γ=1 is slightly better on hotdog (+0.025027) and materials (+0.011700 dB).

Files: [`table4_ablation.csv`](../results/table4_ablation.csv),
[`table4_ablation_deltas.csv`](../results/table4_ablation_deltas.csv).

## Cross-training-scale experiments (Table V)

Full-test four-scale means. The same checkpoint is evaluated with M0 and PMT-GS final.

| Protocol | Dataset | Training scales | M0 PSNR / SSIM / LPIPS | PMT-GS PSNR / SSIM / LPIPS | ΔPSNR |
|---|---|---|---:|---:|---:|
| T2_x8 | Blender 8 scenes | only x1/8 (100×100) | 31.199908 / 0.942915 / 0.067680 | 31.104764 / 0.942852 / 0.067634 | −0.095144 |
| T3b_x8 | Mip-NeRF 360 9 scenes | only x1/8 of -r4 base | 27.483652 / 0.776085 / 0.265892 | 27.463076 / 0.775942 / 0.265969 | −0.020576 |
| T3c_MS | Mip-NeRF 360 9 scenes | mixed x1/x2/x4/x8 | 30.386535 / 0.897086 / 0.121755 | 30.437926 / 0.897800 / 0.121079 | **+0.051391** |

Per-scale ΔPSNR:

| Protocol | x1 | x2 | x4 | x8 |
|---|---:|---:|---:|---:|
| T2_x8 | +0.000571 | +0.000889 | −0.013208 | −0.367566 |
| T3b_x8 | −0.000125 | −0.000631 | −0.008441 | −0.073108 |
| T3c_MS | −0.000855 | +0.004174 | +0.082627 | +0.119616 |

**Boundary condition:** single-scale training only at the lowest resolution does not show positive
overall PMT-GS gain; the negative effect is concentrated at x8. Multiscale training (T3c_MS) produces
positive overall gain, mainly at x4/x8. These results are deliberately kept in the final tables.

The summary, including per-scale PSNR/SSIM/LPIPS and the exact training settings, is
[`table5_cross_training_scale.csv`](../results/table5_cross_training_scale.csv).

## Cross-model generality (Table VI)

Zero-shot, same-checkpoint renderer replacement on Blender `lego`, `ship`, `mic` (all 200 official
test views per scene per scale; four scales). Original rows use each model's official renderer;
`+PMT-GS` loads that same checkpoint with the final PMT-GS renderer. No retraining or tuning.

| Base model | Original PSNR / SSIM / LPIPS | +PMT-GS PSNR / SSIM / LPIPS | ΔPSNR |
|---|---:|---:|---:|
| 3DGS | 24.594427 / 0.879371 / 0.081670 | 27.341521 / 0.942223 / 0.055697 | +2.747094 |
| Mip-Splatting | 31.092384 / 0.962408 / 0.042289 | 37.050021 / 0.972341 / 0.029194 | +5.957637 |
| Analytic-Splatting | 30.932783 / 0.963854 / 0.044706 | 37.600061 / 0.975461 / 0.026800 | +6.667278 |

Per-scale PSNR (Original → +PMT-GS):

| Model | x1 800 | x2 400 | x4 200 | x8 100 |
|---|---:|---:|---:|---:|
| 3DGS | 34.302727 → 25.556021 | 26.741024 → 26.647843 | 20.672856 → 28.025260 | 16.661100 → 29.136960 |
| Mip-Splatting | 34.059376 → 33.726836 | 34.012290 → 35.886635 | 30.257045 → 38.313222 | 26.040825 → 40.273392 |
| Analytic-Splatting | 34.340967 → 34.059247 | 33.972033 → 36.366171 | 29.861220 → 38.985967 | 25.556911 → 40.988859 |

**Boundary condition:** the overall gains come from low target resolutions. At native x1 all three
models decrease; 3DGS shows a severe native-resolution drop. This is inference-time replacement of
the original renderer with frozen checkpoints, not retraining of a new base model. Implementation
details: for 3DGS and Analytic-Splatting `filter3d=False`; Mip-Splatting keeps its existing
`filter_3D` (`filter3d=True`). The original 2D rasterizers are replaced by PMT-GS K=4/β=0.85/internal-γ.
Analytic-Splatting checkpoints were trained with its official single-scale 30k Blender recipe since no
pretrained checkpoint was available. Official 3DGS checkpoints lack the `filter_3D` PLY column; a
temporary zero column is appended only so the unused filter can be loaded (weights unchanged).

Full CSV: [`table6_cross_model_generalization.csv`](../results/table6_cross_model_generalization.csv).

## Efficiency (Table VII / appendix)

Protocol: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), PyTorch 2.12.1+cu130, CUDA Events.
Four development scenes `lego,ficus,hotdog,materials`; five fixed validation views (`0,5,10,15,19`);
four scales; per-view mean of 30 timed forward passes after 10 warm-ups. Timing excludes model
loading and metric computation and includes projection/preprocess and rasterization. No other
GPU-dense job was running during measurement. Quality columns are full-test 8-scene means at matching
scale; timing is from the four development scenes.

Final PMT-GS (internal-γ) row:

| Scale | Latency median (ms) | FPS median | Peak allocated (GiB) | Peak reserved (GiB) | PSNR this scale | Overall PSNR |
|---|---:|---:|---:|---:|---:|---:|
| x1 800×800 | 19.005750 | 54.797137 | 0.271508 | 0.377441 | 34.024034 | 37.245989 |
| x2 400×400 | 32.971894 | 31.051192 | 0.246862 | 0.377441 | 36.125773 | 37.245989 |
| x4 200×200 | 74.664199 | 13.608447 | 0.239073 | 0.377441 | 38.487089 | 37.245989 |
| x8 100×100 | 217.339734 | 4.642963 | 0.236787 | 0.377441 | 40.347061 | 37.245989 |

The CSV additionally includes mean/P95 latency, mean/P95 FPS, and reference rows for
`m0`, `ctw`, `k2`, `k4` (target-γ), `k4static`, `fp4`, `k1_internal`, `k2_internal`, `k4_g1`
and `pmt_final`. Rows carry a `measurement_source` field: 20 rows are new post-training
internal-γ measurements, 20 are the existing earlier benchmark rows under the same timing protocol.
See [`table7_efficiency.csv`](../results/table7_efficiency.csv) for all columns and exact values.

## Evaluation caveats and exclusions

- Full numerical details and honest negative results are retained. Do not quote only the positive
  subsets: T2_x8/T3b_x8 are negative overall, and cross-model gains are not uniform over scales.
- Qualitative images are illustrative, selected for explanation (or GT-content-only for Fig. 5);
  they are not random test sets or estimates of average performance.
- No claim is made that PMT-GS retrains or modifies the underlying Gaussian parameters. The supplied
  training code reproduces the ATW-GS base checkpoint; the new PMT-GS contribution is implemented
  in the forward renderer and evaluated with frozen checkpoints.
