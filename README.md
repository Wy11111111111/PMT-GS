<div align="center">

# PMT-GS

### Persistent Multi-Component Transmittance for Anti-Aliased Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)

</div>

## What this project is about

A 3D Gaussian Splatting model can look sharp at the resolution it was trained on and break down at
lower test resolutions: thin structures dilate, edges leak colour, and gaps disappear. Anti-aliased
renderers replace the point-sampled Gaussian contribution with an integral over a local transmittance
window. Our starting point, ATW-GS, stores **one** such window per pixel while composing Gaussians
front-to-back.

**PMT-GS asks: what if a pixel keeps several transmittance components all the way through the
front-to-back sequence, instead of collapsing everything into one transient window?** We keep
**K = 4** moment-matched components, let their mass, mean and covariance evolve as Gaussians arrive,
and apply a coverage-calibration schedule based on the target scale. The Gaussian parameters are
never changed: every result in this repository is obtained by replacing the renderer on the
**same ATW-GS checkpoint**, with no re-training and no per-scene tuning.

The project therefore consists of three linked pieces:

1. **A renderer contribution** — a persistent four-component transmittance state implemented in
   [`submodules/gaussian-blending`](submodules/gaussian-blending) and connected to ATW-GS through
   [`gaussian_renderer/__init__.py`](gaussian_renderer/__init__.py).
2. **A measurement of what actually matters** — numerical-integration checks, ablations of the
   initialization/state/persistence, multi-seed runs, cross-training-scale and cross-model tests,
   and a timing/memory study.
3. **A reproducible release** — training pipeline, two evaluators, benchmark, final tables and the
   real figure assets used in this README. Details are in [`docs/RESULTS.md`](docs/RESULTS.md) and
   [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

> **Headline.** With the same 30k checkpoint and no fine-tuning: Blender full-test PSNR
> **35.786681 → 37.245989 dB** (SSIM 0.981235 → 0.982285, LPIPS 0.019571 → 0.018460);
> Mip-NeRF 360 **30.000770 → 30.381815 dB**. The gain is not uniform: it is near zero at native x1
> and grows at x2/x4/x8. The ablations explain which parts of the persistent state produce it, and
> the cross-scale/cross-model experiments mark where the claim stops.

---

## 1. Why target resolution matters

A single number can hide the phenomenon the method is designed for. The figure below shows
recommended **Figure 1** candidates from our motivation study: three Mip-NeRF 360 views rendered at
**x1/8** with the ATW-GS checkpoint, the PMT-GS renderer on the same checkpoint, and ground truth.

![Motivation examples on bicycle, ficus and garden at x1/8](assets/fig1_motivation.jpg)

At **native x1** ATW-GS and PMT-GS are essentially tied (for example ficus view_168: 42.81 vs
42.84 dB after 8-bit export). At **x1/8**, ATW-GS blurs or merges small structures while PMT-GS
recovers them: per-view gains above are **+2.83 dB** (bicycle), **+11.92 dB** (ficus) and
**+2.67 dB** (garden). These are selected motivation candidates, not a random sample; the unbiased
aggregate over all views and scenes is the next result.

The same pattern is visible against other anti-aliasing baselines in **Figure 2**:

![Ficus comparison: 3DGS, Mip-Splatting, ATW-GS, PMT-GS, GT at full, 1/4, 1/8](assets/fig2_ficus_qualitative.jpg)

*Ficus, full / 1/4 / 1/8 resolution. Columns: 3DGS, Mip-Splatting, ATW-GS, PMT-GS, GT. The red boxes
are the same ROI in every column. The visual difference is concentrated at low sampling rates rather
than at native resolution.*

### What the full test sets show

Final internal-γ configuration; mean over four scales and all scenes. Blender: 8 scenes × 200
official test views per scene per scale; Mip-NeRF 360: all 9 scenes and all official test views.
Both rows in each dataset use the **same checkpoint**.

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Blender | ATW-GS (M0) | 35.786681 | 0.981235 | 0.019571 |
| Blender | **PMT-GS** | **37.245989** | **0.982285** | **0.018460** |
| Mip-NeRF 360 | ATW-GS (M0) | 30.000770 | 0.897487 | 0.116533 |
| Mip-NeRF 360 | **PMT-GS** | **30.381815** | **0.899833** | **0.114280** |

**Where the gain comes from (ΔPSNR PMT−M0):**

| Dataset | x1 (full) | x2 (1/2) | x4 (1/4) | x8 (1/8) |
|---|---:|---:|---:|---:|
| Blender | −0.000570 | +0.180759 | +1.365604 | +4.291441 |
| Mip-NeRF 360 | +0.000094 | +0.031147 | +0.339532 | +1.153405 |

This is the central empirical signature: the renderer is nearly identical to the baseline at native
resolution and becomes increasingly better as the sampling rate drops. The full summary metrics are in
[`results/main_results.csv`](results/main_results.csv); per-scale data are in
[`results/table7_efficiency.csv`](results/table7_efficiency.csv) and the paper tables.

---

## 2. What PMT-GS does inside a pixel

ATW-GS propagates one anisotropic transmittance window per pixel. PMT-GS replaces this single state
by four persistent components. Each component `i` carries a mass `m_i`, mean `μ_i ∈ R²` and covariance
`Σ_i ∈ R^{2×2}` and is updated independently during occlusion composition.

**Moment-preserving initialization.** A parent window of mass `M`, centre `μ`, covariance `Σ` is split
at

```text
δ = β √(1/12),      centres μ + (±δ, ±δ),      masses M/4,
Σ_i = ((1 − β²)/12) I,      β = 0.85.
```

Thus the four pieces preserve the parent's total mass, first moment and second moment. They are not
four independent full renders: they are four sub-pixel distribution components inside each pixel.
**Dynamic state**: the mean and covariance of every component are updated from the incoming
Gaussians. **Persistence**: the components survive across successive Gaussians; they are not merged
after each splat. **Coverage calibration** uses the internal-scale γ schedule
`[1.0, 1.0, 1.0, 1.04]` for x1/x2/x4/x8. The final kernel setting is `dmm_mode=8`, `β=0.85`,
`dmm_eta=1.0`, `hybrid_window=True`; see [`docs/METHOD.md`](docs/METHOD.md) for the code mapping.

### A real trace of the state

![Real CUDA trace stages on bicycle x1/8](assets/fig4_trace_stages.jpg)

*Figure 4 — actual K=4 kernel trace on bicycle x1/8 for target pixel (62, 30): near, intermediate,
far and complete shared-depth stages. The complete panel is the full final image. This shows the
state is spatially structured and accumulates over the scene; it is not a post-processing filter.*

![Per-window RGB contributions from the real trace](assets/fig4_trace_windows.jpg)

*Figure 4 (window decomposition) — accumulated colour contribution of each of the four persistent
windows. All four remain active (final opacity mass 0.450494 for this target). The fixed ×4 display
gain is only for visualization; values are from the real CUDA state. The exact construction and checks are in the figure-trace protocol.*

### Do the components really approximate a better integral?

We computed an N=32 fixed-projection sub-pixel reference and measured how close each renderer is to
it (Table III). The final PMT-GS is much closer to that high-sample reference than the single-window
baseline over the whole image (**51.521 vs 41.264 dB**) and on the harder regions: foreground
**45.989 vs 35.718**, contour **41.564 vs 30.536**, high-occlusion **46.557 vs 36.319**. This is
evidence for the intended mechanism: keeping richer transmittance structure inside a pixel gives a
more faithful integral, not just a higher corpus-level score. Full regional data:
[`results/table3_numerical_integration.csv`](results/table3_numerical_integration.csv).

---

## 3. What each design choice contributes

All rows: Blender full test, same T1_x1 checkpoints, four scales, 200 views per scene per scale,
final internal-γ schedule; ΔPSNR is relative to full PMT-GS.

| Variant removed / changed | PSNR | ΔPSNR | What this tells us |
|---|---:|---:|---|
| Single window (K=1) | 35.965702 | −1.280287 | more persistent components help (see also K=2 below) |
| K=2 persistent | 36.410858 | −0.835132 | K1→K2 +0.445156, K2→K4 +0.835131 dB |
| w/o moment-preserving initialization | 35.523998 | −1.721991 | the initial second-moment matching is essential; removing it makes K4 even worse than K1 |
| w/o dynamic mean update | 35.251696 | −1.994293 | largest single drop: the moving mean is the dominant dynamic quantity |
| w/o dynamic covariance update | 36.925875 | −0.320114 | covariance matters too, but less than the mean |
| w/o persistent state (P=1 immediate collapse) | 36.003707 | −1.242282 | four components inside one step are not enough; carrying them across Gaussians is the main gain |
| PMT-GS (full) | **37.245989** | 0 | reference |
| w/o coverage calibration (γ=1, supplementary) | 37.136924 | −0.109065 | small overall change, almost entirely at x8 |

The three same-build full-method controls reproduce the metric to within **≤0.000122 dB per scene**,
so the gaps above are not compiler/build artefacts. The effect is also resolution-dependent: for
example removing the dynamic mean costs **−5.235825 dB at x8** but only **−0.028704 dB at x1**.
The complete per-scene/per-scale deltas and exact control values are in
[`results/table4_ablation.csv`](results/table4_ablation.csv) and
[`results/table4_ablation_deltas.csv`](results/table4_ablation_deltas.csv).

**Reading the ablation.** The improvement is not from “four windows” alone. It needs (i) a
moment-preserving split, (ii) dynamic mean/covariance state, and (iii) persistence across Gaussians.
The fact that the mean is more important than covariance, and that the combined ablation drops are
larger than simple individual sums, is why we report the operator-level ablations rather than only
the final score.

---

## 4. Where the evidence stops: stability, training-scale coverage, cross-model and cost

### Seed stability

Full **8-scene × 3-seed** experiment (seed 0 = original T1_x1; seeds 1/2 trained for this study;
200 official test views per scene per scale; same checkpoints for both methods):

| Method | PSNR mean ± std | SSIM mean ± std | LPIPS mean ± std |
|---|---:|---:|---:|
| ATW-GS M0 | 35.782710 ± 0.003447 | 0.981203 ± 0.000036 | 0.019590 ± 0.000017 |
| PMT-GS | **37.232376 ± 0.012412** | **0.982249 ± 0.000038** | **0.018487 ± 0.000026** |

The paired ΔPSNR are +1.459308, +1.448493 and +1.441196 dB for seeds 0/1/2. The gain is not a
single-seed accident. Data: [`results/`](results/) and the released result notes.

### Training-scale coverage is required

**Table V** trains the base model at only one scale and then evaluates the same checkpoint at all
four scales:

| Protocol | Training scales | ΔPSNR (PMT−M0) overall | ΔPSNR at x8 |
|---|---:|---:|---:|
| T2_x8 · Blender | only x1/8 | **−0.095144** | −0.367566 |
| T3b_x8 · Mip-NeRF 360 | only x1/8 | **−0.020576** | −0.073108 |
| T3c_MS · Mip-NeRF 360 | x1/x2/x4/x8 multi-scale | **+0.051391** | +0.119616 |

When training sees only the lowest resolution, PMT-GS does **not** help overall; the negative effect
is concentrated at x8. Multi-scale training turns the overall gain positive. This is an important
boundary condition for interpreting the main results, and the table is kept in the repository
[`results/table5_cross_training_scale.csv`](results/table5_cross_training_scale.csv), not omitted.

### Cross-model replacement is not uniformly better at native resolution

We replaced the original 2D renderer with PMT-GS on frozen checkpoints of three other base models
(Blender `lego, ship, mic`, all 200 test views ×4 scales, same checkpoint before/after):

| Base model | Original PSNR | +PMT-GS PSNR | ΔPSNR (overall) | Native x1 change |
|---|---:|---:|---:|---:|
| 3DGS | 24.594427 | 27.341521 | +2.747094 | 34.302727 → 25.556021 |
| Mip-Splatting | 31.092384 | 37.050021 | +5.957637 | 34.059376 → 33.726836 |
| Analytic-Splatting | 30.932783 | 37.600061 | +6.667278 | 34.340967 → 34.059247 |

Overall PSNR improves, mainly because the original renderers collapse badly at x2/x4/x8. At native
x1 all three decrease; for 3DGS the drop is severe. This is an **inference-time renderer replacement
without retraining**, so the table supports cross-model compatibility of the state representation,
not a claim that a frozen arbitrary checkpoint improves at every scale. The full per-scale table
is [`results/table6_cross_model_generalization.csv`](results/table6_cross_model_generalization.csv).

### The gain has a cost

Final PMT-GS, pure-forward CUDA Events benchmark on an NVIDIA RTX PRO 6000 (4 development scenes ×
5 fixed views ×4 scales, 10 warm-up +30 timed renders):

| Scale | PSNR at this scale (full-test) | Median latency (ms) | Median FPS | Peak allocated (GiB) | Latency vs M0 |
|---|---:|---:|---:|---:|---:|
| x1 800×800 | 34.024034 | 19.006 | 54.80 | 0.2715 | 2.20× |
| x2 400×400 | 36.125773 | 32.972 | 31.05 | 0.2469 | 2.45× |
| x4 200×200 | 38.487089 | 74.664 | 13.61 | 0.2391 | 2.66× |
| x8 100×100 | 40.347061 | 217.340 | 4.64 | 0.2368 | 3.15× |

Peak allocated memory is essentially unchanged from M0 (0.237–0.272 GiB), while latency grows with
the number of active persistent components. PMT-GS is a quality-vs-computation trade-off, not a
free speedup. Mean/P95 latency, FPS, reserved memory and all comparison configurations are in
[`results/table7_efficiency.csv`](results/table7_efficiency.csv).

---

## 5. What the qualitative figures show—and what they do not

![Blender lego, ship, mic at x1/8 compared across methods](assets/fig5_blender_x8.jpg)

*Figure 5 — Blender `lego`, `ship`, `mic` at x1/8: 3DGS, Mip-Splatting, ATW-GS, PMT-GS, GT.
These views were chosen using only GT image content (edges/gradients and camera azimuth), not
model metrics; they are not a random sample and do not replace the full averages.*

![Real-world kitchen and bonsai candidate previews](assets/fig6_kitchen_x8.png)

*Figure 6 — Kitchen, DSCF0744, x1/8: ATW-GS / PMT-GS / GT.*

<table>
<tr>
<td width="50%" align="center"><img src="assets/fig6_bonsai_x8.png" alt="Bonsai DSCF5597 x1/8"></td>
<td width="50%" align="center"><img src="assets/fig6_bonsai_DSCF5605_x8.png" alt="Bonsai DSCF5605 x1/8"></td>
</tr>
<tr><td align="center"><em>Bonsai · DSCF5597 · highest combined-gain candidate</em></td><td align="center"><em>Bonsai · DSCF5605 · second-ranked candidate</em></td></tr>
</table>

The real-world views were ranked by the sum of their x4 and x8 PSNR gains from the existing
official full-test evaluations. Five candidates per scene exist; the three shown here illustrate
the low-resolution behaviour. They are explanatory case studies—not an unbiased estimate of overall
performance. No sharpening, denoising, contrast enhancement or learned post-processing is applied;
all images are direct model outputs or ground truth.

---

## 6. Code and final data

```text
├── arguments/, scene/, utils/, train.py, render.py   ATW-GS base training pipeline
├── gaussian_renderer/                               patched renderer interface (PMT args)
├── submodules/gaussian-blending/                    final CUDA K=4 persistent kernel
├── tools/
│   ├── eval_blender.py       multi-scale Blender evaluation (M0 vs PMT, same checkpoint)
│   ├── eval_mip360.py        multi-scale Mip-NeRF 360 evaluation
│   ├── summarize_eval.py     JSON → CSV aggregation
│   └── benchmark_efficiency.py
├── scripts/                 train / evaluate / benchmark wrappers
├── results/                 final tables: main, numerical, ablation, scale, cross-model, efficiency
├── assets/                  the exact images used above
├── docs/                    RESULTS.md, REPRODUCIBILITY.md, METHOD.md
└── requirements.txt, LICENSE, NOTICE.md
```

[`results/`](results/) contains the six-decimal final tables; [`docs/RESULTS.md`](docs/RESULTS.md)
contains the complete numeric context, including unfavourable boundary results. The repository
does not include checkpoints (they are large 30k PLY files); `--model-dir` / `--checkpoint` accepts
locally trained or downloaded ATW-GS checkpoints.

### Quick start

```bash
pip install torch torchvision torchaudio
pip install -r requirements.txt
export TORCH_CUDA_ARCH_LIST="12.0"   # match your GPU
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation ./submodules/gaussian-blending
```

**Train the ATW-GS base checkpoint** (PMT-GS itself needs no training):

```bash
# Blender
python train.py -m output/T1_x1/lego -s data/nerf_synthetic/lego \
    --eval --white_background --hybrid_window \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000

# Mip-NeRF 360
python train.py -m output/T3a_x1/kitchen -s data/mipnerf360/kitchen \
    --eval --filter3d --hybrid_window -r 4 \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
```

**Evaluate the same checkpoint with ATW-GS (M0) and PMT-GS:**

```bash
python tools/eval_blender.py --scene lego --model-dir output/T1_x1/lego \
    --method pmt --lpips --output results/eval/lego_pmt.json

python tools/eval_mip360.py --scene kitchen --data-root data/mipnerf360 \
    --model-dir output/T3a_x1/kitchen --method pmt --lpips \
    --output results/eval/kitchen_pmt.json
```

Use `--method atw` for M0. All-scene wrappers: `bash scripts/train_blender.sh`,
`bash scripts/train_mip360.sh`, `bash scripts/eval_all_blender.sh`,
`bash scripts/eval_all_mip360.sh`. Efficiency: `bash scripts/run_benchmark.sh`.

Exact environments, data layout, smoke checks and expected numbers:
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Implementation mapping:
[`docs/METHOD.md`](docs/METHOD.md).

## Scope and honest caveats

- The main claim is a **renderer-level improvement on a fixed ATW-GS checkpoint**, concentrated at
  low test resolutions. It is not a new trained 3DGS backbone.
- Training only at the lowest resolution removes the overall benefit (T2_x8/T3b_x8 negative).
- Cross-model zero-shot replacement improves overall PSNR but lowers native x1, dramatically so for
  3DGS; do not present it as uniformly better at every scale.
- The K=4 state increases latency ~2.2–3.15× over M0 while using similar peak allocated memory.
- Selected qualitative examples are illustrative and intentionally chosen; the conclusions rely on
  full-test averages, per-scene/per-scale CSVs, seeds, controls and negative results.

## License and attribution

MIT License; see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md). The base training pipeline and
original window implementation are derived from [ATW-GS](https://github.com/HanaLebeta/ATWGS). This
repository adds the PMT-GS persistent multi-component renderer, evaluation/benchmark tools, final
tables and figure assets. Dataset terms remain those of the original Blender / NeRF Synthetic and
Mip-NeRF 360 releases.
