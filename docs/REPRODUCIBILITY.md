# Reproducibility guide

This document gives the concrete setup used for the reported PMT-GS experiments. The code was
validated end-to-end on an NVIDIA RTX PRO 6000 (sm_120), Python 3.12, PyTorch 2.12.1+cu130 and CUDA
13.0. The upstream ATW-GS code was developed for Python 3.10 / PyTorch 2.7; the same training entry
point is included. Use the PyTorch build matching your GPU and driver.

## 1. Environment

From a clean checkout:

```bash
conda create -n pmtgs python=3.12 -y
conda activate pmtgs
pip install torch torchvision torchaudio
pip install -r requirements.txt

export TORCH_CUDA_ARCH_LIST="12.0"    # change for your GPU: 8.6 (A6000), 8.9 (4090), ...
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation ./submodules/gaussian-blending
```

The second extension is the modified ATW-GS `gaussian_blending` library containing the PMT-GS
persistent four-component renderer. Do not keep an older installed `gaussian_blending` earlier on
`PYTHONPATH`; `python -c "import gaussian_blending; print(gaussian_blending.__file__)"` should point
to your fresh installation in the environment (or to a `--target` directory placed first on
`PYTHONPATH`).

The CUDA source itself is self-contained except for PyTorch and the bundled GLM headers in
`submodules/gaussian-blending/third_party/glm`. No prebuilt `.so` files are committed.

## 2. Data

Use the official data downloads in the standard 3DGS layout.

### Blender / NeRF Synthetic

Download `nerf_synthetic` from the official NeRF data release. Expected scene directory contains
`transforms_train.json`, `transforms_test.json`, `train/` and `test/` (800×800 images). The eight
scenes are `chair, drums, ficus, hotdog, lego, materials, mic, ship`.

### Mip-NeRF 360

Download the official scenes (`bicycle, bonsai, counter, flowers, garden, kitchen, room, stump,
treehill`). We use `-r 4` style loading (`readColmapSceneInfo(..., "images", True)` with
`dataset.resolution=4`), matching the ATW-GS / 3DGS evaluation convention. Do **not** use pre-resized
`images_4` directories as a substitute for `-r4`: as noted by the original 3DGS / Mip-Splatting
projects, that changes the reported metric protocol.

The default paths are `data/nerf_synthetic/<scene>` and `data/mipnerf360/<scene>`. They can be
overridden with `DATA_ROOT` or `--data-root`.

## 3. Training the ATW-GS base checkpoints

PMT-GS is a rendering-time method: evaluation uses the original ATW-GS checkpoints and adds no
new trained weights. `train.py`, `render.py`, `arguments/`, `scene/`, and `utils/` are the upstream
ATW-GS training implementation. Our `gaussian_renderer/__init__.py` adds optional DMM settings with
defaults that leave the original training path unchanged (`dmm_mode=0`, `dmm_eta=1`, `dmm_gamma=1`).

Blender (white background, anisotropic hybrid window):

```bash
python train.py -m output/T1_x1/lego -s data/nerf_synthetic/lego \
    --eval --white_background --hybrid_window \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
```

Mip-NeRF 360 (black background, 3D filter, `-r4`):

```bash
python train.py -m output/T3a_x1/kitchen -s data/mipnerf360/kitchen \
    --eval --filter3d --hybrid_window -r 4 \
    --train_res 1.0 --test_iterations 30000 --save_iterations 30000
```

Wrappers for all scenes: `bash scripts/train_blender.sh`, `bash scripts/train_mip360.sh`.
Checkpoints are saved as `output/<run>/<scene>/point_cloud/iteration_30000/point_cloud.ply`.
We do not redistribute the large `.ply` checkpoints; use your own trained ATW-GS models or point
`--checkpoint` at an existing PLY.

## 4. Evaluation protocol

Both evaluation scripts evaluate **the same checkpoint** under ATW-GS (`--method atw`, M0) and PMT-GS
(`--method pmt`), across x1/x2/x4/x8 target resolutions, using the official test split. PSNR and SSIM
use `utils.image_utils.psnr` and `utils.loss_utils.ssim`; LPIPS is VGG from `lpips.LPIPS(net='vgg')`
with `normalize=True`.

Final PMT-GS configuration (hard-coded defaults in both scripts):

- `dmm_mode=8`, `hybrid_window=True`, `gaussian_window=False`;
- K=4 persistent components, β=0.85 (passed as kernel `aniso_tau`);
- internal-γ schedule `[1.0, 1.0, 1.0, 1.04]` for target scales x1,x2,x4,x8;
- `dmm_eta=1.0`;
- Blender: white background, x1=800×800; Mip-NeRF 360: black background, `-r4` base, `filter3d=True`.

The target resolutions are x1/x2/x4/x8: 800/400/200/100 for Blender, and per-scene base scaled by
1, 1/2, 1/4, 1/8 for Mip-NeRF 360. Each target is rendered directly at that resolution (no
post-hoc downsample).

### Blender

```bash
python tools/eval_blender.py --scene lego --model-dir output/T1_x1/lego \
    --method pmt --lpips --output results/eval/lego_pmt.json
```

Repeat with `--method atw` for M0. `bash scripts/eval_all_blender.sh` evaluates all eight scenes.
Expected final full-test means (8 scenes, 200 views/scene/scale):
ATW-GS **35.786681 / 0.981235 / 0.019571**, PMT-GS **37.245989 / 0.982285 / 0.018460**
(PSNR / SSIM / LPIPS).

### Mip-NeRF 360

```bash
python tools/eval_mip360.py --scene kitchen --data-root data/mipnerf360 \
    --model-dir output/T3a_x1/kitchen --method pmt --lpips \
    --output results/eval/kitchen_pmt.json
```

Use `--method atw` for M0. `bash scripts/eval_all_mip360.sh` evaluates all nine scenes. Expected final
means: ATW-GS **30.000770 / 0.897487 / 0.116533**, PMT-GS **30.381815 / 0.899833 / 0.114280**.

### Small smoke checks

These are **not** benchmark results; they verify a successful build. With our final environment:
- Blender `lego`, first two test views (`--views 0,1`, 4 scales, LPIPS on), `--method pmt`:
  mean PSNR 35.284420, SSIM 0.992746, LPIPS 0.007658.
- Mip-NeRF 360 `kitchen`, first two test views (`--views 0,1`, 4 scales, no LPIPS), `--method pmt`:
  mean PSNR 29.840302, SSIM 0.961632.

Small differences from a different GPU are expected from floating-point nondeterminism. On our
machine, same-build full-method controls differ by ≤ 0.000122 dB per scene.

### Aggregate JSON to CSV

```bash
python tools/summarize_eval.py results/eval/blender --output results/eval/blender/summary.csv
```

## 5. Efficiency benchmark

`tools/benchmark_efficiency.py` times only the forward render using CUDA Events. It warms up each
configuration, times 30 repeated renders per view (excluding model loading and metrics), and records
latency statistics, FPS and peak allocated/reserved memory.

```bash
bash scripts/run_benchmark.sh --scenes lego,ficus,hotdog,materials \
    --views 0,5,10,15,19 --warmup 10 --repeats 30
```

Hardware/protocol: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), PyTorch 2.12.1+cu130,
no other GPU-dense job during timed runs. The final paper table is
[`results/table7_efficiency.csv`](../results/table7_efficiency.csv); it also includes comparison rows
from the same protocol (measured in an earlier benchmark run; marked in `measurement_source`).

## 6. Result files and checks

[`results/`](../results/) contains the final six-decimal summary CSVs used for the tables:

| file | content |
|---|---|
| `main_results.csv` | Blender and Mip-NeRF 360 final M0 vs PMT-GS |
| `table3_numerical_integration.csv` | numerical integration reference comparison |
| `table4_ablation.csv` | main ablation 7 rows |
| `table4_ablation_deltas.csv` | overall / per-scene / per-scale deltas plus supplied controls |
| `table5_cross_training_scale.csv` | T2_x8, T3b_x8, T3c_MS, per-scale and mean |
| `table6_cross_model_generalization.csv` | 3DGS / Mip-Splatting / Analytic-Splatting, original vs +PMT-GS |
| `table7_efficiency.csv` | latency / FPS / peak memory / matched-scale PSNR |

Rows are rounded to six decimals from full-precision JSON outputs. `docs/RESULTS.md` explains the
protocol and the boundary-condition/negative results (particularly T2_x8, T3b_x8 and native-resolution
cross-model regressions).

## 7. Implementation notes

- The added fields in `gaussian_renderer.render` are `dmm_mode`, `dmm_eta`, `dmm_gamma`; they are
  forwarded to `GaussianRasterizationSettings`. Existing ATW-GS training calls use the defaults and
  therefore behave identically to the upstream hybrid-window pipeline.
- PMT-GS evaluation is forward-only (`torch.no_grad`). The new modes are not used as a training loss
  in our experiments; do not expect `train.py` to optimise them without implementing the corresponding
  backward pass.
- Full-precision per-view evaluation JSONs from our research runs are available on request. The
  repository contains the final summary CSVs and qualitative assets to keep the checkout lightweight.
- The repository intentionally contains no checksum files or hash-pinned manifests. Reproducibility is
  documented through commands, software versions, configurations and full metric tables.
