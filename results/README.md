# Result files

The CSVs in this directory are the final full-precision summaries used for the paper tables.
Definitions and the complete narrative are in [`../docs/RESULTS.md`](../docs/RESULTS.md).

- `main_results.csv` — final Blender and Mip-NeRF 360 M0 vs PMT-GS headline numbers.
- `table3_numerical_integration.csv` — N=32 fixed-projection reference comparison.
- `table4_ablation.csv` — main ablation overall means.
- `table4_ablation_deltas.csv` — overall / per-scene / per-scale ablations + same-build controls.
- `table5_cross_training_scale.csv` — T2_x8, T3b_x8, T3c_MS, per-scale and four-scale mean.
- `table6_cross_model_generalization.csv` — 3DGS / Mip-Splatting / Analytic-Splatting paired original vs +PMT-GS.
- `table7_efficiency.csv` — latency / FPS / GPU memory and matched-scale PSNR.
- `multiseed_full8_summary.csv`, `multiseed_full8_per_seed.csv`, `multiseed_full8_delta_per_seed.csv` — full 8-scene × 3-seed Blender stability results.

PSNR and SSIM are higher-is-better; LPIPS is lower-is-better. Table rows involving qualitative
examples or subsets are labelled as such in the text/CSV. In particular, the cross-training and
cross-model tables include negative / boundary-condition results and should be read together with
`docs/RESULTS.md`.
