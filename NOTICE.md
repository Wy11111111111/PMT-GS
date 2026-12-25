# Notice and attribution

This repository is a research code release for **PMT-GS**. It builds on the public ATW-GS codebase
and the Gaussian Splatting ecosystem.

## Upstream code

- **ATW-GS** — Anisotropic Transmittance Windows for Anti-Aliased 3D Gaussian Splatting.
  Original repository: <https://github.com/HanaLebeta/ATWGS>.
  The `train.py`, `render.py`, `arguments/`, `scene/`, `utils/`, `gaussian_renderer/` base code,
  `submodules/simple-knn/`, and the original parts of `submodules/gaussian-blending/` are derived
  from ATW-GS, released under the MIT License (original copyright notice preserved in `LICENSE`).
  Our `docs/upstream_ATWGS_README.md` preserves the upstream README for reference.
- **3D Gaussian Splatting** — original differentiable rasterizer and training design
  (<https://github.com/graphdeco-inria/gaussian-splatting>).
- **Mip-Splatting** and **Analytic-Splatting** — public baselines used only for the cross-model
  comparison. Their original code and licenses remain with their authors.

## Changes made for PMT-GS

The new implementation is concentrated in `submodules/gaussian-blending/` (modified CUDA forward pass
and Python wrapper) and the added evaluation/benchmark tools under `tools/`. We expose the PMT-GS
settings through `gaussian_renderer/__init__.py` with defaults that preserve upstream behavior.
`train.py` and the data/geometry infrastructure are the upstream ATW-GS training path; PMT-GS is
applied at inference with the original pretrained checkpoint.

The quantitative results in `results/` were produced by the authors' research runs. Third-party
datasets (Blender / NeRF Synthetic and Mip-NeRF 360) and checkpoints are not redistributed here.

## License

The project is released under the MIT License. See [LICENSE](LICENSE).
