#!/usr/bin/env python3
"""Pure-forward CUDA-event efficiency benchmark for ATW-GS (M0) and final PMT-GS.

Example:
  python tools/benchmark_efficiency.py --scenes lego,ficus,hotdog,materials \
      --views 0,5,10,15,19 --warmup 10 --repeats 30 \
      --output-dir results/benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from arguments import GroupParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel  # noqa: E402
from scene.dataset_readers import readCamerasFromTransforms  # noqa: E402
from utils.camera_utils import cameraList_from_camInfos  # noqa: E402

INTERNAL_GAMMA = [1.0, 1.0, 1.0, 1.04]


def pct(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(math.floor(k)), min(int(math.ceil(k)), len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "nerf_synthetic")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "output" / "T1_x1")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--scenes", default="lego,ficus,hotdog,materials")
    ap.add_argument("--views", default="0,5,10,15,19", help="Zero-based official test view indices")
    ap.add_argument("--scales", default="1,2,4,8")
    ap.add_argument("--methods", default="m0,pmt")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--beta", type=float, default=0.85)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    scenes = [s for s in args.scenes.split(",") if s]
    view_ids = [int(v) for v in args.views.split(",") if v]
    scales = [float(s) for s in args.scales.split(",")]
    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        if m not in {"m0", "pmt"}:
            raise SystemExit(f"Unknown method {m}; expected m0 or pmt")

    dataset = GroupParams()
    dataset.sh_degree = 3
    dataset.images = "images"
    dataset.resolution = -1
    dataset.white_background = True
    dataset.data_device = "cuda"
    dataset.eval = True
    dataset.train_res = [1.0]
    dataset.sample_more_highres = False
    pipeline = GroupParams()
    pipeline.convert_SHs_python = False
    pipeline.compute_cov3D_python = False
    pipeline.debug = False
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for scene in scenes:
        data_scene = args.data_root / scene
        ckpt = args.checkpoints / scene / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        dataset.source_path = str(data_scene)
        dataset.model_path = str(args.checkpoints / scene)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gaussians = GaussianModel(sh_degree=3)
        gaussians.load_ply(str(ckpt))
        infos = readCamerasFromTransforms(str(data_scene), "transforms_test.json", True, ".png")
        selected = [infos[i] for i in view_ids]

        result = {
            "schema": "pmt-gs-benchmark-v1",
            "scene": scene,
            "checkpoint": str(ckpt),
            "view_indices": view_ids,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "per_scale": {},
        }
        with torch.no_grad():
            for scale in scales:
                si = [1.0, 2.0, 4.0, 8.0].index(float(scale))
                views = cameraList_from_camInfos(selected, float(scale), dataset)
                for method in methods:
                    gamma = INTERNAL_GAMMA[si] if method == "pmt" else 1.0
                    # Warm up this exact configuration on all views.
                    for v in views:
                        for _ in range(args.warmup):
                            render(v, gaussians, pipeline, background, gaussian_window=False,
                                   hybrid_window=True, aniso_tau=args.beta,
                                   dmm_mode=8 if method == "pmt" else 0, dmm_eta=1.0, dmm_gamma=gamma)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    per_view_ms = []
                    for v in views:
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(args.repeats):
                            render(v, gaussians, pipeline, background, gaussian_window=False,
                                   hybrid_window=True, aniso_tau=args.beta,
                                   dmm_mode=8 if method == "pmt" else 0, dmm_eta=1.0, dmm_gamma=gamma)
                        end.record()
                        torch.cuda.synchronize()
                        per_view_ms.append(start.elapsed_time(end) / args.repeats)
                    peak_alloc = int(torch.cuda.max_memory_allocated())
                    peak_res = int(torch.cuda.max_memory_reserved())
                    mean_ms = statistics.fmean(per_view_ms)
                    med_ms = statistics.median(per_view_ms)
                    p95_ms = pct(per_view_ms, 0.95)
                    x = {
                        "n_views": len(views), "mean_ms": mean_ms, "median_ms": med_ms, "p95_ms": p95_ms,
                        "fps_mean": 1000.0 / mean_ms, "fps_median": 1000.0 / med_ms, "fps_p95": 1000.0 / p95_ms,
                        "peak_alloc_bytes": peak_alloc, "peak_reserved_bytes": peak_res,
                        "peak_allocated_gib": peak_alloc / 1024 ** 3, "peak_reserved_gib": peak_res / 1024 ** 3,
                        "resolution": [int(views[0].image_width), int(views[0].image_height)],
                        "dmm_mode": 8 if method == "pmt" else 0, "dmm_gamma": gamma, "beta": args.beta,
                        "per_view_ms": per_view_ms,
                    }
                    result["per_scale"].setdefault(str(int(scale)), {})[method] = x
                    print(f"[{scene}/{method}] x{int(scale)} median {med_ms:.4f} ms  "
                          f"FPS(med) {1000.0/med_ms:.2f}  peak_alloc {peak_alloc/1024**3:.4f} GiB", flush=True)
        out = args.output_dir / f"{scene}.json"
        out.write_text(json.dumps(result, indent=2))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
