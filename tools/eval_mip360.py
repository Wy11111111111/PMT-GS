#!/usr/bin/env python3
"""Evaluate ATW-GS (M0) or PMT-GS on Mip-NeRF 360 at four target scales.

Example:
    python tools/eval_mip360.py --scene kitchen --checkpoint output/T3a_x1/kitchen \
        --data-root /path/to/mipnerf360 --method pmt --lpips \
        --output results/eval/kitchen_pmt.json
"""
from __future__ import annotations

import argparse
import json
import math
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
from scene.dataset_readers import readColmapSceneInfo  # noqa: E402
from utils.camera_utils import cameraList_from_camInfos  # noqa: E402
from utils.image_utils import psnr as get_psnr  # noqa: E402
from utils.loss_utils import ssim as get_ssim  # noqa: E402

INTERNAL_GAMMA = [1.0, 1.0, 1.0, 1.04]
GIB = 1024.0 ** 3


def resolve_checkpoint(model_dir: Path | None, checkpoint: Path | None, iteration: int) -> Path:
    if checkpoint is not None:
        return checkpoint
    if model_dir is None:
        raise SystemExit("Provide --checkpoint or --model-dir.")
    return model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", required=True)
    p.add_argument("--data-root", type=Path, required=True, help="Directory containing the original Mip-NeRF 360 COLMAP scenes")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--method", choices=["atw", "pmt"], default="pmt")
    p.add_argument("--scales", default="1,2,4,8")
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument("--dmm-eta", type=float, default=1.0)
    p.add_argument("--gamma-schedule", default=",".join(map(str, INTERNAL_GAMMA)))
    p.add_argument("--views", default="", help="Optional comma-separated camera indices (smoke tests)")
    p.add_argument("--lpips", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    scales = [float(x) for x in args.scales.split(",")]
    gamma_sched = [float(x) for x in args.gamma_schedule.split(",")]
    if len(gamma_sched) != 4:
        raise SystemExit("--gamma-schedule must contain four values for x1,x2,x4,x8.")
    checkpoint = resolve_checkpoint(args.model_dir, args.checkpoint, args.iteration)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    data_scene = args.data_root / args.scene

    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    dataset = GroupParams()
    dataset.sh_degree = 3
    dataset.source_path = str(data_scene)
    dataset.model_path = str(args.model_dir or checkpoint.parent)
    dataset.images = "images"
    dataset.resolution = 4             # -r 4, standard Mip-NeRF 360 evaluation base
    dataset.white_background = False
    dataset.data_device = "cuda"
    dataset.eval = True
    dataset.train_res = [1.0]
    dataset.sample_more_highres = False

    pipeline = GroupParams()
    pipeline.convert_SHs_python = False
    pipeline.compute_cov3D_python = False
    pipeline.debug = False

    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(str(checkpoint))
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    scene_info = readColmapSceneInfo(str(data_scene), "images", True)
    infos = scene_info.test_cameras
    if args.views:
        infos = [infos[int(i)] for i in args.views.split(",")]
    if not infos:
        raise RuntimeError("No test views selected.")
    lpips_fn = None
    if args.lpips:
        from lpips import LPIPS
        lpips_fn = LPIPS(net="vgg").eval().cuda()

    per_scale = {}
    with torch.no_grad():
        for scale in scales:
            si = [1.0, 2.0, 4.0, 8.0].index(float(scale))
            views = cameraList_from_camInfos(infos, float(scale), dataset)
            gamma = gamma_sched[si] if args.method == "pmt" else 1.0
            psnr_vals, ssim_vals, lpips_vals = [], [], []
            ts = time.perf_counter()
            for view in views:
                out = render(
                    view, gaussians, pipeline, background,
                    filter3d=True, gaussian_window=False, hybrid_window=True,
                    aniso_tau=args.beta, dmm_mode=8 if args.method == "pmt" else 0,
                    dmm_eta=args.dmm_eta, dmm_gamma=gamma,
                )
                rendering = out["render"]
                gt = view.original_image[0:3, :, :]
                psnr_vals.append(float(get_psnr(gt, rendering).mean().double().item()))
                ssim_vals.append(float(get_ssim(gt, rendering).mean().double().item()))
                if lpips_fn is not None:
                    lpips_vals.append(float(lpips_fn(gt, rendering, normalize=True).mean().item()))
            per_scale[str(int(scale))] = {
                "width": int(views[0].image_width),
                "height": int(views[0].image_height),
                "num_views": len(views),
                "psnr": math.fsum(psnr_vals) / len(psnr_vals),
                "ssim": math.fsum(ssim_vals) / len(ssim_vals),
                "lpips": (math.fsum(lpips_vals) / len(lpips_vals)) if lpips_vals else None,
                "eval_wall_s": time.perf_counter() - ts,
                "dmm_gamma_used": gamma,
                "beta_used": args.beta if args.method == "pmt" else None,
                "view_names": [Path(c.image_name).stem for c in infos],
                "per_view": {"psnr": psnr_vals, "ssim": ssim_vals, "lpips": lpips_vals or None},
            }
            print(f"[{args.scene}/{args.method}] x{int(scale)} {views[0].image_width}x{views[0].image_height} "
                  f"n={len(views)} PSNR {per_scale[str(int(scale))]['psnr']:.6f} "
                  f"SSIM {per_scale[str(int(scale))]['ssim']:.6f}", flush=True)

    n_sc = len(per_scale)
    mean = {
        "psnr": math.fsum(v["psnr"] for v in per_scale.values()) / n_sc,
        "ssim": math.fsum(v["ssim"] for v in per_scale.values()) / n_sc,
        "lpips": (math.fsum(v["lpips"] for v in per_scale.values()) / n_sc) if lpips_fn is not None else None,
    }
    result = {
        "schema": "pmt-gs-eval-v1",
        "dataset": "mipnerf360",
        "scene": args.scene,
        "method": args.method,
        "dmm_mode": 8 if args.method == "pmt" else 0,
        "beta": args.beta,
        "dmm_eta": args.dmm_eta,
        "gamma_schedule": gamma_sched if args.method == "pmt" else None,
        "resolution_arg": 4,
        "filter3d": True,
        "white_background": False,
        "scales": scales,
        "checkpoint": str(checkpoint),
        "gaussian_count": int(gaussians.get_xyz.shape[0]),
        "lpips_enabled": bool(args.lpips),
        "per_scale": per_scale,
        "mean_over_scales": mean,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "device_total_gib": torch.cuda.get_device_properties(0).total_memory / GIB,
            "wall_s": time.perf_counter() - t_start,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(f"[{args.scene}/{args.method}] mean PSNR {mean['psnr']:.6f} SSIM {mean['ssim']:.6f}"
          + (f" LPIPS {mean['lpips']:.6f}" if mean["lpips"] is not None else "")
          + f" -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
