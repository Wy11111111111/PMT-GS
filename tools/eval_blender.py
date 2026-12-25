#!/usr/bin/env python3
"""Evaluate ATW-GS (M0) or PMT-GS on Blender at several render resolutions.

Example (from the repository root, after installing the CUDA extensions):

    python tools/eval_blender.py --scene lego --checkpoint output/T1_x1/lego \
        --method pmt --lpips --output results/eval/lego_pmt.json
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
from scene.dataset_readers import readCamerasFromTransforms  # noqa: E402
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
    p.add_argument("--scene", required=True, help="Blender scene name, e.g. lego")
    p.add_argument("--data-root", type=Path, default=ROOT / "data" / "nerf_synthetic")
    p.add_argument("--model-dir", type=Path, default=None, help="Directory containing point_cloud/iteration_*/point_cloud.ply")
    p.add_argument("--checkpoint", type=Path, default=None, help="Direct path to a Gaussian PLY checkpoint")
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--method", choices=["atw", "pmt"], default="pmt")
    p.add_argument("--scales", default="1,2,4,8", help="Render resolution scales; 1=800x800, 2=400, 4=200, 8=100")
    p.add_argument("--beta", type=float, default=0.85, help="PMT split fraction (kernel aniso_tau argument)")
    p.add_argument("--dmm-eta", type=float, default=1.0)
    p.add_argument("--gamma-schedule", default=",".join(map(str, INTERNAL_GAMMA)))
    p.add_argument("--views", default="", help="Optional comma-separated zero-based official-test view indices (for smoke tests)")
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

    # These are the ATW-GS render.py defaults used for our Blender protocol.
    dataset = GroupParams()
    dataset.sh_degree = 3
    dataset.source_path = str(data_scene)
    dataset.model_path = str(args.model_dir or checkpoint.parent)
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

    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_ply(str(checkpoint))
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")

    infos = readCamerasFromTransforms(str(data_scene), "transforms_test.json", True, ".png")
    if args.views:
        keep = [int(x) for x in args.views.split(",")]
        infos = [infos[i] for i in keep]
    if not infos:
        raise RuntimeError("No test views selected.")
    base_names = [Path(c.image_name).stem for c in infos]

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
                    gaussian_window=False, hybrid_window=True,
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
                "view_names": base_names,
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
        "dataset": "blender",
        "scene": args.scene,
        "method": args.method,
        "dmm_mode": 8 if args.method == "pmt" else 0,
        "beta": args.beta,
        "dmm_eta": args.dmm_eta,
        "gamma_schedule": gamma_sched if args.method == "pmt" else None,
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
