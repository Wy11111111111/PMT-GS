#!/usr/bin/env python3
"""Aggregate per-scene evaluation JSONs produced by eval_blender.py / eval_mip360.py into a CSV."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="JSON files or directories to search recursively")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    files = []
    for p in args.inputs:
        files.extend(sorted(p.rglob("*.json")) if p.is_dir() else [p])
    rows = []
    for path in files:
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        if d.get("schema") != "pmt-gs-eval-v1":
            continue
        row = {
            "dataset": d["dataset"], "scene": d["scene"], "method": d["method"],
            "PSNR": d["mean_over_scales"]["psnr"], "SSIM": d["mean_over_scales"]["ssim"],
            "LPIPS": d["mean_over_scales"]["lpips"], "scales": ",".join(map(str, d["scales"])),
            "checkpoint": d["checkpoint"],
        }
        for s, v in sorted(d["per_scale"].items(), key=lambda kv: float(kv[0])):
            row[f"PSNR_x{s}"] = v["psnr"]
            row[f"SSIM_x{s}"] = v["ssim"]
            row[f"LPIPS_x{s}"] = v["lpips"]
        rows.append(row)
    if not rows:
        raise SystemExit("No pmt-gs-eval-v1 JSONs found.")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.output} with {len(rows)} rows")


if __name__ == "__main__":
    main()
