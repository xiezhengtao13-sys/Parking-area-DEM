# -*- coding: utf-8 -*-
"""Benchmark the five parking-area segmentation checkpoints on one GPU.

Inference only - no training, no weight updates. Uses real held-out test blocks
from data/processed/parking_area_binary_vox10_natural_allblocks/test and the same
input normalisation as bridge_segment/infer.py::_normalize_input, so the timed
forward pass is the one the project actually runs.

Every model is timed under identical conditions (same GPU, same fp32 precision,
same 4096 points/sample, same warm-up and iteration counts). A common batch size
gives the apples-to-apples comparison; each model's own configured inference
batch size is timed as a second row.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridge_segment.model import build_model  # noqa: E402

DATA = ROOT / "data" / "processed" / "parking_area_binary_vox10_natural_allblocks" / "test"

MODELS = [
    ("ptlite_bs8_ep80",     "configs/parking_area_point_transformer_lite_natural_ep80.json",
     "runs/parking_area_point_transformer_lite_natural_allblocks_bs8_ep80/best_model.pt"),
    ("ptlite_bs16_ep140",   "configs/parking_area_point_transformer_lite_natural_bs16_ep140.json",
     "runs/parking_area_point_transformer_lite_natural_allblocks_bs16_ep140/best_model.pt"),
    ("pointnext_lite",      "configs/parking_area_pointnext_lite_natural_bs96_ep140.json",
     "runs/parking_area_pointnext_lite_natural_allblocks_bs96_ep140/best_model.pt"),
    ("edgeconv",            "configs/parking_area_edgeconv_natural_bs16_ep120.json",
     "runs/parking_area_edgeconv_natural_allblocks_bs16_ep120/best_model.pt"),
    ("pointnet_wide",       "configs/parking_area_pointnet_wide_natural_bs128_ep160.json",
     "runs/parking_area_pointnet_wide_natural_allblocks_bs128_ep160/best_model.pt"),
]


def normalize_input(xyz: np.ndarray, feats: np.ndarray) -> np.ndarray:
    """Identical to bridge_segment/infer.py::_normalize_input."""
    local = xyz.astype(np.float32).copy()
    local -= local.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(local, axis=1).max()
    if scale > 0:
        local /= scale
    return np.concatenate([local, feats.astype(np.float32)], axis=1)


def load_pool(n_samples: int) -> np.ndarray:
    files = sorted(glob.glob(str(DATA / "*.npz")))
    if not files:
        raise FileNotFoundError(f"no test samples under {DATA}")
    out = []
    for f in files[:n_samples]:
        d = np.load(f)
        out.append(normalize_input(d["points"], d["features"]))
    return np.stack(out, axis=0)


def bench(model, x, warmup, iters):
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    ev_a = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_b = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(iters):
            ev_a[i].record()
            model(x)
            ev_b[i].record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / iters * 1000.0
    times = [ev_a[i].elapsed_time(ev_b[i]) for i in range(iters)]
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
    peak_res = torch.cuda.max_memory_reserved() / 2 ** 20
    return times, wall, peak_alloc, peak_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/segmentation_benchmark.csv")
    ap.add_argument("--common-batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available - refusing to report CPU timings as GPU timings")
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = True
    tf32 = {"matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)}
    env = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
           "host": platform.node(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           **tf32}
    print(json.dumps(env, indent=2))

    max_bs = max([args.common_batch] + [64])
    pool = load_pool(max(128, max_bs))
    print("loaded %d real test blocks, %d points x %d channels each"
          % (pool.shape[0], pool.shape[1], pool.shape[2]))

    rows = []
    for name, cfg_rel, ckpt_rel in MODELS:
        cfg = json.load(open(ROOT / cfg_rel, encoding="utf-8"))
        ckpt_path = ROOT / ckpt_rel
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(ckpt_path, map_location="cpu")
        model = build_model(ck.get("model_config") or cfg["model"],
                            int(ck["input_channels"]), int(ck["num_classes"]))
        model.load_state_dict(ck["model_state"])
        model.to(dev).eval()
        params = sum(p.numel() for p in model.parameters())
        npts = int(cfg["dataset"].get("sample_points", 4096))
        cfg_bs = int(cfg.get("inference", {}).get("batch_size",
                     cfg["training"].get("batch_size", 8)))

        for tag, bs in (("common", args.common_batch), ("config", cfg_bs)):
            if tag == "config" and bs == args.common_batch:
                continue
            idx = np.arange(bs) % pool.shape[0]
            x = torch.from_numpy(np.ascontiguousarray(pool[idx])).to(dev)
            torch.cuda.empty_cache()
            times, wall, pk, pkres = bench(model, x, args.warmup, args.iters)
            mean = statistics.fmean(times)
            sd = statistics.stdev(times)
            rows.append({
                "model": name,
                "checkpoint": str(ckpt_path),
                "params": params,
                "gpu": gpu,
                "batch_size": bs,
                "num_points": npts,
                "precision": "fp32",
                "inference_mean_ms": round(mean, 4),
                "inference_sd_ms": round(sd, 4),
                "peak_memory_mb": round(pk, 2),
                "throughput": round(bs * npts / (mean / 1000.0), 1),
                "batch_size_kind": tag,
                "inference_median_ms": round(statistics.median(times), 4),
                "inference_p95_ms": round(float(np.percentile(times, 95)), 4),
                "inference_min_ms": round(min(times), 4),
                "wall_per_iter_ms": round(wall, 4),
                "throughput_samples_per_s": round(bs / (mean / 1000.0), 2),
                "peak_memory_reserved_mb": round(pkres, 2),
                "warmup_iters": args.warmup,
                "timed_iters": args.iters,
                "input_layout": "(B,N,C) float32, already resident on GPU; H2D copy excluded",
                "autocast": "none (infer.py runs fp32; amp is training-only)",
                "config": str(ROOT / cfg_rel),
                "run_dir": cfg["training"].get("run_dir", ""),
                "train_batch_size": cfg["training"].get("batch_size"),
                "checkpoint_epoch": ck.get("epoch"),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cudnn_benchmark": tf32["cudnn_benchmark"],
                "matmul_allow_tf32": tf32["matmul_allow_tf32"],
                "cudnn_allow_tf32": tf32["cudnn_allow_tf32"],
                "host": env["host"],
                "timestamp_utc": env["timestamp_utc"],
            })
            print("[%-18s] bs=%-3d(%-6s) params=%9d  %8.3f +/- %6.3f ms  peak %8.2f MB  %10.0f pts/s"
                  % (name, bs, tag, params, mean, sd, pk, rows[-1]["throughput"]))
        del model
        torch.cuda.empty_cache()

    cols = ["model", "checkpoint", "params", "gpu", "batch_size", "num_points", "precision",
            "inference_mean_ms", "inference_sd_ms", "peak_memory_mb", "throughput",
            "batch_size_kind", "inference_median_ms", "inference_p95_ms", "inference_min_ms",
            "wall_per_iter_ms", "throughput_samples_per_s", "peak_memory_reserved_mb",
            "warmup_iters", "timed_iters", "input_layout", "autocast", "config", "run_dir",
            "train_batch_size", "checkpoint_epoch", "torch", "cuda", "cudnn_benchmark",
            "matmul_allow_tf32", "cudnn_allow_tf32", "host", "timestamp_utc"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote", out, "(%d rows)" % len(rows))


if __name__ == "__main__":
    main()
