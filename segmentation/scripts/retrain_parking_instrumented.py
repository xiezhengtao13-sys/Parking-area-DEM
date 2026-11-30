# -*- coding: utf-8 -*-
"""Retrain the five parking-area models sequentially with full instrumentation.

Runs strictly one at a time so the wall-clock timings are not contaminated by
concurrent GPU work. Writes into *_retrain20260916 run dirs; the original runs
and their checkpoints are never touched.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
TAG = "retrain20260916"
CONFIGS = [
    ("pointnet_wide", "parking_area_pointnet_wide_natural_bs128_ep160"),
    ("pointnext_lite", "parking_area_pointnext_lite_natural_bs96_ep140"),
    ("ptlite_bs8_ep80", "parking_area_point_transformer_lite_natural_ep80"),
    ("ptlite_bs16_ep140", "parking_area_point_transformer_lite_natural_bs16_ep140"),
    ("edgeconv", "parking_area_edgeconv_natural_bs16_ep120"),
]
LOGDIR = ROOT / "runs" / "_retrain_logs_20260916"
LOGDIR.mkdir(parents=True, exist_ok=True)

summary = []
for name, base in CONFIGS:
    cfg = f"configs/{base}_{TAG}.json"
    log = LOGDIR / f"{name}.log"
    print(f"\n{'=' * 90}\n[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] START {name}  ({cfg})",
          flush=True)
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run([str(PY), "-m", "bridge_segment.train", "--config", cfg],
                              cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, text=True)
    dt = time.perf_counter() - t0
    run_dir = ROOT / json.load(open(ROOT / cfg, encoding="utf-8"))["training"]["run_dir"]
    meta = run_dir / "run_meta.json"
    ok = proc.returncode == 0 and meta.exists()
    rec = {"model": name, "config": cfg, "returncode": proc.returncode,
           "subprocess_seconds": round(dt, 2), "run_dir": str(run_dir), "ok": ok}
    if meta.exists():
        m = json.load(open(meta, encoding="utf-8"))
        rec.update({"wall_clock_hours": m["timing"]["wall_clock_hours"],
                    "epochs_completed": m["training"]["epochs_completed"],
                    "best_epoch": m["training"]["best_epoch"],
                    "best_val_mean_iou": m["training"]["best_val_mean_iou"],
                    "gpu": m["hardware"].get("gpu_name"),
                    "peak_memory_mb": m["peak_memory_mb"]})
    summary.append(rec)
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] DONE {name} rc={proc.returncode} "
          f"{dt / 60:.1f} min -> {log}", flush=True)
    json.dump(summary, open(LOGDIR / "retrain_summary.json", "w"), indent=2)

print("\n" + "=" * 90)
for r in summary:
    print("%-20s rc=%d %7.1f min  epochs=%s best_ep=%s best_mIoU=%s peak=%sMB"
          % (r["model"], r["returncode"], r["subprocess_seconds"] / 60,
             r.get("epochs_completed"), r.get("best_epoch"),
             (("%.4f" % r["best_val_mean_iou"]) if r.get("best_val_mean_iou") is not None else "-"),
             r.get("peak_memory_mb")))
print("\nwrote", LOGDIR / "retrain_summary.json")
