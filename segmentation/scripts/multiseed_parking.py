# -*- coding: utf-8 -*-
"""Train the five parking models across additional seeds to measure seed-to-seed spread.

Seed 42 is already done (runs/*_retrain20260916). This adds the seeds given on the
command line, one run at a time so wall-clock timings stay clean. Original run dirs
are never touched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)
BASE = [
    ("pointnet_wide", "parking_area_pointnet_wide_natural_bs128_ep160"),
    ("pointnext_lite", "parking_area_pointnext_lite_natural_bs96_ep140"),
    ("ptlite_bs8_ep80", "parking_area_point_transformer_lite_natural_ep80"),
    ("ptlite_bs16_ep140", "parking_area_point_transformer_lite_natural_bs16_ep140"),
    ("edgeconv", "parking_area_edgeconv_natural_bs16_ep120"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 123, 2024])
    args = ap.parse_args()

    logdir = ROOT / "runs" / "_multiseed_logs_20260916"
    logdir.mkdir(parents=True, exist_ok=True)
    summary_path = logdir / "multiseed_summary.json"
    summary = json.load(open(summary_path, encoding="utf-8")) if summary_path.exists() else []
    done = {(r["model"], r["seed"]) for r in summary}

    total = len(args.seeds) * len(BASE)
    n = 0
    sweep_t0 = time.perf_counter()
    for seed in args.seeds:
        for name, base in BASE:
            n += 1
            if (name, seed) in done:
                print(f"[{n}/{total}] skip {name} seed={seed} (already done)", flush=True)
                continue
            cfg_src = json.load(open(ROOT / "configs" / f"{base}.json", encoding="utf-8"))
            tag = f"seed{seed}"
            cfg_src["training"]["run_dir"] = f"{cfg_src['training']['run_dir']}_{tag}"
            cfg_src["training"]["seed_everything"] = seed
            cfg_src["training"]["deterministic"] = False
            cfg_src["_multiseed_note"] = (
                "seed-variance sweep; original run dir untouched; the historical run was UNSEEDED")
            cfg_path = ROOT / "configs" / f"{base}_{tag}.json"
            json.dump(cfg_src, open(cfg_path, "w", encoding="utf-8"), indent=2)

            log = logdir / f"{name}_{tag}.log"
            print(f"[{n}/{total}] [{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
                  f"START {name} seed={seed}", flush=True)
            t0 = time.perf_counter()
            with log.open("w", encoding="utf-8") as fh:
                proc = subprocess.run(
                    [str(PY), "-m", "bridge_segment.train", "--config",
                     f"configs/{cfg_path.name}"],
                    cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, text=True)
            dt = time.perf_counter() - t0
            run_dir = ROOT / cfg_src["training"]["run_dir"]
            meta_p = run_dir / "run_meta.json"
            rec = {"model": name, "seed": seed, "returncode": proc.returncode,
                   "minutes": round(dt / 60, 2), "run_dir": str(run_dir),
                   "config": str(cfg_path), "log": str(log)}
            if meta_p.exists():
                m = json.load(open(meta_p, encoding="utf-8"))
                rec.update({"wall_clock_hours": m["timing"]["wall_clock_hours"],
                            "epochs_completed": m["training"]["epochs_completed"],
                            "best_epoch": m["training"]["best_epoch"],
                            "best_val_mean_iou": m["training"]["best_val_mean_iou"],
                            "gpu": m["hardware"].get("gpu_name"),
                            "train_peak_memory_mb": m["peak_memory_mb"]})
            else:
                rec["error"] = "no run_meta.json - run failed"
            summary.append(rec)
            json.dump(summary, open(summary_path, "w"), indent=2)
            elapsed = (time.perf_counter() - sweep_t0) / 60
            print(f"[{n}/{total}] DONE {name} seed={seed} rc={proc.returncode} {dt / 60:.1f} min "
                  f"| sweep elapsed {elapsed:.0f} min", flush=True)

    print("\n" + "=" * 92)
    for r in summary:
        print("%-20s seed=%-5s rc=%d %7.1f min  best_ep=%s best_val=%s"
              % (r["model"], r["seed"], r["returncode"], r["minutes"],
                 r.get("best_epoch"),
                 ("%.4f" % r["best_val_mean_iou"]) if r.get("best_val_mean_iou") is not None else "-"))
    print("\nwrote", summary_path)


if __name__ == "__main__":
    main()
