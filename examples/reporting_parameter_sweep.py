"""Reporting-parameter sweep (Section 3.10: Table 18, Figs. 18 and 19).

The two reporting parameters act on the depth field, so each DEM is filled once
and the reporting layer is re-applied for every setting. Three outputs:

* grid   -- every (h_min, r_merge) pair: region count, area, volume
            (and area IoU when an expert reference mask is supplied)   [Fig. 18]
* ablation -- the five rows of Table 18                                 [Table 18]
* threshold -- area and volume of the inclusive result that remain as
            the depth threshold rises                                   [Fig. 19]

Example:

    python examples/reporting_parameter_sweep.py data/site_A_dem.tif data/site_C_dem.tif \
        --out sweep.csv

The expert reference masks are not part of the release; pass your own with
``--reference`` (one GeoTIFF per DEM, non-zero = reference region) to get IoU.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from dem_subsidence import PriorityFlood, load_dem_from_geotiff

ABLATION = [  # label, h_min (mm), r_merge (m)
    ("inclusive setting, both parameters", 6.0, 0.40),
    ("h_min only, no grouping", 6.0, 0.0),
    ("grouping only, h_min = 0", 0.0, 0.40),
    ("neither, raw filled depth field", 0.0, 0.0),
    ("selective setting, both parameters", 15.0, 0.0),
]


def _reference(path, shape):
    if path is None:
        return None
    import rasterio

    with rasterio.open(path) as src:
        ref = np.nan_to_num(src.read(1)) != 0
    if ref.shape != shape:
        raise ValueError(f"reference {path} has shape {ref.shape}, DEM has {shape}")
    return ref


def _row(name, mode, h, r, res, pf, lot, ref):
    row = {"dem": name, "output": mode, "h_min_mm": h, "r_merge_m": r,
           "regions": res.n_zones, "area_m2": round(res.total_area_m2, 4),
           "volume_m3": round(res.total_volume_l / 1000.0, 6), "iou": ""}
    if ref is not None:
        reported = res.mask & lot
        union = (reported | ref).sum()
        row["iou"] = round(float((reported & ref).sum() / union), 4) if union else ""
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dems", nargs="+", type=Path)
    ap.add_argument("--reference", nargs="*", type=Path, default=None)
    ap.add_argument("--h-min", nargs="+", type=float,
                    default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25])
    ap.add_argument("--r-merge", nargs="+", type=float,
                    default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[6, 8, 10, 12, 15, 20, 25, 30, 40])
    ap.add_argument("--outputs", nargs="+", default=["grid", "ablation", "threshold"],
                    choices=["grid", "ablation", "threshold"])
    ap.add_argument("--out", type=Path, default=Path("reporting_parameter_sweep.csv"))
    args = ap.parse_args()
    refs = args.reference or [None] * len(args.dems)
    if len(refs) != len(args.dems):
        ap.error("give one --reference per DEM, or none")

    rows = []
    for dem_path, ref_path in zip(args.dems, refs):
        dem, valid, meta = load_dem_from_geotiff(dem_path)
        pf = PriorityFlood(cell_x=meta["cell_x"], cell_y=meta["cell_y"])
        raw_depth, lot = pf.depth_field(dem, valid)
        ref = _reference(ref_path, dem.shape)
        name = dem_path.stem
        if "grid" in args.outputs:
            for h in args.h_min:
                for r in args.r_merge:
                    res = pf.report(raw_depth, lot, min_depth_mm=h, merge_radius_m=r)
                    rows.append(_row(name, "grid", h, r, res, pf, lot, ref))
                    print(f"{name} h_min={h:g} mm r_merge={r:g} m -> {res.n_zones} regions, "
                          f"{res.total_area_m2:.2f} m2", flush=True)
        if "ablation" in args.outputs:
            for label, h, r in ABLATION:
                res = pf.report(raw_depth, lot, min_depth_mm=h, merge_radius_m=r)
                row = _row(name, f"ablation: {label}", h, r, res, pf, lot, ref)
                rows.append(row)
                print(f"{name} {label}: {row['regions']} regions, {row['area_m2']} m2, "
                      f"{row['volume_m3']} m3", flush=True)
        if "threshold" in args.outputs:
            inc = pf.report(raw_depth, lot, scenario="inclusive")
            a0 = inc.mask.sum()
            v0 = inc.depth[inc.mask].astype(np.float64).sum()
            for t in args.thresholds:
                keep = inc.mask & (inc.depth >= t / 1000.0)
                rows.append({"dem": name, "output": "threshold", "h_min_mm": t, "r_merge_m": 0.40,
                             "regions": "", "area_m2": round(float(keep.sum()) * pf.cell_area, 4),
                             "volume_m3": round(float(inc.depth[keep].astype(np.float64).sum()) * pf.cell_area, 6),
                             "iou": "", "area_retained": round(float(keep.sum() / a0), 4) if a0 else "",
                             "volume_retained": round(float(inc.depth[keep].astype(np.float64).sum() / v0), 4) if v0 else ""})
    fields = ["dem", "output", "h_min_mm", "r_merge_m", "regions", "area_m2", "volume_m3", "iou",
              "area_retained", "volume_retained"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
