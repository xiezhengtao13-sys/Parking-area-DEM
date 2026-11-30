"""Reproduce the reported regions of Fig. 11 (Sites A-C) from the released DEMs.

Download site_A_dem.tif, site_B_dem.tif and site_C_dem.tif from the repository's
`dem-data-v1` release into one folder, then run

    python examples/reproduce_fig11.py path/to/folder

Each site is filled once and reported under the inclusive (6 mm, 0.40 m) and
selective (15 mm, 0 m) settings. Site B needs about 4 GB of memory.
"""

import sys
from pathlib import Path

from dem_subsidence import PriorityFlood, load_dem_from_geotiff

# region count, area (m2), volume (L) as reported in the paper
PAPER = {
    "A": {"inclusive": (16, 20.14, 379), "selective": (10, 8.14, 255)},
    "B": {"inclusive": (28, 468.32, 16215), "selective": (17, 332.56, 14881)},
    "C": {"inclusive": (8, 134.45, 3416), "selective": (9, 88.63, 2980)},
}


def main(folder: Path) -> int:
    failures = 0
    print(f"{'site':4} {'setting':9} {'regions':>7} {'area m2':>9} {'volume L':>9}   paper")
    for site, expected in PAPER.items():
        dem, valid, meta = load_dem_from_geotiff(folder / f"site_{site}_dem.tif")
        pf = PriorityFlood(cell_x=meta["cell_x"], cell_y=meta["cell_y"])
        raw_depth, lot = pf.depth_field(dem, valid)
        for setting, paper in expected.items():
            r = pf.report(raw_depth, lot, scenario=setting)
            got = (r.n_zones, round(r.total_area_m2, 2), round(r.total_volume_l))
            ok = got == paper
            failures += not ok
            print(f"{site:4} {setting:9} {got[0]:7d} {got[1]:9.2f} {got[2]:9d}   "
                  f"{paper}  {'match' if ok else 'DIFFERENT'}")
    return failures


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    sys.exit(1 if main(folder) else 0)
