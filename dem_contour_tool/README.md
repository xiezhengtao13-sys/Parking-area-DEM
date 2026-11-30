# DEM Contour Tool — Human-in-the-Loop DEM Inspection

Interactive demonstration of the level-set selection used to delineate the
human-in-the-loop (HITL) expert reference in the paper. This is a simplified
demonstration version: it runs on resampled display grids and does not
implement every rule of the full-resolution reference workflow.

## Quick Start

```bash
cd dem_contour_tool
python3 -m http.server 8765
# Open http://localhost:8765/dem_contour_tool.html
```

## Included DEM Data

Display grids of the anonymised DEMs, each resampled to about 1,200 pixels on its long
side (each pixel stores the mean elevation and the number of 0.01 m cells it covers):

| Site | Full DEM (rows × cols) | Valid area (m²) | Source grid (m) | Role |
|------|-------------|:---------:|:--------:|------|
| Site A | 4 701 × 5 900 | 1 109 | 0.01 | Paper Site A |
| Site B | 12 061 × 8 574 | 3 475 | 0.01 | Paper Site B |
| Site C | 4 507 × 3 108 | 705 | 0.01 | Paper Site C |
| Extra 1 | 24 564 × 12 778 | 13 849 | 0.01 | Additional scene, segmentation training only |
| Extra 2 | 10 014 × 7 781 | 5 575 | 0.01 | Additional scene, segmentation training only |

Site letters A–C follow the paper. The full-resolution DEMs of Sites A–C are in the
[`dem-data-v1` release](https://github.com/xiezhengtao13-sys/Parking-area-DEM/releases/tag/dem-data-v1).

All display data is embedded in `dem_contour_data.js`. The original site identifiers
have been replaced with generic labels. No geographic coordinates, place names, or
acquisition metadata are included.

## How to Use

1. Select a DEM site from the dropdown.
2. The tool displays a colour-mapped DEM. Low elevations are blue-green;
   high elevations are beige.
3. Choose a depth-severity standard (USA 13/25 mm, Japan 20/40 mm, or
   PAVER/PCI).
4. Click a seed cell inside a depression and set the water level. The tool
   returns the 4-connected region of cells below that level containing the
   seed; a region that reaches the border of the image is rejected.
5. Each selected region is coloured by depth band and summarised.
6. Export results as CSV (area, volume, max depth, depth-band breakdown
   per region).

## Workflow Role

In the paper, the HITL manual interpretation serves as an **expert reference
baseline** — not as field-verified ground truth. The analyst selects each
depression by a seed cell and a water level on the DEM, and the automated
algorithms (Priority-Flood, Hampel-MAD, Black Top-Hat, Quadratic Fit) are
evaluated against the resulting masks using area-weighted IoU. The reference
in the paper was delineated on the full-resolution DEMs.

## No External Dependencies

The tool is a single HTML file + one JavaScript data file. No build step,
no package manager, no server-side component. It works offline in any
modern browser.
