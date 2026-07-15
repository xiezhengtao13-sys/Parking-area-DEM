# DEM Contour Tool — Human-in-the-Loop DEM Inspection

Interactive web application for manual DEM depression delineation. This tool
was used to produce the human-in-the-loop (HITL) reference masks against which
all automated algorithms are benchmarked.

## Quick Start

```bash
cd dem_contour_tool
python3 -m http.server 8765
# Open http://localhost:8765/dem_contour_tool.html
```

## Included DEM Data

Six anonymised DEM sites from UAV photogrammetry surveys (paved parking areas):

| Site | Rows × Cols | Footprint (m²) | Grid (m) |
|------|-------------|:---------:|:--------:|
| Site A | 24 564 × 12 778 | 13 849 | 0.01 |
| Site B | 4 701 × 5 900 | 1 109 | 0.01 |
| Site C | 12 061 × 8 574 | 3 475 | 0.01 |
| Site D | 4 507 × 3 108 | 705 | 0.01 |
| Site E | 13 967 × 12 890 | 4 020 | 0.01 |
| Site F | 10 014 × 7 781 | 5 575 | 0.01 |

All data is embedded in `dem_contour_data.js`. The original site identifiers
have been replaced with generic labels (site_a–site_f). No geographic
coordinates, place names, or acquisition metadata are included.

## How to Use

1. Select a DEM site from the dropdown.
2. The tool displays a colour-mapped DEM. Low elevations are blue-green;
   high elevations are beige.
3. Choose a depth-severity standard (USA 13/25 mm, Japan 20/40 mm, or
   PAVER/PCI).
4. Draw closed contours around visible depressions using the drawing tools.
5. Each contour is automatically coloured by depth band and summarised.
6. Export results as CSV (area, volume, max depth, depth-band breakdown
   per contour).

## Workflow Role

In the paper, the HITL manual interpretation serves as an **expert reference
baseline** — not as field-verified ground truth. The analyst identifies
depressions visually on the DEM and exports per-depression statistics. The
automated algorithms (Priority-Flood, Hampel-MAD, Black Top-Hat, Quadratic
Fit) are then evaluated against the manual masks using area-weighted IoU.

## No External Dependencies

The tool is a single HTML file + one JavaScript data file. No build step,
no package manager, no server-side component. It works offline in any
modern browser.
