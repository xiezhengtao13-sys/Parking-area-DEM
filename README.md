# Parking-area-DEM — DEM Subsidence Detection Algorithms

[![Paper](https://img.shields.io/badge/Automation%20in%20Construction-Vol.%20193-red.svg)](https://doi.org/10.1016/j.autcon.2026.107353)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.autcon.2026.107353-orange.svg)](https://doi.org/10.1016/j.autcon.2026.107353)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Published Paper (Open Access):** Zhengtao Xie, Zhentao Liu, Jiaming Liu, Kai Xue, Shan Gu, and Ji Dang, *"Staged human-in-the-loop UAV–SfM pipeline for delineating ponding-prone subsidence depressions on parking-lot pavements"*, **Automation in Construction**, Vol. 193, Part 2, 107353 (January 2027).  
> **DOI:** [10.1016/j.autcon.2026.107353](https://doi.org/10.1016/j.autcon.2026.107353) | **ScienceDirect:** [Full Text](https://www.sciencedirect.com/science/article/pii/S0926580526005947)

**Label-free quantification of weak-texture pavement subsidence from UAV-photogrammetry-derived DEMs.**

This package implements a family of algorithms that convert a Digital Elevation Model (DEM) into per-depression quantities — area, water volume, depth and centroid — for locating and ranking depressions, without requiring labelled training data for the quantification stage. Depth and volume are relative estimates; using them as repair quantities requires on-site calibration.

The core insight: subsidence on uniform pavement is a **geometry problem**, not an image problem. You cannot see a 3-cm-deep depression on uniformly-grey asphalt in a photograph, but it can be delineated from a 0.01 m DEM by asking: *if it rained, where would the water pond?*

---

## Algorithms

| Method | Type | Output | Drainage-aware |
|--------|------|--------|:---:|
| **Priority-Flood water-filling** | 🟢 Proposed | Ponding depth + per-depression area/volume/depth/centroid | ✅ |
| Local Hampel-MAD residual | 🟡 Statistical baseline | Binary anomaly mask + residual depth | ❌ |
| Black top-hat morphology | 🟡 Morphological baseline | Binary depression mask + top-hat depth | ❌ |
| Local quadratic-fit residual | 🟡 Surface-modelling baseline | Binary depression mask + residual depth | ❌ |

The Priority-Flood method is the only one that directly answers the engineering questions:

- *Where* will water accumulate? → centroid coordinates
- *How much* water? → volume in litres (relative estimate)
- *How deep*? → max and mean depth
- *Which basins first*? → volume-ranked zone IDs

---

## Quick Start

```bash
pip install git+https://github.com/xiezhengtao13-sys/Parking-area-DEM.git
```

Or for local development:

```bash
git clone https://github.com/xiezhengtao13-sys/Parking-area-DEM.git
cd Parking-area-DEM
pip install -e ".[all]"
```

### Minimal Example

```python
import numpy as np
from dem_subsidence import PriorityFlood, load_dem_from_array

# Create or load a DEM (2D numpy array in metres)
dem = np.random.randn(200, 300).astype(np.float32) * 0.005  # example

# Priority-Flood depression filling, inclusive reporting setting of the paper
pf = PriorityFlood(cell_x=0.01, cell_y=0.01)
result = pf.run(dem, scenario="inclusive")

print(f"Detected {result.n_zones} ponding zones")
print(f"Total ponded area: {result.total_area_m2:.2f} m²")
print(f"Total water volume: {result.total_volume_l:.0f} L")

for zone in result.zones[:3]:
    print(f"  Zone {zone.zone_id}: {zone.area_m2:.2f} m², "
          f"{zone.volume_l:.0f} L, max depth {zone.max_depth_m*1000:.1f} mm")

# Depth-severity breakdown (0-20 / 20-40 / ≥40 mm)
bands = pf.depth_band_summary(result)
for band, stats in bands.items():
    print(f"  {band}: {stats['area_m2']:.2f} m², {stats['volume_l']:.0f} L")
```

### Benchmark All Methods

```python
from dem_subsidence import compare_all_methods
from dem_subsidence.metrics import comparison_summary
from dem_subsidence.dem_utils import sample_dem

# Generate a synthetic DEM for demonstration
dem, valid, meta = sample_dem(rows=200, cols=300, depression_depth=0.05)

# Run Priority-Flood to get a reference mask
pf = PriorityFlood(cell_x=meta["cell_x"], cell_y=meta["cell_y"])
ref = pf.run(dem, valid, scenario="inclusive")

# Compare all algorithms
results = compare_all_methods(
    dem, ref.mask, valid,
    cell_x=meta["cell_x"], cell_y=meta["cell_y"],
)
print(comparison_summary(results))
```

---

## Installation

### Requirements

- Python ≥ 3.9
- numpy ≥ 1.24
- scipy ≥ 1.10
- **Optional**: scikit-image ≥ 0.21 (fast depression filling for full-size DEMs), rasterio ≥ 1.3 (GeoTIFF loading), matplotlib ≥ 3.7 (visualisation)

### From GitHub

The package is not published on PyPI; install it from this repository:

```bash
pip install "dem-subsidence[all] @ git+https://github.com/xiezhengtao13-sys/Parking-area-DEM.git"
```

### From source

```bash
git clone https://github.com/xiezhengtao13-sys/Parking-area-DEM.git
cd Parking-area-DEM
pip install -e .            # core only
pip install -e ".[geotiff]" # with GeoTIFF support
pip install -e ".[all]"     # with all optional dependencies
```

### Conda

```bash
conda create -n dem-subsidence python=3.11
conda activate dem-subsidence
conda install numpy scipy scikit-image rasterio -c conda-forge
pip install "git+https://github.com/xiezhengtao13-sys/Parking-area-DEM.git"
```

---

## Detailed Algorithm Description

### 1. Priority-Flood Water-Filling (proposed method)

For each grid cell (i, j), the potential ponding depth is:

$$h(i, j) = \max(z_{\text{fill}}(i,j) - z(i,j), 0)$$

where z_fill is the depression-filled DEM produced by the Priority-Flood algorithm (Barnes et al., 2014).

**Two-parameter reporting layer (Section 2.6 of the paper):**

| Preset | h_min | r_merge | Purpose |
|--------|:-----:|:-------:|---------|
| `inclusive` (default) | 6 mm | 0.40 m | Shallowest responses the survey's own repeatability supports; neighbouring responses grouped |
| `selective` | 15 mm | 0 m | Deeper responses only, each reported separately |
| `storm`, `light` | 3 mm / 15 mm | 0.40 m / 0 m | Presets of the originally submitted manuscript, kept for compatibility |

**Reporting sequence:**
1. Set cells with h < h_min to zero and drop regions smaller than a_min = 0.1 m².
2. Drain large pools banked in a long thin strip along the outer lot boundary
   (area ≥ 15 m², outer-edge contact ≥ 8 m, length/width ≥ 3).
3. Group regions within r_merge by a morphological closing restricted to the lot; bridge
   cells carry a 4 mm film (or h_min if larger); groups smaller than a_min are dropped.
4. Per-region statistics (8-neighbour labelling): area (m²), volume (L), max/mean depth, centroid.

The raster border is an outlet. By default (`nodata="published"`) NoData connected to the
raster border drains the lot edge and an enclosed NoData hole fills like any pit, which is how
the paper's figures were computed; `nodata="barrier"` and `nodata="outlet"` are available for
other assumptions. A coarser grid is obtained with `downsample_block_mean(dem, factor)`;
pass the matching cell size to `PriorityFlood`. Install `scikit-image` for fast filling
of full-size DEMs.

**Key advantage over mask-based baselines:** Priority-Flood models drainage connectivity. A shallow channel between two depressions connects them into one hydrologic unit; a disconnected depression drains independently. This directly mirrors how water actually ponds after rain.

**Reference:** Barnes, R., Lehman, C. & Mulla, D. Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models. *Comput. Geosci.* **62**, 117–127 (2014).

---

### 2. Local Hampel-MAD Residual Detector

A robust local statistical anomaly detector. For each cell, a 1.0 m rolling-median filter computes a local background surface B. The residual is:

$$R(i,j) = z(i,j) - B(i,j)$$

A cell is flagged when:

$$R(i,j) < \text{median}(R) - k \cdot 1.4826 \cdot \text{MAD}(R)$$

where MAD = median absolute deviation and 1.4826 is the consistency factor for Gaussian data.

**Key hyperparameters:** window size (1.0 m), MAD multiplier k (3.0), edge buffer (1.5 m), small-shallow filter.

**Limitation:** This is a *shallow-anomaly* detector. A broad, gentle depression has low local contrast against its ring neighbourhood and will be missed — exactly the defects that matter most for maintenance prioritisation.

**References:**
- Hampel, F. R. *J. Am. Stat. Assoc.* **69**, 383–393 (1974).
- Leys, C. et al. *J. Exp. Soc. Psychol.* **49**, 764–766 (2013).

---

### 3. Black Top-Hat Morphological Detector

Classical mathematical morphology. A grey-scale closing (dilate-then-erode) with a disk structuring element produces a local envelope surface:

$$D_{\text{top-hat}} = \text{closing}(z; \text{disk}_r) - z$$

Cells with top-hat response ≥ 20 mm are flagged.

**Three radii evaluated:** 0.5 m, 1.0 m (main), 1.5 m. Smaller r captures small sharp depressions; larger r captures broader basins but may smooth over small features.

**Limitation:** This is a scale-controlled binary feature extractor. It cannot distinguish connected vs. disconnected basins and cannot compute hydrologically meaningful water volumes.

---

### 4. Local Quadratic Surface-Fit Residual Detector

For each valid cell, a quadratic surface is fitted in a 1.0 m radius circular neighbourhood:

$$z_{\text{fit}} = a x^2 + b y^2 + cxy + dx + ey + f$$

Cells with fitted-minus-observed residuals ≥ 20 mm and ≥ 60% valid-window coverage are flagged.

This models the natural local pavement geometry (crown + cross-slope) and flags deviations from it. It is conceptually the standard engineering approach to road-profile-based defect detection, adapted to the full 2D DEM grid.

---

## Input Data Format

The algorithms operate on a **2D numpy array** of elevations in metres. NaN values indicate no-data (survey boundary, occlusions, etc.).

### Loading from GeoTIFF

```python
from dem_subsidence import load_dem_from_geotiff

dem, valid_mask, meta = load_dem_from_geotiff("path/to/dem.tif")
# meta contains: cell_x, cell_y, width, height, crs
```

### Loading from numpy array

```python
from dem_subsidence import load_dem_from_array

dem, valid_mask, meta = load_dem_from_array(
    your_array, cell_x=0.01, cell_y=0.01, nodata=-9999.0
)
```

### Generating a synthetic DEM for testing

```python
from dem_subsidence.dem_utils import sample_dem

dem, valid, meta = sample_dem(
    rows=200, cols=300,                # grid dimensions
    cell_x=0.01, cell_y=0.01,          # 0.01 m = 1 cm grid
    depression_depth=0.05,             # 5 cm typical depression depth
    random_seed=42,                    # reproducible
)
```

---

## Evaluation Metrics

### Area IoU

$$\text{IoU} = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)}$$

Computed with per-cell area weighting. The reference mask A is typically a human-in-the-loop manual DEM interpretation — **not field-verified ground truth**.

### Important Caveat

There is no independent in-situ depth measurement. The manual DEM interpretation baseline is an expert reading of a colour-mapped DEM and is used as a **spatial consistency reference**, not as ground truth. All comparisons report **agreement**, not accuracy.

### Depth-Severity Bands

The band boundaries are taken from the small, medium and large rut-depth grades of Japanese
pavement inspection (MLIT, 2016). A rut depth is read across a lane cross-section, whereas the
depth here is measured from a basin floor to its own spill point, so the bands are reporting
classes at familiar boundaries, not an equivalence between the two measures.

| Band | Range | Key in `depth_band_summary` | Colour |
|------|-------|-----------------------------|--------|
| Light | 0–20 mm | `shallow` | Green |
| Moderate | 20–40 mm | `moderate` | Yellow |
| Severe | ≥ 40 mm | `severe` | Red |

---

## Project Structure

```
Parking-area-DEM/
├── README.md                           # This file
├── LICENSE
├── pyproject.toml                      # Package metadata and build config
├── requirements.txt                    # Pip dependencies
├── dem_subsidence/                     # Main Python package
│   ├── __init__.py                     # Public API
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── priority_flood.py           # Priority-Flood water-filling
│   │   ├── hampel_mad.py               # Local Hampel-MAD detector
│   │   ├── black_tophat.py             # Black top-hat morphology
│   │   └── quadratic_fit.py            # Local quadratic-fit residual
│   ├── dem_utils.py                    # DEM loading/preprocessing
│   └── metrics.py                      # IoU, comparison runner
├── segmentation/                       # Stage 3 paved-surface segmentation
│   ├── checkpoints/pt_lite_bs8_ep80_seed42.pt  # trained Point Transformer Lite
│   ├── bridge_segment/                 # training / inference code
│   ├── configs/                        # five-backbone comparison configs
│   ├── scripts/                        # dataset, training, timing, inference
│   └── README.md
├── dem_contour_tool/                   # Human-in-the-loop DEM inspection tool
│   ├── dem_contour_tool.html           # Interactive web application
│   ├── dem_contour_data.js             # Anonymised display grids (Sites A–C + 2 extra scenes; ~27 MB)
│   └── README.md
├── data/                               # Where to put the released DEMs (see README)
│   └── README.md
├── tests/
│   ├── test_algorithms.py              # Unit tests for all algorithms
│   └── test_published_method.py        # Tests for the published method (40 tests in total)
└── examples/
    ├── demo.ipynb                      # Interactive demo
    ├── reproduce_fig11.py              # Reported regions of Fig. 11 from the released DEMs
    └── reporting_parameter_sweep.py    # Table 18, Figs. 18 and 19
```

---

## Data and Reproducing the Paper

The anonymised full-resolution DEMs of Sites A–C (0.01 m GeoTIFF) are attached to the
[`dem-data-v1` release](https://github.com/xiezhengtao13-sys/Parking-area-DEM/releases/tag/dem-data-v1); see [`data/README.md`](data/README.md). Site D data are not publicly released at this time.

```bash
python examples/reproduce_fig11.py data               # reported regions of Fig. 11, Sites A–C
python examples/reporting_parameter_sweep.py data/site_A_dem.tif --out sweep.csv
```

`reproduce_fig11.py` reports, for the inclusive and selective settings:

| Site | Inclusive (6 mm, 0.40 m) | Selective (15 mm, 0 m) |
|------|--------------------------|------------------------|
| A | 16 regions, 20.14 m², 379 L | 10 regions, 8.14 m², 255 L |
| B | 28 regions, 468.32 m², 16 215 L | 17 regions, 332.56 m², 14 881 L |
| C | 8 regions, 134.45 m², 3 416 L | 9 regions, 88.63 m², 2 980 L |

`reporting_parameter_sweep.py` re-applies the reporting layer over a grid of h_min and
r_merge (Fig. 18), the five configurations of Table 18, and a rising depth threshold on the
inclusive result (Fig. 19). Area IoU is computed when an expert reference mask is supplied
with `--reference`; the reference masks are not part of the release.

---

## Paved-Surface Segmentation (Stage 3)

The `segmentation/` directory contains the trained Point Transformer Lite checkpoint used in the paper,
the training code, and the configurations of the five-backbone comparison (PT Lite bs8 and bs16,
PointNeXt Lite, EdgeConv, PointNet Wide; Tables 9 and 10). The segmenter separates paved parking surface
from the rest of the dense SfM cloud before the parking area is outlined at Gate 1. See
[`segmentation/README.md`](segmentation/README.md) for the checkpoint details, the expected data format
and the training and inference commands. The raw point clouds are not released; the anonymised DEMs of
the [`dem-data-v1` release](https://github.com/xiezhengtao13-sys/Parking-area-DEM/releases/tag/dem-data-v1) are sufficient to reproduce the ponding outputs.

---

## DEM Contour Tool — Human-in-the-Loop Reference

The `dem_contour_tool/` directory contains a self-contained interactive web application that
demonstrates the level-set selection used to delineate the expert reference in the paper. It is a
simplified demonstration version: it runs on resampled display grids and does not implement every
rule of the full-resolution reference workflow.

**To use:**

```bash
cd dem_contour_tool
python3 -m http.server 8765
# Open http://localhost:8765/dem_contour_tool.html
```

The tool loads anonymised display grids of Sites A–C and two additional scenes, resampled from
the 0.01 m DEMs to about 1,200 pixels on the long side (each pixel keeps the count of 0.01 m
cells it covers, so areas are reported in original cells). The analyst clicks a seed cell inside
a depression and sets a water level; the tool returns the 4-connected region below that level
and reports its area, volume and depth statistics.

**Features:**
- Interactive DEM display with 6-colour elevation palette
- Seed-and-level region selection (4-connected sub-level region)
- Three depth-severity standards: USA 13/25 mm, Japan 20/40 mm, PAVER/PCI
- Per-depression CSV export with area, volume, max depth, severity bands
- Works offline — all data is embedded in `dem_contour_data.js`

The sites are anonymised (original site identifiers replaced with generic labels; letters A–C
follow the paper). See `dem_contour_tool/README.md` for site statistics.

---

## Running Tests

```bash
cd Parking-area-DEM
pip install -e ".[dev]"
python -m pytest tests/ -v
```

---

## Citation

If you use this package in your research, please cite our paper in *Automation in Construction*:

> Xie, Z., Liu, Z., Liu, J., Xue, K., Gu, S., & Dang, J. (2027). Staged human-in-the-loop UAV–SfM pipeline for delineating ponding-prone subsidence depressions on parking-lot pavements. *Automation in Construction*, 193, 107353. https://doi.org/10.1016/j.autcon.2026.107353

```bibtex
@article{xie2027staged,
  title   = {Staged human-in-the-loop UAV--SfM pipeline for delineating
             ponding-prone subsidence depressions on parking-lot pavements},
  author  = {Xie, Zhengtao and Liu, Zhentao and Liu, Jiaming and
             Xue, Kai and Gu, Shan and Dang, Ji},
  journal = {Automation in Construction},
  volume  = {193},
  pages   = {107353},
  year    = {2027},
  issn    = {0926-5805},
  doi     = {10.1016/j.autcon.2026.107353},
  url     = {https://doi.org/10.1016/j.autcon.2026.107353}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## References

1. Barnes, R., Lehman, C. & Mulla, D. Priority-flood: an optimal depression-filling and watershed-labeling algorithm for digital elevation models. *Comput. Geosci.* **62**, 117–127 (2014).
2. Barnes, R. *RichDEM: Terrain Analysis Software* (2016).
3. Hampel, F. R. The influence curve and its role in robust estimation. *J. Am. Stat. Assoc.* **69**, 383–393 (1974).
4. Leys, C., Ley, C., Klein, O., Bernard, P. & Licata, L. Detecting outliers: do not use standard deviation around the mean, use absolute deviation around the median. *J. Exp. Soc. Psychol.* **49**, 764–766 (2013).
5. Ministry of Land, Infrastructure, Transport and Tourism, Road Bureau. *Pavement Inspection Guideline* (舗装点検要領). MLIT, Tokyo (2016).
6. Soille, P. *Morphological Image Analysis: Principles and Applications*. Springer (2004).
