# Parking-area-DEM — DEM Subsidence Detection Algorithms

[![Paper](https://img.shields.io/badge/Automation%20in%20Construction-Vol.%20193-red.svg)](https://doi.org/10.1016/j.autcon.2026.107353)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.autcon.2026.107353-orange.svg)](https://doi.org/10.1016/j.autcon.2026.107353)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Published Paper (Open Access):** Zhengtao Xie, Zhentao Liu, Jiaming Liu, Kai Xue, Shan Gu, and Ji Dang, *"Staged human-in-the-loop UAV–SfM pipeline for delineating ponding-prone subsidence depressions on parking-lot pavements"*, **Automation in Construction**, Vol. 193, Part 2, 107353 (January 2027).  
> **DOI:** [10.1016/j.autcon.2026.107353](https://doi.org/10.1016/j.autcon.2026.107353) | **ScienceDirect:** [Full Text](https://www.sciencedirect.com/science/article/pii/S0926580526005947)

**Label-free quantification of weak-texture pavement subsidence from UAV-photogrammetry-derived DEMs.**

This package implements a family of algorithms that convert a Digital Elevation Model (DEM) into **engineering-actionable maintenance numbers** — per-depression area, water volume, depth, and centroid — without requiring labelled training data for the quantification stage.

The core insight: subsidence on uniform pavement is a **geometry problem**, not an image problem. You cannot see a 3-cm-deep depression on uniformly-grey asphalt in a photograph, but you can extract it precisely from a 0.01 m DEM by asking: *if it rained, where would the water pond?*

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
- *How much* water? → volume in litres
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

# Priority-Flood water-filling
pf = PriorityFlood(cell_x=0.01, cell_y=0.01)
result = pf.run(dem, scenario="storm")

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
ref = pf.run(dem, valid, scenario="storm")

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
- **Optional**: rasterio ≥ 1.3 (for GeoTIFF loading), matplotlib ≥ 3.7 (for visualisation)

### From PyPI

```bash
pip install dem-subsidence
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
conda install numpy scipy rasterio -c conda-forge
pip install dem-subsidence
```

---

## Detailed Algorithm Description

### 1. Priority-Flood Water-Filling (proposed method)

For each grid cell (i, j), the potential ponding depth is:

$$h(i, j) = \max(z_{\text{fill}}(i,j) - z(i,j), 0)$$

where z_fill is the depression-filled DEM produced by the Priority-Flood algorithm (Barnes et al., 2014).

**Two reporting scenarios:**

| Scenario | Min depth | Merge radius | Purpose |
|----------|:---------:|:------------:|---------|
| `storm` | 3 mm | 0.40 m | Heavy-rain ponding, matches manual interpretation |
| `light` | 15 mm | 0 m | Recession/sensitivity, isolates deeper persistent basins |

**Post-processing:**
1. Edge-drain correction: remove depressions touching the DEM boundary (water would drain off).
2. 8-neighbour connected-component labelling.
3. Per-zone statistics: area (m²), volume (L), max/mean depth (m), centroid.
4. Volume-ranked zone IDs.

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

Following Japanese pavement inspection guidelines (MLIT, 2016):

| Band | Range | Label |
|------|-------|-------|
| Shallow | 0–20 mm | Green |
| Moderate | 20–40 mm | Yellow |
| Severe | ≥ 40 mm | Red |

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
├── dem_contour_tool/                   # Human-in-the-loop DEM inspection tool
│   ├── dem_contour_tool.html           # Interactive web application
│   ├── dem_contour_data.js             # Anonymised DEM data (6 sites, ~33 MB)
│   └── README.md
├── data/                               # DEM source files (text grids)
│   └── README.md
├── tests/
│   └── test_algorithms.py              # Unit tests (17)
└── examples/
    └── demo.ipynb                      # Interactive demo
```

---

## DEM Contour Tool — Human-in-the-Loop Reference

The `dem_contour_tool/` directory contains a self-contained interactive web application
for manual DEM inspection and depression delineation. It was used to produce the
human-in-the-loop (HITL) reference masks against which all algorithms are benchmarked.

**To use:**

```bash
cd dem_contour_tool
python3 -m http.server 8765
# Open http://localhost:8765/dem_contour_tool.html
```

The tool loads six anonymised DEM sites (site_a through site_f) with real
UAV-photogrammetry-derived elevation data at 0.01 m resolution. The analyst
visually identifies closed depressions on a colour-mapped DEM, draws contours,
and exports per-depression area, volume, and depth statistics.

**Features:**
- Interactive DEM display with 6-colour elevation palette
- Contour drawing and editing tools
- Three depth-severity standards: USA 13/25 mm, Japan 20/40 mm, PAVER/PCI
- Per-depression CSV export with area, volume, max depth, severity bands
- Works offline — all data is embedded in `dem_contour_data.js`

The six DEM sites are anonymised (original site identifiers replaced with
site_a–site_f). See `dem_contour_tool/README.md` for site statistics.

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
