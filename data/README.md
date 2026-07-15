# DEM Data

This directory is the expected location for DEM source text-grid files.

The `dem_contour_data.js` file in `../dem_contour_tool/` already contains
all six anonymised DEMs as embedded base64-encoded arrays and does **not**
require these text files at runtime.

If you have your own DEM text grid files, place them here. The format is
whitespace-delimited rows of elevation values (metres), one row per line,
with all rows having the same number of columns.

To load a DEM text grid from Python:

```python
from dem_subsidence import load_dem_from_text

dem, valid_mask, meta = load_dem_from_text(
    "data/your_site.txt",
    cell_x=0.01, cell_y=0.01,
    nodata=-9999.0,
)
```
