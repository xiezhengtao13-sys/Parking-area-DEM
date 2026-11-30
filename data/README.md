# DEM Data

The full-resolution anonymised DEMs of Sites A–C (0.01 m grid, float32 GeoTIFF, NaN =
NoData, elevations in metres relative to an arbitrary datum) are attached to the
[`dem-data-v1` release](https://github.com/xiezhengtao13-sys/Parking-area-DEM/releases/tag/dem-data-v1), not stored in the repository:

| File | Site | Rows × cols | Valid cells |
|------|------|-------------|------------:|
| `site_A_dem.tif` | A | 4 701 × 5 900 | 11 093 967 |
| `site_B_dem.tif` | B | 12 061 × 8 574 | 34 748 091 |
| `site_C_dem.tif` | C | 4 507 × 3 108 | 7 049 094 |

Download them into this folder and run

```bash
python examples/reproduce_fig11.py data
```

to reproduce the reported regions of Fig. 11. Site D data are not publicly released at this time.
SHA-256 checksums are listed in the release notes.

To load a DEM in Python:

```python
from dem_subsidence import load_dem_from_geotiff

dem, valid_mask, meta = load_dem_from_geotiff("data/site_A_dem.tif")
```

Your own DEMs can also be text grids (whitespace-delimited rows of elevations in metres):

```python
from dem_subsidence import load_dem_from_text

dem, valid_mask, meta = load_dem_from_text("data/your_site.txt", cell_x=0.01, cell_y=0.01,
                                           nodata=-9999.0)
```
