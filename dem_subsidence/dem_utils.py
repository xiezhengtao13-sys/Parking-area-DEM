"""
DEM Loading and Preprocessing Utilities
========================================

Functions for loading DEM data from common formats and constructing
DEM arrays for algorithm input.

Supported input formats
-----------------------
* **GeoTIFF** — via ``rasterio``. Reads the first band as a 2D elevation
  array, extracts resolution from the geotransform.
* **NumPy array** — direct construction from a 2D array with user-specified
  cell size.
* **CSV / text grid** — XYZ or grid-formatted text (see
  ``load_dem_from_text``).

Example
-------
>>> import numpy as np
>>> from dem_subsidence import load_dem_from_array
>>> dem, valid, meta = load_dem_from_array(
...     np.random.randn(100, 100) * 0.1 + 50.0,
...     cell_x=0.01, cell_y=0.01,
... )
>>> print(f"DEM shape: {dem.shape}, cell: {meta['cell_x']} m")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np


def load_dem_from_geotiff(
    path: Union[str, Path],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load a DEM from a GeoTIFF file.

    Parameters
    ----------
    path : str or Path
        Path to the GeoTIFF file.

    Returns
    -------
    dem : np.ndarray
        2D elevation array (float32, metres). No-data values are NaN.
    valid_mask : np.ndarray
        Boolean mask of cells with valid elevation data.
    meta : dict
        Metadata: ``cell_x``, ``cell_y``, ``width``, ``height``,
        ``crs``, ``transform``.
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError(
            "rasterio is required for GeoTIFF support. "
            "Install it with: pip install rasterio"
        )

    with rasterio.open(str(path)) as src:
        dem = src.read(1).astype(np.float32)
        valid_mask = np.isfinite(dem)
        if src.nodata is not None and np.isfinite(src.nodata):
            valid_mask &= dem != np.float32(src.nodata)
        dem[~valid_mask] = np.nan
        xres, yres = src.res
        meta = {
            "cell_x": abs(float(xres)),
            "cell_y": abs(float(yres)),
            "width": src.width,
            "height": src.height,
            "crs": str(src.crs),
            "transform": src.transform,
        }
    return dem, valid_mask, meta


def load_dem_from_array(
    data: np.ndarray,
    cell_x: float = 0.01,
    cell_y: float = 0.01,
    nodata: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct a DEM from a 2D numpy array.

    Parameters
    ----------
    data : np.ndarray
        2D elevation array.
    cell_x : float
        Cell size in x-direction (metres).
    cell_y : float
        Cell size in y-direction (metres).
    nodata : float, optional
        No-data value. Cells equal to this are masked as invalid.

    Returns
    -------
    dem : np.ndarray
        Copy of data as float32, with nodata cells set to NaN.
    valid_mask : np.ndarray
        Boolean mask of valid cells.
    meta : dict
        Metadata: ``cell_x``, ``cell_y``, ``width``, ``height``.
    """
    dem = data.astype(np.float32, copy=True)
    valid_mask = np.isfinite(dem)
    if nodata is not None:
        valid_mask &= dem != nodata
    dem[~valid_mask] = np.nan
    meta = {
        "cell_x": cell_x,
        "cell_y": cell_y,
        "width": data.shape[1],
        "height": data.shape[0],
    }
    return dem, valid_mask, meta


def downsample_block_mean(dem: np.ndarray, factor: int) -> np.ndarray:
    """Block-average a DEM by ``factor`` x ``factor``.

    Each output cell is the mean of the valid (finite) cells of its block; a block
    without any valid cell is NaN. Trailing rows and columns that do not fill a whole
    block are dropped. With a 0.01 m input and ``factor=2`` this gives a 0.02 m grid.
    """
    f = int(factor)
    if f <= 1:
        return np.asarray(dem, dtype=np.float32).copy()
    dem = np.asarray(dem, dtype=np.float32)
    rows, cols = (dem.shape[0] // f) * f, (dem.shape[1] // f) * f
    blk = dem[:rows, :cols].reshape(rows // f, f, cols // f, f)
    valid = np.isfinite(blk)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blk, 0.0).sum(axis=(1, 3), dtype=np.float32)
    out = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0)
    return out


def load_dem_from_text(
    path: Union[str, Path],
    cell_x: float = 0.01,
    cell_y: float = 0.01,
    nodata: float = -9999.0,
    delimiter: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load a DEM from a whitespace-delimited text grid file.

    Each line is one row of the DEM grid. All rows must have the same
    number of columns.

    Parameters
    ----------
    path : str or Path
        Path to the text file.
    cell_x : float
        Cell size in x-direction (metres).
    cell_y : float
        Cell size in y-direction (metres).
    nodata : float
        No-data value.
    delimiter : str, optional
        Column delimiter. If None, splits on whitespace.

    Returns
    -------
    dem : np.ndarray, valid_mask : np.ndarray, meta : dict
    """
    data = np.loadtxt(str(path), delimiter=delimiter, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(
            f"Expected 2D grid data, got shape {data.shape}. "
            f"Ensure the file contains a regular grid."
        )
    return load_dem_from_array(data, cell_x=cell_x, cell_y=cell_y, nodata=nodata)


def sample_dem(
    rows: int = 300,
    cols: int = 400,
    cell_x: float = 0.05,
    cell_y: float = 0.05,
    *,
    noise_scale: float = 0.003,
    depression_depth: float = 0.06,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate a synthetic DEM with realistic pavement depressions.

    Useful for testing and demonstration when real data is not available.

    The generated DEM includes:
    * A gently sloping planar surface (1-2% cross-slope)
    * Random micro-texture (Gaussian noise)
    * Several synthetic depressions of varying size and depth
    * A no-data margin simulating survey boundary

    Parameters
    ----------
    rows : int
        Number of rows.
    cols : int
        Number of columns.
    cell_x : float
        Cell size in x-direction (m).
    cell_y : float
        Cell size in y-direction (m).
    noise_scale : float
        Std of surface micro-texture (m). Default 3 mm.
    depression_depth : float
        Typical depression depth (m). Default 50 mm.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    dem : np.ndarray, valid_mask : np.ndarray, meta : dict
    """
    rng = np.random.default_rng(random_seed)

    y_m = np.arange(rows) * cell_y
    x_m = np.arange(cols) * cell_x
    xx, yy = np.meshgrid(x_m, y_m)

    # Base surface: gently sloping plane (~0.5% cross-slope + ~1% longitudinal).
    # Real parking lots are approximately planar with slight crowning.
    cross_slope = 0.005  # 0.5% cross-fall
    long_slope = 0.01    # 1% longitudinal fall
    # Normalise pixel coordinates to [0, 1]
    xn = xx / max(cols - 1, 1)
    yn = yy / max(rows - 1, 1)
    # Planar surface: highest at (y=0, x=centre), lowest at (y=max, x=edges)
    base = -cross_slope * (xn - 0.5) ** 2 * cols * cell_x * 0  # no crown — flat cross
    plane = -long_slope * yn * rows * cell_y - cross_slope * np.abs(xn - 0.5) * cols * cell_x
    base = plane  # simple sloping plane

    # Micro-texture
    texture = rng.normal(0, noise_scale, (rows, cols))

    # Synthetic depressions: bowl-shaped low spots placed well inside the valid area
    # so they are hydrologically isolated from the edges.
    depressions = np.zeros_like(base)
    dep_spots = [
        (int(rows * 0.35), int(cols * 0.25), int(rows * 0.05), int(cols * 0.06), depression_depth),
        (int(rows * 0.50), int(cols * 0.55), int(rows * 0.04), int(cols * 0.07), depression_depth * 0.7),
        (int(rows * 0.30), int(cols * 0.72), int(rows * 0.08), int(cols * 0.04), depression_depth * 1.2),
        (int(rows * 0.65), int(cols * 0.40), int(rows * 0.03), int(cols * 0.04), depression_depth * 0.6),
        (int(rows * 0.72), int(cols * 0.78), int(rows * 0.06), int(cols * 0.07), depression_depth * 0.8),
    ]
    for cr, cc, hr, hc, depth in dep_spots:
        rr = np.arange(rows)[:, None] - cr
        rc = np.arange(cols)[None, :] - cc
        gauss = depth * np.exp(
            -0.5 * ((rr / hr) ** 2 + (rc / hc) ** 2)
        )
        depressions += gauss

    dem = base + texture - depressions

    # No-data margins (irregular boundary)
    valid = np.ones((rows, cols), dtype=bool)
    margin = int(min(rows, cols) * 0.03)
    valid[:margin, :] = False
    valid[-margin:, :] = False
    valid[:, :margin] = False
    valid[:, -margin:] = False
    # Add some irregularity to corners
    for _ in range(20):
        cr = rng.integers(0, rows)
        cc = rng.integers(0, min(cols // 4, 30))
        valid[max(0, cr - 3): min(rows, cr + 3), cc: min(cols, cc + 5)] = False

    dem = dem.astype(np.float32)
    dem[~valid] = np.nan

    meta = {
        "cell_x": cell_x,
        "cell_y": cell_y,
        "width": cols,
        "height": rows,
    }
    return dem, valid, meta
