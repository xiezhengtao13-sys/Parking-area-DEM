"""
Local Hampel-MAD Residual Detector
===================================

Robust local statistical anomaly baseline for DEM depression detection.

Mathematical basis
------------------
For each cell (i, j), a local background surface B is computed using a
rolling-median filter over a spatial window. The residual field is:

    R(i,j) = z(i,j) - B(i,j)

A cell is flagged as anomalously low when its residual falls below a
robust Hampel-style threshold:

    R(i,j) < median(R) - k · 1.4826 · MAD(R)

where MAD(R) = median(|R - median(R)|) is the median absolute deviation
and 1.4826 is the consistency factor for Gaussian data (Hampel, 1974;
Leys et al., 2013).

This is a local anomaly detector: it finds cells that are low relative
to their immediate neighbourhood. It does not model drainage connectivity
or water volume.

References
----------
* Hampel, F. R. The influence curve and its role in robust estimation.
  *J. Am. Stat. Assoc.* 69, 383–393 (1974).
* Leys, C., Ley, C., Klein, O., Bernard, P. & Licata, L. Detecting
  outliers: do not use standard deviation around the mean, use absolute
  deviation around the median. *J. Exp. Soc. Psychol.* 49, 764–766 (2013).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class HampelMADResult:
    """Output of the local Hampel-MAD detector.

    Attributes
    ----------
    mask : np.ndarray
        Boolean mask of detected depression cells.
    depth : np.ndarray
        Residual depth field (m).
    background : np.ndarray
        Local median background surface.
    residual : np.ndarray
        Full residual field R = z - B.
    threshold : float
        Detection threshold value (m).
    mad : float
        MAD of the residual field (m).
    window_px : int
        Window size in pixels.
    """

    mask: np.ndarray
    depth: np.ndarray
    background: np.ndarray
    residual: np.ndarray
    threshold: float
    mad: float
    window_px: int


def _disk(radius_px: int) -> np.ndarray:
    """Create a boolean disk structuring element."""
    radius_px = max(1, int(radius_px))
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


def _odd_window_px(size_m: float, cell_m: float) -> int:
    """Determine odd window size in pixels from physical size."""
    px = max(3, int(round(size_m / max(cell_m, 1e-9))))
    return px + 1 if px % 2 == 0 else px


def _radius_px(radius_m: float, cell_m: float) -> int:
    """Convert physical radius to pixel radius."""
    return max(1, int(round(radius_m / max(cell_m, 1e-9))))


def _edge_buffer_mask(
    valid: np.ndarray, cell_m: float, *, buffer_m: float = 1.5
) -> np.ndarray:
    """Identify a buffer zone along the valid-footprint boundary."""
    buf_px = _radius_px(buffer_m, cell_m)
    eroded = ndimage.binary_erosion(valid, structure=_disk(buf_px))
    return valid & ~eroded


def _fill_invalid_median(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid cells with global median elevation."""
    filled = dem.copy()
    filled[~valid] = float(np.nanmedian(dem[valid]))
    return filled


class HampelMAD:
    """Local Hampel-MAD residual detector for DEM depressions.

    Parameters
    ----------
    window_m : float
        Rolling-median window size in metres. Default 1.0.
    k : float
        MAD multiplier for threshold. Default 3.0.
    cell_x : float
        DEM cell size in x-direction (m). Default 0.01.
    cell_y : float
        DEM cell size in y-direction (m). Default 0.01.
    min_area_m2 : float
        Minimum reported region area. Default 0.10.
    min_depth_mm : float
        Minimum depth threshold in mm. Default 10.
    edge_buffer_m : float
        Edge buffer distance in m. Default 1.5.
    """

    def __init__(
        self,
        window_m: float = 1.0,
        k: float = 3.0,
        cell_x: float = 0.01,
        cell_y: float = 0.01,
        min_area_m2: float = 0.10,
        min_depth_mm: float = 10.0,
        edge_buffer_m: float = 1.5,
    ):
        self.window_m = window_m
        self.k = k
        self.cell_x = cell_x
        self.cell_y = cell_y
        self.cell_m = (cell_x + cell_y) / 2.0
        self.cell_area = abs(cell_x * cell_y)
        self.min_area_m2 = min_area_m2
        self.min_depth_m = min_depth_mm / 1000.0
        self.edge_buffer_m = edge_buffer_m

    def run(
        self,
        dem: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> HampelMADResult:
        """Detect depressions via local Hampel-MAD residual thresholding.

        Parameters
        ----------
        dem : np.ndarray
            2D elevation array (metres). NaN = no-data.
        valid_mask : np.ndarray, optional
            Boolean mask of valid cells.

        Returns
        -------
        HampelMADResult
        """
        if valid_mask is None:
            valid_mask = np.isfinite(dem)

        # Fill invalid cells for convolution
        dem_fill = _fill_invalid_median(dem, valid_mask)

        # Rolling-median background
        win_px = _odd_window_px(self.window_m, self.cell_m)
        background = ndimage.median_filter(dem_fill, size=win_px, mode="reflect")

        # Residual field
        residual = dem_fill - background
        residual[~valid_mask] = np.nan

        # Robust threshold
        r = residual[np.isfinite(residual)]
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med)) + 1e-12)
        threshold = med - self.k * 1.4826 * mad

        # Depth = how far below background
        depth = np.maximum(background - dem_fill, 0.0).astype(np.float32)

        # Initial mask
        mask = (residual < threshold) & valid_mask

        # Filter small/shallow components
        labels, count = ndimage.label(
            mask, structure=np.ones((3, 3), dtype=np.uint8)
        )
        weights = np.ones_like(dem, dtype=np.float64) * self.cell_area
        weights[~valid_mask] = 0.0
        for lid in range(1, count + 1):
            region = labels == lid
            if float(weights[region].sum()) < 0.01:
                mask[region] = False
                continue
            if float(depth[region].max()) < self.min_depth_m:
                mask[region] = False

        # Morphological cleanup
        se = _disk(2)
        mask = ndimage.binary_closing(mask, structure=se)
        mask = ndimage.binary_opening(mask, structure=se)

        # Edge buffer
        if self.edge_buffer_m > 0:
            edge_buf = _edge_buffer_mask(
                valid_mask, self.cell_m, buffer_m=self.edge_buffer_m
            )
            mask[edge_buf] = False

        # Final small-region and small-shallow filtering
        labels2, count2 = ndimage.label(
            mask, structure=np.ones((3, 3), dtype=np.uint8)
        )
        for lid in range(1, count2 + 1):
            region = labels2 == lid
            area = float(weights[region].sum())
            if area < self.min_area_m2:
                mask[region] = False
                continue
            d_max = float(depth[region].max())
            if d_max < self.min_depth_m:
                mask[region] = False
                continue
            # Remove isolated tiny shallow specks
            rr, cc = np.nonzero(region)
            if len(rr) >= 2:
                xy = np.column_stack(
                    ((cc + 0.5) * self.cell_x, (rr + 0.5) * self.cell_y)
                )
                cov = np.cov(xy, rowvar=False)
                if cov.ndim == 2 and cov.shape == (2, 2):
                    vals = np.linalg.eigvalsh(cov)
                    vals = np.maximum(vals, 0.0)
                    major = 4.0 * math.sqrt(vals[-1])
                    minor = 4.0 * math.sqrt(vals[0])
                    if major < 0.5 and minor < 0.5 and d_max < 0.030:
                        mask[region] = False

        depth[~mask] = 0.0

        return HampelMADResult(
            mask=mask,
            depth=depth,
            background=background,
            residual=residual,
            threshold=float(threshold),
            mad=float(mad),
            window_px=win_px,
        )
