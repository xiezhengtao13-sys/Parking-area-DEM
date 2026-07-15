"""
Local Quadratic Surface-Fit Residual Detector
==============================================

Conventional local surface-modelling baseline that fits a quadratic surface
to the DEM and flags positive residuals (fitted-minus-observed) as
depressions.

Mathematical basis
------------------
For each valid cell (i, j), a quadratic surface is fitted in a local
window:

    z_fit(x, y) = a·x² + b·y² + c·xy + d·x + e·y + f

The residual (fitted minus observed) measures how much lower a cell is
compared to the local surface model:

    R(i,j) = max(z_fit(i,j) - z(i,j), 0)

Cells with R ≥ threshold are flagged as depressions. This approach is
commonly used for road-surface defect detection because a well-constructed
pavement surface is locally quadratic (crown + cross-slope).

The fitting uses a least-squares solution over a circular neighbourhood,
with a minimum valid-cell coverage requirement to avoid detecting
depressions caused by sparse data rather than true geometry.

References
----------
* Guralnick, S. A., Suen, E. S. & Smith, C. C. Automating inspection
  of highway pavement surfaces. *J. Transp. Eng.* 119(1), 1–12 (1993).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal


@dataclass
class QuadraticFitResult:
    """Output of the local quadratic surface-fit detector.

    Attributes
    ----------
    mask : np.ndarray
        Boolean mask of detected depressions.
    depth : np.ndarray
        Residual depth field (m), zero outside detected regions.
    background : np.ndarray
        Fitted quadratic surface.
    fit_radius_px : int
        Fitting window radius in pixels.
    """

    mask: np.ndarray
    depth: np.ndarray
    background: np.ndarray
    fit_radius_px: int


def _disk(radius_px: int) -> np.ndarray:
    """Create a boolean disk structuring element."""
    radius_px = max(1, int(radius_px))
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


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


def _fill_invalid_nearest(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid cells using nearest-valid-neighbour interpolation."""
    if valid.all():
        return dem.copy()
    indices = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    return dem[tuple(indices)].astype(np.float32, copy=False)


def _quadratic_fit_kernel(
    fit_radius_px: int, pixel_x_m: float, pixel_y_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build the least-squares quadratic-fit convolution kernel.

    Returns (kernel_weights, footprint) where the weights extract the
    constant term f of the quadratic fit z = a·x² + b·y² + c·xy + d·x + e·y + f.
    """
    y, x = np.mgrid[
        -fit_radius_px : fit_radius_px + 1,
        -fit_radius_px : fit_radius_px + 1,
    ]
    footprint = (x * x + y * y) <= fit_radius_px * fit_radius_px
    x_m = x[footprint].astype(np.float64) * pixel_x_m
    y_m = y[footprint].astype(np.float64) * pixel_y_m
    design = np.column_stack(
        [
            np.ones_like(x_m),
            x_m,
            y_m,
            x_m * x_m,
            x_m * y_m,
            y_m * y_m,
        ]
    )
    # First row of pseudo-inverse extracts the constant term
    weights = np.linalg.pinv(design)[0]
    kernel = np.zeros_like(x, dtype=np.float64)
    kernel[footprint] = weights
    return kernel, footprint.astype(np.float64)


class QuadraticFit:
    """Local quadratic surface-fit residual detector.

    Parameters
    ----------
    fit_radius_m : float
        Fitting window radius in metres. Default 1.0.
    threshold_mm : float
        Minimum residual depth to flag (mm). Default 20.
    min_coverage : float
        Minimum fraction of valid cells required in the fitting window.
        Default 0.60.
    cell_x : float
        DEM cell size in x-direction (m). Default 0.01.
    cell_y : float
        DEM cell size in y-direction (m). Default 0.01.
    min_area_m2 : float
        Minimum reported region area. Default 0.10.
    edge_buffer_m : float
        Edge buffer distance in m. Default 1.5.
    """

    def __init__(
        self,
        fit_radius_m: float = 1.0,
        threshold_mm: float = 20.0,
        min_coverage: float = 0.60,
        cell_x: float = 0.01,
        cell_y: float = 0.01,
        min_area_m2: float = 0.10,
        edge_buffer_m: float = 1.5,
    ):
        self.fit_radius_m = fit_radius_m
        self.threshold_m = threshold_mm / 1000.0
        self.min_coverage = min_coverage
        self.cell_x = cell_x
        self.cell_y = cell_y
        self.cell_m = (cell_x + cell_y) / 2.0
        self.cell_area = abs(cell_x * cell_y)
        self.min_area_m2 = min_area_m2
        self.edge_buffer_m = edge_buffer_m

    def run(
        self,
        dem: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> QuadraticFitResult:
        """Detect depressions via local quadratic surface-fitting residuals.

        Parameters
        ----------
        dem : np.ndarray
            2D elevation array (metres). NaN = no-data.
        valid_mask : np.ndarray, optional
            Boolean mask of valid cells.

        Returns
        -------
        QuadraticFitResult
        """
        if valid_mask is None:
            valid_mask = np.isfinite(dem)

        fit_radius_px = _radius_px(self.fit_radius_m, self.cell_m)
        dem_fill = _fill_invalid_nearest(dem, valid_mask)

        # Build quadratic-fit convolution kernel
        kernel, footprint = _quadratic_fit_kernel(
            fit_radius_px, self.cell_x, self.cell_y
        )

        # Convolve to get fitted surface at each cell
        background = signal.fftconvolve(
            dem_fill.astype(np.float64),
            kernel[::-1, ::-1],
            mode="same",
        )

        # Coverage check: fraction of valid cells in each fitting window
        coverage = signal.fftconvolve(
            valid_mask.astype(np.float32),
            footprint[::-1, ::-1],
            mode="same",
        )
        coverage = coverage / max(float(footprint.sum()), 1.0)

        # Residual = fitted - observed (positive = depression)
        bth = background - dem_fill
        bth[~valid_mask] = 0.0
        depth = np.maximum(bth, 0.0).astype(np.float32)

        # Threshold with coverage requirement
        mask = (
            (depth >= self.threshold_m)
            & valid_mask
            & (coverage >= self.min_coverage)
        )

        # Morphological cleanup
        mask = ndimage.binary_closing(mask, structure=_disk(1))

        # Edge buffer
        if self.edge_buffer_m > 0:
            edge_buf = _edge_buffer_mask(
                valid_mask, self.cell_m, buffer_m=self.edge_buffer_m
            )
            mask[edge_buf] = False

        # Minimum-area filter
        labels, count = ndimage.label(
            mask, structure=np.ones((3, 3), dtype=np.uint8)
        )
        weights = np.ones_like(dem, dtype=np.float64) * self.cell_area
        weights[~valid_mask] = 0.0
        for lid in range(1, count + 1):
            region = labels == lid
            if float(weights[region].sum()) < self.min_area_m2:
                mask[region] = False

        depth[~mask] = 0.0

        return QuadraticFitResult(
            mask=mask,
            depth=depth,
            background=background.astype(np.float32),
            fit_radius_px=fit_radius_px,
        )
