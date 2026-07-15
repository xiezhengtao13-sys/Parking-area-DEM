"""
Black Top-Hat Morphological Depression Detector
================================================

Classical morphological baseline that extracts locally depressed features
from a DEM using a grey-scale closing operation.

Mathematical basis
------------------
A black top-hat (BTH) transform extracts features darker than their local
morphological background:

    D_top-hat(i,j) = closing(z; se) - z

where ``closing`` is a grey-scale morphological closing (dilation followed
by erosion) and ``se`` is a disk-shaped structuring element of radius r.

The BTH response at each cell is the depth of that cell below the local
maximum envelope defined by the closing. Cells with BTH response ≥ threshold
are flagged as depressions.

This is a scale-controlled feature extractor: radius r determines the size
of features that are considered "local". A larger r extracts broader
depressions but may miss small features.

References
----------
* Soille, P. *Morphological Image Analysis: Principles and Applications*.
  Springer (2004).
* Gonzalez, R. C. & Woods, R. E. *Digital Image Processing*. Pearson (2018).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class BlackTopHatResult:
    """Output of the black top-hat morphological detector.

    Attributes
    ----------
    mask : np.ndarray
        Boolean mask of detected depressions.
    depth : np.ndarray
        Top-hat depth field (m), zero outside detected regions.
    background : np.ndarray
        Morphologically closed (local envelope) surface.
    radius_px : int
        Structuring element radius in pixels.
    """

    mask: np.ndarray
    depth: np.ndarray
    background: np.ndarray
    radius_px: int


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


class BlackTopHat:
    """Black top-hat morphological depression detector.

    Parameters
    ----------
    radius_m : float
        Structuring element radius in metres. Default 1.0.
    threshold_mm : float
        Minimum top-hat depth to flag a cell (mm). Default 20.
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
        radius_m: float = 1.0,
        threshold_mm: float = 20.0,
        cell_x: float = 0.01,
        cell_y: float = 0.01,
        min_area_m2: float = 0.10,
        edge_buffer_m: float = 1.5,
    ):
        self.radius_m = radius_m
        self.threshold_m = threshold_mm / 1000.0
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
    ) -> BlackTopHatResult:
        """Detect depressions via black top-hat morphological transform.

        Parameters
        ----------
        dem : np.ndarray
            2D elevation array (metres). NaN = no-data.
        valid_mask : np.ndarray, optional
            Boolean mask of valid cells.

        Returns
        -------
        BlackTopHatResult
        """
        if valid_mask is None:
            valid_mask = np.isfinite(dem)

        rp = _radius_px(self.radius_m, self.cell_m)
        dem_fill = _fill_invalid_nearest(dem, valid_mask)

        # Grey-scale closing: dilate then erode
        se = _disk(rp)
        closed = ndimage.grey_closing(dem_fill, footprint=se, mode="nearest")

        # Black top-hat: closed - original
        bth = closed - dem_fill
        bth[~valid_mask] = 0.0
        depth = np.maximum(bth, 0.0).astype(np.float32)

        # Threshold
        mask = (depth >= self.threshold_m) & valid_mask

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

        return BlackTopHatResult(
            mask=mask,
            depth=depth,
            background=closed,
            radius_px=rp,
        )
