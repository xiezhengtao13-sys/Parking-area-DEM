"""
Priority-Flood Water-Filling Quantifier
========================================

Converts a Digital Elevation Model (DEM) into per-depression engineering
quantities by simulating standing-water ponding.

Mathematical basis
------------------
For each grid cell (i, j), the potential standing-water depth is:

    h(i,j) = max(z_fill(i,j) - z(i,j), 0)

where ``z`` is the original DEM and ``z_fill`` is its Priority-Flood-filled
counterpart (Barnes et al., 2014).

The Priority-Flood algorithm works by:
1. Pushing all DEM edge cells into a priority queue (lowest elevation first).
2. Iteratively popping the lowest cell and processing its neighbours.
3. Assigning each cell the maximum of its original elevation and the minimum
   spill elevation of its already-processed neighbours.

This effectively simulates where water would pond if the surface were
impermeable and drainage occurred only at the DEM boundaries.

Two reporting regimes are provided:
* **Storm** — low threshold (≥3 mm), nearby ponds merged (0.4 m) for
  heavy-rain conditions.
* **Light** — higher threshold (≥15 mm), no merging for identifying
  persistent deeper basins.

References
----------
* Barnes, R., Lehman, C. & Mulla, D. Priority-flood: an optimal
  depression-filling and watershed-labeling algorithm for digital
  elevation models. *Comput. Geosci.* 62, 117–127 (2014).
* Barnes, R. *RichDEM: Terrain Analysis Software* (2016).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage


@dataclass
class DepressionZone:
    """Statistics for a single detected depression zone.

    Attributes
    ----------
    zone_id : int
        1-indexed volume-ranked zone identifier.
    area_m2 : float
        Ponded area in square metres.
    volume_l : float
        Ponded water volume in litres.
    max_depth_m : float
        Maximum water depth in metres.
    mean_depth_m : float
        Mean water depth over the zone footprint in metres.
    centroid_row : float
        Row coordinate of the area-weighted centroid.
    centroid_col : float
        Column coordinate of the area-weighted centroid.
    """

    zone_id: int
    area_m2: float
    volume_l: float
    max_depth_m: float
    mean_depth_m: float
    centroid_row: float
    centroid_col: float


@dataclass
class PriorityFloodResult:
    """Complete output of the Priority-Flood water-filling analysis.

    Attributes
    ----------
    depth : np.ndarray
        2D water-depth field (m). Same shape as input DEM.
    mask : np.ndarray
        Boolean mask of ponded cells.
    zones : list of DepressionZone
        Per-depression statistics sorted by volume (largest first).
    total_area_m2 : float
        Total ponded area across all zones.
    total_volume_l : float
        Total ponded volume across all zones.
    n_zones : int
        Number of detected depression zones.
    scenario : str
        Reporting regime used (``'storm'`` or ``'light'``).
    """

    depth: np.ndarray
    mask: np.ndarray
    zones: list[DepressionZone]
    total_area_m2: float
    total_volume_l: float
    n_zones: int
    scenario: str


def _disk(radius_px: int) -> np.ndarray:
    """Create a boolean disk structuring element."""
    radius_px = max(1, int(radius_px))
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


def _grow_mask(mask: np.ndarray, width_px: int) -> np.ndarray:
    """Dilate a boolean mask by `width_px` using 8-neighbour dilation."""
    grown = mask.astype(bool, copy=True)
    for _ in range(max(0, int(width_px))):
        padded = np.pad(grown, 1, mode="constant", constant_values=False)
        grown = (
            padded[1:-1, 1:-1]
            | padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return grown


def _fill_invalid_cells(
    dem: np.ndarray, valid: np.ndarray, method: str = "nearest"
) -> np.ndarray:
    """Fill invalid (NaN) DEM cells.

    Parameters
    ----------
    method : str
        ``'nearest'`` — use nearest-valid-neighbour interpolation.
        ``'median'`` — fill with global median of valid cells.
    """
    if valid.all():
        return dem.copy()
    if method == "median":
        filled = dem.copy()
        filled[~valid] = float(np.nanmedian(dem[valid]))
        return filled
    # nearest-neighbour interpolation via distance transform
    indices = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = dem[tuple(indices)]
    return filled.astype(np.float32, copy=False)


def _priority_flood_fill(dem: np.ndarray, cell_x: float, cell_y: float) -> np.ndarray:
    """Simple Priority-Flood depression filling.

    Pushes boundary cells into a min-heap and propagates inward, assigning
    each cell the maximum of its original elevation and the minimum spill
    elevation from its processed neighbours.

    Parameters
    ----------
    dem : np.ndarray
        2D DEM array. NaN cells are treated as no-data.
    cell_x : float
        Cell size in x-direction (m).
    cell_y : float
        Cell size in y-direction (m).

    Returns
    -------
    np.ndarray
        Filled DEM with same shape and dtype as input.
    """
    import heapq

    rows, cols = dem.shape
    valid = np.isfinite(dem)
    filled = dem.copy().astype(np.float64)
    closed = np.zeros((rows, cols), dtype=bool)
    heap: list[tuple[float, int, int]] = []

    # Seed boundary cells
    for r in range(rows):
        for c in [0, cols - 1]:
            if valid[r, c]:
                closed[r, c] = True
                heapq.heappush(heap, (float(filled[r, c]), r, c))
    for c in range(cols):
        for r in [0, rows - 1]:
            if valid[r, c] and not closed[r, c]:
                closed[r, c] = True
                heapq.heappush(heap, (float(filled[r, c]), r, c))

    # 8-neighbour directions
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    while heap:
        spill, r, c = heapq.heappop(heap)
        for dr, dc in neighbours:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not closed[nr, nc]:
                if valid[nr, nc]:
                    if filled[nr, nc] < spill:
                        filled[nr, nc] = spill
                closed[nr, nc] = True
                heapq.heappush(heap, (float(filled[nr, nc]), nr, nc))

    return filled.astype(dem.dtype)


class PriorityFlood:
    """Priority-Flood depression-filling subsidence quantifier.

    Converts a DEM into per-depression engineering quantities (area, volume,
    depth) by simulating static water ponding.

    Parameters
    ----------
    cell_x : float
        DEM cell size in x-direction (metres).
    cell_y : float
        DEM cell size in y-direction (metres).

    Notes
    -----
    Two common reporting regimes (set via `scenario` in :meth:`run`):

    ========== ============= ============ =============== ======================
    Scenario   min_depth_mm  merge_radius_m   min_area_m2   edge_buffer_m
    ========== ============= ============ =============== ======================
    ``storm``  3             0.40           0.10            1.5
    ``light``  15            0.0            0.10            1.5
    ========== ============= ============ =============== ======================
    """

    PRESET_SCENARIOS = {
        "storm": {
            "min_depth_mm": 3,
            "merge_radius_m": 0.40,
            "min_area_m2": 0.10,
            "edge_buffer_m": 1.5,
        },
        "light": {
            "min_depth_mm": 15,
            "merge_radius_m": 0.0,
            "min_area_m2": 0.10,
            "edge_buffer_m": 1.5,
        },
    }

    DEPTH_BANDS = (
        ("shallow", "0–20 mm", 0.0, 0.020),
        ("moderate", "20–40 mm", 0.020, 0.040),
        ("severe", "≥40 mm", 0.040, math.inf),
    )

    def __init__(self, cell_x: float = 0.01, cell_y: float = 0.01):
        self.cell_x = cell_x
        self.cell_y = cell_y
        self.cell_area = abs(cell_x * cell_y)

    def run(
        self,
        dem: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        *,
        scenario: str = "storm",
        min_depth_mm: Optional[float] = None,
        merge_radius_m: Optional[float] = None,
        min_area_m2: Optional[float] = None,
        edge_buffer_m: Optional[float] = None,
    ) -> PriorityFloodResult:
        """Run water-filling on a DEM.

        Parameters
        ----------
        dem : np.ndarray
            2D elevation array (metres). NaN = no-data.
        valid_mask : np.ndarray, optional
            Boolean mask of valid cells. If None, derived from ``np.isfinite``.
        scenario : str
            Preset: ``'storm'`` or ``'light'``. Override individual params
            with the keyword arguments below.
        min_depth_mm : float, optional
            Minimum water depth to retain a cell (mm). Overrides preset.
        merge_radius_m : float, optional
            Merge nearby ponds within this radius (m). Overrides preset.
        min_area_m2 : float, optional
            Minimum reported zone area (m²). Overrides preset.
        edge_buffer_m : float, optional
            Suppress depressions within this distance of the DEM boundary (m).

        Returns
        -------
        PriorityFloodResult
        """
        # Resolve parameters
        preset = self.PRESET_SCENARIOS.get(scenario, self.PRESET_SCENARIOS["storm"])
        min_depth_m = (min_depth_mm if min_depth_mm is not None
                       else preset["min_depth_mm"]) / 1000.0
        merge_radius_m = (merge_radius_m if merge_radius_m is not None
                          else preset["merge_radius_m"])
        min_area_m2 = (min_area_m2 if min_area_m2 is not None
                       else preset["min_area_m2"])
        edge_buffer_m_ = (edge_buffer_m if edge_buffer_m is not None
                          else preset["edge_buffer_m"])

        if valid_mask is None:
            valid_mask = np.isfinite(dem)

        dem_filled = _fill_invalid_cells(dem, valid_mask, method="nearest")

        # Priority-Flood depression filling
        z_fill = _priority_flood_fill(dem_filled, self.cell_x, self.cell_y)

        # Water depth field
        depth = np.maximum(z_fill - dem_filled, 0.0).astype(np.float32)
        depth[~valid_mask] = 0.0

        # Apply depth threshold
        wet = (depth >= min_depth_m) & valid_mask

        # Edge-drain correction: suppress depressions touching the boundary
        if edge_buffer_m_ > 0:
            cell_m = (self.cell_x + self.cell_y) / 2.0
            buf_px = max(1, int(round(edge_buffer_m_ / max(cell_m, 1e-9))))
            edge_labels, _ = ndimage.label(
                ~valid_mask, structure=np.ones((3, 3), dtype=np.uint8)
            )
            # Find the background (largest) no-data region touching edges
            edge_touching = set()
            rows, cols = valid_mask.shape
            for r in range(rows):
                if edge_labels[r, 0] > 0:
                    edge_touching.add(edge_labels[r, 0])
                if edge_labels[r, cols - 1] > 0:
                    edge_touching.add(edge_labels[r, cols - 1])
            for c in range(cols):
                if edge_labels[0, c] > 0:
                    edge_touching.add(edge_labels[0, c])
                if edge_labels[rows - 1, c] > 0:
                    edge_touching.add(edge_labels[rows - 1, c])
            edge_buf = np.zeros_like(wet, dtype=bool)
            for label_id in edge_touching:
                edge_buf |= edge_labels == label_id
            edge_buf = ndimage.binary_dilation(edge_buf, structure=_disk(buf_px))
            wet[edge_buf] = False

        # Merge nearby ponds (Storm scenario)
        if merge_radius_m > 0:
            cell_m = max(self.cell_x, self.cell_y, 1e-9)
            merge_px = max(1, int(round(merge_radius_m / cell_m)))
            wet = ndimage.binary_closing(wet, structure=_disk(merge_px))

        # Connected-component analysis
        labels, n_labels = ndimage.label(
            wet, structure=np.ones((3, 3), dtype=np.uint8)
        )

        # Collect zone statistics
        weights_m2 = np.ones_like(dem, dtype=np.float64) * self.cell_area
        weights_m2[~valid_mask] = 0.0

        zone_stats: list[dict] = []
        for lid in range(1, n_labels + 1):
            region = labels == lid
            w = weights_m2[region]
            area = float(w.sum())
            if area < min_area_m2:
                wet[region] = False
                continue
            d = depth[region]
            vol_l = float((d * w).sum()) * 1000.0
            rr, cc = np.nonzero(region)
            centroid_row = float(np.average(rr.astype(np.float64), weights=w))
            centroid_col = float(np.average(cc.astype(np.float64), weights=w))
            zone_stats.append({
                "area": area,
                "volume_l": vol_l,
                "max_depth": float(d.max()),
                "mean_depth": float(vol_l / 1000.0 / area) if area > 0 else 0.0,
                "centroid_row": centroid_row,
                "centroid_col": centroid_col,
            })

        # Sort by volume descending, assign IDs
        zone_stats.sort(key=lambda z: z["volume_l"], reverse=True)
        zones = []
        for i, s in enumerate(zone_stats):
            zones.append(DepressionZone(
                zone_id=i + 1,
                area_m2=s["area"],
                volume_l=s["volume_l"],
                max_depth_m=s["max_depth"],
                mean_depth_m=s["mean_depth"],
                centroid_row=s["centroid_row"],
                centroid_col=s["centroid_col"],
            ))

        total_area = sum(z.area_m2 for z in zones)
        total_volume = sum(z.volume_l for z in zones)

        return PriorityFloodResult(
            depth=depth,
            mask=wet,
            zones=zones,
            total_area_m2=total_area,
            total_volume_l=total_volume,
            n_zones=len(zones),
            scenario=scenario,
        )

    def depth_band_summary(
        self, result: PriorityFloodResult
    ) -> dict[str, dict[str, float]]:
        """Summarise ponded area and volume by depth band.

        Returns
        -------
        dict
            Keys are band names (``'shallow'``, ``'moderate'``, ``'severe'``);
            values are dicts with ``area_m2`` and ``volume_l``.
        """
        summary = {}
        for band_key, _label, lo, hi in self.DEPTH_BANDS:
            in_band = (result.depth >= lo) & (result.depth < hi if math.isfinite(hi)
                                              else result.depth >= lo)
            in_band &= result.mask
            area = float(in_band.sum()) * self.cell_area
            vol = float(result.depth[in_band].sum()) * self.cell_area * 1000.0
            summary[band_key] = {"area_m2": area, "volume_l": vol}
        return summary
