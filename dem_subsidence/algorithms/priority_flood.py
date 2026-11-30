"""
Priority-Flood Depression Filling with a Two-Parameter Reporting Layer
=====================================================================

This module implements Stages 6 of the published pipeline (Sections 2.5 and 2.6 of
Xie et al., *Automation in Construction* 193, 107353, 2027): every depression of the
pavement DEM is filled to its spill level, the resulting water-depth field is
filtered by a two-parameter reporting layer, and per-region quantities are reported.

Depth field
-----------
For every valid cell,

    h(i, j) = max(z_fill(i, j) - z(i, j), 0)

where ``z_fill`` is the Priority-Flood filled surface (Barnes et al., 2014), computed by
morphological reconstruction (scikit-image) or, without scikit-image, by a pure-Python
Priority-Flood; filling only selects existing elevations, so both give identical
surfaces. The raster border is an outlet. With the default ``nodata="published"``,
NoData connected to the raster border drains the lot edge, while an enclosed NoData
hole fills with water like any pit; this reproduces the figures of the paper. The
``"barrier"`` and ``"outlet"`` options treat enclosed holes as impermeable walls or as
outlets instead (see :func:`fill_depressions`).

Reporting layer
---------------
1. cells with ``h < h_min`` are set to zero;
2. connected regions (8-neighbour) smaller than ``a_min`` are discarded;
3. large pools banked in a long thin strip along the outer lot boundary are drained
   (area >= 15 m², outer-edge contact >= 8 m, length/width >= 3), because such a
   sheet would run off that edge;
4. regions closer than ``r_merge`` are grouped by a morphological closing restricted
   to the lot; bridge cells carry a thin film of ``max(h_min, 4 mm)``; groups smaller
   than ``a_min`` are discarded;
5. area, volume, maximum and mean depth and centroid are computed per region.

This sequence is the code that produced the published figures. The ``a_min`` filter
is applied before grouping as well as after it, and the closing treats the raster
border as dry, so regions within ``r_merge`` of the raster edge are trimmed when
``r_merge > 0``.

Two operating points are reported in the paper for every site:

========== =========== ============== ==========================================
Preset     h_min       r_merge        Meaning
========== =========== ============== ==========================================
inclusive  6 mm        0.40 m         shallowest responses the survey's own
                                      repeatability supports, neighbours grouped
selective  15 mm       0 m            deeper responses only, reported separately
========== =========== ============== ==========================================

``storm`` (3 mm, 0.40 m) and ``light`` (15 mm, 0 m) are the presets of the originally
submitted manuscript and are kept for backward compatibility.

References
----------
* Barnes, R., Lehman, C. & Mulla, D. Priority-flood: an optimal depression-filling
  and watershed-labeling algorithm for digital elevation models. *Comput. Geosci.*
  62, 117–127 (2014).
* Zhou, G., Sun, Z. & Fu, S. An efficient variant of the Priority-Flood algorithm
  for filling depressions in raster digital elevation models. *Comput. Geosci.* 90,
  87–96 (2016).
* Barnes, R. *RichDEM: Terrain Analysis Software* (2016).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

_ST8 = np.ones((3, 3), dtype=bool)
_FILM_DEPTH_M = 0.004


@dataclass
class DepressionZone:
    """Statistics for a single reported region.

    Attributes
    ----------
    zone_id : int
        1-indexed volume-ranked region identifier.
    area_m2 : float
        Reported area in square metres (valid cells only).
    volume_l : float
        Water volume in litres.
    max_depth_m : float
        Maximum water depth in metres.
    mean_depth_m : float
        Volume divided by area, in metres.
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
    """Complete output of the depression-filling analysis.

    Attributes
    ----------
    depth : np.ndarray
        Reported water-depth field (m), zero outside reported regions.
    mask : np.ndarray
        Boolean mask of reported cells.
    zones : list of DepressionZone
        Per-region statistics sorted by volume (largest first).
    total_area_m2 : float
        Total reported area.
    total_volume_l : float
        Total reported volume.
    n_zones : int
        Number of reported regions.
    scenario : str
        Preset used.
    params : dict
        Parameter values actually applied.
    raw_depth : np.ndarray
        Unfiltered depth field ``h`` of Eq. (1), before the reporting layer.
    """

    depth: np.ndarray
    mask: np.ndarray
    zones: list[DepressionZone]
    total_area_m2: float
    total_volume_l: float
    n_zones: int
    scenario: str
    params: dict
    raw_depth: np.ndarray


# ---------------------------------------------------------------------------
# Depression filling
# ---------------------------------------------------------------------------

NODATA_MODES = ("published", "barrier", "outlet")


def _effective_surface(dem: np.ndarray, valid: np.ndarray, nodata: str):
    """Return (surface, seeds, high) on a grid padded by one outlet ring.

    ``published``: NoData behaves as very low ground. NoData connected to the raster
    border therefore drains the lot edge, while an enclosed NoData hole fills with
    water like any pit and does not drain. This reproduces the figures in the paper.
    ``barrier``: enclosed NoData holes are impermeable walls; NoData connected to
    the raster border drains.
    ``outlet``: every NoData cell is an outlet (RichDEM's documented NoData rule).
    """
    if nodata not in NODATA_MODES:
        raise ValueError(f"nodata must be one of {NODATA_MODES}")
    zp = np.pad(np.where(valid, dem, 0.0).astype(np.float32), 1)
    vp = np.pad(valid, 1, constant_values=False)
    if vp.any():
        low = np.float32(np.min(zp[vp]) - 1.0)
        high = np.float32(np.max(zp[vp]) + 1.0)
    else:
        low, high = np.float32(-1.0), np.float32(1.0)
    surface = np.where(vp, zp, low).astype(np.float32)
    seeds = np.zeros(vp.shape, dtype=bool)
    seeds[0, :] = seeds[-1, :] = seeds[:, 0] = seeds[:, -1] = True
    if nodata == "outlet":
        seeds |= ~vp
    elif nodata == "barrier":
        labels, n = ndimage.label(~vp, structure=_ST8)
        exterior = np.zeros(n + 1, dtype=bool)
        exterior[np.unique(labels[seeds])] = True
        exterior[0] = False
        surface[(~vp) & ~exterior[labels]] = high
    return surface, seeds, high


def _fill_reconstruction(surface: np.ndarray, seeds: np.ndarray, high) -> np.ndarray:
    from skimage.morphology import reconstruction  # optional dependency

    seed_img = np.where(seeds, surface, high).astype(np.float32)
    return reconstruction(seed_img, surface, method="erosion", footprint=_ST8).astype(np.float32)


def _fill_python(surface: np.ndarray, seeds: np.ndarray, high) -> np.ndarray:
    rows, cols = surface.shape
    filled = surface.copy()
    closed = seeds.copy()
    heap = [(float(filled[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(seeds))]
    heapq.heapify(heap)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        spill, r, c = heapq.heappop(heap)
        for dr, dc in nb:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not closed[nr, nc]:
                closed[nr, nc] = True
                if filled[nr, nc] < spill:
                    filled[nr, nc] = spill
                heapq.heappush(heap, (float(filled[nr, nc]), nr, nc))
    return filled


def fill_depressions(
    dem: np.ndarray,
    valid: Optional[np.ndarray] = None,
    backend: str = "auto",
    nodata: str = "published",
) -> np.ndarray:
    """Fill every depression of ``dem`` to its spill level (Priority-Flood, D8).

    The raster border is an outlet. How NoData cells behave is set by ``nodata``
    (see :func:`_effective_surface`); the default reproduces the paper.

    Parameters
    ----------
    dem : np.ndarray
        2D elevation array (m). NaN marks NoData.
    valid : np.ndarray, optional
        Boolean mask of cells with an elevation; default ``np.isfinite(dem)``.
    backend : str
        ``'auto'`` (scikit-image if installed, else pure Python), ``'skimage'``
        or ``'python'``. Both return identical surfaces.
    nodata : str
        ``'published'`` (default), ``'barrier'`` or ``'outlet'``.

    Returns
    -------
    np.ndarray
        Filled surface (float32), NaN at NoData cells.
    """
    dem = np.asarray(dem, dtype=np.float32)
    valid = np.isfinite(dem) if valid is None else (np.asarray(valid, bool) & np.isfinite(dem))
    surface, seeds, high = _effective_surface(dem, valid, nodata)
    order = {"auto": ("skimage", "python")}.get(backend, (backend,))
    funcs = {"skimage": _fill_reconstruction, "python": _fill_python}
    last_error: Optional[Exception] = None
    for name in order:
        try:
            filled = funcs[name](surface, seeds, high)
            break
        except ImportError as exc:
            last_error = exc
    else:
        raise ImportError(f"No depression-filling backend available: {last_error}")
    filled = filled[1:-1, 1:-1].astype(np.float32, copy=False)
    filled[~valid] = np.nan
    return filled


# ---------------------------------------------------------------------------
# Reporting layer
# ---------------------------------------------------------------------------

def _despeckle(mask: np.ndarray, cell_area: float, min_area: float) -> np.ndarray:
    """Drop 8-connected regions whose area is below ``min_area`` (m²)."""
    labels, n = ndimage.label(mask, structure=_ST8)
    if n == 0:
        return mask
    keep = (np.bincount(labels.ravel()) * cell_area) >= min_area
    keep[0] = False
    return keep[labels]


class PriorityFlood:
    """Priority-Flood depression filling with the paper's two-parameter reporting layer.

    Parameters
    ----------
    cell_x, cell_y : float
        DEM cell size (m). The paper uses 0.01 m.
    backend : str
        Depression-filling backend passed to :func:`fill_depressions`.
    nodata : str
        NoData behaviour in the fill: ``'published'`` (default, reproduces the
        paper), ``'barrier'`` or ``'outlet'``; see :func:`fill_depressions`.
    """

    PRESET_SCENARIOS = {
        "inclusive": {"min_depth_mm": 6.0, "merge_radius_m": 0.40},
        "selective": {"min_depth_mm": 15.0, "merge_radius_m": 0.0},
        # presets of the originally submitted manuscript, kept for compatibility
        "storm": {"min_depth_mm": 3.0, "merge_radius_m": 0.40},
        "light": {"min_depth_mm": 15.0, "merge_radius_m": 0.0},
    }
    DEFAULTS = {
        "min_area_m2": 0.10,
        "edge_drain_min_area_m2": 15.0,
        "edge_drain_min_len_m": 8.0,
        "edge_drain_min_aspect": 3.0,
    }

    DEPTH_BANDS = (
        ("shallow", "0–20 mm", 0.0, 0.020),
        ("moderate", "20–40 mm", 0.020, 0.040),
        ("severe", "≥40 mm", 0.040, math.inf),
    )

    def __init__(self, cell_x: float = 0.01, cell_y: Optional[float] = None,
                 backend: str = "auto", nodata: str = "published"):
        self.cell_x = float(cell_x)
        self.cell_y = float(cell_x if cell_y is None else cell_y)
        self.cell_m = 0.5 * (abs(self.cell_x) + abs(self.cell_y))
        self.cell_area = abs(self.cell_x * self.cell_y)
        self.backend = backend
        self.nodata = nodata

    def run(
        self,
        dem: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        *,
        scenario: str = "inclusive",
        min_depth_mm: Optional[float] = None,
        merge_radius_m: Optional[float] = None,
        min_area_m2: Optional[float] = None,
        edge_drain: bool = True,
    ) -> PriorityFloodResult:
        """Fill the DEM and report regions.

        Parameters
        ----------
        dem : np.ndarray
            2D elevation array (m). NaN = NoData (outside the delineated lot,
            occluded footprints, or unobserved cells).
        valid_mask : np.ndarray, optional
            Boolean mask of cells with an elevation. Default ``np.isfinite(dem)``.
        scenario : str
            ``'inclusive'`` (default), ``'selective'``, or the legacy
            ``'storm'`` / ``'light'``.
        min_depth_mm : float, optional
            Minimum retained depth h_min (mm). Overrides the preset.
        merge_radius_m : float, optional
            Grouping radius r_merge (m). Overrides the preset.
        min_area_m2 : float, optional
            Minimum reported area a_min (m²). Default 0.1.
        edge_drain : bool
            Drain long strips banked along the outer lot boundary (default True).

        Returns
        -------
        PriorityFloodResult
        """
        raw_depth, lot = self.depth_field(dem, valid_mask)
        return self.report(raw_depth, lot, scenario=scenario, min_depth_mm=min_depth_mm,
                           merge_radius_m=merge_radius_m, min_area_m2=min_area_m2,
                           edge_drain=edge_drain)

    def depth_field(
        self, dem: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the unfiltered depth field h of Eq. (1) and the lot mask.

        Filling is the expensive step; compute it once and pass the result to
        :meth:`report` for each reporting setting.
        """
        dem = np.asarray(dem, dtype=np.float32)
        lot = np.isfinite(dem) if valid_mask is None else (np.asarray(valid_mask, bool) & np.isfinite(dem))
        filled = fill_depressions(dem, lot, backend=self.backend, nodata=self.nodata)
        raw_depth = np.where(lot, filled - np.where(lot, dem, 0.0), 0.0).astype(np.float32)
        raw_depth[raw_depth < 0] = 0.0
        return raw_depth, lot

    def report(
        self,
        raw_depth: np.ndarray,
        lot: np.ndarray,
        *,
        scenario: str = "inclusive",
        min_depth_mm: Optional[float] = None,
        merge_radius_m: Optional[float] = None,
        min_area_m2: Optional[float] = None,
        edge_drain: bool = True,
    ) -> PriorityFloodResult:
        """Apply the reporting layer to a depth field from :meth:`depth_field`.

        Parameters are as in :meth:`run`.
        """
        if scenario not in self.PRESET_SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}; "
                             f"choose from {sorted(self.PRESET_SCENARIOS)}")
        preset = self.PRESET_SCENARIOS[scenario]
        h_min = (preset["min_depth_mm"] if min_depth_mm is None else float(min_depth_mm)) / 1000.0
        r_merge = preset["merge_radius_m"] if merge_radius_m is None else float(merge_radius_m)
        a_min = self.DEFAULTS["min_area_m2"] if min_area_m2 is None else float(min_area_m2)
        depth = raw_depth.copy()

        # 1-2. depth threshold, then drop specks
        depth[depth < h_min] = 0.0
        mask = _despeckle(depth > 0, self.cell_area, a_min)

        # 3. drain long strips banked along the OUTER lot boundary
        if edge_drain and mask.any():
            lot_filled = ndimage.binary_fill_holes(lot)
            outer = lot_filled & ndimage.binary_dilation(~lot_filled, iterations=1)
            labels, n = ndimage.label(mask, structure=_ST8)
            sizes = np.bincount(labels.ravel(), minlength=n + 1).astype(np.float64)
            contact = np.bincount(labels[outer].ravel(), minlength=n + 1).astype(np.float64)
            drain = []
            for zid in range(1, n + 1):
                area = sizes[zid] * self.cell_area
                if area < self.DEFAULTS["edge_drain_min_area_m2"]:
                    continue
                clen = contact[zid] * self.cell_m
                if clen < self.DEFAULTS["edge_drain_min_len_m"]:
                    continue
                width = area / max(clen, 1e-9)
                if clen / max(width, 1e-9) >= self.DEFAULTS["edge_drain_min_aspect"]:
                    drain.append(zid)
            if drain:
                dm = np.isin(labels, drain)
                depth[dm] = 0.0
                mask &= ~dm

        # 4. group regions within r_merge (closing restricted to the lot)
        if r_merge > 0 and mask.any():
            r = max(1, int(round(r_merge / self.cell_m)))
            size = 2 * r + 1
            merged = ndimage.maximum_filter(mask.view(np.uint8), size=size, mode="constant", cval=0)
            merged = ndimage.minimum_filter(merged, size=size, mode="constant", cval=0).astype(bool)
            merged &= lot
            merged = _despeckle(merged, self.cell_area, a_min)
            bridge = merged & ~mask
            depth[bridge] = max(h_min, _FILM_DEPTH_M)
            mask = merged
        depth[~mask] = 0.0

        # 5. per-region quantities (Table 1)
        labels, n = ndimage.label(depth > 0, structure=_ST8)
        zones_raw = []
        for k, sl in enumerate(ndimage.find_objects(labels), start=1):
            if sl is None:
                continue
            region = labels[sl] == k
            d = depth[sl][region].astype(np.float64)
            rr, cc = np.nonzero(region)
            area = d.size * self.cell_area
            vol_m3 = float(d.sum()) * self.cell_area
            zones_raw.append((vol_m3 * 1000.0, area, float(d.max()),
                              vol_m3 / area if area > 0 else 0.0,
                              float(rr.mean() + sl[0].start), float(cc.mean() + sl[1].start)))
        zones_raw.sort(key=lambda z: z[0], reverse=True)
        zones = [DepressionZone(i + 1, z[1], z[0], z[2], z[3], z[4], z[5])
                 for i, z in enumerate(zones_raw)]

        return PriorityFloodResult(
            depth=depth,
            mask=mask,
            zones=zones,
            total_area_m2=float(mask.sum()) * self.cell_area,
            total_volume_l=float(depth.astype(np.float64).sum()) * self.cell_area * 1000.0,
            n_zones=len(zones),
            scenario=scenario,
            params={"min_depth_mm": h_min * 1000.0, "merge_radius_m": r_merge,
                    "min_area_m2": a_min, "edge_drain": edge_drain, "nodata": self.nodata,
                    "cell_x": self.cell_x, "cell_y": self.cell_y},
            raw_depth=raw_depth,
        )

    def depth_band_summary(
        self, result: PriorityFloodResult
    ) -> dict[str, dict[str, float]]:
        """Cell-level area and volume by depth band (each cell by its own depth).

        Returns
        -------
        dict
            Keys ``'shallow'`` (< 20 mm), ``'moderate'`` (20–40 mm) and
            ``'severe'`` (>= 40 mm); values hold ``area_m2`` and ``volume_l``.
        """
        summary = {}
        d = result.depth
        for band_key, _label, lo, hi in self.DEPTH_BANDS:
            in_band = result.mask & (d >= lo) & (d < hi)
            area = float(in_band.sum()) * self.cell_area
            vol = float(d[in_band].astype(np.float64).sum()) * self.cell_area * 1000.0
            summary[band_key] = {"area_m2": area, "volume_l": vol}
        return summary
