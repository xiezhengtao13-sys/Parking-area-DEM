"""
Evaluation Metrics and Comparison Framework
=============================================

Area-weighted IoU computation and a multi-method comparison runner
that evaluates all algorithms against a reference mask.

Important caveat
----------------
The reference mask (typically from human-in-the-loop manual DEM
interpretation) is NOT field-verified ground truth. All comparisons
report **spatial agreement** (area IoU), not accuracy against a
measured reference. The manual baseline is an expert interpretation
of a colour-mapped DEM — useful for consistency checks, not for
error quantification.

Metrics
-------
* **Area IoU** = area(A ∩ B) / area(A ∪ B), where A = reference mask
  and B = detected mask. Computed with per-cell area weighting so
  that grid resolution and irregular valid footprints are handled
  correctly.
* **Mean IoU (mIoU)** = site-average of per-site area IoU values.
* **Per-band area/volume** — area and volume in depth-severity bands
  (0–20 mm, 20–40 mm, ≥40 mm).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Optional, Union

import numpy as np

from .algorithms.priority_flood import PriorityFlood, PriorityFloodResult
from .algorithms.hampel_mad import HampelMAD, HampelMADResult
from .algorithms.black_tophat import BlackTopHat, BlackTopHatResult
from .algorithms.quadratic_fit import QuadraticFit, QuadraticFitResult

AlgorithmResult = Union[PriorityFloodResult, HampelMADResult, BlackTopHatResult, QuadraticFitResult]


def compute_area_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute area-weighted Intersection-over-Union between two binary masks.

    Parameters
    ----------
    mask_a : np.ndarray
        First boolean mask.
    mask_b : np.ndarray
        Second boolean mask.
    weights : np.ndarray, optional
        Per-cell area weights (e.g., from ``dem_utils`` cell area). If None,
        uses uniform weighting (pixel count).

    Returns
    -------
    float
        Area IoU in [0, 1].
    """
    if weights is None:
        weights = np.ones_like(mask_a, dtype=np.float64)

    area_a = float(weights[mask_a].sum())
    area_b = float(weights[mask_b].sum())
    intersection = float(weights[mask_a & mask_b].sum())
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclasses.dataclass
class MethodComparison:
    """Per-method comparison results against a reference mask.

    Attributes
    ----------
    method : str
        Method name.
    mask : np.ndarray
        Detected boolean mask.
    depth : np.ndarray
        Depth/residual field (m).
    area_m2 : float
        Total detected area.
    volume_l : float
        Total volume/residual integral (L).
    max_depth_m : float
        Maximum depth in detected regions.
    mean_depth_m : float
        Mean depth over detected regions.
    area_iou : float
        Area IoU against the reference mask.
    n_regions : int
        Number of connected depression regions (≥ min_area_m2).
    shallow_area_m2 : float
        Area in 0–20 mm band.
    moderate_area_m2 : float
        Area in 20–40 mm band.
    severe_area_m2 : float
        Area in ≥40 mm band.
    extra : dict
        Method-specific metadata.
    """

    method: str
    mask: np.ndarray
    depth: np.ndarray
    area_m2: float
    volume_l: float
    max_depth_m: float
    mean_depth_m: float
    area_iou: float
    n_regions: int = 0
    shallow_area_m2: float = 0.0
    moderate_area_m2: float = 0.0
    severe_area_m2: float = 0.0
    extra: dict = dataclasses.field(default_factory=dict)


def _count_regions(
    mask: np.ndarray, weights: np.ndarray, min_area_m2: float = 0.10
) -> int:
    """Count connected regions above a minimum area threshold."""
    from scipy import ndimage

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    n = 0
    for lid in range(1, count + 1):
        if float(weights[labels == lid].sum()) >= min_area_m2:
            n += 1
    return n


def _depth_band_areas(
    mask: np.ndarray,
    depth: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Split detected area into 0–20, 20–40, ≥40 mm bands."""
    bands = {
        "shallow": (0.0, 0.020),
        "moderate": (0.020, 0.040),
        "severe": (0.040, math.inf),
    }
    result = {}
    for key, (lo, hi) in bands.items():
        band_mask = mask & (depth >= lo)
        band_mask &= depth < hi if math.isfinite(hi) else depth >= lo
        result[f"{key}_area_m2"] = float(weights[band_mask].sum())
    return result


def _compute_comparison(
    method: str,
    mask: np.ndarray,
    depth: np.ndarray,
    weights: np.ndarray,
    ref_mask: np.ndarray,
    *,
    min_area_m2: float = 0.10,
    extra: Optional[dict] = None,
) -> MethodComparison:
    """Build a MethodComparison from mask and depth arrays."""
    area = float(weights[mask].sum())
    d = np.maximum(depth, 0.0)
    vol_l = float((d[mask] * weights[mask]).sum()) * 1000.0
    max_depth = float(d[mask].max()) if np.any(mask) else 0.0
    mean_depth = float(vol_l / 1000.0 / area) if area > 0 else 0.0
    iou = compute_area_iou(ref_mask, mask, weights)
    n_regions = _count_regions(mask, weights, min_area_m2)
    bands = _depth_band_areas(mask, d, weights)

    return MethodComparison(
        method=method,
        mask=mask,
        depth=d.copy(),
        area_m2=area,
        volume_l=vol_l,
        max_depth_m=max_depth,
        mean_depth_m=mean_depth,
        area_iou=iou,
        n_regions=n_regions,
        shallow_area_m2=bands.get("shallow_area_m2", 0.0),
        moderate_area_m2=bands.get("moderate_area_m2", 0.0),
        severe_area_m2=bands.get("severe_area_m2", 0.0),
        extra=extra or {},
    )


def compare_all_methods(
    dem: np.ndarray,
    ref_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    cell_x: float = 0.01,
    cell_y: float = 0.01,
    min_area_m2: float = 0.10,
    priority_flood_kwargs: Optional[dict[str, Any]] = None,
    hampel_mad_kwargs: Optional[dict[str, Any]] = None,
    black_tophat_kwargs: Optional[dict[str, Any]] = None,
    quadratic_fit_kwargs: Optional[dict[str, Any]] = None,
) -> list[MethodComparison]:
    """Run all algorithms and compare against a reference mask.

    This is the main entry point for benchmarking. It evaluates:
    1. Priority-Flood depression filling (inclusive: h_min 6 mm, r_merge 0.40 m)
    2. Priority-Flood depression filling (selective: h_min 15 mm, r_merge 0)
    3. Local Hampel-MAD residual detector
    4. Black top-hat morphological detector (r = 1.0 m)
    5. Black top-hat morphological detector (r = 0.5 m, sensitivity)
    6. Black top-hat morphological detector (r = 1.5 m, sensitivity)
    7. Local quadratic-fit residual detector

    Parameters
    ----------
    dem : np.ndarray
        2D elevation array (metres). NaN = no-data.
    ref_mask : np.ndarray
        Reference boolean mask (e.g., from manual DEM interpretation).
    valid_mask : np.ndarray, optional
        Boolean mask of valid cells. If None, derived from ``np.isfinite``.
    cell_x, cell_y : float
        DEM cell size in metres.
    min_area_m2 : float
        Minimum reported region area.
    priority_flood_kwargs, etc. : dict, optional
        Extra keyword arguments passed to each algorithm constructor.

    Returns
    -------
    list of MethodComparison
        One entry per algorithm variant, sorted by area IoU (descending).
    """
    if valid_mask is None:
        valid_mask = np.isfinite(dem)

    cell_area = abs(cell_x * cell_y)
    weights = np.ones_like(dem, dtype=np.float64) * cell_area
    weights[~valid_mask] = 0.0

    results: list[MethodComparison] = []

    # Priority-Flood (proposed method)
    pf_kw = priority_flood_kwargs or {}
    pf = PriorityFlood(cell_x=cell_x, cell_y=cell_y, **pf_kw)
    for scenario in ("inclusive", "selective"):
        r = pf.run(dem, valid_mask, scenario=scenario)
        results.append(_compute_comparison(
            f"priority_flood_{scenario}",
            r.mask, r.depth, weights, ref_mask,
            min_area_m2=min_area_m2,
            extra={"scenario": scenario, "n_zones": r.n_zones,
                   "total_area_m2": r.total_area_m2,
                   "total_volume_l": r.total_volume_l},
        ))

    # Hampel-MAD
    hm_kw = hampel_mad_kwargs or {}
    hm = HampelMAD(cell_x=cell_x, cell_y=cell_y, min_area_m2=min_area_m2, **hm_kw)
    hm_r = hm.run(dem, valid_mask)
    results.append(_compute_comparison(
        "local_hampel_mad",
        hm_r.mask, hm_r.depth, weights, ref_mask,
        min_area_m2=min_area_m2,
        extra={"window_px": hm_r.window_px, "mad_m": hm_r.mad,
               "threshold_m": hm_r.threshold},
    ))

    # Black Top-Hat (three radii)
    for radius_m, suffix in ((0.5, "r0p5"), (1.0, "r1p0"), (1.5, "r1p5")):
        bt_kw = black_tophat_kwargs or {}
        bt = BlackTopHat(
            radius_m=radius_m, cell_x=cell_x, cell_y=cell_y,
            min_area_m2=min_area_m2, **bt_kw,
        )
        bt_r = bt.run(dem, valid_mask)
        results.append(_compute_comparison(
            f"black_tophat_{suffix}",
            bt_r.mask, bt_r.depth, weights, ref_mask,
            min_area_m2=min_area_m2,
            extra={"radius_px": bt_r.radius_px},
        ))

    # Quadratic Fit
    qf_kw = quadratic_fit_kwargs or {}
    qf = QuadraticFit(cell_x=cell_x, cell_y=cell_y, min_area_m2=min_area_m2, **qf_kw)
    qf_r = qf.run(dem, valid_mask)
    results.append(_compute_comparison(
        "local_quadratic_fit",
        qf_r.mask, qf_r.depth, weights, ref_mask,
        min_area_m2=min_area_m2,
        extra={"fit_radius_px": qf_r.fit_radius_px},
    ))

    # Sort by IoU descending
    results.sort(key=lambda x: x.area_iou, reverse=True)
    return results


def comparison_summary(
    comparisons: list[MethodComparison],
) -> str:
    """Format a Markdown summary table from comparison results.

    Parameters
    ----------
    comparisons : list of MethodComparison
        Output from :func:`compare_all_methods`.

    Returns
    -------
    str
        Markdown-formatted comparison table.
    """
    lines = [
        "| Method | Area IoU | Area (m²) | Volume (L) | Max Depth (mm) | Regions | "
        "Shallow (m²) | Moderate (m²) | Severe (m²) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c.method} | {c.area_iou:.3f} | {c.area_m2:.2f} | "
            f"{c.volume_l:.0f} | {c.max_depth_m * 1000:.1f} | {c.n_regions} | "
            f"{c.shallow_area_m2:.2f} | {c.moderate_area_m2:.2f} | "
            f"{c.severe_area_m2:.2f} |"
        )
    lines.append("")
    lines.append("*IoU against reference mask (not field-verified ground truth).*")
    return "\n".join(lines)
