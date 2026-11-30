"""
DEM Subsidence Detection — Algorithm Package
=============================================

Label-free quantification of weak-texture pavement subsidence from
UAV-photogrammetry-derived DEMs using point-cloud segmentation and
Priority-Flood water-filling, plus traditional geometric baselines.

Algorithms
----------
* ``PriorityFlood`` — proposed depression filling with the two-parameter reporting layer
* ``HampelMAD`` — local robust statistical anomaly detector
* ``BlackTopHat`` — morphological depression extractor
* ``QuadraticFit`` — local surface-modeling residual detector

Utilities
---------
* ``load_dem_from_geotiff`` — read DEM from GeoTIFF
* ``load_dem_from_array`` — construct DEM from numpy array
* ``downsample_block_mean`` — block-average a DEM to a coarser grid
* ``fill_depressions`` — Priority-Flood fill, NoData treated as outlet
* ``compute_area_iou`` — area-weighted IoU between two masks
* ``compare_all_methods`` — run all algorithms against a reference mask
"""

__version__ = "1.1.0"
__all__ = [
    "PriorityFlood",
    "HampelMAD",
    "BlackTopHat",
    "QuadraticFit",
    "load_dem_from_geotiff",
    "load_dem_from_array",
    "downsample_block_mean",
    "fill_depressions",
    "compute_area_iou",
    "compare_all_methods",
]

from .algorithms.priority_flood import PriorityFlood, fill_depressions
from .algorithms.hampel_mad import HampelMAD
from .algorithms.black_tophat import BlackTopHat
from .algorithms.quadratic_fit import QuadraticFit
from .dem_utils import load_dem_from_geotiff, load_dem_from_array, downsample_block_mean
from .metrics import compute_area_iou, compare_all_methods
