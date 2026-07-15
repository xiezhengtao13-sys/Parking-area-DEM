"""Tests for DEM subsidence detection algorithms."""

import numpy as np
import pytest

from dem_subsidence import (
    PriorityFlood,
    HampelMAD,
    BlackTopHat,
    QuadraticFit,
    load_dem_from_array,
    compute_area_iou,
    compare_all_methods,
)
from dem_subsidence.dem_utils import sample_dem


class TestSampleDEM:
    def test_shape_and_validity(self):
        dem, valid, meta = sample_dem(rows=100, cols=150)
        assert dem.shape == (100, 150)
        assert dem.dtype == np.float32
        assert valid.sum() > 0
        assert valid.sum() < 100 * 150  # edges masked
        assert meta["cell_x"] == 0.05            # updated default
        assert meta["width"] == 150
        assert np.isnan(dem[~valid]).all()


class TestPriorityFlood:
    def test_empty_dem(self):
        dem = np.full((10, 10), 0.0, dtype=np.float32)
        dem[0, :] = np.nan
        dem[-1, :] = np.nan
        dem[:, 0] = np.nan
        dem[:, -1] = np.nan
        pf = PriorityFlood(cell_x=0.01, cell_y=0.01)
        result = pf.run(dem)
        # Flat DEM = no depressions after threshold
        assert result.total_area_m2 == 0.0 or result.total_area_m2 < 1e-6

    def test_single_depression(self):
        """A deep bowl-shaped depression should be detected."""
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        cr, cc = 100, 100
        dem = np.zeros((rows, cols), dtype=np.float32)
        # Deep Gaussian bowl — central depression
        dem = -0.12 * np.exp(
            -0.5 * (((yy - cr) / 30) ** 2 + ((xx - cc) / 30) ** 2)
        )
        dem = dem.astype(np.float32)
        pf = PriorityFlood(cell_x=0.05, cell_y=0.05)
        result = pf.run(dem, scenario="storm", min_area_m2=1.0, edge_buffer_m=0.0)
        assert result.total_area_m2 > 0, "Should detect the bowl"
        assert result.n_zones >= 1, "Should find at least one zone"
        assert result.total_volume_l > 0, "Should have positive volume"

    def test_storm_vs_light(self):
        """Storm should detect more area than Light."""
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        dem = -0.04 * np.exp(
            -0.5 * (((yy - 100) / 25) ** 2 + ((xx - 100) / 25) ** 2)
        )
        dem = dem.astype(np.float32)
        pf = PriorityFlood(cell_x=0.05, cell_y=0.05)
        storm = pf.run(dem, scenario="storm", edge_buffer_m=0.0)
        light = pf.run(dem, scenario="light", edge_buffer_m=0.0)
        assert storm.total_area_m2 >= light.total_area_m2

    def test_depth_band_summary(self):
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        dem = -0.15 * np.exp(  # 150 mm deep — well into severe band
            -0.5 * (((yy - 100) / 20) ** 2 + ((xx - 100) / 20) ** 2)
        )
        dem = dem.astype(np.float32)
        pf = PriorityFlood(cell_x=0.05, cell_y=0.05)
        result = pf.run(dem, scenario="storm", edge_buffer_m=0.0)
        bands = pf.depth_band_summary(result)
        assert "shallow" in bands
        assert "moderate" in bands
        assert "severe" in bands
        # Deep bowl should have content in severe band
        assert bands["severe"]["area_m2"] > 0


class TestHampelMAD:
    def test_flat_dem_no_detections(self):
        dem = np.zeros((50, 50), dtype=np.float32)
        hm = HampelMAD(cell_x=0.05, cell_y=0.05)
        result = hm.run(dem)
        assert np.sum(result.mask) == 0

    def test_depression_detected(self):
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        dem = -0.08 * np.exp(
            -0.5 * (((yy - 100) / 12) ** 2 + ((xx - 100) / 12) ** 2)
        )
        dem = dem.astype(np.float32)
        hm = HampelMAD(
            cell_x=0.05, cell_y=0.05,
            window_m=1.0, k=1.5, min_depth_mm=5.0,
            min_area_m2=0.01, edge_buffer_m=0.0,
        )
        result = hm.run(dem)
        assert np.sum(result.mask) > 0


class TestBlackTopHat:
    def test_flat_dem(self):
        dem = np.zeros((50, 50), dtype=np.float32)
        bt = BlackTopHat(cell_x=0.05, cell_y=0.05, radius_m=1.0)
        result = bt.run(dem)
        assert np.sum(result.mask) == 0

    def test_depression_detected(self):
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        dem = -0.06 * np.exp(
            -0.5 * (((yy - 100) / 15) ** 2 + ((xx - 100) / 15) ** 2)
        )
        dem = dem.astype(np.float32)
        bt = BlackTopHat(
            cell_x=0.05, cell_y=0.05,
            radius_m=1.0, threshold_mm=10.0,
            min_area_m2=0.01, edge_buffer_m=0.0,
        )
        result = bt.run(dem)
        assert np.sum(result.mask) > 0

    def test_radius_effect(self):
        """Different radii — both should detect the depression with lenient thresholds."""
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        dem = -0.06 * np.exp(
            -0.5 * (((yy - 100) / 10) ** 2 + ((xx - 100) / 10) ** 2)
        )
        dem = dem.astype(np.float32)
        bt_small = BlackTopHat(
            cell_x=0.05, cell_y=0.05, radius_m=0.5,
            threshold_mm=5.0, min_area_m2=0.01, edge_buffer_m=0.0,
        )
        bt_large = BlackTopHat(
            cell_x=0.05, cell_y=0.05, radius_m=2.0,
            threshold_mm=5.0, min_area_m2=0.01, edge_buffer_m=0.0,
        )
        r_small = bt_small.run(dem)
        r_large = bt_large.run(dem)
        assert np.sum(r_small.mask) > 0
        assert np.sum(r_large.mask) > 0


class TestQuadraticFit:
    def test_flat_dem(self):
        dem = np.zeros((50, 50), dtype=np.float32)
        qf = QuadraticFit(cell_x=0.05, cell_y=0.05)
        result = qf.run(dem)
        assert np.sum(result.mask) == 0

    def test_depression_detected(self):
        rows, cols = 200, 200
        yy, xx = np.mgrid[:rows, :cols]
        dem = np.zeros((rows, cols), dtype=np.float32)
        # Narrow depression (5 px radius) with wide fitting window (40 px = 2 m)
        # so the quadratic surface cannot absorb the depression
        dem = -0.08 * np.exp(
            -0.5 * (((yy - 100) / 5) ** 2 + ((xx - 100) / 5) ** 2)
        )
        dem = dem.astype(np.float32)
        qf = QuadraticFit(
            cell_x=0.05, cell_y=0.05,
            fit_radius_m=2.0, threshold_mm=10.0, min_coverage=0.3,
            min_area_m2=0.001, edge_buffer_m=0.0,
        )
        result = qf.run(dem)
        assert np.sum(result.mask) > 0


class TestMetrics:
    def test_perfect_iou(self):
        mask = np.ones((50, 50), dtype=bool)
        assert compute_area_iou(mask, mask) == 1.0

    def test_no_overlap(self):
        a = np.zeros((50, 50), dtype=bool)
        b = np.zeros((50, 50), dtype=bool)
        a[:25, :] = True
        b[25:, :] = True
        assert compute_area_iou(a, b) == 0.0

    def test_weighted_iou(self):
        a = np.ones((10, 10), dtype=bool)
        b = np.ones((10, 10), dtype=bool)
        b[:5, :] = False
        weights = np.ones_like(a, dtype=np.float64)
        iou = compute_area_iou(a, b, weights)
        assert 0.4 < iou < 0.6  # ~50%

    def test_compare_all_methods(self):
        dem, valid, meta = sample_dem(rows=150, cols=200, depression_depth=0.08)
        pf = PriorityFlood(cell_x=meta["cell_x"], cell_y=meta["cell_y"])
        ref = pf.run(dem, valid, scenario="storm")

        # If no depressions detected, skip
        if ref.n_zones == 0:
            pytest.skip("No depressions detected in sample DEM")

        results = compare_all_methods(
            dem, ref.mask, valid,
            cell_x=meta["cell_x"], cell_y=meta["cell_y"],
            hampel_mad_kwargs={"k": 1.5, "min_depth_mm": 5},
            black_tophat_kwargs={"threshold_mm": 5},
            quadratic_fit_kwargs={"threshold_mm": 5, "min_coverage": 0.2},
        )
        assert len(results) == 7
        pf_storm = next(r for r in results if r.method == "priority_flood_storm")
        assert pf_storm.area_iou >= 0.99

    def test_comparison_summary(self):
        from dem_subsidence.metrics import comparison_summary

        dem, valid, meta = sample_dem(rows=150, cols=200, depression_depth=0.08)
        pf = PriorityFlood(cell_x=meta["cell_x"], cell_y=meta["cell_y"])
        ref = pf.run(dem, valid, scenario="storm", edge_buffer_m=0.0)
        results = compare_all_methods(
            dem, ref.mask, valid,
            cell_x=meta["cell_x"], cell_y=meta["cell_y"],
        )
        summary = comparison_summary(results)
        assert "Method" in summary
        assert "IoU" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
