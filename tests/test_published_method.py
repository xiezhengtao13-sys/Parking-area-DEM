"""Tests for the published depression-filling method (Sections 2.4–2.6 of the paper)."""

import numpy as np
import pytest

from dem_subsidence import PriorityFlood, downsample_block_mean, fill_depressions


def _random_dem(seed, shape=(40, 50)):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.01, shape).astype(np.float32)
    z[rng.random(shape) < 0.08] = np.nan
    z[10:16, 20:28] = np.nan
    return z


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("nodata", ["published", "barrier", "outlet"])
def test_fill_backends_agree(seed, nodata):
    pytest.importorskip("skimage")
    z = _random_dem(seed)
    a = fill_depressions(z, backend="python", nodata=nodata)
    b = fill_depressions(z, backend="skimage", nodata=nodata)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def _pit_beside_hole():
    """Rim 1.0, plateau 0.5, pit 0.0 at (4, 4), enclosed NoData cell at (4, 5)."""
    z = np.full((9, 9), 1.0, np.float32)
    z[2:7, 2:7] = 0.5
    z[4, 4] = 0.0
    z[4, 5] = np.nan
    return z


@pytest.mark.parametrize("backend", ["python", "skimage"])
def test_nodata_modes(backend):
    if backend == "skimage":
        pytest.importorskip("skimage")
    z = _pit_beside_hole()
    # published: an enclosed hole fills like a pit, so the basin still fills to its rim
    assert fill_depressions(z, backend=backend)[4, 4] == pytest.approx(1.0)
    assert fill_depressions(z, backend=backend, nodata="barrier")[4, 4] == pytest.approx(1.0)
    # outlet: water drains into the hole
    assert fill_depressions(z, backend=backend, nodata="outlet")[4, 4] == pytest.approx(0.0)


def test_exterior_nodata_drains_the_lot_edge():
    z = np.full((9, 9), np.nan, np.float32)
    z[1:8, 1:8] = 0.5                       # lot surrounded by exterior NoData
    z[4, 4] = 0.0
    f = fill_depressions(z)
    assert f[4, 4] == pytest.approx(0.5)    # pit fills to the plateau, not above
    assert f[1, 1] == pytest.approx(0.5)    # the edge does not bank up


def test_presets_match_paper():
    p = PriorityFlood.PRESET_SCENARIOS
    assert p["inclusive"] == {"min_depth_mm": 6.0, "merge_radius_m": 0.40}
    assert p["selective"] == {"min_depth_mm": 15.0, "merge_radius_m": 0.0}
    assert PriorityFlood.DEFAULTS["min_area_m2"] == pytest.approx(0.10)


def _two_pits(gap_cells, small=False):
    """Two 20 mm deep square pits on a flat lot, ``gap_cells`` apart (1 cell = 0.01 m)."""
    z = np.zeros((200, 300), np.float32)         # pits kept > r_merge from the raster edge
    z[80:120, 60:100] = -0.02                    # 0.40 m x 0.40 m = 0.16 m2
    c0 = 100 + gap_cells
    if small:
        z[90:110, c0:c0 + 20] = -0.02            # 0.20 m x 0.20 m = 0.04 m2 < a_min
    else:
        z[80:120, c0:c0 + 40] = -0.02
    return z


def test_grouping_merges_neighbours():
    pf = PriorityFlood(0.01)
    z = _two_pits(gap_cells=20)                  # 0.20 m apart, within 2 x r_merge
    assert pf.run(z, scenario="inclusive").n_zones == 1
    assert pf.run(z, scenario="selective").n_zones == 2


def test_bridge_cells_carry_a_film():
    r = PriorityFlood(0.01).run(_two_pits(gap_cells=20), scenario="inclusive")
    bridge = r.mask & (r.raw_depth < 0.006)
    assert bridge.any()
    assert np.allclose(r.depth[bridge], 0.006)   # max(h_min, 4 mm)


def test_isolated_small_pit_is_dropped():
    r = PriorityFlood(0.01).run(_two_pits(gap_cells=60, small=True), scenario="inclusive")
    assert r.n_zones == 1
    assert r.total_area_m2 == pytest.approx(0.16)


def test_downsample_block_mean():
    z = np.array([[1, 3, np.nan, np.nan, 9],
                  [5, 7, np.nan, 4, 9],
                  [9, 9, 9, 9, 9]], np.float32)
    out = downsample_block_mean(z, 2)
    assert out.shape == (1, 2)
    assert out[0, 0] == pytest.approx(4.0)
    assert out[0, 1] == pytest.approx(4.0)
