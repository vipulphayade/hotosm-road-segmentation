import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString
from roadseg.targets import build_targets


def test_horizontal_target_has_expected_shape_and_signal():
    result = build_targets(LineString([(10, 20), (80, 20)]), 100, 100, 0.5)
    assert result["centerline"].shape == (100, 100)
    assert result["orientation"].shape == (2, 100, 100)
    assert result["centerline"].sum() > 0
    assert result["heatmap"].max() == pytest.approx(1.0)
    assert result["presence"] == 1.0


def test_empty_geometry_targets_are_zero():
    result = build_targets(MultiLineString([]), 32, 32, 0.5)
    for key in ("centerline", "heatmap", "road_support", "orientation", "orientation_mask"):
        assert np.count_nonzero(result[key]) == 0
    assert result["presence"] == 0.0


def test_invalid_scale_fails():
    with pytest.raises(ValueError):
        build_targets(LineString([(1, 1), (5, 5)]), 16, 16, 0)


def test_physical_sigma_increases_heatmap_width():
    geom = LineString([(5, 10), (25, 10)])
    a = build_targets(geom, 32, 32, 0.5, sigma_m=0.5)
    b = build_targets(geom, 32, 32, 0.5, sigma_m=1.0)
    # At a fixed offset from the centreline, larger sigma keeps higher confidence.
    assert b["heatmap"][11, 12] > a["heatmap"][11, 12]
