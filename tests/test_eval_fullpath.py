import numpy as np
from shapely.geometry import GeometryCollection, LineString, MultiLineString

from roadseg.eval_fullpath import rasterize_centerline, score_fullpath
from roadseg.geometry import pixel_bounds_ok
from roadseg.postprocess import geometry_to_wkt
from roadseg.targets import build_targets


def test_empty_probability_and_empty_reference_zero_counts_and_empty_roundtrip():
    prob = np.zeros((32, 32), dtype=np.float32)
    ref = np.zeros((32, 32), dtype=bool)
    counts, geom, stats = score_fullpath(prob, ref, 0.5, low=0.20, high=0.45)
    assert counts.predicted_pixels == 0
    assert counts.reference_pixels == 0
    assert counts.matched_predicted_pixels == 0
    assert counts.matched_reference_pixels == 0
    assert geom.is_empty
    # EMPTY token survives the write/read round-trip.
    assert geometry_to_wkt(geom) == "MULTILINESTRING EMPTY"
    assert stats["n_lines"] == 0
    assert stats["total_length_m"] == 0.0
    assert stats["n_short_fragments"] == 0
    assert stats["wkt_bytes"] == len("MULTILINESTRING EMPTY".encode("utf-8"))


def test_synthetic_ridge_vs_known_line_scores_and_bounds_ok():
    height, width = 64, 96
    prob = np.zeros((height, width), dtype=np.float32)
    prob[20, 10:81] = 0.9
    reference = rasterize_centerline(LineString([(10, 20), (80, 20)]), height, width) != 0
    counts, geom, stats = score_fullpath(
        prob, reference, 0.5, low=0.20, high=0.45, tolerance_m=1.0
    )
    assert counts.f1 > 0.0
    assert counts.predicted_pixels > 0
    assert counts.reference_pixels > 0
    assert pixel_bounds_ok(geom, width, height)
    assert not geom.is_empty
    assert stats["n_lines"] >= 1
    assert stats["total_length_m"] > 0.0
    assert stats["wkt_bytes"] > 0


def _assert_rasterize_matches_build_targets(geom, height, width, mpp=0.5):
    expected = build_targets(geom, height, width, mpp)["centerline"]
    got = rasterize_centerline(geom, height, width)
    assert got.dtype == np.uint8
    assert got.shape == (height, width)
    np.testing.assert_array_equal(got.astype(np.float32), expected)


def test_rasterize_centerline_equivalence_vs_build_targets():
    _assert_rasterize_matches_build_targets(LineString([(10, 20), (80, 20)]), 100, 100)
    _assert_rasterize_matches_build_targets(
        LineString([(5.4, 7.6), (40.2, 33.8), (71.9, 30.1)]), 64, 96
    )
    _assert_rasterize_matches_build_targets(
        MultiLineString([[(0, 0), (30, 30)], [(30, 0), (0, 30), (60, 60)]]), 64, 96
    )


def test_score_fullpath_threads_diagonal_and_skeleton_component_flags():
    # Horizontal 1-px ridges: 15-px main + isolated 5-px (see postprocess
    # component test). score_fullpath must forward both new flags, and
    # defaults must reproduce explicit legacy values exactly.
    prob = np.zeros((24, 32), dtype=np.float32)
    prob[5, 2:17] = 0.9
    prob[15, 5:10] = 0.9
    ref = np.zeros((24, 32), dtype=bool)
    _c, g_default, s_default = score_fullpath(prob, ref, 0.5, low=0.20, high=0.45)
    _c, g_legacy, s_legacy = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45,
        diagonal_suppression=False, min_skeleton_component_px=0,
    )
    assert g_default.wkt == g_legacy.wkt
    assert s_default == s_legacy
    assert s_default["n_lines"] == 2
    _c, g12, s12 = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45, min_skeleton_component_px=12
    )
    assert s12["n_lines"] == 1
    _c, _g5, s5 = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45, min_skeleton_component_px=5
    )
    assert s5["n_lines"] == 2
    # Diagonal suppression does not change these orthogonal ridges.
    _c, g_diag, s_diag = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45,
        diagonal_suppression=True, min_skeleton_component_px=12,
    )
    assert s_diag["n_lines"] == 1
    assert g_diag.wkt == g12.wkt
    # Segment-confidence forwarding: explicit legacy defaults match, and a
    # mean threshold above the ridge prob (0.9) removes both interior ridges.
    _c, g_seg_legacy, s_seg_legacy = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45,
        segment_confidence_min_mean_prob=0.0, segment_confidence_min_prob=0.0,
    )
    assert g_seg_legacy.wkt == g_default.wkt
    assert s_seg_legacy == s_default
    _c, _g_seg, s_seg = score_fullpath(
        prob, ref, 0.5, low=0.20, high=0.45, segment_confidence_min_mean_prob=0.95
    )
    assert s_seg["n_lines"] == 0


def test_rasterize_centerline_equivalence_empty_geometries():
    _assert_rasterize_matches_build_targets(MultiLineString([]), 32, 32)
    _assert_rasterize_matches_build_targets(GeometryCollection(), 32, 32)
    got = rasterize_centerline(MultiLineString([]), 16, 16)
    assert np.count_nonzero(got) == 0
