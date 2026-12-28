import numpy as np
from roadseg.postprocess import hysteresis_threshold, skeleton_to_multilinestring, directional_non_max_suppression, probability_to_geometry


def test_hysteresis_keeps_weak_component_connected_to_strong():
    p = np.zeros((10, 10), np.float32)
    p[5, 1:8] = 0.3
    p[5, 4] = 0.8
    out = hysteresis_threshold(p, 0.2, 0.7)
    assert out[5, 1:8].all()


def test_hysteresis_drops_component_without_seed():
    p = np.zeros((10, 10), np.float32)
    p[2, 2:5] = 0.3
    assert not hysteresis_threshold(p, 0.2, 0.7).any()


def test_skeleton_to_wkt_geometry_uses_xy():
    sk = np.zeros((12, 20), bool)
    sk[4, 2:10] = True
    geom = skeleton_to_multilinestring(sk)
    assert len(geom.geoms) >= 1
    all_coords = [coord for line in geom.geoms for coord in line.coords]
    assert any(x >= 8 and y == 4 for x, y in all_coords)


def test_directional_nms_preserves_horizontal_ridge():
    p = np.zeros((20, 20), np.float32)
    p[10, 3:17] = 0.9
    ori = np.zeros((2, 20, 20), np.float32)
    ori[1] = 1.0  # sin2θ=0, cos2θ=1 -> horizontal tangent
    result = directional_non_max_suppression(p, ori)
    assert np.count_nonzero(result[10, 3:17]) == 14


def test_hysteresis_rejects_zero_low_threshold():
    import pytest
    with pytest.raises(ValueError):
        hysteresis_threshold(np.zeros((5, 5), np.float32), 0.0, 0.5)


def _staircase_points():
    x = y = 2
    pts = [(x, y)]
    for _ in range(4):
        for _ in range(5):
            x += 1
            pts.append((x, y))
        for _ in range(5):
            y += 1
            pts.append((x, y))
    return pts


def _vertex_count(geom):
    return sum(len(line.coords) for line in geom.geoms)


def test_simplify_px_reduces_vertices_on_staircase_and_stays_valid_in_bounds():
    sk = np.zeros((40, 40), bool)
    for x, y in _staircase_points():
        sk[y, x] = True
    default = skeleton_to_multilinestring(sk)
    simplified = skeleton_to_multilinestring(sk, simplify_px=0.6)
    assert _vertex_count(simplified) < _vertex_count(default)
    assert simplified.is_valid
    assert len(simplified.geoms) == len(default.geoms)
    minx, miny, maxx, maxy = default.bounds
    sminx, sminy, smaxx, smaxy = simplified.bounds
    assert sminx >= minx and sminy >= miny and smaxx <= maxx and smaxy <= maxy


def test_simplify_px_zero_is_unchanged_and_negative_rejected():
    import pytest

    sk = np.zeros((40, 40), bool)
    for x, y in _staircase_points():
        sk[y, x] = True
    assert skeleton_to_multilinestring(sk, simplify_px=0.0).wkt == skeleton_to_multilinestring(sk).wkt
    with pytest.raises(ValueError):
        skeleton_to_multilinestring(sk, simplify_px=-0.1)


def test_probability_to_geometry_simplify_px_default_and_positive():
    import pytest

    p = np.zeros((40, 40), np.float32)
    for x, y in _staircase_points():
        p[y, x] = 0.9
    default = probability_to_geometry(p, 0.3, low_threshold=0.2, high_threshold=0.45)
    zero = probability_to_geometry(p, 0.3, low_threshold=0.2, high_threshold=0.45, simplify_px=0.0)
    assert zero.wkt == default.wkt
    simplified = probability_to_geometry(
        p, 0.3, low_threshold=0.2, high_threshold=0.45, simplify_px=0.6
    )
    assert _vertex_count(simplified) < _vertex_count(default)
    assert simplified.is_valid
    minx, miny, maxx, maxy = default.bounds
    sminx, sminy, smaxx, smaxy = simplified.bounds
    assert sminx >= minx and sminy >= miny and smaxx <= maxx and smaxy <= maxy
    with pytest.raises(ValueError):
        probability_to_geometry(p, 0.3, simplify_px=-1.0)


def _junction_link_skeleton():
    # Junctions A=(5,10) and B=(6,9) (x,y) joined by a 1-step diagonal JJ
    # link; each has two long arms routed to avoid extra 8-adjacencies
    # (an orthogonal JJ link creates diagonal cross-edges in the tracer).
    # Arm lengths >= 5 px, JJ length sqrt(2) < 5 px.
    sk = np.zeros((21, 17), bool)
    pts = [
        (5, 10), (6, 9),  # A, B and the JJ link
        (4, 9), (3, 8), (2, 7), (1, 6), (0, 5),  # A north-west arm
        (5, 11), (5, 12), (5, 13), (5, 14), (5, 15), (5, 16),  # A south arm
        (6, 8), (6, 7), (6, 6), (6, 5), (6, 4),  # B north arm (length 5)
        (7, 10), (8, 10), (9, 10), (10, 10), (11, 10), (12, 10),  # B east arm
    ]
    for x, y in pts:
        sk[y, x] = True
    return sk


def _coord_lines(geom):
    return [tuple(line.coords) for line in geom.geoms]


_JJ_LINE = ((6.0, 9.0), (5.0, 10.0))


def test_preserve_junction_links_keeps_short_jj_segment_only_when_enabled():
    sk = _junction_link_skeleton()
    default = skeleton_to_multilinestring(sk, min_line_length_px=5.0)
    explicit_false = skeleton_to_multilinestring(
        sk, min_line_length_px=5.0, preserve_junction_links=False
    )
    preserved = skeleton_to_multilinestring(
        sk, min_line_length_px=5.0, preserve_junction_links=True
    )
    assert _coord_lines(default) == _coord_lines(explicit_false)
    assert len(default.geoms) == 4
    assert _JJ_LINE not in _coord_lines(default)
    assert len(preserved.geoms) == 5
    assert _JJ_LINE in _coord_lines(preserved)


def test_preserve_junction_links_still_filters_short_terminal_spur():
    # Single junction (5,10) with two long arms and a 1-step SE spur to
    # endpoint (6,11): the junction<->endpoint spur stays filtered even
    # when junction links are preserved.
    sk = np.zeros((21, 17), bool)
    pts = [
        (5, 10),
        (4, 9), (3, 8), (2, 7), (1, 6), (0, 5),
        (6, 9), (7, 8), (8, 7), (9, 6), (10, 5), (11, 4), (12, 3),
        (6, 11),
    ]
    for x, y in pts:
        sk[y, x] = True
    for flag in (False, True):
        geom = skeleton_to_multilinestring(
            sk, min_line_length_px=5.0, preserve_junction_links=flag
        )
        assert len(geom.geoms) == 2
        assert all((6.0, 11.0) not in line for line in _coord_lines(geom))


def test_probability_to_geometry_preserve_junction_links():
    p = _junction_link_skeleton().astype(np.float32) * 0.9
    kwargs = dict(
        low_threshold=0.30, high_threshold=0.35, min_line_length_m=5.0, simplify_px=0.0
    )
    default = probability_to_geometry(p, 1.0, **kwargs)
    preserved = probability_to_geometry(p, 1.0, preserve_junction_links=True, **kwargs)
    assert len(default.geoms) == 4
    assert _JJ_LINE not in _coord_lines(default)
    assert len(preserved.geoms) == 5
    assert _JJ_LINE in _coord_lines(preserved)


def test_diagonal_suppression_2x2_block_changes_traced_lines():
    # 2x2 block {(0,0),(1,0),(0,1),(1,1)} (x,y). Without suppression every
    # pixel has degree 3 (including both diagonals) -> tracer emits all 6
    # pairwise edges. With suppression both diagonals are dropped (each
    # orthogonal corner is present) -> degree 2 everywhere -> one single
    # orthogonal cycle. Expectations probed against the O-screen tracer.
    sk = np.zeros((3, 3), bool)
    for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        sk[y, x] = True
    default = skeleton_to_multilinestring(sk)
    explicit_false = skeleton_to_multilinestring(sk, diagonal_suppression=False)
    suppressed = skeleton_to_multilinestring(sk, diagonal_suppression=True)
    assert _coord_lines(default) == _coord_lines(explicit_false)
    assert len(default.geoms) == 6
    assert len(suppressed.geoms) == 1
    assert _coord_lines(suppressed) == [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0))]
    assert abs(suppressed.length - 4.0) < 1e-9


def test_diagonal_suppression_keeps_pure_diagonal_chain_and_l_tromino_orthogonals():
    # Pure diagonal chain: no orthogonal pixels present, so suppression
    # must keep the diagonal edges (ON == OFF == legacy).
    sk = np.zeros((4, 4), bool)
    for x, y in [(0, 0), (1, 1), (2, 2)]:
        sk[y, x] = True
    off = skeleton_to_multilinestring(sk, diagonal_suppression=False)
    on = skeleton_to_multilinestring(sk, diagonal_suppression=True)
    assert _coord_lines(on) == _coord_lines(off) == [((0.0, 0.0), (1.0, 1.0), (2.0, 2.0))]
    # L-tromino {(0,0),(1,0),(1,1)}: diagonal (0,0)-(1,1) dropped under
    # suppression (orthogonal (1,0) present) while both orthogonal edges
    # remain. OFF closes the triangle back to (0,0); ON does not.
    sk_l = np.zeros((3, 3), bool)
    for x, y in [(0, 0), (1, 0), (1, 1)]:
        sk_l[y, x] = True
    off_l = skeleton_to_multilinestring(sk_l, diagonal_suppression=False)
    on_l = skeleton_to_multilinestring(sk_l, diagonal_suppression=True)
    assert _coord_lines(skeleton_to_multilinestring(sk_l)) == _coord_lines(off_l)
    assert _coord_lines(off_l) == [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0))]
    assert _coord_lines(on_l) == [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))]
    assert abs(on_l.length - 2.0) < 1e-9


def test_min_skeleton_component_px_filters_isolated_skeleton_component():
    # 1-px-wide probability ridges survive skeletonize unchanged: a main
    # 15-px component and an isolated 5-px component (>2px away). With
    # min_line_length_m=0 the traced lines mirror the skeleton.
    p = np.zeros((24, 32), np.float32)
    p[5, 2:17] = 0.9  # 15 px main component
    p[15, 5:10] = 0.9  # 5 px isolated component
    kwargs = dict(low_threshold=0.20, high_threshold=0.45, min_line_length_m=0.0)
    g0 = probability_to_geometry(p, 0.3, **kwargs)
    g_default = probability_to_geometry(p, 0.3, min_skeleton_component_px=0, **kwargs)
    g12 = probability_to_geometry(p, 0.3, min_skeleton_component_px=12, **kwargs)
    g5 = probability_to_geometry(p, 0.3, min_skeleton_component_px=5, **kwargs)
    g6 = probability_to_geometry(p, 0.3, min_skeleton_component_px=6, **kwargs)
    assert len(g0.geoms) == 2
    assert _coord_lines(g_default) == _coord_lines(g0)
    # Threshold 12: 5-px component (<12) removed, 15-px main kept.
    assert len(g12.geoms) == 1
    assert all(all(y != 15.0 for _x, y in line) for line in _coord_lines(g12))
    # Boundary semantics: count >= threshold kept, < threshold removed.
    assert len(g5.geoms) == 2
    assert len(g6.geoms) == 1


def _south_line():
    return ((5.0, 10.0), (5.0, 11.0), (5.0, 12.0), (5.0, 13.0), (5.0, 14.0), (5.0, 15.0), (5.0, 16.0))


def test_segment_confidence_filters_weak_terminal_segment():
    sk = _junction_link_skeleton()
    prob = np.zeros((21, 17), dtype=float)
    prob[sk] = 0.9
    for y in range(11, 17):
        prob[y, 5] = 0.21
    # South segment incl. junction A (0.9): mean (0.9+6*0.21)/7 ~= 0.308 < 0.35, min 0.21 < 0.25.
    geom = skeleton_to_multilinestring(
        sk, min_line_length_px=0, probability=prob,
        segment_confidence_min_mean_prob=0.35, segment_confidence_min_prob=0.25,
    )
    lines = _coord_lines(geom)
    assert len(geom.geoms) == 4
    assert _south_line() not in lines
    assert all((5.0, 16.0) not in line for line in lines)
    # Other arms present.
    assert any((0.0, 5.0) in line for line in lines)
    assert any((6.0, 4.0) in line for line in lines)
    assert any((12.0, 10.0) in line for line in lines)
    assert _JJ_LINE in lines


def test_segment_confidence_preserves_junction_link_and_border():
    sk = _junction_link_skeleton()
    prob = np.zeros((21, 17), dtype=float)
    prob[sk] = 0.9
    for x, y in [(5, 10), (6, 9), (4, 9), (3, 8), (2, 7), (1, 6), (0, 5)]:
        prob[y, x] = 0.21
    geom = skeleton_to_multilinestring(
        sk, min_line_length_px=0, probability=prob,
        segment_confidence_min_mean_prob=0.35, segment_confidence_min_prob=0.25,
    )
    lines = _coord_lines(geom)
    assert len(geom.geoms) == 5
    # JJ exempt regardless of preserve_junction_links.
    assert _JJ_LINE in lines
    # NW arm touches border at (0, 5) -> always preserved.
    assert any(line[0] == (0.0, 5.0) or (0.0, 5.0) in line for line in lines)
    assert _south_line() in lines


def test_segment_confidence_disabled_by_default():
    sk = _junction_link_skeleton()
    prob = np.zeros((21, 17), dtype=float)
    prob[sk] = 0.9
    for y in range(11, 17):
        prob[y, 5] = 0.21
    legacy = skeleton_to_multilinestring(sk, min_line_length_px=0)
    default_thr = skeleton_to_multilinestring(sk, min_line_length_px=0, probability=prob)
    none_prob = skeleton_to_multilinestring(
        sk, min_line_length_px=0, probability=None,
        segment_confidence_min_mean_prob=0.35, segment_confidence_min_prob=0.25,
    )
    assert _coord_lines(default_thr) == _coord_lines(legacy)
    assert _coord_lines(none_prob) == _coord_lines(legacy)
    assert _south_line() in _coord_lines(default_thr)
    assert _south_line() in _coord_lines(none_prob)


def test_segment_confidence_validation():
    import pytest

    sk = _junction_link_skeleton()
    p = sk.astype(np.float32) * 0.9
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            skeleton_to_multilinestring(sk, segment_confidence_min_mean_prob=bad)
        with pytest.raises(ValueError):
            skeleton_to_multilinestring(sk, segment_confidence_min_prob=bad)
        with pytest.raises(ValueError):
            probability_to_geometry(p, 1.0, segment_confidence_min_mean_prob=bad)
        with pytest.raises(ValueError):
            probability_to_geometry(p, 1.0, segment_confidence_min_prob=bad)
    with pytest.raises(ValueError):
        skeleton_to_multilinestring(sk, probability=np.zeros((3, 3)), segment_confidence_min_mean_prob=0.35)
    with pytest.raises(ValueError):
        skeleton_to_multilinestring(sk, probability=np.zeros((21, 17, 1)))


def test_probability_to_geometry_segment_confidence_filters_weak_terminal_segment():
    sk = _junction_link_skeleton()
    p = sk.astype(np.float32) * 0.9
    for y in range(11, 17):
        p[y, 5] = 0.22
    kwargs = dict(low_threshold=0.10, high_threshold=0.35, min_line_length_m=0.0, simplify_px=0.0)
    without = probability_to_geometry(p, 1.0, **kwargs)
    with_conf = probability_to_geometry(
        p, 1.0, segment_confidence_min_mean_prob=0.35, segment_confidence_min_prob=0.25, **kwargs
    )
    assert len(without.geoms) == 5
    assert _south_line() in _coord_lines(without)
    assert len(with_conf.geoms) == 4
    assert _south_line() not in _coord_lines(with_conf)
    assert all((5.0, 16.0) not in line for line in _coord_lines(with_conf))
    assert any((0.0, 5.0) in line for line in _coord_lines(with_conf))
    assert any((6.0, 4.0) in line for line in _coord_lines(with_conf))
    assert any((12.0, 10.0) in line for line in _coord_lines(with_conf))
    assert _JJ_LINE in _coord_lines(with_conf)


def test_min_component_pixels_semantics():
    # Blobs of size 1, 2, 3 px (all strong). min_component_pixels=N must keep >=N px blobs.
    p = np.zeros((24, 24), np.float32)
    p[2, 2] = 1.0
    p[10, 10:12] = 1.0
    p[17, 5:8] = 1.0
    g2 = probability_to_geometry(p, 0.3, low_threshold=0.2, high_threshold=0.45, min_component_pixels=2)
    assert len(g2.geoms) == 2
    g3 = probability_to_geometry(p, 0.3, low_threshold=0.2, high_threshold=0.45, min_component_pixels=3)
    assert len(g3.geoms) == 1
