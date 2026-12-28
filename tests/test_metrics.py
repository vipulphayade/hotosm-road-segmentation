import numpy as np
from roadseg.metrics import buffered_centerline_counts


def test_exact_match_f1_one():
    mask = np.zeros((20, 20), bool)
    mask[5, 2:15] = True
    counts = buffered_centerline_counts(mask, mask, 0.5, 1.0)
    assert counts.f1 == 1.0


def test_empty_both_has_one_by_defined_proxy_policy():
    mask = np.zeros((10, 10), bool)
    counts = buffered_centerline_counts(mask, mask, 0.5)
    assert counts.f1 == 1.0


def test_distance_is_in_metres():
    ref = np.zeros((20, 20), bool)
    pred = np.zeros_like(ref)
    ref[10, 5] = True
    pred[10, 7] = True  # 2 px = 1 m at 0.5 m/px
    counts = buffered_centerline_counts(pred, ref, 0.5, tolerance_m=1.0)
    assert counts.f1 == 1.0


def test_outside_tolerance_is_not_matched():
    ref = np.zeros((20, 20), bool)
    pred = np.zeros_like(ref)
    ref[10, 5] = True
    pred[10, 9] = True  # 2 m away at 0.5 m/px
    counts = buffered_centerline_counts(pred, ref, 0.5, tolerance_m=1.0)
    assert counts.f1 == 0.0
