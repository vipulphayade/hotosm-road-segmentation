"""Inverse-transform correctness for tools/evaluate_tta_ensemble.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from roadseg.augment import apply_d4

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "evaluate_tta_ensemble.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("evaluate_tta_ensemble", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tta = _load_tool()


def _distinct_square(dtype=torch.float32):
    # Every spatial position has a distinct value, so any wrong rotation /
    # flip order is detectable. Non-symmetric pattern on purpose.
    return torch.arange(64, dtype=dtype).reshape(8, 8)


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_forward_then_inverse_is_identity_square_2d(k, flip):
    x = _distinct_square()
    y = tta.apply_spatial_forward(x, k, flip)
    recovered = tta.apply_spatial_inverse(y, k, flip)
    assert recovered.shape == x.shape
    assert torch.equal(recovered, x)


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_forward_then_inverse_is_identity_batched_4d(k, flip):
    # [N, C, H, W] with all-distinct values.
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    y = tta.apply_spatial_forward(x, k, flip)
    recovered = tta.apply_spatial_inverse(y, k, flip)
    assert torch.equal(recovered, x)


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_forward_matches_roadseg_apply_d4_spatial(k, flip):
    x = _distinct_square()
    expected = apply_d4({"image": x.clone()}, rotations=k, reflect_horizontal=flip)["image"]
    got = tta.apply_spatial_forward(x, k, flip)
    # Shape for odd k on a square tile is unchanged; values must match.
    assert got.shape == expected.shape
    assert torch.equal(got, expected)


def test_forward_then_inverse_identity_even_k_nonsquare():
    # 180-degree rotation and flip are valid on rectangular tensors.
    x = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    for k, flip in [(0, False), (0, True), (2, False), (2, True)]:
        y = tta.apply_spatial_forward(x, k, flip)
        assert torch.equal(tta.apply_spatial_inverse(y, k, flip), x)


def test_odd_rotation_rejects_nonsquare():
    x = torch.zeros(4, 6)
    with pytest.raises(ValueError):
        tta.apply_spatial_forward(x, 1, False)
    with pytest.raises(ValueError):
        tta.apply_spatial_inverse(x, 3, True)


def test_combos_and_mode_requirements():
    assert tta.C4_COMBOS == ((0, False), (1, False), (2, False), (3, False))
    assert len(tta.D4_COMBOS) == 8
    assert set(tta.D4_COMBOS) == {(k, f) for k in range(4) for f in (False, True)}

    req = tta.required_transforms(["single"], 2)
    assert req == {0: [(0, False)]}

    req = tta.required_transforms(["ensemble"], 3)
    assert req == {0: [(0, False)], 1: [(0, False)], 2: [(0, False)]}

    req = tta.required_transforms(["c4"], 2)
    assert req == {0: [(k, False) for k in range(4)]}

    req = tta.required_transforms(["d4"], 2)
    assert len(req[0]) == 8 and 1 not in req

    req = tta.required_transforms(["single", "ensemble", "c4", "d4", "ens_d4"], 2)
    assert len(req[0]) == 8 and len(req[1]) == 8

    assert tta.parse_modes(["all"]) == list(tta.ALL_MODES)
    assert tta.parse_modes(["single,ensemble", "c4"]) == ["single", "ensemble", "c4"]
    with pytest.raises(SystemExit):
        tta.parse_modes(["bogus"])


def test_combine_mode_prob_averaging_synthetic():
    # Distinct constant prob tensor per (ckpt, combo).
    def const(v):
        return torch.full((2, 2), float(v))

    probs = {
        0: {(k, f): const(10 * k + (1 if f else 0)) for k, f in tta.D4_COMBOS},
        1: {(k, f): const(100 + 10 * k + (1 if f else 0)) for k, f in tta.D4_COMBOS},
    }
    # ckpt0 identity=0, ckpt1 identity=100
    assert torch.equal(tta.combine_mode_prob("single", probs, 2), const(0))
    assert torch.equal(tta.combine_mode_prob("ensemble", probs, 2), const(50))

    # c4 ckpt0: values 0,10,20,30 -> mean 15
    assert torch.equal(tta.combine_mode_prob("c4", probs, 2), const(15))

    # d4 ckpt0: 0,1,10,11,20,21,30,31 -> mean 124/8 = 15.5
    assert torch.allclose(tta.combine_mode_prob("d4", probs, 2), const(15.5))

    # ens_d4: mean of all 16 = (124 + (800+124)) / 16 = 65.5
    assert torch.allclose(tta.combine_mode_prob("ens_d4", probs, 2), const(65.5))


def test_soup_mode_requirements_and_combine():
    assert "soup" in tta.ALL_MODES
    assert tta.parse_modes(["soup"]) == ["soup"]
    # Soup model is virtual checkpoint index n_checkpoints, identity only.
    req = tta.required_transforms(["soup"], 2)
    assert req == {2: [(0, False)]}
    with pytest.raises(ValueError):
        tta.required_transforms(["soup"], 1)
    assert tta.forwards_per_tile("soup", 2) == 1

    def const(v):
        return torch.full((2, 2), float(v))

    probs = {
        0: {(0, False): const(0)},
        1: {(0, False): const(100)},
        2: {(0, False): const(42)},  # soup model's own prediction
    }
    assert torch.equal(tta.combine_mode_prob("soup", probs, 2), const(42))


def test_average_state_dicts_and_mismatch():
    a = {"w": torch.tensor([[2.0, 4.0]]), "n": torch.tensor(3)}
    b = {"w": torch.tensor([[4.0, 8.0]]), "n": torch.tensor(5)}
    avg = tta.average_state_dicts([a, b])
    assert torch.equal(avg["w"], torch.tensor([[3.0, 6.0]]))
    assert int(avg["n"]) == 3  # non-float tensors taken from first

    with pytest.raises(ValueError):
        tta.average_state_dicts([a, {"w": torch.zeros(1, 3), "n": torch.tensor(1)}])
    with pytest.raises(ValueError):
        tta.average_state_dicts([a, {"other": torch.zeros(1, 2)}])
    with pytest.raises(ValueError):
        tta.average_state_dicts([a])


def test_build_model_for_checkpoint_factory():
    # MultiTaskUNet path (historic behaviour).
    m = tta.build_model_for_checkpoint(
        {"config": {"model": {"name": "multi_task_unet", "base_channels": 32}}},
        {"base_channels": 32},
        torch.device("cpu"),
    )
    assert type(m).__name__ == "MultiTaskUNet"

    # ResUNet34 path: merged config forces pretrained=False (no download),
    # even though the checkpoint config says pretrained=True.
    r = tta.build_model_for_checkpoint(
        {"config": {"model": {"name": "resunet34", "pretrained": True, "base_channels": 32}}},
        {"name": "multi_task_unet"},
        torch.device("cpu"),
    )
    assert type(r).__name__ == "ResUNet34"
    assert r.pretrained_loaded is False
