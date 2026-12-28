"""Unit tests for tools/predict.py::predict_prob_tta (CPU, mock model)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


predict_tool = _load_module("predict_tool", ROOT / "tools" / "predict.py")
tta = _load_module("evaluate_tta_ensemble", ROOT / "tools" / "evaluate_tta_ensemble.py")


def _pattern() -> torch.Tensor:
    # Fixed, asymmetric, input-independent centreline logits [1, 1, 8, 8].
    return ((torch.arange(64, dtype=torch.float32).reshape(8, 8) - 32.0) / 10.0).reshape(1, 1, 8, 8)


class _FixedPatternModel(torch.nn.Module):
    def __init__(self, pattern: torch.Tensor):
        super().__init__()
        self.register_buffer("pattern", pattern)

    def forward(self, x):
        logits = self.pattern.to(device=x.device, dtype=x.dtype)
        return {"centerline_logits": logits.expand(x.shape[0], -1, -1, -1).contiguous()}


def _expected_averaged(pattern: torch.Tensor, combos) -> np.ndarray:
    prob = torch.sigmoid(pattern)
    invs = [tta.apply_spatial_inverse(prob, k, flip)[0, 0] for (k, flip) in combos]
    return torch.stack(invs).mean(0).numpy()


def test_predict_prob_tta_none_equals_sigmoid_pattern():
    pattern = _pattern()
    model = _FixedPatternModel(pattern)
    x = torch.zeros(1, 3, 8, 8)
    got = predict_tool.predict_prob_tta(model, x, "none")
    expected = torch.sigmoid(pattern)[0, 0].numpy()
    assert got.shape == (8, 8)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "tta_name,combos",
    [("c4", tta.C4_COMBOS), ("d4", tta.D4_COMBOS)],
)
def test_predict_prob_tta_averages_inverse_transformed_probs(tta_name, combos):
    pattern = _pattern()
    model = _FixedPatternModel(pattern)
    x = torch.zeros(1, 3, 8, 8)
    got = predict_tool.predict_prob_tta(model, x, tta_name)
    expected = _expected_averaged(pattern, combos)
    assert got.shape == (8, 8)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_predict_prob_tta_unknown_raises():
    model = _FixedPatternModel(_pattern())
    x = torch.zeros(1, 3, 8, 8)
    with pytest.raises(ValueError, match="unknown tta"):
        predict_tool.predict_prob_tta(model, x, "bogus")


def test_build_postprocess_kwargs_defaults():
    got = predict_tool.build_postprocess_kwargs({}, orientation=None, use_directional_nms=False)
    expected = {
        "low_threshold": 0.20,
        "high_threshold": 0.45,
        "orientation": None,
        "min_component_pixels": 0,
        "min_line_length_m": 0.0,
        "use_directional_nms": False,
        "min_orientation_norm": 0.2,
        "simplify_px": 0.0,
        "preserve_junction_links": False,
        "diagonal_suppression": False,
        "min_skeleton_component_px": 0,
        "segment_confidence_min_mean_prob": 0.0,
        "segment_confidence_min_prob": 0.0,
    }
    assert got == expected
    assert got["orientation"] is None
    assert type(got["low_threshold"]) is float
    assert type(got["high_threshold"]) is float
    assert type(got["min_component_pixels"]) is int
    assert type(got["min_line_length_m"]) is float
    assert type(got["use_directional_nms"]) is bool
    assert type(got["min_orientation_norm"]) is float
    assert type(got["simplify_px"]) is float
    assert type(got["preserve_junction_links"]) is bool
    assert type(got["diagonal_suppression"]) is bool
    assert type(got["min_skeleton_component_px"]) is int
    assert type(got["segment_confidence_min_mean_prob"]) is float
    assert type(got["segment_confidence_min_prob"]) is float


def test_build_postprocess_kwargs_erec_values():
    sentinel = object()
    pp = {
        "low_threshold": 0.20,
        "high_threshold": 0.35,
        "min_component_pixels": 0,
        "min_line_length_m": 2.0,
        "orientation_min_norm": 0.20,
        "simplify_px": 0.0,
        "preserve_junction_links": True,
        "diagonal_suppression": True,
        "min_skeleton_component_px": 12,
        "segment_confidence_min_mean_prob": 0.35,
        "segment_confidence_min_prob": 0.25,
    }
    got = predict_tool.build_postprocess_kwargs(pp, orientation=sentinel, use_directional_nms=True)
    assert got["low_threshold"] == 0.20 and type(got["low_threshold"]) is float
    assert got["high_threshold"] == 0.35 and type(got["high_threshold"]) is float
    assert got["orientation"] is sentinel
    assert got["min_component_pixels"] == 0 and type(got["min_component_pixels"]) is int
    assert got["min_line_length_m"] == 2.0 and type(got["min_line_length_m"]) is float
    assert got["use_directional_nms"] is True and type(got["use_directional_nms"]) is bool
    assert got["min_orientation_norm"] == 0.20 and type(got["min_orientation_norm"]) is float
    assert got["simplify_px"] == 0.0 and type(got["simplify_px"]) is float
    assert got["preserve_junction_links"] is True and type(got["preserve_junction_links"]) is bool
    assert got["diagonal_suppression"] is True and type(got["diagonal_suppression"]) is bool
    assert got["min_skeleton_component_px"] == 12 and type(got["min_skeleton_component_px"]) is int
    assert got["segment_confidence_min_mean_prob"] == 0.35 and type(got["segment_confidence_min_mean_prob"]) is float
    assert got["segment_confidence_min_prob"] == 0.25 and type(got["segment_confidence_min_prob"]) is float


def test_build_postprocess_kwargs_keys_match_probability_to_geometry_signature():
    import inspect

    params = inspect.signature(predict_tool.probability_to_geometry).parameters
    got = predict_tool.build_postprocess_kwargs({}, orientation=None, use_directional_nms=False)
    assert set(got.keys()) <= set(params.keys())


def test_build_postprocess_kwargs_none_pp_defaults():
    got = predict_tool.build_postprocess_kwargs(None, orientation=None, use_directional_nms=False)
    expected = {
        "low_threshold": 0.20,
        "high_threshold": 0.45,
        "orientation": None,
        "min_component_pixels": 0,
        "min_line_length_m": 0.0,
        "use_directional_nms": False,
        "min_orientation_norm": 0.2,
        "simplify_px": 0.0,
        "preserve_junction_links": False,
        "diagonal_suppression": False,
        "min_skeleton_component_px": 0,
        "segment_confidence_min_mean_prob": 0.0,
        "segment_confidence_min_prob": 0.0,
    }
    assert got == expected
    assert got["orientation"] is None
