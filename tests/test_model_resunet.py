import pytest
import torch

from roadseg.model import MultiTaskUNet
from roadseg.model_resunet import ResUNet34, build_model


def test_resunet34_forward_shapes_cpu_tiny():
    model = ResUNet34(pretrained=False, base_channels=8)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out["centerline_logits"].shape == (2, 1, 64, 64)
    assert out["road_logits"].shape == (2, 1, 64, 64)
    assert out["orientation"].shape == (2, 2, 64, 64)
    assert out["presence_logit"].shape == (2,)
    assert model.pretrained_loaded is False


def test_resunet34_optional_heads_omitted():
    model = ResUNet34(pretrained=False, base_channels=8, orientation_head=False, presence_head=False)
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert set(out) == {"centerline_logits", "road_logits"}


def test_resunet34_rejects_non_3channel_input():
    with pytest.raises(ValueError, match="3-channel"):
        ResUNet34(in_channels=1, pretrained=False, base_channels=8)


def test_factory_dispatches_both_names():
    unet = build_model({"name": "multi_task_unet", "base_channels": 8})
    assert isinstance(unet, MultiTaskUNet)
    res = build_model({"name": "resunet34", "pretrained": False, "base_channels": 8})
    assert isinstance(res, ResUNet34)
    assert res.pretrained_loaded is False
    # Default name is the baseline architecture (old configs without `name`).
    assert isinstance(build_model({"base_channels": 8}), MultiTaskUNet)
    with pytest.raises(ValueError, match="Unknown model.name"):
        build_model({"name": "not_a_model"})


def test_resunet34_pretrained_construction_or_skip():
    # Real pretrained load is verified outside this fast test suite (weights
    # download); here, skip with reason only if the download truly fails.
    try:
        model = ResUNet34(pretrained=True, base_channels=8)
    except Exception as exc:
        pytest.skip(f"pretrained ResNet34 weights unavailable/download failed: {exc}")
    assert model.pretrained_loaded is True
