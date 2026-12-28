import pytest
import torch

from roadseg.model import MultiTaskUNet
from roadseg.model_resunet import ResUNet34, build_model
from roadseg.model_smp import SMPUNet


def test_smp_unet_build_and_forward_cpu_tiny():
    model = build_model(
        {"name": "smp_unet", "encoder_name": "tu-convnext_tiny", "pretrained": False}
    )
    assert isinstance(model, SMPUNet)
    assert model.pretrained_loaded is False
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert set(out) == {"centerline_logits", "road_logits"}
    assert out["centerline_logits"].shape == (1, 1, 64, 64)
    assert out["road_logits"].shape == (1, 1, 64, 64)


def test_smp_suffix_dispatch():
    model = build_model({"name": "smp_convnext_tiny", "pretrained": False})
    assert isinstance(model, SMPUNet)
    assert model.encoder_name == "tu-convnext_tiny"


def test_existing_names_still_dispatch():
    unet = build_model({"name": "multi_task_unet", "base_channels": 8})
    assert isinstance(unet, MultiTaskUNet)
    res = build_model({"name": "resunet34", "pretrained": False, "base_channels": 8})
    assert isinstance(res, ResUNet34)
    assert res.pretrained_loaded is False


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="Unknown model.name"):
        build_model({"name": "not_a_model"})


def test_smp_unet_without_encoder_name_raises():
    with pytest.raises(ValueError, match="encoder_name"):
        build_model({"name": "smp_unet", "pretrained": False})
