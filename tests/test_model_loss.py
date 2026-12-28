import torch
from roadseg.model import MultiTaskUNet
from roadseg.losses import MultiTaskLoss


def test_model_output_shapes_and_loss_finite():
    model = MultiTaskUNet(base_channels=8)
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out["centerline_logits"].shape == (2, 1, 64, 64)
    assert out["road_logits"].shape == (2, 1, 64, 64)
    assert out["orientation"].shape == (2, 2, 64, 64)
    batch = {
        "heatmap": torch.zeros(2, 1, 64, 64),
        "road_support": torch.zeros(2, 1, 64, 64),
        "orientation": torch.zeros(2, 2, 64, 64),
        "orientation_mask": torch.zeros(2, 1, 64, 64),
        "presence": torch.zeros(2),
    }
    loss = MultiTaskLoss(cldice_weight=0.1, orientation_weight=0.1, presence_weight=0.1)(out, batch)
    assert torch.isfinite(loss["total"])
