import torch
from roadseg.augment import apply_d4


def test_quarter_turn_updates_double_angle_orientation():
    sample = {
        "image": torch.zeros(3, 8, 8),
        "orientation": torch.zeros(2, 8, 8),
        "orientation_mask": torch.ones(1, 8, 8),
    }
    sample["orientation"][1] = 1.0  # horizontal undirected tangent
    out = apply_d4(sample, rotations=1)
    assert torch.all(out["orientation"][1] == -1.0)
    assert torch.all(out["orientation"][0] == 0.0)


def test_horizontal_reflection_updates_sine_component():
    sample = {"orientation": torch.zeros(2, 8, 8)}
    sample["orientation"][0] = 1.0
    sample["orientation"][1] = 0.0
    out = apply_d4(sample, rotations=0, reflect_horizontal=True)
    assert torch.all(out["orientation"][0] == -1.0)
    assert torch.all(out["orientation"][1] == 0.0)
