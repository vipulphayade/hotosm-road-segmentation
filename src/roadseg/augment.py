"""Exact square-tile D4 augmentation with orientation-vector updates."""
from __future__ import annotations
import torch


def apply_d4(sample: dict, rotations: int = 0, reflect_horizontal: bool = False) -> dict:
    """Apply k CCW quarter-turns and optional left-right reflection.

    Spatial tensors are expected to use [..., H, W]. For the double-angle
    orientation representation `(sin(2θ), cos(2θ))`, a quarter-turn negates
    both components; a horizontal reflection negates the sine component only.
    The function returns a new mapping and leaves scalar metadata unchanged.
    """
    k = int(rotations) % 4
    result = dict(sample)
    spatial_keys = {
        "image", "centerline", "heatmap", "road_support",
        "orientation", "orientation_mask",
    }
    for key in spatial_keys:
        value = result.get(key)
        if not torch.is_tensor(value):
            continue
        if value.shape[-2] != value.shape[-1] and k % 2:
            raise ValueError("90-degree D4 rotations require square tiles")
        if k:
            result[key] = torch.rot90(value, k=k, dims=(-2, -1)).contiguous()
    if "orientation" in result and torch.is_tensor(result["orientation"]) and k % 2:
        result["orientation"] = -result["orientation"]
    if reflect_horizontal:
        for key in spatial_keys:
            value = result.get(key)
            if torch.is_tensor(value):
                result[key] = torch.flip(value, dims=(-1,)).contiguous()
        if "orientation" in result and torch.is_tensor(result["orientation"]):
            orient = result["orientation"].clone()
            orient[..., 0, :, :] *= -1.0
            result["orientation"] = orient
    return result
