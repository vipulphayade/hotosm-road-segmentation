"""Segmentation Models PyTorch (SMP) U-Net wrapper.

Output contract matches ``MultiTaskUNet``/``ResUNet34`` for the heads used by
the baseline losses: a dict with ``centerline_logits`` [B,1,H,W] and
``road_logits`` [B,1,H,W]. No orientation/presence keys are produced (the
baseline loss weights for those terms are 0, and ``MultiTaskLoss`` only
requires those keys when the corresponding weight is > 0).

``pretrained=True`` requests ImageNet encoder weights and may download them
on first construction; set ``TORCH_HOME``/``HF_HOME`` to a cache directory
(e.g. on a non-system drive) to control where they are stored. For
checkpoint loading, construct with ``pretrained=False`` and let the
checkpoint ``state_dict`` be the source of truth.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn


class SMPUNet(nn.Module):
    def __init__(self, encoder_name: str, pretrained: bool = True, in_channels: int = 3):
        super().__init__()
        self.encoder_name = str(encoder_name)
        self.pretrained_loaded = bool(pretrained)
        # SMP 0.6.0: for timm-universal ('tu-') encoders the pretrained variant is
        # encoded in the name suffix (e.g. 'tu-convnext_tiny.fb_in1k'); passing the
        # legacy string 'imagenet' warns and falls back to the timm default tag
        # (for convnext_tiny that default is in12k_ft_in1k, NOT fb_in1k). Use True
        # for tu- encoders so the suffix tag is honoured exactly.
        _weights = True if self.encoder_name.startswith("tu-") else "imagenet"
        self.net = smp.Unet(
            encoder_name=self.encoder_name,
            encoder_weights=_weights if pretrained else None,
            in_channels=int(in_channels),
            classes=2,
        )

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        return {
            "centerline_logits": out[:, 0:1],
            "road_logits": out[:, 1:2],
        }


__all__ = ["SMPUNet"]
