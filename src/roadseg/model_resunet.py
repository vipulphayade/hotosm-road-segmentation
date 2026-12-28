"""ResNet-34 encoder U-Net with the same output contract as ``MultiTaskUNet``.

Encoder (torchvision ``resnet34``): conv1(64, stride 2) -> bn1 -> relu ->
maxpool (stride 2), then layer1(64, /4), layer2(128, /8), layer3(256, /16)
and layer4(512, /32, bottleneck). Decoder widths scale with ``base_channels``:
with the default 32 they are 256 -> 128 -> 64 -> 32 (plus a final 32-wide
block at full resolution using the stride-2 stem feature as skip). Decoder
blocks reuse :class:`roadseg.model.ConvBlock` (GroupNorm + SiLU).

Pretrained handling is explicit: ``pretrained=True`` requests
``ResNet34_Weights.IMAGENET1K_V1`` (~83 MB from download.pytorch.org, openly
available). If that download/construction fails this raises by default
(``allow_unpretrained_fallback=False``) rather than silently training from
scratch while claiming to be pretrained; set the fallback flag only to opt
into a loudly-recorded ``weights=None`` construction (see the
``pretrained_loaded`` attribute, which is False in that case).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import ConvBlock, MultiTaskUNet

PRETRAINED_WEIGHTS_NAME = "ResNet34_Weights.IMAGENET1K_V1"


class ResUNet34(nn.Module):
    """U-Net with a torchvision ResNet-34 encoder; same heads as MultiTaskUNet."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        orientation_head: bool = True,
        presence_head: bool = True,
        pretrained: bool = True,
        allow_unpretrained_fallback: bool = False,
    ):
        super().__init__()
        if int(in_channels) != 3:
            raise ValueError(
                f"ResUNet34 encoder is a 3-channel ResNet-34; got in_channels={in_channels!r}. "
                "Sampling/adapting another channel count would invalidate the pretrained stem."
            )
        base_channels = int(base_channels)
        if base_channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels}")

        encoder, self.pretrained_loaded = self._build_encoder(
            pretrained=bool(pretrained),
            allow_unpretrained_fallback=bool(allow_unpretrained_fallback),
        )
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        # fc/avgpool classifiers are intentionally discarded (not parameters here).

        # Decoder widths: base*8, base*4, base*2, base -> 256/128/64/32 at base=32.
        c = base_channels
        self.up4 = nn.ConvTranspose2d(512, c * 8, 2, stride=2)
        self.dec4 = ConvBlock(c * 8 + 256, c * 8)   # + layer3 skip (256)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 4 + 128, c * 4)   # + layer2 skip (128)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 2 + 64, c * 2)    # + layer1 skip (64)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c + 64, c)            # + stem (conv1) skip (64, /2)
        self.up0 = nn.ConvTranspose2d(c, c, 2, stride=2)
        self.dec0 = ConvBlock(c, c)

        self.centerline_head = nn.Conv2d(c, 1, 1)
        self.road_head = nn.Conv2d(c, 1, 1)
        self.orientation_head_enabled = bool(orientation_head)
        self.presence_head_enabled = bool(presence_head)
        self.orientation_head = nn.Conv2d(c, 2, 1) if orientation_head else None
        self.presence_head = (
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1))
            if presence_head else None
        )

    @staticmethod
    def _build_encoder(pretrained: bool, allow_unpretrained_fallback: bool):
        """Return (resnet34 backbone module without classifier use, weights_loaded)."""
        try:
            from torchvision.models import ResNet34_Weights, resnet34
        except Exception as exc:  # ImportError etc. -- never pretend this is pretrained.
            if pretrained and not allow_unpretrained_fallback:
                raise RuntimeError(
                    "ResUNet34(pretrained=True) requires torchvision, which could not be "
                    f"imported ({exc!r}). Install a torchvision build matching your torch "
                    "(e.g. the cu128 index for torch 2.11+cu128), or construct with "
                    "pretrained=False for random init."
                ) from exc
            raise
        if not pretrained:
            return resnet34(weights=None), False
        try:
            return resnet34(weights=ResNet34_Weights.IMAGENET1K_V1), True
        except Exception as exc:
            if not allow_unpretrained_fallback:
                raise RuntimeError(
                    f"ResUNet34(pretrained=True) failed to load {PRETRAINED_WEIGHTS_NAME} "
                    f"({exc!r}). Refusing to silently fall back to random weights: pass "
                    "pretrained=False for explicit random init, or "
                    "allow_unpretrained_fallback=True to opt into weights=None (the model "
                    "will then record pretrained_loaded=False)."
                ) from exc
            return resnet34(weights=None), False

    @staticmethod
    def _up(x, skip, layer, decoder):
        x = layer(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return decoder(torch.cat([skip, x], dim=1))

    def forward(self, x):
        input_hw = x.shape[-2:]
        stem = self.relu(self.bn1(self.conv1(x)))        # 64, /2
        e1 = self.layer1(self.maxpool(stem))             # 64, /4
        e2 = self.layer2(e1)                             # 128, /8
        e3 = self.layer3(e2)                             # 256, /16
        b = self.layer4(e3)                              # 512, /32 bottleneck
        d4 = self._up(b, e3, self.up4, self.dec4)        # c*8, /16
        d3 = self._up(d4, e2, self.up3, self.dec3)       # c*4, /8
        d2 = self._up(d3, e1, self.up2, self.dec2)       # c*2, /4
        d1 = self._up(d2, stem, self.up1, self.dec1)     # c, /2
        d0 = self.dec0(self.up0(d1))                     # c, /1
        if d0.shape[-2:] != input_hw:
            d0 = F.interpolate(d0, size=input_hw, mode="bilinear", align_corners=False)
        output = {
            "centerline_logits": self.centerline_head(d0),
            "road_logits": self.road_head(d0),
        }
        if self.orientation_head is not None:
            output["orientation"] = self.orientation_head(d0)
        if self.presence_head is not None:
            output["presence_logit"] = self.presence_head(b).squeeze(1)
        return output


def build_model(model_cfg: dict):
    """Construct a model from a ``model:`` config section.

    ``name: multi_task_unet`` (default) -> :class:`MultiTaskUNet` (no torchvision
    import needed for this branch at runtime beyond module import; torchvision is
    only imported lazily inside the ResUNet34 branch). ``name: resunet34`` ->
    :class:`ResUNet34` with ``pretrained`` defaulting to True. Unknown names raise
    so a typo cannot silently train the wrong architecture. For checkpoint
    loading, callers pass a merged config with ``pretrained: False`` (the
    checkpoint state_dict is then the source of truth; no hidden download).
    """
    cfg = dict(model_cfg or {})
    name = str(cfg.get("name", "multi_task_unet") or "multi_task_unet").strip().lower()
    if name == "smp_unet" or name.startswith("smp_"):
        from .model_smp import SMPUNet

        suffix_map = {
            "smp_convnext_tiny": "tu-convnext_tiny",
            "smp_convnext_t": "tu-convnext_tiny",
            "smp_efficientnet_b4": "efficientnet-b4",
            "smp_hrnet_w18": "tu-hrnet_w18",
        }
        encoder_name = cfg.get("encoder_name") or suffix_map.get(name)
        if encoder_name is None:
            raise ValueError(
                f"model.name {name!r} requires model.encoder_name (or a known "
                f"smp_<backbone> suffix: {sorted(suffix_map)}); got encoder_name=None."
            )
        return SMPUNet(
            encoder_name=str(encoder_name),
            pretrained=bool(cfg.get("pretrained", True)),
            in_channels=int(cfg.get("in_channels", 3)),
        )
    if name in {"multi_task_unet", "multitask_unet", "unet"}:
        return MultiTaskUNet(
            in_channels=int(cfg.get("in_channels", 3)),
            base_channels=int(cfg.get("base_channels", 32)),
            orientation_head=bool(cfg.get("orientation_head", True)),
            presence_head=bool(cfg.get("presence_head", True)),
        )
    if name in {"resunet34", "res_unet34", "resnet34_unet"}:
        return ResUNet34(
            in_channels=int(cfg.get("in_channels", 3)),
            base_channels=int(cfg.get("base_channels", 32)),
            orientation_head=bool(cfg.get("orientation_head", True)),
            presence_head=bool(cfg.get("presence_head", True)),
            pretrained=bool(cfg.get("pretrained", True)),
            allow_unpretrained_fallback=bool(cfg.get("pretrained_fallback", False)),
        )
    raise ValueError(
        f"Unknown model.name {name!r}; expected 'multi_task_unet' or 'resunet34' "
        f"(or 'smp_unet'/'smp_<backbone>' with model.encoder_name)."
    )


__all__ = ["PRETRAINED_WEIGHTS_NAME", "ResUNet34", "build_model"]
