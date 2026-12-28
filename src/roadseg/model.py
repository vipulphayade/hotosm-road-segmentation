"""Small multi-task U-Net baseline for pipeline verification."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MultiTaskUNet(nn.Module):
    """U-Net with centreline, support, orientation and presence heads."""
    def __init__(self, in_channels: int = 3, base_channels: int = 32, orientation_head: bool = True, presence_head: bool = True):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 8, c * 16)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.dec4 = ConvBlock(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.centerline_head = nn.Conv2d(c, 1, 1)
        self.road_head = nn.Conv2d(c, 1, 1)
        self.orientation_head_enabled = orientation_head
        self.presence_head_enabled = presence_head
        self.orientation_head = nn.Conv2d(c, 2, 1) if orientation_head else None
        self.presence_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c * 16, 1)) if presence_head else None

    @staticmethod
    def _up(x, skip, layer, decoder):
        x = layer(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return decoder(torch.cat([skip, x], dim=1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self._up(b, e4, self.up4, self.dec4)
        d3 = self._up(d4, e3, self.up3, self.dec3)
        d2 = self._up(d3, e2, self.up2, self.dec2)
        d1 = self._up(d2, e1, self.up1, self.dec1)
        output = {
            "centerline_logits": self.centerline_head(d1),
            "road_logits": self.road_head(d1),
        }
        if self.orientation_head is not None:
            output["orientation"] = self.orientation_head(d1)
        if self.presence_head is not None:
            output["presence_logit"] = self.presence_head(b).squeeze(1)
        return output
