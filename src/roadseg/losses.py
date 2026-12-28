"""Multi-task losses; keep experimental terms configurable."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, prob.ndim))
    intersection = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * intersection + eps) / (denom + eps)).mean()


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_skeletonize(img: torch.Tensor, iterations: int = 8) -> torch.Tensor:
    img = img.clamp(0.0, 1.0)
    opened = _soft_dilate(_soft_erode(img))
    skel = F.relu(img - opened)
    for _ in range(max(0, iterations - 1)):
        img = _soft_erode(img)
        opened = _soft_dilate(_soft_erode(img))
        delta = F.relu(img - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(prob: torch.Tensor, target: torch.Tensor, iterations: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """Soft clDice loss for binary-like tubular/support masks."""
    skel_pred = _soft_skeletonize(prob, iterations)
    skel_true = _soft_skeletonize(target, iterations)
    dims = tuple(range(1, prob.ndim))
    tprec = ((skel_pred * target).sum(dim=dims) + eps) / (skel_pred.sum(dim=dims) + eps)
    tsens = ((skel_true * prob).sum(dim=dims) + eps) / (skel_true.sum(dim=dims) + eps)
    score = (2.0 * tprec * tsens + eps) / (tprec + tsens + eps)
    return (1.0 - score).mean()


def masked_orientation_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = F.normalize(pred, p=2, dim=1, eps=eps)
    target = F.normalize(target, p=2, dim=1, eps=eps)
    cosine = (pred * target).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    weighted = (1.0 - cosine) * mask
    return weighted.sum() / mask.sum().clamp_min(1.0)


class MultiTaskLoss:
    def __init__(self, heatmap_weight=1.0, support_weight=1.0, cldice_weight=0.0, orientation_weight=0.0, presence_weight=0.0, cldice_iterations=8):
        self.heatmap_weight = float(heatmap_weight)
        self.support_weight = float(support_weight)
        self.cldice_weight = float(cldice_weight)
        self.orientation_weight = float(orientation_weight)
        self.presence_weight = float(presence_weight)
        self.cldice_iterations = int(cldice_iterations)

    def __call__(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        losses = {}
        heat_prob = torch.sigmoid(outputs["centerline_logits"])
        losses["heatmap"] = F.smooth_l1_loss(heat_prob, batch["heatmap"])

        road_prob = torch.sigmoid(outputs["road_logits"])
        road_bce = F.binary_cross_entropy_with_logits(outputs["road_logits"], batch["road_support"])
        road_dice = dice_loss(road_prob, batch["road_support"])
        losses["support"] = road_bce + road_dice

        total = self.heatmap_weight * losses["heatmap"] + self.support_weight * losses["support"]
        if self.cldice_weight > 0:
            losses["cldice"] = cldice_loss(road_prob, batch["road_support"], self.cldice_iterations)
            total = total + self.cldice_weight * losses["cldice"]
        if self.orientation_weight > 0 and "orientation" in outputs:
            losses["orientation"] = masked_orientation_loss(
                outputs["orientation"], batch["orientation"], batch["orientation_mask"]
            )
            total = total + self.orientation_weight * losses["orientation"]
        if self.presence_weight > 0 and "presence_logit" in outputs:
            losses["presence"] = F.binary_cross_entropy_with_logits(outputs["presence_logit"], batch["presence"])
            total = total + self.presence_weight * losses["presence"]
        losses["total"] = total
        return losses
