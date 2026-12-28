"""Rasterise vector centrelines into metric-aware multi-task targets.

Assumption: input geometry coordinates are already in original tile pixel space.
Verify this against real training images before using targets for training.
"""
from __future__ import annotations

import math
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry.base import BaseGeometry

from .geometry import iter_lines


def _line_segments(geom: BaseGeometry):
    for line in iter_lines(geom):
        coords = np.asarray(line.coords, dtype=np.float64)[:, :2]
        for p0, p1 in zip(coords[:-1], coords[1:]):
            if np.linalg.norm(p1 - p0) > 1e-8:
                yield p0, p1


def build_targets(
    geom: BaseGeometry,
    height: int,
    width: int,
    metres_per_pixel: float,
    sigma_m: float = 0.75,
    support_radius_m: float = 1.0,
    orientation_radius_m: float = 1.0,
    orientation_concentration_threshold: float = 0.55,
) -> dict[str, np.ndarray]:
    """Create centreline, Gaussian, support-band and orientation targets.

    Returns float32 arrays with shapes [H,W], [H,W], [H,W], [2,H,W], [H,W].
    A support band is a centreline neighbourhood, not a measured road-surface mask.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if not np.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("metres_per_pixel must be a finite positive number")
    if sigma_m <= 0 or support_radius_m < 0 or orientation_radius_m < 0:
        raise ValueError("sigma_m must be > 0 and radii must be >= 0")

    centerline = np.zeros((height, width), dtype=np.uint8)
    segments = list(_line_segments(geom))
    for p0, p1 in segments:
        a = tuple(np.rint(p0).astype(int).tolist())
        b = tuple(np.rint(p1).astype(int).tolist())
        cv2.line(centerline, a, b, color=1, thickness=1, lineType=cv2.LINE_8)

    if np.any(centerline):
        # Distance is measured in metres, with image row/column spacing both mpp.
        dist_m = distance_transform_edt(centerline == 0, sampling=(metres_per_pixel, metres_per_pixel))
        heatmap = np.exp(-0.5 * np.square(dist_m / sigma_m)).astype(np.float32)
        support = (dist_m <= support_radius_m).astype(np.float32)
    else:
        heatmap = np.zeros((height, width), dtype=np.float32)
        support = np.zeros((height, width), dtype=np.float32)

    # Accumulate double-angle vectors in a physical neighbourhood around each segment.
    sum_sin = np.zeros((height, width), dtype=np.float32)
    sum_cos = np.zeros((height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.float32)
    thickness = max(1, int(round(2.0 * orientation_radius_m / metres_per_pixel)) + 1)
    for p0, p1 in segments:
        dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        theta = math.atan2(dy, dx)
        s2, c2 = math.sin(2.0 * theta), math.cos(2.0 * theta)
        a = tuple(np.rint(p0).astype(int).tolist())
        b = tuple(np.rint(p1).astype(int).tolist())
        # Draw into a temporary mask, then accumulate. Drawing directly into the
        # accumulator would overwrite previous segment directions at crossings.
        segment_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.line(segment_mask, a, b, color=1, thickness=thickness, lineType=cv2.LINE_8)
        active = segment_mask.astype(bool)
        sum_sin[active] += s2
        sum_cos[active] += c2
        count[active] += 1.0

    magnitude = np.sqrt(sum_sin * sum_sin + sum_cos * sum_cos)
    concentration = np.divide(magnitude, count, out=np.zeros_like(magnitude), where=count > 0)
    orientation = np.zeros((2, height, width), dtype=np.float32)
    valid = (count > 0) & (concentration >= orientation_concentration_threshold) & (magnitude > 1e-6)
    orientation[0, valid] = sum_sin[valid] / magnitude[valid]
    orientation[1, valid] = sum_cos[valid] / magnitude[valid]
    orientation_mask = valid.astype(np.float32)

    return {
        "centerline": centerline.astype(np.float32),
        "heatmap": heatmap,
        "road_support": support,
        "orientation": orientation,
        "orientation_mask": orientation_mask,
        "presence": np.asarray(float(bool(segments)), dtype=np.float32),
    }
