"""Full-path (probability -> WKT -> raster -> buffered counts) proxy evaluation.

This is a *local pixelised proxy*, not the official competition scorer.
It exercises the exact submission path in miniature: a probability map is
converted to skeleton geometry, serialised to WKT, parsed back, rasterised
with the same centreline rasterisation used for training targets, and then
scored with :func:`roadseg.metrics.buffered_centerline_counts`.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import MultiLineString
from shapely.geometry.base import BaseGeometry

from .geometry import iter_lines, parse_wkt_geometry
from .metrics import BufferedCounts, buffered_centerline_counts
from .postprocess import geometry_to_wkt, probability_to_geometry


def rasterize_centerline(geom: BaseGeometry, height: int, width: int) -> np.ndarray:
    """Rasterise line geometry to a uint8 centreline mask of shape [H, W].

    Mirrors ``roadseg.targets.build_targets`` centreline drawing exactly:
    segments shorter than ``1e-8`` px are skipped, endpoints are rounded
    with ``np.rint``, and lines are drawn with ``cv2.line`` thickness 1,
    ``LINE_8`` and colour 1. Empty geometry yields an all-zero mask.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    centerline = np.zeros((height, width), dtype=np.uint8)
    for line in iter_lines(geom):
        coords = np.asarray(line.coords, dtype=np.float64)[:, :2]
        for p0, p1 in zip(coords[:-1], coords[1:]):
            if np.linalg.norm(p1 - p0) <= 1e-8:
                continue
            a = tuple(np.rint(p0).astype(int).tolist())
            b = tuple(np.rint(p1).astype(int).tolist())
            cv2.line(centerline, a, b, color=1, thickness=1, lineType=cv2.LINE_8)
    return centerline


def score_fullpath(
    probability: np.ndarray,
    reference_mask: np.ndarray,
    mpp: float,
    *,
    low: float,
    high: float,
    min_component_pixels: int = 0,
    min_line_length_m: float = 0.0,
    tolerance_m: float = 1.0,
    simplify_px: float = 0.0,
    preserve_junction_links: bool = False,
    diagonal_suppression: bool = False,
    min_skeleton_component_px: int = 0,
    segment_confidence_min_mean_prob: float = 0.0,
    segment_confidence_min_prob: float = 0.0,
) -> tuple[BufferedCounts, MultiLineString, dict]:
    """Score a probability map through the WKT round-trip (local proxy).

    Steps: ``probability_to_geometry`` (skeleton only,
    ``use_directional_nms=False``) -> ``geometry_to_wkt`` ->
    ``parse_wkt_geometry`` -> :func:`rasterize_centerline` ->
    ``buffered_centerline_counts`` (tolerance ``tolerance_m`` metres).

    Returns ``(counts, parsed_geometry, stats)`` where ``stats`` has keys
    ``n_lines``, ``total_length_m`` (Shapely length * metres_per_pixel),
    ``n_short_fragments`` (LineStrings shorter than 3 m) and ``wkt_bytes``
    (UTF-8 length of the WKT round-trip string).

    ``preserve_junction_links`` (default ``False``, legacy behaviour) is
    forwarded to ``probability_to_geometry``. ``diagonal_suppression``
    (default ``False``) and ``min_skeleton_component_px`` (default ``0``,
    disabled; skeleton-component filter applied after thinning) are
    likewise forwarded. Segment-confidence thresholds (default ``0.0``, disabled) are likewise forwarded.
    """
    prob = np.asarray(probability)
    ref = np.asarray(reference_mask)
    if prob.ndim != 2:
        raise ValueError("probability must be [H,W]")
    if ref.shape != prob.shape:
        raise ValueError("reference_mask must have the same shape as probability")
    if not np.isfinite(mpp) or mpp <= 0:
        raise ValueError("metres_per_pixel must be finite and positive")
    if not np.isfinite(simplify_px) or simplify_px < 0:
        raise ValueError("simplify_px must be finite and >= 0")
    height, width = prob.shape

    geom = probability_to_geometry(
        prob,
        float(mpp),
        low_threshold=float(low),
        high_threshold=float(high),
        orientation=None,
        min_component_pixels=int(min_component_pixels),
        min_line_length_m=float(min_line_length_m),
        use_directional_nms=False,
        simplify_px=float(simplify_px),
        preserve_junction_links=preserve_junction_links,
        diagonal_suppression=diagonal_suppression,
        min_skeleton_component_px=int(min_skeleton_component_px),
        segment_confidence_min_mean_prob=float(segment_confidence_min_mean_prob),
        segment_confidence_min_prob=float(segment_confidence_min_prob),
    )
    wkt_text = geometry_to_wkt(geom)
    parsed = parse_wkt_geometry(wkt_text)
    # parse_wkt_geometry may return a MultiLineString (possibly empty);
    # normalise whatever line types round-trip to a MultiLineString.
    if isinstance(parsed, MultiLineString):
        parsed_multi = parsed
    elif parsed.is_empty:
        parsed_multi = MultiLineString([])
    else:
        lines = [[(float(x), float(y)) for x, y, *_ in line.coords] for line in iter_lines(parsed)]
        parsed_multi = MultiLineString(lines)

    pred_mask = rasterize_centerline(parsed_multi, height, width) != 0
    counts = buffered_centerline_counts(
        pred_mask, ref.astype(bool), float(mpp), tolerance_m=float(tolerance_m)
    )

    lines = list(parsed_multi.geoms) if not parsed_multi.is_empty else []
    n_short = sum(1 for line in lines if line.length * float(mpp) < 3.0)
    stats = {
        "n_lines": int(len(lines)),
        "total_length_m": float(parsed_multi.length * float(mpp)),
        "n_short_fragments": int(n_short),
        "wkt_bytes": int(len(wkt_text.encode("utf-8"))),
    }
    return counts, parsed_multi, stats
