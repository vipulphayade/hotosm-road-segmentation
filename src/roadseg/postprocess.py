"""Baseline probability-map to centreline geometry post-processing."""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
from scipy.ndimage import label, map_coordinates
from shapely.geometry import LineString, MultiLineString
from skimage.morphology import remove_small_objects, skeletonize

from .geometry import to_wkt_multilinestring


def directional_non_max_suppression(probability: np.ndarray, orientation: np.ndarray, min_orientation_norm: float = 0.2) -> np.ndarray:
    """Suppress non-maxima across the predicted road tangent direction.

    `orientation` is [2,H,W] in (sin(2θ), cos(2θ)) channel order.
    Sampling is along the normal, with bilinear interpolation. Low-norm
    orientation pixels are retained conservatively rather than suppressed.
    """
    p = np.asarray(probability, dtype=np.float32)
    ori = np.asarray(orientation, dtype=np.float32)
    if p.ndim != 2 or ori.shape != (2, *p.shape):
        raise ValueError("expected probability [H,W] and orientation [2,H,W]")
    norm = np.sqrt(ori[0] ** 2 + ori[1] ** 2)
    theta = 0.5 * np.arctan2(ori[0], ori[1])
    # For tangent (cos θ, sin θ), normal in image coordinates is (-sin θ, cos θ).
    drow = np.cos(theta)
    dcol = -np.sin(theta)
    yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]].astype(np.float32)
    plus = map_coordinates(p, [yy + drow, xx + dcol], order=1, mode="constant", cval=0.0)
    minus = map_coordinates(p, [yy - drow, xx - dcol], order=1, mode="constant", cval=0.0)
    keep = (p >= plus) & (p >= minus)
    reliable = norm >= min_orientation_norm
    return np.where(reliable, p * keep, p).astype(np.float32)


def hysteresis_threshold(probability: np.ndarray, low_threshold: float, high_threshold: float) -> np.ndarray:
    if not (0 < low_threshold <= high_threshold <= 1):
        raise ValueError("thresholds must satisfy 0 < low <= high <= 1")
    p = np.asarray(probability)
    weak = p >= low_threshold
    strong = p >= high_threshold
    if not strong.any():
        return np.zeros_like(weak, dtype=bool)
    components, _ = label(weak, structure=np.ones((3, 3), dtype=np.uint8))
    strong_labels = np.unique(components[strong])
    strong_labels = strong_labels[strong_labels != 0]
    return np.isin(components, strong_labels)


def skeleton_to_multilinestring(
    skeleton: np.ndarray,
    min_line_length_px: float = 0.0,
    simplify_px: float = 0.0,
    preserve_junction_links: bool = False,
    diagonal_suppression: bool = False,
    probability: np.ndarray | None = None,
    segment_confidence_min_mean_prob: float = 0.0,
    segment_confidence_min_prob: float = 0.0,
) -> MultiLineString:
    """Trace an 8-connected skeleton pixel graph into line segments.

    Pixel coordinates are emitted as (x=column, y=row). Junction clusters can
    produce short fragments; inspect and refine on validation examples.

    ``simplify_px=0`` (default) preserves the traced vertices exactly. When
    ``simplify_px > 0``, each retained line is simplified with Shapely's
    Douglas-Peucker ``LineString.simplify(..., preserve_topology=True)``;
    lines simplified to fewer than two distinct coordinates are dropped.

    ``preserve_junction_links=True`` exempts junction<->junction segments
    (both endpoints skeleton degree >= 3) from the ``min_line_length_px``
    filter; default ``False`` preserves legacy behaviour exactly. Terminal
    (junction<->endpoint) branches are still filtered.

    ``diagonal_suppression=True`` (notebook-hint) changes the neighbour
    graph before degree/JJ determination: a diagonal neighbour
    ``(x+dx, y+dy)`` (``dx != 0`` and ``dy != 0``) is excluded when either
    orthogonal corner pixel ``(x, y+dy)`` or ``(x+dx, y)`` is a skeleton
    pixel. Orthogonal neighbours are never suppressed. Default ``False``
    keeps all 8 neighbours that are in the point set (legacy behaviour).

    Segment-confidence filter: when ``probability`` is given and either
    ``segment_confidence_min_mean_prob`` or ``segment_confidence_min_prob``
    is > 0, each traced segment is sampled at its traced skeleton pixels
    and removed only if *all* enabled thresholds fail (AND semantics:
    mean < min_mean and/or min < min_prob for the enabled checks).
    Defaults ``probability=None`` / thresholds ``0.0`` disable the filter
    and preserve legacy behaviour exactly. Junction<->junction segments
    (both endpoint degrees >= 3, regardless of ``preserve_junction_links``)
    and any segment touching the image border are always preserved under
    this filter.
    """
    if not np.isfinite(simplify_px) or simplify_px < 0:
        raise ValueError("simplify_px must be finite and >= 0")
    if not np.isfinite(segment_confidence_min_mean_prob) or not (0 <= segment_confidence_min_mean_prob <= 1):
        raise ValueError("segment_confidence_min_mean_prob must be finite and in [0, 1]")
    if not np.isfinite(segment_confidence_min_prob) or not (0 <= segment_confidence_min_prob <= 1):
        raise ValueError("segment_confidence_min_prob must be finite and in [0, 1]")
    sk = np.asarray(skeleton, dtype=bool)
    if sk.ndim != 2:
        raise ValueError("skeleton must be a 2D array")
    prob_arr = None
    if probability is not None:
        prob_arr = np.asarray(probability, dtype=float)
        if prob_arr.ndim != 2 or prob_arr.shape != sk.shape:
            raise ValueError("probability must be 2D with shape equal to skeleton shape")
    points = {(int(x), int(y)) for y, x in zip(*np.where(sk))}
    if not points:
        return MultiLineString([])

    neighbours = {}
    for x, y in points:
        ns = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q not in points:
                    continue
                if diagonal_suppression and dx != 0 and dy != 0:
                    # Notebook (row, col): exclude (row+dy, col+dx) when
                    # (row+dy, col) or (row, col+dx) is in the skeleton.
                    # Translated to (x=col, y=row): (x, y+dy) or (x+dx, y).
                    if (x, y + dy) in points or (x + dx, y) in points:
                        continue
                ns.append(q)
        neighbours[(x, y)] = ns

    visited_edges = set()
    paths = []

    def edge_key(a, b):
        return tuple(sorted((a, b)))

    def trace(start, nxt):
        path = [start, nxt]
        visited_edges.add(edge_key(start, nxt))
        prev, cur = start, nxt
        while len(neighbours[cur]) == 2:
            candidates = [q for q in neighbours[cur] if q != prev]
            if not candidates:
                break
            q = candidates[0]
            key = edge_key(cur, q)
            if key in visited_edges:
                break
            visited_edges.add(key)
            path.append(q)
            prev, cur = cur, q
        return path

    # Start walks at endpoints and junction pixels (degree != 2).
    for node in sorted(points, key=lambda p: (p[1], p[0])):
        if len(neighbours[node]) == 2:
            continue
        for nxt in neighbours[node]:
            if edge_key(node, nxt) not in visited_edges:
                paths.append(trace(node, nxt))

    # Remaining unvisited edges are loops whose every pixel has degree 2.
    for node in sorted(points, key=lambda p: (p[1], p[0])):
        for nxt in neighbours[node]:
            if edge_key(node, nxt) not in visited_edges:
                paths.append(trace(node, nxt))

    lines = []
    for path in paths:
        # Remove consecutive duplicate points (defensive).
        clean = [path[0]]
        for pt in path[1:]:
            if pt != clean[-1]:
                clean.append(pt)
        if len(clean) < 2:
            continue
        line = LineString(clean)
        deg_a = len(neighbours[clean[0]])
        deg_b = len(neighbours[clean[-1]])
        is_jj_conf = deg_a >= 3 and deg_b >= 3
        is_border = any(x == 0 or y == 0 or x == sk.shape[1] - 1 or y == sk.shape[0] - 1 for x, y in clean)
        if prob_arr is not None and (segment_confidence_min_mean_prob > 0 or segment_confidence_min_prob > 0) and not is_jj_conf and not is_border:
            vals = prob_arr[[y for x, y in clean], [x for x, y in clean]]
            conds = []
            if segment_confidence_min_mean_prob > 0:
                conds.append(float(vals.mean()) < segment_confidence_min_mean_prob)
            if segment_confidence_min_prob > 0:
                conds.append(float(vals.min()) < segment_confidence_min_prob)
            if conds and all(conds):
                continue
        is_junction_link = (
            preserve_junction_links
            and len(neighbours[clean[0]]) >= 3
            and len(neighbours[clean[-1]]) >= 3
        )
        if line.length < min_line_length_px and not is_junction_link:
            continue
        if simplify_px > 0:
            simplified = line.simplify(float(simplify_px), preserve_topology=True)
            if simplified.is_empty or simplified.geom_type != "LineString" or len(simplified.coords) < 2:
                continue
            line = simplified
        lines.append(line)
    return MultiLineString(lines) if lines else MultiLineString([])


def probability_to_geometry(
    probability: np.ndarray,
    metres_per_pixel: float,
    low_threshold: float = 0.20,
    high_threshold: float = 0.45,
    orientation: np.ndarray | None = None,
    min_component_pixels: int = 0,
    min_line_length_m: float = 0.0,
    use_directional_nms: bool = False,
    min_orientation_norm: float = 0.2,
    simplify_px: float = 0.0,
    preserve_junction_links: bool = False,
    diagonal_suppression: bool = False,
    min_skeleton_component_px: int = 0,
    segment_confidence_min_mean_prob: float = 0.0,
    segment_confidence_min_prob: float = 0.0,
) -> MultiLineString:
    """Convert a probability map to centreline geometry.

    ``preserve_junction_links`` is forwarded to
    :func:`skeleton_to_multilinestring`: when ``True``, junction<->junction
    segments (both endpoints skeleton degree >= 3) are exempt from the
    ``min_line_length_m`` filter; default ``False`` preserves legacy
    behaviour exactly and terminal branches are still filtered.

    ``diagonal_suppression`` is forwarded to
    :func:`skeleton_to_multilinestring` (default ``False`` = legacy graph).

    ``min_skeleton_component_px`` (>0) drops 8-connected *skeleton*
    components (after :func:`skimage.morphology.skeletonize`) with fewer
    than that many pixels -- notebook component filter, applied to the
    thinned skeleton. This is distinct from ``min_component_pixels``,
    which removes small components of the binary *mask before*
    skeletonization. Keep ``count >= threshold`` (bincount semantics).
    Default ``0`` disables the filter.

    ``segment_confidence_min_mean_prob`` / ``segment_confidence_min_prob``
    are forwarded with ``probability=p`` (after optional directional NMS)
    to :func:`skeleton_to_multilinestring`; defaults ``0.0`` disable it.
    """
    if not np.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("metres_per_pixel must be positive")
    if not np.isfinite(simplify_px) or simplify_px < 0:
        raise ValueError("simplify_px must be finite and >= 0")
    if not np.isfinite(segment_confidence_min_mean_prob) or not (0 <= segment_confidence_min_mean_prob <= 1):
        raise ValueError("segment_confidence_min_mean_prob must be finite and in [0, 1]")
    if not np.isfinite(segment_confidence_min_prob) or not (0 <= segment_confidence_min_prob <= 1):
        raise ValueError("segment_confidence_min_prob must be finite and in [0, 1]")
    p = np.asarray(probability, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError("probability must be [H,W]")
    if use_directional_nms:
        if orientation is None:
            raise ValueError("orientation is required when directional NMS is enabled")
        p = directional_non_max_suppression(p, orientation, min_orientation_norm=min_orientation_norm)
    mask = hysteresis_threshold(p, low_threshold, high_threshold)
    if min_component_pixels > 1 and mask.any():
        # skimage >=0.26: max_size semantics = remove objects <= max_size; max_size=N-1 preserves legacy "remove < N".
        mask = remove_small_objects(mask, max_size=min_component_pixels - 1, connectivity=2)
    sk = skeletonize(mask) if mask.any() else mask
    if min_skeleton_component_px > 0 and sk.any():
        # Notebook: 8-connected skeleton components, keep pixel count >= N.
        components, _n = label(sk, structure=np.ones((3, 3), dtype=int))
        counts = np.bincount(components.ravel())
        keep = counts >= int(min_skeleton_component_px)
        keep[0] = False
        sk = keep[components]
    return skeleton_to_multilinestring(
        sk,
        min_line_length_px=min_line_length_m / metres_per_pixel,
        simplify_px=float(simplify_px),
        preserve_junction_links=preserve_junction_links,
        diagonal_suppression=diagonal_suppression,
        probability=p,
        segment_confidence_min_mean_prob=float(segment_confidence_min_mean_prob),
        segment_confidence_min_prob=float(segment_confidence_min_prob),
    )


def geometry_to_wkt(geom, rounding_precision: int = 3) -> str:
    return to_wkt_multilinestring(geom, rounding_precision=rounding_precision)
