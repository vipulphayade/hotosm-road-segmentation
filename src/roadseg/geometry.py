"""WKT helpers with an explicit image-pixel coordinate convention."""
from __future__ import annotations

from typing import Iterable
import math

from shapely import wkt
from shapely.geometry import GeometryCollection, LineString, MultiLineString
from shapely.geometry.base import BaseGeometry


def parse_wkt_geometry(value: str | None) -> BaseGeometry:
    """Parse WKT, treating None/blank as an empty geometry."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return GeometryCollection()
    text = str(value).strip()
    if not text or text.upper() in {"NONE", "NAN", "NULL"}:
        return GeometryCollection()
    try:
        geom = wkt.loads(text)
    except Exception as exc:  # Shapely raises multiple parser exception types
        raise ValueError(f"Invalid WKT geometry: {text[:120]!r}") from exc
    if not geom.is_empty and not geom.is_valid:
        # Do not silently repair line geometry; callers should inspect the source.
        raise ValueError("Input WKT geometry is invalid; inspect the source annotation.")
    return geom


def iter_lines(geom: BaseGeometry) -> Iterable[LineString]:
    """Yield non-empty LineStrings from line or collection geometries."""
    if geom.is_empty:
        return
    if isinstance(geom, LineString):
        if len(geom.coords) >= 2:
            yield geom
        return
    if isinstance(geom, MultiLineString):
        for line in geom.geoms:
            if not line.is_empty and len(line.coords) >= 2:
                yield line
        return
    if isinstance(geom, GeometryCollection) or hasattr(geom, "geoms"):
        for child in geom.geoms:
            yield from iter_lines(child)


def as_multilinestring(geom: BaseGeometry) -> MultiLineString:
    """Return a 2D MultiLineString; empty input becomes an empty MultiLineString."""
    lines = []
    for line in iter_lines(geom):
        coords = [(float(x), float(y)) for x, y, *_ in line.coords]
        if len(coords) >= 2:
            lines.append(coords)
    return MultiLineString(lines)


def to_wkt_multilinestring(geom: BaseGeometry, rounding_precision: int = 3) -> str:
    """Serialise geometry as 2D WKT MULTILINESTRING, including exact empty token."""
    from shapely import to_wkt

    multi = as_multilinestring(geom)
    if multi.is_empty:
        return "MULTILINESTRING EMPTY"
    return to_wkt(
        multi,
        output_dimension=2,
        rounding_precision=rounding_precision,
        trim=True,
    )


def pixel_bounds_ok(geom: BaseGeometry, width: int, height: int, tolerance: float = 1.0) -> bool:
    """Whether every coordinate lies within a tile plus a small allowed tolerance."""
    if geom.is_empty:
        return True
    minx, miny, maxx, maxy = geom.bounds
    return (
        minx >= -tolerance
        and miny >= -tolerance
        and maxx <= (width - 1) + tolerance
        and maxy <= (height - 1) + tolerance
    )
