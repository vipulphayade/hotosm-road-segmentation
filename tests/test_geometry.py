from shapely.geometry import LineString, MultiLineString, GeometryCollection
from shapely import wkt
import pytest
from roadseg.geometry import parse_wkt_geometry, to_wkt_multilinestring, as_multilinestring, pixel_bounds_ok


def test_empty_wkt_round_trip():
    geom = parse_wkt_geometry("MULTILINESTRING EMPTY")
    assert geom.is_empty
    assert to_wkt_multilinestring(geom) == "MULTILINESTRING EMPTY"


def test_line_is_serialized_as_multiline():
    geom = LineString([(1, 2), (10, 20)])
    text = to_wkt_multilinestring(geom)
    parsed = wkt.loads(text)
    assert parsed.geom_type == "MultiLineString"
    assert list(parsed.geoms[0].coords) == [(1.0, 2.0), (10.0, 20.0)]


def test_none_is_empty():
    assert parse_wkt_geometry(None).is_empty
    assert parse_wkt_geometry("").is_empty


def test_invalid_wkt_raises():
    with pytest.raises(ValueError):
        parse_wkt_geometry("not wkt")


def test_pixel_bounds():
    assert pixel_bounds_ok(LineString([(0, 0), (255, 255)]), 256, 256)
    assert not pixel_bounds_ok(LineString([(-10, 0), (255, 255)]), 256, 256)
