import pandas as pd
import pytest
from roadseg.submission import write_submission, validate_submission


def test_submission_round_trip(tmp_path):
    out = tmp_path / "sub.csv"
    write_submission(["ID_000001", "ID_000002"], ["MULTILINESTRING ((1 2, 3 4))", "MULTILINESTRING EMPTY"], out)
    result = validate_submission(out, expected_rows=2)
    assert result["rows"] == 2
    assert result["empty_geometries"] == 1
    frame = pd.read_csv(out, keep_default_na=False)
    assert list(frame.columns) == ["ID", "geometry", "metres_per_pixel"]
    assert frame.loc[0, "metres_per_pixel"] == ""


def test_sample_order_is_enforced(tmp_path):
    sample = tmp_path / "sample.csv"
    sample.write_text("ID,geometry,metres_per_pixel\na,MULTILINESTRING EMPTY,\nb,MULTILINESTRING EMPTY,\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    write_submission(["a", "b"], ["MULTILINESTRING EMPTY"] * 2, out)
    validate_submission(out, sample_path=sample, expected_rows=2)
    bad = tmp_path / "bad.csv"
    write_submission(["b", "a"], ["MULTILINESTRING EMPTY"] * 2, bad)
    with pytest.raises(ValueError):
        validate_submission(bad, sample_path=sample, expected_rows=2)


def test_submission_rejects_nonblank_scale(tmp_path):
    out = tmp_path / "sub.csv"
    out.write_text("ID,geometry,metres_per_pixel\na,MULTILINESTRING EMPTY,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be blank"):
        validate_submission(out, expected_rows=1)


def test_submission_allows_tile_edge_256(tmp_path):
    # Labels use continuous [0, 256] clipped coordinates (VariableDefinitions.csv);
    # 256.0 is legitimate, 257 is not.
    out = tmp_path / "sub.csv"
    out.write_text("ID,geometry,metres_per_pixel\na,\"MULTILINESTRING ((0 0, 256 256))\",\n", encoding="utf-8")
    validate_submission(out, expected_rows=1)
    out.write_text("ID,geometry,metres_per_pixel\na,\"MULTILINESTRING ((0 0, 257 4))\",\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate_submission(out, expected_rows=1)


def test_write_submission_sample_order_enforced_at_write(tmp_path):
    sample = tmp_path / "sample.csv"
    sample.write_text("ID,geometry,metres_per_pixel\na,MULTILINESTRING EMPTY,\nb,MULTILINESTRING EMPTY,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        write_submission(["b", "a"], ["MULTILINESTRING EMPTY"] * 2, tmp_path / "out.csv", sample_path=sample)


def test_submission_rejects_out_of_bounds_geometry(tmp_path):
    out = tmp_path / "sub.csv"
    out.write_text("ID,geometry,metres_per_pixel\na,\"MULTILINESTRING ((-3 2, 3 4))\",\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate_submission(out, expected_rows=1)
