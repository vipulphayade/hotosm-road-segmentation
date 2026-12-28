"""Challenge submission writing and validation."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from shapely import wkt
from .geometry import pixel_bounds_ok

REQUIRED_COLUMNS = ["ID", "geometry", "metres_per_pixel"]


def write_submission(test_ids, geometries, output_path: str | Path, sample_path: str | Path | None = None):
    ids = [str(x) for x in test_ids]
    geoms = [str(x) for x in geometries]
    if len(ids) != len(geoms):
        raise ValueError("test_ids and geometries must have the same length")
    frame = pd.DataFrame({"ID": ids, "geometry": geoms, "metres_per_pixel": [""] * len(ids)})
    if sample_path is not None:
        sample = pd.read_csv(sample_path, dtype={"ID": str})
        if list(sample.columns) != REQUIRED_COLUMNS:
            raise ValueError(f"Sample submission columns must be {REQUIRED_COLUMNS}, got {list(sample.columns)}")
        if frame["ID"].tolist() != sample["ID"].astype(str).tolist():
            raise ValueError("Provided test IDs/order do not match the sample submission")
        frame = frame[REQUIRED_COLUMNS]
    else:
        frame = frame[REQUIRED_COLUMNS]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return out


def validate_submission(
    submission_path: str | Path,
    sample_path: str | Path | None = None,
    expected_rows: int | None = None,
    width: int = 256,
    height: int = 256,
):
    frame = pd.read_csv(submission_path, dtype={"ID": str}, keep_default_na=False)
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Expected columns {REQUIRED_COLUMNS}, got {list(frame.columns)}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(frame)}")
    if frame["ID"].duplicated().any():
        raise ValueError("Duplicate IDs in submission")
    if any(str(value).strip() for value in frame["metres_per_pixel"]):
        raise ValueError("metres_per_pixel must be blank in the submission")
    bad = []
    for idx, value in enumerate(frame["geometry"].astype(str)):
        text = value.strip()
        try:
            geom = wkt.loads(text)
        except Exception:
            bad.append((idx, "invalid WKT"))
            continue
        if geom.geom_type != "MultiLineString":
            bad.append((idx, f"geometry type is {geom.geom_type}, not MultiLineString"))
        elif getattr(geom, "has_z", False):
            bad.append((idx, "geometry must be two-dimensional (Z coordinate found)"))
        elif not geom.is_valid:
            bad.append((idx, "geometry is invalid"))
        elif not pixel_bounds_ok(geom, width=width, height=height, tolerance=1.0):
            bad.append((idx, f"geometry has coordinates outside {width}x{height} tile bounds"))
    if bad:
        raise ValueError(f"Invalid geometries (first 10): {bad[:10]}")
    if sample_path is not None:
        sample = pd.read_csv(sample_path, dtype={"ID": str}, keep_default_na=False)
        if frame["ID"].tolist() != sample["ID"].tolist():
            raise ValueError("Submission IDs/order do not exactly match sample submission")
    return {"rows": len(frame), "empty_geometries": int((frame["geometry"].str.upper() == "MULTILINESTRING EMPTY").sum())}
