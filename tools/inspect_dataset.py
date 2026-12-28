from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
from shapely import wkt


def main():
    parser = argparse.ArgumentParser(description="Inspect HOTOSM CSV/image layout without training.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--id-column", default="ID")
    parser.add_argument("--geometry-column", default="geometry")
    parser.add_argument("--mpp-column", default="metres_per_pixel")
    parser.add_argument("--sample", type=int, default=50)
    args = parser.parse_args()
    frame = pd.read_csv(args.train_csv, dtype={args.id_column: str})
    print("Rows:", len(frame))
    print("Columns:", list(frame.columns))
    print("Dtypes:\n", frame.dtypes)
    for col in (args.id_column, args.geometry_column, args.mpp_column):
        if col not in frame.columns:
            raise SystemExit(f"Missing required column: {col}")
    mpp = pd.to_numeric(frame[args.mpp_column], errors="coerce")
    print("metres_per_pixel summary:\n", mpp.describe(percentiles=[.01, .25, .5, .75, .99]))
    geom_types, empty_count, invalid_count = {}, 0, 0
    for value in frame[args.geometry_column].dropna().head(args.sample):
        try:
            geom = wkt.loads(str(value))
            geom_types[geom.geom_type] = geom_types.get(geom.geom_type, 0) + 1
            empty_count += int(geom.is_empty)
            invalid_count += int(not geom.is_empty and not geom.is_valid)
        except Exception:
            invalid_count += 1
    print("Sample geometry types:", geom_types)
    print("Empty in inspected sample:", empty_count)
    print("Invalid/unparseable in inspected sample:", invalid_count)
    images_dir = Path(args.images_dir)
    missing = []
    shapes = {}
    for tile_id in frame[args.id_column].astype(str).head(args.sample):
        path = images_dir / f"{tile_id}.png"
        if not path.exists():
            missing.append(tile_id)
        else:
            with Image.open(path) as img:
                shapes[str(img.size)] = shapes.get(str(img.size), 0) + 1
    print("Image sizes in sample:", shapes)
    print("Missing image IDs in sample:", missing[:20])
    if len(frame):
        print("First geometry:", str(frame.iloc[0][args.geometry_column])[:500])
        try:
            first_geom = wkt.loads(str(frame.iloc[0][args.geometry_column]))
            print("First geometry type/bounds:", first_geom.geom_type, first_geom.bounds)
        except Exception as exc:
            print("First geometry could not be parsed:", exc)
        print("First ID:", frame.iloc[0][args.id_column])

if __name__ == "__main__":
    main()
