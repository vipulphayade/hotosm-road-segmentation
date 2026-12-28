from __future__ import annotations
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roadseg.geometry import parse_wkt_geometry, iter_lines


def main():
    parser = argparse.ArgumentParser(description="Draw a training WKT geometry over its source tile.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--output", default="logs/geometry_overlay.png")
    parser.add_argument("--id-column", default="ID")
    parser.add_argument("--geometry-column", default="geometry")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, dtype={args.id_column: str})
    rows = frame.loc[frame[args.id_column].astype(str) == str(args.id)]
    if len(rows) != 1:
        raise SystemExit(f"Expected exactly one row for {args.id!r}; found {len(rows)}")
    image_path = Path(args.images_dir) / f"{args.id}.png"
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    geom = parse_wkt_geometry(rows.iloc[0][args.geometry_column])
    outside = []
    for line in iter_lines(geom):
        coords = [(float(x), float(y)) for x, y, *_ in line.coords]
        if any(x < 0 or y < 0 or x >= image.width or y >= image.height for x, y in coords):
            outside.append(line.bounds)
        if len(coords) >= 2:
            draw.line(coords, fill=(255, 40, 40), width=2)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"Saved overlay: {out}")
    print(f"Image size: {image.size}; geometry type: {geom.geom_type}; empty: {geom.is_empty}")
    if outside:
        print("WARNING: geometry coordinates outside image bounds:", outside[:10])
    print("Inspect overlay orientation and alignment manually. This check does not infer a CRS transform.")

if __name__ == "__main__":
    main()
