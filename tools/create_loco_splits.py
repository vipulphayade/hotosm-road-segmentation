from __future__ import annotations
import argparse
from pathlib import Path
import re
import pandas as pd


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def main():
    parser = argparse.ArgumentParser(description="Create LOCO train/validation CSVs from a confirmed city column.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--city-column", required=True)
    parser.add_argument("--output-dir", default="data/splits/loco")
    parser.add_argument("--cities", nargs="*", help="Optional exact city values; defaults to unique values in the column")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, dtype={"ID": str})
    if args.city_column not in frame.columns:
        raise SystemExit(f"Column {args.city_column!r} not found. Available columns: {list(frame.columns)}")
    city = frame[args.city_column].astype(str).str.strip()
    values = args.cities or sorted(city.unique().tolist())
    if len(values) < 2:
        raise SystemExit("At least two distinct city values are required")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for val in values:
        mask = city.str.casefold() == str(val).strip().casefold()
        if not mask.any():
            raise SystemExit(f"No rows found for city value {val!r}; observed: {sorted(city.unique().tolist())}")
        val_df = frame.loc[mask].copy()
        train_df = frame.loc[~mask].copy()
        slugged = slug(val)
        train_path = out / f"train_excluding_{slugged}.csv"
        val_path = out / f"val_{slugged}.csv"
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        manifest.append({"validation_city": val, "train_rows": len(train_df), "val_rows": len(val_df), "train_csv": str(train_path), "val_csv": str(val_path)})
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    print(pd.DataFrame(manifest).to_string(index=False))
    print("Confirm city values and ensure any adjacent/overlapping tiles are grouped correctly before training.")

if __name__ == "__main__":
    main()
