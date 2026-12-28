from __future__ import annotations
import argparse, csv, hashlib, json, random
from pathlib import Path


def num_id(tile_id: str) -> int:
    return int(str(tile_id).rsplit("_", 1)[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create ID-block grouped train/val split (no city column exists).")
    parser.add_argument("--csv", default="data/raw/train/Train.csv")
    parser.add_argument("--output-dir", default="data/splits")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--guard-band", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src = Path(args.csv)
    with src.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    rows.sort(key=lambda r: num_id(r["ID"]))
    blocks = [rows[i:i + args.block_size] for i in range(0, len(rows), args.block_size)]
    rng = random.Random(args.seed)
    order = list(range(len(blocks)))
    rng.shuffle(order)

    target = int(round(args.val_fraction * len(rows)))
    val_blocks: list[int] = []
    val_count = 0
    for idx in order:
        if val_count >= target:
            break
        val_blocks.append(idx)
        val_count += len(blocks[idx])

    val_ids = {r["ID"] for bi in val_blocks for r in blocks[bi]}
    boundary_nums: set[int] = set()
    for bi in val_blocks:
        boundary_nums.add(num_id(blocks[bi][0]["ID"]))
        boundary_nums.add(num_id(blocks[bi][-1]["ID"]))
    excluded_ids = set()
    for r in rows:
        if r["ID"] in val_ids:
            continue
        n = num_id(r["ID"])
        if any(abs(n - b) <= args.guard_band for b in boundary_nums):
            excluded_ids.add(r["ID"])

    train_rows = [r for r in rows if r["ID"] not in val_ids and r["ID"] not in excluded_ids]
    val_rows = [r for r in rows if r["ID"] in val_ids]
    excluded_rows = [r for r in rows if r["ID"] in excluded_ids]
    assert not ({r["ID"] for r in train_rows} & val_ids)
    assert len(train_rows) + len(val_rows) + len(excluded_rows) == len(rows)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    def write(name, data):
        p = out / name
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(data)
        return p
    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    def empty_rate(data):
        return sum(1 for r in data if "EMPTY" in (r.get("geometry") or "").upper()) / max(1, len(data))
    def mpp_counts(data):
        counts: dict[str, int] = {}
        for r in data:
            counts[r.get("metres_per_pixel", "")] = counts.get(r.get("metres_per_pixel", ""), 0) + 1
        return dict(sorted(counts.items()))

    files = {}
    for name, data in [("train.csv", train_rows), ("val.csv", val_rows), ("excluded_guard_band.csv", excluded_rows)]:
        p = write(name, data); files[name] = {"rows": len(data), "sha256": sha(p)}
    manifest = {
        "method": "interleaved ID-block grouped split; blocks of consecutive numeric IDs shuffled, guard-band tiles excluded from train",
        "seed": args.seed, "block_size": args.block_size, "guard_band": args.guard_band,
        "val_fraction_target": args.val_fraction, "source": str(src),
        "files": files, "val_block_indices": sorted(val_blocks),
        "empty_rate": {"train": empty_rate(train_rows), "val": empty_rate(val_rows), "all": empty_rate(rows)},
        "metres_per_pixel_audit_only_not_used_for_assignment": {
            "train": mpp_counts(train_rows), "val": mpp_counts(val_rows)},
        "warning": "ID-block grouped, NOT geographic/city LOCO: no city or georeference field exists in released data.",
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
