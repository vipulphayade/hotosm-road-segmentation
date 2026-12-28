"""Evaluate checkpoints with raw and full-path buffered-centreline proxies.

Both scores are *local pixelised proxies* (see ``roadseg.metrics``), never
the official competition scorer. For each checkpoint this tool reports, per
tile and then micro-aggregated (counts summed over tiles before P/R/F1):

* ``raw_proxy``: ``sigmoid(centerline_logits) >= 0.5`` vs reference centreline.
* ``fullpath_proxy``: probability -> skeleton geometry -> WKT -> raster
  (``roadseg.eval_fullpath.score_fullpath``) vs the same reference.

Results are stratified into ``all`` / ``nonempty_ref`` / ``empty_ref``;
``empty_ref`` entries carry ``empty_fp_pixels`` (predicted pixels on tiles
whose reference centreline is empty). Reference masks are built once per
tile via ``RoadTileDataset`` targets and cached for the whole run.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadseg.dataset import RoadTileDataset
from roadseg.eval_fullpath import score_fullpath
from roadseg.metrics import BufferedCounts, buffered_centerline_counts
from roadseg.model_resunet import build_model
from roadseg.utils import load_yaml


def _expand_checkpoints(tokens: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for token in tokens:
        if any(ch in token for ch in "*?["):
            matches = sorted(glob.glob(token))
            if not matches:
                raise SystemExit(f"No checkpoint matches glob: {token!r}")
            candidates = [Path(m) for m in matches]
        else:
            candidates = [Path(token)]
        for path in candidates:
            key = str(path)
            if key in seen:
                continue
            if not path.is_file():
                raise SystemExit(f"Checkpoint not found: {path}")
            seen.add(key)
            paths.append(path)
    if not paths:
        raise SystemExit("At least one checkpoint is required (--checkpoints).")
    return paths


def _counts_dict(counts: BufferedCounts) -> dict:
    return {
        "predicted_pixels": int(counts.predicted_pixels),
        "reference_pixels": int(counts.reference_pixels),
        "matched_predicted_pixels": int(counts.matched_predicted_pixels),
        "matched_reference_pixels": int(counts.matched_reference_pixels),
        "precision_proxy": float(counts.precision),
        "recall_proxy": float(counts.recall),
        "f1_proxy": float(counts.f1),
    }


def _new_fullpath_stats() -> dict:
    return {"n_lines": 0, "total_length_m": 0.0, "n_short_fragments": 0, "wkt_bytes": 0}


def _accumulate_fullpath_stats(total: dict, stats: dict) -> None:
    total["n_lines"] += int(stats["n_lines"])
    total["total_length_m"] += float(stats["total_length_m"])
    total["n_short_fragments"] += int(stats["n_short_fragments"])
    total["wkt_bytes"] += int(stats["wkt_bytes"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoint(s) with raw + full-path buffered-centreline proxies (not official scores)."
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more checkpoint paths or glob patterns, e.g. checkpoints/smoke/best.pt or 'checkpoints/*/best.pt'.",
    )
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--images-dir", default="data/raw/train/images")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N validation tiles.")
    parser.add_argument("--low", type=float, default=0.20, help="Full-path hysteresis low threshold.")
    parser.add_argument("--high", type=float, default=0.45, help="Full-path hysteresis high threshold.")
    parser.add_argument("--min-component-pixels", type=int, default=0)
    parser.add_argument("--min-line-length-m", type=float, default=0.0)
    parser.add_argument("--tolerance-m", type=float, default=1.0, help="Buffered-centreline tolerance in metres.")
    parser.add_argument("--out", default="logs/eval_checkpoints.json", help="Output JSON path (list per checkpoint).")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer or omitted.")
    if not (0 < args.low <= args.high <= 1):
        raise SystemExit("thresholds must satisfy 0 < low <= high <= 1")
    if args.min_component_pixels < 0 or args.min_line_length_m < 0 or args.tolerance_m < 0:
        raise SystemExit("--min-component-pixels, --min-line-length-m and --tolerance-m must be >= 0")

    cfg = load_yaml(args.config)
    columns = cfg.get("columns", {}) or {}
    image_cfg = cfg.get("image", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    targets_cfg = cfg.get("targets", {}) or {}

    checkpoint_paths = _expand_checkpoints(args.checkpoints)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Reference masks: built once per tile via RoadTileDataset targets, cached. ---
    dataset = RoadTileDataset(
        csv_path=args.val_csv,
        images_dir=args.images_dir,
        id_column=str(columns.get("id", "ID")),
        geometry_column=str(columns.get("geometry", "geometry")),
        mpp_column=str(columns.get("metres_per_pixel", "metres_per_pixel")),
        image_mean=tuple(image_cfg.get("mean", [0.485, 0.456, 0.406])),
        image_std=tuple(image_cfg.get("std", [0.229, 0.224, 0.225])),
        sigma_m=float(targets_cfg.get("sigma_m", 0.75)),
        support_radius_m=float(targets_cfg.get("support_radius_m", 1.0)),
        orientation_radius_m=float(targets_cfg.get("orientation_radius_m", 1.0)),
        orientation_concentration_threshold=float(
            targets_cfg.get("orientation_concentration_threshold", 0.55)
        ),
        image_size=int(image_cfg["size"]) if "size" in image_cfg and image_cfg["size"] is not None else None,
        augment_d4=False,
    )
    n_tiles = len(dataset) if args.limit is None else min(int(args.limit), len(dataset))
    if n_tiles <= 0:
        raise SystemExit("No validation tiles to evaluate.")

    # Cache: index -> {id, mpp, reference (bool [H,W])}
    reference_cache: dict[int, dict] = {}
    for idx in range(n_tiles):
        sample = dataset[idx]
        reference_cache[idx] = {
            "id": str(sample["id"]),
            "mpp": float(sample["metres_per_pixel"]),
            "reference": sample["centerline"].numpy()[0].astype(bool),
        }

    mean = np.asarray(image_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(image_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)
    images_dir = Path(args.images_dir)

    results: list[dict] = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise SystemExit(
                f"Checkpoint {checkpoint_path} has no 'model_state' entry; "
                "expected a dict checkpoint saved by the training tools."
            )
        # Checkpoint config wins (incl. model.name); --config model section is the
        # fallback, so mixed-architecture checkpoint lists work. pretrained=False:
        # load_state_dict is the source of truth (no hidden download).
        ck_model = checkpoint.get("config", {}).get("model", {}) if isinstance(checkpoint, dict) else {}
        merged_model_cfg = {**model_cfg, **(ck_model or {}), "pretrained": False}
        model = build_model(merged_model_cfg).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        raw_all, raw_nonempty, raw_empty = BufferedCounts(), BufferedCounts(), BufferedCounts()
        full_all, full_nonempty, full_empty = BufferedCounts(), BufferedCounts(), BufferedCounts()
        full_stats_all = _new_fullpath_stats()
        full_stats_nonempty = _new_fullpath_stats()
        full_stats_empty = _new_fullpath_stats()
        n_nonempty_ref = 0
        n_empty_ref = 0

        for idx in range(n_tiles):
            record = reference_cache[idx]
            reference = record["reference"]
            mpp = float(record["mpp"])
            image_path = images_dir / f"{record['id']}.png"
            if not image_path.exists():
                raise SystemExit(f"Image for ID {record['id']!r} not found: {image_path}")
            with Image.open(image_path) as image_obj:
                arr = np.asarray(image_obj.convert("RGB"), dtype=np.uint8)
            if arr.shape[:2] != reference.shape:
                raise SystemExit(
                    f"Tile {record['id']!r} image shape {arr.shape[:2]} != reference shape {reference.shape}"
                )
            x = torch.from_numpy(
                ((arr.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1).copy()
            ).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(x)
                probability = torch.sigmoid(out["centerline_logits"])[0, 0].float().cpu().numpy()

            is_nonempty_ref = bool(reference.any())
            if is_nonempty_ref:
                n_nonempty_ref += 1
            else:
                n_empty_ref += 1

            raw_counts = buffered_centerline_counts(
                probability >= 0.5, reference, mpp, tolerance_m=float(args.tolerance_m)
            )
            raw_all += raw_counts
            if is_nonempty_ref:
                raw_nonempty += raw_counts
            else:
                raw_empty += raw_counts

            full_counts, _geom, stats = score_fullpath(
                probability,
                reference,
                mpp,
                low=float(args.low),
                high=float(args.high),
                min_component_pixels=int(args.min_component_pixels),
                min_line_length_m=float(args.min_line_length_m),
                tolerance_m=float(args.tolerance_m),
            )
            full_all += full_counts
            _accumulate_fullpath_stats(full_stats_all, stats)
            if is_nonempty_ref:
                full_nonempty += full_counts
                _accumulate_fullpath_stats(full_stats_nonempty, stats)
            else:
                full_empty += full_counts
                _accumulate_fullpath_stats(full_stats_empty, stats)

        raw_empty_dict = _counts_dict(raw_empty)
        raw_empty_dict["empty_fp_pixels"] = int(raw_empty.predicted_pixels)
        full_empty_dict = _counts_dict(full_empty)
        full_empty_dict["empty_fp_pixels"] = int(full_empty.predicted_pixels)
        full_all_dict = _counts_dict(full_all)
        full_all_dict.update(full_stats_all)
        full_nonempty_dict = _counts_dict(full_nonempty)
        full_nonempty_dict.update(full_stats_nonempty)
        full_empty_dict.update(full_stats_empty)

        results.append(
            {
                "checkpoint": str(checkpoint_path),
                "model_name": str(merged_model_cfg.get("name", "multi_task_unet")),
                "device": str(device),
                "n_tiles": int(n_tiles),
                "n_nonempty_ref_tiles": int(n_nonempty_ref),
                "n_empty_ref_tiles": int(n_empty_ref),
                "limit": args.limit,
                "params_proxy": {
                    "low": float(args.low),
                    "high": float(args.high),
                    "raw_threshold": 0.5,
                    "min_component_pixels": int(args.min_component_pixels),
                    "min_line_length_m": float(args.min_line_length_m),
                    "tolerance_m": float(args.tolerance_m),
                },
                "raw_proxy": {
                    "all": _counts_dict(raw_all),
                    "nonempty_ref": _counts_dict(raw_nonempty),
                    "empty_ref": raw_empty_dict,
                },
                "fullpath_proxy": {
                    "all": full_all_dict,
                    "nonempty_ref": full_nonempty_dict,
                    "empty_ref": full_empty_dict,
                },
                "empty_fp_pixels": {
                    "raw_proxy": int(raw_empty.predicted_pixels),
                    "fullpath_proxy": int(full_empty.predicted_pixels),
                },
                "note_proxy": (
                    "Local pixelised buffered-centreline proxy (raw sigmoid>=0.5 and "
                    "full-path skeleton->WKT->raster), micro-aggregated over tiles; "
                    "not the official scorer."
                ),
            }
        )

    out_path = Path(args.out)
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
