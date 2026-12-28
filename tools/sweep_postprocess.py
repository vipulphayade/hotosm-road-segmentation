"""Sweep post-processing parameters on cached val probabilities for one checkpoint.

Evaluation is the *local pixelised proxy* in ``roadseg.eval_fullpath``
(probability -> skeleton geometry -> WKT -> raster -> buffered counts),
never the official competition scorer.

The checkpoint is built via ``roadseg.model_resunet.build_model`` with the
merged config ``{**cfg.model, **checkpoint.config.model, pretrained: False}``
so both MultiTaskUNet (default hedge epoch-40) and ResUNet34 checkpoints
load without any pretrained-weight download. Probabilities for all
validation tiles are computed once (single pass over ``RoadTileDataset``),
cached in RAM as float16, together with the reference centreline masks
(bool) and metres-per-pixel. Every combination is then scored with
``roadseg.eval_fullpath.score_fullpath`` (including ``simplify_px``) over
the cached arrays; the model is not re-run per combination.

Grid pruning (documented staged search, <= ~18 unique combinations):

* Stage 1 -- thresholds: low in {0.10, 0.20, 0.30} x high in
  {0.35, 0.45} (all satisfy low <= high), at
  min_line_length_m=0, min_component_pixels=0, simplify_px=0.
  The default combo (0.20/0.45/0/0/0) is evaluated first. If
  ``--expected-default-f1`` is provided, on a full (non-``--limit``) run it
  must reproduce that value within ``--sanity-tol`` (default 0.0015);
  otherwise the sweep stops and reports the discrepancy instead of
  trusting its ranking. If it is not provided, a warning is printed and
  the sweep continues (``sanity.pass`` is null). Known reference values:
  hedge epoch-40 default 0.4517 (``logs/eval_hedge_fixed_mpp.json``);
  ResUNet best (epoch35) default 0.469734
  (``logs/eval_resunet_default.json``).
* Stage 2 -- at the best stage-1 threshold (max all-F1, tie-break higher
  precision then higher recall): min_line_length_m {0, 2, 3, 5} x
  min_component_pixels {0} x simplify_px {0, 0.6, 1.2}, deduplicated
  against stage 1.

Counts are micro-aggregated (summed over tiles before P/R/F1) and reported
for all / nonempty_ref / empty_ref strata, plus empty_fp_pixels and
n_lines / n_short_fragments.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadseg.dataset import RoadTileDataset
from roadseg.eval_fullpath import score_fullpath
from roadseg.metrics import BufferedCounts
from roadseg.model_resunet import build_model
from roadseg.utils import load_yaml

DEFAULT_COMBO = {
    "low": 0.20,
    "high": 0.45,
    "min_line_length_m": 0.0,
    "min_component_pixels": 0,
    "simplify_px": 0.0,
}
# Reference only (hedge epoch-40, logs/eval_hedge_fixed_mpp.json).
# Callers should pass --expected-default-f1 for the checkpoint under sweep
# (e.g. 0.469734 for ResUNet best.pt); the CLI default is None (warn, don't gate).
EXPECTED_DEFAULT_F1 = 0.45169008218639073
LOW_VALUES = (0.10, 0.20, 0.30)
HIGH_VALUES = (0.35, 0.45)
MIN_LINE_VALUES = (0.0, 2.0, 3.0, 5.0)
MIN_COMPONENT_VALUES = (0,)
SIMPLIFY_VALUES = (0.0, 0.6, 1.2)


def _combo_key(combo: dict) -> tuple:
    return (
        float(combo["low"]),
        float(combo["high"]),
        float(combo["min_line_length_m"]),
        int(combo["min_component_pixels"]),
        float(combo["simplify_px"]),
    )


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


def _new_stats() -> dict:
    return {"n_lines": 0, "total_length_m": 0.0, "n_short_fragments": 0, "wkt_bytes": 0}


def _accumulate_stats(total: dict, stats: dict) -> None:
    total["n_lines"] += int(stats["n_lines"])
    total["total_length_m"] += float(stats["total_length_m"])
    total["n_short_fragments"] += int(stats["n_short_fragments"])
    total["wkt_bytes"] += int(stats["wkt_bytes"])


def _stage1_combos() -> list[dict]:
    combos = [
        {**DEFAULT_COMBO, "low": low, "high": high}
        for low in LOW_VALUES
        for high in HIGH_VALUES
        if low <= high
    ]
    # Default first so the sanity check fires before any other combo is scored.
    combos.sort(key=lambda c: _combo_key(c) != _combo_key(DEFAULT_COMBO))
    return combos


def _stage2_combos(best_threshold: dict) -> list[dict]:
    combos = []
    for min_line in MIN_LINE_VALUES:
        for min_comp in MIN_COMPONENT_VALUES:
            for simplify in SIMPLIFY_VALUES:
                combos.append(
                    {
                        "low": float(best_threshold["low"]),
                        "high": float(best_threshold["high"]),
                        "min_line_length_m": float(min_line),
                        "min_component_pixels": int(min_comp),
                        "simplify_px": float(simplify),
                    }
                )
    return combos


def _evaluate_combo(combo, probs, refs, mpps, nonempty_flags, tolerance_m):
    counts_all, counts_nonempty, counts_empty = BufferedCounts(), BufferedCounts(), BufferedCounts()
    stats_all, stats_nonempty, stats_empty = _new_stats(), _new_stats(), _new_stats()
    for prob, ref, mpp, is_nonempty in zip(probs, refs, mpps, nonempty_flags):
        counts, _geom, stats = score_fullpath(
            prob,
            ref,
            float(mpp),
            low=float(combo["low"]),
            high=float(combo["high"]),
            min_component_pixels=int(combo["min_component_pixels"]),
            min_line_length_m=float(combo["min_line_length_m"]),
            tolerance_m=float(tolerance_m),
            simplify_px=float(combo["simplify_px"]),
        )
        counts_all += counts
        _accumulate_stats(stats_all, stats)
        if is_nonempty:
            counts_nonempty += counts
            _accumulate_stats(stats_nonempty, stats)
        else:
            counts_empty += counts
            _accumulate_stats(stats_empty, stats)

    all_dict = _counts_dict(counts_all)
    all_dict.update(stats_all)
    nonempty_dict = _counts_dict(counts_nonempty)
    nonempty_dict.update(stats_nonempty)
    empty_dict = _counts_dict(counts_empty)
    empty_dict["empty_fp_pixels"] = int(counts_empty.predicted_pixels)
    empty_dict.update(stats_empty)
    return {
        "params": {
            "low": float(combo["low"]),
            "high": float(combo["high"]),
            "min_line_length_m": float(combo["min_line_length_m"]),
            "min_component_pixels": int(combo["min_component_pixels"]),
            "simplify_px": float(combo["simplify_px"]),
        },
        "all": all_dict,
        "nonempty_ref": nonempty_dict,
        "empty_ref": empty_dict,
        "empty_fp_pixels": int(counts_empty.predicted_pixels),
        "n_lines": int(stats_all["n_lines"]),
        "n_short_fragments": int(stats_all["n_short_fragments"]),
    }


def _rank_key(result: dict) -> tuple:
    all_dict = result["all"]
    return (float(all_dict["f1_proxy"]), float(all_dict["precision_proxy"]), float(all_dict["recall_proxy"]))


def _write_json(out_path: Path, payload: dict) -> None:
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep post-processing params on cached hedge epoch-40 val probabilities (local proxy, not official scorer)."
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/hedge_fixed_mpp/epoch_040.pt")
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--images-dir", default="data/raw/train/images")
    parser.add_argument("--limit", type=int, default=None, help="Only first N val tiles (smoke; sanity check skipped).")
    parser.add_argument("--tolerance-m", type=float, default=1.0)
    parser.add_argument(
        "--expected-default-f1", type=float, default=None,
        help=(
            "Expected all-F1 of the default combo (0.20/0.45/0/0/0) on full val. "
            "If provided, enforce +/- --sanity-tol (default 0.0015) and STOP on "
            "mismatch; if omitted, warn and continue. E.g. 0.469734 for ResUNet best.pt."
        ),
    )
    parser.add_argument("--sanity-tol", type=float, default=0.0015)
    parser.add_argument("--out", default="logs/sweep_postprocess_hedge40.json")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer or omitted.")
    if args.tolerance_m < 0 or args.sanity_tol < 0:
        raise SystemExit("--tolerance-m and --sanity-tol must be >= 0")

    start = time.perf_counter()
    cfg = load_yaml(args.config)
    columns = cfg.get("columns", {}) or {}
    image_cfg = cfg.get("image", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    targets_cfg = cfg.get("targets", {}) or {}

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise SystemExit(f"Checkpoint {checkpoint_path} has no 'model_state' entry.")
    ckpt_model_cfg = {}
    if isinstance(checkpoint.get("config"), dict):
        ckpt_model_cfg = checkpoint["config"].get("model", {}) or {}
    if not isinstance(ckpt_model_cfg, dict):
        ckpt_model_cfg = {}
    merged_model_cfg = {**model_cfg, **ckpt_model_cfg, "pretrained": False}
    model = build_model(merged_model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    model_class = type(model).__name__

    # --- One pass: cache probs (float16), reference masks (bool), mpp. ---
    inference_start = time.perf_counter()
    probs: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    mpps: list[float] = []
    ids: list[str] = []
    with torch.no_grad():
        for idx in range(n_tiles):
            sample = dataset[idx]
            ref = sample["centerline"].numpy()[0].astype(bool)
            x = sample["image"].unsqueeze(0).to(device)
            out = model(x)
            prob = torch.sigmoid(out["centerline_logits"])[0, 0].float().cpu().numpy().astype(np.float16)
            probs.append(prob)
            refs.append(ref)
            mpps.append(float(sample["metres_per_pixel"]))
            ids.append(str(sample["id"]))
            if (idx + 1) % 256 == 0 or idx + 1 == n_tiles:
                print(f"inference {idx + 1}/{n_tiles}", flush=True)
    inference_s = time.perf_counter() - inference_start
    del model, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()

    nonempty_flags = [bool(ref.any()) for ref in refs]
    n_nonempty = int(sum(nonempty_flags))
    n_empty = int(n_tiles - n_nonempty)

    sweep_start = time.perf_counter()
    evaluated: dict[tuple, dict] = {}
    evaluation_order: list[tuple] = []

    def run_combo(combo: dict, stage: str) -> dict:
        key = _combo_key(combo)
        if key in evaluated:
            return evaluated[key]
        combo_start = time.perf_counter()
        result = _evaluate_combo(combo, probs, refs, mpps, nonempty_flags, args.tolerance_m)
        result["stage"] = stage
        result["elapsed_s"] = float(time.perf_counter() - combo_start)
        evaluated[key] = result
        evaluation_order.append(key)
        p = result["params"]
        print(
            f"[{stage}] low={p['low']:.2f} high={p['high']:.2f} "
            f"min_line_m={p['min_line_length_m']:.1f} min_comp={p['min_component_pixels']} "
            f"simplify_px={p['simplify_px']:.1f} -> all F1={result['all']['f1_proxy']:.4f} "
            f"P={result['all']['precision_proxy']:.4f} R={result['all']['recall_proxy']:.4f} "
            f"empty_fp={result['empty_fp_pixels']} n_lines={result['n_lines']} "
            f"n_short={result['n_short_fragments']} ({result['elapsed_s']:.1f}s)",
            flush=True,
        )
        return result

    # --- Stage 1 (default first) + sanity gate. ---
    stage1 = _stage1_combos()
    default_result = run_combo(stage1[0], "stage1_thresholds")
    default_f1 = float(default_result["all"]["f1_proxy"])
    full_run = args.limit is None
    if args.expected_default_f1 is None:
        sanity_delta = None
        sanity_pass = None
        print(
            "WARNING: --expected-default-f1 not provided; sanity gate skipped "
            "(default-combo F1 not enforced). Pass it (e.g. 0.469734 for ResUNet "
            f"best.pt) to enforce +/-{args.sanity_tol}.",
            flush=True,
        )
    else:
        sanity_delta = float(default_f1 - float(args.expected_default_f1))
        sanity_pass = bool(abs(sanity_delta) <= args.sanity_tol) if full_run else None

    base_payload = {
        "checkpoint": str(checkpoint_path),
        "config": str(args.config),
        "val_csv": str(args.val_csv),
        "images_dir": str(args.images_dir),
        "device": str(device),
        "n_tiles": int(n_tiles),
        "n_nonempty_ref_tiles": n_nonempty,
        "n_empty_ref_tiles": n_empty,
        "limit": args.limit,
        "tolerance_m": float(args.tolerance_m),
        "model_class": model_class,
        "merged_model_config": {k: v for k, v in merged_model_cfg.items()},
        "default_combo": dict(DEFAULT_COMBO),
        "expected_default_f1": (float(args.expected_default_f1) if args.expected_default_f1 is not None else None),
        "sanity_tol": float(args.sanity_tol),
        "sanity": {
            "ran_full_val": bool(full_run),
            "default_f1": default_f1,
            "delta_vs_expected": sanity_delta,
            "pass": sanity_pass,
            "note": (
                "Default combo must reproduce the --expected-default-f1 value "
                f"(+/-{args.sanity_tol}) on full val; otherwise STOP and report "
                "the discrepancy instead of trusting the sweep."
                if (full_run and args.expected_default_f1 is not None)
                else (
                    "Sanity not enforced: --expected-default-f1 not provided (warned)."
                    if args.expected_default_f1 is None
                    else "Sanity skipped: --limit run is not the full 1088-tile validation set."
                )
            ),
        },
        "inference_s": float(inference_s),
        "probability_cache_dtype": "float16",
        "reference_cache_dtype": "bool",
        "grid_strategy": (
            "Stage 1: 6 threshold combos (low {0.10,0.20,0.30} x high {0.35,0.45}, "
            "min_line=0/min_comp=0/simplify=0). Stage 2: at best stage-1 threshold, "
            "min_line {0,2,3,5} x min_comp {0} x simplify {0,0.6,1.2} combos "
            "(deduplicated). <=17 unique combos (6 + 12 - 1 overlap)."
        ),
        "note_proxy": (
            "Local pixelised buffered-centreline proxy via roadseg.eval_fullpath.score_fullpath, "
            "micro-aggregated over tiles; not the official scorer."
        ),
    }

    if full_run and args.expected_default_f1 is not None and not sanity_pass:
        payload = {**base_payload, "results": [default_result], "best": None,
                   "runtime_s": float(time.perf_counter() - start)}
        _write_json(Path(args.out), payload)
        raise SystemExit(
            f"SANITY FAILED: default combo F1={default_f1:.6f} differs from expected "
            f"{args.expected_default_f1:.6f} by {sanity_delta:+.6f} (tol {args.sanity_tol}). "
            f"Stopped; sweep ranking NOT trusted. Partial result written to {args.out}."
        )

    for combo in stage1[1:]:
        run_combo(combo, "stage1_thresholds")

    stage1_results = [evaluated[_combo_key(c)] for c in stage1]
    best_stage1 = max(stage1_results, key=_rank_key)
    best_threshold = best_stage1["params"]

    # --- Stage 2 at best threshold. ---
    for combo in _stage2_combos(best_threshold):
        run_combo(combo, "stage2_factors_at_best_threshold")

    sweep_s = time.perf_counter() - sweep_start

    ranked = sorted(evaluated.values(), key=_rank_key, reverse=True)
    for rank, result in enumerate(ranked, start=1):
        result["rank"] = int(rank)
        result["delta_vs_default_f1"] = float(result["all"]["f1_proxy"] - default_f1)
    best = ranked[0] if ranked else None

    payload = {
        **base_payload,
        "best_stage1_threshold": {"low": float(best_threshold["low"]), "high": float(best_threshold["high"])},
        "n_combos_evaluated": int(len(ranked)),
        "evaluation_order": [list(k) for k in evaluation_order],
        "results": ranked,
        "best": best,
        "default_result": default_result,
        "sweep_s": float(sweep_s),
        "runtime_s": float(time.perf_counter() - start),
    }
    _write_json(Path(args.out), payload)

    print(f"\nRanked top 10 (of {len(ranked)} combos) by all-F1 proxy:")
    print(
        f"{'rank':>4} {'low':>5} {'high':>5} {'min_line':>8} {'min_comp':>8} {'simplify':>8} "
        f"{'allF1':>8} {'allP':>7} {'allR':>7} {'nonemptyF1':>11} {'emptyF1':>8} {'empty_fp':>9} {'n_lines':>8} {'n_short':>8} {'delta':>9}"
    )
    for result in ranked[:10]:
        p, all_d = result["params"], result["all"]
        print(
            f"{result['rank']:>4} {p['low']:>5.2f} {p['high']:>5.2f} {p['min_line_length_m']:>8.1f} "
            f"{p['min_component_pixels']:>8d} {p['simplify_px']:>8.1f} {all_d['f1_proxy']:>8.4f} "
            f"{all_d['precision_proxy']:>7.4f} {all_d['recall_proxy']:>7.4f} "
            f"{result['nonempty_ref']['f1_proxy']:>11.4f} {result['empty_ref']['f1_proxy']:>8.4f} "
            f"{result['empty_fp_pixels']:>9d} {result['n_lines']:>8d} {result['n_short_fragments']:>8d} "
            f"{result['delta_vs_default_f1']:>+9.4f}"
        )
    _sd = f"{sanity_delta:+.6f}" if sanity_delta is not None else "n/a (no --expected-default-f1)"
    print(f"\nWrote {args.out} | inference_s={inference_s:.1f} sweep_s={sweep_s:.1f} "
          f"runtime_s={payload['runtime_s']:.1f} sanity_delta={_sd}")


if __name__ == "__main__":
    main()
