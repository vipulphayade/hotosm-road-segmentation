from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roadseg.model_resunet import build_model
from roadseg.postprocess import probability_to_geometry, geometry_to_wkt
from roadseg.submission import validate_submission, write_submission
from roadseg.utils import load_yaml
from tqdm import tqdm


def predict_prob_tta(model, x, tta: str) -> np.ndarray:
    """Return centreline probability ``[H, W]`` (CPU float) for one tile.

    ``tta='none'`` is the original single forward (sigmoid of
    ``centerline_logits``). ``'c4'``/``'d4'`` lazily reuse the
    ``evaluate_tta_ensemble`` helpers: all transforms are batched into one
    forward, sigmoid probs are inverse-transformed to the original
    orientation, and averaged (skeleton-only; orientation is ignored),
    matching ``combine_mode_prob('c4'/'d4', ...)`` there.
    """
    if tta == "none":
        with torch.no_grad():
            out = model(x)
            return torch.sigmoid(out["centerline_logits"])[0, 0].float().cpu().numpy()
    if tta in ("c4", "d4"):
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import evaluate_tta_ensemble as tta_eval

        combos = tta_eval.C4_COMBOS if tta == "c4" else tta_eval.D4_COMBOS
        probs = tta_eval.predict_transformed_probs(model, x, combos)
        prob = torch.stack([probs[c] for c in combos]).mean(0)
        return prob.float().cpu().numpy()
    raise ValueError(f"unknown tta {tta!r}; choices: none, c4, d4")


def build_postprocess_kwargs(pp: dict, orientation, use_directional_nms: bool) -> dict:
    pp = pp or {}
    return {
        "low_threshold": float(pp.get("low_threshold", 0.20)),
        "high_threshold": float(pp.get("high_threshold", 0.45)),
        "orientation": orientation,
        "min_component_pixels": int(pp.get("min_component_pixels", 0)),
        "min_line_length_m": float(pp.get("min_line_length_m", 0.0)),
        "use_directional_nms": bool(use_directional_nms),
        "min_orientation_norm": float(pp.get("orientation_min_norm", 0.2)),
        "simplify_px": float(pp.get("simplify_px", 0.0)),
        "preserve_junction_links": bool(pp.get("preserve_junction_links", False)),
        "diagonal_suppression": bool(pp.get("diagonal_suppression", False)),
        "min_skeleton_component_px": int(pp.get("min_skeleton_component_px", 0)),
        "segment_confidence_min_mean_prob": float(pp.get("segment_confidence_min_mean_prob", 0.0)),
        "segment_confidence_min_prob": float(pp.get("segment_confidence_min_prob", 0.0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Run baseline inference and generate WKT submission.")
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument(
        "--tta",
        choices=["none", "c4", "d4"],
        default="none",
        help="Test-time augmentation over centreline probs (skeleton-only prob "
        "averaging, orientation head ignored), matching tools/evaluate_tta_ensemble.py: "
        "'none' = single forward, 'c4' = 4 rotations, 'd4' = 8 rotation/flip transforms.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to the first N rows of the test csv (for smoke tests with "
        "temp configs lacking sample_submission, since a full sample would "
        "fail the ID/order check against a truncated frame).",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be > 0")
    cfg = load_yaml(args.config)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; see docs/SETUP.md")
    p, c, im, mcfg = cfg["paths"], cfg.get("columns", {}), cfg.get("image", {}), cfg.get("model", {})
    frame = pd.read_csv(p["test_csv"], dtype={c.get("id", "ID"): str})
    if args.limit is not None:
        frame = frame.head(args.limit)
    id_col, mpp_col = c.get("id", "ID"), c.get("metres_per_pixel", "metres_per_pixel")
    checkpoint = torch.load(p["checkpoint"], map_location="cpu", weights_only=False)
    ck_model = checkpoint.get("config", {}).get("model", {}) if isinstance(checkpoint, dict) else {}
    # Checkpoint config wins (incl. model.name); inference config is the fallback.
    # pretrained=False: load_state_dict below is the source of truth (no hidden download).
    merged_model_cfg = {**mcfg, **ck_model, "pretrained": False}
    model = build_model(merged_model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.cuda().eval()
    mean = np.asarray(im.get("mean", [0.485, 0.456, 0.406]), np.float32).reshape(1, 1, 3)
    std = np.asarray(im.get("std", [0.229, 0.224, 0.225]), np.float32).reshape(1, 1, 3)
    pp = cfg.get("postprocess", {})
    if pp.get("method", "skeleton") == "directional":
        ck_loss = checkpoint.get("config", {}).get("loss", {}) if isinstance(checkpoint, dict) else {}
        if float(ck_loss.get("orientation_weight", 0.0)) <= 0:
            raise SystemExit("directional NMS requires a checkpoint trained with orientation_weight > 0; baseline uses skeleton")
    missing_cols = [c for c in (id_col, mpp_col) if c not in frame.columns]
    if missing_cols:
        raise SystemExit(f"Missing required columns: {missing_cols}")
    images_dir = Path(p["test_images_dir"])
    missing_imgs = [tid for tid in frame[id_col].astype(str) if not (images_dir / f"{tid}.png").exists()]
    if missing_imgs:
        raise SystemExit(f"Missing {len(missing_imgs)} test images, first: {missing_imgs[0]}")
    geometries = []
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc="Predict"):
        tile_id = str(row[id_col])
        img_path = Path(p["test_images_dir"]) / f"{tile_id}.png"
        with Image.open(img_path) as im_obj:
            arr = np.asarray(im_obj.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
        if args.tta == "none":
            with torch.no_grad():
                out = model(x)
                prob = torch.sigmoid(out["centerline_logits"])[0, 0].float().cpu().numpy()
                orientation = out.get("orientation")
                orientation = orientation[0].float().cpu().numpy() if orientation is not None else None
        else:
            if pp.get("method", "skeleton") == "directional":
                raise SystemExit("--tta requires skeleton method; orientation averaging not implemented")
            prob = predict_prob_tta(model, x, args.tta)
            orientation = None
        geom = probability_to_geometry(prob, float(row[mpp_col]), **build_postprocess_kwargs(pp, orientation=orientation, use_directional_nms=(pp.get("method", "skeleton") == "directional")))
        geometries.append(geometry_to_wkt(geom))
    sample_path = p.get("sample_submission")
    write_submission(frame[id_col].astype(str).tolist(), geometries, p["output_csv"], sample_path=sample_path)
    result = validate_submission(p["output_csv"], sample_path=sample_path, expected_rows=len(frame))
    print(f"Wrote {len(geometries)} rows to {p['output_csv']}; validation: {result}")

if __name__ == "__main__":
    main()
