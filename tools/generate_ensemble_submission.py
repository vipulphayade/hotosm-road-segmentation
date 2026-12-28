"""Generate the headline three-model ensemble submission.

Recipe (reported challenge score 0.5458):
  HRNet-W18 train-all + ResUNet34 + ResUNet48, equal probability weights,
  D4 test-time augmentation, float32 probability averaging per tile, then the
  Erec graph-aware post-processor.

Checkpoints are verified by SHA-256 before loading. Predictions are written in
the original tile pixel coordinate system as WKT MULTILINESTRING.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from roadseg.model_resunet import build_model  # noqa: E402
from roadseg.postprocess import geometry_to_wkt, probability_to_geometry  # noqa: E402
from roadseg.submission import validate_submission, write_submission  # noqa: E402
from predict import build_postprocess_kwargs, predict_prob_tta  # noqa: E402

MODELS = [
    (
        "hrnet_all",
        "checkpoints/hrnet_all_40ep/epoch_030.pt",
        "b34aeab505516769607e0293a1b34356dca19ca0a3c14a0c90c36dd47789c2cd",
    ),
    (
        "resunet34",
        "checkpoints/resunet34/best.pt",
        "e74b8111ae860aeb936e4cb160b90b5341086ea7e04da922cbb1adf7fee9a112",
    ),
    (
        "resunet48",
        "checkpoints/resunet48_60ep/epoch_060.pt",
        "c003d1632f801f9fb5a4f2018c6878636aa3c7b36e4c44d3bf3923fe27768ddf",
    ),
]

EREC_POSTPROCESS = {
    "low_threshold": 0.20,
    "high_threshold": 0.35,
    "min_component_pixels": 0,
    "min_line_length_m": 2.0,
    "orientation_min_norm": 0.20,
    "preserve_junction_links": True,
    "simplify_px": 0.0,
    "diagonal_suppression": True,
    "min_skeleton_component_px": 12,
}

MEAN = np.asarray([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.asarray([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(relative_path: str, expected_sha256: str):
    path = ROOT / relative_path
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {relative_path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise SystemExit(f"checkpoint hash mismatch for {relative_path}: {actual} != {expected_sha256}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = dict(checkpoint.get("config", {}).get("model", {}))
    model_cfg["pretrained"] = False
    model = build_model(model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.cuda().eval()
    return model


def resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-csv", default="data/raw/test/Test.csv")
    parser.add_argument("--images-dir", default="data/raw/test/images")
    parser.add_argument("--sample-submission", default="data/raw/test/SampleSubmission.csv")
    parser.add_argument("--output", default="submissions/submission_ensemble.csv")
    parser.add_argument("--tta", choices=["none", "c4", "d4"], default="d4")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test row limit.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; see docs/SETUP.md")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be > 0")

    test_csv = resolve(args.test_csv)
    images_dir = resolve(args.images_dir)
    sample_submission = resolve(args.sample_submission)
    output = resolve(args.output)

    frame = pd.read_csv(test_csv, dtype={"ID": str})
    if args.limit is not None:
        frame = frame.head(args.limit)
    id_col = "ID"
    mpp_col = "metres_per_pixel"
    if id_col not in frame.columns or mpp_col not in frame.columns:
        raise SystemExit(f"missing columns in {test_csv}")

    started = time.time()
    models = [(name, load_model(path, sha)) for name, path, sha in MODELS]
    print(f"loaded {len(models)} models: {[name for name, _ in models]}", flush=True)

    kwargs = build_postprocess_kwargs(EREC_POSTPROCESS, orientation=None, use_directional_nms=False)
    weights = np.float32(1.0 / len(models))
    geoms = []
    with torch.no_grad():
        for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Ensemble"):
            tile_id = str(getattr(row, id_col))
            with Image.open(images_dir / f"{tile_id}.png") as image:
                arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
            avg_prob = None
            for _name, model in models:
                prob = np.asarray(predict_prob_tta(model, tensor, args.tta), dtype=np.float32)
                avg_prob = weights * prob if avg_prob is None else avg_prob + weights * prob
            geom = probability_to_geometry(
                avg_prob, float(getattr(row, mpp_col)), **kwargs
            )
            geoms.append(geometry_to_wkt(geom))

    ids = frame[id_col].astype(str).tolist()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_submission(
        ids,
        geoms,
        str(output),
        sample_path=str(sample_submission) if sample_submission.is_file() and args.limit is None else None,
    )
    validation = validate_submission(
        str(output),
        sample_path=str(sample_submission) if sample_submission.is_file() and args.limit is None else None,
        expected_rows=len(frame),
    )
    empty = sum(1 for geom in geoms if "EMPTY" in geom)
    elapsed = time.time() - started
    print(
        f"WROTE {output} rows={len(geoms)} empty={empty} bytes={output.stat().st_size} "
        f"sha256={sha256_file(output)} validation={validation} wall={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
