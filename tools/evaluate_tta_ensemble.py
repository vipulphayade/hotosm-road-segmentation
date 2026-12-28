"""Evaluate single / ensemble / C4 / D4 TTA / soup modes on the validation split.

Local pixelised proxy only (``roadseg.eval_fullpath.score_fullpath``), never
the official competition scorer. Full-path parameters default to low=0.20,
high=0.45, min_component_pixels=0, min_line_length_m=0, simplify_px=0
(skeleton only, tolerance 1 m) and are CLI-configurable via
``--low/--high/--min-line-length-m/--min-component-pixels/--simplify-px/
--tolerance-m`` (defaults are backward compatible).

Per-checkpoint model construction uses
``roadseg.model_resunet.build_model`` with the merged config
``{**config.model, **checkpoint.config.model, pretrained: False}`` so both
MultiTaskUNet and ResUNet34 checkpoints load (weights come from the
checkpoint state_dict; no pretrained download).

Modes
-----
* ``single``   : first checkpoint only, no TTA.
* ``ensemble`` : mean sigmoid centreline probability over all checkpoints,
  no TTA.
* ``c4``       : 4 rotation (rot90) TTA on the first checkpoint.
* ``d4``       : 8 transforms (4 rotations x horizontal flip) on the first
  checkpoint.
* ``ens_d4``   : per-checkpoint D4 TTA, averaged over all checkpoints and
  all 8 transforms.
* ``soup``     : weight average (uniform ``model soup``) of the *first two*
  checkpoints' state_dicts into one model (same architecture required;
  keys/shapes verified), then a single identity pass. Internally the soup
  model is appended after the loaded models, i.e. at index
  ``n_checkpoints`` in the per-checkpoint prob cache.

Orientation averaging is NOT needed / performed: scoring uses the skeleton
full path (``score_fullpath`` -> ``probability_to_geometry`` with
``orientation=None``, ``use_directional_nms=False``), so only the scalar
centreline probability map is TTA-averaged. If a directional/orientation
path were used, vectors would need rotating/reflecting as in
``roadseg.augment.apply_d4``; that is out of scope here.

Forward transform (per ``roadseg.augment.apply_d4`` spatial logic, applied
to the last two dims): first ``torch.rot90(x, k, dims=(-2, -1))``, then,
if flip, ``torch.flip(x, dims=(-1,))``.  I.e. ``y = Flip(Rot_k(x))``.

Inverse transform: flip is self-inverse and is applied last in the forward
direction, so it is undone first; then the rotation is undone with
``rot90`` by ``(-k) % 4`` (== ``4 - k`` for k != 0).  I.e.
``x = Rot_k^{-1}(Flip^{-1}(y)) = Rot_{(-k)%4}(Flip(y))``.
Unit sanity is covered by ``tests/test_tta.py`` (identity for all 8 combos).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roadseg.dataset import RoadTileDataset
from roadseg.eval_fullpath import score_fullpath
from roadseg.metrics import BufferedCounts
from roadseg.model_resunet import build_model
from roadseg.utils import load_yaml

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is a project dependency
    def tqdm(iterable=None, **_kwargs):  # type: ignore
        return iterable if iterable is not None else []

# Default full-path scoring parameters (CLI-overridable; defaults below keep
# the historic fixed behaviour backward compatible).
LOW = 0.20
HIGH = 0.45
MIN_COMPONENT_PIXELS = 0
MIN_LINE_LENGTH_M = 0.0
SIMPLIFY_PX = 0.0
TOLERANCE_M = 1.0

ALL_MODES = ("single", "ensemble", "c4", "d4", "ens_d4", "soup")
IDENTITY = (0, False)
C4_COMBOS: tuple[tuple[int, bool], ...] = tuple((k, False) for k in range(4))
D4_COMBOS: tuple[tuple[int, bool], ...] = tuple(
    (k, flip) for k in range(4) for flip in (False, True)
)

MODE_DESCRIPTIONS = {
    "single": "first checkpoint, identity only",
    "ensemble": "mean sigmoid prob over all checkpoints, identity only",
    "c4": "4 rotations (rot90), first checkpoint",
    "d4": "8 transforms (4 rotations x horizontal flip), first checkpoint",
    "ens_d4": "8 D4 transforms per checkpoint, averaged over checkpoints",
    "soup": "uniform weight average of first two checkpoints, identity only (single-pass)",
}


# ---------------------------------------------------------------------------
# Spatial D4 helpers (importable; used by tests/test_tta.py)
# ---------------------------------------------------------------------------

def _validate_square_for_odd_rotation(x: torch.Tensor, k: int) -> None:
    if int(k) % 2 and x.shape[-2] != x.shape[-1]:
        raise ValueError(
            "90-degree D4 rotations require square tiles "
            f"(got spatial shape {tuple(x.shape[-2:])} for k={k})"
        )


def apply_spatial_forward(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Forward D4: rot90 by ``k`` CCW, then horizontal flip if requested.

    Mirrors the spatial part of ``roadseg.augment.apply_d4`` (rot first,
    then ``torch.flip(..., dims=(-1,))``) on the last two dims.
    """
    if not torch.is_tensor(x):
        raise TypeError("apply_spatial_forward expects a torch.Tensor")
    k = int(k) % 4
    _validate_square_for_odd_rotation(x, k)
    y = x
    if k:
        y = torch.rot90(y, k=k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y.contiguous()


def apply_spatial_inverse(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Inverse of :func:`apply_spatial_forward`.

    Forward is ``Flip(Rot_k(x))``; inverse undoes flip first (self-inverse),
    then rotation via ``rot90`` by ``(-k) % 4``.
    """
    if not torch.is_tensor(y):
        raise TypeError("apply_spatial_inverse expects a torch.Tensor")
    k = int(k) % 4
    _validate_square_for_odd_rotation(y, k)
    x = y
    if flip:
        x = torch.flip(x, dims=(-1,))
    inv_k = (-k) % 4
    if inv_k:
        x = torch.rot90(x, k=inv_k, dims=(-2, -1))
    return x.contiguous()


# Backwards-friendly aliases
forward_transform = apply_spatial_forward
inverse_transform = apply_spatial_inverse


def parse_modes(tokens: list[str] | tuple[str, ...]) -> list[str]:
    """Parse ``--modes`` tokens (space- and/or comma-separated, or ``all``)."""
    flat: list[str] = []
    for token in tokens:
        for part in str(token).split(","):
            part = part.strip()
            if part:
                flat.append(part)
    if not flat or flat == ["all"]:
        return list(ALL_MODES)
    if "all" in flat:
        raise SystemExit("--modes: use either 'all' alone or explicit mode names")
    unknown = [m for m in flat if m not in ALL_MODES]
    if unknown:
        raise SystemExit(f"Unknown mode(s): {unknown}; valid modes: {list(ALL_MODES)}")
    # Dedupe, preserving requested order.
    seen: set[str] = set()
    modes: list[str] = []
    for m in flat:
        if m not in seen:
            seen.add(m)
            modes.append(m)
    return modes


def required_transforms(
    modes: list[str], n_checkpoints: int
) -> dict[int, list[tuple[int, bool]]]:
    """Which (ckpt_index, (k, flip)) forwards are needed for ``modes``.

    Reuse means e.g. ``ens_d4`` subsumes the identity/D4 forwards of the
    other modes; each distinct forward is computed once per tile.
    """
    if n_checkpoints <= 0:
        raise ValueError("n_checkpoints must be positive")
    needed: dict[int, set[tuple[int, bool]]] = {}

    def add(idx: int, combos) -> None:
        needed.setdefault(idx, set()).update(combos)

    for mode in modes:
        if mode == "single":
            add(0, [IDENTITY])
        elif mode == "ensemble":
            for i in range(n_checkpoints):
                add(i, [IDENTITY])
        elif mode == "c4":
            add(0, C4_COMBOS)
        elif mode == "d4":
            add(0, D4_COMBOS)
        elif mode == "ens_d4":
            for i in range(n_checkpoints):
                add(i, D4_COMBOS)
        elif mode == "soup":
            if n_checkpoints < 2:
                raise ValueError("mode 'soup' requires at least 2 checkpoints (first two are weight-averaged)")
            # Virtual soup model appended at index n_checkpoints by main().
            add(n_checkpoints, [IDENTITY])
        else:
            raise ValueError(f"unknown mode {mode!r}")
    order = {combo: i for i, combo in enumerate(D4_COMBOS)}
    return {
        idx: sorted(combos, key=lambda c: order[c])
        for idx, combos in sorted(needed.items())
    }


def combine_mode_prob(
    mode: str,
    probs_by_ckpt: dict[int, dict[tuple[int, bool], torch.Tensor]],
    n_checkpoints: int,
) -> torch.Tensor:
    """Average cached per-transform sigmoid probs ([H, W] tensors) per mode."""
    if mode == "single":
        return probs_by_ckpt[0][IDENTITY]
    if mode == "ensemble":
        stacked = torch.stack(
            [probs_by_ckpt[i][IDENTITY] for i in range(n_checkpoints)]
        )
        return stacked.mean(dim=0)
    if mode == "c4":
        stacked = torch.stack([probs_by_ckpt[0][c] for c in C4_COMBOS])
        return stacked.mean(dim=0)
    if mode == "d4":
        stacked = torch.stack([probs_by_ckpt[0][c] for c in D4_COMBOS])
        return stacked.mean(dim=0)
    if mode == "ens_d4":
        stacked = torch.stack(
            [probs_by_ckpt[i][c] for i in range(n_checkpoints) for c in D4_COMBOS]
        )
        return stacked.mean(dim=0)
    if mode == "soup":
        # Soup model is virtual checkpoint index n_checkpoints (see
        # required_transforms); its prob is a single identity pass through
        # the weight-averaged model, not a prob average of checkpoints 0/1.
        return probs_by_ckpt[n_checkpoints][IDENTITY]
    raise ValueError(f"unknown mode {mode!r}")


def forwards_per_tile(mode: str, n_checkpoints: int) -> int:
    """Conceptual forwards/tile for a mode in isolation (before reuse)."""
    if mode == "single":
        return 1
    if mode == "ensemble":
        return n_checkpoints
    if mode == "c4":
        return 4
    if mode == "d4":
        return 8
    if mode == "ens_d4":
        return 8 * n_checkpoints
    if mode == "soup":
        return 1
    raise ValueError(f"unknown mode {mode!r}")


# ---------------------------------------------------------------------------
# Checkpoint handling (predict.py precedence, replicated locally)
# ---------------------------------------------------------------------------

def _expand_checkpoints(tokens: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for token in tokens:
        # Allow comma-separated lists in a single shell token as well.
        parts = [p.strip() for p in str(token).split(",") if p.strip()]
        for part in parts:
            if any(ch in part for ch in "*?["):
                matches = sorted(glob.glob(part))
                if not matches:
                    raise SystemExit(f"No checkpoint matches glob: {part!r}")
                candidates = [Path(m) for m in matches]
            else:
                candidates = [Path(part)]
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


def build_model_for_checkpoint(
    checkpoint: dict,
    model_cfg_fallback: dict,
    device: torch.device,
) -> torch.nn.Module:
    """Build a model via the ``build_model`` factory with merged config.

    Merged config is ``{**fallback, **checkpoint.config.model,
    pretrained: False}`` so ResUNet34 checkpoints load from their
    state_dict (no pretrained download) and MultiTaskUNet checkpoints keep
    working (the factory's MultiTask branch ignores ``pretrained``).
    """
    ck_model = (
        checkpoint.get("config", {}).get("model", {})
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("config"), dict)
        else {}
    )
    if not isinstance(ck_model, dict):
        ck_model = {}
    merged = {**(model_cfg_fallback or {}), **ck_model, "pretrained": False}
    return build_model(merged).to(device)


def average_state_dicts(state_dicts) -> dict:
    """Uniformly average state_dicts, verifying identical keys/shapes.

    Floating-point tensors are averaged (in float32); non-floating tensors
    (e.g. ``num_batches_tracked``) are taken from the first state_dict
    after verifying shape/key equality. Raises ``ValueError`` on any key
    or shape mismatch (i.e. different architectures).
    """
    sds = list(state_dicts)
    if len(sds) < 2:
        raise ValueError("soup requires at least two state_dicts to average")
    first = sds[0]
    keys0 = set(first.keys())
    averaged: dict = {}
    for key in first.keys():
        ref = first[key]
        acc = None
        for sd in sds:
            if set(sd.keys()) != keys0:
                raise ValueError(
                    "soup: state_dict keys differ (different architectures): "
                    f"missing={sorted(keys0 - set(sd.keys()))[:5]} "
                    f"extra={sorted(set(sd.keys()) - keys0)[:5]}"
                )
            tensor = sd[key]
            if tuple(tensor.shape) != tuple(ref.shape):
                raise ValueError(
                    f"soup: shape mismatch for {key!r}: "
                    f"{tuple(ref.shape)} vs {tuple(tensor.shape)}"
                )
            if torch.is_tensor(ref) and ref.dtype.is_floating_point:
                t = tensor.detach().to("cpu", torch.float64)
                acc = t.clone() if acc is None else acc + t
            elif acc is None:
                acc = tensor.detach().clone() if torch.is_tensor(tensor) else tensor
        if torch.is_tensor(ref) and ref.dtype.is_floating_point:
            averaged[key] = (acc / len(sds)).to(ref.device).to(ref.dtype)
        else:
            averaged[key] = acc.to(ref.device) if torch.is_tensor(acc) else acc
    return averaged


# Alias with a soup-centric name.
soup_state_dict = average_state_dicts


def make_soup_model(model_a: torch.nn.Module, model_b: torch.nn.Module) -> torch.nn.Module:
    """Return a copy of ``model_a`` with weights averaged with ``model_b``.

    Verifies same architecture (state_dict keys/shapes via
    :func:`average_state_dicts`); raises ``ValueError`` otherwise.
    """
    import copy

    if type(model_a) is not type(model_b):
        raise ValueError(
            f"soup: model types differ ({type(model_a).__name__} vs "
            f"{type(model_b).__name__}); same architecture required"
        )
    averaged = average_state_dicts([model_a.state_dict(), model_b.state_dict()])
    soup_model = copy.deepcopy(model_a)
    soup_model.load_state_dict(averaged)
    soup_model.eval()
    return soup_model


def predict_transformed_probs(
    model: torch.nn.Module,
    x: torch.Tensor,
    combos: list[tuple[int, bool]],
) -> dict[tuple[int, bool], torch.Tensor]:
    """Sigmoid centreline probs ([H, W], on x's device) for each combo.

    ``x`` is ``[1, C, H, W]``. Transforms in ``combos`` are batched into one
    forward (GroupNorm has no cross-batch dependence); each prob is then
    inverse-transformed back to the original orientation. Orientation head
    output is ignored (skeleton-only scoring; see module docstring).
    """
    if len(x.shape) != 4 or x.shape[0] != 1:
        raise ValueError(f"x must be [1,C,H,W], got {tuple(x.shape)}")
    if not combos:
        return {}
    batch = torch.cat(
        [apply_spatial_forward(x, k, flip) for (k, flip) in combos], dim=0
    )
    with torch.no_grad():
        out = model(batch)
        probs = torch.sigmoid(out["centerline_logits"]).float()
    result: dict[tuple[int, bool], torch.Tensor] = {}
    for i, (k, flip) in enumerate(combos):
        prob_t = probs[i : i + 1]  # [1,1,H',W'] in transformed orientation
        inv = apply_spatial_inverse(prob_t, k, flip)
        result[(k, flip)] = inv[0, 0]
    return result


# ---------------------------------------------------------------------------
# Scoring helpers (mirroring tools/evaluate_checkpoints.py)
# ---------------------------------------------------------------------------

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


class _ModeAccumulator:
    def __init__(self, mode: str):
        self.mode = mode
        self.all = BufferedCounts()
        self.nonempty = BufferedCounts()
        self.empty = BufferedCounts()
        self.stats_all = _new_fullpath_stats()
        self.stats_nonempty = _new_fullpath_stats()
        self.stats_empty = _new_fullpath_stats()

    def add(self, counts: BufferedCounts, stats: dict, is_nonempty_ref: bool) -> None:
        self.all += counts
        _accumulate_fullpath_stats(self.stats_all, stats)
        if is_nonempty_ref:
            self.nonempty += counts
            _accumulate_fullpath_stats(self.stats_nonempty, stats)
        else:
            self.empty += counts
            _accumulate_fullpath_stats(self.stats_empty, stats)

    def to_dict(self, n_checkpoints: int) -> dict:
        empty_dict = _counts_dict(self.empty)
        empty_dict["empty_fp_pixels"] = int(self.empty.predicted_pixels)
        empty_dict.update(self.stats_empty)
        all_dict = _counts_dict(self.all)
        all_dict.update(self.stats_all)
        nonempty_dict = _counts_dict(self.nonempty)
        nonempty_dict.update(self.stats_nonempty)
        return {
            "mode": self.mode,
            "description": MODE_DESCRIPTIONS[self.mode],
            "forwards_per_tile_conceptual": int(
                forwards_per_tile(self.mode, n_checkpoints)
            ),
            "all": all_dict,
            "nonempty_ref": nonempty_dict,
            "empty_ref": empty_dict,
            "empty_fp_pixels": int(self.empty.predicted_pixels),
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate single/ensemble/C4/D4-TTA modes on val tiles with the "
            "local full-path buffered-centreline proxy (not official scores)."
        )
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help=(
            "One or more checkpoint paths/globs in order; first is used for "
            "single/c4/d4. E.g. checkpoints/hedge_fixed_mpp/epoch_040.pt "
            "checkpoints/baseline/best.pt"
        ),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["all"],
        help=(
            "Modes: single ensemble c4 d4 ens_d4 soup (space or comma separated), "
            "or 'all' (default; soup requires >=2 checkpoints)."
        ),
    )
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--images-dir", default="data/raw/train/images")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only evaluate the first N validation tiles.")
    parser.add_argument("--low", type=float, default=LOW, help="Hysteresis low threshold (default 0.20).")
    parser.add_argument("--high", type=float, default=HIGH, help="Hysteresis high threshold (default 0.45).")
    parser.add_argument("--min-line-length-m", type=float, default=MIN_LINE_LENGTH_M,
                        dest="min_line_length_m", help="Min line length in metres (default 0).")
    parser.add_argument("--min-component-pixels", type=int, default=MIN_COMPONENT_PIXELS,
                        dest="min_component_pixels", help="Min component pixels (default 0).")
    parser.add_argument("--simplify-px", type=float, default=SIMPLIFY_PX,
                        dest="simplify_px", help="Geometry simplify tolerance in px (default 0).")
    parser.add_argument("--tolerance-m", type=float, default=TOLERANCE_M,
                        dest="tolerance_m", help="Buffered tolerance in metres (default 1.0).")
    parser.add_argument("--out", default="logs/eval_tta_ensemble.json")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer or omitted.")
    if not (0.0 <= args.low <= args.high <= 1.0):
        raise SystemExit(f"--low/--high must satisfy 0<=low<=high<=1 (got {args.low}/{args.high}).")
    if args.min_line_length_m < 0 or args.min_component_pixels < 0 or args.simplify_px < 0 or args.tolerance_m < 0:
        raise SystemExit("--min-line-length-m/--min-component-pixels/--simplify-px/--tolerance-m must be >= 0.")

    modes = parse_modes(args.modes)
    checkpoint_paths = _expand_checkpoints(args.checkpoints)
    n_checkpoints = len(checkpoint_paths)
    try:
        needed = required_transforms(modes, n_checkpoints)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    total_forwards_per_tile = sum(len(v) for v in needed.values())

    t_start = time.perf_counter()
    cfg = load_yaml(args.config)
    columns = cfg.get("columns", {}) or {}
    image_cfg = cfg.get("image", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    targets_cfg = cfg.get("targets", {}) or {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load all checkpoints (factory per-checkpoint, pretrained=False). ---
    t_models_start = time.perf_counter()
    models: list[torch.nn.Module] = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise SystemExit(
                f"Checkpoint {checkpoint_path} has no 'model_state' entry; "
                "expected a dict checkpoint saved by the training tools."
            )
        model = build_model_for_checkpoint(checkpoint, model_cfg, device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        models.append(model)
        del checkpoint
    # --- Soup: weight-average of the FIRST TWO checkpoints (virtual index
    # n_checkpoints, appended after the loaded models). Same architecture
    # (type + state_dict keys/shapes) is required and verified. ---
    soup_checkpoints = None
    if "soup" in modes:
        if n_checkpoints < 2:
            raise SystemExit("mode 'soup' requires at least 2 checkpoints.")
        try:
            soup_model = make_soup_model(models[0], models[1])
        except ValueError as exc:
            raise SystemExit(f"soup failed: {exc}") from exc
        models.append(soup_model)
        soup_checkpoints = [str(checkpoint_paths[0]), str(checkpoint_paths[1])]
    model_load_s = time.perf_counter() - t_models_start

    # --- Reference masks via RoadTileDataset once, cached. ---
    t_ref_start = time.perf_counter()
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
        image_size=int(image_cfg["size"])
        if "size" in image_cfg and image_cfg["size"] is not None
        else None,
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
    reference_build_s = time.perf_counter() - t_ref_start

    mean = np.asarray(
        image_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32
    ).reshape(1, 1, 3)
    std = np.asarray(
        image_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32
    ).reshape(1, 1, 3)
    images_dir = Path(args.images_dir)

    accumulators = {mode: _ModeAccumulator(mode) for mode in modes}
    n_nonempty_ref = 0
    n_empty_ref = 0

    t_eval_start = time.perf_counter()
    for idx in tqdm(range(n_tiles), total=n_tiles, desc="TTA/ensemble eval"):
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
                f"Tile {record['id']!r} image shape {arr.shape[:2]} "
                f"!= reference shape {reference.shape}"
            )
        x = torch.from_numpy(
            ((arr.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1).copy()
        ).unsqueeze(0).to(device)

        is_nonempty_ref = bool(reference.any())
        n_nonempty_ref += int(is_nonempty_ref)
        n_empty_ref += int(not is_nonempty_ref)

        # Per-checkpoint, per-transform probs (each needed forward once).
        probs_by_ckpt: dict[int, dict[tuple[int, bool], torch.Tensor]] = {}
        for ckpt_idx, combos in needed.items():
            probs_by_ckpt[ckpt_idx] = predict_transformed_probs(
                models[ckpt_idx], x, combos
            )

        for mode in modes:
            prob_t = combine_mode_prob(mode, probs_by_ckpt, n_checkpoints)
            probability = prob_t.float().cpu().numpy()
            counts, _geom, stats = score_fullpath(
                probability,
                reference,
                mpp,
                low=float(args.low),
                high=float(args.high),
                min_component_pixels=int(args.min_component_pixels),
                min_line_length_m=float(args.min_line_length_m),
                tolerance_m=float(args.tolerance_m),
                simplify_px=float(args.simplify_px),
            )
            accumulators[mode].add(counts, stats, is_nonempty_ref)
    eval_s = time.perf_counter() - t_eval_start
    wall_time_s = time.perf_counter() - t_start

    results = [accumulators[m].to_dict(n_checkpoints) for m in modes]
    ranked = sorted(results, key=lambda r: r["all"]["f1_proxy"], reverse=True)

    payload = {
        "checkpoints": [str(p) for p in checkpoint_paths],
        "config": str(args.config),
        "val_csv": str(args.val_csv),
        "images_dir": str(args.images_dir),
        "modes_requested": list(modes),
        "device": str(device),
        "n_tiles": int(n_tiles),
        "n_nonempty_ref_tiles": int(n_nonempty_ref),
        "n_empty_ref_tiles": int(n_empty_ref),
        "limit": args.limit,
        "model_classes": [type(m).__name__ for m in models[:n_checkpoints]],
        "soup_checkpoints": soup_checkpoints,
        "params_proxy": {
            "low": float(args.low),
            "high": float(args.high),
            "min_component_pixels": int(args.min_component_pixels),
            "min_line_length_m": float(args.min_line_length_m),
            "simplify_px": float(args.simplify_px),
            "tolerance_m": float(args.tolerance_m),
        },
        "actual_forwards_per_tile_after_reuse": int(total_forwards_per_tile),
        "wall_time_s": float(wall_time_s),
        "timing_s": {
            "model_load": float(model_load_s),
            "reference_cache_build": float(reference_build_s),
            "inference_and_scoring": float(eval_s),
            "total": float(wall_time_s),
        },
        "results": results,
        "ranked_modes": [r["mode"] for r in ranked],
        "orientation_averaging": (
            "not_applicable: skeleton-only full path scores the scalar "
            "centreline sigmoid probability; orientation head is ignored, "
            "so no orientation-vector averaging/rotation is needed."
        ),
        "note_proxy": (
            "Local pixelised buffered-centreline proxy (full-path "
            "skeleton->WKT->raster via score_fullpath), micro-aggregated "
            "over tiles; not the official scorer. First checkpoint is used "
            "for single/c4/d4; ensemble/ens_d4 average sigmoid probs over "
            "ALL --checkpoints given; soup is the uniform weight average "
            "of the FIRST TWO checkpoints (soup_checkpoints), single-pass."
        ),
    }

    out_path = Path(args.out)
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Ranked table (descending all-tile F1).
    print(f"Wrote {out_path}  (wall_time_s={wall_time_s:.1f})")
    print(f"{'mode':<10} {'F1_all':>8} {'P_all':>8} {'R_all':>8} "
          f"{'F1_nonempty':>12} {'empty_fp':>10} {'pred_px':>10}")
    for r in ranked:
        a = r["all"]
        print(f"{r['mode']:<10} {a['f1_proxy']:>8.4f} {a['precision_proxy']:>8.4f} "
              f"{a['recall_proxy']:>8.4f} {r['nonempty_ref']['f1_proxy']:>12.4f} "
              f"{r['empty_fp_pixels']:>10d} {a['predicted_pixels']:>10d}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
