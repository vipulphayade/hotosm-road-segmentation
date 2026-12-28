# Tools

All tools are run from the repository root. CLI paths are explicit; no tool silently guesses data paths.

## Data and environment

- `check_environment.py` — report package, PyTorch, CUDA and GPU status.
- `inspect_dataset.py` — inspect a labelled CSV, WKT sample, pixel scale and image presence.
- `verify_roundtrip.py` — synthetic WKT ↔ raster ↔ WKT round-trip checks.
- `preview_tile.py` — overlay one training geometry on its source image to verify coordinates.
- `create_id_block_split.py` — build the frozen ID-block split (`train.csv`, `val.csv`, guard band, manifest).
- `make_train_all.py` — build the 7,246-row `train_all.csv` union in original ID order.
- `create_loco_splits.py` — create leave-one-group-out split CSVs when a verified group column exists.

## Training

- `train_baseline.py` — train a configured model (`MultiTaskUNet`, `ResUNet34/48`, SMP U-Net) with explicit train/validation CSVs.

## Evaluation

- `evaluate_checkpoints.py` — local raw/full-path Buffered Centreline F1 proxy with stratified results.
- `evaluate_tta_ensemble.py` — evaluate single, C4, D4, ensemble and weight-soup modes on validation tiles.
- `sweep_postprocess.py` — threshold/post-process parameter sweeps on validation probabilities (local proxy only).

## Inference and submission

- `predict.py` — run single-model inference and write WKT `MULTILINESTRING` rows.
- `generate_ensemble_submission.py` — headline three-model ensemble (HRNet-W18 train-all + ResUNet34 + ResUNet48), equal probability weights, D4 TTA, Erec post-processing; verifies checkpoint SHA-256 hashes.
- `validate_submission.py` — check schema, row count, WKT type, bounds, duplicates and optional sample ID order.

## Notes

- Local scores are pixelised Buffered Centreline F1 proxies, not official APLS/TOPO.
- `predict.py` and `generate_ensemble_submission.py` require CUDA for full inference; see [`../docs/SETUP.md`](../docs/SETUP.md).
