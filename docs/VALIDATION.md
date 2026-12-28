# Validation protocol

## ID-block split

The released training CSV does not include city or georeference columns, so validation is built from grouped tile-ID blocks rather than a random split:

```powershell
python tools/create_id_block_split.py
```

Default configuration:

| Parameter | Value |
|---|---|
| Validation fraction | 0.15 |
| Block size | 32 IDs |
| Guard band | 2 blocks |
| Seed | 42 |

Result: **6,098 train / 1,088 validation / 60 guard-band excluded** tiles. The guard band prevents adjacent ID blocks from crossing the train/validation boundary. Split outputs live under `data/splits/` (not committed).

`tools/make_train_all.py` builds `train_all.csv` as the deduplicated 7,246-row union of train + validation + guard-band tiles, preserving the original `Train.csv` ID order.

## In-sample monitoring caveat

The train-all HRNet-W18 checkpoint was trained on all 7,246 training tiles, including the validation split. Local validation scores for that checkpoint are **in-sample monitoring only** and are not comparable to frozen-split results.

## Metric policy

- Local evaluation uses the pixelised Buffered Centreline F1 proxy only; official APLS/TOPO are not implemented locally.
- Post-processing parameters and model selection on frozen-split models use only the validation split.
- The headline three-model ensemble includes the train-all HRNet and the two ResUNet models; its reported score is the challenge-platform score shown in [`RESULTS.md`](RESULTS.md).
- Stratified reporting distinguishes empty-reference and non-empty-reference tiles where supported by the evaluation tools.

## Leakage controls

- No test tile is used for training, threshold selection, calibration or pseudo-labelling.
- No external road labels are used to construct, adjust or validate submissions (see [`DATA_POLICY.md`](DATA_POLICY.md)).
- Normalisation statistics are fixed ImageNet constants.
- Pretrained encoders are recorded with source and licence in [`EXTERNAL_DATA.md`](EXTERNAL_DATA.md).

## Reproducibility checks

- `python -m pytest -q` covers geometry, targets, dataset, metrics, models, losses, post-processing, TTA and submission validation.
- `python tools/verify_roundtrip.py` runs synthetic geometry/target round-trip checks.
- `python tools/validate_submission.py --submission <file> --sample <SampleSubmission.csv>` checks schema, row count, WKT type, bounds and ID order.
