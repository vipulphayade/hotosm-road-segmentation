# Data placement

This repository does **not** redistribute challenge imagery, labels or external datasets.

Expected extracted layout:

```text
data/
├── raw/
│   ├── train/
│   │   ├── Train.csv
│   │   └── images/                 # one <ID>.png per row (7,246 tiles)
│   └── test/
│       ├── Test.csv
│       ├── SampleSubmission.csv
│       └── images/                 # one <ID>.png per row (4,548 tiles)
├── processed/                      # generated caches; ignored by git
└── splits/                         # generated split CSVs; ignored by git
```

## Expected columns

- `ID`: tile identifier; always read as a string so leading zeros are preserved.
- `geometry` (training only): WKT road-centreline geometry.
- `metres_per_pixel`: ground distance represented by one pixel.

## Coordinate convention

Training and submission geometries are in original 256 × 256 tile pixel coordinates:

- origin `(0, 0)` at the top-left;
- X increases to the right (`x = column`);
- Y increases downward (`y = row`);
- geometries are clipped to `[0, 256]`.

Verify the training geometry convention against real images with `tools/preview_tile.py` before training. See [`../docs/DATASET.md`](../docs/DATASET.md) for the full target and metadata policy.

## Splits

`python tools/create_id_block_split.py` writes `data/splits/train.csv`, `val.csv`, `excluded_guard_band.csv` and `split_manifest.json`. `python tools/make_train_all.py` writes the 7,246-row union `train_all.csv`. These files are generated and git-ignored.

## Rules

- Do not redistribute challenge data.
- Do not obtain or reconstruct labels for test tiles from online sources; see [`../docs/DATA_POLICY.md`](../docs/DATA_POLICY.md).
- `metres_per_pixel` is used only for geometric preprocessing/evaluation, never as a model input feature.
