# Data card

## Dataset

| Attribute | Value |
|---|---|
| Name | HOTOSM African Highway Segmentation Challenge dataset |
| Training tiles | 7,246 labelled 256 × 256 RGB PNG aerial tiles |
| Test tiles | 4,548 unlabelled 256 × 256 RGB PNG aerial tiles |
| Training regions | Freetown (Sierra Leone), Nairobi (Kenya), Stellenbosch (South Africa) |
| Labels | OpenStreetMap-derived road centrelines as WKT `MULTILINESTRING` |
| Metadata | Tile `ID`, `geometry`, `metres_per_pixel` |
| Redistribution | Not included in this repository |

## Label characteristics

- Approximately 1,719 training tiles have empty geometries in the dataset audit.
- `metres_per_pixel` is ~0.2477–0.2985 (median ~0.2953) in the training set.
- Coordinates are pixel-space: top-left origin, X right, Y down, clipped to `[0, 256]`.
- Training geometry convention was verified with image overlays.

## Splits

| Split | Tiles | Notes |
|---|---:|---|
| Train | 6,098 | ID-block grouped |
| Validation | 1,088 | Frozen split, seed 42 |
| Guard band | 60 | Excluded from train/validation evaluation |
| Train-all | 7,246 | Union used for train-all HRNet; validation in-sample |

Split artifacts are generated under `data/splits/` (not committed).

## Preprocessing

- Images loaded as RGB; normalised with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- Targets generated at fixed target scale 0.2953 m/px unless config overrides.
- `metres_per_pixel` is not a model input.
- Augmentation: D4 rotations/reflections, photometric jitter; train-all adds scale augmentation.

## Known limitations and biases

- No city or georeference metadata is present in the released CSV.
- Empty OSM geometries are not verified absence of roads.
- Regions and sensors differ from the challenge test distribution; generalisation is uncertain.
- See [`DATA_POLICY.md`](DATA_POLICY.md) for handling rules and [`DATASET.md`](DATASET.md) for the technical contract.

## Licensing

Challenge imagery and labels are governed by their original terms; they are not redistributed here. This repository's original code and documentation are MIT licensed (see [`../LICENSE`](../LICENSE)).
