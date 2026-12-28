# Dataset and target contract

## Task data

- **Training tiles:** 7,246 labelled 256 × 256 RGB PNG tiles.
- **Test tiles:** 4,548 unlabelled 256 × 256 RGB PNG tiles.
- Training metadata: tile `ID`, WKT `geometry` (road centrelines) and `metres_per_pixel`.
- Some training geometries are empty (`MULTILINESTRING EMPTY`): these mean *no mapped road was supplied*, not proof that no road exists physically.

The challenge imagery and labels are **not redistributed** in this repository. Place downloaded files under `data/raw/` as described in [`../data/README.md`](../data/README.md).

## Coordinate contract

All coordinates use original tile pixel space:

- two-dimensional coordinates;
- origin `(0, 0)` at the top-left;
- X increases to the right (`x = column`);
- Y increases downward (`y = row`);
- output geometry is WKT `MULTILINESTRING` clipped to the tile bounds.

Image arrays are `[row, column] == [y, x]`; Shapely coordinates are `(x, y)`. The training geometry convention was verified against real images using overlays before model development.

## Target construction

`src/roadseg/targets.py` converts each geometry and per-tile pixel scale into:

| Target | Semantics |
|---|---|
| `centerline` | One-pixel binary raster of the reference centreline. |
| `heatmap` | Gaussian heatmap of physical distance to the centreline. |
| `road_support` | Physical-distance support band around the centreline (a modelling target, not a road-width mask). |
| `orientation` | Undirected double-angle vector `(sin 2θ, cos 2θ)`; masked where local orientation is ambiguous. |
| `presence` | Tile-level road-presence label. |

Physical lengths are converted with `sigma_pixels = sigma_metres / metres_per_pixel`. The headline models use a constant target scale of **0.2953 m/px** (`fixed_target_metres_per_pixel`) so target construction is stable across the released scale values.

## Scale metadata policy

`metres_per_pixel` is **never fed to the network as an input feature**. It is used only for:

- geometric target construction at a common ground scale;
- physical lengths in post-processing (line filtering and thresholds);
- the 1 m physical tolerance in the evaluation proxy.

Predictions are always exported in the original tile pixel coordinate system.

## Splits

`tools/create_id_block_split.py` builds a grouped split from tile ID blocks:

| Split | Tiles |
|---|---:|
| Train | 6,098 |
| Validation | 1,088 |
| Guard-band excluded | 60 |
| **Total** | **7,246** |

Defaults: `--val-fraction 0.15 --block-size 32 --guard-band 2 --seed 42`. The split is ID-block grouped rather than geographic because the released CSV does not contain city coordinates.

`tools/make_train_all.py` builds the 7,246-row union `train_all.csv` used for the train-all HRNet-W18 model. Validation metrics for that checkpoint are in-sample monitoring only.

See [`VALIDATION.md`](VALIDATION.md) for protocol details and [`DATA_CARD.md`](DATA_CARD.md) for dataset notes.
