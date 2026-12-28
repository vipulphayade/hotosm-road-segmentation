# Model card

## Model summary

- **Task:** road-centreline extraction from 256 × 256 RGB aerial tiles.
- **Output:** vector `MULTILINESTRING` geometry per tile in original pixel coordinates.
- **Architecture family:** multi-task U-Net (centreline heatmap + road-support mask; optional orientation/presence heads) with HRNet-W18, ResUNet34/48 or ConvNeXt-Tiny encoders.
- **Final system:** equal-weight probability ensemble of HRNet-W18 (train-all), ResUNet34 and ResUNet48, with D4 TTA and Erec post-processing.
- **Best reported challenge score:** 0.5458 weighted (Buffered 0.5616 / APLS 0.5574 / TOPO 0.4889).

## Intended use

- Research and engineering on aerial road-network extraction.
- Reproducible baselines for metric-aware centreline segmentation and vectorisation.
- Educational reference for multi-task segmentation, TTA and graph-aware post-processing.

## Out-of-scope use

- Safety-critical navigation or surveying without human verification.
- Any use that attempts to recover road labels for evaluation tiles from external sources.
- Claiming local proxy numbers are official APLS/TOPO scores.

## Training data

- 7,246 labelled 256 × 256 RGB tiles from the HOTOSM African Highway Segmentation Challenge, sourced from Freetown, Nairobi and Stellenbosch.
- Labels are OpenStreetMap-derived centrelines; empty geometries mean unmapped, not necessarily no road.
- No external road-label datasets were used.
- Pretrained encoders: ImageNet-1K only (see [`EXTERNAL_DATA.md`](EXTERNAL_DATA.md)).

## Evaluation

- Official challenge metric: weighted combination of Buffered Centreline F1 (50%), APLS (30%) and TOPO F1 (20%).
- Local validation: pixelised Buffered Centreline F1 proxy on an ID-block split with guard band (`6,098 / 1,088 / 60`).
- Local proxy is not the official scorer; official APLS/TOPO are computed by the challenge platform.

## Limitations and risks

- The split is ID-block grouped, not geographic; local scores may be optimistic for unseen cities or imaging conditions.
- Empty labels are ambiguous: they may reflect unmapped roads rather than no roads.
- `metres_per_pixel` is used only for geometry/preprocessing, not as a model feature.
- Exact CSV reproduction depends on checkpoint hashes and library versions; retraining is not bitwise deterministic.
- Thresholds and post-processing settings were tuned on validation and may need recalibration for new regions.

## Ethical and data-handling considerations

- Test tiles are used for inference only; no test-label reconstruction or pseudo-labelling.
- No redistribution of challenge data or pretrained weights in this repository.
- See [`DATA_POLICY.md`](DATA_POLICY.md) for the full policy.
