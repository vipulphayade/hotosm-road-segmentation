# Centreline extraction and graph post-processing

`src/roadseg/postprocess.py` converts centreline probability maps into vector `MULTILINESTRING` geometry.

## Pipeline

1. Optional directional non-maximum suppression (used only with models trained with an orientation loss).
2. Hysteresis thresholding with `low_threshold` / `high_threshold`.
3. Optional removal of small connected components.
4. Morphological skeletonisation.
5. Optional suppression of diagonal stair-step artefacts.
6. Skeleton component filtering (`min_skeleton_component_px`).
7. Tracing skeleton pixels into line segments, with optional junction-link preservation.
8. Segment length filtering in metres (`min_line_length_m`).
9. Optional simplification (disabled for headline submissions).
10. WKT `MULTILINESTRING` serialisation clipped to the tile bounds.

## Headline settings (`Erec`)

| Parameter | Value |
|---|---|
| `low_threshold` | 0.20 |
| `high_threshold` | 0.35 |
| `min_component_pixels` | 0 |
| `min_line_length_m` | 2.0 |
| `preserve_junction_links` | true |
| `diagonal_suppression` | true |
| `min_skeleton_component_px` | 12 |
| `simplify_px` | 0.0 |

This configuration favours recall while removing tiny isolated fragments and preserving junction connectivity. Thresholds were selected on the frozen validation split using the local Buffered Centreline F1 proxy.

## Design notes

- **Boundary handling:** endpoints near tile borders are not pruned; a line touching a tile edge may continue beyond the crop.
- **Gap bridging:** no global gap bridging is applied in headline candidates; false bridges can create shortcuts and hurt APLS/TOPO.
- **Spur pruning:** physical metre thresholds are used rather than pixel thresholds.
- **Simplification:** disabled for headline submissions to avoid shifting the centreline beyond the 1 m tolerance.
- **Empty outputs:** tiles with no extracted skeleton produce `MULTILINESTRING EMPTY`.

## Output contract

Each submission has columns `ID,geometry,metres_per_pixel` in that order, one row per test tile, `metres_per_pixel` blank, and WKT geometry in original tile pixel coordinates. Validation is available through `tools/validate_submission.py` and `src/roadseg/submission.py`.
