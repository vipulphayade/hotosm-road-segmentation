# Evaluation

## Challenge metric

The challenge evaluates vector road networks with a weighted aggregate:

| Component | Weight | Meaning |
|---|---:|---|
| Buffered Centreline F1 (micro) | 50% | Predicted and reference centreline pixels matched within 1 m; pooled pixel counts across the split. |
| Average Path Length Similarity (APLS) | 30% | Shortest-path length agreement between predicted and reference road graphs within each tile. |
| TOPO F1 | 20% | Local network reachability/branch agreement around corresponding points. |

Scores are in `[0, 1]`; higher is better.

## Local proxy

`src/roadseg/metrics.py` provides a **pixelised Buffered Centreline F1 proxy**:

- both predicted and reference geometries are rasterised onto the tile grid;
- a Euclidean distance transform is computed with `metres_per_pixel`;
- a pixel matches when its distance to the other network is at most the tolerance (default 1 m);
- counts are micro-aggregated across tiles.

This implementation is a **local proxy**, not the official scorer. Its score can differ from the official metric because of rasterisation width, sub-pixel placement, buffering semantics, geometry clipping and empty-graph edge cases.

## APLS and TOPO

No local official APLS/TOPO implementation is included. Local validation numbers in this repository are Buffered Centreline F1 proxy measurements only. Reported challenge scores (Buffered/APLS/TOPO components and weighted aggregate) come from the challenge platform and are kept separate from local proxy numbers in [`RESULTS.md`](RESULTS.md).

## Reporting rules

- Report each component separately and the weighted aggregate where available.
- Stratify results by empty/non-empty reference tiles.
- Never label a proxy score as official APLS or TOPO.
- Keep validation metrics for frozen-split models separate from in-sample monitoring for train-all models.

`tools/evaluate_checkpoints.py` and `tools/evaluate_tta_ensemble.py` implement the local proxy evaluation used during development.
