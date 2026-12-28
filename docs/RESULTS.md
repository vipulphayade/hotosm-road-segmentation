# Results

All numbers below are measured outcomes from the project's original verified runs (checkpoints are not redistributed). Challenge scores are official platform scores (competitive split); local scores are the pixelised Buffered Centreline F1 proxy only.

**Retraining disclaimer:** the repository documents the full training and evaluation process. Re-running training is expected to reproduce the methodology and comparable performance within normal scientific/statistical tolerance, but exact reproduction of checkpoints, submission CSVs or the reported 0.5458 score is not guaranteed because CUDA/BF16 training is non-deterministic and checkpoint selection is empirical. These numbers are evidence from the original runs, not a guarantee of bitwise re-execution.

## Challenge scores

Weighted score = `0.50 × Buffered Centreline F1 + 0.30 × APLS + 0.20 × TOPO`.

| System | Buffered F1 | APLS | TOPO F1 | Weighted | Notes |
|---|---:|---:|---:|---:|---|
| **Three-model ensemble, D4 + Erec** | **0.5616** | **0.5574** | **0.4889** | **0.5458** | Best result: HRNet-W18 (train-all) + ResUNet34 + ResUNet48, equal probability weights |
| Two-model ensemble, clean threshold | 0.5590 | 0.5281 | 0.4381 | 0.52555 | HRNet-W18 train-all + ResUNet48, D4, clean threshold |
| HRNet-W18 train-all, D4 + Erec | 0.5488 | 0.5238 | 0.4512 | 0.52178 | Single model, all 7,246 tiles |
| HRNet-W18 split-train, D4 | 0.5568 | 0.5096 | 0.4329 | 0.51786 | Single model, 6,098 training tiles |
| ResUNet48, D4 | 0.5544 | 0.5260 | 0.4043 | 0.51586 | Built from swept thresholds |
| ResUNet34, D4 | 0.5500 | 0.5176 | 0.4229 | 0.51486 | Built from swept thresholds |
| HRNet-W18 train-all, clean threshold | 0.5525 | 0.5129 | 0.4135 | 0.51282 | Threshold-only variant; lower than Erec |
| ResUNet48, single pass | 0.5406 | 0.5160 | 0.3886 | 0.50282 | No D4 TTA |
| Baseline hedge, fixed target scale | 0.5123 | 0.4623 | 0.3757 | 0.46998 | From-scratch multi-task U-Net baseline |
| Baseline, original settings | 0.5024 | 0.4522 | 0.3635 | 0.45956 | First end-to-end baseline |

### Observations

- Graph quality (APLS/TOPO) improves most when switching from raw thresholding to the Erec graph-aware post-processing.
- Probability ensembling across model families provides a further gain over the best single model.
- ResUNet34/ResUNet48 generalise well despite their simplicity, and contribute complementary predictions to the HRNet ensemble.

## Local validation model screens

Local validation on the frozen 1,088-tile split uses the Buffered Centreline F1 proxy after geometry conversion (`0.492937` for the HRNet-W18 split-train epoch-030 checkpoint with Erec post-processing).

| Experiment | Local proxy (Buffered F1) | Decision |
|---|---:|---|
| HRNet-W18 + ConvNeXt-Tiny 0.7/0.3 ensemble | 0.495823 | Not adopted; gain over HRNet alone small |
| HRNet-W18, D4 + Erec | 0.492937 | Selected single-model reference |
| ConvNeXt-Tiny (`fb_in1k`), best epoch | 0.480470 | Screened; below HRNet-W18 |

The local proxy is not the official scorer; see [`EVALUATION.md`](EVALUATION.md).

## Shipped approach

The final pipeline combines:

1. **HRNet-W18** trained on all 7,246 training tiles with 40-epoch schedule (`epoch_030.pt`).
2. **ResUNet34** (`base_channels: 32`) from the frozen-split run (`best.pt`).
3. **ResUNet48** (`base_channels: 48`) 60-epoch run (`epoch_060.pt`).

For each test tile, each model produces centreline probabilities with D4 TTA; the three probability maps are averaged with equal weights and passed through the Erec post-processor. See [`../REPRODUCE.md`](../REPRODUCE.md) for commands and the original checkpoint hashes used as provenance.
