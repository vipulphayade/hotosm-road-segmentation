# Changelog

## 0.5.0 — Final models, ensembles and public showcase

- Added HRNet-W18 multi-task training (`tu-hrnet_w18`, ImageNet-1K) with D4 + photometric augmentation, BF16 training and split-train / train-all configurations.
- Added custom ResUNet34 / ResUNet48 models with optional orientation and presence heads.
- Added SMP U-Net wrapper with exact timm tag handling (`tu-convnext_tiny.fb_in1k` experiment).
- Added graph-aware Erec post-processing (junction-link preservation, diagonal suppression, minimum skeleton component filtering).
- Added D4 TTA probability averaging and ensemble submission generation (`tools/generate_ensemble_submission.py`).
- Added frozen ID-block split (seed 42, guard band) and train-all union builder.
- Added evaluated baseline, ResUNet, HRNet and ensemble submissions; best challenge score 0.5458.
- Updated README, documentation set, model/data cards and contributor/security policies for public showcase.

## 0.4.0 — Test-data leakage controls

- Documented strict prohibition on obtaining or reconstructing test-tile labels from external sources.
- Restricted external datasets to independent documented use only; prevented map matching to test tiles.
- Adopted conservative no-test-pseudo-labelling policy.

## 0.3.0 — Competition compliance and metadata policy

- Restricted `metres_per_pixel` to geometric preprocessing/evaluation, never a model feature.
- Documented open-source package, pretrained-weight and no-AutoML requirements.
- Added provenance register for external data and pretrained weights.

## 0.2.0 — Workstation workflow and reproducibility

- Added Windows/RTX 5080 setup guidance, storage layout and reproducibility checklist.
- Added pinned direct dependencies and environment check tooling.

## 0.1.0 — Initial starter kit

- Added geometry parsing/serialization, pixel-bounds checks and coordinate contract.
- Added metric-scaled centreline heatmap, support-band, orientation and presence targets.
- Added CSV-backed tile dataset and lightweight multi-task U-Net.
- Added Buffered Centreline F1 proxy, hysteresis/skeleton tracing and WKT conversion.
- Added training, inference, dataset inspection and submission validation tools.
- Added unit tests and initial technical documentation.
