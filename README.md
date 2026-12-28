# HOTOSM Aerial Road-Network Segmentation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-104%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Task](https://img.shields.io/badge/task-road%20centreline%20segmentation-orange.svg)](#pipeline-at-a-glance)

A metric-aware, process-reproducible deep-learning pipeline for segmenting road centrelines from 256 × 256 aerial tiles and converting them to WKT `MULTILINESTRING` geometries.

Built for the **HOTOSM African Highway Segmentation Challenge**. The best submitted system — an equal-weight ensemble of HRNet-W18, ResUNet34 and ResUNet48 with D4 test-time augmentation and graph-aware post-processing — achieved a challenge score of **0.5458** (Buffered Centreline F1 **0.5616** / APLS **0.5574** / TOPO F1 **0.4889**).

## At a glance

| | |
|---|---|
| **Task** | Road-centreline segmentation and vectorisation from aerial imagery |
| **Input** | 256 × 256 RGB PNG tile |
| **Output** | WKT `MULTILINESTRING` in original tile pixel coordinates |
| **Training data** | 7,246 labelled tiles (HOTOSM challenge; not redistributed) |
| **Validation** | ID-block split: 6,098 train / 1,088 validation / 60 guard-band tiles (seed 42) |
| **Best model** | HRNet-W18 (train-all) + ResUNet34 + ResUNet48, D4 TTA, Erec post-processing |
| **Best score** | **0.5458** weighted challenge score |
| **Stack** | Python 3.10+, PyTorch, SMP, timm, OpenCV, Shapely, scikit-image, pytest |

## Highlights

- **Metric-aware multi-task targets:** centreline heatmap, physical-distance support band, orientation field and presence label derived from geometry and scale.
- **Strong encoders, no external road data:** trained only on challenge tiles from ImageNet-1K pretrained HRNet-W18 and ResNet-34 backbones; ConvNeXt-Tiny was also screened.
- **Graph-aware vectorisation:** hysteresis thresholding, skeleton tracing, junction-link preservation, diagonal suppression and component filtering.
- **D4 test-time augmentation and probability ensembling:** four rotations plus four reflections, float32 probability averaging before vectorisation.
- **Leakage-safe workflow:** no test-label lookup, map matching, pseudo-labelling or metadata features.
- **Engineered for reproducibility:** pinned dependencies, configs, split scripts, CLI tools, notebooks, provenance hashes and 104 unit/contract tests.

## Pipeline at a glance

```text
┌──────────────────────────────────────┐
│ 256 × 256 RGB aerial tile            │
└──────────────────┬───────────────────┘
                   │  ImageNet normalisation
                   ▼
┌──────────────────────────────────────┐
│ Multi-task segmentation model        │
│  ├─ centreline heatmap   (primary)   │
│  ├─ road-support mask    (auxiliary) │
│  └─ orientation / presence (optional)│
└──────────────────┬───────────────────┘
                   │  sigmoid probabilities
                   ▼
┌──────────────────────────────────────┐
│ D4 TTA: 4 rotations + 4 reflections  │
│ average probabilities per tile       │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Erec graph-aware post-processing     │
│ hysteresis → skeleton → cleanup →WKT │
└──────────────────┬───────────────────┘
                   │
                   ▼
   WKT MULTILINESTRING (tile pixels)
```

For the final system, probabilities from three models are averaged (equal weights) before post-processing; geometries are never blended after vectorisation.

## Results

Challenge scores for submitted systems. Weighted score = `0.50 × Buffered F1 + 0.30 × APLS + 0.20 × TOPO`.

| System | Buffered F1 | APLS | TOPO F1 | Weighted |
|---|---:|---:|---:|---:|
| **HRNet-W18 train-all + ResUNet34 + ResUNet48, D4 + Erec** | **0.5616** | **0.5574** | **0.4889** | **0.5458** |
| HRNet-W18 train-all + ResUNet48, clean threshold | 0.5590 | 0.5281 | 0.4381 | 0.52555 |
| HRNet-W18 train-all, D4 + Erec | 0.5488 | 0.5238 | 0.4512 | 0.52178 |
| HRNet-W18 (split-train), D4 | 0.5568 | 0.5096 | 0.4329 | 0.51786 |
| ResUNet48, D4 | 0.5544 | 0.5260 | 0.4043 | 0.51586 |
| ResUNet34, D4 | 0.5500 | 0.5176 | 0.4229 | 0.51486 |
| ResUNet48, single pass | 0.5406 | 0.5160 | 0.3886 | 0.50282 |
| Fixed-scale multi-task U-Net baseline | 0.5123 | 0.4623 | 0.3757 | 0.46998 |
| From-scratch multi-task U-Net baseline | 0.5024 | 0.4522 | 0.3635 | 0.45956 |

Local validation uses a pixelised Buffered Centreline F1 **proxy** only; no official local APLS/TOPO evaluator is included. Full tables and caveats: [`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/EVALUATION.md`](docs/EVALUATION.md).

### Selected models

| Model | Backbone | Training data | Original checkpoint (not shipped) |
|---|---|---|---|
| HRNet-W18 (split-train) | `tu-hrnet_w18` — ImageNet-1K, MIT | 6,098 frozen-split tiles | `checkpoints/hrnet_w18_40ep/epoch_030.pt` |
| HRNet-W18 (train-all) | `tu-hrnet_w18` — ImageNet-1K, MIT | all 7,246 tiles | `checkpoints/hrnet_all_40ep/epoch_030.pt` |
| ResUNet34 | ResNet-34 — `IMAGENET1K_V1` | 6,098 tiles | `checkpoints/resunet34/best.pt` |
| ResUNet48 | ResNet-34, `base_channels: 48` | 6,098 tiles | `checkpoints/resunet48_60ep/epoch_060.pt` |

## Repository layout

```text
.
├── README.md                  # Project showcase
├── REPRODUCE.md               # End-to-end training / evaluation / inference guide
├── CHANGELOG.md               # Version history
├── BUILD_INFO.md              # Verified environment and verification notes
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CITATION.cff
├── LICENSE
├── pyproject.toml             # Metadata, dependencies, pytest/ruff config
├── requirements.txt
├── requirements.lock.txt      # Pinned verified environment
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── pull_request_template.md
├── configs/                   # Training and inference YAML configs
├── data/
│   └── README.md              # Expected data layout (data is git-ignored)
├── docs/
│   ├── README.md              # Documentation index
│   ├── DATASET.md             # Coordinates, targets, splits, metadata policy
│   ├── MODEL_DESIGN.md        # Architectures, losses, augmentation, TTA
│   ├── POSTPROCESSING.md      # Skeletonisation and graph cleanup
│   ├── EVALUATION.md          # Metric definitions and proxy caveats
│   ├── VALIDATION.md          # ID-block split protocol and leakage controls
│   ├── RESULTS.md             # Verified result tables
│   ├── DATA_POLICY.md         # Test-label firewall and responsible use
│   ├── EXTERNAL_DATA.md       # Pretrained encoder provenance
│   ├── MODEL_CARD.md
│   ├── DATA_CARD.md
│   ├── REPRODUCIBILITY.md     # Environment and clean-run contract
│   ├── SETUP.md               # Windows/Linux setup
│   └── COMMANDS.md            # Common CLI commands
├── notebooks/                 # Auditable workflow notebooks (00–04)
├── src/roadseg/               # Reusable Python package
├── tests/                     # Unit and contract tests
└── tools/                     # CLI tools: data, training, evaluation, inference
```

Generated artifacts (`checkpoints/`, `logs/`, `submissions/`, `data/raw/`, `data/splits/`) are git-ignored.

## Quick start

```powershell
# 1. Environment (verified: Python 3.14.4, PyTorch 2.11.0+cu128)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt
# development install: pip install -e ".[dev,plot]"

# 2. Verify environment and tests
python tools/check_environment.py
python -m pytest -q

# 3. Add challenge data under data/raw/{train,test}/ (see data/README.md)

# 4. Build the frozen split and train-all union
python tools/create_id_block_split.py
python tools/make_train_all.py
```

Training, inference and submission validation:

```powershell
python tools/train_baseline.py --config configs/exp40_hrnet_w18.yaml
python tools/train_baseline.py --config configs/exp40_hrnet_w18_all.yaml
python tools/train_baseline.py --config configs/baseline_resunet34.yaml
python tools/train_baseline.py --config configs/baseline_resunet48_60ep.yaml

python tools/predict.py --config configs/inference_hrnet_all_d4_erec.yaml --tta d4
python tools/generate_ensemble_submission.py --tta d4 --output submissions/submission_ensemble.csv
python tools/validate_submission.py --submission submissions/submission_ensemble.csv --sample data/raw/test/SampleSubmission.csv
```

See [`REPRODUCE.md`](REPRODUCE.md) for the full training, evaluation and inference guide, checkpoint provenance hashes and runtime notes.

## Reproducibility scope and disclaimer

Trained checkpoints and challenge data are **not distributed** in this repository. The repo documents the complete process — data contract, splits, seeds, configs, architectures, losses, augmentation, TTA, post-processing and CLI commands — so results can be re-derived by retraining.

Because CUDA/BF16 training and DataLoader execution are not bitwise deterministic and checkpoint selection is empirical, rerunning training is expected to reproduce the methodology and **comparable performance within normal scientific and statistical tolerance**, but it is **not guaranteed to produce bitwise-identical checkpoints, identical submission CSVs, or the exact reported score (0.5458)**. Reported numbers are measured outcomes of the original runs, provided as evidence — not a promise of exact re-execution.

## Limitations

- **Local metric is a proxy:** the included Buffered Centreline F1 implementation is pixelised and can differ from the official scorer; APLS/TOPO are not implemented locally.
- **Split is ID-block grouped:** it is not a geographic split and may be optimistic for unseen cities, sensors or imaging conditions.
- **Train-all metrics are in-sample:** validation tiles for the train-all HRNet checkpoint were included in training.
- **Empty labels are ambiguous:** empty training geometries mean unmapped roads, not verified absence of roads.
- **Retraining varies:** exact CSV reproduction is not guaranteed across runs or hardware/software stacks.

## Responsible use and provenance

- Test tiles are used for inference only: no external label lookup, map matching, pseudo-labelling or calibration on test data.
- `metres_per_pixel` is used only for geometric preprocessing and physical-length evaluation — never as a model input feature.
- No external road datasets were used for reported models. Pretrained encoders are ImageNet-1K only; see [`docs/EXTERNAL_DATA.md`](docs/EXTERNAL_DATA.md).
- Challenge data and trained checkpoints are not redistributed. Original code and documentation are MIT-licensed; third-party data, labels and weights remain subject to their own terms.

See [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

## Documentation

Full index: [`docs/README.md`](docs/README.md). Popular entry points:

| Guide | What you will find |
|---|---|
| [`docs/DATASET.md`](docs/DATASET.md) | Coordinate contract, target generation, scale policy, splits |
| [`docs/MODEL_DESIGN.md`](docs/MODEL_DESIGN.md) | Architectures, losses, augmentation, D4 TTA, ensemble |
| [`docs/POSTPROCESSING.md`](docs/POSTPROCESSING.md) | Hysteresis, skeleton tracing, Erec settings, WKT export |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Verified score tables and local validation screens |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Environment contract, checkpoint provenance, caveats |
| [`REPRODUCE.md`](REPRODUCE.md) | End-to-end commands from data placement to submission |
| [`docs/COMMANDS.md`](docs/COMMANDS.md) | Command reference |
| [`docs/SETUP.md`](docs/SETUP.md) | Windows/Linux setup and GPU verification |

## Citation and licence

If you use this repository, cite it using [`CITATION.cff`](CITATION.cff). Original code and documentation are released under the [MIT License](LICENSE). Challenge data, OpenStreetMap labels and third-party pretrained weights remain subject to their own terms.
