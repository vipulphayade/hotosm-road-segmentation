# Reproduce the HOTOSM road-network extraction pipeline

This guide documents how the submitted systems were trained, evaluated and converted into submissions. Challenge data and trained checkpoints are **not redistributed**; place challenge data under `data/raw/` as described in [`data/README.md`](data/README.md) and retrain from the provided configs.

**Reproducibility disclaimer:** the pipeline (splits, seeds, configs, models, targets, TTA, post-processing and CLI commands) is fully specified so results can be re-derived. However, CUDA/BF16 training and DataLoader execution are not bitwise deterministic and checkpoint selection is empirical. Retraining is expected to reproduce the methodology and comparable performance within normal scientific/statistical tolerance, **not** guaranteed bitwise-identical checkpoints, submission CSVs, or the exact reported score. The scores in [`docs/RESULTS.md`](docs/RESULTS.md) are measured outcomes from the original runs.

## 1. Best system

The best submitted system is an equal-weight ensemble of:

1. **HRNet-W18 train-all**, D4 + Erec (`checkpoints/hrnet_all_40ep/epoch_030.pt`)
2. **ResUNet34**, D4 (`checkpoints/resunet34/best.pt`)
3. **ResUNet48**, D4 (`checkpoints/resunet48_60ep/epoch_060.pt`)

Each model is run with D4 test-time augmentation; float32 probabilities are averaged per tile before the Erec post-processor. Challenge score: **0.5458** (Buffered 0.5616 / APLS 0.5574 / TOPO 0.4889).

## 2. Environment

Verified environment: Windows 11, NVIDIA RTX 5080 (16 GB VRAM), Python 3.14.4, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, SMP 0.6.0, timm 1.0.32.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt
```

Set cache locations if desired (PowerShell):

```powershell
$env:TORCH_HOME = "$PWD\.cache\torch"
$env:HF_HOME = "$PWD\.cache\huggingface"
```

Run one GPU job at a time.

## 3. Data

Downloaded challenge archives should be mapped to:

| Archive content | Location |
|---|---|
| `Train.csv` | `data/raw/train/Train.csv` |
| Training images | `data/raw/train/images/` (7,246 PNGs) |
| `Test.csv` | `data/raw/test/Test.csv` |
| Test images | `data/raw/test/images/` (4,548 PNGs) |
| `SampleSubmission.csv` | `data/raw/test/SampleSubmission.csv` |

Expected columns: `ID`, `geometry`, `metres_per_pixel` for training; test metadata has `ID` and `metres_per_pixel`.

## 4. Splits

```powershell
python tools/create_id_block_split.py
python tools/make_train_all.py
```

Expected split: 6,098 train / 1,088 validation / 60 guard-band excluded (seed 42, block size 32, guard band 2, validation fraction 0.15). `make_train_all.py` creates the 7,246-row deduplicated union in original `Train.csv` order.

## 5. Training (checkpoints are not shipped)

```powershell
python tools/train_baseline.py --config configs/exp40_hrnet_w18.yaml
python tools/train_baseline.py --config configs/exp40_hrnet_w18_all.yaml
python tools/train_baseline.py --config configs/baseline_resunet34.yaml
python tools/train_baseline.py --config configs/baseline_resunet48_60ep.yaml
```

The original train-all HRNet run stopped after saving `epoch_030.pt` (DataLoader worker error); `epoch_030.pt` was the selected checkpoint. Retraining runs the same configs but is not bitwise deterministic; checkpoints/metrics will be comparable rather than identical. The hashes below document the identity of the original run artifacts for provenance only (the files are not in this repository).

### Original checkpoint provenance (not shipped)

| Path | Bytes | SHA-256 |
|---|---:|---|
| `checkpoints/hrnet_w18_40ep/epoch_030.pt` | 65,171,525 | `6aae128ec4d94dbf8c269b6c5cea24ad88e56746c9c8b49def4db70393164b59` |
| `checkpoints/hrnet_all_40ep/epoch_030.pt` | 65,171,525 | `b34aeab505516769607e0293a1b34356dca19ca0a3c14a0c90c36dd47789c2cd` |
| `checkpoints/resunet34/best.pt` | — | `e74b8111ae860aeb936e4cb160b90b5341086ea7e04da922cbb1adf7fee9a112` |
| `checkpoints/resunet48_60ep/epoch_060.pt` | — | `c003d1632f801f9fb5a4f2018c6878636aa3c7b36e4c44d3bf3923fe27768ddf` |

## 6. Inference

Inference commands below assume checkpoints exist locally at the documented paths (for example, after retraining or if original run checkpoints are retained privately). Exact submission reproduction is not guaranteed across retraining runs.

Single models:

```powershell
python tools/predict.py --config configs/inference_hrnet_all_d4_erec.yaml --tta d4
python tools/predict.py --config configs/inference_hrnet40_d4_erec.yaml --tta d4
python tools/predict.py --config configs/inference_hrnet40_d4.yaml --tta d4
python tools/predict.py --config configs/inference_resunet48.yaml --tta d4
python tools/predict.py --config configs/inference_resunet.yaml --tta d4
```

Do not overwrite existing submission files when verifying. Copy a config to a temporary config with a different `output_csv`, then compare with `tools/validate_submission.py`.

Headline ensemble:

```powershell
python tools/generate_ensemble_submission.py --tta d4 --output submissions/submission_ensemble.csv
```

The ensemble script verifies checkpoint SHA-256 hashes, runs D4 TTA per model, averages probabilities in float32 and applies the Erec post-processor.

## 7. Validation and tests

```powershell
python -m pytest -q
python tools/verify_roundtrip.py
python tools/validate_submission.py --submission submissions/submission_ensemble.csv --sample data/raw/test/SampleSubmission.csv
```

Local evaluation tools:

```powershell
python tools/evaluate_checkpoints.py --checkpoints checkpoints/hrnet_w18_40ep/epoch_030.pt
python tools/evaluate_tta_ensemble.py --checkpoints checkpoints/hrnet_all_40ep/epoch_030.pt checkpoints/resunet48_60ep/epoch_060.pt --modes d4 ens_d4
```

## 8. Known limitations

- No local official APLS/TOPO evaluator; local scores are Buffered Centreline F1 proxy values only.
- The train-all checkpoint includes validation tiles in training; its local validation metrics are in-sample monitoring only.
- Retraining is expected to be scientifically comparable (same data protocol, configs and evaluation), but exact checkpoints, CSV hashes and the exact reported score are not guaranteed due to CUDA/BF16 nondeterminism and empirical checkpoint selection.
- Original checkpoints, challenge imagery and generated submission files are not included in this repository. Reported results are measured outcomes of the original runs.
