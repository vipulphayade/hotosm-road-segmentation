# Reproducibility

Everything needed to re-derive the pipeline is tracked in this repository except the challenge data and trained checkpoints (not redistributed). The complete command-level guide is [`../REPRODUCE.md`](../REPRODUCE.md).

**Scope of reproducibility:** retraining from these configs is expected to reproduce the methodology and comparable performance within normal scientific/statistical tolerance. It is **not** guaranteed to reproduce bitwise-identical checkpoints, submission CSVs, or the exact reported score because CUDA/BF16 training and DataLoader execution are not deterministic and checkpoint selection is empirical. Reported scores are measured outcomes of the original runs.

## Environment contract

| Component | Verified value |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 5080, 16 GB VRAM |
| Python | 3.14.4 (also works on 3.10+ with matching PyTorch) |
| PyTorch | 2.11.0+cu128 |
| TorchVision | 0.26.0+cu128 |
| SMP / timm | 0.6.0 / 1.0.32 |
| Precision | BF16 |

Exact direct dependencies: [`../requirements.lock.txt`](../requirements.lock.txt).

## Data and splits

1. Place challenge data under `data/raw/train/` and `data/raw/test/` (see [`../data/README.md`](../data/README.md)).
2. Run `python tools/create_id_block_split.py` → 6,098 train / 1,088 validation / 60 guard tiles.
3. Run `python tools/make_train_all.py` → 7,246-row `train_all.csv`.

## Training

```powershell
python tools/train_baseline.py --config configs/exp40_hrnet_w18.yaml       # split-train HRNet-W18
python tools/train_baseline.py --config configs/exp40_hrnet_w18_all.yaml   # train-all HRNet-W18
python tools/train_baseline.py --config configs/baseline_resunet34.yaml    # ResUNet34
python tools/train_baseline.py --config configs/baseline_resunet48_60ep.yaml  # ResUNet48
```

Training is not expected to be bit-identical across runs, GPU or library versions; retrain and evaluate with the documented protocol rather than expecting identical weights.

## Original checkpoint provenance (not distributed)

The original run checkpoints are not in this repository. Their paths and hashes are listed for provenance; if retained privately, place them at these paths:

| Path | Bytes | SHA-256 |
|---|---:|---|
| `checkpoints/hrnet_w18_40ep/epoch_030.pt` | 65,171,525 | `6aae128ec4d94dbf8c269b6c5cea24ad88e56746c9c8b49def4db70393164b59` |
| `checkpoints/hrnet_all_40ep/epoch_030.pt` | 65,171,525 | `b34aeab505516769607e0293a1b34356dca19ca0a3c14a0c90c36dd47789c2cd` |
| `checkpoints/resunet34/best.pt` | — | `e74b8111ae860aeb936e4cb160b90b5341086ea7e04da922cbb1adf7fee9a112` |
| `checkpoints/resunet48_60ep/epoch_060.pt` | — | `c003d1632f801f9fb5a4f2018c6878636aa3c7b36e4c44d3bf3923fe27768ddf` |

The original train-all HRNet run stopped after saving `epoch_030.pt` due to a DataLoader worker failure; `epoch_030.pt` was the selected checkpoint for the reported submission. A retraining run should follow the same config but may not match the original weights or metrics exactly.

## Inference

Single-model candidates:

```powershell
python tools/predict.py --config configs/inference_hrnet_all_d4_erec.yaml --tta d4
python tools/predict.py --config configs/inference_hrnet40_d4.yaml --tta d4
python tools/predict.py --config configs/inference_resunet48.yaml --tta d4
python tools/predict.py --config configs/inference_resunet.yaml --tta d4
```

Headline ensemble (HRNet-W18 train-all + ResUNet34 + ResUNet48, equal weights, D4, Erec):

```powershell
python tools/generate_ensemble_submission.py --tta d4 --output submissions/submission_ensemble.csv
```

## Validation

```powershell
python -m pytest -q
python tools/verify_roundtrip.py
python tools/validate_submission.py --submission submissions/submission_ensemble.csv --sample data/raw/test/SampleSubmission.csv
```

## Determinism caveats

- Seeds are fixed (`42`), but CUDA kernels, BF16 accumulation and DataLoader worker order can produce numerical differences.
- Checkpoint selection is empirical (for example, `resunet34/best.pt` depends on validation-proxy selection and HRNet checkpoints are tied to epoch 030), so retraining can land on a different local optimum.
- Retraining is expected to be scientifically comparable to the reported runs within normal nondeterministic/statistical tolerance, but **not guaranteed to reproduce the exact 0.5458 score, bitwise-identical checkpoints, or identical CSV hashes**.
- Compare output geometry and schema with `tools/validate_submission.py`; exact CSV SHA-256 reproduction would require identical weights and hardware/software stack.
- Local scores are Buffered Centreline F1 proxies only; official APLS/TOPO require the challenge evaluator.
