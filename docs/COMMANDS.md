# Common commands

All commands are run from the repository root unless noted.

## Environment and audit

```powershell
python tools/check_environment.py
python tools/inspect_dataset.py --train-csv data/raw/train/Train.csv --images-dir data/raw/train/images
python tools/preview_tile.py --csv data/raw/train/Train.csv --images-dir data/raw/train/images --id <ID>
python tools/verify_roundtrip.py
python -m pytest -q
```

## Splits

```powershell
python tools/create_id_block_split.py
python tools/make_train_all.py
python tools/create_loco_splits.py --help
```

## Training

```powershell
python tools/train_baseline.py --config configs/exp40_hrnet_w18.yaml
python tools/train_baseline.py --config configs/exp40_hrnet_w18_all.yaml
python tools/train_baseline.py --config configs/baseline_resunet34.yaml
python tools/train_baseline.py --config configs/baseline_resunet48_60ep.yaml
python tools/train_baseline.py --config configs/exp40_convnext_t_fb1k.yaml
```

## Evaluation (local proxy)

```powershell
python tools/evaluate_checkpoints.py --checkpoints checkpoints/hrnet_w18_40ep/epoch_030.pt
python tools/evaluate_tta_ensemble.py --checkpoints checkpoints/hrnet_all_40ep/epoch_030.pt checkpoints/resunet48_60ep/epoch_060.pt --modes d4 ens_d4
python tools/sweep_postprocess.py --help
```

## Inference and submission

```powershell
python tools/predict.py --config configs/inference_hrnet_all_d4_erec.yaml --tta d4
python tools/predict.py --config configs/inference_resunet48.yaml --tta d4
python tools/generate_ensemble_submission.py --tta d4 --output submissions/submission_ensemble.csv
python tools/validate_submission.py --submission submissions/submission_ensemble.csv --sample data/raw/test/SampleSubmission.csv
```

## Notebooks

The `notebooks/` folder contains auditable notebooks:

1. `00_environment_and_data_audit.ipynb`
2. `01_preprocess_and_targets.ipynb`
3. `02_validation_and_training.ipynb`
4. `03_error_analysis.ipynb`
5. `04_inference_and_submission.ipynb`

Each GPU/writing step is guarded by an environment flag (`RUN_*`) so opening a notebook does not start expensive work.
