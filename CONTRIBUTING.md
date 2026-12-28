# Contributing

Thanks for considering a contribution. Please open an issue to discuss significant changes before starting a pull request.

## Development setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,plot]"
python -m pytest -q
```

## Guidelines

- Write small, typed, testable functions; keep I/O separate from geometry, targets, models and metrics.
- Validate inputs at public API boundaries and raise actionable errors.
- Add or update tests for every behaviour change (`tests/`).
- Keep coordinates explicit: pixel space, top-left origin, X right, Y down; never silently swap `(x, y)` and `[row, column]`.
- Preserve the original test tile pixel coordinate system in any preprocessing or augmentation.
- Never feed `metres_per_pixel` or other image metadata into the model as a predictive feature.
- Do not use AutoML or paid services requiring payment details.
- Do not commit challenge data, checkpoints, large logs, credentials or generated submissions.
- Document new pretrained weights and external datasets with source, release, licence and intended use.

## Data and ethics rules

- Test tiles are for inference only. Never obtain or reconstruct road labels for test tiles from online maps, OSM, APIs or other external sources.
- Never use test labels or test-image pseudo-labels for training, fine-tuning, calibration or post-processing.
- Do not use external road datasets in reported experiments without disclosure and licence review.
- See [`docs/DATA_POLICY.md`](docs/DATA_POLICY.md) and [`docs/EXTERNAL_DATA.md`](docs/EXTERNAL_DATA.md).

## Reporting experiments

State the hypothesis, change, split, seed, hardware/software, metrics, resource use, result, interpretation and next action. Distinguish local Buffered Centreline F1 proxy numbers from official APLS/TOPO challenge scores.

## Pull request checklist

- [ ] `python -m pytest -q` passes.
- [ ] New/changed behaviour has tests.
- [ ] Docs and config comments are updated.
- [ ] No data, checkpoints, logs, submissions or secrets are committed.
- [ ] No unrelated third-party names, links or ranking comparisons are added to the repository.
- [ ] Paths and keys in configs remain relative to the repository root.
