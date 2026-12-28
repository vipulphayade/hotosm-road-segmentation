# Notebooks

These notebooks document and reproduce the workflow in auditable steps. They call the reusable, tested functions in `src/roadseg/` and `tools/`; complex logic is not duplicated in notebook cells.

1. `00_environment_and_data_audit.ipynb` — environment, archive layout, CSV schema, pixel scales, coordinate overlays, empty-tile review.
2. `01_preprocess_and_targets.ipynb` — geometry round-trip checks and exact on-the-fly target construction.
3. `02_validation_and_training.ipynb` — frozen ID-block split, train-all union and training configuration.
4. `03_error_analysis.ipynb` — local proxy evaluation, stratified failures and metric caveats.
5. `04_inference_and_submission.ipynb` — test inference, vector conversion, CSV generation and submission checks.

GPU or file-writing steps are wrapped in environment guards (`RUN_*`) so opening a notebook does not trigger expensive work. Set the corresponding environment variable to `1` to execute a guarded step.

See [`../docs/README.md`](../docs/README.md) for the full documentation index and [`../REPRODUCE.md`](../REPRODUCE.md) for the end-to-end command guide.
