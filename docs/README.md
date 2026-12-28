# Documentation

Start with the [project README](../README.md). This folder contains the technical reference and public documentation for the repository.

## Core guides

- [`DATASET.md`](DATASET.md) — task data layout, coordinate contract, label semantics, target generation and splits.
- [`MODEL_DESIGN.md`](MODEL_DESIGN.md) — model family, multi-task heads, losses, augmentation and test-time augmentation.
- [`POSTPROCESSING.md`](POSTPROCESSING.md) — probability-to-vector extraction, graph-aware cleanup and WKT export.
- [`EVALUATION.md`](EVALUATION.md) — metric definitions and the local proxy caveats.
- [`VALIDATION.md`](VALIDATION.md) — ID-block split, guard band and validation protocol.
- [`RESULTS.md`](RESULTS.md) — verified local validation and challenge-score results.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — clean-run checklist and environment contract.

## Provenance and responsible use

- [`DATA_POLICY.md`](DATA_POLICY.md) — test-label firewall, metadata policy and ethical constraints.
- [`EXTERNAL_DATA.md`](EXTERNAL_DATA.md) — pretrained encoder provenance and licence register.
- [`MODEL_CARD.md`](MODEL_CARD.md) — intended use, limitations and evaluation notes.
- [`DATA_CARD.md`](DATA_CARD.md) — dataset summary, splits and licensing notes.

## Operations

- [`SETUP.md`](SETUP.md) — Windows/Linux environment setup and GPU verification.
- [`COMMANDS.md`](COMMANDS.md) — common training, evaluation, prediction and validation commands.

The full end-to-end reproduction guide is [`../REPRODUCE.md`](../REPRODUCE.md).
