# Security Policy

## Supported versions

Security fixes are applied to the latest `main` branch.

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's private vulnerability reporting feature on the repository's Security tab, or contact the maintainers directly through GitHub.

Include:

- a description of the issue and its impact;
- steps to reproduce;
- affected files or versions;
- any suggested mitigation.

## Data and secret hygiene

- Never commit challenge data, trained checkpoints, credentials, API tokens or private logs.
- Do not upload competition data or private files to third-party services.
- Generated artifacts (`checkpoints/`, `logs/`, `submissions/`, `data/raw/`, `data/splits/`) are git-ignored.
- Pretrained weights are downloaded only during training and cached locally under `TORCH_HOME` / `HF_HOME`; inference uses `pretrained=False`.

## Model and data integrity

Checkpoint provenance and SHA-256 values are documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`docs/EXTERNAL_DATA.md`](docs/EXTERNAL_DATA.md).
