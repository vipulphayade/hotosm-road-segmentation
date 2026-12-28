# Build and verification notes

- Package version: **0.5.0**.
- Verified runtime environment: Windows 11, NVIDIA RTX 5080 (16 GB VRAM), Python 3.14.4, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, SMP 0.6.0, timm 1.0.32.
- Dependency pins: `requirements.lock.txt`.
- Tests: `python -m pytest -q` → **104 passed** on the verified environment; the suite covers geometry, targets, dataset, metrics, models, losses, post-processing, TTA and submission validation.
- Synthetic geometry round-trip: `python tools/verify_roundtrip.py`.
- Training data and checkpoints are not distributed with the repository; checkpoint SHA-256 values are listed in `REPRODUCE.md`.
- Local evaluation uses the pixelised Buffered Centreline F1 proxy only; official APLS/TOPO require the challenge evaluator.
- Results and limitations are documented in `docs/RESULTS.md` and `docs/MODEL_CARD.md`.
