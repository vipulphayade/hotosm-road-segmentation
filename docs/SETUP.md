# Environment setup

## Prerequisites

- Python 3.10 or newer (verified on 3.14.4)
- NVIDIA GPU with CUDA support for training/inference (verified on RTX 5080, CUDA 12.8)
- Git

## 1. Create an environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # Windows PowerShell
# source .venv/bin/activate      # Linux/macOS
python -m pip install --upgrade pip
```

## 2. Install PyTorch and project dependencies

Install a PyTorch build matching your CUDA driver from the official selector (<https://pytorch.org/get-started/locally/>). The verified stack is CUDA 12.8:

```powershell
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.lock.txt
```

For development with editable install and optional plotting tools:

```powershell
pip install -e ".[dev,plot]"
```

## 3. Verify the environment

```powershell
python tools/check_environment.py
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
python -m pytest -q
```

`tools/check_environment.py` prints the interpreter, package versions and CUDA/GPU status.

## 4. Add data

Place challenge files as described in [`../data/README.md`](../data/README.md). Challenge data is not redistributed with this repository.

Optional cache location (PowerShell):

```powershell
$env:TORCH_HOME = "$PWD\.cache\torch"
$env:HF_HOME = "$PWD\.cache\huggingface"
```

## 5. Windows notes

- Start with `num_workers: 2` or `4`, `pin_memory: true` and `persistent_workers: true` only when workers > 0.
- Keep the training entry point guarded by `if __name__ == "__main__"` (already done) for Windows multiprocessing.
- Run a single GPU job at a time on a 16 GB card.
- BF16 is preferred when supported; otherwise use FP16.

## 6. Storage

Keep raw archives and backups on a separate drive if possible; use fast local storage for extracted data, caches and checkpoints. Generated outputs (`checkpoints/`, `logs/`, `submissions/`) are ignored by git.
