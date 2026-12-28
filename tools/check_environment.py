from __future__ import annotations
import platform
import sys
import importlib

MODULES = ["numpy", "pandas", "PIL", "cv2", "shapely", "scipy", "skimage", "yaml", "torch"]

print(f"Python: {sys.version}")
print(f"Platform: {platform.platform()}")
print(f"Processor: {platform.processor()}")
for name in MODULES:
    try:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'installed')}")
    except Exception as exc:
        print(f"{name}: MISSING ({exc})")
try:
    import torch
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Visible VRAM: {props.total_memory / 1024**3:.2f} GiB")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
except Exception as exc:
    print(f"GPU probe failed: {exc}")
