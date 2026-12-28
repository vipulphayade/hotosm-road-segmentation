from __future__ import annotations
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic settings make runs more comparable; some CUDA ops may still differ by platform.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    seed = int(info.seed) if info is not None else int(torch.initial_seed()) % (2**32)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if info is not None and hasattr(info.dataset, "set_worker_seed"):
        info.dataset.set_worker_seed(seed)


def load_yaml(path):
    import yaml
    from pathlib import Path
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
