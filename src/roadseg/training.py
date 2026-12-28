"""Minimal training/evaluation loop for the starter multi-task U-Net."""
from __future__ import annotations
from pathlib import Path
import json
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import RoadTileDataset
from .model_resunet import build_model
from .losses import MultiTaskLoss
from .metrics import BufferedCounts, buffered_centerline_counts
from .utils import set_seed, worker_init_fn


def _dataset(cfg, split: str):
    p = cfg["paths"]
    c = cfg.get("columns", {})
    t = cfg.get("targets", {})
    im = cfg.get("image", {})
    return RoadTileDataset(
        csv_path=p[f"{split}_csv"],
        images_dir=p[f"{split}_images_dir"],
        id_column=c.get("id", "ID"),
        geometry_column=c.get("geometry", "geometry"),
        mpp_column=c.get("metres_per_pixel", "metres_per_pixel"),
        image_mean=im.get("mean", [0.485, 0.456, 0.406]),
        image_std=im.get("std", [0.229, 0.224, 0.225]),
        image_size=im.get("size", 256),
        sigma_m=t.get("sigma_m", 0.75),
        support_radius_m=t.get("support_radius_m", 1.0),
        orientation_radius_m=t.get("orientation_radius_m", 1.0),
        orientation_concentration_threshold=t.get("orientation_concentration_threshold", 0.55),
        fixed_target_metres_per_pixel=(float(t["fixed_target_metres_per_pixel"]) if t.get("fixed_target_metres_per_pixel") is not None else None),
        augment_d4=(split == "train" and bool(cfg.get("augmentation", {}).get("d4", False))),
        photometric=bool(cfg.get("augmentation", {}).get("photometric", False)),
        scale_augment=bool(cfg.get("augmentation", {}).get("scale", False)),
        seed=int(cfg.get("seed", 42)),
    )


def _move_batch(batch, device, channels_last=False):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if key == "image" and channels_last:
                value = value.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                value = value.to(device, non_blocking=True)
        out[key] = value
    return out


def _atomic_torch_save(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def run_training(cfg: dict):
    train_cfg = cfg["training"]
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("loss", {})
    set_seed(int(cfg.get("seed", 42)))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to this Python environment. See docs/SETUP.md.")
    device = torch.device("cuda")
    precision = train_cfg.get("precision", "bfloat16").lower()
    if precision == "bfloat16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif precision in {"bfloat16", "float16"}:
        amp_dtype = torch.float16
    else:
        amp_dtype = None
    use_amp = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    channels_last = bool(train_cfg.get("channels_last", False))

    train_ds = _dataset(cfg, "train")
    val_ds = _dataset(cfg, "val")
    workers = int(train_cfg.get("num_workers", 2))
    loader_kwargs = {
        "batch_size": int(train_cfg.get("batch_size", 16)),
        "num_workers": workers,
        "pin_memory": bool(train_cfg.get("pin_memory", True)),
        "worker_init_fn": worker_init_fn,
    }
    if workers > 0:
        loader_kwargs["persistent_workers"] = bool(train_cfg.get("persistent_workers", True))
    _gen = torch.Generator()
    _gen.manual_seed(int(cfg.get("seed", 42)))
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, generator=_gen, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)

    model = build_model(model_cfg)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)
    if bool(train_cfg.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    criterion = MultiTaskLoss(**loss_cfg)
    # Optional differential LR: training.encoder_learning_rate < learning_rate
    # for the pretrained encoder (SMP: model.net.encoder). Absent => single
    # param group, bit-compatible with all pre-existing configs.
    _enc_lr = train_cfg.get("encoder_learning_rate")
    _enc_mod = getattr(getattr(model, "net", None), "encoder", None) or getattr(model, "encoder", None)
    if _enc_lr is not None and _enc_mod is not None:
        _enc_ids = {id(p) for p in _enc_mod.parameters()}
        _enc_params = [p for p in model.parameters() if id(p) in _enc_ids]
        _dec_params = [p for p in model.parameters() if id(p) not in _enc_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": _enc_params, "lr": float(_enc_lr), "name": "encoder"},
                {"params": _dec_params, "lr": float(train_cfg.get("learning_rate", 3e-4)), "name": "decoder_heads"},
            ],
            lr=float(train_cfg.get("learning_rate", 3e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
        print(json.dumps({"differential_lr": True, "encoder_lr": float(_enc_lr), "decoder_lr": float(train_cfg.get("learning_rate", 3e-4)), "encoder_params": len(_enc_params), "decoder_params": len(_dec_params)}), flush=True)
    else:
        if _enc_lr is not None:
            print(json.dumps({"differential_lr": False, "reason": "no encoder attribute found; single param group"}), flush=True)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg.get("learning_rate", 3e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
    epochs = int(train_cfg.get("epochs", 40))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    checkpoint_dir = Path(cfg["paths"].get("checkpoint_dir", "checkpoints/baseline"))
    log_dir = Path(cfg["paths"].get("log_dir", "logs/baseline"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(train_cfg.get("threshold_for_proxy_metric", 0.5))
    tolerance_m = float(train_cfg.get("tolerance_m", 1.0))
    best_f1 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"Train {epoch}/{epochs}", leave=False):
            batch = _move_batch(batch, device, channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(batch["image"])
                losses = criterion(outputs, batch)
            if scaler.is_enabled():
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("gradient_clip_norm", 1.0)))
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("gradient_clip_norm", 1.0)))
                optimizer.step()
            running += float(losses["total"].detach().cpu())
        scheduler.step()

        model.eval()
        val_loss = 0.0
        counts = BufferedCounts()
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val {epoch}/{epochs}", leave=False):
                batch = _move_batch(batch, device, channels_last)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    outputs = model(batch["image"])
                    losses = criterion(outputs, batch)
                val_loss += float(losses["total"].detach().cpu())
                prob = torch.sigmoid(outputs["centerline_logits"]).float().cpu().numpy()[:, 0]
                ref = batch["centerline"].float().cpu().numpy()[:, 0] > 0.5
                mpps = batch["metres_per_pixel"].cpu().numpy()
                for pred_i, ref_i, mpp in zip(prob, ref, mpps):
                    counts += buffered_centerline_counts(pred_i >= threshold, ref_i, float(mpp), tolerance_m)
        val_f1 = counts.f1
        record = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "val_loss": val_loss / max(1, len(val_loader)),
            "val_buffered_f1_proxy": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        history.append(record)
        print(json.dumps(record))
        if val_f1 > best_f1:
            best_f1 = val_f1
            # Save unwrapped model state where possible; compiled model exposes _orig_mod.
            actual_model = getattr(model, "_orig_mod", model)
            _atomic_torch_save({"epoch": epoch, "model_state": actual_model.state_dict(), "config": cfg, "best_proxy_f1": best_f1}, checkpoint_dir / "best.pt")
        if bool(train_cfg.get("save_every_epoch", True)):
            actual_model = getattr(model, "_orig_mod", model)
            _atomic_torch_save({"epoch": epoch, "model_state": actual_model.state_dict(), "config": cfg}, checkpoint_dir / f"epoch_{epoch:03d}.pt")
        (log_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history
