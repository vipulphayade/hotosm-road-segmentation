# Model design

## Pipeline

```text
256x256 RGB tile
      │
      ▼
normalisation (ImageNet mean/std)
      │
      ▼
multi-task segmentation model ──► centreline logits (primary output)
      │                       └──► road-support logits (auxiliary supervision)
      │                       └──► optional orientation / presence heads
      ▼
sigmoid probabilities
      │
      ▼
D4 test-time augmentation (rotations + reflections, probability averaging)
      │
      ▼
Erec post-processing (hysteresis, skeleton graph cleanup, WKT conversion)
      │
      ▼
MULTILINESTRING geometry in original tile pixels
```

## Model families

| Model | Encoder | Heads | Role |
|---|---|---|---|
| `MultiTaskUNet` | From-scratch CNN U-Net | Centreline, support, orientation, presence | Baseline and smoke testing |
| `ResUNet34` | torchvision ResNet-34 (`IMAGENET1K_V1`) | Centreline, support, orientation, presence | Strong convolutional baseline; `base_channels: 32` |
| `ResUNet34` (`base_channels: 48`) | torchvision ResNet-34 | Centreline, support, orientation, presence | Higher-capacity ResUNet variant used in the final ensemble |
| `SMPUNet` + `tu-hrnet_w18` | timm HRNet-W18 (`hrnet_w18.ms_aug_in1k`, MIT) | Centreline, support | Best single-model family; used split-train and train-all |
| `SMPUNet` + `tu-convnext_tiny.fb_in1k` | timm ConvNeXt-Tiny (Apache-2.0) | Centreline, support | Screened as an architecture alternative; not adopted |

Implementation:

- `src/roadseg/model.py` — `MultiTaskUNet` and shared decoder blocks.
- `src/roadseg/model_resunet.py` — custom ResUNet34 with explicit pretrained-weight handling.
- `src/roadseg/model_smp.py` — SMP U-Net wrapper; for `tu-` encoders, `encoder_weights=True` honours the exact tag in the encoder name.

## Losses

`src/roadseg/losses.py` implements:

- Smooth-L1 regression on sigmoid centreline heatmap;
- BCE + Dice on the road-support mask;
- optional soft clDice on support;
- masked cosine orientation loss;
- optional binary presence loss.

Headline training configs use heatmap weight 1.0 and support weight 1.0, with optional heads disabled for the HRNet experiments.

## Augmentation and training

- Input size: 256 × 256.
- D4 geometric augmentation (rotations and reflections) + photometric jitter; train-all config adds scale augmentation.
- Seed 42, batch size 16, learning rate `3e-4`, weight decay `1e-4`, gradient clipping 1.0.
- Mixed precision: BF16 on supported GPUs.
- HRNet runs: 40 epochs planned; `epoch_030.pt` selected for both split-train and train-all checkpoints. ResUNet48 run: 60 epochs, `epoch_060.pt`.
- Checkpoints are saved per epoch; only selected checkpoints are needed for reproduction.

## Test-time augmentation

`tools/predict.py` supports:

- `--tta none`: single forward pass;
- `--tta c4`: four rotations;
- `--tta d4`: four rotations + four reflections.

Probabilities are inverse-transformed to the original orientation and averaged before post-processing. D4 TTA was used for all headline candidates.

## Headline ensemble

The best scoring candidate is an equal-weight probability average of three D4-TTA models:

1. HRNet-W18 trained on all 7,246 tiles (`checkpoints/hrnet_all_40ep/epoch_030.pt`);
2. ResUNet34 (`checkpoints/resunet34/best.pt`);
3. ResUNet48-variant (`checkpoints/resunet48_60ep/epoch_060.pt`).

Probabilities are averaged in float32 per tile **before** post-processing; geometries are not blended after vectorisation. See [`../tools/generate_ensemble_submission.py`](../tools/generate_ensemble_submission.py) and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Hardware notes

Verified on Windows 11 with an NVIDIA RTX 5080 (16 GB VRAM), CUDA 12.8, Python 3.14.4 and PyTorch 2.11.0+cu128. Configs are conservative for single-GPU training: batch size 16, 2–4 DataLoader workers, no concurrent GPU jobs.
