# External data and pretrained model provenance

No external road-label datasets (for example SpaceNet Roads or SROADEX) were used in the reported models. Reported systems were trained only on the HOTOSM challenge training tiles, starting from the ImageNet-pretrained encoders listed below.

## Pretrained encoders

| Encoder | Source | Licence / terms | Used in |
|---|---|---|---|
| **HRNet-W18** via SMP `tu-hrnet_w18` | `timm/hrnet_w18.ms_aug_in1k` on Hugging Face | **MIT** (weights); timm code Apache-2.0, SMP code MIT | Headline HRNet split-train and train-all models |
| **ResNet-34** via torchvision `ResNet34_Weights.IMAGENET1K_V1` | `download.pytorch.org/models/resnet34-b627a593.pth` | TorchVision code BSD-3-Clause; weight-file terms not separately stated upstream, recorded here as a provenance caveat. Downloaded freely with no account/payment. | ResUNet34 and ResUNet48 models |
| **ConvNeXt-Tiny** via SMP `tu-convnext_tiny.fb_in1k` | `timm/convnext_tiny.fb_in1k` on Hugging Face | **Apache-2.0** (weights); timm code Apache-2.0, SMP code MIT | Screened experiment (not adopted in the final system) |

Package licences are distinct from weight licences. The verified environment uses:

- `segmentation-models-pytorch==0.6.0` — MIT
- `timm==1.0.32` — Apache-2.0
- `torch==2.11.0+cu128` / `torchvision==0.26.0+cu128` — BSD-3-Clause

Pretrained weights are downloaded only during training and cached under `TORCH_HOME` / `HF_HOME`. Inference configs use `pretrained: false` and load weights from the local checkpoint state dict.

## Encoder selection note

`src/roadseg/model_smp.py` passes `encoder_weights=True` for `tu-` encoders so that the exact variant tag in the encoder name is respected. For example, `tu-convnext_tiny.fb_in1k` explicitly selects the ImageNet-1K weights; a bare `tu-convnext_tiny` can resolve to a different timm default and should not be used without checking its pretraining data.

## Dataset provenance

| Item | Details |
|---|---|
| Training data | HOTOSM African Highway Segmentation Challenge training tiles (7,246) |
| Test data | Challenge test tiles (4,548), unlabelled |
| Labels | OpenStreetMap-derived road centrelines supplied with the training data |
| Redistribution | Not redistributed in this repository |
| External road datasets | None used in reported models |

For the responsible-use rules governing test data and metadata, see [`DATA_POLICY.md`](DATA_POLICY.md).
