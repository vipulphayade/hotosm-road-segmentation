# Data, evaluation and responsible-use policy

This project follows strict rules for handling the challenge data and any external material.

## Test-label firewall

The supplied test images are inputs for inference only.

**Never:**

- obtain, download, query, reconstruct or infer road labels for any test tile from OpenStreetMap, web maps, satellite portals, APIs, road databases or any other online source;
- match test tiles to external maps or imagery to derive labels;
- use such labels to create, adjust, rank or post-process predictions;
- use such labels for training, fine-tuning, validation, calibration or threshold selection;
- use test-image pseudo-labels for training or fine-tuning.

Public availability, an open licence or source disclosure does **not** make test-label acquisition acceptable.

## External datasets

No external road datasets were used for any reported model. Reported models are trained on the challenge training tiles only and initialised from ImageNet-pretrained encoders documented in [`EXTERNAL_DATA.md`](EXTERNAL_DATA.md).

Any future external dataset must:

- have an open licence that permits use, modification and redistribution;
- be documented with source, release, licence, preprocessing and attribution;
- never be matched to test tiles;
- be quarantined if any overlap with test imagery is suspected.

## Pretrained weights

Only openly available ImageNet-1K pretrained encoders are used:

- HRNet-W18 via timm (`hrnet_w18.ms_aug_in1k`, MIT) for the headline models;
- ResNet-34 via torchvision (`IMAGENET1K_V1`; terms noted in the provenance register);
- ConvNeXt-Tiny via timm (`convnext_tiny.fb_in1k`, Apache-2.0) for the screened experiment.

Inference loads checkpoints with `pretrained=False`; no network download occurs during inference.

## Metadata policy

`metres_per_pixel` is used only for geometric preprocessing, target construction and physical-length post-processing or evaluation. It is **never** fed to the network as a feature. Image dimensions, aspect ratio, pixel count, file size and filename patterns are not used as predictive features.

## Tooling policy

- The submitted runtime uses open-source packages only; pinned versions are in `requirements.lock.txt`.
- No AutoML services or paid credit-required services are used.

## Coordinate integrity

Predictions are always exported in the original 256 × 256 tile pixel coordinate system, with `(0, 0)` at the top-left, X to the right and Y downward. Any geometric preprocessing must have an explicit inverse transform.

## Data redistribution

Challenge imagery and labels are **not** redistributed in this repository. Checkpoints are local training outputs and are not committed. See [`../LICENSE`](../LICENSE) for the carve-out covering third-party data and weights.
