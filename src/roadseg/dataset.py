"""CSV-backed tile dataset."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .geometry import parse_wkt_geometry
from .targets import build_targets
from .augment import apply_d4
import random


class RoadTileDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        images_dir: str | Path,
        id_column: str = "ID",
        geometry_column: str = "geometry",
        mpp_column: str = "metres_per_pixel",
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        sigma_m: float = 0.75,
        support_radius_m: float = 1.0,
        orientation_radius_m: float = 1.0,
        orientation_concentration_threshold: float = 0.55,
        image_size: int | None = 256,
        augment_d4: bool = False,
        seed: int = 42,
        fixed_target_metres_per_pixel: float | None = None,
        photometric: bool = False,
        scale_augment: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.images_dir = Path(images_dir)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        self.id_column = id_column
        self.geometry_column = geometry_column
        self.mpp_column = mpp_column
        self.mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)
        if np.any(self.std <= 0):
            raise ValueError("All image standard deviations must be positive")
        self.sigma_m = sigma_m
        self.support_radius_m = support_radius_m
        self.orientation_radius_m = orientation_radius_m
        self.orientation_concentration_threshold = orientation_concentration_threshold
        self.image_size = image_size
        self.augment_d4 = bool(augment_d4)
        self.photometric = bool(photometric)
        self.scale_augment = bool(scale_augment)
        self.seed = int(seed)
        self._aug_rng = random.Random(self.seed)
        if fixed_target_metres_per_pixel is not None:
            fixed_target_metres_per_pixel = float(fixed_target_metres_per_pixel)
            if not np.isfinite(fixed_target_metres_per_pixel) or fixed_target_metres_per_pixel <= 0:
                raise ValueError("fixed_target_metres_per_pixel must be a finite positive number")
        self.fixed_target_metres_per_pixel = fixed_target_metres_per_pixel
        self.frame = pd.read_csv(self.csv_path, dtype={id_column: str})
        needed = [id_column, mpp_column]
        missing = [c for c in needed if c not in self.frame.columns]
        if geometry_column not in self.frame.columns:
            missing.append(geometry_column)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        self.frame[id_column] = self.frame[id_column].astype(str)

    def set_worker_seed(self, seed: int) -> None:
        self._aug_rng = random.Random(int(seed))

    def _apply_photometric(self, image: np.ndarray) -> np.ndarray:
        """Per-sample photometric jitter on a uint8 HxWx3 image, via ``_aug_rng``.

        Brightness/contrast factors U[0.8, 1.25] (contrast around the per-channel
        mean), gamma U[0.7, 1.4] with prob. 0.2, Gaussian blur (cv2, ksize 3 or 5)
        with prob. 0.2. Deterministic given the ``_aug_rng`` state; shape and
        dtype (uint8) are preserved.
        """
        rng = self._aug_rng
        img = image.astype(np.float32)
        img = img * rng.uniform(0.8, 1.25)
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * rng.uniform(0.8, 1.25) + mean
        if rng.random() < 0.2:
            gamma = rng.uniform(0.7, 1.4)
            img = 255.0 * np.power(np.clip(img, 0.0, 255.0) / 255.0, gamma)
        if rng.random() < 0.2:
            import cv2

            ksize = 3 if rng.random() < 0.5 else 5
            img = cv2.GaussianBlur(
                np.clip(np.rint(img), 0, 255).astype(np.uint8), (ksize, ksize), 0
            ).astype(np.float32)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def _apply_scale_augment(self, sample: dict) -> dict:
        """Random crop-and-resize-back on all spatial tensors, via ``_aug_rng``.

        Crop fraction is chosen from {0.75, 0.875, 1.0} of H/W (at 256 px these
        are the 192/224/256 px crops), implemented as ``int(round(H * f))`` so
        it also works on small fixtures. The crop is resized back to the
        original HxW: bilinear for image/heatmap/orientation, nearest for
        centerline/road_support/orientation_mask (``road_support`` stays
        binary under nearest). Orientation vectors are renormalized where
        their norm exceeds 1e-6 and zeroed elsewhere. Metadata
        (presence/id/metres_per_pixel) is left unchanged.
        """
        rng = self._aug_rng
        height, width = sample["image"].shape[-2:]
        fraction = rng.choice((0.75, 0.875, 1.0))
        crop_h = int(round(height * fraction))
        crop_w = int(round(width * fraction))
        top = rng.randrange(height - crop_h + 1)
        left = rng.randrange(width - crop_w + 1)

        def crop_and_resize(tensor, mode: str):
            cropped = tensor[..., top : top + crop_h, left : left + crop_w]
            if mode == "bilinear":
                resized = F.interpolate(
                    cropped.unsqueeze(0), size=(height, width),
                    mode="bilinear", align_corners=False,
                )
            else:
                resized = F.interpolate(
                    cropped.unsqueeze(0), size=(height, width), mode="nearest"
                )
            return resized.squeeze(0).contiguous()

        result = dict(sample)
        result["image"] = crop_and_resize(sample["image"], "bilinear")
        result["heatmap"] = crop_and_resize(sample["heatmap"], "bilinear")
        orientation = crop_and_resize(sample["orientation"], "bilinear")
        norm = torch.sqrt((orientation * orientation).sum(dim=0, keepdim=True))
        result["orientation"] = torch.where(
            norm > 1e-6, orientation / norm.clamp_min(1e-6),
            torch.zeros_like(orientation),
        ).contiguous()
        result["centerline"] = crop_and_resize(sample["centerline"], "nearest")
        result["road_support"] = crop_and_resize(sample["road_support"], "nearest")
        result["orientation_mask"] = crop_and_resize(sample["orientation_mask"], "nearest")
        return result

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        tile_id = str(row[self.id_column])
        image_path = self.images_dir / f"{tile_id}.png"
        if not image_path.exists():
            raise FileNotFoundError(f"Image for ID {tile_id!r} not found: {image_path}")
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        if self.image_size is not None and image.shape[:2] != (self.image_size, self.image_size):
            raise ValueError(
                f"Tile {tile_id} has shape {image.shape[:2]}, expected "
                f"{(self.image_size, self.image_size)}. Resize explicitly with a recorded inverse transform."
            )
        mpp = float(row[self.mpp_column])
        geom = parse_wkt_geometry(row[self.geometry_column])
        target_mpp = self.fixed_target_metres_per_pixel if self.fixed_target_metres_per_pixel is not None else mpp
        targets = build_targets(
            geom,
            height=image.shape[0],
            width=image.shape[1],
            metres_per_pixel=target_mpp,
            sigma_m=self.sigma_m,
            support_radius_m=self.support_radius_m,
            orientation_radius_m=self.orientation_radius_m,
            orientation_concentration_threshold=self.orientation_concentration_threshold,
        )
        if self.augment_d4 and self.photometric:
            image = self._apply_photometric(image)
        image = (image.astype(np.float32) / 255.0 - self.mean) / self.std
        image = np.transpose(image, (2, 0, 1)).copy()
        sample = {
            "image": torch.from_numpy(image).float(),
            "centerline": torch.from_numpy(targets["centerline"]).unsqueeze(0),
            "heatmap": torch.from_numpy(targets["heatmap"]).unsqueeze(0),
            "road_support": torch.from_numpy(targets["road_support"]).unsqueeze(0),
            "orientation": torch.from_numpy(targets["orientation"]).float(),
            "orientation_mask": torch.from_numpy(targets["orientation_mask"]).unsqueeze(0),
            "presence": torch.tensor(targets["presence"], dtype=torch.float32),
            "metres_per_pixel": torch.tensor(mpp, dtype=torch.float32),
            "id": tile_id,
        }
        if self.augment_d4 and self.scale_augment:
            sample = self._apply_scale_augment(sample)
        if self.augment_d4:
            sample = apply_d4(sample, rotations=self._aug_rng.randrange(4), reflect_horizontal=bool(self._aug_rng.getrandbits(1)))
        return sample
