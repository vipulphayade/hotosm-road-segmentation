import pandas as pd
import numpy as np
import torch
from PIL import Image
from roadseg.dataset import RoadTileDataset


def test_dataset_loads_image_and_builds_targets_with_d4(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    Image.fromarray(arr).save(images / "tile_1.png")
    csv = tmp_path / "train.csv"
    pd.DataFrame([{
        "ID": "tile_1",
        "geometry": "MULTILINESTRING ((2 10, 28 10))",
        "metres_per_pixel": 0.5,
    }]).to_csv(csv, index=False)
    ds = RoadTileDataset(csv, images, image_size=32, augment_d4=True)
    item = ds[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["heatmap"].shape == (1, 32, 32)
    assert item["orientation"].shape == (2, 32, 32)
    assert item["presence"].item() == 1.0
    assert item["id"] == "tile_1"


def test_fixed_target_mpp_changes_targets_but_not_sample_mpp(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    Image.fromarray(arr).save(images / "tile_1.png")
    csv = tmp_path / "train.csv"
    pd.DataFrame([{
        "ID": "tile_1",
        "geometry": "MULTILINESTRING ((2 10, 28 10))",
        "metres_per_pixel": 0.5,
    }]).to_csv(csv, index=False)
    base = RoadTileDataset(csv, images, image_size=32, augment_d4=False)[0]
    fixed = RoadTileDataset(csv, images, image_size=32, augment_d4=False, fixed_target_metres_per_pixel=0.2953)[0]
    # Sample metadata keeps the true per-tile mpp in both cases.
    assert base["metres_per_pixel"].item() == fixed["metres_per_pixel"].item() == 0.5
    # 2px from line: fixed mpp gives a narrower metre-distance, hence higher Gaussian.
    assert fixed["heatmap"][0, 12, 12] > base["heatmap"][0, 12, 12]
    # 3px from line: 1.5m at row mpp (outside 1m support) vs 0.886m at fixed (inside).
    assert fixed["road_support"][0, 13, 12] == 1.0
    assert base["road_support"][0, 13, 12] == 0.0
    assert fixed["orientation_mask"].sum() > base["orientation_mask"].sum()
    # mpp-invariant targets and image are unchanged.
    assert fixed["centerline"].equal(base["centerline"])
    assert fixed["presence"].item() == base["presence"].item() == 1.0
    assert fixed["image"].equal(base["image"])


def test_fixed_target_mpp_rejects_non_positive(tmp_path):
    import pytest
    images = tmp_path / "images"
    images.mkdir()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(images / "tile_1.png")
    csv = tmp_path / "train.csv"
    pd.DataFrame([{"ID": "tile_1", "geometry": "MULTILINESTRING EMPTY", "metres_per_pixel": 0.5}]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="finite positive"):
        RoadTileDataset(csv, images, image_size=32, fixed_target_metres_per_pixel=0)


def _photometric_fixture(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    # Non-constant pattern so brightness/contrast/gamma/blur can act on it.
    arr = (np.arange(32 * 32 * 3, dtype=np.int32) % 251).reshape(32, 32, 3).astype(np.uint8)
    Image.fromarray(arr).save(images / "tile_1.png")
    csv = tmp_path / "train.csv"
    pd.DataFrame([{
        "ID": "tile_1",
        "geometry": "MULTILINESTRING ((2 10, 28 10))",
        "metres_per_pixel": 0.5,
    }]).to_csv(csv, index=False)
    return csv, images


def test_photometric_preserves_shapes_and_is_seed_reproducible(tmp_path):
    csv, images = _photometric_fixture(tmp_path)
    ds_a = RoadTileDataset(csv, images, image_size=32, augment_d4=True, photometric=True, seed=123)
    ds_b = RoadTileDataset(csv, images, image_size=32, augment_d4=True, photometric=True, seed=123)
    item_a, item_b = ds_a[0], ds_b[0]
    assert item_a["image"].shape == (3, 32, 32)
    assert item_a["heatmap"].shape == (1, 32, 32)
    assert item_a["orientation"].shape == (2, 32, 32)
    assert torch.isfinite(item_a["image"]).all()
    # Same seed -> identical first item (image tensor and targets).
    assert item_a["image"].equal(item_b["image"])
    assert item_a["centerline"].equal(item_b["centerline"])


def test_photometric_disabled_by_default_changes_nothing(tmp_path):
    csv, images = _photometric_fixture(tmp_path)
    plain = RoadTileDataset(csv, images, image_size=32, augment_d4=False, seed=123)[0]
    default = RoadTileDataset(csv, images, image_size=32, augment_d4=False)[0]
    assert default["image"].equal(plain["image"])
    # Photometric without D4 (val-style construction) is also a no-op in __getitem__.
    val_style = RoadTileDataset(
        csv, images, image_size=32, augment_d4=False, photometric=True, seed=123
    )[0]
    assert val_style["image"].equal(plain["image"])


def test_scale_augment_preserves_native_shapes_and_metadata(tmp_path):
    csv, images = _photometric_fixture(tmp_path)
    ds = RoadTileDataset(
        csv, images, image_size=32, augment_d4=True, scale_augment=True, seed=42
    )
    item = ds[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["centerline"].shape == (1, 32, 32)
    assert item["heatmap"].shape == (1, 32, 32)
    assert item["road_support"].shape == (1, 32, 32)
    assert item["orientation"].shape == (2, 32, 32)
    assert item["orientation_mask"].shape == (1, 32, 32)
    assert torch.isfinite(item["image"]).all()
    assert torch.isfinite(item["orientation"]).all()
    # road_support is resized with nearest, so it stays binary.
    assert set(item["road_support"].unique().tolist()) <= {0.0, 1.0}
    assert item["presence"].item() == 1.0
    assert item["metres_per_pixel"].item() == 0.5
    assert item["id"] == "tile_1"


def test_scale_augment_is_seed_reproducible(tmp_path):
    csv, images = _photometric_fixture(tmp_path)
    # Spec case: scale_augment=True with photometric/D4 off.
    ds_a = RoadTileDataset(
        csv, images, image_size=32, augment_d4=False, photometric=False,
        scale_augment=True, seed=42,
    )
    ds_b = RoadTileDataset(
        csv, images, image_size=32, augment_d4=False, photometric=False,
        scale_augment=True, seed=42,
    )
    item_a, item_b = ds_a[0], ds_b[0]
    assert item_a["image"].equal(item_b["image"])
    assert item_a["heatmap"].equal(item_b["heatmap"])
    # Stronger case: with D4 on (the only path where scale augment is active),
    # the same seed must still reproduce the scale crop exactly.
    ds_c = RoadTileDataset(
        csv, images, image_size=32, augment_d4=True, photometric=False,
        scale_augment=True, seed=42,
    )
    ds_d = RoadTileDataset(
        csv, images, image_size=32, augment_d4=True, photometric=False,
        scale_augment=True, seed=42,
    )
    item_c, item_d = ds_c[0], ds_d[0]
    assert item_c["image"].equal(item_d["image"])
    assert item_c["heatmap"].equal(item_d["heatmap"])


def test_scale_augment_disabled_by_default_changes_nothing(tmp_path):
    csv, images = _photometric_fixture(tmp_path)
    plain = RoadTileDataset(
        csv, images, image_size=32, augment_d4=False, seed=42
    )[0]
    default = RoadTileDataset(csv, images, image_size=32, augment_d4=False)[0]
    assert default["image"].equal(plain["image"])
    assert default["heatmap"].equal(plain["heatmap"])
    # Scale augment without D4 (val-style construction) is also a no-op,
    # mirroring the photometric gating.
    val_style = RoadTileDataset(
        csv, images, image_size=32, augment_d4=False, scale_augment=True, seed=42
    )[0]
    assert val_style["image"].equal(plain["image"])
    assert val_style["heatmap"].equal(plain["heatmap"])
