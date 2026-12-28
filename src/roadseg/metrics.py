"""Local metric helpers. Buffered Centreline F1 is a rasterised proxy."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass
class BufferedCounts:
    predicted_pixels: int = 0
    reference_pixels: int = 0
    matched_predicted_pixels: int = 0
    matched_reference_pixels: int = 0

    def __iadd__(self, other: "BufferedCounts"):
        self.predicted_pixels += other.predicted_pixels
        self.reference_pixels += other.reference_pixels
        self.matched_predicted_pixels += other.matched_predicted_pixels
        self.matched_reference_pixels += other.matched_reference_pixels
        return self

    @property
    def precision(self) -> float:
        if self.predicted_pixels == 0:
            return 1.0 if self.reference_pixels == 0 else 0.0
        return self.matched_predicted_pixels / self.predicted_pixels

    @property
    def recall(self) -> float:
        if self.reference_pixels == 0:
            return 1.0 if self.predicted_pixels == 0 else 0.0
        return self.matched_reference_pixels / self.reference_pixels

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 0.0 if p + r == 0 else 2.0 * p * r / (p + r)


def buffered_centerline_counts(prediction, reference, metres_per_pixel: float, tolerance_m: float = 1.0) -> BufferedCounts:
    """Count predicted/reference raster pixels within a physical distance tolerance."""
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape or pred.ndim != 2:
        raise ValueError("prediction and reference must be same-shaped 2D arrays")
    if not np.isfinite(metres_per_pixel) or metres_per_pixel <= 0:
        raise ValueError("metres_per_pixel must be finite and positive")
    if tolerance_m < 0:
        raise ValueError("tolerance_m must be non-negative")
    if not pred.any() and not ref.any():
        return BufferedCounts()
    if ref.any():
        dist_to_ref = distance_transform_edt(~ref, sampling=(metres_per_pixel, metres_per_pixel))
        matched_pred = int(np.count_nonzero(pred & (dist_to_ref <= tolerance_m)))
    else:
        matched_pred = 0
    if pred.any():
        dist_to_pred = distance_transform_edt(~pred, sampling=(metres_per_pixel, metres_per_pixel))
        matched_ref = int(np.count_nonzero(ref & (dist_to_pred <= tolerance_m)))
    else:
        matched_ref = 0
    return BufferedCounts(
        predicted_pixels=int(pred.sum()),
        reference_pixels=int(ref.sum()),
        matched_predicted_pixels=matched_pred,
        matched_reference_pixels=matched_ref,
    )
