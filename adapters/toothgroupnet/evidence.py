"""Small deterministic helpers for preserving and aligning native TGNet evidence."""

from __future__ import annotations

import numpy as np


def aggregate_crop_logits(
    crop_logits: np.ndarray,
    crop_point_indices: np.ndarray,
    point_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Average overlapping crop logits by their original input-point indices.

    Returns the per-input-point mean logits and integer crop coverage counts. Points
    absent from every crop retain zero scores and zero coverage; no probabilities or
    confidence values are synthesized.
    """
    logits = np.asarray(crop_logits, dtype=np.float32)
    indices = np.asarray(crop_point_indices, dtype=np.int64)
    if logits.ndim != 3 or indices.shape != logits.shape[:2]:
        raise ValueError("Crop logits and point-index arrays must have matching crop dimensions.")
    if point_count <= 0 or np.any(indices < 0) or np.any(indices >= point_count):
        raise ValueError("Crop point indices must address the original input point array.")

    class_count = logits.shape[2]
    summed = np.zeros((point_count, class_count), dtype=np.float64)
    np.add.at(summed, indices.reshape(-1), logits.reshape(-1, class_count))
    coverage = np.bincount(indices.reshape(-1), minlength=point_count).astype(np.int32)
    covered = coverage > 0
    summed[covered] /= coverage[covered, None]
    return summed.astype(np.float32), coverage


def average_checkpoint_logits(
    checkpoint_logits: np.ndarray,
    checkpoint_coverage: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average each checkpoint's pointwise crop mean with equal model weight."""
    logits = np.asarray(checkpoint_logits, dtype=np.float32)
    coverage = np.asarray(checkpoint_coverage, dtype=np.int32)
    if logits.ndim != 3 or coverage.shape != logits.shape[:2]:
        raise ValueError("Checkpoint logits and coverage must align as model x point x class.")
    if logits.shape[0] == 0 or np.any(coverage < 0):
        raise ValueError("At least one checkpoint and nonnegative coverage are required.")
    present = coverage > 0
    model_count = present.sum(axis=0).astype(np.int32)
    total = np.where(present[:, :, None], logits, 0.0).sum(axis=0)
    covered = model_count > 0
    total[covered] /= model_count[covered, None]
    return total.astype(np.float32), model_count
