"""Inference-only configuration helpers for the official TGNet modules."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

_MODEL_ATTRIBUTES = (
    "mask_ens_module",
    "offset_ens_module",
    "cls_ens_module",
    "tf_cbl_ens_module",
    "bdl_module",
)

TRAINING_COORDINATE_MIN = -36.9843781139949
TRAINING_COORDINATE_MAX = 33.15232091532151
TRAINING_COORDINATE_NORMALIZATION = (
    "center_xyz_then_fixed_training_y_bounds_affine_2x_minus_1"
)


def normalize_official_coordinates(vertices):
    """Apply the fixed affine coordinate normalization used by TGNet training."""
    coordinates = np.asarray(vertices).copy()
    if coordinates.ndim != 2 or coordinates.shape[1] < 3 or not len(coordinates):
        raise ValueError("TGNet coordinates must have shape (point_count, >=3).")
    xyz = coordinates[:, :3]
    xyz -= np.mean(xyz, axis=0)
    coordinates[:, :3] = (
        (xyz - TRAINING_COORDINATE_MIN)
        / (TRAINING_COORDINATE_MAX - TRAINING_COORDINATE_MIN)
        * 2.0
        - 1.0
    )
    return coordinates


def set_official_models_eval(pipeline: object) -> dict[str, bool]:
    """Use checkpoint BatchNorm statistics for every official inference model."""
    modes: dict[str, bool] = {}
    for attribute in _MODEL_ATTRIBUTES:
        module = getattr(pipeline, attribute)
        module.eval()
        modes[attribute] = not any(child.training for child in module.modules())
    if not all(modes.values()):
        raise RuntimeError("One or more official TGNet modules remain in training mode.")
    return modes


def official_models_eval_status(pipeline: object) -> dict[str, bool]:
    """Report nested module modes without modifying model state."""
    return {
        attribute: not any(
            child.training for child in getattr(pipeline, attribute).modules()
        )
        for attribute in _MODEL_ATTRIBUTES
    }


def load_official_checkpoint(
    module: object,
    state: Mapping,
    *,
    checkpoint_name: str,
    allowed_unexpected_prefixes: tuple[str, ...] = (),
) -> dict:
    """Strictly load model parameters and buffers, allowing named legacy extras only."""
    expected = module.state_dict()
    expected_keys = set(expected)
    checkpoint_keys = set(state)
    missing = sorted(expected_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - expected_keys)
    disallowed = [
        key
        for key in unexpected
        if not any(key.startswith(prefix) for prefix in allowed_unexpected_prefixes)
    ]
    shape_mismatches = [
        key
        for key in expected_keys & checkpoint_keys
        if tuple(expected[key].shape) != tuple(state[key].shape)
    ]
    if missing or disallowed or shape_mismatches:
        raise RuntimeError(
            f"Incompatible TGNet checkpoint {checkpoint_name}: missing={missing[:8]}, "
            f"unexpected={disallowed[:8]}, shape_mismatches={shape_mismatches[:8]}"
        )

    module.load_state_dict({key: state[key] for key in expected_keys}, strict=True)
    batch_norm_buffers = {
        key
        for key in expected_keys
        if key.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }
    return {
        "checkpoint": checkpoint_name,
        "loaded_tensor_count": len(expected_keys),
        "expected_tensor_count": len(expected_keys),
        "batchnorm_buffer_count": len(batch_norm_buffers),
        "batchnorm_buffers_loaded": len(batch_norm_buffers),
        "ignored_legacy_key_count": len(unexpected),
        "ignored_legacy_key_prefixes": sorted(
            {
                prefix
                for key in unexpected
                for prefix in allowed_unexpected_prefixes
                if key.startswith(prefix)
            }
        ),
        "state_load_strict": True,
    }
