"""Dual-transform orientation provenance for UX-2R.

Application preparation orientation and ToothInstanceNet PoseNormalize are
separate. They must never be conflated or double-applied as clinical orientation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

APPLICATION_PREP_ORIENTATION = "APPLICATION_PREP_ORIENTATION"
TIN_INTERNAL_POSE_NORMALIZE = "TOOTHINSTANCENET_INTERNAL_POSE_NORMALIZE"
SOURCE_COORDINATES = "SOURCE_COORDINATES"
PREPARED_COORDINATES = "PREPARED_COORDINATES"

ORIENTATION_CHAIN = (
    "RAW_SCAN",
    APPLICATION_PREP_ORIENTATION,
    "PREPARED_SCAN",
    TIN_INTERNAL_POSE_NORMALIZE,
    "INFERENCE",
)


def invert_rigid_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float64)
    rotation = matrix[:3, :3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ matrix[:3, 3]
    return inverse


def dual_transform_provenance(
    *,
    source_sha256: str,
    prepared_sha256: str | None,
    application_matrix: list[list[float]] | None,
    application_method: str | None,
    application_method_version: str | None,
    tin_affine: list[list[float]] | None = None,
    tin_mutates_prepared_mesh: bool = False,
) -> dict[str, Any]:
    """Record both transforms separately. TIN affine never rewrites prepared bytes."""
    app_inverse = None
    if application_matrix is not None:
        app_inverse = invert_rigid_matrix(np.asarray(application_matrix, dtype=np.float64)).tolist()
    return {
        "chain": list(ORIENTATION_CHAIN),
        "source_sha256": source_sha256,
        "prepared_sha256": prepared_sha256,
        "application_prep_orientation": {
            "role": APPLICATION_PREP_ORIENTATION,
            "coordinate_frame": PREPARED_COORDINATES,
            "method": application_method,
            "method_version": application_method_version,
            "matrix": application_matrix,
            "inverse_matrix": app_inverse,
            "clinical_orientation": False,
            "persisted_derived_geometry": True,
        },
        "toothinstancenet_internal_pose_normalize": {
            "role": TIN_INTERNAL_POSE_NORMALIZE,
            "coordinate_frame": "TIN_MODEL_FEATURE_SPACE",
            "method": "ZScoreNormalize+PoseNormalize(SVD)",
            "affine": tin_affine,
            "clinical_orientation": False,
            "mutates_prepared_mesh_bytes": bool(tin_mutates_prepared_mesh),
            "note": (
                "Runtime feature-space normalization only. "
                "It is not application preparation and not clinical orientation."
            ),
        },
        "double_application_forbidden": True,
        "clinical_orientation_claimed": False,
    }


def assert_inverse_recovers(
    vertices: np.ndarray, matrix: np.ndarray, *, atol: float = 1e-5
) -> bool:
    """Apply matrix then inverse; vertices must match."""
    verts = np.asarray(vertices, dtype=np.float64)
    mat = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    inv = invert_rigid_matrix(mat)
    ones = np.ones((len(verts), 1), dtype=np.float64)
    homo = np.hstack([verts, ones])
    transformed = (mat @ homo.T).T[:, :3]
    recovered = (inv @ np.hstack([transformed, ones]).T).T[:, :3]
    return bool(np.allclose(recovered, verts, atol=atol))
