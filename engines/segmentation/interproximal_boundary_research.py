"""Research-only evidence for a future local interproximal separation.

This module is not on the production path. It does not cut a mesh, does not
move crown vertices, and does not decide that the space between two teeth is
foreign material.

A future cut, if one is ever authorized, would need all of the following
before it could delete or split a face:

- both neighboring teeth already labeled
- the separation axis taken from the two closest boundary points, in the
  local frame of that pair, never from a world-axis slab or a hard-coded
  tooth position
- a clinically validated corridor width (this module does not choose one)
- a new derived artifact with its own hash, leaving the stored crown and the
  accepted review untouched

The spacing reported here is a vertex-to-vertex distance. It is not a
surface-to-surface clinical contact measurement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

RESEARCH_ID = "interproximal_boundary_evidence"
RESEARCH_VERSION = "0.1.0-research"

_REQUIRED_EVIDENCE = (
    "Both neighboring teeth are already labeled. Unlabeled geometry is not a corridor.",
    "The separation axis is the local direction between the closest points of the two labeled surfaces.",
    "The axis must not be replaced by a world X, Y, or Z slab or by a hard-coded tooth position.",
    "Geometry lying between the teeth is not assumed to be foreign material.",
    "A corridor width would need its own clinical validation. This module does not choose a width and does not cut.",
    "Any future removed faces would be a new derived artifact. Stored crowns and accepted hashes stay unchanged.",
)


def _closest_vertex_pair(left: np.ndarray, right: np.ndarray) -> tuple[int, int, float]:
    """Return indexes and Euclidean distance of the closest vertex pair."""
    block = max(1, 250_000 // max(len(right), 1))
    best_distance = None
    best_left = 0
    best_right = 0
    for start in range(0, len(left), block):
        chunk = left[start : start + block]
        delta = chunk[:, None, :] - right[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", delta, delta)
        flat = int(np.argmin(dist2))
        row, col = divmod(flat, dist2.shape[1])
        distance2 = float(dist2[row, col])
        if best_distance is None or distance2 < best_distance:
            best_distance = distance2
            best_left = start + row
            best_right = col
    return best_left, best_right, float(np.sqrt(best_distance or 0.0))


def local_boundary_evidence(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
) -> dict[str, Any]:
    """Describe the local gap between two labeled tooth meshes.

    Inputs are not modified. No faces are removed.
    """
    left = np.asarray(vertices_a, dtype=np.float64)
    right = np.asarray(vertices_b, dtype=np.float64)
    left_faces = np.asarray(faces_a, dtype=np.int64)
    right_faces = np.asarray(faces_b, dtype=np.int64)
    if len(left) == 0 or len(right) == 0:
        return {
            "research_id": RESEARCH_ID,
            "research_version": RESEARCH_VERSION,
            "status": "insufficient_evidence",
            "cut_applied": False,
            "spacing_mm": None,
            "local_axis": None,
            "required_evidence": list(_REQUIRED_EVIDENCE),
            "clinical_validation": "NOT_ESTABLISHED",
            "detail": "Both labeled meshes need vertices before a local axis can be measured.",
        }
    left_index, right_index, spacing = _closest_vertex_pair(left, right)
    origin = left[left_index]
    toward = right[right_index] - origin
    length = float(np.linalg.norm(toward))
    axis = None if length <= 1e-12 else [float(value) for value in (toward / length)]
    return {
        "research_id": RESEARCH_ID,
        "research_version": RESEARCH_VERSION,
        "status": "research_only",
        "cut_applied": False,
        "spacing_mm": spacing,
        "closest_point_a": [float(value) for value in origin],
        "closest_point_b": [float(value) for value in right[right_index]],
        "local_origin": [float(value) for value in (origin + right[right_index]) / 2.0],
        "local_axis": axis,
        "vertex_count_a": int(len(left)),
        "vertex_count_b": int(len(right)),
        "face_count_a": int(len(left_faces)),
        "face_count_b": int(len(right_faces)),
        "distance_kind": "vertex_to_vertex",
        "foreign_material_inferred": False,
        "required_evidence": list(_REQUIRED_EVIDENCE),
        "clinical_validation": "NOT_ESTABLISHED",
    }
