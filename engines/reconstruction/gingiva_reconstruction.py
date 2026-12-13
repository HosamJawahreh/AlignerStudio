"""Observed gingiva presentation reconstruction (source-backed)."""

from __future__ import annotations

from typing import Any

import numpy as np

from engines.reconstruction.worker_client import call_worker, ensure_worker_built


def reconstruct_gingiva_presentation(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_component_triangles: int = 120,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Polish observed gingiva topology; never invent clinical anatomy."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        return verts, tris, {"ok": False, "error": "empty", "truth": "OBSERVED_GINGIVA_GEOMETRY"}
    ensure_worker_built()
    result = call_worker(
        op="gingiva_polish",
        vertices=verts.tolist(),
        faces=tris.tolist(),
        params={"minComponentTriangles": int(min_component_triangles)},
        timeout_s=180,
    )
    if not result.ok or not result.faces:
        return verts, tris, {
            "ok": False,
            "error": result.error,
            "truth": "OBSERVED_GINGIVA_GEOMETRY",
            "runtime_ms": result.runtime_ms,
        }
    return (
        np.asarray(result.vertices, dtype=np.float64),
        np.asarray(result.faces, dtype=np.int64),
        {
            "ok": True,
            "truth": "OBSERVED_GINGIVA_GEOMETRY",
            "geometry_classification": result.raw.get("geometryClassification")
            or "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA",
            "runtime_ms": result.runtime_ms,
            "boundary_edges_before": result.raw.get("boundaryEdgesBefore"),
            "boundary_edges_after": result.raw.get("boundaryEdgesAfter"),
        },
    )
