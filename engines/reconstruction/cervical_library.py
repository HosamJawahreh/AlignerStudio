"""Candidate C — mature-library path for the gingiva side of the cervical interface.

MeshLib (``mrmeshpy`` 3.x) ``positionVertsSmoothly``: a narrow band of the R14.3 presentation
base beside each reconstructed tooth margin is re-positioned to minimise Laplacian energy with
every other vertex held fixed (tooth surface, margin and the outer rim of the band). This removes
scan micro-relief next to the margin without touching the real tooth or the rest of the base.

CGAL and Polygonica are not available in this environment (see docs/SCREEN2_MESH_SDK_BAKEOFF.md).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from engines.reconstruction.cervical_interface import resample_closed

ALGORITHM = "meshlib.positionVertsSmoothly(cotan, unit mass) gingiva-side band"


def _mesh(vertices: np.ndarray, faces: np.ndarray):
    import meshlib.mrmeshnumpy as mn

    return mn.meshFromFacesVerts(np.ascontiguousarray(faces, dtype=np.int32),
                                 np.ascontiguousarray(vertices, dtype=np.float32))


def _self_colliding(mesh) -> int:
    import meshlib.mrmeshpy as mr

    return int(mr.findSelfCollidingTriangles(mesh).size())


def fair_base_band(
    base_vertices: np.ndarray,
    base_faces: np.ndarray,
    margins: dict[str, np.ndarray],
    tooth_results: list[dict[str, Any]],
    *,
    band_out_mm: float = 2.0,
    max_move_mm: float = 0.35,
    iterations: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import meshlib.mrmeshnumpy as mn
    import meshlib.mrmeshpy as mr

    base_vertices = np.asarray(base_vertices, dtype=np.float64)
    base_faces = np.asarray(base_faces, dtype=np.int64)
    dense = np.vstack([resample_closed(c, 0.1) for c in margins.values()])
    dist = cKDTree(dense).query(base_vertices)[0]
    tooth_pts = np.vstack([r["vertices"] for r in tooth_results])
    on_tooth = cKDTree(tooth_pts).query(base_vertices)[0] < 1e-5
    free = (dist < band_out_mm) & ~on_tooth

    mesh = _mesh(base_vertices, base_faces)
    n_mesh = len(mn.getNumpyVerts(mesh))
    if n_mesh != len(base_vertices):
        raise RuntimeError("MeshLib reordered vertices; refusing to fair (index contract)")
    before = _self_colliding(mesh)
    pts0 = mn.getNumpyVerts(mesh).astype(np.float64).copy()
    verts_set = mn.vertBitSetFromBools(free)
    for _ in range(iterations):
        mr.positionVertsSmoothly(mesh, verts_set)
    pts1 = mn.getNumpyVerts(mesh).astype(np.float64)
    move = np.linalg.norm(pts1 - pts0, axis=1)
    # bound the presentation edit: clamp any larger excursion back toward the original
    over = move > max_move_mm
    if over.any():
        scale = np.where(over, max_move_mm / np.maximum(move, 1e-12), 1.0)[:, None]
        pts1 = pts0 + (pts1 - pts0) * scale
        move = np.linalg.norm(pts1 - pts0, axis=1)
    out = base_vertices.copy()
    out[free] = pts1[free]
    after_mesh = _mesh(out, base_faces)
    after = _self_colliding(after_mesh)
    info = {
        "algorithm": ALGORITHM,
        "library": f"meshlib {getattr(mr, '__version__', 'unknown')}",
        "free_vertices": int(free.sum()),
        "band_out_mm": band_out_mm,
        "max_move_clamp_mm": max_move_mm,
        "moved_max_mm": round(float(move[free].max()) if free.any() else 0.0, 5),
        "moved_mean_mm": round(float(move[free].mean()) if free.any() else 0.0, 5),
        "tooth_vertices_fixed": int(on_tooth.sum()),
        "unmoved_outside_band_max_mm": round(float(np.linalg.norm(out - base_vertices, axis=1)[~free].max()), 8),
        "self_collisions_before": before,
        "self_collisions_after": after,
        "clamped_vertices": int(over.sum()),
    }
    return out, base_faces, info
