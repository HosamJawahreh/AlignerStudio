"""Geometry quality metrics for UX-2R reconstruction candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class MeshMetrics:
    triangle_count: int
    vertex_count: int
    connected_components: int
    nonfinite_count: int
    boundary_edge_count: int
    source_to_output_mean_distance: float | None
    source_to_output_p95_distance: float | None
    hausdorff_approx: float | None
    is_watertight: bool
    euler_number: int | None


def _as_mesh(
    vertices: np.ndarray | list,
    faces: np.ndarray | list,
) -> trimesh.Trimesh:
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    return mesh


def boundary_edge_count(mesh: trimesh.Trimesh) -> int:
    try:
        unique, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
        return int(np.count_nonzero(counts == 1))
    except Exception:
        return -1


def connected_component_count(mesh: trimesh.Trimesh) -> int:
    try:
        components = mesh.split(only_watertight=False)
        return max(1, len(components))
    except Exception:
        return 1


def source_distances(
    source_vertices: np.ndarray,
    output_mesh: trimesh.Trimesh,
    sample_limit: int = 4000,
) -> tuple[float | None, float | None, float | None]:
    if output_mesh.is_empty or len(source_vertices) == 0:
        return None, None, None
    src = np.asarray(source_vertices, dtype=np.float64)
    if len(src) > sample_limit:
        rng = np.random.default_rng(0)
        src = src[rng.choice(len(src), size=sample_limit, replace=False)]
    try:
        closest, distances, _ = trimesh.proximity.closest_point(output_mesh, src)
        del closest
        distances = np.asarray(distances, dtype=np.float64)
        distances = distances[np.isfinite(distances)]
        if len(distances) == 0:
            return None, None, None
        # Approximate Hausdorff: max of sampled source→output distances.
        return float(distances.mean()), float(np.percentile(distances, 95)), float(distances.max())
    except Exception:
        return None, None, None


def compute_metrics(
    *,
    vertices: np.ndarray | list,
    faces: np.ndarray | list,
    source_vertices: np.ndarray | list | None = None,
) -> MeshMetrics:
    mesh = _as_mesh(vertices, faces)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    nonfinite = int(np.count_nonzero(~np.isfinite(verts)))
    mean_d = p95_d = haus = None
    if source_vertices is not None:
        mean_d, p95_d, haus = source_distances(np.asarray(source_vertices), mesh)
    euler = None
    try:
        euler = int(mesh.euler_number)
    except Exception:
        pass
    return MeshMetrics(
        triangle_count=int(len(mesh.faces)),
        vertex_count=int(len(mesh.vertices)),
        connected_components=connected_component_count(mesh),
        nonfinite_count=nonfinite,
        boundary_edge_count=boundary_edge_count(mesh),
        source_to_output_mean_distance=mean_d,
        source_to_output_p95_distance=p95_d,
        hausdorff_approx=haus,
        is_watertight=bool(mesh.is_watertight),
        euler_number=euler,
    )
