"""Per-tooth Candidate A diagnostics (UX-2R productization)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import trimesh

from engines.reconstruction.metrics import compute_metrics
from engines.reconstruction.source_face import SourceFaceTooth


@dataclass(frozen=True)
class ToothDiagnostics:
    tooth_ref: str
    instance_id: int
    arch: str
    vertex_count: int
    triangle_count: int
    connected_components: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    degenerate_triangle_count: int
    duplicate_triangle_count: int
    nonfinite_count: int
    open_boundary_loops_approx: int
    mixed_face_count: int
    removed_component_triangles: int
    source_to_output_mean_distance: float | None
    hausdorff_approx: float | None
    is_watertight: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _non_manifold_edges(mesh: trimesh.Trimesh) -> int:
    try:
        unique, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
        return int(np.count_nonzero(counts > 2))
    except Exception:
        return -1


def _degenerate_count(mesh: trimesh.Trimesh) -> int:
    try:
        areas = mesh.area_faces
        return int(np.count_nonzero(~np.isfinite(areas) | (areas <= 1e-12)))
    except Exception:
        return -1


def _duplicate_faces(mesh: trimesh.Trimesh) -> int:
    try:
        sorted_faces = np.sort(mesh.faces, axis=1)
        _unique, counts = np.unique(sorted_faces, axis=0, return_counts=True)
        return int(np.sum(np.maximum(counts - 1, 0)))
    except Exception:
        return -1


def diagnose_tooth(
    tooth: SourceFaceTooth,
    *,
    source_vertices: np.ndarray | None = None,
) -> ToothDiagnostics:
    mesh = trimesh.Trimesh(vertices=tooth.vertices, faces=tooth.faces, process=False)
    metrics = compute_metrics(
        vertices=tooth.vertices,
        faces=tooth.faces,
        source_vertices=source_vertices,
    )
    # Approximate open loops: boundary edges / typical loop (lower bound).
    loops_approx = max(0, metrics.boundary_edge_count // 8) if metrics.boundary_edge_count > 0 else 0
    return ToothDiagnostics(
        tooth_ref=tooth.tooth_ref,
        instance_id=tooth.instance_id,
        arch=tooth.arch,
        vertex_count=metrics.vertex_count,
        triangle_count=metrics.triangle_count,
        connected_components=metrics.connected_components,
        boundary_edge_count=metrics.boundary_edge_count,
        non_manifold_edge_count=_non_manifold_edges(mesh),
        degenerate_triangle_count=_degenerate_count(mesh),
        duplicate_triangle_count=_duplicate_faces(mesh),
        nonfinite_count=metrics.nonfinite_count,
        open_boundary_loops_approx=loops_approx,
        mixed_face_count=tooth.mixed_face_count,
        removed_component_triangles=tooth.removed_component_triangles,
        source_to_output_mean_distance=metrics.source_to_output_mean_distance,
        hausdorff_approx=metrics.hausdorff_approx,
        is_watertight=metrics.is_watertight,
    )
