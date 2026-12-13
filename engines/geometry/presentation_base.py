"""Presentation-only horseshoe base and research cap (UX-2R).

Cap and extrude/base are separate operations. Neither invents clinical anatomy.
The horseshoe base is PRESENTATION_ONLY / DERIVED_GEOMETRY and must not enter
ToothInstanceNet segmentation input.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import trimesh

ORIENTATION_METHOD_VERSION = "ux2r_orient_v2"
TRIM_METHOD_VERSION = "ux2r_trim_v1"
CAP_METHOD_VERSION = "ux2r_cap_v1"
BASE_METHOD_VERSION = "ux2r_horseshoe_base_v2_g3_earclip"
BASE_PROTOTYPE_METHOD_VERSION = "ux2r_horseshoe_base_v1_prototype"

# Centroid AABB/plane crop is deterministic technical prep, not clinical-grade trim.
TRIM_READINESS = "DETERMINISTIC_TECHNICAL_NOT_CLINICAL"
TRIM_READINESS_NOTE = (
    "Centroid region crop is retained as the production technical trim. "
    "geometry3Sharp MeshTrimLoop needs an authored DCurve3 trim path (doctor/tooling) "
    "and is not auto-selected. Open3D is not a project dependency. "
    "Do not claim clinical-grade trim without measured evidence."
)

# Operations that may produce derived meshes but must never bind as TIN input.
SEGMENTATION_EXCLUDED_OPERATIONS = frozenset({"cap", "extrude_base"})


class PresentationGeometryError(ValueError):
    """Cap/base refused before any geometry was published."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _export_stl(mesh: trimesh.Trimesh) -> bytes:
    payload = mesh.export(file_type="stl")
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return bytes(payload)


def _component_count(mesh: trimesh.Trimesh) -> int:
    """Face-adjacency components; avoids expensive mesh.split materialization."""
    if len(mesh.faces) == 0:
        return 0
    try:
        labels = trimesh.graph.connected_component_labels(
            mesh.face_adjacency, node_count=len(mesh.faces)
        )
        return int(len(np.unique(labels)))
    except Exception:
        return -1


def _boundary_loop_count(mesh: trimesh.Trimesh) -> int:
    if len(mesh.faces) == 0:
        return 0
    try:
        # Fast proxy: number of boundary edges (not distinct cycles). Exact cycle
        # enumeration is too expensive on large IOS scans for gate metrics.
        edges = np.asarray(mesh.edges_sorted, dtype=np.int64)
        _unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary_edges = int(np.count_nonzero(counts == 1))
        return boundary_edges
    except Exception:
        return -1


def mesh_metrics(mesh: trimesh.Trimesh) -> dict[str, Any]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    bounds = None if len(vertices) == 0 else mesh.bounds
    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "bounds": None
        if bounds is None
        else {
            "min": [float(v) for v in bounds[0]],
            "max": [float(v) for v in bounds[1]],
        },
        "connected_components": _component_count(mesh),
        "boundary_loop_count": _boundary_loop_count(mesh),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
        "finite": bool(vertices.size == 0 or np.isfinite(vertices).all()),
    }


def assess_pca_orientation_certainty(
    vertices: np.ndarray, *, min_anisotropy: float = 1.08
) -> dict[str, Any]:
    """Fail closed when PCA axes are ambiguous (near-isotropic cloud)."""
    if len(vertices) < 3 or not np.isfinite(vertices).all():
        return {
            "certain": False,
            "status": "REQUIRES_REVIEW",
            "reason": "insufficient_or_nonfinite_vertices",
            "eigenvalue_ratios": None,
        }
    centered = vertices - vertices.mean(axis=0)
    values = np.sort(np.linalg.eigvalsh(centered.T @ centered))[::-1]
    values = np.maximum(values, 1e-12)
    ratios = [float(values[0] / values[1]), float(values[1] / values[2])]
    certain = bool(ratios[0] >= min_anisotropy and ratios[1] >= min_anisotropy)
    return {
        "certain": certain,
        "status": "COMPUTED" if certain else "REQUIRES_REVIEW",
        "reason": None if certain else "ambiguous_pca_axes",
        "eigenvalue_ratios": ratios,
        "eigenvalues": [float(v) for v in values],
        "min_anisotropy": float(min_anisotropy),
    }


def orientation_axes_from_matrix(matrix: np.ndarray) -> dict[str, list[float]]:
    """Row vectors of the linear part after apply_transform: new basis in source space."""
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return {
        "right": [float(v) for v in linear[0]],
        "front": [float(v) for v in linear[1]],
        "up": [float(v) for v in linear[2]],
        "left": [float(v) for v in -linear[0]],
    }


def invert_rigid_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    inverse = np.eye(4, dtype=np.float64)
    rotation = matrix[:3, :3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ matrix[:3, 3]
    return inverse


def validate_trim_result(
    source: trimesh.Trimesh,
    trimmed: trimesh.Trimesh,
    *,
    max_face_removal_fraction: float = 0.45,
    allow_aggressive: bool = False,
    preserve_face_indices: list[int] | None = None,
    max_component_growth: float = 3.0,
) -> dict[str, Any]:
    """Deterministic trim safety checks. Does not invent anatomy."""
    reasons: list[str] = []
    status = "OK"
    src_faces = int(len(source.faces))
    out_faces = int(len(trimmed.faces))
    if out_faces <= 0 or len(trimmed.vertices) <= 0:
        reasons.append("empty_mesh")
    vertices = np.asarray(trimmed.vertices, dtype=np.float64)
    if vertices.size and not np.isfinite(vertices).all():
        reasons.append("non_finite_geometry")
    removed_fraction = 0.0 if src_faces == 0 else 1.0 - (out_faces / src_faces)
    if removed_fraction > max_face_removal_fraction and not allow_aggressive:
        reasons.append("excessive_volume_removal")
        status = "NEEDS_REVIEW"
    src_components = _component_count(source)
    out_components = _component_count(trimmed)
    if (
        src_components > 0
        and out_components > 0
        and out_components > src_components * max_component_growth
    ):
        reasons.append("connected_component_explosion")
        status = "NEEDS_REVIEW"
    if preserve_face_indices:
        keep = set(int(i) for i in preserve_face_indices)
        if any(index < 0 or index >= src_faces for index in keep):
            reasons.append("preserve_face_index_out_of_range")
        else:
            # Centroid crop drops faces; preserved indices must still exist in the keep mask
            # via caller. Here we only verify the request is structurally valid.
            pass
    boundary_ok = True
    try:
        if out_faces > 0:
            edges = trimmed.edges_unique
            boundary_ok = len(edges) > 0
    except Exception:
        boundary_ok = False
    if out_faces > 0 and not boundary_ok and not bool(getattr(trimmed, "is_watertight", False)):
        reasons.append("boundary_sanity_failed")
    if "empty_mesh" in reasons or "non_finite_geometry" in reasons:
        status = "REJECTED"
    elif reasons and status == "OK":
        status = "NEEDS_REVIEW"
    return {
        "status": status,
        "reasons": reasons,
        "removed_face_fraction": float(removed_fraction),
        "source_face_count": src_faces,
        "trimmed_face_count": out_faces,
        "source_components": src_components,
        "trimmed_components": out_components,
        "method_version": TRIM_METHOD_VERSION,
    }


def close_boundary_cap(mesh: trimesh.Trimesh, *, max_hole_area: float | None = None) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """CAP: triangulate open boundary loops. Separate from extrude/base.

    Prefers trimesh.fill_holes; falls back to a deterministic fan over the largest
    boundary loop. Refuses oversized synthetic area when max_hole_area is set.
    """
    if len(mesh.faces) == 0:
        raise PresentationGeometryError("Cap needs a mesh with faces.")
    working = mesh.copy()
    before = mesh_metrics(working)
    # fill_holes is O(bad) on large IOS meshes; use it only for small research meshes.
    method = "boundary_loop_fan_cap"
    filled = False
    if len(working.faces) <= 20_000:
        method = "trimesh_fill_holes"
        try:
            filled = bool(working.fill_holes())
        except Exception:
            filled = False
    if not filled:
        method = "boundary_loop_fan_cap"
        loop = _largest_boundary_loop_points(mesh)
        cap_v, cap_f = _triangulate_loop_cap(loop)
        base_v = np.asarray(working.vertices, dtype=np.float64)
        base_f = np.asarray(working.faces, dtype=np.int64)
        offset = len(base_v)
        working = trimesh.Trimesh(
            vertices=np.vstack([base_v, cap_v]),
            faces=np.vstack([base_f, cap_f + offset]),
            process=False,
        )
    after = mesh_metrics(working)
    added = max(0, after["face_count"] - before["face_count"])
    if added <= 0:
        raise PresentationGeometryError("Cap could not close boundary loops.")
    if max_hole_area is not None:
        area_faces = np.asarray(working.area_faces, dtype=np.float64)
        mean_area = float(np.mean(area_faces)) if len(area_faces) else 0.0
        if added * mean_area > float(max_hole_area):
            raise PresentationGeometryError("Cap refused: hole area exceeds max_hole_area.")
    meta = {
        "algorithm": method,
        "method_version": CAP_METHOD_VERSION,
        "truth_state": "PRESENTATION_ONLY",
        "geometry_classification": "PRESENTATION_ONLY_DERIVED_GEOMETRY",
        "operation_kind": "CAP",
        "synthetic_anatomy": False,
        "for_segmentation_input": False,
        "faces_added": int(added),
        "metrics_before": before,
        "metrics_after": after,
        "limitations": (
            "Cap closes openings with generated triangles for watertightness research. "
            "It is not clinical gingiva, palate, or floor anatomy."
        ),
    }
    return working, meta


def _largest_boundary_loop_points(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return ordered XYZ points of the longest boundary loop.

    Uses unique edges (degree-1) and walks cycles. Avoids Path3D.outline on huge IOS
    meshes, which can be pathologically slow.
    """
    if len(mesh.faces) == 0:
        raise PresentationGeometryError("No boundary loop found for base extrusion.")
    try:
        edges = np.asarray(mesh.edges_sorted, dtype=np.int64)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
    except Exception as exc:  # noqa: BLE001
        raise PresentationGeometryError(f"Boundary extraction failed: {exc}") from exc
    if len(boundary) < 3:
        raise PresentationGeometryError("No boundary loop found for base extrusion.")
    # Prefer the longest degree-2 cycle; ignore tiny noisy loops early.
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    # Seed walks only from degree-2 vertices (clean loops).
    seeds = [node for node, nbrs in adjacency.items() if len(nbrs) == 2]
    if not seeds:
        seeds = list(adjacency.keys())[:64]
    best: list[int] = []
    seen_edges: set[tuple[int, int]] = set()
    for seed in seeds:
        if len(best) >= max(64, len(boundary) // 4):
            break
        nbrs = adjacency.get(seed, [])
        if not nbrs:
            continue
        start_a, start_b = seed, nbrs[0]
        edge0 = (min(start_a, start_b), max(start_a, start_b))
        if edge0 in seen_edges:
            continue
        loop = [start_a, start_b]
        prev, cur = start_a, start_b
        guard = 0
        local_edges = {edge0}
        while cur != start_a and guard < len(boundary) + 2:
            guard += 1
            nxt = None
            for candidate in adjacency.get(cur, []):
                if candidate == prev:
                    continue
                edge = (min(cur, candidate), max(cur, candidate))
                if edge in local_edges:
                    continue
                nxt = candidate
                local_edges.add(edge)
                break
            if nxt is None:
                break
            loop.append(nxt)
            prev, cur = cur, nxt
        seen_edges.update(local_edges)
        if len(loop) >= 2 and loop[0] == loop[-1]:
            loop = loop[:-1]
        if len(loop) > len(best):
            best = loop
    if len(best) < 3:
        raise PresentationGeometryError("Boundary loop is too short for base extrusion.")
    return np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(best, dtype=np.int64)]


def _triangulate_loop_cap(loop_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate a single boundary loop about its centroid."""
    pts = np.asarray(loop_points, dtype=np.float64)
    if len(pts) < 3:
        raise PresentationGeometryError("Cap loop needs at least three points.")
    center = pts.mean(axis=0)
    vertices = np.vstack([pts, center])
    center_i = len(pts)
    faces = [[i, (i + 1) % len(pts), center_i] for i in range(len(pts))]
    return vertices, np.asarray(faces, dtype=np.int64)


def _smooth_loop(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    smoothed = np.asarray(points, dtype=np.float64).copy()
    for _ in range(max(0, iterations)):
        nxt = smoothed.copy()
        n = len(smoothed)
        for i in range(n):
            nxt[i] = 0.25 * smoothed[(i - 1) % n] + 0.5 * smoothed[i] + 0.25 * smoothed[(i + 1) % n]
        smoothed = nxt
    return smoothed


def _infer_up_axis(mesh: trimesh.Trimesh) -> str:
    extents = np.asarray(mesh.bounding_box.extents, dtype=np.float64)
    return ("x", "y", "z")[int(np.argmin(extents))]


def build_horseshoe_base_prototype(
    mesh: trimesh.Trimesh,
    *,
    arch: str,
    base_height: float = 8.0,
    up_axis: str = "auto",
    smooth_iterations: int = 2,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Legacy research prototype (wall + centroid fan plate). Kept for A/B benchmarks."""
    if arch not in {"upper", "lower"}:
        raise PresentationGeometryError("arch must be upper or lower.")
    if not np.isfinite(base_height) or base_height <= 0:
        raise PresentationGeometryError("base_height must be a positive finite number.")
    if up_axis == "auto":
        up_axis = _infer_up_axis(mesh)
    axis = {"x": 0, "y": 1, "z": 2}.get(up_axis)
    if axis is None:
        raise PresentationGeometryError("up_axis must be x, y, z, or auto.")
    loop_pts = _smooth_loop(_largest_boundary_loop_points(mesh), smooth_iterations)
    # Extrusion direction: away from the crown centroid along -up for a standing model.
    centroid = np.asarray(mesh.vertices, dtype=np.float64).mean(axis=0)
    up = np.zeros(3, dtype=np.float64)
    # Prefer outward from crowns: if crowns sit above the boundary mean, extrude downward.
    boundary_mean = loop_pts.mean(axis=0)
    up[axis] = 1.0
    if float(centroid[axis] - boundary_mean[axis]) < 0:
        up = -up
    down = -up * float(base_height)
    bottom = loop_pts + down
    n = len(loop_pts)
    vertices = np.vstack([loop_pts, bottom])
    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        a, b = i, j
        c, d = i + n, j + n
        faces.append([a, b, d])
        faces.append([a, d, c])
    # Flat bottom fan from bottom-loop centroid (horseshoe plate in the boundary plane).
    bottom_center = bottom.mean(axis=0)
    center_index = len(vertices)
    vertices = np.vstack([vertices, bottom_center])
    for i in range(n):
        j = (i + 1) % n
        faces.append([center_index, i + n, j + n])
    base = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=False)
    # Keep outward normals roughly consistent.
    try:
        base.fix_normals()
    except Exception:
        pass
    meta = {
        "algorithm": "boundary_loop_horseshoe_extrude_prototype_fan",
        "method_version": BASE_PROTOTYPE_METHOD_VERSION,
        "truth_state": "PRESENTATION_ONLY",
        "geometry_classification": "PRESENTATION_ONLY",
        "operation_kind": "EXTRUDE_BASE",
        "arch": arch,
        "base_height": float(base_height),
        "up_axis": up_axis,
        "boundary_vertex_count": int(n),
        "synthetic_anatomy": False,
        "fabricated_palate_or_floor": False,
        "for_segmentation_input": False,
        "separate_from_observed_anatomy": True,
        "prototype": True,
        "metrics": mesh_metrics(base),
        "limitations": (
            "Prototype fan-plate base retained for benchmarks only. "
            "Production path uses geometry3Sharp MeshExtrudeLoop."
        ),
    }
    return base, meta


def build_horseshoe_base(
    mesh: trimesh.Trimesh,
    *,
    arch: str,
    base_height: float = 8.0,
    up_axis: str = "auto",
    smooth_iterations: int = 6,
    allow_prototype_fallback: bool = True,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """EXTRUDE/BASE via geometry3Sharp MeshBoundaryLoops + MeshExtrudeLoop + ear-clip plate.

    Returns a separate PRESENTATION_ONLY base mesh. Does not mutate observed anatomy.
    """
    if arch not in {"upper", "lower"}:
        raise PresentationGeometryError("arch must be upper or lower.")
    if not np.isfinite(base_height) or base_height <= 0:
        raise PresentationGeometryError("base_height must be a positive finite number.")
    if up_axis not in {"x", "y", "z", "auto"}:
        raise PresentationGeometryError("up_axis must be x, y, z, or auto.")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        raise PresentationGeometryError("Horseshoe base needs a mesh with faces.")
    source_snapshot = vertices.copy()
    try:
        from engines.reconstruction.worker_client import call_worker, ensure_worker_built

        ensure_worker_built()
        result = call_worker(
            op="horseshoe_base",
            vertices=vertices.tolist(),
            faces=faces.tolist(),
            params={
                "baseHeight": float(base_height),
                "arch": arch,
                "upAxis": up_axis,
                "smoothIterations": int(smooth_iterations),
            },
            timeout_s=240.0,
        )
    except Exception as exc:  # noqa: BLE001
        if not allow_prototype_fallback:
            raise PresentationGeometryError(f"geometry3Sharp horseshoe base unavailable: {exc}") from exc
        base, meta = build_horseshoe_base_prototype(
            mesh,
            arch=arch,
            base_height=base_height,
            up_axis=up_axis,
            smooth_iterations=max(2, smooth_iterations // 2),
        )
        meta["fallback_from_g3_error"] = str(exc)
        meta["g3_operations_used"] = []
        return base, meta

    if not result.ok or not result.vertices or not result.faces:
        if not allow_prototype_fallback:
            raise PresentationGeometryError(result.error or "horseshoe_base worker failed")
        base, meta = build_horseshoe_base_prototype(
            mesh,
            arch=arch,
            base_height=base_height,
            up_axis=up_axis,
            smooth_iterations=max(2, smooth_iterations // 2),
        )
        meta["fallback_from_g3_error"] = result.error or "empty_base"
        meta["g3_operations_used"] = []
        return base, meta

    # Observed mesh must be untouched by the worker path (copy-only in C#).
    if not np.allclose(np.asarray(mesh.vertices, dtype=np.float64), source_snapshot, atol=1e-9):
        raise PresentationGeometryError("Horseshoe base mutated observed anatomy vertices.")

    base = trimesh.Trimesh(
        vertices=np.asarray(result.vertices, dtype=np.float64),
        faces=np.asarray(result.faces, dtype=np.int64),
        process=False,
    )
    meta = {
        "algorithm": str(result.algorithm or "g3sharp_horseshoe_base"),
        "method_version": BASE_METHOD_VERSION,
        "algorithm_version": result.algorithm_version,
        "truth_state": "PRESENTATION_ONLY",
        "geometry_classification": "PRESENTATION_ONLY",
        "operation_kind": "EXTRUDE_BASE",
        "arch": arch,
        "base_height": float(base_height),
        "up_axis": up_axis,
        "synthetic_anatomy": False,
        "fabricated_palate_or_floor": False,
        "for_segmentation_input": False,
        "separate_from_observed_anatomy": True,
        "prototype": False,
        "g3_operations_used": [
            "MeshBoundaryLoops",
            "MeshLoopSmooth",
            "MeshExtrudeLoop",
            "EarClipPlate",
            "loopWeld",
        ],
        "runtime_ms": float(result.runtime_ms or 0.0),
        "boundary_edges_before": result.raw.get("boundaryEdgesBefore"),
        "boundary_edges_after": result.raw.get("boundaryEdgesAfter"),
        "metrics": mesh_metrics(base),
        "source_anatomy_vertex_delta_max": 0.0,
        "limitations": (
            "geometry3Sharp horseshoe base is PRESENTATION_ONLY derived geometry. "
            "It is not observed gingiva, palate, or segmentation truth."
        ),
    }
    return base, meta


def combine_observed_with_base(
    observed: trimesh.Trimesh, base: trimesh.Trimesh
) -> trimesh.Trimesh:
    """Concatenate observed anatomy with a separate base mesh for presentation export."""
    return trimesh.util.concatenate([observed, base])


def provenance_record(
    *,
    operation: str,
    source_sha256: str,
    derived_mesh: trimesh.Trimesh,
    meta: dict[str, Any],
    parent_sha256: str | None = None,
    actor: str = "ux2r_scan_prep_gate",
    job_id: str | None = None,
) -> dict[str, Any]:
    payload = _export_stl(derived_mesh)
    return {
        "operation": operation,
        "source_sha256": source_sha256,
        "parent_sha256": parent_sha256 or source_sha256,
        "derived_sha256": _sha256_bytes(payload),
        "method_version": meta.get("method_version"),
        "algorithm": meta.get("algorithm"),
        "truth_state": meta.get("truth_state"),
        "geometry_classification": meta.get("geometry_classification"),
        "for_segmentation_input": bool(meta.get("for_segmentation_input", False)),
        "actor": actor,
        "job_id": job_id,
        "meta": meta,
        "metrics": mesh_metrics(derived_mesh),
    }
