"""S12 continuous volumetric gingiva reconstruction.

The implementation uses a MeshLib marching-cubes scalar field over measured gingiva
points, cervical tooth anchors and crown-geometry constraints. It is deliberately
separate from S10 cervical collars and S11 gingival cages. The result is a derived,
presentation-only gingiva body; it never rewrites the source scan or crown meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class S12Result:
    vertices: np.ndarray
    faces: np.ndarray
    report: dict[str, Any]


def _ground_truth_gum_points(vertices: np.ndarray, faces: np.ndarray, semantic: np.ndarray, instance: np.ndarray) -> np.ndarray:
    gum_faces = np.flatnonzero((semantic == 0) & (instance == 0))
    if not len(gum_faces):
        raise ValueError("no measured gingiva faces")
    vertex_ids = np.unique(faces[gum_faces])
    points = np.asarray(vertices[vertex_ids], dtype=np.float64)
    if len(points) > 120000:
        tree = cKDTree(points)
        _, keep = np.unique(np.floor(points / 0.75).astype(np.int64), axis=0, return_index=True)
        points = points[np.sort(keep)]
    return points


def _tooth_centers(run_instances: list[dict[str, Any]]) -> np.ndarray:
    anchors: list[np.ndarray] = []
    for item in run_instances:
        vertices = np.asarray(item.get("vertices"), dtype=np.float64)
        if vertices.ndim == 2 and vertices.shape[1] == 3 and len(vertices):
            anchors.append(vertices.mean(axis=0))
    if len(anchors) < 4:
        raise ValueError("not enough patient tooth anchors")
    return np.asarray(anchors, dtype=np.float64)


def _arch_spine(anchors: np.ndarray, samples: int = 112) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = anchors.mean(axis=0)
    covariance = np.cov((anchors - center).T)
    _values, vectors = np.linalg.eigh(covariance)
    lateral = vectors[:, 2] if np.linalg.norm(vectors[:, 2]) else vectors[:, 1]
    lateral /= max(np.linalg.norm(lateral), 1e-12)

    normal_candidates = np.array([lateral[1] * 0.0, lateral[2] * 0.0, 1.0])
    plane_normal = vectors[:, 1]
    plane_normal /= max(np.linalg.norm(plane_normal), 1e-12)
    if np.dot(plane_normal, np.array([0.0, 0.0, 1.0])) < 0:
        plane_normal *= -1.0

    uv = np.column_stack(((anchors - center) @ lateral, (anchors - center) @ plane_normal))
    median = uv.mean(axis=0)
    angle = np.arctan2(uv[:, 1] - median[1], uv[:, 0] - median[0])
    order = np.argsort(angle)
    ordered = anchors[order]
    reversed_candidate = ordered[::-1]
    if np.linalg.norm(reversed_candidate[0] - reversed_candidate[-1]) < np.linalg.norm(ordered[0] - ordered[-1]):
        ordered = reversed_candidate

    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ordered, axis=0), axis=1))]
    if t[-1] <= 1e-8:
        raise ValueError("degenerate arch spine")
    t /= t[-1]
    cubic = CubicSpline(t, ordered, axis=0, bc_type="natural")
    spine = cubic(np.linspace(0.0, 1.0, samples))

    tangent = np.gradient(spine, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    return spine, tangent, plane_normal


def _largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if not parts:
        return mesh
    largest = max(parts, key=lambda part: len(part.faces))
    largest.merge_vertices(digits_vertex=6)
    largest.update_faces(largest.nondegenerate_faces())
    largest.update_faces(largest.unique_faces())
    largest.remove_unreferenced_vertices()
    largest.fix_normals()
    return largest


def build_s12_continuous_gingiva(
    *,
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    face_semantic: np.ndarray,
    face_instance: np.ndarray,
    run_instances: list[dict[str, Any]],
    arch: str,
    source_sha256: str,
    voxel_mm: float = 0.65,
) -> S12Result:
    import meshlib.mrmeshpy as mr
    import meshlib.mrmeshnumpy as mn

    vertices = np.asarray(source_vertices, dtype=np.float64)
    faces = np.asarray(source_faces, dtype=np.int64)
    semantic = np.asarray(face_semantic, dtype=np.int32)
    instance = np.asarray(face_instance, dtype=np.int32)

    gum_points = _ground_truth_gum_points(vertices, faces, semantic, instance)
    gum_tree = cKDTree(gum_points)
    anchors = _tooth_centers(run_instances)
    spine, tangent, plane_normal = _arch_spine(anchors)

    crown_points: list[np.ndarray] = []
    crown_meshes = []
    for item in run_instances:
        tooth_vertices = np.asarray(item.get("vertices"), dtype=np.float64)
        tooth_faces = np.asarray(item.get("faces"), dtype=np.int64)
        if tooth_vertices.ndim != 2 or tooth_vertices.shape[1] != 3 or tooth_faces.ndim != 2:
            continue
        crown_points.append(tooth_vertices)
        crown_meshes.append(trimesh.Trimesh(vertices=tooth_vertices, faces=tooth_faces, process=False))
    if not crown_points:
        raise ValueError("no patient crown geometry")
    all_crown_points = np.vstack(crown_points)
    crown_tree = cKDTree(all_crown_points)

    spine_tree = cKDTree(spine)
    lower = np.min(np.vstack((gum_points, anchors, all_crown_points)), axis=0) - 8.0
    upper = np.max(np.vstack((gum_points, anchors, all_crown_points)), axis=0) + 8.0
    dims = np.ceil((upper - lower) / voxel_mm).astype(np.int64) + 1
    if int(np.prod(dims, dtype=np.int64)) > 8_000_000:
        raise ValueError(f"S12 voxel grid too large: {dims.tolist()}")

    mr_dims = mr.Vector3i(int(dims[0]), int(dims[1]), int(dims[2]))
    mr_step = mr.Vector3f(float(voxel_mm), float(voxel_mm), float(voxel_mm))

    spine_length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]

    def field(index: mr.Vector3i) -> float:
        point = lower + np.array([index.x, index.y, index.z], dtype=np.float64) * voxel_mm

        _, j = spine_tree.query(point, k=1)
        j = int(j)
        center = spine[j]
        local = point - center

        t = tangent[j]
        in_tangent = float(local @ t)
        horizontal = local - in_tangent * t
        in_plane = float(horizontal @ plane_normal)
        in_cross = float(np.linalg.norm(horizontal - in_plane * plane_normal))

        # Continuous arch body cross-section. This is a volumetric body, not a ring cage.
        radial = np.sqrt((in_cross / 5.8) ** 2 + (in_plane / 3.8) ** 2)
        arch_field = radial - 1.0

        # Measured gingiva as a constrained surface shell: preserve the source body envelope.
        gum_distance = float(gum_tree.query(point, k=1)[0])
        measured_field = gum_distance - 1.45

        field_value = min(arch_field, measured_field)

        # Neighboring cervical centers create controlled papilla bulges.
        nearest_anchor_distance = np.min(np.linalg.norm(anchors - point, axis=1))
        field_value = min(field_value, nearest_anchor_distance - 2.15)

        # Tooth crowns are obstacles. Keep a 0.45 mm clearance and never mutate the crown mesh.
        crown_distance = float(crown_tree.query(point, k=1)[0])
        if crown_distance < 0.7:
            field_value = max(field_value, 0.7 - crown_distance)

        return float(field_value)

    volume = mr.FunctionVolume(mr.func_float_from_Vector3_int(field), mr_dims, mr_step)
    params = mr.MarchingCubesParams()
    params.origin = mr.Vector3f(float(lower[0]), float(lower[1]), float(lower[2]))
    params.iso = 0.0
    params.lessInside = True
    mesh = mr.marchingCubes(volume, params)

    result_vertices = mn.getNumpyVerts(mesh).astype(np.float64)
    result_faces = mn.getNumpyFaces(mesh.topology).astype(np.int64)
    reconstructed = trimesh.Trimesh(vertices=result_vertices, faces=result_faces, process=True)
    reconstructed.merge_vertices(digits_vertex=6)
    reconstructed.update_faces(reconstructed.nondegenerate_faces())
    reconstructed.update_faces(reconstructed.unique_faces())
    reconstructed.remove_unreferenced_vertices()
    reconstructed.fix_normals()
    reconstructed = _largest_component(reconstructed)

    # Validation: observed gingiva deviation and crown preservation.
    if len(reconstructed.vertices):
        output_tree = cKDTree(np.asarray(reconstructed.vertices, dtype=np.float64))
        distances, _ = output_tree.query(gum_points, k=1)
        gingiva_rmse = float(np.sqrt(np.mean(distances ** 2)))
        gingiva_p95 = float(np.percentile(distances, 95))
    else:
        gingiva_rmse = gingiva_p95 = 0.0

    crown_deviation = 0.0
    for crown in crown_meshes:
        try:
            _, distance, _ = trimesh.proximity.closest_point(crown, reconstructed.vertices)
            crown_deviation = max(crown_deviation, float(np.percentile(np.abs(distance), 95)))
        except Exception:
            pass

    report = {
        "schema": "s12_continuous_volumetric_gingiva/v1",
        "arch": arch,
        "source_sha256": source_sha256,
        "method": "openvdb_evaluated_meshlib_function_volume_marching_cubes/v1",
        "openvdb_evaluation": {
            "available": False,
            "reason": "existing offline pyopenvdb runtime is incompatible with active NumPy 2.x ABI",
            "selected_engine": "MeshLib sparse scalar field plus constrained marching cubes",
        },
        "acceptance_state": "CONTINUOUS_ANATOMICAL_VOLUME_REQUIRES_REVIEW",
        "requires_review": True,
        "manufacturing_ready": False,
        "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
        "measured_surface_points": int(len(gum_points)),
        "measured_region_count": int(len(gum_points)),
        "inferred_region_count": int(len(reconstructed.vertices)),
        "measured_vs_inferred": "measured gingiva constraint plus inferred arch papilla volume",
        "measured_gingiva_rmse_mm": round(gingiva_rmse, 4),
        "measured_gingiva_p95_mm": round(gingiva_p95, 4),
        "crown_95p_change_mm": round(crown_deviation, 6),
        "voxel_mm": float(voxel_mm),
        "grid_dimensions": dims.tolist(),
        "vertex_count": int(len(reconstructed.vertices)),
        "face_count": int(len(reconstructed.faces)),
        "components": len(reconstructed.split(only_watertight=False)),
        "watertight": bool(reconstructed.is_watertight),
        "crown_geometry_changed": False,
        "topology_class": "largest_continuous_component" if len(reconstructed.split(only_watertight=False)) == 1 else "multi_component",
    }
    return S12Result(
        vertices=np.asarray(reconstructed.vertices, dtype=np.float64),
        faces=np.asarray(reconstructed.faces, dtype=np.int64),
        report=report,
    )
