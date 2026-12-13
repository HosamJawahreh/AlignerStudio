"""Deterministic mesh-based validation for staged treatment plans."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from threading import Lock
from time import perf_counter

import numpy as np
import trimesh

from domain.tooth.presentation_isolation import refuse_presentation, refuse_staging
from domain.treatment_plan.staging import StageToothState, StagingResult
from domain.treatment_plan.validation import (
    CollisionResult,
    ContactResult,
    ProximityResult,
    StageValidationResult,
    ToothValidationResult,
    TreatmentValidationReport,
    ValidationStatus,
)
from engines.validation.hooks import ValidationFinding

logger = logging.getLogger(__name__)

# Pair-metric cache key: ordered (id(vertices_a), id(vertices_b)). Staging reuses identical
# vertex tuple objects for unmoved teeth so cross-stage hits remain value-identical.
_PairMetrics = tuple[float, bool, float]
_PairCache = dict[tuple[int, int], _PairMetrics]

# libspatialindex/rtree indexes are not safe for concurrent readers (measured segfault under
# ThreadPoolExecutor). Serialize tree queries only; numpy narrow-phase stays parallel.
_RTREE_QUERY_LOCK = Lock()


def _validation_worker_count() -> int:
    """Worker pool for close-pair narrow-phase.

    libspatialindex/rtree is not concurrent-read safe (measured segfault without a lock).
    Queries are serialized via `_RTREE_QUERY_LOCK`; numpy narrow-phase stays parallel.

    Default is min(4, CPU count): measured on official 14+14 dual-arch (2 stages):
    workers=1 → ~109s, workers=4 → ~44s, workers=8 → ~40s, identical report_id.
    Override with ALIGNERSTUDIO_VALIDATION_WORKERS (including "1" for serial debug).
    """
    configured = os.environ.get("ALIGNERSTUDIO_VALIDATION_WORKERS")
    if configured is None or not str(configured).strip():
        cpus = os.cpu_count() or 1
        return max(1, min(4, cpus))
    try:
        return max(1, int(configured))
    except ValueError:
        return 1

class GeometricValidationError(ValueError):
    """Raised for invalid validation configuration."""


@dataclass(frozen=True)
class GeometricValidationConfiguration:
    """Caller-supplied geometric thresholds; no clinical defaults exist."""

    proximity_threshold: float
    contact_tolerance: float
    collision_tolerance: float
    engine_version: str = "phase7-geometric-validation-1"

    def __post_init__(self) -> None:
        values = (
            self.proximity_threshold,
            self.contact_tolerance,
            self.collision_tolerance,
        )
        if not all(np.isfinite(value) and value >= 0.0 for value in values):
            raise GeometricValidationError("Validation thresholds must be finite and non-negative")
        if not self.engine_version.strip():
            raise GeometricValidationError("engine_version must not be empty")


@dataclass(frozen=True)
class _ValidatedMesh:
    mesh: trimesh.Trimesh
    error: str | None = None


def _state_sort_key(state: StageToothState) -> str:
    """Order clinical FDI and semantic-only states deterministically."""
    return str(_tooth_identity_key(state))


def _tooth_identity_key(state: StageToothState) -> int | str:
    """Stable pair/report identity: FDI when present, otherwise semantic tooth_ref."""
    if state.tooth_number is not None:
        return state.tooth_number
    if state.tooth_ref:
        return state.tooth_ref
    raise GeometricValidationError("Tooth state is missing both tooth_number and tooth_ref")


def _state_arch(state: StageToothState) -> str | None:
    """Resolve upper/lower for pair scoping. Never invents FDI."""
    if state.arch in ("upper", "lower"):
        return state.arch
    tooth_ref = state.tooth_ref or ""
    if tooth_ref.startswith("upper:"):
        return "upper"
    if tooth_ref.startswith("lower:"):
        return "lower"
    if state.tooth_number is not None:
        decade = state.tooth_number // 10
        if decade in (1, 2):
            return "upper"
        if decade in (3, 4):
            return "lower"
    return None


def _faces_for_state(state: StageToothState) -> tuple[tuple[int, int, int], ...] | None:
    """Select the face topology matching the vertex source actually used at this stage.

    Stage 0 uses `source_vertices` verbatim, the final stage uses `final_target_vertices`
    verbatim, and every stage in between linearly interpolates per vertex index between the
    two — which is only geometrically valid when source and target share identical face
    topology. Returns None if an intermediate stage's source/target topology diverges.
    """
    if state.vertices == state.source_vertices:
        return state.source_faces
    if state.vertices == state.final_target_vertices:
        return state.final_target_faces
    if state.source_faces == state.final_target_faces:
        return state.source_faces
    return None


def validate_mesh_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    geometry_record: dict | None = None,
) -> dict[str, object]:
    """Authoritative deterministic mesh topology checks used by GeometricValidationEngine.

    Does not repair geometry. Does not invent FDI, roots, or clinical accuracy.
    """
    if geometry_record is not None:
        refuse_presentation("validation", geometry_record)
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        return {"passed": False, "reason": "empty or malformed vertex array", "repaired": False}
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        return {"passed": False, "reason": "empty or malformed face array", "repaired": False}
    if not np.all(np.isfinite(points)):
        return {"passed": False, "reason": "non-finite vertex coordinate", "repaired": False}
    if np.any(triangles < 0) or np.any(triangles >= len(points)):
        return {"passed": False, "reason": "face references an invalid vertex", "repaired": False}
    face_vertices = points[triangles]
    areas = np.linalg.norm(
        np.cross(
            face_vertices[:, 1] - face_vertices[:, 0],
            face_vertices[:, 2] - face_vertices[:, 0],
        ),
        axis=1,
    )
    if np.any(areas <= np.finfo(float).eps):
        return {"passed": False, "reason": "degenerate triangle", "repaired": False}
    return {
        "passed": True,
        "reason": None,
        "repaired": False,
        "vertex_count": int(len(points)),
        "face_count": int(len(triangles)),
    }


def _mesh_for_state(state: StageToothState) -> _ValidatedMesh:
    vertices = np.asarray(state.vertices, dtype=np.float64)
    faces_source = _faces_for_state(state)
    if faces_source is None:
        return _ValidatedMesh(
            _empty_mesh(), "source/target face topology mismatch for interpolated stage"
        )
    faces = np.asarray(faces_source, dtype=np.int64)
    check = validate_mesh_geometry(vertices, faces)
    if not check["passed"]:
        return _ValidatedMesh(_empty_mesh(), str(check["reason"]))
    return _ValidatedMesh(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))


def _mesh_cache_key(state: StageToothState) -> tuple[int, int] | None:
    """Identity-stable cache key for unmoved geometry across stages."""
    faces_source = _faces_for_state(state)
    if faces_source is None:
        return None
    return (id(state.vertices), id(faces_source))


def _mesh_for_state_cached(
    state: StageToothState,
    mesh_cache: dict[tuple[int, int], _ValidatedMesh] | None,
) -> _ValidatedMesh:
    """Reuse Trimesh + triangles_tree for identical vertex/face objects across stages."""
    key = _mesh_cache_key(state)
    if mesh_cache is not None and key is not None:
        cached = mesh_cache.get(key)
        if cached is not None:
            return cached
    mesh = _mesh_for_state(state)
    if mesh_cache is not None and key is not None and mesh.error is None:
        # Warm the rtree once so later stages skip BVH construction for unmoved teeth.
        _ = mesh.mesh.triangles_tree
        mesh_cache[key] = mesh
    return mesh


def _empty_mesh() -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), process=False
    )


def _aabb_distance(first: np.ndarray, second: np.ndarray) -> float:
    lower_gap = np.maximum(first[0] - second[1], second[0] - first[1])
    return float(np.linalg.norm(np.maximum(lower_gap, 0.0)))


def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    direction = end - start
    length_squared = float(np.dot(direction, direction))
    if length_squared <= np.finfo(float).eps:
        return float(np.linalg.norm(point - start))
    amount = np.clip(float(np.dot(point - start, direction) / length_squared), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + amount * direction)))


def _point_triangle_distance(point: np.ndarray, triangle: np.ndarray) -> float:
    edge_a = triangle[1] - triangle[0]
    edge_b = triangle[2] - triangle[0]
    offset = point - triangle[0]
    dot_aa = np.dot(edge_a, edge_a)
    dot_ab = np.dot(edge_a, edge_b)
    dot_ap = np.dot(edge_a, offset)
    dot_bb = np.dot(edge_b, edge_b)
    dot_bp = np.dot(edge_b, offset)
    denominator = dot_aa * dot_bb - dot_ab * dot_ab
    if denominator <= np.finfo(float).eps:
        return min(
            _point_segment_distance(point, triangle[0], triangle[1]),
            _point_segment_distance(point, triangle[1], triangle[2]),
            _point_segment_distance(point, triangle[2], triangle[0]),
        )
    u = (dot_bb * dot_ap - dot_ab * dot_bp) / denominator
    v = (dot_aa * dot_bp - dot_ab * dot_ap) / denominator
    if u >= 0 and v >= 0 and u + v <= 1:
        projection = triangle[0] + u * edge_a + v * edge_b
        return float(np.linalg.norm(point - projection))
    return min(
        _point_segment_distance(point, triangle[0], triangle[1]),
        _point_segment_distance(point, triangle[1], triangle[2]),
        _point_segment_distance(point, triangle[2], triangle[0]),
    )


def _segment_segment_distance(first_start, first_end, second_start, second_end) -> float:
    first = first_end - first_start
    second = second_end - second_start
    between = first_start - second_start
    a = float(np.dot(first, first))
    b = float(np.dot(first, second))
    c = float(np.dot(second, second))
    d = float(np.dot(first, between))
    e = float(np.dot(second, between))
    denominator = a * c - b * b
    if denominator <= np.finfo(float).eps:
        return min(
            _point_segment_distance(first_start, second_start, second_end),
            _point_segment_distance(first_end, second_start, second_end),
        )
    s = np.clip((b * e - c * d) / denominator, 0.0, 1.0)
    t = np.clip((a * e - b * d) / denominator, 0.0, 1.0)
    return float(np.linalg.norm((first_start + s * first) - (second_start + t * second)))


def _triangle_distance(first: np.ndarray, second: np.ndarray) -> float:
    distances = [_point_triangle_distance(vertex, second) for vertex in first] + [
        _point_triangle_distance(vertex, first) for vertex in second
    ]
    for first_index, second_index in ((0, 1), (1, 2), (2, 0)):
        for second_first, second_second in ((0, 1), (1, 2), (2, 0)):
            distances.append(
                _segment_segment_distance(
                    first[first_index],
                    first[second_index],
                    second[second_first],
                    second[second_second],
                )
            )
    return min(distances)


def _segment_triangle_intersects(
    start: np.ndarray, end: np.ndarray, triangle: np.ndarray, tolerance: float
) -> bool:
    direction = end - start
    edge_a = triangle[1] - triangle[0]
    edge_b = triangle[2] - triangle[0]
    cross = np.cross(direction, edge_b)
    determinant = float(np.dot(edge_a, cross))
    if abs(determinant) <= tolerance:
        return (
            min(_point_triangle_distance(start, triangle), _point_triangle_distance(end, triangle))
            <= tolerance
        )
    inverse = 1.0 / determinant
    offset = start - triangle[0]
    u = inverse * float(np.dot(offset, cross))
    if u < -tolerance or u > 1.0 + tolerance:
        return False
    direction_cross = np.cross(offset, edge_a)
    v = inverse * float(np.dot(direction, direction_cross))
    if v < -tolerance or u + v > 1.0 + tolerance:
        return False
    distance = inverse * float(np.dot(edge_b, direction_cross))
    return -tolerance <= distance <= 1.0 + tolerance


def _triangles_intersect(first: np.ndarray, second: np.ndarray, tolerance: float) -> bool:
    for start, end in ((first[0], first[1]), (first[1], first[2]), (first[2], first[0])):
        if _segment_triangle_intersects(start, end, second, tolerance):
            return True
    for start, end in ((second[0], second[1]), (second[1], second[2]), (second[2], second[0])):
        if _segment_triangle_intersects(start, end, first, tolerance):
            return True
    return _triangle_distance(first, second) <= tolerance


def _dot_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", first, second)


def _point_segment_distance_batch(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    """Batched equivalent of `_point_segment_distance`; identical formula, N pairs at once."""
    direction = ends - starts
    length_squared = _dot_rows(direction, direction)
    eps = np.finfo(float).eps
    degenerate = length_squared <= eps
    safe_length_squared = np.where(degenerate, 1.0, length_squared)
    amount = np.clip(_dot_rows(points - starts, direction) / safe_length_squared, 0.0, 1.0)
    projected = starts + amount[:, None] * direction
    return np.where(
        degenerate,
        np.linalg.norm(points - starts, axis=1),
        np.linalg.norm(points - projected, axis=1),
    )


def _point_triangle_distance_batch(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Batched equivalent of `_point_triangle_distance`; identical formula, N pairs at once."""
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    offset = points - triangles[:, 0]
    dot_aa = _dot_rows(edge_a, edge_a)
    dot_ab = _dot_rows(edge_a, edge_b)
    dot_ap = _dot_rows(edge_a, offset)
    dot_bb = _dot_rows(edge_b, edge_b)
    dot_bp = _dot_rows(edge_b, offset)
    denominator = dot_aa * dot_bb - dot_ab * dot_ab
    eps = np.finfo(float).eps
    degenerate = denominator <= eps
    safe_denominator = np.where(degenerate, 1.0, denominator)
    u = (dot_bb * dot_ap - dot_ab * dot_bp) / safe_denominator
    v = (dot_aa * dot_bp - dot_ab * dot_ap) / safe_denominator
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    projection = triangles[:, 0] + u[:, None] * edge_a + v[:, None] * edge_b
    projected_distance = np.linalg.norm(points - projection, axis=1)
    edge_distance = np.minimum(
        np.minimum(
            _point_segment_distance_batch(points, triangles[:, 0], triangles[:, 1]),
            _point_segment_distance_batch(points, triangles[:, 1], triangles[:, 2]),
        ),
        _point_segment_distance_batch(points, triangles[:, 2], triangles[:, 0]),
    )
    return np.where(degenerate, edge_distance, np.where(inside, projected_distance, edge_distance))


def _segment_segment_distance_batch(
    first_starts: np.ndarray,
    first_ends: np.ndarray,
    second_starts: np.ndarray,
    second_ends: np.ndarray,
) -> np.ndarray:
    """Batched equivalent of `_segment_segment_distance`; identical formula, N pairs at once."""
    first = first_ends - first_starts
    second = second_ends - second_starts
    between = first_starts - second_starts
    a = _dot_rows(first, first)
    b = _dot_rows(first, second)
    c = _dot_rows(second, second)
    d = _dot_rows(first, between)
    e = _dot_rows(second, between)
    denominator = a * c - b * b
    eps = np.finfo(float).eps
    degenerate = denominator <= eps
    safe_denominator = np.where(degenerate, 1.0, denominator)
    s = np.clip((b * e - c * d) / safe_denominator, 0.0, 1.0)
    t = np.clip((a * e - b * d) / safe_denominator, 0.0, 1.0)
    general = np.linalg.norm(
        (first_starts + s[:, None] * first) - (second_starts + t[:, None] * second), axis=1
    )
    fallback = np.minimum(
        _point_segment_distance_batch(first_starts, second_starts, second_ends),
        _point_segment_distance_batch(first_ends, second_starts, second_ends),
    )
    return np.where(degenerate, fallback, general)


_TRIANGLE_EDGES = ((0, 1), (1, 2), (2, 0))


def _triangle_distance_batch(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Batched equivalent of `_triangle_distance`; identical 6+9 sub-distances, N pairs at once."""
    distances = [_point_triangle_distance_batch(first[:, index], second) for index in range(3)]
    distances += [_point_triangle_distance_batch(second[:, index], first) for index in range(3)]
    for first_index, first_next in _TRIANGLE_EDGES:
        for second_index, second_next in _TRIANGLE_EDGES:
            distances.append(
                _segment_segment_distance_batch(
                    first[:, first_index],
                    first[:, first_next],
                    second[:, second_index],
                    second[:, second_next],
                )
            )
    return np.min(np.stack(distances, axis=1), axis=1)


def _segment_triangle_intersects_batch(
    starts: np.ndarray, ends: np.ndarray, triangles: np.ndarray, tolerance: float
) -> np.ndarray:
    """Batched equivalent of `_segment_triangle_intersects`; identical algebra, N pairs at once."""
    direction = ends - starts
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(direction, edge_b)
    determinant = _dot_rows(edge_a, cross)
    near_parallel = np.abs(determinant) <= tolerance
    safe_determinant = np.where(near_parallel, 1.0, determinant)
    inverse = 1.0 / safe_determinant
    offset = starts - triangles[:, 0]
    u = inverse * _dot_rows(offset, cross)
    direction_cross = np.cross(offset, edge_a)
    v = inverse * _dot_rows(direction, direction_cross)
    distance = inverse * _dot_rows(edge_b, direction_cross)
    valid = (
        (u >= -tolerance)
        & (u <= 1.0 + tolerance)
        & (v >= -tolerance)
        & (u + v <= 1.0 + tolerance)
        & (distance >= -tolerance)
        & (distance <= 1.0 + tolerance)
    )
    parallel_hit = (
        np.minimum(
            _point_triangle_distance_batch(starts, triangles),
            _point_triangle_distance_batch(ends, triangles),
        )
        <= tolerance
    )
    return np.where(near_parallel, parallel_hit, valid)


def _triangles_segment_intersect_batch(
    first: np.ndarray, second: np.ndarray, tolerance: float
) -> np.ndarray:
    """Segment-triangle half of `_triangles_intersect_batch` (no distance fallback)."""
    intersects = np.zeros(len(first), dtype=bool)
    for start_index, end_index in _TRIANGLE_EDGES:
        intersects |= _segment_triangle_intersects_batch(
            first[:, start_index], first[:, end_index], second, tolerance
        )
    for start_index, end_index in _TRIANGLE_EDGES:
        intersects |= _segment_triangle_intersects_batch(
            second[:, start_index], second[:, end_index], first, tolerance
        )
    return intersects


def _triangles_intersect_batch(
    first: np.ndarray, second: np.ndarray, tolerance: float
) -> np.ndarray:
    """Batched equivalent of `_triangles_intersect`; identical edge/fallback checks, N at once."""
    intersects = _triangles_segment_intersect_batch(first, second, tolerance)
    intersects |= _triangle_distance_batch(first, second) <= tolerance
    return intersects


@dataclass(frozen=True)
class MeshContactMeasurement:
    """Closest-face clearance from the geometric engine's triangle distance.

    ``clearance`` is the minimum triangle-triangle distance. The face anchors are
    the closest candidate faces. They are not a tooth-centroid measurement.
    """

    clearance: float
    intersects: bool
    depth: float
    face_a: int | None
    face_b: int | None
    point_a: tuple[float, float, float] | None
    point_b: tuple[float, float, float] | None
    validation_status: str


def _face_anchor(mesh: trimesh.Trimesh, face_index: int) -> tuple[float, float, float]:
    triangle = np.asarray(mesh.triangles[face_index], dtype=np.float64)
    anchor = triangle.mean(axis=0)
    return (float(anchor[0]), float(anchor[1]), float(anchor[2]))


def measure_mesh_contact(
    first: trimesh.Trimesh,
    second: trimesh.Trimesh,
    broadphase_tolerance: float,
    intersection_tolerance: float,
    *,
    proximity_threshold: float | None = None,
) -> MeshContactMeasurement:
    """Same rtree narrow phase as validation, plus the closest face pair."""
    distance, intersects, depth, face_a, face_b = _mesh_pair_metrics_with_faces(
        first, second, broadphase_tolerance, intersection_tolerance
    )
    if face_a is None or face_b is None or not np.isfinite(distance):
        status = ValidationStatus.INVALID.value
        point_a = point_b = None
    else:
        if intersects:
            status = ValidationStatus.ERROR.value
        elif proximity_threshold is not None and distance <= proximity_threshold:
            status = ValidationStatus.WARNING.value
        else:
            status = ValidationStatus.PASS.value
        point_a = _face_anchor(first, face_a)
        point_b = _face_anchor(second, face_b)
    return MeshContactMeasurement(
        distance if np.isfinite(distance) else float("inf"),
        intersects,
        depth,
        face_a,
        face_b,
        point_a,
        point_b,
        status,
    )


def _triangle_aabb_bounds(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-triangle axis-aligned bounds; identical to stacking min/max of each triangle."""
    return triangles.min(axis=1), triangles.max(axis=1)


def _adaptive_cluster_cell(mins: np.ndarray, maxs: np.ndarray, tolerance: float) -> float:
    """Spatial cluster size for first-mesh rtree queries; larger → fewer Python queries."""
    if len(mins) == 0:
        return max(float(tolerance), 1.0)
    extents = np.linalg.norm(maxs - mins, axis=1)
    median = float(np.median(extents)) if len(extents) else float(tolerance)
    # Floor at 1.0mm-scale: real crown triangles are sub-mm to ~1mm; smaller cells explode
    # query counts without shrinking the exact candidate set.
    return max(median * 2.0, float(tolerance), 1.0)


def _cached_triangle_aabb_bounds(
    mesh: trimesh.Trimesh, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse per-mesh triangle AABBs across pair evaluations in the same validate() call."""
    cached = getattr(mesh, "_alignerstudio_tri_aabb", None)
    if cached is not None and cached[0] is triangles:
        return cached[1], cached[2]
    mins, maxs = _triangle_aabb_bounds(triangles)
    mesh._alignerstudio_tri_aabb = (triangles, mins, maxs)
    return mins, maxs


def _spatial_clusters(
    mins: np.ndarray, maxs: np.ndarray, cell: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Bucket triangles by AABB-center grid cell. Returns (indices, cluster_lo, cluster_hi)."""
    centers = 0.5 * (mins + maxs)
    keys = np.floor(centers / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        buckets[(int(key[0]), int(key[1]), int(key[2]))].append(index)
    clusters: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for indices in buckets.values():
        idx = np.asarray(indices, dtype=np.int64)
        clusters.append((idx, mins[idx].min(axis=0), maxs[idx].max(axis=0)))
    return clusters


def _aabb_candidate_pairs_clustered_rtree(
    first_mins: np.ndarray,
    first_maxs: np.ndarray,
    second_mins: np.ndarray,
    second_maxs: np.ndarray,
    second_tree,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `_aabb_distance(...) <= tolerance` pairs via clustered rtree + vectorized gate.

    Replaces the former per-triangle Python rtree loop. Each first-mesh spatial cluster issues
    one expanded AABB query (safe superset), then the same squared AABB-distance gate admits
    exactly the pairs the original path would have kept.
    """
    if len(first_mins) == 0 or len(second_mins) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    cell = _adaptive_cluster_cell(first_mins, first_maxs, tolerance)
    tolerance_sq = float(tolerance) * float(tolerance)
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for indices, cluster_lo, cluster_hi in _spatial_clusters(first_mins, first_maxs, cell):
        query_bounds = (
            float(cluster_lo[0] - tolerance),
            float(cluster_lo[1] - tolerance),
            float(cluster_lo[2] - tolerance),
            float(cluster_hi[0] + tolerance),
            float(cluster_hi[1] + tolerance),
            float(cluster_hi[2] + tolerance),
        )
        with _RTREE_QUERY_LOCK:
            candidates = np.fromiter(second_tree.intersection(query_bounds), dtype=np.int64)
        if len(candidates) == 0:
            continue
        gap = np.maximum(
            first_mins[indices][:, None, :] - second_maxs[candidates][None, :, :],
            second_mins[candidates][None, :, :] - first_maxs[indices][:, None, :],
        )
        distance_sq = np.sum(np.maximum(gap, 0.0) ** 2, axis=2)
        cluster_first, cluster_second = np.nonzero(distance_sq <= tolerance_sq)
        if len(cluster_first):
            first_parts.append(indices[cluster_first])
            second_parts.append(candidates[cluster_second])
    if not first_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(first_parts), np.concatenate(second_parts)


def _mesh_pair_metrics(
    first: trimesh.Trimesh,
    second: trimesh.Trimesh,
    broadphase_tolerance: float,
    intersection_tolerance: float,
) -> tuple[float, bool, float]:
    """Exact narrow-phase distance/intersection on AABB-filtered candidate pairs.

    Candidate generation uses clustered rtree queries plus the same `_aabb_distance` gate as the
    original full cross-product / per-triangle rtree paths. Narrow-phase math is the same
    `_triangle_distance`/`_triangles_intersect` algebra in numpy batches; distance is computed
    once and reused for the intersection distance-fallback so candidates are not evaluated twice.
    """
    distance, intersects, depth, _face_a, _face_b = _mesh_pair_metrics_with_faces(
        first, second, broadphase_tolerance, intersection_tolerance
    )
    return distance, intersects, depth


def _mesh_pair_metrics_with_faces(
    first: trimesh.Trimesh,
    second: trimesh.Trimesh,
    broadphase_tolerance: float,
    intersection_tolerance: float,
) -> tuple[float, bool, float, int | None, int | None]:
    first_triangles = np.asarray(first.triangles)
    second_triangles = np.asarray(second.triangles)
    tolerance = max(broadphase_tolerance, 0.0)
    # Query the denser mesh's triangle tree from the sparser mesh to minimize cluster queries.
    swapped = len(first_triangles) > len(second_triangles)
    query_mesh = second
    if swapped:
        first_triangles, second_triangles = second_triangles, first_triangles
        query_mesh = first
    first_mins, first_maxs = _cached_triangle_aabb_bounds(
        second if swapped else first, first_triangles
    )
    second_mins, second_maxs = _cached_triangle_aabb_bounds(query_mesh, second_triangles)
    first_indices, second_indices = _aabb_candidate_pairs_clustered_rtree(
        first_mins,
        first_maxs,
        second_mins,
        second_maxs,
        query_mesh.triangles_tree,
        tolerance,
    )
    if len(first_indices) == 0:
        return float("inf"), False, 0.0, None, None
    first_batch = first_triangles[first_indices]
    second_batch = second_triangles[second_indices]
    distances = _triangle_distance_batch(first_batch, second_batch)
    # Same as `_triangles_intersect_batch`, but reuse `distances` for the distance fallback.
    intersect_flags = _triangles_segment_intersect_batch(
        first_batch, second_batch, intersection_tolerance
    )
    intersect_flags |= distances <= intersection_tolerance
    nearest = int(np.argmin(distances))
    minimum = float(distances[nearest])
    intersects = bool(np.any(intersect_flags))
    depth = 0.0
    if intersects:
        overlap_lower = np.maximum(first.bounds[0], second.bounds[0])
        overlap_upper = np.minimum(first.bounds[1], second.bounds[1])
        depth = float(np.min(overlap_upper - overlap_lower))
    measured_depth = max(depth, 0.0)
    face_first = int(first_indices[nearest])
    face_second = int(second_indices[nearest])
    if swapped:
        face_first, face_second = face_second, face_first
    return (
        minimum,
        intersects and measured_depth > intersection_tolerance,
        measured_depth,
        face_first,
        face_second,
    )


@dataclass(frozen=True)
class GeometricValidationEngine:
    """Validates every staged mesh pair without mutating stage data."""

    def check_mesh(self, vertices, faces, geometry_record: dict | None = None) -> dict[str, object]:
        """Deterministic topology check for a derived solid. Does not set VERIFIED."""
        return validate_mesh_geometry(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            geometry_record=geometry_record,
        )

    def validate(
        self,
        staging: StagingResult,
        configuration: GeometricValidationConfiguration,
    ) -> TreatmentValidationReport:
        refuse_staging("validation", staging)
        started = perf_counter()
        # Deterministic, provenance-safe cache: only reused when both tooth vertex tuple
        # objects are identical (unmoved geometry across stages). Never suppresses findings.
        pair_cache: _PairCache = {}
        cache_hits = 0
        cache_misses = 0
        cache_lock = Lock()
        # Cross-stage Trimesh/BVH reuse for identical vertex/face objects (unmoved teeth).
        mesh_cache: dict[tuple[int, int], _ValidatedMesh] = {}

        def cached_metrics(
            first_state: StageToothState,
            second_state: StageToothState,
            first_mesh: trimesh.Trimesh,
            second_mesh: trimesh.Trimesh,
            broadphase_tolerance: float,
            intersection_tolerance: float,
        ) -> _PairMetrics:
            nonlocal cache_hits, cache_misses
            key = (id(first_state.vertices), id(second_state.vertices))
            with cache_lock:
                cached = pair_cache.get(key)
                if cached is not None:
                    cache_hits += 1
                    return cached
            measured = _mesh_pair_metrics(
                first_mesh, second_mesh, broadphase_tolerance, intersection_tolerance
            )
            with cache_lock:
                existing = pair_cache.get(key)
                if existing is not None:
                    cache_hits += 1
                    return existing
                pair_cache[key] = measured
                cache_misses += 1
                return measured

        stage_results = tuple(
            self._validate_stage(
                stage,
                staging.provenance,
                configuration,
                pair_metrics=cached_metrics,
                mesh_cache=mesh_cache,
            )
            for stage in staging.stages
        )
        status = _overall_status(stage.status for stage in stage_results)
        logger.info(
            "GEOMETRIC_VALIDATION_STAGES_COMPLETED plan_id=%s duration_ms=%.1f stages=%d "
            "proximity=%d collisions=%d contacts=%d cache_hits=%d cache_misses=%d",
            staging.plan_id,
            (perf_counter() - started) * 1000,
            len(stage_results),
            sum(len(stage.proximity_results) for stage in stage_results),
            sum(len(stage.collision_results) for stage in stage_results),
            sum(len(stage.contact_results) for stage in stage_results),
            cache_hits,
            cache_misses,
        )
        payload = json.dumps(
            {
                "plan_id": staging.plan_id,
                "engine_version": configuration.engine_version,
                "stages": [
                    (stage.stage_index, stage.stage_id, stage.status.value)
                    for stage in stage_results
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return TreatmentValidationReport(
            plan_id=staging.plan_id,
            report_id=hashlib.sha256(payload.encode()).hexdigest(),
            stage_results=stage_results,
            status=status,
            provenance=staging.provenance,
            fixture=staging.fixture,
            warnings=tuple(warning for stage in stage_results for warning in stage.warnings),
            errors=tuple(error for stage in stage_results for error in stage.errors),
        )

    def detect(self, states: tuple[StageToothState, ...]) -> tuple[ValidationFinding, ...]:
        """Hook-compatible collision report using an explicit zero tolerance."""
        findings: list[ValidationFinding] = []
        for first, second in combinations(sorted(states, key=_state_sort_key), 2):
            first_arch = _state_arch(first)
            second_arch = _state_arch(second)
            if first_arch and second_arch and first_arch != second_arch:
                continue
            first_mesh = _mesh_for_state(first)
            second_mesh = _mesh_for_state(second)
            if first_mesh.error or second_mesh.error:
                continue
            _, intersects, _ = _mesh_pair_metrics(first_mesh.mesh, second_mesh.mesh, 0.0, 0.0)
            if intersects:
                findings.append(
                    ValidationFinding(
                        "mesh_intersection",
                        (
                            f"Teeth {_tooth_identity_key(first)} and "
                            f"{_tooth_identity_key(second)} intersect."
                        ),
                        blocking=True,
                    )
                )
        return tuple(findings)

    def _validate_stage(
        self,
        stage,
        provenance,
        configuration,
        *,
        pair_metrics: Callable[
            [StageToothState, StageToothState, trimesh.Trimesh, trimesh.Trimesh, float, float],
            _PairMetrics,
        ]
        | None = None,
        mesh_cache: dict[tuple[int, int], _ValidatedMesh] | None = None,
    ):
        started = perf_counter()
        ordered_states = tuple(sorted(stage.tooth_states, key=_state_sort_key))
        # tooth_number is None for every tooth in semantic-only-experimental mode; keying by it
        # would collapse all teeth to one mesh entry and silently compare a tooth against itself.
        meshes = {
            _state_sort_key(state): _mesh_for_state_cached(state, mesh_cache)
            for state in ordered_states
        }
        errors = tuple(
            f"Tooth {_state_sort_key(state)}: {meshes[_state_sort_key(state)].error}"
            for state in ordered_states
            if meshes[_state_sort_key(state)].error
        )
        metrics_fn = pair_metrics or (
            lambda _first_state, _second_state, first_mesh, second_mesh, broad, narrow: (
                _mesh_pair_metrics(first_mesh, second_mesh, broad, narrow)
            )
        )
        broadphase = max(
            configuration.proximity_threshold,
            configuration.contact_tolerance,
            configuration.collision_tolerance,
        )
        candidate_pairs: list[
            tuple[StageToothState, StageToothState, _ValidatedMesh, _ValidatedMesh]
        ] = []
        for first, second in combinations(ordered_states, 2):
            # Staging collision/proximity/contact is intra-arch. Cross-arch AABB overlap is
            # expected occlusion and belongs to a separate occlusion analysis — comparing it
            # here both mislabels occlusal contacts as treatment collisions and makes dual-arch
            # validation impractically slow (dozens of dense narrow-phase pairs).
            first_arch = _state_arch(first)
            second_arch = _state_arch(second)
            if first_arch and second_arch and first_arch != second_arch:
                continue
            first_mesh = meshes[_state_sort_key(first)]
            second_mesh = meshes[_state_sort_key(second)]
            if first_mesh.error or second_mesh.error:
                continue
            if _aabb_distance(first_mesh.mesh.bounds, second_mesh.mesh.bounds) > broadphase:
                continue
            candidate_pairs.append((first, second, first_mesh, second_mesh))

        # Pre-build rtree acceleration so pair evaluation never races tree construction.
        for _, _, first_mesh, second_mesh in candidate_pairs:
            _ = first_mesh.mesh.triangles_tree
            _ = second_mesh.mesh.triangles_tree

        def _evaluate(
            item: tuple[StageToothState, StageToothState, _ValidatedMesh, _ValidatedMesh],
        ) -> tuple[StageToothState, StageToothState, _PairMetrics]:
            first, second, first_mesh, second_mesh = item
            return (
                first,
                second,
                metrics_fn(
                    first,
                    second,
                    first_mesh.mesh,
                    second_mesh.mesh,
                    broadphase,
                    configuration.collision_tolerance,
                ),
            )

        workers = _validation_worker_count()
        if workers == 1 or len(candidate_pairs) <= 1:
            evaluated = [_evaluate(item) for item in candidate_pairs]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(candidate_pairs))) as pool:
                # map preserves input order → deterministic report assembly.
                evaluated = list(pool.map(_evaluate, candidate_pairs))
        proximity: list[ProximityResult] = []
        collisions: list[CollisionResult] = []
        contacts: list[ContactResult] = []
        for first, second, (distance, intersects, depth) in evaluated:
            first_key = _tooth_identity_key(first)
            second_key = _tooth_identity_key(second)
            pair_key = f"{stage.stage_index}:{first_key}:{second_key}"
            pair_id = hashlib.sha256(pair_key.encode()).hexdigest()
            proximity.append(
                ProximityResult(
                    stage.stage_index,
                    first_key,
                    second_key,
                    distance,
                    configuration.proximity_threshold,
                    ValidationStatus.WARNING
                    if distance <= configuration.proximity_threshold
                    else ValidationStatus.PASS,
                    provenance,
                    pair_id + ":proximity",
                )
            )
            collisions.append(
                CollisionResult(
                    stage.stage_index,
                    first_key,
                    second_key,
                    intersects,
                    depth if intersects else None,
                    configuration.collision_tolerance,
                    ValidationStatus.ERROR if intersects else ValidationStatus.PASS,
                    provenance,
                    pair_id + ":collision",
                )
            )
            contacts.append(
                ContactResult(
                    stage.stage_index,
                    first_key,
                    second_key,
                    distance <= configuration.contact_tolerance,
                    distance,
                    configuration.contact_tolerance,
                    ValidationStatus.WARNING
                    if distance <= configuration.contact_tolerance
                    else ValidationStatus.PASS,
                    provenance,
                    pair_id + ":contact",
                )
            )
        tooth_results = tuple(
            ToothValidationResult(
                stage.stage_index,
                _tooth_identity_key(state),
                tuple(
                    item
                    for item in proximity
                    if _tooth_identity_key(state) in (item.tooth_a, item.tooth_b)
                ),
                tuple(
                    item
                    for item in collisions
                    if _tooth_identity_key(state) in (item.tooth_a, item.tooth_b)
                ),
                tuple(
                    item
                    for item in contacts
                    if _tooth_identity_key(state) in (item.tooth_a, item.tooth_b)
                ),
                _overall_status(
                    item.status
                    for item in (
                        *[
                            result
                            for result in collisions
                            if _tooth_identity_key(state) in (result.tooth_a, result.tooth_b)
                        ],
                        *[
                            result
                            for result in proximity
                            if _tooth_identity_key(state) in (result.tooth_a, result.tooth_b)
                        ],
                    )
                ),
                provenance,
            )
            for state in ordered_states
        )
        status = (
            ValidationStatus.INVALID
            if errors
            else _overall_status(item.status for item in (*proximity, *collisions, *contacts))
        )
        logger.info(
            "GEOMETRIC_VALIDATION_STAGE_COMPLETED stage_index=%d duration_ms=%.1f "
            "pairs_evaluated=%d proximity_warnings=%d collisions=%d contacts=%d status=%s",
            stage.stage_index,
            (perf_counter() - started) * 1000,
            len(proximity),
            sum(1 for item in proximity if item.status is ValidationStatus.WARNING),
            sum(1 for item in collisions if item.intersects),
            sum(1 for item in contacts if item.is_contact),
            status.value,
        )
        return StageValidationResult(
            stage.stage_index,
            stage.stage_id,
            tooth_results,
            tuple(proximity),
            tuple(collisions),
            tuple(contacts),
            status,
            provenance,
            errors=errors,
        )


def _overall_status(statuses) -> ValidationStatus:
    values = tuple(statuses)
    if any(status is ValidationStatus.INVALID for status in values):
        return ValidationStatus.INVALID
    if any(status is ValidationStatus.ERROR for status in values):
        return ValidationStatus.ERROR
    if any(status is ValidationStatus.WARNING for status in values):
        return ValidationStatus.WARNING
    return ValidationStatus.PASS
