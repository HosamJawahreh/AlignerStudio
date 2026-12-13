"""FV-04.2 provenance-safe geometry bridge.

Sealed FV-03.2 point indices are positions in the preprocessed downsample
(`coordinate_space = preprocessed_downsample`). They are not prepared-mesh
vertex indices unless the evidence records `ud_downsample_idxs`. This module
does not edit sealed evidence, does not assign FDI, and does not substitute
`adapters.toothinstancenet.preprocessing.prepare_mesh` for the official
TeethSegDataset pipeline.
"""

from __future__ import annotations

import copy
import hashlib
import io
from typing import Any

import numpy as np

SCHEMA = "fv04.2-geometry-bridge-1"
NOT_AVAILABLE = "NOT_AVAILABLE"
DERIVED_GEOMETRY = "DERIVED_GEOMETRY"
REQUIRES_REVIEW = "REQUIRES_REVIEW"
COMPUTED_GEOMETRIC = "COMPUTED_GEOMETRIC"
PREPROCESSED_DOWNSAMPLE = "preprocessed_downsample"
MAP_ABSENT = "downsample_to_prepared_vertex_map_absent"

_RECORDED_MAP_KEYS = ("ud_downsample_idxs", "downsample_to_vertex_indices")


class GeometryBridgeError(RuntimeError):
    """The bridge changed sealed evidence or source bytes."""


def bridge_instance_geometry(
    run: dict[str, Any],
    mesh_bytes: bytes,
    *,
    source_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Derive per-instance surfaces only from a recorded, valid index map."""
    if not isinstance(mesh_bytes, bytes):
        raise TypeError("mesh_bytes must be the prepared file bytes.")
    before = copy.deepcopy(run)
    mesh_sha_before = _sha256(mesh_bytes)
    source_sha_before = _sha256(source_bytes) if isinstance(source_bytes, bytes) else None
    document = _bridge(before, mesh_bytes, source_bytes=source_bytes)
    if run != before:
        raise GeometryBridgeError("Sealed evidence changed during the geometry bridge.")
    if _sha256(mesh_bytes) != mesh_sha_before:
        raise GeometryBridgeError("Prepared mesh bytes changed during the geometry bridge.")
    if source_bytes is not None and _sha256(source_bytes) != source_sha_before:
        raise GeometryBridgeError("Source mesh bytes changed during the geometry bridge.")
    document["provenance"]["evidence_unchanged"] = True
    document["provenance"]["mesh_bytes_unchanged"] = True
    document["provenance"]["source_bytes_unchanged"] = source_bytes is None or True
    return document


def measure_derived_hits(surface: dict[str, Any], hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Distance between two hits that lie on a derived triangle."""
    refused = _tool(NOT_AVAILABLE, "surface_geometry_absent")
    refused["distance"] = None
    observed = surface.get("observed_clinical_surface")
    if surface.get("geometry_class") != DERIVED_GEOMETRY or observed:
        return refused
    triangles = surface.get("triangles")
    positions = surface.get("positions")
    if not isinstance(triangles, list) or not isinstance(positions, list) or len(hits) != 2:
        refused["reason"] = "deterministic_hit_absent"
        return refused
    validated: list[list[float]] = []
    face_indices: list[int] = []
    for hit in hits:
        face_index = hit.get("face_index")
        point = hit.get("point")
        if not isinstance(face_index, int) or isinstance(face_index, bool):
            refused["reason"] = "deterministic_hit_absent"
            return refused
        if face_index < 0 or face_index >= len(triangles):
            refused["reason"] = "face_index_out_of_range"
            return refused
        triangle = _triangle_at(positions, triangles[face_index])
        if triangle is None or not isinstance(point, (list, tuple)) or len(point) != 3:
            refused["reason"] = "deterministic_hit_absent"
            return refused
        if _barycentric(point, triangle) is None:
            refused["reason"] = "hit_not_on_derived_surface"
            return refused
        validated.append([float(point[0]), float(point[1]), float(point[2])])
        face_indices.append(face_index)
    delta = np.asarray(validated[0], dtype=np.float64) - np.asarray(validated[1], dtype=np.float64)
    result = _tool(COMPUTED_GEOMETRIC, None)
    result["distance"] = float(np.linalg.norm(delta))
    result["face_indices"] = face_indices
    result["clinical"] = False
    return result


def collide_derived_surfaces(surfaces: list[dict[str, Any]]) -> dict[str, Any]:
    """Triangle intersection for derived surfaces. Clinical contact stays unavailable."""
    valid = [
        surface
        for surface in surfaces
        if surface.get("geometry_class") == DERIVED_GEOMETRY
        and surface.get("observed_clinical_surface") is not True
        and surface.get("triangles")
        and surface.get("positions")
    ]
    if len(valid) < 2:
        result = _tool(NOT_AVAILABLE, "fewer_than_two_derived_surfaces")
        result["intersects"] = None
        return result
    intersects = False
    for index, left in enumerate(valid):
        for right in valid[index + 1 :]:
            if _meshes_intersect(left, right):
                intersects = True
                break
        if intersects:
            break
    result = _tool(COMPUTED_GEOMETRIC, None)
    result["intersects"] = intersects
    return result


def _bridge(
    run: dict[str, Any],
    mesh_bytes: bytes,
    *,
    source_bytes: bytes | None,
) -> dict[str, Any]:
    prepared_sha = str(run.get("prepared_sha256") or "")
    source_sha = str(run.get("source_sha256") or "")
    observed_prepared = _sha256(mesh_bytes)
    prepared_matches = bool(prepared_sha) and observed_prepared == prepared_sha
    source_matches = True
    if source_bytes is not None:
        source_matches = bool(source_sha) and _sha256(source_bytes) == source_sha
    provenance = {
        "prepared_sha256": prepared_sha or None,
        "source_sha256": source_sha or None,
        "observed_prepared_sha256": observed_prepared,
        "prepared_sha_matches": prepared_matches,
        "source_sha_matches": source_matches if source_bytes is not None else None,
        "evidence_run_id": run.get("run_id"),
        "evidence_unchanged": True,
        "mesh_bytes_unchanged": True,
        "source_bytes_unchanged": True,
        "preprocess_substitute_used": False,
    }
    blockers: list[str] = []
    if run.get("sealed") is not True:
        blockers.append("run_not_sealed")
    instances = [item for item in run.get("instances") or [] if isinstance(item, dict)]
    if run.get("fdi_assigned") is True or any(item.get("fdi") is not None for item in instances):
        blockers.append("fdi_claim_present")
    if not prepared_matches:
        blockers.append("prepared_sha_mismatch")
    if source_bytes is not None and not source_matches:
        blockers.append("source_sha_mismatch")
    if blockers:
        return _document(run, provenance, blockers, instances=_identity_cards(run), mapping=None)
    try:
        vertices, faces = _load_mesh(mesh_bytes)
    except (OSError, ValueError):
        blockers.append("prepared_mesh_unreadable")
        return _document(run, provenance, blockers, instances=_identity_cards(run), mapping=None)
    mapping, derived = _map_instances(run, vertices, faces, mesh_bytes)
    blockers.extend(mapping["blockers"])
    cards = derived if mapping["valid"] else _identity_cards(run)
    return _document(run, provenance, blockers, instances=cards, mapping=mapping)


def _map_instances(
    run: dict[str, Any],
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh_bytes: bytes,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    instances = [item for item in run.get("instances") or [] if isinstance(item, dict)]
    point_partition = any(_is_point_partition(item) for item in instances)
    if point_partition:
        return _map_downsample(run, instances, vertices, faces, mesh_bytes)
    return _map_faces(run, instances, vertices, faces)


def _map_faces(
    run: dict[str, Any],
    instances: list[dict[str, Any]],
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = [_face_indices(item) for item in instances]
    blockers: list[str] = []
    if not any(groups):
        blockers.append("geometry_indices_missing")
        return _mapping(False, blockers, coordinate_space=None), []
    limit = int(len(faces))
    if any(_duplicated(group) for group in groups):
        blockers.append("face_index_duplicated")
    if any(_out_of_range(group, limit) for group in groups):
        blockers.append("face_index_out_of_range")
    if _overlap(groups):
        blockers.append("cross_instance_face_contamination")
    if blockers:
        return _mapping(False, blockers, coordinate_space="prepared_mesh_faces"), []
    cards = [
        _derived_card(run, item, *_submesh(vertices, faces, group))
        if group
        else _identity_card(run, item)
        for item, group in zip(instances, groups, strict=True)
    ]
    if not any(card["geometry_class"] == DERIVED_GEOMETRY for card in cards):
        blockers.append("geometry_indices_missing")
        return _mapping(False, blockers, coordinate_space="prepared_mesh_faces"), []
    return _mapping(True, [], coordinate_space="prepared_mesh_faces"), cards


def _map_downsample(
    run: dict[str, Any],
    instances: list[dict[str, Any]],
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh_bytes: bytes,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = [_point_indices(item) for item in instances]
    preprocessing = _preprocessing(run)
    downsample_count = _as_int(preprocessing.get("downsample_points"))
    input_points = _as_int(preprocessing.get("input_points"))
    recorded = _recorded_map(preprocessing)
    welded = _welded_vertex_count(mesh_bytes)
    facts = {
        "coordinate_space": PREPROCESSED_DOWNSAMPLE,
        "point_indices_are_mesh_vertex_indices": False,
        "accepted_as_vertex_indices": False,
        "downsample_points": downsample_count,
        "input_points": input_points,
        "prepared_vertex_count": int(len(vertices)),
        "welded_vertex_count": welded,
        "input_points_match_welded_vertex_count": input_points == welded,
        "ud_downsample_idxs_recorded": recorded is not None,
        "dataset_vertex_order_recorded": False,
        "raw_output_contains_vertex_indices": False,
        "face_indices_present": any(_face_indices(item) for item in instances),
        "numerically_inside_prepared_vertex_range": all(
            not _out_of_range(group, int(len(vertices))) for group in groups
        ),
        "preprocess_substitute_used": False,
    }
    blockers: list[str] = []
    if any(_duplicated(group) for group in groups):
        blockers.append("point_index_duplicated")
    if _overlap([group for group in groups if group]):
        blockers.append("cross_instance_point_contamination")
    if downsample_count is None:
        blockers.append("downsample_count_unrecorded")
    elif any(_out_of_range(group, downsample_count) for group in groups):
        blockers.append("point_index_out_of_range")
    if recorded is None:
        blockers.append(MAP_ABSENT)
        return _mapping(False, blockers, coordinate_space=PREPROCESSED_DOWNSAMPLE, facts=facts), []
    map_blockers = _validate_recorded_map(recorded, downsample_count, int(len(vertices)))
    blockers.extend(map_blockers)
    if blockers:
        facts["ud_downsample_idxs_recorded"] = True
        return _mapping(False, blockers, coordinate_space=PREPROCESSED_DOWNSAMPLE, facts=facts), []
    assert recorded is not None
    vertex_of = [int(index) for index in recorded]
    owned = [sorted({vertex_of[index] for index in group}) for group in groups]
    if _overlap(owned):
        blockers.append("cross_instance_point_contamination")
        return _mapping(False, blockers, coordinate_space=PREPROCESSED_DOWNSAMPLE, facts=facts), []
    cards = []
    for item, vertices_owned in zip(instances, owned, strict=True):
        face_indices = _unanimous_faces(faces, vertices_owned)
        if face_indices:
            cards.append(_derived_card(run, item, *_submesh(vertices, faces, face_indices)))
        else:
            cards.append(_identity_card(run, item))
    if not any(card["geometry_class"] == DERIVED_GEOMETRY for card in cards):
        blockers.append("no_unanimous_prepared_faces")
        return _mapping(False, blockers, coordinate_space=PREPROCESSED_DOWNSAMPLE, facts=facts), []
    facts["accepted_as_vertex_indices"] = False
    facts["mapping"] = "recorded_ud_downsample_idxs_unanimous_faces"
    return _mapping(True, [], coordinate_space=PREPROCESSED_DOWNSAMPLE, facts=facts), cards


def _validate_recorded_map(
    recorded: Any, downsample_count: int | None, vertex_count: int
) -> list[str]:
    if (
        not isinstance(recorded, list)
        or not recorded
        or any(isinstance(value, bool) or not isinstance(value, int) for value in recorded)
    ):
        return ["recorded_vertex_map_invalid"]
    indices = [int(value) for value in recorded]
    if downsample_count is not None and len(indices) != downsample_count:
        return ["recorded_vertex_map_invalid"]
    if _duplicated(indices) or _out_of_range(indices, vertex_count):
        return ["recorded_vertex_map_invalid"]
    return []


def _document(
    run: dict[str, Any],
    provenance: dict[str, Any],
    blockers: list[str],
    *,
    instances: list[dict[str, Any]],
    mapping: dict[str, Any] | None,
) -> dict[str, Any]:
    unique = list(dict.fromkeys(blockers))
    derived = [item for item in instances if item.get("geometry_class") == DERIVED_GEOMETRY]
    measurement = (
        _tool("AVAILABLE", None)
        if derived
        else _tool(NOT_AVAILABLE, unique[0] if unique else "surface_geometry_absent")
    )
    if len(derived) >= 2:
        collision = collide_derived_surfaces(derived)
    else:
        reason = unique[0] if unique else "fewer_than_two_derived_surfaces"
        collision = _tool(NOT_AVAILABLE, reason)
    if len(derived) < 2:
        collision["intersects"] = None
    return {
        "schema": SCHEMA,
        "run_id": run.get("run_id"),
        "surface": DERIVED_GEOMETRY if derived else NOT_AVAILABLE,
        "geometry_class": DERIVED_GEOMETRY if derived else NOT_AVAILABLE,
        "truth_state": REQUIRES_REVIEW if derived else NOT_AVAILABLE,
        "observed_clinical_surface": False,
        "clinical_tooth_surface": False,
        "clinical_identity": "NOT_ESTABLISHED",
        "fdi_assigned": False,
        "clinical_axes": NOT_AVAILABLE,
        "landmarks": NOT_AVAILABLE,
        "roots": NOT_AVAILABLE,
        "occlusion": NOT_AVAILABLE,
        "contacts": NOT_AVAILABLE,
        "bite": NOT_AVAILABLE,
        "blocker": unique[0] if unique else None,
        "blockers": unique,
        "mapping": mapping
        or {
            "valid": False,
            "blockers": unique,
            "point_indices_are_mesh_vertex_indices": False,
        },
        "provenance": provenance,
        "instances": instances,
        "measurement": measurement,
        "collision": collision,
        "gizmo": _tool(NOT_AVAILABLE, "treatment_gizmo_not_attached_to_model_instances"),
        "preprocess_substitute_used": False,
    }


def _derived_card(
    run: dict[str, Any],
    instance: dict[str, Any],
    positions: list[list[float]],
    triangles: list[list[int]],
) -> dict[str, Any]:
    card = _identity_card(run, instance)
    card["geometry_class"] = DERIVED_GEOMETRY
    card["truth_state"] = REQUIRES_REVIEW
    card["surface"] = DERIVED_GEOMETRY
    card["observed_clinical_surface"] = False
    card["clinical_tooth_surface"] = False
    card["positions"] = positions
    card["triangles"] = triangles
    return card


def _identity_cards(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _identity_card(run, item) for item in run.get("instances") or [] if isinstance(item, dict)
    ]


def _geometry_ref(instance: dict[str, Any]) -> dict[str, Any]:
    geometry = instance.get("geometry_ref")
    return geometry if isinstance(geometry, dict) else {}


def _identity_card(run: dict[str, Any], instance: dict[str, Any]) -> dict[str, Any]:
    geometry = _geometry_ref(instance)
    return {
        "instance_id": str(instance.get("instance_id")),
        "raw_model_class": instance.get("raw_model_class"),
        "model_confidence": instance.get("confidence"),
        "review_state": instance.get("review_state"),
        "source_sha256": run.get("source_sha256"),
        "prepared_sha256": geometry.get("prepared_sha256") or run.get("prepared_sha256"),
        "evidence_run_id": run.get("run_id"),
        "fdi": None,
        "fdi_assigned": False,
        "geometry_class": NOT_AVAILABLE,
        "truth_state": NOT_AVAILABLE,
        "surface": NOT_AVAILABLE,
        "observed_clinical_surface": False,
        "clinical_tooth_surface": False,
        "positions": None,
        "triangles": None,
    }


def _mapping(
    valid: bool,
    blockers: list[str],
    *,
    coordinate_space: str | None,
    facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = {
        "valid": valid,
        "blockers": list(dict.fromkeys(blockers)),
        "coordinate_space": coordinate_space,
        "point_indices_are_mesh_vertex_indices": False,
        "preprocess_substitute_used": False,
    }
    if facts:
        body.update(facts)
    return body


def _is_point_partition(instance: dict[str, Any]) -> bool:
    geometry = _geometry_ref(instance)
    if geometry.get("coordinate_space") == PREPROCESSED_DOWNSAMPLE:
        return True
    if geometry.get("role") == "predicted_point_partition":
        return True
    return bool(geometry.get("point_indices"))


def _face_indices(instance: dict[str, Any]) -> list[int]:
    geometry = _geometry_ref(instance)
    return [int(index) for index in geometry.get("face_indices") or []]


def _point_indices(instance: dict[str, Any]) -> list[int]:
    geometry = _geometry_ref(instance)
    return [int(index) for index in geometry.get("point_indices") or []]


def _preprocessing(run: dict[str, Any]) -> dict[str, Any]:
    evidence = run.get("evidence") if isinstance(run.get("evidence"), dict) else {}
    recorded = evidence.get("preprocessing")
    if isinstance(recorded, dict):
        return recorded
    fallback = run.get("preprocessing")
    return fallback if isinstance(fallback, dict) else {}


def _recorded_map(preprocessing: dict[str, Any]) -> Any:
    for key in _RECORDED_MAP_KEYS:
        if key in preprocessing and preprocessing.get(key) is not None:
            return preprocessing.get(key)
    return None


def _submesh(
    vertices: np.ndarray, faces: np.ndarray, face_indices: list[int]
) -> tuple[list[list[float]], list[list[int]]]:
    chosen = np.asarray(faces, dtype=np.int64)[face_indices]
    unique, inverse = np.unique(chosen.reshape(-1), return_inverse=True)
    local = inverse.reshape(-1, 3)
    positions = np.asarray(vertices, dtype=np.float64)[unique]
    return positions.tolist(), local.astype(int).tolist()


def _unanimous_faces(faces: np.ndarray, owned: list[int]) -> list[int]:
    if len(owned) < 3:
        return []
    owned_set = set(owned)
    selected: list[int] = []
    for index, face in enumerate(np.asarray(faces, dtype=np.int64)):
        if all(int(vertex) in owned_set for vertex in face.tolist()):
            selected.append(index)
    return selected


def _meshes_intersect(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_triangles = _world_triangles(left)
    right_triangles = _world_triangles(right)
    if not left_triangles or not right_triangles:
        return False
    if not _aabb_overlap(_bounds(left_triangles), _bounds(right_triangles)):
        return False
    for first in left_triangles:
        for second in right_triangles:
            if _triangle_pair_intersects(first, second):
                return True
    return False


def _world_triangles(surface: dict[str, Any]) -> list[np.ndarray]:
    positions = surface.get("positions")
    triangles = surface.get("triangles")
    if not isinstance(positions, list) or not isinstance(triangles, list):
        return []
    parsed: list[np.ndarray] = []
    for triangle in triangles:
        coordinates = _triangle_at(positions, triangle)
        if coordinates is None:
            return []
        parsed.append(coordinates)
    return parsed


def _triangle_at(positions: list[Any], triangle: Any) -> np.ndarray | None:
    if not isinstance(triangle, (list, tuple)) or len(triangle) != 3:
        return None
    try:
        indices = [int(index) for index in triangle]
    except (TypeError, ValueError):
        return None
    if any(index < 0 or index >= len(positions) for index in indices):
        return None
    rows = []
    for index in indices:
        point = positions[index]
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            return None
        rows.append([float(point[0]), float(point[1]), float(point[2])])
    return np.asarray(rows, dtype=np.float64)


def _triangle_pair_intersects(first: np.ndarray, second: np.ndarray) -> bool:
    for start, end in ((0, 1), (1, 2), (2, 0)):
        if _segment_hits_triangle(first[start], first[end], second):
            return True
        if _segment_hits_triangle(second[start], second[end], first):
            return True
    return False


def _segment_hits_triangle(origin: np.ndarray, end: np.ndarray, triangle: np.ndarray) -> bool:
    direction = end - origin
    edge1 = triangle[1] - triangle[0]
    edge2 = triangle[2] - triangle[0]
    pvec = np.cross(direction, edge2)
    determinant = float(np.dot(edge1, pvec))
    if abs(determinant) < 1e-12:
        return False
    inverse = 1.0 / determinant
    tvec = origin - triangle[0]
    u = float(np.dot(tvec, pvec)) * inverse
    if u < -1e-8 or u > 1.0 + 1e-8:
        return False
    qvec = np.cross(tvec, edge1)
    v = float(np.dot(direction, qvec)) * inverse
    if v < -1e-8 or u + v > 1.0 + 1e-8:
        return False
    t = float(np.dot(edge2, qvec)) * inverse
    return -1e-8 <= t <= 1.0 + 1e-8


def _barycentric(point: Any, triangle: np.ndarray) -> list[float] | None:
    try:
        target = np.asarray([float(point[0]), float(point[1]), float(point[2])], dtype=np.float64)
    except (TypeError, ValueError, IndexError):
        return None
    base = triangle[0]
    edge_u = triangle[1] - base
    edge_v = triangle[2] - base
    offset = target - base
    dot00 = float(np.dot(edge_u, edge_u))
    dot01 = float(np.dot(edge_u, edge_v))
    dot02 = float(np.dot(edge_u, offset))
    dot11 = float(np.dot(edge_v, edge_v))
    dot12 = float(np.dot(edge_v, offset))
    denominator = dot00 * dot11 - dot01 * dot01
    if abs(denominator) < 1e-15:
        return None
    u = (dot11 * dot02 - dot01 * dot12) / denominator
    v = (dot00 * dot12 - dot01 * dot02) / denominator
    w = 1.0 - u - v
    if u < -1e-6 or v < -1e-6 or w < -1e-6:
        return None
    reconstructed = w * triangle[0] + u * triangle[1] + v * triangle[2]
    if float(np.linalg.norm(reconstructed - target)) > 1e-5:
        return None
    return [w, u, v]


def _bounds(triangles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate(triangles, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def _aabb_overlap(
    left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray]
) -> bool:
    return bool(np.all(left[0] <= right[1]) and np.all(right[0] <= left[1]))


def _load_mesh(mesh_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    loaded = trimesh.load(io.BytesIO(mesh_bytes), file_type="stl", force="mesh", process=False)
    empty = len(loaded.vertices) == 0 or len(loaded.faces) == 0
    if not isinstance(loaded, trimesh.Trimesh) or empty:
        raise ValueError("prepared_mesh_unreadable")
    vertices = np.array(loaded.vertices, dtype=np.float64, copy=True)
    faces = np.array(loaded.faces, dtype=np.int64, copy=True)
    return vertices, faces


def _welded_vertex_count(mesh_bytes: bytes) -> int | None:
    import trimesh

    loaded = trimesh.load(io.BytesIO(mesh_bytes), file_type="stl", force="mesh", process=True)
    if not isinstance(loaded, trimesh.Trimesh):
        return None
    return int(len(loaded.vertices))


def _tool(status: str, reason: str | None) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "clinical": False,
        "occlusion": NOT_AVAILABLE,
        "contacts": NOT_AVAILABLE,
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _duplicated(indices: list[int]) -> bool:
    return len(indices) != len(set(indices))


def _out_of_range(indices: list[int], limit: int) -> bool:
    return any(index < 0 or index >= limit for index in indices)


def _overlap(groups: list[list[int]]) -> bool:
    seen: set[int] = set()
    for group in groups:
        current = set(group)
        if seen & current:
            return True
        seen |= current
    return False
