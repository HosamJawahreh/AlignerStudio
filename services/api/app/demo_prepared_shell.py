"""Presentation shell from an existing prepared base, with the floor plate removed.

The prepared artifact is an R14 base: exact scan triangles, a lofted wall, and a
filled floor. This module keeps the exact triangles and the wall, and deletes only
the floor plate when that plate is one planar ring. It does not write files, remesh,
or fill the palate, the floor, or interproximal space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.demo_gingiva import _edge_table, _metrics, _walk_loops, _weld
from app.screen3_context import _encode, _triangle_keys

METHOD = "prepared_base_minus_floor/1"
MIN_FLOOR_AREA_MM2 = 50.0
MAX_UNCLASSIFIED_AREA_MM2 = 2.0
MIN_FLOOR_ALIGN = 0.9
MAX_FLOOR_FLATNESS_MM = 0.05


def presentation_from_prepared(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    prepared_vertices: np.ndarray,
    prepared_faces: np.ndarray,
    crown_keys: np.ndarray,
) -> tuple[bytes, dict[str, Any]]:
    """Return a presentation buffer, or empty bytes when the floor cannot be separated."""
    raw_vertices, raw_faces = _weld(np.asarray(raw_vertices, dtype=np.float64), np.asarray(raw_faces, dtype=np.int64))
    prepared_vertices, prepared_faces = _weld(
        np.asarray(prepared_vertices, dtype=np.float64),
        np.asarray(prepared_faces, dtype=np.int64),
    )
    report = _decline("not_classified")
    if len(prepared_faces) == 0 or len(raw_faces) == 0:
        return b"", _decline("empty_mesh")

    import trimesh

    raw_keys = _triangle_keys(raw_vertices, raw_faces)
    prepared_keys = _triangle_keys(prepared_vertices, prepared_faces)
    anatomy = np.isin(prepared_keys, raw_keys)
    if int(anatomy.sum()) == 0:
        return b"", _decline("no_exact_anatomy")

    mesh = trimesh.Trimesh(vertices=prepared_vertices, faces=prepared_faces, process=False)
    direction = _base_direction(raw_vertices, prepared_vertices)
    if direction is None:
        return b"", _decline("base_direction_unknown")
    height = mesh.triangles_center @ direction
    align = np.abs(mesh.face_normals @ direction)
    adjacency = _adjacency(mesh.face_adjacency, len(prepared_faces))
    floor = _flood_floor(anatomy, align, height, adjacency)
    if not floor.any():
        return b"", _decline("floor_not_found")

    floor_area = float(mesh.area_faces[floor].sum())
    boundary, loop_count, flatness = _floor_ring(prepared_vertices, prepared_faces[floor])
    if floor_area < MIN_FLOOR_AREA_MM2 or loop_count != 1 or boundary < 32 or boundary > 128:
        return b"", _decline("floor_ring_not_singular")
    if flatness > MAX_FLOOR_FLATNESS_MM or float(align[floor].min()) < MIN_FLOOR_ALIGN:
        return b"", _decline("floor_not_planar")

    reached = _reachable(floor, anatomy, adjacency)
    unclassified = (~anatomy) & ~reached
    unclassified_area = float(mesh.area_faces[unclassified].sum())
    if unclassified_area > MAX_UNCLASSIFIED_AREA_MM2:
        return b"", _decline("unclassified_surface")

    gingiva = anatomy.copy()
    wall = reached & ~floor & ~anatomy
    if len(crown_keys):
        gingiva = gingiva & ~np.isin(prepared_keys, crown_keys)
    ordered = np.vstack([prepared_faces[gingiva], prepared_faces[wall]]) if wall.any() else prepared_faces[gingiva]
    if len(ordered) == 0:
        return b"", _decline("no_gingiva_faces")
    metrics = _metrics(prepared_vertices, ordered)
    if metrics["nonmanifold_edges"] or metrics["degenerate_faces"]:
        return b"", _decline("seam_invalid")
    intersections = _self_intersections(prepared_vertices, ordered)
    reasons = ["footprint_left_open"]
    if intersections is None:
        reasons.append("self_intersection_not_measured")
    elif intersections > 0:
        reasons.append("prepared_seam_intersections")
    data, _, _ = _encode(prepared_vertices, ordered)
    report = {
        "method": METHOD,
        "used": True,
        "status": "REQUIRES_REVIEW",
        "reasons": reasons,
        "shell_source": "prepared_base_minus_floor",
        "base_face_start": int(gingiva.sum()),
        "repaired": False,
        "floor_filled": False,
        "anatomy_invented": False,
        "presentation": metrics,
        "classification": {
            "exact_anatomy_faces": int(anatomy.sum()),
            "floor_faces_removed": int(floor.sum()),
            "floor_area_mm2": round(floor_area, 1),
            "floor_boundary_edges": int(boundary),
            "floor_flatness_mm": round(flatness, 4),
            "wall_faces": int(wall.sum()),
            "unclassified_excluded_mm2": round(unclassified_area, 3),
            "self_intersections": intersections,
            "source_modified": False,
            "crowns_modified": False,
        },
    }
    return data, report


def _decline(reason: str) -> dict[str, Any]:
    return {
        "method": METHOD,
        "used": False,
        "status": "FAIL",
        "reasons": [reason],
        "shell_source": "prepared_base_declined",
        "base_face_start": 0,
        "repaired": False,
        "floor_filled": False,
        "anatomy_invented": False,
        "presentation": {},
        "classification": {},
    }


def _base_direction(raw: np.ndarray, prepared: np.ndarray) -> np.ndarray | None:
    raw_min, raw_max = raw.min(axis=0), raw.max(axis=0)
    prep_min, prep_max = prepared.min(axis=0), prepared.max(axis=0)
    growth = np.maximum(prep_max - raw_max, 0.0) + np.maximum(raw_min - prep_min, 0.0)
    axis = int(np.argmax(growth))
    if float(growth[axis]) < 0.5:
        return None
    sign = 1.0 if (prep_max[axis] - raw_max[axis]) >= (raw_min[axis] - prep_min[axis]) else -1.0
    direction = np.zeros(3, dtype=np.float64)
    direction[axis] = sign
    return direction


def _adjacency(pairs: np.ndarray, count: int) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(count)]
    for left, right in pairs:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))
    return adjacency


def _flood_floor(
    anatomy: np.ndarray,
    align: np.ndarray,
    height: np.ndarray,
    adjacency: list[list[int]],
) -> np.ndarray:
    derived = np.flatnonzero(~anatomy)
    floor = np.zeros(len(anatomy), dtype=bool)
    if len(derived) == 0:
        return floor
    seed = int(derived[int(np.argmax(height[derived]))])
    if align[seed] < MIN_FLOOR_ALIGN:
        return floor
    stack = [seed]
    floor[seed] = True
    while stack:
        face = stack.pop()
        for neighbor in adjacency[face]:
            if floor[neighbor] or anatomy[neighbor] or align[neighbor] < 0.65:
                continue
            floor[neighbor] = True
            stack.append(neighbor)
    return floor


def _reachable(floor: np.ndarray, anatomy: np.ndarray, adjacency: list[list[int]]) -> np.ndarray:
    reached = floor.copy()
    stack = list(np.flatnonzero(floor))
    while stack:
        face = stack.pop()
        for neighbor in adjacency[face]:
            if reached[neighbor] or anatomy[neighbor]:
                continue
            reached[neighbor] = True
            stack.append(neighbor)
    return reached


def _floor_ring(vertices: np.ndarray, faces: np.ndarray) -> tuple[int, int, float]:
    edges, counts = _edge_table(faces)
    boundary = edges[counts == 1] if len(counts) else np.empty((0, 2), dtype=np.int64)
    loops = _walk_loops(boundary, vertices) if len(boundary) else []
    flatness = 0.0
    if len(loops) == 1:
        points = vertices[np.asarray(loops[0], dtype=np.int64)]
        centered = points - points.mean(axis=0)
        _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
        flatness = float(np.abs(centered @ vh[-1]).max()) if len(points) else 0.0
    return int(len(boundary)), int(len(loops)), flatness


def _self_intersections(vertices: np.ndarray, faces: np.ndarray) -> int | None:
    try:
        import meshlib.mrmeshpy as mr
        from engines.geometry.meshlib_prepared_arch import _numpy_to_mesh
    except Exception:
        return None
    mesh = _numpy_to_mesh(mr, vertices, faces)
    found = mr.findSelfCollidingTriangles(mr.MeshPart(mesh), touchIsIntersection=False)
    return int(found.size())
