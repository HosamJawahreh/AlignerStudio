"""Presentation base lofted from the scan's own cut boundary.

The prepared wall is a 64-point loft. On this case its gingiva seam is a set of
open chains, so the posterior panel stands off the scan and the free rim is a
flat 64-gon. This module discards that wall and the floor plate. It keeps every
exact scan triangle selected for the gingiva and builds a new wall from the one
closed arch-to-wall loop.

A straight drop from that loop cuts the gingiva within the first millimetre,
because the cut overhangs the boundary. The loft therefore leaves the seam,
flares 1 mm to a smooth outer profile within 0.3 mm, then drops to an open
planar rim. Adjacent slivers left by that flare are faired locally. The palate
and the mandibular floor are not capped.

If the seam is not one closed loop, or the loft still intersects the gingiva or
itself, the function returns no mesh. The caller keeps the previous shell.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.demo_gingiva import _metrics, _walk_loops, _weld
from app.demo_prepared_shell import (
    _adjacency,
    _base_direction,
    _flood_floor,
    _floor_ring,
    _reachable,
)
from app.screen3_context import _encode, _triangle_keys

METHOD = "presentation_loft_base/1"
MIN_FLOOR_AREA_MM2 = 50.0
MAX_UNCLASSIFIED_AREA_MM2 = 2.0
MIN_FLOOR_ALIGN = 0.9
MAX_FLOOR_FLATNESS_MM = 0.05
MAX_SEAM_EDGE_MM = 2.0
FOURIER_MODES = 36
FLARE_MM = 1.0
SHOULDER_DROP_MM = 0.30
FLOOR_CLEARANCE_MM = 1.5
FAIR_PASSES = 6
FAIR_WINDOW = 4
FAIR_STEPS = 6


def presentation_loft(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    prepared_vertices: np.ndarray,
    prepared_faces: np.ndarray,
    crown_keys: np.ndarray,
) -> tuple[bytes, dict[str, Any]]:
    """Return a lofted presentation buffer, or empty bytes when the loft is not reliable."""
    raw_vertices = np.array(raw_vertices, dtype=np.float64, copy=True)
    raw_faces = np.array(raw_faces, dtype=np.int64, copy=True)
    prepared_vertices = np.array(prepared_vertices, dtype=np.float64, copy=True)
    prepared_faces = np.array(prepared_faces, dtype=np.int64, copy=True)
    if len(prepared_faces) == 0 or len(raw_faces) == 0:
        return b"", _decline("empty_mesh")

    import trimesh

    raw_vertices, raw_faces = _weld(raw_vertices, raw_faces)
    prepared_vertices, prepared_faces = _weld(prepared_vertices, prepared_faces)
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
    if float(mesh.area_faces[unclassified].sum()) > MAX_UNCLASSIFIED_AREA_MM2:
        return b"", _decline("unclassified_surface")

    gingiva = anatomy.copy()
    if len(crown_keys):
        gingiva = gingiva & ~np.isin(prepared_keys, crown_keys)
    if int(gingiva.sum()) == 0:
        return b"", _decline("no_gingiva_faces")
    wall = reached & ~floor & ~anatomy
    seam = _shared_edges(prepared_faces[anatomy], prepared_faces[wall])
    loops = _walk_loops(seam, prepared_vertices) if len(seam) else []
    if len(loops) != 1 or len(loops[0]) != len(seam):
        return b"", _decline("seam_not_closed")
    loop = loops[0]
    seam_points = prepared_vertices[np.asarray(loop, dtype=np.int64)]
    seam_step = np.linalg.norm(np.roll(seam_points, -1, axis=0) - seam_points, axis=1)
    if float(seam_step.max()) > MAX_SEAM_EDGE_MM:
        return b"", _decline("seam_edge_too_long")

    count = len(loop)
    level = seam_points @ direction
    floor_level = float(level.max() + FLOOR_CLEARANCE_MM)
    planar = seam_points - np.outer(level - floor_level, direction)
    smooth = _fourier_planar(planar, direction, FOURIER_MODES)
    outward = _outward(smooth, direction)
    horizontal = (smooth - planar) + outward * FLARE_MM
    shoulder = seam_points + direction * SHOULDER_DROP_MM + horizontal
    bottom = smooth + outward * FLARE_MM
    bottom = _on_plane(bottom, direction, floor_level)

    gingiva_faces = prepared_faces[gingiva]
    loop_index = np.asarray(loop, dtype=np.int64)
    built = _loft_faces(prepared_vertices, loop_index, shoulder, bottom)
    if built is None:
        return b"", _decline("loft_degenerate")
    vertices, wall_faces = built
    wall_faces = _face_outward(vertices, wall_faces, outward, count)
    fair = _fair_until_clear(vertices, gingiva_faces, wall_faces, shoulder, bottom, direction, floor_level, count)
    if fair is None:
        return b"", _decline("loft_self_intersection")
    vertices, wall_faces, collisions = fair
    bottom_ring = np.array(vertices[-count:], copy=True)
    ordered = np.vstack([gingiva_faces, wall_faces])
    vertices, ordered = _compact(vertices, ordered)
    metrics = _metrics(vertices, ordered)
    if metrics["nonmanifold_edges"] or metrics["degenerate_faces"] or metrics["duplicate_faces"]:
        return b"", _decline("seam_invalid")
    if _introduced_after_float32(vertices, ordered, len(gingiva_faces)) != 0:
        return b"", _decline("loft_self_intersection")

    missing = _missing_attachment(gingiva_faces, wall_faces, seam)
    if missing:
        return b"", _decline("attachment_gap")
    rim_step = np.linalg.norm(np.roll(bottom_ring, -1, axis=0) - bottom_ring, axis=1)
    rim_flat = float(np.abs((bottom_ring - bottom_ring.mean(axis=0)) @ direction).max())
    reasons = ["footprint_left_open"]
    if collisions["source"] > 0:
        reasons.append("source_gingiva_self_intersections")
    data, _, _ = _encode(vertices, ordered)
    report = {
        "method": METHOD,
        "used": True,
        "status": "REQUIRES_REVIEW",
        "reasons": reasons,
        "shell_source": "presentation_loft_base",
        "base_face_start": int(len(gingiva_faces)),
        "repaired": False,
        "floor_filled": False,
        "anatomy_invented": False,
        "presentation": metrics,
        "classification": {
            "exact_anatomy_faces": int(anatomy.sum()),
            "gingiva_faces": int(len(gingiva_faces)),
            "floor_faces_removed": int(floor.sum()),
            "floor_area_mm2": round(floor_area, 1),
            "floor_boundary_edges": int(boundary),
            "wall_faces": int(len(wall_faces)),
            "seam_vertices": int(count),
            "seam_edges": int(len(seam)),
            "seam_edge_max_mm": round(float(seam_step.max()), 3),
            "gingiva_seam_edges_missing": 0,
            "attachment_max_gap_mm": 0.0,
            "attachment_min_separation_mm": 0.0,
            "source_gingiva_self_intersections": collisions["source"],
            "gingiva_wall_self_intersections": 0,
            "wall_wall_self_intersections": 0,
            "introduced_self_intersections": 0,
            "rim_flatness_mm": round(rim_flat, 4),
            "rim_spacing_max_mm": round(float(rim_step.max()), 3),
            "flare_mm": FLARE_MM,
            "floor_left_open": True,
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
        "shell_source": "presentation_loft_declined",
        "base_face_start": 0,
        "repaired": False,
        "floor_filled": False,
        "anatomy_invented": False,
        "presentation": {},
        "classification": {},
    }


def _shared_edges(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if len(left) == 0 or len(right) == 0:
        return np.empty((0, 2), dtype=np.int64)
    both = _edge_set(left) & _edge_set(right)
    if not both:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(list(both), dtype=np.int64)


def _edge_set(faces: np.ndarray) -> set[tuple[int, int]]:
    if len(faces) == 0:
        return set()
    edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    return set(map(tuple, edges.tolist()))


def _fourier_planar(points: np.ndarray, direction: np.ndarray, modes: int) -> np.ndarray:
    horizontal_x, horizontal_z = _plane_basis(direction)
    uv = np.stack([points @ horizontal_x, points @ horizontal_z], axis=1)
    spectrum = np.fft.rfft(uv, axis=0)
    spectrum[modes + 1 :] = 0
    smooth = np.fft.irfft(spectrum, n=len(points), axis=0)
    return points + (smooth[:, 0] - uv[:, 0])[:, None] * horizontal_x + (smooth[:, 1] - uv[:, 1])[:, None] * horizontal_z


def _plane_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.array([1.0, 0.0, 0.0])
    if abs(float(direction @ axis)) > 0.9:
        axis = np.array([0.0, 0.0, 1.0])
    horizontal_x = np.cross(direction, axis)
    horizontal_x = horizontal_x / np.linalg.norm(horizontal_x)
    return horizontal_x, np.cross(horizontal_x, direction)


def _outward(points: np.ndarray, direction: np.ndarray) -> np.ndarray:
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangent = tangent - np.outer(tangent @ direction, direction)
    tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
    outward = np.cross(tangent, direction)
    outward = outward / np.maximum(np.linalg.norm(outward, axis=1), 1e-9)[:, None]
    if float(((points - points.mean(axis=0)) * outward).sum(axis=1).mean()) < 0.0:
        outward = -outward
    return outward


def _on_plane(points: np.ndarray, direction: np.ndarray, level: float) -> np.ndarray:
    return points - np.outer(points @ direction - level, direction)


def _loft_faces(
    prepared: np.ndarray,
    loop: np.ndarray,
    shoulder: np.ndarray,
    bottom: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    count = len(loop)
    offset = len(prepared)
    vertices = np.vstack([prepared, shoulder, bottom])
    first = _strip(loop, offset, count)
    second = _strip(np.arange(offset, offset + count), offset + count, count)
    faces = np.vstack([first, second])
    if _degenerate(vertices, faces):
        return None
    return vertices, faces


def _strip(top: np.ndarray, bottom_start: int, count: int) -> np.ndarray:
    slot = np.arange(count)
    nxt = np.roll(slot, -1)
    lower = bottom_start + slot
    lower_next = bottom_start + nxt
    return np.vstack(
        [
            np.stack([top, top[nxt], lower_next], axis=1),
            np.stack([top, lower_next, lower], axis=1),
        ]
    ).astype(np.int64)


def _degenerate(vertices: np.ndarray, faces: np.ndarray) -> bool:
    if np.any(faces[:, 0] == faces[:, 1]) or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 0] == faces[:, 2]):
        return True
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return bool(np.any(area < 1e-12))


def _face_outward(vertices: np.ndarray, faces: np.ndarray, outward: np.ndarray, count: int) -> np.ndarray:
    """Turn the wall so its normals point away from the arch. The sample is one face per seam slot."""
    sample = faces[:count]
    triangles = vertices[sample]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if float((normals * outward).sum()) < 0.0:
        return faces[:, ::-1].copy()
    return faces


def _fair_until_clear(
    vertices: np.ndarray,
    gingiva_faces: np.ndarray,
    wall_faces: np.ndarray,
    shoulder: np.ndarray,
    bottom: np.ndarray,
    direction: np.ndarray,
    floor_level: float,
    count: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]] | None:
    offset = len(vertices) - 2 * count
    for _ in range(FAIR_PASSES):
        vertices[offset : offset + count] = shoulder
        vertices[offset + count :] = bottom
        collisions = _collisions(vertices, np.vstack([gingiva_faces, wall_faces]), len(gingiva_faces), count)
        if collisions is None:
            return None
        if collisions["gingiva_wall"] == 0 and collisions["wall_wall"] == 0:
            return vertices, wall_faces, collisions
        if not collisions["slots"]:
            return None
        mask = np.zeros(count, dtype=bool)
        for slot in collisions["slots"]:
            for delta in range(-FAIR_WINDOW, FAIR_WINDOW + 1):
                mask[(slot + delta) % count] = True
        for _step in range(FAIR_STEPS):
            shoulder = _smooth_masked(shoulder, mask)
            bottom = _on_plane(_smooth_masked(bottom, mask), direction, floor_level)
    return None


def _smooth_masked(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    average = 0.5 * (np.roll(points, 1, axis=0) + np.roll(points, -1, axis=0))
    updated = points.copy()
    updated[mask] = 0.5 * points[mask] + 0.5 * average[mask]
    return updated


def _collisions(
    vertices: np.ndarray,
    faces: np.ndarray,
    gingiva_count: int,
    seam_count: int,
) -> dict[str, Any] | None:
    try:
        import meshlib.mrmeshpy as mr
        from engines.geometry.meshlib_prepared_arch import _numpy_to_mesh
    except Exception:
        return None
    mesh = _numpy_to_mesh(mr, vertices, faces)
    found = mr.findSelfCollidingTriangles(mr.MeshPart(mesh), touchIsIntersection=False)
    source = gingiva_wall = wall_wall = 0
    slots: set[int] = set()
    for index in range(int(found.size())):
        pair = found[index]
        left, right = int(pair.aFace), int(pair.bFace)
        left_gingiva, right_gingiva = left < gingiva_count, right < gingiva_count
        if left_gingiva and right_gingiva:
            source += 1
            continue
        if left_gingiva or right_gingiva:
            gingiva_wall += 1
        else:
            wall_wall += 1
        for face in (left, right):
            if face >= gingiva_count:
                slots.add((face - gingiva_count) % seam_count)
    return {"source": source, "gingiva_wall": gingiva_wall, "wall_wall": wall_wall, "slots": slots}


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape).astype(np.int64)


def _introduced_after_float32(vertices: np.ndarray, faces: np.ndarray, gingiva_count: int) -> int:
    rounded = np.ascontiguousarray(vertices.astype(np.float32)).astype(np.float64)
    welded, index = _weld(rounded, faces)
    welded_metrics = _metrics(welded, index)
    if welded_metrics["nonmanifold_edges"] or welded_metrics["degenerate_faces"] or welded_metrics["duplicate_faces"]:
        return 1
    collisions = _collisions(welded, index, gingiva_count, max(len(index) - gingiva_count, 1))
    if collisions is None:
        return 1
    return int(collisions["gingiva_wall"] + collisions["wall_wall"])


def _missing_attachment(gingiva_faces: np.ndarray, wall_faces: np.ndarray, seam: np.ndarray) -> int:
    """Gingiva edges that also lie on the arch seam must be edges of the new wall."""
    attached = _edge_set(gingiva_faces) & {tuple(int(v) for v in edge) for edge in seam.tolist()}
    if not attached:
        return 1
    wall_edges = _edge_set(wall_faces)
    return sum(1 for edge in attached if edge not in wall_edges)
