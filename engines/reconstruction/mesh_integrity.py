"""Deterministic topology and serialized-mesh checks for derived scan bases."""

from __future__ import annotations

import struct
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def audit_mesh(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int | bool]:
    """Count observable defects without changing or repairing any geometry."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected indexed triangular geometry.")
    if not len(v) or not len(f) or not np.isfinite(v).all():
        raise ValueError("Cannot audit empty or non-finite geometry.")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("Faces contain out-of-range vertex indices.")
    edge = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    sorted_edge = np.sort(edge, axis=1)
    face_id = np.tile(np.arange(len(f), dtype=np.int64), 3)
    unique, inverse, counts = np.unique(
        sorted_edge, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    pairs = np.flatnonzero(counts == 2)
    first = order[offsets[pairs]]
    second = order[offsets[pairs] + 1]
    # Both incident triangles traversing a shared edge in the same direction
    # is a winding conflict. Compare the actual directed vertex pair.
    inconsistent = np.all(edge[first] == edge[second], axis=1)
    connected_face_a = face_id[first]
    connected_face_b = face_id[second]
    graph = coo_matrix(
        (
            np.ones(len(pairs) * 2, dtype=np.uint8),
            (
                np.r_[connected_face_a, connected_face_b],
                np.r_[connected_face_b, connected_face_a],
            ),
        ),
        shape=(len(f), len(f)),
    ).tocsr()
    components = int(connected_components(graph, directed=False, return_labels=False))
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    diagonal = float(np.linalg.norm(np.ptp(v, axis=0)))
    area_tolerance = max(diagonal * diagonal * 1e-14, np.finfo(np.float64).tiny)
    degenerate = int((np.linalg.norm(cross, axis=1) <= area_tolerance).sum())

    # A vertex is manifold when its incident triangle-link is one path (boundary) or
    # one cycle (interior). Give each endpoint of each mesh edge a separate graph
    # node, then connect endpoint nodes contributed by each face's vertex-link edge.
    edge_ids = inverse.reshape(3, len(f)).T

    def endpoint_node(edge_id: np.ndarray, center: np.ndarray) -> np.ndarray:
        return 2 * edge_id + (unique[edge_id, 1] == center).astype(np.int64)

    e01, e12, e20 = edge_ids.T
    link_centers = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    link_a = np.concatenate(
        (
            endpoint_node(e01, f[:, 0]),
            endpoint_node(e01, f[:, 1]),
            endpoint_node(e12, f[:, 2]),
        )
    )
    link_b = np.concatenate(
        (
            endpoint_node(e20, f[:, 0]),
            endpoint_node(e12, f[:, 1]),
            endpoint_node(e20, f[:, 2]),
        )
    )
    link_graph = coo_matrix(
        (
            np.ones(len(link_a) * 2, dtype=np.uint8),
            (np.r_[link_a, link_b], np.r_[link_b, link_a]),
        ),
        shape=(2 * len(unique), 2 * len(unique)),
    ).tocsr()
    _, link_labels = connected_components(link_graph, directed=False, return_labels=True)
    vertex_link_components = np.unique(
        np.column_stack((link_centers, link_labels[link_a])), axis=0
    )
    link_component_counts = np.bincount(vertex_link_components[:, 0], minlength=len(v))
    boundary_ends = np.bincount(
        unique[counts == 1].reshape(-1), minlength=len(v)
    )
    nonmanifold_edge_ends = np.bincount(
        unique[counts > 2].reshape(-1), minlength=len(v)
    )
    nonmanifold_vertices = int(
        (
            (link_component_counts > 1)
            | ~np.isin(boundary_ends, (0, 2))
            | (nonmanifold_edge_ends > 0)
        ).sum()
    )

    duplicate_vertex_count = len(v) - len(np.unique(v, axis=0))
    duplicate_face_count = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    return {
        "vertex_count": len(v),
        "face_count": len(f),
        "edge_count": len(unique),
        "open_edge_count": int((counts == 1).sum()),
        "nonmanifold_edge_count": int((counts > 2).sum()),
        "inconsistent_winding_edge_count": int(inconsistent.sum()),
        "degenerate_face_count": degenerate,
        "duplicate_vertex_count": int(duplicate_vertex_count),
        "duplicate_face_count": int(duplicate_face_count),
        "nonmanifold_vertex_count": int(nonmanifold_vertices),
        "connected_component_count": components,
        "watertight_topology": bool(
            np.all(counts == 2)
            and degenerate == 0
            and duplicate_face_count == 0
            and nonmanifold_vertices == 0
            and not inconsistent.any()
        ),
    }


def binary_stl_roundtrip_exact(payload: bytes, corners: np.ndarray) -> bool:
    """Verify the exported STL contains every ordered float32 triangle unchanged."""
    source = np.asarray(corners, dtype="<f4")
    if source.ndim != 3 or source.shape[1:] != (3, 3):
        return False
    if len(payload) < 84 or len(payload) != 84 + 50 * len(source):
        return False
    if struct.unpack_from("<I", payload, 80)[0] != len(source):
        return False
    records = np.frombuffer(
        payload,
        dtype=np.dtype(
            [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
        ),
        count=len(source),
        offset=84,
    )
    return bool(np.array_equal(records["vertices"], source))


def _triangulate_simple_loop(
    points_2d: np.ndarray, vertex_ids: list[int]
) -> list[tuple[int, int, int]] | None:
    """Deterministic ear clipping; returned triangles oppose the loop's edge winding."""
    points = np.asarray(points_2d, dtype=np.float64)
    count = len(points)
    if count < 3 or len(vertex_ids) != count:
        return None
    signed_area = float(
        np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1))
        * 0.5
    )
    if abs(signed_area) <= 1e-12:
        return None
    orientation = 1.0 if signed_area > 0.0 else -1.0
    epsilon = max(float(np.ptp(points, axis=0).max()) ** 2 * 1e-12, 1e-14)

    def cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> bool:
        return bool(
            min(a[0], b[0]) - epsilon <= p[0] <= max(a[0], b[0]) + epsilon
            and min(a[1], b[1]) - epsilon <= p[1] <= max(a[1], b[1]) + epsilon
        )

    def segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
        ab_c, ab_d = cross(a, b, c), cross(a, b, d)
        cd_a, cd_b = cross(c, d, a), cross(c, d, b)
        if (
            ((ab_c > epsilon and ab_d < -epsilon) or (ab_c < -epsilon and ab_d > epsilon))
            and ((cd_a > epsilon and cd_b < -epsilon) or (cd_a < -epsilon and cd_b > epsilon))
        ):
            return True
        return bool(
            (abs(ab_c) <= epsilon and on_segment(a, b, c))
            or (abs(ab_d) <= epsilon and on_segment(a, b, d))
            or (abs(cd_a) <= epsilon and on_segment(c, d, a))
            or (abs(cd_b) <= epsilon and on_segment(c, d, b))
        )

    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i or j == (i + 1) % count or (j + 1) % count == i:
                continue
            if segments_intersect(a, b, points[j], points[(j + 1) % count]):
                return None

    def inside_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        values = (cross(a, b, p), cross(b, c, p), cross(c, a, p))
        return bool(
            all(value >= -epsilon for value in values)
            or all(value <= epsilon for value in values)
        )

    remaining = list(range(count))
    triangles: list[tuple[int, int, int]] = []
    while len(remaining) > 3:
        ear = None
        for position, current in enumerate(remaining):
            previous = remaining[position - 1]
            following = remaining[(position + 1) % len(remaining)]
            if orientation * cross(points[previous], points[current], points[following]) <= epsilon:
                continue
            if any(
                candidate not in (previous, current, following)
                and inside_triangle(
                    points[candidate], points[previous], points[current], points[following]
                )
                for candidate in remaining
            ):
                continue
            ear = (previous, current, following)
            break
        if ear is None:
            return None
        previous, current, following = ear
        triangles.append((vertex_ids[previous], vertex_ids[following], vertex_ids[current]))
        remaining.remove(current)
    a, b, c = remaining
    triangles.append((vertex_ids[a], vertex_ids[c], vertex_ids[b]))
    return triangles


def close_tiny_supported_boundaries(
    vertices: np.ndarray,
    faces: np.ndarray,
    tooth_meshes: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Cap only tiny, planar, convex derived-base openings far from tooth surfaces.

    The size gate is scale-relative to the scan bounding box. Planarity and
    tooth clearance use the local boundary edge scale. Source vertices and
    original tooth meshes are never moved. A candidate that lacks exact
    triangle-surface clearance evidence stays open and is reported.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    report: dict[str, object] = {
        "candidate_loop_count": 0,
        "filled_loop_count": 0,
        "generated_face_count": 0,
        "rejected_loop_reasons": [],
        "scan_geometry_modified": False,
        "tooth_geometry_modified": False,
        "method": "relative_area_simple_planar_ear_clip_exact_tooth_surface_clearance/v2",
    }
    if not tooth_meshes:
        report["rejected_loop_reasons"] = ["tooth_surface_clearance_unavailable"]
        return v.copy(), f.copy(), report
    edge_rows = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    edge_keys = np.sort(edge_rows, axis=1)
    unique, inverse, counts = np.unique(
        edge_keys, axis=0, return_inverse=True, return_counts=True
    )
    open_rows = np.flatnonzero(counts[inverse] == 1)
    directed_open = edge_rows[open_rows]
    if not len(directed_open):
        return v.copy(), f.copy(), report
    outgoing: dict[int, list[int]] = defaultdict(list)
    incoming: dict[int, list[int]] = defaultdict(list)
    for a, b in directed_open:
        outgoing[int(a)].append(int(b))
        incoming[int(b)].append(int(a))
    if any(len(outgoing[k]) != 1 or len(incoming[k]) != 1 for k in set(outgoing) | set(incoming)):
        report["rejected_loop_reasons"] = ["boundary_branches_or_open_ends"]
        return v.copy(), f.copy(), report

    remaining = {(int(a), int(b)) for a, b in directed_open}
    loops: list[list[int]] = []
    while remaining:
        start = min(a for a, _ in remaining)
        loop = [start]
        current = start
        closed = False
        for _ in range(len(directed_open)):
            following = outgoing[current][0]
            edge = (current, following)
            if edge not in remaining:
                break
            remaining.remove(edge)
            if following == start:
                closed = True
                break
            if following in loop:
                break
            loop.append(following)
            current = following
        if not closed or len(loop) < 3:
            report["rejected_loop_reasons"] = ["boundary_loop_invalid"]
            return v.copy(), f.copy(), report
        loops.append(loop)

    report["candidate_loop_count"] = len(loops)
    diagonal = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    area_limit = diagonal * diagonal * 5e-5
    boundary_faces: list[np.ndarray] = []
    reasons: list[str] = []
    try:
        import trimesh

        tooth_surfaces = [
            trimesh.Trimesh(
                vertices=np.asarray(tv, dtype=np.float64),
                faces=np.asarray(tf, dtype=np.int64),
                process=False,
            )
            for tv, tf in tooth_meshes
        ]
    except Exception:  # noqa: BLE001 - exact clearance is required to cap
        report["rejected_loop_reasons"] = ["tooth_surface_clearance_unavailable"]
        return v.copy(), f.copy(), report

    for loop in loops:
        points = v[np.asarray(loop, dtype=np.int64)]
        edge_lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        scale = float(np.median(edge_lengths))
        center = points.mean(axis=0)
        _, _, basis = np.linalg.svd(points - center, full_matrices=False)
        residual = np.abs((points - center) @ basis[-1])
        planar = (points - center) @ basis[:2].T
        twice_area = float(
            np.sum(
                planar[:, 0] * np.roll(planar[:, 1], -1)
                - planar[:, 1] * np.roll(planar[:, 0], -1)
            )
        )
        area = abs(twice_area) * 0.5
        if len(points) > 8 or area > area_limit or area <= 1e-12:
            reasons.append("opening_exceeds_relative_area_gate")
            continue
        if float(residual.max()) > max(scale * 0.02, 1e-6):
            reasons.append("opening_not_planar")
            continue
        triangles = _triangulate_simple_loop(planar, loop)
        if triangles is None:
            reasons.append("opening_not_simple_or_triangulable")
            continue
        try:
            min_clearance = min(
                float(trimesh.proximity.closest_point(surface, points)[1].min())
                for surface in tooth_surfaces
            )
        except Exception:  # noqa: BLE001 - do not guess from nearest vertices
            reasons.append("tooth_surface_clearance_unavailable")
            continue
        if min_clearance < scale * 5:
            reasons.append("opening_too_close_to_tooth_surface")
            continue
        boundary_faces.extend(triangles)
        report.setdefault("loop_metrics", []).append(
            {
                "boundary_vertex_count": len(loop),
                "perimeter_scan_units": float(edge_lengths.sum()),
                "area_scan_units_squared": area,
                "max_planarity_error_scan_units": float(residual.max()),
                "min_tooth_surface_clearance_scan_units": min_clearance,
            }
        )
    if boundary_faces:
        centers = np.asarray(
            report.get("generated_center_vertices", []), dtype=np.float64
        ).reshape(-1, 3)
        out_v = np.vstack((v, centers)) if len(centers) else v.copy()
        out_f = np.vstack((f, np.asarray(boundary_faces, dtype=np.int64)))
        report["filled_loop_count"] = len(report.get("loop_metrics", []))
        report["generated_face_count"] = len(boundary_faces)
        report["generated_face_ids"] = list(range(len(f), len(out_f)))
        report["generated_face_source_ids"] = [-1] * len(boundary_faces)
    else:
        out_v, out_f = v.copy(), f.copy()
        report["generated_face_ids"] = []
        report["generated_face_source_ids"] = []
    report["rejected_loop_reasons"] = sorted(set(reasons))
    return out_v, out_f, report
