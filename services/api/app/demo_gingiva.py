"""Derived gingiva presentation for the isolated demo.

The source scan is read and never written. Crown triangles stay in the tooth meshes.
This module classifies openings, caps only small planar pinholes, and attaches a
separate base wall to the scan's outer trim loop. It does not fill crown sockets,
interproximal spaces, or large missing regions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.screen3_context import _encode, _triangle_keys

METHOD = "demo_presentation_shell/1"
SMALL_HOLE_PERIMETER_MM = 8.0
SMALL_HOLE_FLATNESS_MM = 0.4
FRAGMENT_AREA_MM2 = 2.0
BASE_HEIGHT_MM = 2.5
MIN_TRIM_PERIMETER_MM = 20.0


def _weld(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64)[faces].astype("<f4")).reshape(-1, 3)
    unique, inverse = np.unique(corners.view("V12").reshape(-1), return_inverse=True)
    positions = np.ascontiguousarray(unique).view("<f4").reshape(-1, 3).astype(np.float64)
    index = inverse.astype(np.int64).reshape(-1, 3)
    return positions, index


def _edge_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def _walk_loops(boundary: np.ndarray, positions: np.ndarray | None = None) -> list[list[int]]:
    adjacency: dict[int, list[int]] = {}
    unused: set[tuple[int, int]] = set()
    for a_raw, b_raw in boundary:
        a, b = int(a_raw), int(b_raw)
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
        unused.add((a, b) if a < b else (b, a))
    loops: list[list[int]] = []
    while unused:
        a, b = min(unused)
        unused.remove((a, b))
        loop = [a]
        prev, cur = a, b
        closed = False
        guard = 0
        while guard <= len(boundary) + 2:
            guard += 1
            loop.append(cur)
            if cur == a:
                closed = True
                break
            candidates: list[tuple[float, int, tuple[int, int]]] = []
            incoming = None
            if positions is not None:
                incoming = positions[cur] - positions[prev]
                scale = float(np.linalg.norm(incoming))
                incoming = incoming / scale if scale > 1e-9 else None
            for candidate in adjacency[cur]:
                edge = (cur, candidate) if cur < candidate else (candidate, cur)
                if candidate == prev or edge not in unused:
                    continue
                score = 0.0
                if incoming is not None:
                    outgoing = positions[candidate] - positions[cur]
                    scale = float(np.linalg.norm(outgoing))
                    if scale > 1e-9:
                        score = float(np.dot(incoming, outgoing / scale))
                candidates.append((score, candidate, edge))
            if not candidates:
                break
            candidates.sort(reverse=True)
            _, nxt, edge = candidates[0]
            unused.remove(edge)
            prev, cur = cur, nxt
        if closed and len(loop) >= 4:
            loops.append(loop[:-1])
    return loops


def _bridge_gaps(
    edges: list[np.ndarray], positions: np.ndarray, *, max_gap: float = SMALL_HOLE_PERIMETER_MM
) -> tuple[list[np.ndarray], list[float]]:
    """Join boundary endpoints that already sit within `max_gap`. Does not span anatomy."""
    degree: dict[int, int] = {}
    for edge in edges:
        a, b = int(edge[0]), int(edge[1])
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    ends = [vertex for vertex, count in degree.items() if count == 1]
    used: set[int] = set()
    distances: list[float] = []
    extra: list[np.ndarray] = []
    for index, vertex in enumerate(ends):
        if vertex in used:
            continue
        best = None
        best_distance = max_gap
        for other in ends[index + 1 :]:
            if other in used:
                continue
            distance = float(np.linalg.norm(positions[vertex] - positions[other]))
            if distance <= best_distance:
                best = other
                best_distance = distance
        if best is None:
            continue
        used.add(vertex)
        used.add(best)
        extra.append(np.asarray([vertex, best], dtype=np.int64))
        distances.append(best_distance)
    return edges + extra, distances


def _perimeter(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def _flatness(points: np.ndarray) -> float:
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    return float(np.max(np.abs((points - center) @ normal)))


def _components(faces: np.ndarray) -> np.ndarray:
    import trimesh

    mesh = trimesh.Trimesh(vertices=np.zeros((int(faces.max()) + 1, 3)), faces=faces, process=False)
    return trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))


def _orient(loop: list[int], positions: np.ndarray, direction: np.ndarray) -> list[int]:
    points = positions[np.asarray(loop, dtype=np.int64)]
    center = points.mean(axis=0)
    area = np.cross(points - center, np.roll(points, -1, axis=0) - center).sum(axis=0)
    if float(np.dot(area, direction)) < 0:
        return list(reversed(loop))
    return loop


def _metrics(positions: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    unique, counts = _edge_table(faces) if len(faces) else (np.empty((0, 2)), np.empty(0))
    boundary = unique[counts == 1] if len(counts) else np.empty((0, 2), dtype=np.int64)
    loops = _walk_loops(boundary) if len(boundary) else []
    degenerate = 0
    if len(faces):
        degenerate = int(((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])).sum())
    packed = np.sort(faces, axis=1) if len(faces) else faces
    duplicate = int((np.unique(packed, axis=0, return_counts=True)[1] > 1).sum()) if len(faces) else 0
    return {
        "vertex_count": int(len(positions)),
        "face_count": int(len(faces)),
        "boundary_edges": int(len(boundary)),
        "boundary_loops": int(len(loops)),
        "nonmanifold_edges": int((counts > 2).sum()) if len(counts) else 0,
        "degenerate_faces": degenerate,
        "duplicate_faces": duplicate,
        "watertight": bool(len(faces) > 0 and len(boundary) == 0 and (len(counts) == 0 or int((counts > 2).sum()) == 0)),
    }


def build_presentation_shell(
    vertices: np.ndarray,
    faces: np.ndarray,
    crown_keys: np.ndarray,
) -> tuple[bytes, dict[str, Any]]:
    """Return presentation bytes and a quality report. `vertices` and `faces` are not mutated."""
    source_vertices = np.array(vertices, dtype=np.float64, copy=True)
    source_faces = np.array(faces, dtype=np.int64, copy=True)
    positions, welded = _weld(source_vertices, source_faces)
    source_metrics = _metrics(positions, welded)
    keys = _triangle_keys(positions, welded)
    removed = np.isin(keys, crown_keys) if len(crown_keys) else np.zeros(len(welded), dtype=bool)
    kept_faces = welded[~removed]
    removed_faces = welded[removed]
    reasons: list[str] = []
    if len(kept_faces) == 0:
        report = _report("FAIL", ["no_gingiva_faces"], source_metrics, {}, 0, {})
        return b"", report

    labels = _components(kept_faces)
    import trimesh

    preview = trimesh.Trimesh(vertices=positions, faces=kept_faces, process=False)
    areas = np.bincount(labels, weights=preview.area_faces)
    keep_component = areas >= FRAGMENT_AREA_MM2
    if not keep_component.any():
        keep_component[int(np.argmax(areas))] = True
    fragments = int((~keep_component).sum())
    kept_faces = kept_faces[keep_component[labels]]
    if int(keep_component.sum()) > 1:
        reasons.append("multiple_anatomical_components")

    full_edges, full_counts = _edge_table(welded)
    removed_edges = set(map(tuple, _edge_table(removed_faces)[0])) if len(removed_faces) else set()
    full_boundary = {tuple(edge) for edge, count in zip(full_edges, full_counts, strict=True) if count == 1}
    kept_edges, kept_counts = _edge_table(kept_faces)
    boundary = kept_edges[kept_counts == 1]
    socket_list = [edge for edge in boundary if tuple(edge) in removed_edges]
    source_list = [edge for edge in boundary if tuple(edge) not in removed_edges and tuple(edge) in full_boundary]
    source_list, gap_lengths = _bridge_gaps(source_list, positions)
    if any(length > SMALL_HOLE_FLATNESS_MM for length in gap_lengths):
        reasons.append("trim_gap_bridged")
    other_list = [
        edge
        for edge in boundary
        if tuple(edge) not in removed_edges and tuple(edge) not in full_boundary
    ]

    def describe(kind: str, edges: list[np.ndarray]) -> list[dict[str, Any]]:
        found = []
        if not edges:
            return found
        for loop in _walk_loops(np.asarray(edges, dtype=np.int64), positions):
            points = positions[np.asarray(loop, dtype=np.int64)]
            found.append(
                {
                    "kind": kind,
                    "loop": loop,
                    "perimeter_mm": _perimeter(points),
                    "flatness_mm": _flatness(points),
                }
            )
        return found

    classified = (
        describe("crown_socket", socket_list)
        + describe("source_opening", source_list)
        + describe("processing_opening", other_list)
    )

    caps: list[np.ndarray] = []
    capped = 0
    left_small = 0
    large_left = 0
    max_flatness = 0.0
    trim: dict[str, Any] | None = None
    source_openings = [item for item in classified if item["kind"] == "source_opening"]
    source_openings.sort(key=lambda item: item["perimeter_mm"], reverse=True)
    if source_openings and source_openings[0]["perimeter_mm"] >= MIN_TRIM_PERIMETER_MM:
        trim = source_openings[0]
        openings = source_openings[1:]
    else:
        openings = source_openings
        reasons.append("trim_boundary_not_found")
    openings = openings + [item for item in classified if item["kind"] == "processing_opening"]
    for opening in openings:
        max_flatness = max(max_flatness, opening["flatness_mm"])
        if opening["perimeter_mm"] <= SMALL_HOLE_PERIMETER_MM and opening["flatness_mm"] <= SMALL_HOLE_FLATNESS_MM:
            loop = opening["loop"]
            center = positions[np.asarray(loop, dtype=np.int64)].mean(axis=0)
            center_index = len(positions)
            positions = np.vstack([positions, center])
            caps.append(np.asarray([[loop[i], loop[(i + 1) % len(loop)], center_index] for i in range(len(loop))], dtype=np.int64))
            capped += 1
        elif opening["perimeter_mm"] <= SMALL_HOLE_PERIMETER_MM:
            left_small += 1
            reasons.append("small_hole_not_planar")
        else:
            large_left += 1
            reasons.append("large_missing_region")

    base_faces = np.empty((0, 3), dtype=np.int64)
    base_attached = False
    boundary_smooth_mm = 0.0
    if trim is not None:
        loop_ids = np.asarray(trim["loop"], dtype=np.int64)
        crown_center = (
            positions[np.unique(removed_faces)].mean(axis=0)
            if len(removed_faces)
            else positions[np.unique(kept_faces)].mean(axis=0)
        )
        loop_points = positions[loop_ids]
        _, _, vh = np.linalg.svd(loop_points - loop_points.mean(axis=0), full_matrices=False)
        direction = vh[-1]
        # Extrude away from the crowns so the plate sits behind the scan, not across the palate.
        if float(np.dot(crown_center - loop_points.mean(axis=0), direction)) > 0:
            direction = -direction
        loop = _orient(list(loop_ids), positions, direction)
        # The wall follows the scan trim. A smoothed or resampled rim cuts across the
        # horseshoe and was rejected. The scan vertices are not moved.
        bottom = positions[np.asarray(loop, dtype=np.int64)] + direction * BASE_HEIGHT_MM
        count = len(loop)
        offset = len(positions)
        center_index = offset + count
        positions = np.vstack([positions, bottom, bottom.mean(axis=0)])
        wall: list[list[int]] = []
        for index, vertex in enumerate(loop):
            nxt = loop[(index + 1) % count]
            wall.append([vertex, nxt, offset + (index + 1) % count])
            wall.append([vertex, offset + (index + 1) % count, offset + index])
        fan = [[center_index, offset + (index + 1) % count, offset + index] for index in range(count)]
        fan_faces = np.asarray(fan, dtype=np.int64)
        # Keep the plate only where the scan already backs it. A plate across an open
        # palate or floor would invent the missing surface.
        anatomical = trimesh.Trimesh(vertices=positions, faces=kept_faces, process=False)
        centers = positions[fan_faces].mean(axis=1)
        _closest, distance, _face = trimesh.proximity.closest_point(anatomical, centers)
        unsupported = float(np.mean(distance > BASE_HEIGHT_MM + 1.0))
        base_faces = np.asarray(wall, dtype=np.int64)
        if unsupported <= 0.15:
            base_faces = np.vstack([base_faces, fan_faces])
        else:
            reasons.append("footprint_cap_withheld")
        base_attached = True

    parts = [kept_faces, *caps]
    anatomical_count = int(sum(len(part) for part in parts))
    if len(base_faces):
        parts.append(base_faces)
    presentation = np.vstack(parts)
    finite = bool(np.isfinite(positions).all())
    presentation_metrics = _metrics(positions, presentation)
    if not finite or presentation_metrics["degenerate_faces"] or presentation_metrics["nonmanifold_edges"]:
        reasons.append("base_seam_invalid")
        presentation = np.vstack([kept_faces, *caps]) if caps or len(kept_faces) else kept_faces
        anatomical_count = int(len(presentation))
        base_attached = False
        presentation_metrics = _metrics(positions, presentation)
    if large_left or left_small or "trim_boundary_not_found" in reasons or "base_seam_invalid" in reasons:
        status = "FAIL" if "base_seam_invalid" in reasons or not finite else "REQUIRES_REVIEW"
    elif reasons:
        status = "REQUIRES_REVIEW"
    else:
        status = "PASS"
    data, _, _ = _encode(positions, presentation)
    report = _report(
        status,
        reasons,
        source_metrics,
        presentation_metrics,
        anatomical_count,
        {
            "crown_sockets": int(sum(item["kind"] == "crown_socket" for item in classified)),
            "trim_boundary": int(trim is not None and base_attached),
            "small_holes_capped": capped,
            "small_holes_left": left_small,
            "large_openings_left": large_left,
            "fragments_excluded": fragments,
            "boundary_gaps_bridged": len(gap_lengths),
            "boundary_gap_mm": [round(length, 3) for length in gap_lengths],
            "max_capped_flatness_mm": max_flatness if capped else 0.0,
            "base_height_mm": BASE_HEIGHT_MM if base_attached else 0.0,
            "base_attached": base_attached,
            "boundary_smooth_mm": round(boundary_smooth_mm, 3),
            "source_modified": False,
            "anatomy_invented": False,
            "crowns_modified": False,
        },
    )
    report["source_unchanged"] = bool(np.array_equal(vertices, source_vertices) and np.array_equal(faces, source_faces))
    return data, report


def _report(
    status: str,
    reasons: list[str],
    source: dict[str, Any],
    presentation: dict[str, Any],
    base_face_start: int,
    classification: dict[str, Any],
) -> dict[str, Any]:
    return {
        "method": METHOD,
        "status": status,
        "reasons": sorted(set(reasons)),
        "source": source,
        "presentation": presentation,
        "base_face_start": int(base_face_start),
        "classification": classification,
        "watertight_required_for_anatomical_scan": False,
        "repaired": False,
    }


def measured_contacts(crowns: list[Any], *, separation_mm: float = 1.0) -> list[dict[str, Any]]:
    """Tooth pairs whose sampled surfaces come within `separation_mm`. Not an IPR amount."""
    from scipy.spatial.distance import cdist

    samples: list[np.ndarray] = []
    refs: list[str] = []
    for crown in crowns:
        points = np.asarray(crown.vertices, dtype=np.float64)
        if len(points) == 0:
            continue
        step = max(1, len(points) // 400)
        samples.append(points[::step])
        refs.append(str(crown.tooth_ref))
    found: list[dict[str, Any]] = []
    for left in range(len(samples)):
        for right in range(left + 1, len(samples)):
            if refs[left].split(":", 1)[0] != refs[right].split(":", 1)[0]:
                continue
            distance = float(cdist(samples[left], samples[right]).min())
            if distance <= separation_mm:
                found.append({"a": refs[left], "b": refs[right], "separation_mm": round(distance, 4)})
    found.sort(key=lambda item: (item["separation_mm"], item["a"], item["b"]))
    return found
