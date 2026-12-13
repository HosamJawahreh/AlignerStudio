"""S16 arch-constrained gingival sheet.

Teeth stay exact patient crown meshes. The gingiva is a newly generated
arch-frame surface: cervical margins and interproximal papilla curves are the
inner rails, and a smoothed measured-tissue band supplies the outer roll.
This is not a local height fit of the original scan triangles.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from engines.reconstruction.s14_models import S14ArchInput, S14SurfaceInput, S14ToothInput

METHOD = "s16_arch_constrained_gingival_sheet"
METHOD_VERSION = "1.0.0"

_SPACING_MM = 0.55
_BAND_WIDTH_MM = 4.5
_APICAL_DROP_MM = 3.5
_LABIAL_ROLL_MM = 0.85
_ACROSS = 8
_PAPILLA_LIFT_MM = 1.05
_PAPILLA_GAP_MM = 4.8
_CONNECTOR_GAP_MM = 28.0
_HOLDOUT_STRIDE = 5


class S16ReconstructionError(ValueError):
    """Raised when an arch cannot be reconstructed from its source evidence."""


@dataclass(frozen=True)
class S16Surface:
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray
    face_domain: np.ndarray
    report: dict[str, Any]


@dataclass(frozen=True)
class S16Tooth:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    fdi_candidate: int | None
    identity_state: str
    surface: S16Surface
    cervical_loop: np.ndarray
    cervical_closed: bool


@dataclass(frozen=True)
class S16Arch:
    arch: str
    teeth: tuple[S16Tooth, ...]
    gingiva: S16Surface
    papilla_curves: tuple[np.ndarray, ...]
    report: dict[str, Any]


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        raise S16ReconstructionError("degenerate direction")
    return vector / length


def _boundary_polylines(edges: np.ndarray) -> list[np.ndarray]:
    if len(edges) == 0:
        return []
    adjacency: dict[int, list[int]] = defaultdict(list)
    for start, end in np.asarray(edges, dtype=np.int64):
        adjacency[int(start)].append(int(end))
        adjacency[int(end)].append(int(start))

    def edge_key(left: int, right: int) -> tuple[int, int]:
        return (left, right) if left < right else (right, left)

    used: set[tuple[int, int]] = set()
    polylines: list[np.ndarray] = []

    def walk(start: int, nxt: int) -> list[int]:
        chain = [start, nxt]
        used.add(edge_key(start, nxt))
        previous, current = start, nxt
        while True:
            candidates = [
                node
                for node in adjacency[current]
                if node != previous and edge_key(current, node) not in used
            ]
            if not candidates:
                break
            chosen = candidates[0]
            used.add(edge_key(current, chosen))
            chain.append(chosen)
            previous, current = current, chosen
            if current == start:
                break
        return chain

    for start, neighbors in list(adjacency.items()):
        for nxt in neighbors:
            if edge_key(start, nxt) in used:
                continue
            forward = walk(start, nxt)
            if forward[0] == forward[-1]:
                polylines.append(np.asarray(forward, dtype=np.int64))
                continue
            opposite = [node for node in adjacency[start] if edge_key(start, node) not in used]
            if opposite:
                backward = walk(start, opposite[0])
                chain = list(reversed(backward)) + forward[1:]
            else:
                chain = forward
            polylines.append(np.asarray(chain, dtype=np.int64))
    polylines.sort(key=len, reverse=True)
    return polylines


def _arch_frame(teeth: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    centroids = np.vstack([tooth["centroid"] for tooth in teeth])
    center = centroids.mean(axis=0)
    _, _, axes = np.linalg.svd(centroids - center, full_matrices=False)
    if axes.shape[0] < 3:
        tangent = _unit(axes[0])
        fallback = np.asarray((0.0, 0.0, 1.0))
        if abs(float(np.dot(tangent, fallback))) > 0.9:
            fallback = np.asarray((0.0, 1.0, 0.0))
        occlusal = _unit(np.cross(tangent, fallback))
        axes = np.vstack((tangent, _unit(np.cross(occlusal, tangent)), occlusal))
    occlusal = axes[2].copy()
    crown_dirs = []
    for tooth in teeth:
        if len(tooth["cervical"]):
            crown_dirs.append(tooth["centroid"] - tooth["cervical"].mean(axis=0))
    if crown_dirs and float(np.dot(occlusal, np.mean(crown_dirs, axis=0))) < 0.0:
        occlusal = -occlusal
    tangent = axes[0]
    tangent = tangent - occlusal * float(np.dot(tangent, occlusal))
    tangent = _unit(tangent)
    across = _unit(np.cross(occlusal, tangent))
    plane_center = center - occlusal * float(np.dot(center, occlusal))
    return {
        "center": center,
        "plane_center": plane_center,
        "occlusal": occlusal,
        "tangent": tangent,
        "across": across,
        "apical": -occlusal,
    }


def _plane_xy(points: np.ndarray, frame: dict[str, np.ndarray]) -> np.ndarray:
    delta = points - frame["plane_center"]
    return np.column_stack((delta @ frame["tangent"], delta @ frame["across"]))


def _angles(points: np.ndarray, frame: dict[str, np.ndarray]) -> np.ndarray:
    xy = _plane_xy(points, frame)
    origin = _plane_xy(frame["center"][None, :], frame)[0]
    rel = xy - origin
    return np.arctan2(rel[:, 1], rel[:, 0])


def _prepare_tooth(tooth: S14ToothInput, frame: dict[str, np.ndarray]) -> dict[str, Any]:
    vertices = np.asarray(tooth.surface.vertices, dtype=np.float64)
    edges = np.asarray(tooth.surface.cervical_boundary_edges, dtype=np.int64)
    polylines = _boundary_polylines(edges)
    if not polylines:
        raise S16ReconstructionError(f"{tooth.tooth_ref}: no cervical boundary")
    loop_ids = polylines[0]
    closed = int(loop_ids[0]) == int(loop_ids[-1]) and len(loop_ids) > 3
    if closed:
        loop_ids = loop_ids[:-1]
    if len(loop_ids) < 12:
        raise S16ReconstructionError(f"{tooth.tooth_ref}: cervical loop is too short")
    cervical = vertices[loop_ids]
    outward_xy = _plane_xy(cervical.mean(axis=0)[None, :], frame)[0] - _plane_xy(
        frame["center"][None, :], frame
    )[0]
    if float(np.linalg.norm(outward_xy)) < 1e-6:
        outward_xy = np.asarray((1.0, 0.0))
    outward_xy = outward_xy / np.linalg.norm(outward_xy)
    origin_xy = _plane_xy(frame["center"][None, :], frame)[0]

    def radial_score(points: np.ndarray) -> float:
        return float(np.mean((_plane_xy(points, frame) - origin_xy) @ outward_xy))

    if closed and len(polylines) == 1:
        scores = (_plane_xy(cervical, frame) - origin_xy) @ outward_xy
        buccal = cervical[scores >= 0.0]
        lingual = cervical[scores < 0.0]
    else:
        chains = [vertices[np.asarray(chain, dtype=np.int64)] for chain in polylines if len(chain) >= 8]
        chains.sort(key=radial_score, reverse=True)
        buccal = chains[0] if chains else cervical
        lingual = chains[1] if len(chains) > 1 else cervical
    if len(buccal) < 6 or len(lingual) < 6:
        scores = (_plane_xy(cervical, frame) - origin_xy) @ outward_xy
        order = np.argsort(scores)
        buccal = cervical[order[len(order) // 2 :]]
        lingual = cervical[order[: len(order) // 2]]
    return {
        "tooth": tooth,
        "vertices": vertices,
        "faces": np.asarray(tooth.surface.faces, dtype=np.int64),
        "source_face_ids": np.asarray(tooth.surface.source_face_ids, dtype=np.int64),
        "centroid": vertices.mean(axis=0),
        "cervical": cervical,
        "closed": closed,
        "edge_count": int(len(edges)),
        "used_loop_fraction": float(len(loop_ids) / max(len(edges), 1)),
        "buccal": _orient_chain(buccal, frame),
        "lingual": _orient_chain(lingual, frame),
        "angle": float(_angles(vertices.mean(axis=0)[None, :], frame)[0]),
    }


def _orient_chain(points: np.ndarray, frame: dict[str, np.ndarray]) -> np.ndarray:
    angles = np.unwrap(_angles(points, frame))
    if angles[-1] < angles[0]:
        return points[::-1].copy()
    return points.copy()


def _resample(points: np.ndarray, spacing: float) -> np.ndarray:
    if len(points) < 2:
        return points.copy()
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total < spacing:
        return np.vstack((points[0], points[-1]))
    samples = np.arange(0.0, total, spacing)
    if total - samples[-1] > spacing * 0.35:
        samples = np.append(samples, total)
    else:
        samples[-1] = total
    out = np.empty((len(samples), 3), dtype=np.float64)
    for axis in range(3):
        out[:, axis] = np.interp(samples, cumulative, points[:, axis])
    return out


def _bridge(start: np.ndarray, end: np.ndarray, frame: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
    gap = float(np.linalg.norm(end - start))
    if gap > _CONNECTOR_GAP_MM:
        return np.empty((0, 3)), "not_connected"
    count = max(2, int(gap / _SPACING_MM))
    t = np.linspace(0.0, 1.0, count + 2)[1:-1]
    chord = start[None, :] * (1.0 - t[:, None]) + end[None, :] * t[:, None]
    if gap < 0.2:
        kind = "already_continuous"
    elif gap <= _PAPILLA_GAP_MM:
        kind = "papilla"
    else:
        kind = "edentulous_connector"
    if kind == "papilla":
        lift = _PAPILLA_LIFT_MM * np.sin(np.pi * t)
        chord = chord + frame["occlusal"][None, :] * lift[:, None]
    return chord, kind


def _side_rail(
    prepared: list[dict[str, Any]], side: str, frame: dict[str, np.ndarray]
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    chunks: list[np.ndarray] = []
    domains: list[np.ndarray] = []
    rails: list[tuple[np.ndarray, np.ndarray]] = []
    papillae: list[dict[str, Any]] = []

    def flush() -> None:
        if chunks:
            rails.append((np.vstack(chunks), np.concatenate(domains)))
        chunks.clear()
        domains.clear()

    for index, tooth in enumerate(prepared):
        chain = _resample(tooth[side], _SPACING_MM)
        chunks.append(chain)
        domains.append(np.zeros(len(chain), dtype=np.int8))
        if index + 1 >= len(prepared):
            continue
        bridge, kind = _bridge(chain[-1], prepared[index + 1][side][0], frame)
        left = tooth["tooth"]
        right = prepared[index + 1]["tooth"]
        record = {
            "side": side,
            "from_tooth": left.tooth_ref,
            "to_tooth": right.tooth_ref,
            "from_fdi": left.fdi_label,
            "to_fdi": right.fdi_label,
            "kind": kind,
            "gap_mm": float(np.linalg.norm(prepared[index + 1][side][0] - chain[-1])),
            "both_identities_verified": left.identity_state == "verified"
            and right.identity_state == "verified"
            and left.fdi_label is not None
            and right.fdi_label is not None,
        }
        if len(bridge) and kind != "not_connected":
            chunks.append(bridge)
            domains.append(np.full(len(bridge), 2, dtype=np.int8))
            record["sample_count"] = int(len(bridge))
        else:
            record["sample_count"] = 0
            flush()
        papillae.append(record)
    flush()
    return rails, papillae


def _smooth_polyline(points: np.ndarray, window: int) -> np.ndarray:
    if len(points) < window:
        return points.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    pad = window // 2
    smoothed = points.copy()
    for axis in range(3):
        padded = np.pad(points[:, axis], (pad, pad), mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")[: len(points)]
    return smoothed


def _outer_rail(
    inner: np.ndarray,
    *,
    frame: dict[str, np.ndarray],
    side: str,
    measured: np.ndarray,
    holdout: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    center_xy = _plane_xy(frame["center"][None, :], frame)[0]
    point_xy = _plane_xy(inner, frame)
    radial = point_xy - center_xy
    radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-8)
    sign = 1.0 if side == "buccal" else -1.0
    horizontal = sign * (
        radial[:, 0:1] * frame["tangent"][None, :] + radial[:, 1:2] * frame["across"][None, :]
    )
    designed = inner + horizontal * _BAND_WIDTH_MM + frame["apical"][None, :] * _APICAL_DROP_MM
    support = np.zeros(len(inner), dtype=bool)
    if len(measured):
        tree = cKDTree(measured)
        distances, indices = tree.query(designed, k=8, workers=1)
        for row, (dist_row, index_row) in enumerate(zip(distances, indices, strict=True)):
            keep = (dist_row < 5.0) & ~holdout[index_row]
            if int(np.count_nonzero(keep)) < 4:
                continue
            designed[row] = 0.45 * designed[row] + 0.55 * np.median(measured[index_row[keep]], axis=0)
            support[row] = True
    return _smooth_polyline(designed, 9), support


def _loft(
    inner: np.ndarray,
    outer: np.ndarray,
    inner_domain: np.ndarray,
    outer_support: np.ndarray,
    horizontal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = np.linspace(0.0, 1.0, _ACROSS)
    grid = np.empty((_ACROSS, len(inner), 3), dtype=np.float64)
    domain = np.empty((_ACROSS, len(inner)), dtype=np.int8)
    for index, step in enumerate(steps):
        roll = _LABIAL_ROLL_MM * np.sin(np.pi * step)
        grid[index] = (1.0 - step) * inner + step * outer + horizontal * roll
        if index == 0:
            domain[index] = inner_domain
        else:
            inferred = ~outer_support
            domain[index] = np.where(inferred, 3, 1).astype(np.int8)
            domain[index] = np.where(inner_domain == 2, 2, domain[index])
    vertices = grid.reshape(-1, 3)
    faces: list[tuple[int, int, int]] = []
    width = len(inner)
    for row in range(_ACROSS - 1):
        for col in range(width - 1):
            a = row * width + col
            b = a + 1
            c = a + width
            d = c + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    face_domain = np.empty(len(faces), dtype=np.int8)
    for face_index, (a, _, _) in enumerate(faces):
        face_domain[face_index] = domain[a // width, a % width]
    return vertices, np.asarray(faces, dtype=np.int64), face_domain


def _horizontal_directions(inner: np.ndarray, frame: dict[str, np.ndarray], side: str) -> np.ndarray:
    center_xy = _plane_xy(frame["center"][None, :], frame)[0]
    radial = _plane_xy(inner, frame) - center_xy
    radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-8)
    sign = 1.0 if side == "buccal" else -1.0
    return sign * (
        radial[:, 0:1] * frame["tangent"][None, :] + radial[:, 1:2] * frame["across"][None, :]
    )


def _cap(
    left: np.ndarray, right: np.ndarray, columns: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fill the distal end between two across-arch columns of equal length."""
    steps = np.linspace(0.0, 1.0, columns)
    grid = np.empty((len(left), columns, 3), dtype=np.float64)
    for index, step in enumerate(steps):
        grid[:, index] = (1.0 - step) * left + step * right
    vertices = grid.reshape(-1, 3)
    faces: list[tuple[int, int, int]] = []
    for row in range(len(left) - 1):
        for col in range(columns - 1):
            a = row * columns + col
            b = a + 1
            c = a + columns
            d = c + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    return vertices, np.asarray(faces, dtype=np.int64)


def _append(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    vertices: np.ndarray,
    faces: np.ndarray,
    domain: np.ndarray,
) -> None:
    parts.append((vertices, faces, domain))


def _weld(
    vertices: np.ndarray, faces: np.ndarray, domain: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.round(vertices, decimals=5)
    _, unique_index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    welded_vertices = vertices[unique_index]
    welded_faces = inverse[faces]
    keep = (
        (welded_faces[:, 0] != welded_faces[:, 1])
        & (welded_faces[:, 1] != welded_faces[:, 2])
        & (welded_faces[:, 2] != welded_faces[:, 0])
    )
    return welded_vertices, welded_faces[keep], domain[keep]


def _merge(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    domains: list[np.ndarray] = []
    offset = 0
    for mesh_vertices, mesh_faces, domain in parts:
        vertices.append(mesh_vertices)
        faces.append(mesh_faces + offset)
        domains.append(domain)
        offset += len(mesh_vertices)
    return np.vstack(vertices), np.vstack(faces), np.concatenate(domains)


def _topology(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    keys, counts = np.unique(edges, axis=0, return_counts=True)
    adjacency = coo_matrix(
        (np.ones(len(faces) * 6), (np.hstack((faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0])),
                                   np.hstack((faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2])))),
        shape=(len(vertices), len(vertices)),
    )
    components, labels = connected_components(adjacency, directed=False)
    sizes = np.bincount(labels) if len(vertices) else np.asarray([0])
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1) * 0.5
    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "open_edge_count": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edge_count": int(np.count_nonzero(counts > 2)),
        "connected_components": int(components),
        "largest_component_vertices": int(sizes.max() if len(sizes) else 0),
        "degenerate_face_count": int(np.count_nonzero(areas <= 1e-12)),
        "surface_area_mm2": float(areas.sum()),
        "watertight": bool(np.count_nonzero(counts == 1) == 0 and components == 1),
    }


def _triangles_intersect(first: np.ndarray, second: np.ndarray) -> bool:
    normal_a = np.cross(first[1] - first[0], first[2] - first[0])
    dist_b = normal_a @ (second - first[0]).T
    if np.all(dist_b > 1e-7) or np.all(dist_b < -1e-7):
        return False
    normal_b = np.cross(second[1] - second[0], second[2] - second[0])
    dist_a = normal_b @ (first - second[0]).T
    if np.all(dist_a > 1e-7) or np.all(dist_a < -1e-7):
        return False
    direction = np.cross(normal_a, normal_b)
    if float(np.linalg.norm(direction)) <= 1e-10:
        return False

    def interval(triangle: np.ndarray, distances: np.ndarray) -> tuple[float, float]:
        order = np.argsort(np.abs(distances))
        crossings: list[float] = []
        pairs = ((0, 1), (1, 2), (2, 0))
        for i, j in pairs:
            di, dj = float(distances[i]), float(distances[j])
            if di == 0.0 and dj == 0.0:
                continue
            if di * dj < 0.0 or di == 0.0 or dj == 0.0:
                denom = di - dj
                if abs(denom) < 1e-12:
                    continue
                point = triangle[i] + (di / denom) * (triangle[j] - triangle[i])
                crossings.append(float(point @ direction))
        if len(crossings) < 2:
            projected = triangle @ direction
            return float(projected.min()), float(projected.max())
        return min(crossings), max(crossings)

    a0, a1 = interval(first, dist_a)
    b0, b1 = interval(second, dist_b)
    return a0 <= b1 and b0 <= a1


def _pair_intersections(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    skip_shared: bool,
) -> int:
    if not len(faces_a) or not len(faces_b):
        return 0
    centroids = vertices_b[faces_b].mean(axis=1)
    tree = cKDTree(centroids)
    hits = 0
    tested = 0
    for face in faces_a:
        tri = vertices_a[face]
        center = tri.mean(axis=0)
        radius = float(np.linalg.norm(tri - center, axis=1).max()) + 0.8
        neighbors = tree.query_ball_point(center, radius)
        if len(neighbors) > 20:
            neighbors = neighbors[:20]
        for index in neighbors:
            if tested > 250000:
                return hits
            tested += 1
            other = faces_b[index]
            if skip_shared and set(face.tolist()) & set(other.tolist()):
                continue
            if _triangles_intersect(tri, vertices_b[other]):
                hits += 1
    return hits


def _nearest_stats(points: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    if not len(points) or not len(reference):
        return {"rmse_mm": None, "p95_mm": None, "max_mm": None, "sample_count": 0}
    distances, _ = cKDTree(reference).query(points, k=1)
    return {
        "rmse_mm": float(np.sqrt(np.mean(np.square(distances)))),
        "p95_mm": float(np.percentile(distances, 95)),
        "max_mm": float(np.max(distances)),
        "sample_count": int(len(points)),
    }


def _build_gingiva(
    prepared: list[dict[str, Any]],
    frame: dict[str, np.ndarray],
    measured: np.ndarray,
) -> tuple[S16Surface, list[dict[str, Any]], np.ndarray]:
    holdout = np.zeros(len(measured), dtype=bool)
    if len(measured):
        holdout[::_HOLDOUT_STRIDE] = True
    training = measured[~holdout] if len(measured) else measured
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    papillae: list[dict[str, Any]] = []
    side_columns: dict[str, np.ndarray] = {}
    for side in ("buccal", "lingual"):
        rails, side_papillae = _side_rail(prepared, side, frame)
        papillae.extend(side_papillae)
        for inner, domain in rails:
            horizontal = _horizontal_directions(inner, frame, side)
            outer, support = _outer_rail(
                inner,
                frame=frame,
                side=side,
                measured=training,
                holdout=np.zeros(len(training), dtype=bool),
            )
            vertices, faces, face_domain = _loft(inner, outer, domain, support, horizontal)
            _append(parts, vertices, faces, face_domain)
            side_columns[side] = vertices.reshape(_ACROSS, len(inner), 3)
    for column in (0, -1):
        buccal_end = side_columns["buccal"][0, column, :]
        lingual_end = side_columns["lingual"][0, column, :]
        # A distal cap is only valid when both rails end on the same tooth.
        # A long chord is the two terminal molars and is not gingiva.
        if float(np.linalg.norm(buccal_end - lingual_end)) > 12.0:
            continue
        cap_vertices, cap_faces = _cap(
            side_columns["buccal"][:, column, :],
            side_columns["lingual"][:, column, :],
            4,
        )
        _append(parts, cap_vertices, cap_faces, np.full(len(cap_faces), 3, dtype=np.int8))
    vertices, faces, face_domain = _weld(*_merge(parts))
    withheld = measured[holdout] if len(measured) else measured
    cervical_samples = np.vstack([tooth["cervical"] for tooth in prepared])
    collar_ids = np.unique(np.concatenate([faces[face_domain == 0, 0], faces[face_domain == 0, 1], faces[face_domain == 0, 2]])) if np.any(face_domain == 0) else np.empty(0, dtype=np.int64)
    body_faces = faces[face_domain != 0]
    topology = _topology(vertices, faces)
    gingiva_self = _pair_intersections(vertices, body_faces, vertices, body_faces, skip_shared=True) if len(body_faces) else 0
    report = {
        "domain_face_counts": {
            "cervical_margin": int(np.count_nonzero(face_domain == 0)),
            "fitted_band": int(np.count_nonzero(face_domain == 1)),
            "inferred_papilla": int(np.count_nonzero(face_domain == 2)),
            "inferred_unsupported": int(np.count_nonzero(face_domain == 3)),
        },
        "topology": topology,
        "cervical_attachment": _nearest_stats(vertices[collar_ids] if len(collar_ids) else np.empty((0, 3)), cervical_samples),
        "designed_surface_to_measured_training": _nearest_stats(vertices[::7], training),
        "held_out_measured_to_surface": _nearest_stats(withheld, vertices),
        "self_intersections": {
            "status": "evaluated_on_non_collar_triangles",
            "pair_count": int(gingiva_self),
            "exhaustive": False,
        },
        "holdout_policy": f"every {_HOLDOUT_STRIDE}th measured gingival vertex withheld from the outer-rail fit",
    }
    surface = S16Surface(
        vertices=vertices,
        faces=faces,
        source_face_ids=np.full(len(faces), -1, dtype=np.int64),
        face_domain=face_domain,
        report=report,
    )
    return surface, papillae, cervical_samples


def _tooth_penetration(
    gingiva: S16Surface,
    teeth: list[dict[str, Any]],
) -> dict[str, Any]:
    body = gingiva.faces[gingiva.face_domain != 0]
    if not len(body):
        return {"status": "not_evaluated", "pair_count": None}
    tooth_vertices = np.vstack([tooth["vertices"] for tooth in teeth])
    tooth_faces = []
    offset = 0
    for tooth in teeth:
        tooth_faces.append(tooth["faces"] + offset)
        offset += len(tooth["vertices"])
    faces = np.vstack(tooth_faces)
    # Sample the generated body so the real-case check stays bounded.
    step = max(1, len(body) // 1800)
    pair_count = _pair_intersections(
        gingiva.vertices,
        body[::step],
        tooth_vertices,
        faces,
        skip_shared=False,
    )
    return {
        "status": "sampled_triangle_pairs",
        "sampled_gingiva_faces": int(len(body[::step])),
        "pair_count": int(pair_count),
        "exhaustive": False,
    }


def reconstruct_arch_s16(arch_input: S14ArchInput) -> S16Arch:
    """Generate one patient-specific arch from S13 tooth and gingiva evidence."""
    if arch_input.arch not in {"upper", "lower"}:
        raise S16ReconstructionError(f"unsupported arch {arch_input.arch}")
    if len(arch_input.teeth) < 2:
        raise S16ReconstructionError(f"{arch_input.arch}: at least two teeth are required")
    provisional = []
    for tooth in arch_input.teeth:
        vertices = np.asarray(tooth.surface.vertices, dtype=np.float64)
        edges = np.asarray(tooth.surface.cervical_boundary_edges, dtype=np.int64)
        polylines = _boundary_polylines(edges)
        cervical = vertices[polylines[0][:-1]] if polylines and int(polylines[0][0]) == int(polylines[0][-1]) else (
            vertices[polylines[0]] if polylines else vertices[:1]
        )
        provisional.append({"centroid": vertices.mean(axis=0), "cervical": cervical})
    frame = _arch_frame(provisional)
    prepared = [_prepare_tooth(tooth, frame) for tooth in arch_input.teeth]
    prepared.sort(key=lambda item: item["angle"])
    incisors = [
        item
        for item in prepared
        if item["tooth"].fdi_label is not None and int(item["tooth"].fdi_label) % 10 in (1, 2)
    ]
    anchor = incisors or [prepared[len(prepared) // 2]]
    anterior = np.mean([item["centroid"] for item in anchor], axis=0) - frame["center"]
    anterior = anterior - frame["occlusal"] * float(np.dot(anterior, frame["occlusal"]))
    if float(np.linalg.norm(anterior)) < 1e-6:
        anterior = frame["tangent"]
    frame["anterior"] = _unit(anterior)
    frame["lateral"] = _unit(np.cross(frame["occlusal"], frame["anterior"]))
    measured = np.asarray(arch_input.gingiva.vertices, dtype=np.float64)
    gingiva, papillae, _cervical_samples = _build_gingiva(prepared, frame, measured)
    teeth: list[S16Tooth] = []
    tooth_reports = []
    for item in prepared:
        source = item["tooth"]
        tooth_surface = S16Surface(
            vertices=item["vertices"].copy(),
            faces=item["faces"].copy(),
            source_face_ids=item["source_face_ids"].copy(),
            face_domain=np.zeros(len(item["faces"]), dtype=np.int8),
            report={
                "geometry": "exact_source_crown",
                "max_vertex_deviation_mm": 0.0,
                "cervical_closed": item["closed"],
                "cervical_loop_vertex_count": int(len(item["cervical"])),
                "cervical_edge_count": item["edge_count"],
                "used_loop_fraction": item["used_loop_fraction"],
            },
        )
        teeth.append(
            S16Tooth(
                instance_id=source.instance_id,
                tooth_ref=source.tooth_ref,
                fdi_label=source.fdi_label,
                fdi_candidate=source.fdi_candidate,
                identity_state=source.identity_state,
                surface=tooth_surface,
                cervical_loop=item["cervical"],
                cervical_closed=item["closed"],
            )
        )
        tooth_reports.append(
            {
                "tooth_ref": source.tooth_ref,
                "instance_id": source.instance_id,
                "fdi_label": source.fdi_label,
                "fdi_candidate": source.fdi_candidate,
                "identity_state": source.identity_state,
                **tooth_surface.report,
            }
        )
    accepted_papillae = [
        item for item in papillae if item["kind"] == "papilla" and item["sample_count"] > 0
    ]
    gingiva.report["tooth_intersections"] = _tooth_penetration(gingiva, prepared)
    report = {
        "arch": arch_input.arch,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "provenance": "generated",
        "clinical_validation": "not_established",
        "manufacturing_ready": False,
        "coordinate_frame": "unchanged original patient scan coordinates",
        "formulation": (
            "New arch-parameter gingival sheet. Inner rails are ordered cervical "
            "chains plus explicit papilla or edentulous curves. The outer roll is a "
            "smoothed blend of a designed band and held-in measured tissue. Output "
            "triangles are not subdivisions of the source scan or of S15."
        ),
        "source_sha256": arch_input.source_sha256,
        "s13_run_id": arch_input.s13_run_id,
        "s13_metadata_sha256": arch_input.s13_metadata_sha256,
        "tooth_count": len(teeth),
        "verified_fdi_count": sum(tooth.fdi_label is not None for tooth in teeth),
        "unresolved_identity_count": sum(tooth.identity_state != "verified" or tooth.fdi_label is None for tooth in teeth),
        "closed_cervical_loops": sum(tooth.cervical_closed for tooth in teeth),
        "tooth_reports": tooth_reports,
        "gingiva_report": gingiva.report,
        "papillae": papillae,
        "papilla_summary": {
            "accepted_papilla_count": len(accepted_papillae),
            "edentulous_connector_count": sum(item["kind"] == "edentulous_connector" for item in papillae),
            "unconnected_gap_count": sum(item["kind"] == "not_connected" for item in papillae),
            "mean_accepted_gap_mm": float(np.mean([item["gap_mm"] for item in accepted_papillae])) if accepted_papillae else None,
            "continuity": "papilla curves are interior samples of the generated sheet, not separate ribbons",
        },
        "source_region_counts": arch_input.source_region_counts,
        "clinical_thresholds_used": [],
        "frame": {name: np.asarray(value).tolist() for name, value in frame.items()},
    }
    return S16Arch(
        arch=arch_input.arch,
        teeth=tuple(teeth),
        gingiva=gingiva,
        papilla_curves=tuple(
            np.asarray(tooth.cervical_loop) for tooth in teeth if tooth.cervical_closed
        ),
        report=report,
    )


def gingiva_input_measured(surface: S14SurfaceInput) -> np.ndarray:
    return np.asarray(surface.vertices, dtype=np.float64)


__all__ = [
    "METHOD",
    "METHOD_VERSION",
    "S16Arch",
    "S16ReconstructionError",
    "S16Surface",
    "S16Tooth",
    "reconstruct_arch_s16",
]
