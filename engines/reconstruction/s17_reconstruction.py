"""S17: new Poisson tooth surfaces plus a scalloped gingival arch.

Teeth are Screened Poisson reconstructions of the measured crown samples.
Cervical margins are closed curves estimated around each new tooth.
Gingiva is a new arch surface from those closed curves, papilla bridges,
and a low-frequency labial/lingual wall. It is not an S16 fixed-width strip
and it is not a copy of the original gingival triangles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

METHOD = "s17_poisson_teeth_scalloped_gingival_arch"
METHOD_VERSION = "1.0.0"
_HARMONICS = 4
_CERVICAL_BINS = 72
_SPACING_MM = 0.5
_WALL_MM = 3.6
_APICAL_MM = 2.8
_ROLL_MM = 0.45
_ACROSS = 9
_PAPILLA_GAP_MM = 5.5
_CONNECTOR_GAP_MM = 16.0
_POSTERIOR_OPEN_MM = 16.0


class S17ReconstructionError(ValueError):
    """Raised when an arch cannot be reconstructed."""


@dataclass
class S17Tooth:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    fdi_candidate: int | None
    identity_state: str
    vertices: np.ndarray
    faces: np.ndarray
    source_vertex_count: int
    cervical: np.ndarray
    deviation: dict[str, float]


@dataclass
class S17Arch:
    arch: str
    teeth: list[S17Tooth]
    gingiva_vertices: np.ndarray
    gingiva_faces: np.ndarray
    face_domain: np.ndarray
    report: dict[str, Any]


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-9:
        raise S17ReconstructionError("degenerate direction")
    return vector / length


def _fourier(points: np.ndarray, harmonics: int) -> np.ndarray:
    spectrum = np.fft.rfft(points, axis=0)
    if harmonics + 1 < len(spectrum):
        spectrum[harmonics + 1 :] = 0
    return np.fft.irfft(spectrum, n=len(points), axis=0)


def poisson_tooth(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a new crown mesh from measured samples. Requires Open3D."""
    import open3d as o3d
    import trimesh

    source = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    normals = np.asarray(
        trimesh.Trimesh(source, triangles, process=False).vertex_normals,
        dtype=np.float64,
    )
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.array(source, copy=True))
    cloud.normals = o3d.utility.Vector3dVector(np.array(normals, copy=True))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.08))
    out_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    out_faces = np.asarray(mesh.triangles, dtype=np.int64)
    low = source.min(axis=0) - 0.6
    high = source.max(axis=0) + 0.6
    keep = np.all((out_vertices >= low) & (out_vertices <= high), axis=1)
    if int(np.count_nonzero(keep)) > 100:
        index = -np.ones(len(out_vertices), dtype=np.int64)
        index[keep] = np.arange(int(np.count_nonzero(keep)))
        faces_kept = index[out_faces]
        valid = np.all(faces_kept >= 0, axis=1)
        out_vertices = out_vertices[keep]
        out_faces = faces_kept[valid]
    if len(out_faces) < 20:
        raise S17ReconstructionError("Poisson tooth collapsed")
    return out_vertices, out_faces


def closed_cervical(tooth_vertices: np.ndarray, gingiva_vertices: np.ndarray) -> np.ndarray:
    """Estimate one closed cervical curve. Closure is by construction."""
    distances, _ = cKDTree(gingiva_vertices).query(tooth_vertices, k=1)
    cutoff = max(0.55, float(np.percentile(distances, 18)))
    points = tooth_vertices[distances <= cutoff]
    if len(points) < 36:
        points = tooth_vertices[np.argsort(distances)[: max(36, len(tooth_vertices) // 6)]]
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    axis = axes[2].copy()
    crown = tooth_vertices.mean(axis=0) - center
    if float(np.dot(axis, crown)) < 0.0:
        axis = -axis
    helper = np.array((1.0, 0.0, 0.0) if abs(float(axis[0])) < 0.85 else (0.0, 1.0, 0.0))
    x_axis = _unit(np.cross(axis, helper))
    y_axis = np.cross(axis, x_axis)
    local = np.column_stack(((points - center) @ x_axis, (points - center) @ y_axis))
    angles = np.arctan2(local[:, 1], local[:, 0])
    edges = np.linspace(-np.pi, np.pi, _CERVICAL_BINS + 1)
    samples = np.empty((_CERVICAL_BINS, 3), dtype=np.float64)
    filled = np.zeros(_CERVICAL_BINS, dtype=bool)
    for index in range(_CERVICAL_BINS):
        chosen = points[(angles >= edges[index]) & (angles < edges[index + 1])]
        if len(chosen):
            samples[index] = chosen.mean(axis=0)
            filled[index] = True
    if not np.all(filled):
        known = np.flatnonzero(filled)
        if len(known) < 8:
            raise S17ReconstructionError("cervical evidence is too sparse")
        for index in np.flatnonzero(~filled):
            previous = known[known <= index]
            nxt = known[known >= index]
            left = int(previous[-1] if len(previous) else known[-1])
            right = int(nxt[0] if len(nxt) else known[0])
            samples[index] = 0.5 * (samples[left] + samples[right])
    curve = _fourier(samples, _HARMONICS)
    if float(np.linalg.norm(curve[0] - curve[-1])) < 1e-6:
        curve = curve[:-1]
    return curve


def _frame(centroids: np.ndarray) -> dict[str, np.ndarray]:
    center = centroids.mean(axis=0)
    _, _, axes = np.linalg.svd(centroids - center, full_matrices=False)
    occlusal = axes[2].copy()
    tangent = _unit(axes[0] - occlusal * float(np.dot(axes[0], occlusal)))
    across = _unit(np.cross(occlusal, tangent))
    return {"center": center, "occlusal": occlusal, "apical": -occlusal, "tangent": tangent, "across": across}


def _angles(points: np.ndarray, frame: dict[str, np.ndarray]) -> np.ndarray:
    relative = points - frame["center"]
    return np.arctan2(relative @ frame["across"], relative @ frame["tangent"])


def _split_curve(curve: np.ndarray, outward: np.ndarray, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = (curve - origin) @ outward
    sign = scores >= 0.0
    changes = np.flatnonzero(sign != np.roll(sign, 1))
    if len(changes) < 2:
        half = len(curve) // 2
        first, second = curve[:half], curve[half:]
    else:
        start, stop = int(changes[0]), int(changes[1])
        if stop > start:
            first = curve[start:stop]
            second = np.vstack((curve[stop:], curve[:start]))
        else:
            first = curve[start:]
            second = curve[:stop]
    if float(np.mean((first - origin) @ outward)) >= float(np.mean((second - origin) @ outward)):
        labial, lingual = first, second
    else:
        labial, lingual = second, first
    return labial, lingual


def _orient(points: np.ndarray, frame: dict[str, np.ndarray]) -> np.ndarray:
    angles = np.unwrap(_angles(points, frame))
    if len(angles) > 1 and angles[-1] < angles[0]:
        return points[::-1].copy()
    return points.copy()


def _resample(points: np.ndarray, spacing: float) -> np.ndarray:
    if len(points) < 2:
        return points.copy()
    length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    total = float(length[-1])
    if total < spacing:
        return np.vstack((points[0], points[-1]))
    samples = np.linspace(0.0, total, max(2, int(total / spacing) + 1))
    return np.column_stack([np.interp(samples, length, points[:, axis]) for axis in range(3)])


def _bridge(start: np.ndarray, end: np.ndarray, occlusal: np.ndarray) -> tuple[np.ndarray, str]:
    gap = float(np.linalg.norm(end - start))
    if gap > _POSTERIOR_OPEN_MM:
        return np.empty((0, 3)), "left_open"
    kind = "papilla" if gap <= _PAPILLA_GAP_MM else "estimated_span"
    count = max(3, int(gap / _SPACING_MM))
    t = np.linspace(0.0, 1.0, count + 2)[1:-1]
    chord = start * (1.0 - t[:, None]) + end * t[:, None]
    if kind == "papilla":
        chord = chord + occlusal * (_PAPILLA_GAP_MM * 0.22 * np.sin(np.pi * t))[:, None]
    return chord, kind


def _smooth_vectors(vectors: np.ndarray, window: int = 15) -> np.ndarray:
    if len(vectors) < 3:
        return vectors.copy()
    pad = window // 2
    smoothed = np.vstack([np.pad(vectors[:, axis], (pad, pad), mode="edge") for axis in range(3)]).T
    kernel = np.ones(window) / window
    out = np.column_stack([np.convolve(smoothed[:, axis], kernel, mode="valid")[: len(vectors)] for axis in range(3)])
    lengths = np.linalg.norm(out, axis=1)
    return out / np.maximum(lengths, 1e-8)[:, None]


def _lowpass(points: np.ndarray, window: int = 21) -> np.ndarray:
    if len(points) < window:
        return points.copy()
    pad = window // 2
    kernel = np.ones(window) / window
    smoothed = points.copy()
    for axis in range(3):
        padded = np.pad(points[:, axis], (pad, pad), mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")[: len(points)]
    return smoothed


def _loft(inner: np.ndarray, outward: np.ndarray, apical: np.ndarray, domain_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outward = _smooth_vectors(outward)
    # The cervical row keeps the scallop. The outer wall follows a low-pass
    # copy of that row so the scallop fades instead of becoming a fin.
    calm = _lowpass(inner, 21)
    rows = _ACROSS
    grid = np.empty((rows, len(inner), 3), dtype=np.float64)
    for index, step in enumerate(np.linspace(0.0, 1.0, rows)):
        wall = calm + outward * _WALL_MM + apical * _APICAL_MM
        roll = outward * (_ROLL_MM * np.sin(np.pi * step))
        grid[index] = (1.0 - step) * inner + step * wall + roll
    # Keep the cervical row fixed and calm only the wall.
    for _ in range(3):
        neighbor = grid.copy()
        neighbor[:, 1:-1] = 0.5 * grid[:, 1:-1] + 0.25 * (grid[:, :-2] + grid[:, 2:])
        grid[1:] = 0.65 * grid[1:] + 0.35 * neighbor[1:]
    vertices = grid.reshape(-1, 3)
    faces: list[tuple[int, int, int]] = []
    domains: list[int] = []
    width = len(inner)
    for row in range(rows - 1):
        for col in range(width - 1):
            a = row * width + col
            b = a + 1
            c = a + width
            d = c + 1
            faces.extend(((a, c, b), (b, c, d)))
            code = int(domain_row[col]) if row == 0 else 1
            domains.extend((code, code))
    return vertices, np.asarray(faces, dtype=np.int64), np.asarray(domains, dtype=np.int8)


def _side_surface(
    prepared: list[dict[str, Any]],
    side: str,
    frame: dict[str, np.ndarray],
    measured: np.ndarray,
    holdout: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    sign = 1.0 if side == "labial" else -1.0
    chunks: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    records: list[dict[str, Any]] = []

    def flush() -> None:
        if chunks:
            pieces.append((np.vstack(chunks), np.concatenate(codes)))
        chunks.clear()
        codes.clear()

    for index, tooth in enumerate(prepared):
        chain = _resample(tooth[side], _SPACING_MM)
        chunks.append(chain)
        codes.append(np.zeros(len(chain), dtype=np.int8))
        if index + 1 == len(prepared):
            continue
        nxt = _resample(prepared[index + 1][side], _SPACING_MM)
        bridge, kind = _bridge(chain[-1], nxt[0], frame["occlusal"])
        records.append(
            {
                "side": side,
                "from_fdi": tooth["fdi_label"],
                "to_fdi": prepared[index + 1]["fdi_label"],
                "kind": kind,
                "gap_mm": float(np.linalg.norm(nxt[0] - chain[-1])),
            }
        )
        if len(bridge):
            chunks.append(bridge)
            codes.append(np.full(len(bridge), 2 if kind == "papilla" else 3, dtype=np.int8))
        else:
            flush()
    flush()
    surfaces = []
    training = measured[~holdout] if len(measured) else measured
    tree = cKDTree(training) if len(training) else None
    for inner, domain in pieces:
        radial = inner - frame["center"]
        radial = radial - frame["occlusal"] * (radial @ frame["occlusal"])[:, None]
        radial /= np.maximum(np.linalg.norm(radial, axis=1), 1e-8)[:, None]
        outward = sign * radial
        if tree is not None:
            designed = inner + outward * _WALL_MM + frame["apical"] * _APICAL_MM
            distances, indices = tree.query(designed, k=8)
            for row, (dist_row, index_row) in enumerate(zip(distances, indices, strict=True)):
                near = dist_row < 4.0
                if int(np.count_nonzero(near)) >= 4:
                    target = np.median(training[index_row[near]], axis=0)
                    outward_shift = (target - inner[row]) @ outward[row]
                    outward[row] = outward[row] * np.clip(outward_shift / _WALL_MM, 0.65, 1.35)
        surfaces.append(_loft(inner, outward, frame["apical"], domain))
    return surfaces, records


def _weld(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.vstack([part[0] for part in parts])
    faces = []
    domains = []
    offset = 0
    for mesh_vertices, mesh_faces, domain in parts:
        faces.append(mesh_faces + offset)
        domains.append(domain)
        offset += len(mesh_vertices)
    faces_all = np.vstack(faces)
    domain_all = np.concatenate(domains)
    keys = np.round(vertices, 4)
    _, unique_index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    welded_faces = inverse[faces_all]
    keep = (
        (welded_faces[:, 0] != welded_faces[:, 1])
        & (welded_faces[:, 1] != welded_faces[:, 2])
        & (welded_faces[:, 2] != welded_faces[:, 0])
    )
    return vertices[unique_index], welded_faces[keep], domain_all[keep]


def _topology(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int | float | bool]:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.array(vertices, copy=True)),
        o3d.utility.Vector3iVector(np.array(faces, dtype=np.int32, copy=True)),
    )
    mesh.compute_vertex_normals()
    edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    intersections = np.asarray(mesh.get_self_intersecting_triangles())
    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "open_edge_count": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edge_count": int(np.count_nonzero(counts > 2)),
        "self_intersection_triangle_pairs": int(len(intersections)),
        "edge_manifold": bool(mesh.is_edge_manifold(allow_boundary_edges=True)),
        "surface_area_mm2": float(mesh.get_surface_area()),
    }


def reconstruct_arch(
    *,
    arch: str,
    teeth: list[dict[str, Any]],
    gingiva_vertices: np.ndarray,
) -> S17Arch:
    built: list[S17Tooth] = []
    for tooth in teeth:
        new_vertices, new_faces = poisson_tooth(tooth["vertices"], tooth["faces"])
        distances, _ = cKDTree(tooth["vertices"]).query(new_vertices, k=1)
        cervical = closed_cervical(new_vertices, gingiva_vertices)
        built.append(
            S17Tooth(
                instance_id=int(tooth["instance_id"]),
                tooth_ref=str(tooth["tooth_ref"]),
                fdi_label=tooth["fdi_label"],
                fdi_candidate=tooth["fdi_candidate"],
                identity_state=str(tooth["identity_state"]),
                vertices=new_vertices,
                faces=new_faces,
                source_vertex_count=int(len(tooth["vertices"])),
                cervical=cervical,
                deviation={
                    "rmse_mm": float(np.sqrt(np.mean(distances**2))),
                    "p95_mm": float(np.percentile(distances, 95)),
                    "max_mm": float(distances.max()),
                },
            )
        )
    centroids = np.vstack([tooth.vertices.mean(axis=0) for tooth in built])
    frame = _frame(centroids)
    # Crown direction fixes occlusal: cervical center sits apical to the crown centroid.
    cervical_mean = np.vstack([tooth.cervical.mean(axis=0) for tooth in built]).mean(axis=0)
    if float(np.dot(frame["occlusal"], centroids.mean(axis=0) - cervical_mean)) < 0.0:
        frame["occlusal"] = -frame["occlusal"]
        frame["apical"] = -frame["apical"]
        frame["across"] = -frame["across"]
    prepared = []
    for tooth in built:
        origin = tooth.vertices.mean(axis=0)
        outward = origin - frame["center"]
        outward = _unit(outward - frame["occlusal"] * float(np.dot(outward, frame["occlusal"])))
        labial, lingual = _split_curve(tooth.cervical, outward, origin)
        prepared.append(
            {
                "fdi_label": tooth.fdi_label,
                "angle": float(_angles(origin[None, :], frame)[0]),
                "labial": _orient(labial, frame),
                "lingual": _orient(lingual, frame),
            }
        )
    prepared.sort(key=lambda item: item["angle"])
    incisors = [item for item in prepared if item["fdi_label"] is not None and int(item["fdi_label"]) % 10 in (1, 2)]
    anchor = incisors or [prepared[len(prepared) // 2]]
    anterior = np.mean([tooth.vertices.mean(axis=0) for tooth in built if tooth.fdi_label in {item["fdi_label"] for item in anchor}], axis=0) - frame["center"]
    anterior = anterior - frame["occlusal"] * float(np.dot(anterior, frame["occlusal"]))
    if float(np.linalg.norm(anterior)) < 1e-6:
        anterior = frame["tangent"]
    frame["anterior"] = _unit(anterior)
    frame["lateral"] = _unit(np.cross(frame["occlusal"], frame["anterior"]))
    holdout = np.zeros(len(gingiva_vertices), dtype=bool)
    holdout[::5] = True
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    papillae: list[dict[str, Any]] = []
    for side in ("labial", "lingual"):
        surfaces, records = _side_surface(prepared, side, frame, gingiva_vertices, holdout)
        parts.extend(surfaces)
        papillae.extend(records)
    gingiva_vertices_out, gingiva_faces, face_domain = _weld(parts)
    topology = _topology(gingiva_vertices_out, gingiva_faces)
    tooth_vertices = np.vstack([tooth.vertices for tooth in built])
    body = gingiva_vertices_out
    # Cervical-row vertices are domain 0; proximity of the rest to teeth.
    collar_faces = gingiva_faces[face_domain == 0] if np.any(face_domain == 0) else gingiva_faces[:0]
    collar_vertices = gingiva_vertices_out[np.unique(collar_faces)] if len(collar_faces) else np.empty((0, 3))
    cervical_points = np.vstack([tooth.cervical for tooth in built])
    collar_distance = (
        cKDTree(cervical_points).query(collar_vertices, k=1)[0] if len(collar_vertices) else np.empty(0)
    )
    withheld = gingiva_vertices[holdout]
    held_distance = cKDTree(gingiva_vertices_out).query(withheld, k=1)[0] if len(withheld) else np.empty(0)
    body_ids = np.unique(gingiva_faces[face_domain != 0]) if np.any(face_domain != 0) else np.empty(0, dtype=np.int64)
    if len(body_ids):
        near, _ = cKDTree(tooth_vertices).query(gingiva_vertices_out[body_ids], k=1)
        tooth_contacts = int(np.count_nonzero(near < 0.2))
    else:
        tooth_contacts = 0
    accepted = [item for item in papillae if item["kind"] == "papilla"]
    report = {
        "arch": arch,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "clinical_validation": "not_established",
        "manufacturing_ready": False,
        "tooth_count": len(built),
        "verified_fdi_count": sum(tooth.fdi_label is not None and tooth.identity_state == "verified" for tooth in built),
        "closed_cervical_curves": len(built),
        "tooth_deviation_mm": {
            "rmse_mean": float(np.mean([tooth.deviation["rmse_mm"] for tooth in built])),
            "p95_mean": float(np.mean([tooth.deviation["p95_mm"] for tooth in built])),
            "max": float(np.max([tooth.deviation["max_mm"] for tooth in built])),
        },
        "teeth_are_new_meshes": all(len(tooth.vertices) != tooth.source_vertex_count for tooth in built),
        "cervical_attachment_mm": {
            "rmse": float(np.sqrt(np.mean(collar_distance**2))) if len(collar_distance) else None,
            "p95": float(np.percentile(collar_distance, 95)) if len(collar_distance) else None,
        },
        "held_out_measured_to_gingiva_mm": {
            "rmse": float(np.sqrt(np.mean(held_distance**2))) if len(held_distance) else None,
            "p95": float(np.percentile(held_distance, 95)) if len(held_distance) else None,
        },
        "tooth_contact_vertices_under_0_2mm": tooth_contacts,
        "gingiva_topology": topology,
        "papillae": papillae,
        "papilla_summary": {
            "accepted": len(accepted),
            "estimated_spans": sum(item["kind"] == "estimated_span" for item in papillae),
            "left_open": sum(item["kind"] == "left_open" for item in papillae),
            "mean_accepted_gap_mm": float(np.mean([item["gap_mm"] for item in accepted])) if accepted else None,
        },
        "domain_face_counts": {
            "cervical": int(np.count_nonzero(face_domain == 0)),
            "reconstructed_wall": int(np.count_nonzero(face_domain == 1)),
            "estimated_papilla": int(np.count_nonzero(face_domain == 2)),
            "estimated_span": int(np.count_nonzero(face_domain == 3)),
        },
        "frame": {name: np.asarray(value).round(6).tolist() for name, value in frame.items()},
        "libraries": {
            "open3d": "Screened Poisson tooth reconstruction and self-intersection query",
            "numpy_scipy": "closed Fourier cervical curves and scalloped arch wall",
        },
    }
    return S17Arch(arch, built, gingiva_vertices_out, gingiva_faces, face_domain, report)
