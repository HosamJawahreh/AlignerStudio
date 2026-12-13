"""Source-constrained crown core extraction + constrained augmentation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

METHOD = "r12_crown_augmentation"
METHOD_VERSION = "1.0.0"


@dataclass
class CrownAugmentationResult:
    instance_id: int
    vertices: np.ndarray
    faces: np.ndarray
    core_face_count: int
    rejected_face_count: int
    cervical_loop: np.ndarray  # (N, 3) ordered closed polyline (first==last not required)
    stats: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


def _boundary_edge_count(faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    return sum(1 for count in edges.values() if count == 1)


def _face_adjacency(faces: np.ndarray) -> list[list[int]]:
    from collections import defaultdict

    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    tris = np.asarray(faces, dtype=np.int64)
    for fi, (a, b, c) in enumerate(tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_faces[key].append(fi)
    adj: list[list[int]] = [[] for _ in range(len(tris))]
    for face_list in edge_to_faces.values():
        if len(face_list) != 2:
            continue
        i, j = face_list
        adj[i].append(j)
        adj[j].append(i)
    return adj


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = np.asarray(faces, dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return n / norms


def _face_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = np.asarray(faces, dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    return (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0


def _boundary_vertex_set(faces: np.ndarray) -> set[int]:
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in np.asarray(faces, dtype=np.int64).tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    boundary: set[int] = set()
    for (u, v), count in edges.items():
        if count == 1:
            boundary.add(u)
            boundary.add(v)
    return boundary


def extract_reliable_crown_core(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    erosion_rings: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reliable crown core = high-confidence interior after eroding from the
    open cervical fringe (boundary rings), not the noisy cervical collar.
    """
    tris = np.asarray(faces, dtype=np.int64)
    n_faces = len(tris)
    if n_faces == 0:
        return np.zeros(0, dtype=bool), np.full(0, -1, dtype=np.int32)

    adj = _face_adjacency(tris)
    boundary_verts = _boundary_vertex_set(tris)
    # Seed fringe = faces that touch mesh boundary (cervical open rim).
    dist = np.full(n_faces, -1, dtype=np.int32)
    from collections import deque

    q: deque[int] = deque()
    for fi, (a, b, c) in enumerate(tris.tolist()):
        if a in boundary_verts or b in boundary_verts or c in boundary_verts:
            dist[fi] = 0
            q.append(fi)
    while q:
        fi = q.popleft()
        for nj in adj[fi]:
            if dist[nj] >= 0:
                continue
            dist[nj] = dist[fi] + 1
            q.append(nj)

    # Faces never reached stay as deep core (closed pockets) — treat as high dist.
    unreachable = dist < 0
    if np.any(unreachable):
        dist[unreachable] = int(np.max(dist)) + 2 if np.any(dist >= 0) else int(erosion_rings) + 1

    core = dist >= int(erosion_rings)
    if not np.any(core):
        # Fallback: keep top half by distance.
        threshold = int(np.median(dist)) if n_faces else 0
        core = dist >= threshold
    if not np.any(core):
        core = np.ones(n_faces, dtype=bool)
    return core, dist


def classify_and_propagate(
    vertices: np.ndarray,
    faces: np.ndarray,
    core_mask: np.ndarray,
    *,
    max_normal_angle_deg: float = 55.0,
    max_core_distance_mm: float = 2.8,
    neighbor_tooth_points: np.ndarray | None = None,
    min_neighbor_clearance_mm: float = 0.35,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Grow reliable surface from the core where normal/distance continuity is acceptable.
    Reject interdental garbage, spikes, and high-angle discontinuities.
    """
    tris = np.asarray(faces, dtype=np.int64)
    n_faces = len(tris)
    keep = np.asarray(core_mask, dtype=bool).copy()
    if n_faces == 0:
        return keep, {"kept": 0, "rejected": 0, "core": 0}

    normals = _face_normals(vertices, faces)
    centroids = _face_centroids(vertices, faces)
    adj = _face_adjacency(tris)
    cos_thresh = float(np.cos(np.deg2rad(max_normal_angle_deg)))

    core_centroids = centroids[keep]
    from scipy.spatial import cKDTree

    core_tree = cKDTree(core_centroids) if len(core_centroids) else None
    neighbor_tree = None
    if neighbor_tooth_points is not None and len(neighbor_tooth_points) > 0:
        neighbor_tree = cKDTree(np.asarray(neighbor_tooth_points, dtype=np.float64))

    # BFS grow from core.
    from collections import deque

    q: deque[int] = deque(np.flatnonzero(keep).tolist())
    visited = keep.copy()
    rejected = 0
    while q:
        fi = q.popleft()
        for nj in adj[fi]:
            if visited[nj]:
                continue
            visited[nj] = True
            # Normal continuity vs parent face
            if float(np.dot(normals[fi], normals[nj])) < cos_thresh:
                rejected += 1
                continue
            # Distance to reliable core
            if core_tree is not None:
                d, _ = core_tree.query(centroids[nj], k=1)
                if float(d) > float(max_core_distance_mm):
                    rejected += 1
                    continue
            # Reject faces that invade neighboring tooth clearance
            if neighbor_tree is not None:
                dn, _ = neighbor_tree.query(centroids[nj], k=1)
                if float(dn) < float(min_neighbor_clearance_mm):
                    rejected += 1
                    continue
            keep[nj] = True
            q.append(nj)

    # Always keep core even if grow rejected everything else.
    keep |= np.asarray(core_mask, dtype=bool)
    stats = {
        "core": int(np.count_nonzero(core_mask)),
        "kept": int(np.count_nonzero(keep)),
        "rejected": int(rejected) + int(n_faces - np.count_nonzero(keep)),
    }
    return keep, stats


def _reindex(vertices: np.ndarray, faces: np.ndarray, face_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tris = np.asarray(faces, dtype=np.int64)[np.asarray(face_mask, dtype=bool)]
    if len(tris) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
        )
    used = np.unique(tris.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in tris.tolist()],
        dtype=np.int64,
    )
    return np.asarray(vertices, dtype=np.float64)[used], local_f


def _project_preserve_core(
    out_vertices: np.ndarray,
    source_vertices: np.ndarray,
    core_source_vertices: np.ndarray,
    *,
    core_blend: float = 0.92,
    fringe_blend: float = 0.55,
    core_radius_mm: float = 1.2,
) -> np.ndarray:
    """Blend remeshed vertices toward source; stronger lock near reliable core."""
    from scipy.spatial import cKDTree

    if len(out_vertices) == 0 or len(source_vertices) == 0:
        return out_vertices
    src_tree = cKDTree(source_vertices)
    dists, idxs = src_tree.query(out_vertices, k=1)
    projected = source_vertices[np.asarray(idxs, dtype=np.int64)]
    if len(core_source_vertices) == 0:
        blend = float(fringe_blend)
        return (1.0 - blend) * out_vertices + blend * projected
    core_tree = cKDTree(core_source_vertices)
    core_d, _ = core_tree.query(out_vertices, k=1)
    # Weight: near core → core_blend; far → fringe_blend
    t = np.clip(np.asarray(core_d, dtype=np.float64) / max(1e-6, core_radius_mm), 0.0, 1.0)
    w = (1.0 - t) * float(core_blend) + t * float(fringe_blend)
    w = w.reshape(-1, 1)
    return (1.0 - w) * out_vertices + w * projected


def _extract_cervical_polyline(
    vertices: np.ndarray,
    faces: np.ndarray,
    doctor_loop: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Prefer doctor/source cervical loop; else largest open boundary of tooth mesh."""
    if doctor_loop is not None and len(doctor_loop) >= 8:
        return np.asarray(doctor_loop, dtype=np.float64)

    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    try:
        edges = mesh.edges_sorted
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if len(boundary) < 8:
            return np.zeros((0, 3), dtype=np.float64)
        adj: dict[int, list[int]] = {}
        for a, b in boundary:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
        start = min(adj.keys())
        loop = [start]
        prev = -1
        cur = start
        for _ in range(len(adj) + 2):
            nbrs = [n for n in adj.get(cur, []) if n != prev]
            if not nbrs:
                break
            nxt = min(nbrs)
            if nxt == start:
                break
            loop.append(nxt)
            prev, cur = cur, nxt
        if len(loop) < 8:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(mesh.vertices[np.asarray(loop, dtype=np.int64)], dtype=np.float64)
    except Exception:
        return np.zeros((0, 3), dtype=np.float64)


def augment_crown(
    *,
    instance_id: int,
    vertices: np.ndarray,
    faces: np.ndarray,
    doctor_loop: Sequence[Sequence[float]] | None = None,
    neighbor_tooth_points: np.ndarray | None = None,
    erosion_rings: int = 3,
    target_edge_len: float = 0.24,
    case_id: str = "",
    source_scan_sha256: str = "",
    parent_boundary_fingerprint: str = "",
) -> CrownAugmentationResult:
    """
    Build a cleaner presentation crown:
      reliable core → artifact reject → constrained remesh → core-locked projection.
    Does NOT globally smooth anatomy.
    """
    t0 = time.perf_counter()
    src_v = np.asarray(vertices, dtype=np.float64)
    src_f = np.asarray(faces, dtype=np.int64)
    be_before = _boundary_edge_count(src_f)

    core_mask, dist = extract_reliable_crown_core(src_v, src_f, erosion_rings=erosion_rings)
    keep_mask, class_stats = classify_and_propagate(
        src_v,
        src_f,
        core_mask,
        neighbor_tooth_points=neighbor_tooth_points,
    )
    local_v, local_f = _reindex(src_v, src_f, keep_mask)
    rejected = int(len(src_f) - len(local_f))

    core_v, _core_f = _reindex(src_v, src_f, core_mask)

    remesh_stats: dict[str, Any] = {"ok": False, "skipped": True}
    out_v, out_f = local_v, local_f
    try:
        from engines.reconstruction.meshlib_presentation import (
            meshlib_available,
            remesh_source_constrained,
        )

        if meshlib_available() and len(local_f) >= 20:
            # Mild remesh; anatomy locked via core projection afterward.
            remesh_v, remesh_f, remesh_stats = remesh_source_constrained(
                local_v,
                local_f,
                target_edge_len=float(target_edge_len),
                relax_iters=1,
                project=True,
                fill_small_holes=True,
                max_hole_edges=500,
            )
            out_v = _project_preserve_core(
                remesh_v,
                local_v,
                core_v,
                core_blend=0.95,
                fringe_blend=0.65,
                core_radius_mm=1.4,
            )
            out_f = remesh_f
    except Exception as error:
        remesh_stats = {"ok": False, "error": str(error)}

    loop = _extract_cervical_polyline(out_v, out_f, doctor_loop=doctor_loop)
    # Project doctor loop onto augmented crown when available.
    if len(loop) >= 8 and len(out_v) > 0:
        from scipy.spatial import cKDTree

        tree = cKDTree(out_v)
        _, idxs = tree.query(loop, k=1)
        loop = out_v[np.asarray(idxs, dtype=np.int64)]

    provenance = {
        "source_case_id": case_id,
        "source_scan_hash": source_scan_sha256,
        "source_tooth_instance": int(instance_id),
        "parent_boundary": parent_boundary_fingerprint or None,
        "reconstruction_method": METHOD,
        "method_version": METHOD_VERSION,
        "library": remesh_stats.get("library", "numpy+scipy"),
        "library_version": remesh_stats.get("method_version"),
        "parameters": {
            "erosion_rings": int(erosion_rings),
            "target_edge_len": float(target_edge_len),
        },
        "presentation_only": True,
        "observed_anatomy": False,
        "clinical_surface": False,
        "geometry_delta": {
            "source_faces": int(len(src_f)),
            "kept_faces_pre_remesh": int(len(local_f)),
            "output_faces": int(len(out_f)),
            "rejected_faces": rejected,
            "core_faces": int(np.count_nonzero(core_mask)),
        },
        "validation_status": "AUGMENTED_PRESENTATION",
    }
    stats = {
        **class_stats,
        "boundary_edges_before": be_before,
        "boundary_edges_after": _boundary_edge_count(out_f),
        "erosion_rings": int(erosion_rings),
        "mean_core_ring_dist": float(np.mean(dist[core_mask])) if np.any(core_mask) else None,
        "remesh": remesh_stats,
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return CrownAugmentationResult(
        instance_id=int(instance_id),
        vertices=out_v,
        faces=out_f,
        core_face_count=int(np.count_nonzero(core_mask)),
        rejected_face_count=rejected,
        cervical_loop=loop,
        stats=stats,
        provenance=provenance,
    )
