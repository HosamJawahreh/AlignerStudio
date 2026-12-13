"""Cervical boundary reconstruction for presentation CAD (not segmentation truth)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class CervicalLoopResult:
    accepted: bool
    reject_reason: str
    polyline: tuple[tuple[float, float, float], ...]
    perimeter: float
    truth: str


def _boundary_ordered_loop(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Return ordered unique boundary vertex indices for the largest loop."""
    try:
        edges = mesh.edges_sorted
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if len(boundary) < 8:
            return None
        # Build adjacency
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
                loop.append(nxt)
                break
            loop.append(nxt)
            prev, cur = cur, nxt
        if len(loop) < 8 or loop[0] != loop[-1]:
            return None
        return np.asarray(loop[:-1], dtype=np.int64)
    except Exception:
        return None


def reconstruct_cervical_loop(
    tooth_vertices: np.ndarray,
    tooth_faces: np.ndarray,
    *,
    smooth_passes: int = 6,
) -> CervicalLoopResult:
    """Build a smoothed cervical loop on the tooth mesh (presentation).

    Does not invent clinical landmarks. If topology is insufficient, reject.
    """
    mesh = trimesh.Trimesh(
        vertices=np.asarray(tooth_vertices, dtype=np.float64),
        faces=np.asarray(tooth_faces, dtype=np.int64),
        process=False,
    )
    if mesh.is_empty:
        return CervicalLoopResult(False, "empty_tooth", (), 0.0, "PRESENTATION_ONLY")
    idxs = _boundary_ordered_loop(mesh)
    if idxs is None:
        return CervicalLoopResult(
            False, "no_consistent_boundary_loop", (), 0.0, "PRESENTATION_ONLY"
        )
    pts = mesh.vertices[idxs].copy()
    base_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    base_len += float(np.linalg.norm(pts[0] - pts[-1]))
    # Circular moving-average smooth in place (presentation)
    for _ in range(max(0, smooth_passes)):
        nxt = pts.copy()
        n = len(pts)
        for i in range(n):
            nxt[i] = 0.25 * pts[(i - 1) % n] + 0.5 * pts[i] + 0.25 * pts[(i + 1) % n]
        pts = nxt
    # Project smoothed points back onto tooth surface
    try:
        closest, _d, _ = trimesh.proximity.closest_point(mesh, pts)
        pts = np.asarray(closest, dtype=np.float64)
    except Exception:
        pass
    new_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    new_len += float(np.linalg.norm(pts[0] - pts[-1]))
    if base_len > 1e-6:
        ratio = new_len / base_len
        if ratio < 0.5 or ratio > 1.8:
            return CervicalLoopResult(
                False,
                "abnormal_perimeter_change",
                (),
                new_len,
                "PRESENTATION_ONLY",
            )
    poly = tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts)
    return CervicalLoopResult(
        True,
        "",
        poly,
        new_len,
        "PRESENTATION_ONLY",
    )
