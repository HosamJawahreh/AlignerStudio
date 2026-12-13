"""Cervical loop engine: closed, ordered, equalized, source-constrained."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

METHOD = "r12_cervical_loop_engine"
METHOD_VERSION = "1.0.0"
DEFAULT_SAMPLES = 64


@dataclass(frozen=True)
class NormalizedCervicalLoop:
    instance_id: int
    points: np.ndarray  # (N, 3)
    perimeter: float
    sample_count: int
    source_projection_rmse: float
    accepted: bool
    reject_reason: str
    provenance: dict[str, Any]


def _resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3 or count < 8:
        return pts
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-9:
        return pts[:count] if len(pts) >= count else pts
    samples = np.linspace(0.0, total, int(count), endpoint=False)
    out = []
    for s in samples:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = max(0, min(k, len(pts) - 1))
        t = (s - cum[k]) / max(1e-9, seg[k])
        out.append((1.0 - t) * closed[k] + t * closed[k + 1])
    return np.asarray(out, dtype=np.float64)


def _circular_smooth(points: np.ndarray, passes: int = 6) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).copy()
    n = len(pts)
    if n < 4:
        return pts
    for _ in range(max(0, passes)):
        nxt = pts.copy()
        for i in range(n):
            nxt[i] = 0.2 * pts[(i - 1) % n] + 0.6 * pts[i] + 0.2 * pts[(i + 1) % n]
        pts = nxt
    return pts


def _orient_loop_buccal_start(points: np.ndarray, arch_center: np.ndarray) -> np.ndarray:
    """Rotate loop indexing so index 0 is the farthest (buccal) from arch center."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts
    center = np.asarray(arch_center, dtype=np.float64)
    d = np.linalg.norm(pts[:, :2] - center[:2], axis=1)
    start = int(np.argmax(d))
    return np.concatenate([pts[start:], pts[:start]], axis=0)


def _project_to_surface(
    points: np.ndarray, surface_vertices: np.ndarray
) -> tuple[np.ndarray, float]:
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0 or len(surface_vertices) == 0:
        return pts, 0.0
    tree = cKDTree(np.asarray(surface_vertices, dtype=np.float64))
    dists, idxs = tree.query(pts, k=1)
    projected = np.asarray(surface_vertices, dtype=np.float64)[np.asarray(idxs, dtype=np.int64)]
    rmse = float(np.sqrt(np.mean(np.asarray(dists, dtype=np.float64) ** 2)))
    return projected, rmse


def _avoid_neighbor_overlap(
    points: np.ndarray,
    neighbor_loops: Sequence[np.ndarray],
    *,
    min_clearance_mm: float = 0.25,
) -> np.ndarray:
    """Nudge loop points away from neighboring cervical loops (presentation)."""
    pts = np.asarray(points, dtype=np.float64).copy()
    if len(pts) == 0 or not neighbor_loops:
        return pts
    from scipy.spatial import cKDTree

    for neigh in neighbor_loops:
        npts = np.asarray(neigh, dtype=np.float64)
        if len(npts) < 4:
            continue
        tree = cKDTree(npts)
        dists, idxs = tree.query(pts, k=1)
        for i, (d, j) in enumerate(zip(dists, idxs)):
            if float(d) >= float(min_clearance_mm):
                continue
            direction = pts[i] - npts[int(j)]
            norm = float(np.linalg.norm(direction))
            if norm < 1e-9:
                # Push away from neighbor centroid.
                direction = pts[i] - npts.mean(axis=0)
                norm = float(np.linalg.norm(direction))
            if norm < 1e-9:
                continue
            push = (float(min_clearance_mm) - float(d) + 0.05) * (direction / norm)
            pts[i] = pts[i] + push
    return pts


def normalize_cervical_loop(
    *,
    instance_id: int,
    loop_points: Sequence[Sequence[float]] | np.ndarray,
    crown_vertices: np.ndarray,
    arch_center: np.ndarray,
    neighbor_loops: Sequence[np.ndarray] | None = None,
    sample_count: int = DEFAULT_SAMPLES,
    smooth_passes: int = 8,
    case_id: str = "",
    source_scan_sha256: str = "",
    parent_boundary_fingerprint: str = "",
) -> NormalizedCervicalLoop:
    """
    Produce a closed, ordered, equalized cervical loop projected onto the
    reconstructed crown and separated from neighbors.
    """
    pts = np.asarray(loop_points, dtype=np.float64)
    if len(pts) < 8:
        return NormalizedCervicalLoop(
            instance_id=int(instance_id),
            points=pts,
            perimeter=0.0,
            sample_count=int(len(pts)),
            source_projection_rmse=0.0,
            accepted=False,
            reject_reason="too_few_points",
            provenance={
                "reconstruction_method": METHOD,
                "method_version": METHOD_VERSION,
                "presentation_only": True,
            },
        )

    pts = _resample_closed(pts, int(sample_count))
    pts = _circular_smooth(pts, passes=int(smooth_passes))
    pts = _orient_loop_buccal_start(pts, arch_center)
    pts, rmse = _project_to_surface(pts, crown_vertices)
    if neighbor_loops:
        pts = _avoid_neighbor_overlap(pts, neighbor_loops)
        pts, rmse2 = _project_to_surface(pts, crown_vertices)
        rmse = max(rmse, rmse2)
    pts = _circular_smooth(pts, passes=2)
    pts, rmse3 = _project_to_surface(pts, crown_vertices)
    rmse = max(rmse, rmse3)

    closed = np.vstack([pts, pts[:1]])
    perimeter = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
    accepted = perimeter > 1.0 and len(pts) >= 12 and rmse < 1.5
    provenance = {
        "source_case_id": case_id,
        "source_scan_hash": source_scan_sha256,
        "source_tooth_instance": int(instance_id),
        "parent_boundary": parent_boundary_fingerprint or None,
        "reconstruction_method": METHOD,
        "method_version": METHOD_VERSION,
        "parameters": {"sample_count": int(sample_count), "smooth_passes": int(smooth_passes)},
        "presentation_only": True,
        "observed_anatomy": False,
        "clinical_surface": False,
        "validation_status": "NORMALIZED_LOOP" if accepted else "REJECTED",
    }
    return NormalizedCervicalLoop(
        instance_id=int(instance_id),
        points=pts,
        perimeter=perimeter,
        sample_count=int(len(pts)),
        source_projection_rmse=float(rmse),
        accepted=accepted,
        reject_reason="" if accepted else "normalization_failed",
        provenance=provenance,
    )


def order_loops_along_arch(
    loops: Sequence[NormalizedCervicalLoop],
    arch_center: np.ndarray,
) -> list[NormalizedCervicalLoop]:
    """Sort accepted loops by angle around arch center (deterministic)."""
    center = np.asarray(arch_center, dtype=np.float64)

    def angle(loop: NormalizedCervicalLoop) -> float:
        c = loop.points.mean(axis=0)
        return float(np.arctan2(c[1] - center[1], c[0] - center[0]))

    accepted = [L for L in loops if L.accepted and len(L.points) >= 8]
    return sorted(accepted, key=angle)
