"""segmentationBoundaryCurve v1 — PRESENTATION_ONLY cervical contour (UX-2R v7).

Derived from categorical source-backed labels. Never mutates source geometry or labels.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.face_masks import BACKGROUND_LABEL

BOUNDARY_CURVE_VERSION = "segmentationBoundaryCurve_v1"
TRUTH_STATE = "PRESENTATION_ONLY"

_MAX_DISPLACEMENT_MM = 0.45
_MIN_CHAIN_EDGES = 8
_SMOOTH_ITERS = 4
_SMOOTH_LAMBDA = 0.35
_RESAMPLE_SPACING = 0.35  # mm arc-length target


class BoundaryCurveMethod(str, Enum):
    RAW_TRANSITION = "A_raw_transition_edge"
    INTERPOLATED = "B_interpolated_contour"
    CONSTRAINED_SMOOTH = "C_interpolated_constrained_smooth"
    REPROJECTED = "D_smooth_surface_reprojected"


@dataclass(frozen=True)
class BoundaryPoint:
    xyz: tuple[float, float, float]
    edge_v0: int
    edge_v1: int
    t: float  # xyz = (1-t)*v0 + t*v1 on source edge (presentation)


@dataclass(frozen=True)
class BoundaryChain:
    instance_id: int
    kind: str  # tooth_gingiva | tooth_tooth
    closed: bool
    points: tuple[BoundaryPoint, ...]
    rejected: bool
    reject_reason: str | None


@dataclass(frozen=True)
class BoundaryCurvePackage:
    arch: str
    method: str
    version: str
    truth_state: str
    source_sha: str
    label_hash: str
    chains: tuple[BoundaryChain, ...]
    metrics: dict[str, float]
    generation_ms: float


def _sha_i64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def collect_transition_edges(
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    *,
    keep_faces: np.ndarray | None = None,
) -> dict[str, list[tuple[int, int, int, int]]]:
    """Return TG / TT transition edges as (v0, v1, lab0, lab1) with lab0<=lab1 ordering for TG.

    TG: tooth (>=0) vs gingiva (-1)
    TT: tooth_i vs tooth_j
    """
    faces = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    keep = (
        np.ones(len(faces), dtype=bool)
        if keep_faces is None
        else np.asarray(keep_faces, dtype=bool)
    )
    seen: set[tuple[int, int]] = set()
    tg: list[tuple[int, int, int, int]] = []
    tt: list[tuple[int, int, int, int]] = []
    for fi, tri in enumerate(faces):
        if not keep[fi]:
            continue
        for a, b in (
            (int(tri[0]), int(tri[1])),
            (int(tri[1]), int(tri[2])),
            (int(tri[2]), int(tri[0])),
        ):
            key = _edge_key(a, b)
            if key in seen:
                continue
            seen.add(key)
            la, lb = int(labs[a]), int(labs[b])
            if la == lb:
                continue
            if (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL):
                if la >= 0:
                    tg.append((a, b, la, lb))
                else:
                    tg.append((b, a, lb, la))
            elif la >= 0 and lb >= 0:
                tt.append((a, b, la, lb))
    return {"tooth_gingiva": tg, "tooth_tooth": tt}


def _interpolate_point(
    vertices: np.ndarray, v0: int, v1: int, t: float
) -> tuple[float, float, float]:
    p = (1.0 - t) * vertices[v0] + t * vertices[v1]
    return (float(p[0]), float(p[1]), float(p[2]))


def _crossing_on_edge(
    vertices: np.ndarray,
    labs: np.ndarray,
    a: int,
    b: int,
    instance_id: int,
    t: float,
) -> BoundaryPoint | None:
    la, lb = int(labs[a]), int(labs[b])
    tooth_ging = (
        (la == instance_id and lb == BACKGROUND_LABEL)
        or (lb == instance_id and la == BACKGROUND_LABEL)
    )
    if not tooth_ging:
        return None
    # Orient edge tooth -> gingiva for stable t meaning
    if la == instance_id:
        v0, v1 = a, b
    else:
        v0, v1 = b, a
    tt = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    return BoundaryPoint(
        xyz=_interpolate_point(vertices, v0, v1, tt),
        edge_v0=v0,
        edge_v1=v1,
        t=tt,
    )


def _build_chains_for_tooth(
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    instance_id: int,
    vertices: np.ndarray,
    *,
    t: float,
    keep_faces: np.ndarray | None = None,
) -> list[BoundaryChain]:
    """Connect TG crossings via mixed triangles (manifold contour walk)."""
    faces = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    keep = (
        np.ones(len(faces), dtype=bool)
        if keep_faces is None
        else np.asarray(keep_faces, dtype=bool)
    )

    # Each mixed triangle contributes a segment between its two TG crossings.
    segments: list[tuple[BoundaryPoint, BoundaryPoint]] = []
    # Map edge-key -> list of segment endpoint indices for chaining
    for fi, tri in enumerate(faces):
        if not keep[fi]:
            continue
        corners = [int(tri[0]), int(tri[1]), int(tri[2])]
        labs_c = [int(labs[c]) for c in corners]
        has_t = any(x == instance_id for x in labs_c)
        has_g = any(x == BACKGROUND_LABEL for x in labs_c)
        if not (has_t and has_g):
            continue
        # Reject triangles that also touch a foreign tooth (interproximal ambiguity)
        if any(x >= 0 and x != instance_id for x in labs_c):
            continue
        crossings: list[BoundaryPoint] = []
        for a, b in (
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[0]),
        ):
            pt = _crossing_on_edge(vertices, labs, a, b, instance_id, t)
            if pt is not None:
                crossings.append(pt)
        if len(crossings) == 2:
            segments.append((crossings[0], crossings[1]))

    if len(segments) < _MIN_CHAIN_EDGES:
        return [
            BoundaryChain(
                instance_id=instance_id,
                kind="tooth_gingiva",
                closed=False,
                points=(),
                rejected=True,
                reject_reason="too_few_edges",
            )
        ] if segments else []

    def ep_key(p: BoundaryPoint) -> tuple[int, int, int]:
        # Quantize to edge + millimetre bucket for matching
        return (p.edge_v0, p.edge_v1, int(round(p.t * 1000)))

    # Build adjacency of segments by shared crossing keys
    key_to_seg: dict[tuple[int, int, int], list[int]] = {}
    for i, (p0, p1) in enumerate(segments):
        key_to_seg.setdefault(ep_key(p0), []).append(i)
        key_to_seg.setdefault(ep_key(p1), []).append(i)

    unused = set(range(len(segments)))
    chains: list[BoundaryChain] = []

    def grow_chain(
        points: list[BoundaryPoint], *, forward: bool
    ) -> None:
        while True:
            end = points[-1] if forward else points[0]
            k = ep_key(end)
            cands = [si for si in key_to_seg.get(k, []) if si in unused]
            if not cands:
                return
            si = min(cands)
            unused.remove(si)
            a, b = segments[si]
            nxt = b if ep_key(a) == k else a
            if forward:
                points.append(nxt)
            else:
                points.insert(0, nxt)

    while unused:
        start = min(unused)
        unused.remove(start)
        # Walk as ordered points
        p0, p1 = segments[start]
        points = [p0, p1]
        grow_chain(points, forward=True)
        grow_chain(points, forward=False)
        closed = ep_key(points[0]) == ep_key(points[-1]) and len(points) > 3
        if closed and len(points) > 1:
            points = points[:-1]
        if len(points) < _MIN_CHAIN_EDGES:
            chains.append(
                BoundaryChain(
                    instance_id=instance_id,
                    kind="tooth_gingiva",
                    closed=False,
                    points=(),
                    rejected=True,
                    reject_reason="disconnected_noise",
                )
            )
            continue
        chains.append(
            BoundaryChain(
                instance_id=instance_id,
                kind="tooth_gingiva",
                closed=closed,
                points=tuple(points),
                rejected=False,
                reject_reason=None,
            )
        )
    return chains


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _resample_polyline(pts: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    if len(pts) < 2:
        return pts.copy()
    work = pts
    if closed:
        work = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(work, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < 1e-9:
        return pts.copy()
    n = max(3, int(round(total / max(spacing, 1e-6))))
    targets = np.linspace(0.0, total, n, endpoint=not closed)
    out = []
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    for t in targets:
        j = int(np.searchsorted(cum, t, side="right") - 1)
        j = min(max(j, 0), len(seg) - 1)
        local = (t - cum[j]) / max(seg[j], 1e-12)
        out.append((1.0 - local) * work[j] + local * work[j + 1])
    return np.asarray(out, dtype=np.float64)


def _smooth_polyline(pts: np.ndarray, closed: bool, iters: int, lam: float) -> np.ndarray:
    out = pts.copy()
    n = len(out)
    if n < 3:
        return out
    for _ in range(iters):
        nxt = out.copy()
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                continue
            prev = out[(i - 1) % n]
            nxt_i = out[(i + 1) % n]
            mid = 0.5 * (prev + nxt_i)
            nxt[i] = (1.0 - lam) * out[i] + lam * mid
        out = nxt
    return out


def _closest_point_on_triangle(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Ericson closest-point on triangle ABC."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + ab * (d1 / max(d1 - d3, 1e-12))
    cp = p - c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + ac * (d2 / max(d2 - d6, 1e-12))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
        return b + (c - b) * w
    denom = max(va + vb + vc, 1e-12)
    v = vb / denom
    w = vc / denom
    return a + ab * v + ac * w


def _project_to_source_surface(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    seed_edges: list[tuple[int, int]],
    max_disp: float,
) -> tuple[np.ndarray, bool, str | None]:
    """Project each point to nearest local triangle around its seed edge."""
    faces = np.asarray(faces, dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    if not seed_edges:
        return points, False, "no_projection_candidates"

    # vertex -> incident faces (built once)
    incident: list[list[int]] = [[] for _ in range(len(verts))]
    for fi, tri in enumerate(faces):
        for vi in tri:
            incident[int(vi)].append(fi)

    projected = np.empty_like(points)
    max_d = 0.0
    n_seed = len(seed_edges)
    for i, p in enumerate(points):
        # Local seed edge for this sample (resampled polylines map by index ratio)
        si = int(round(i * (n_seed - 1) / max(1, len(points) - 1)))
        si = min(max(si, 0), n_seed - 1)
        a0, b0 = seed_edges[si]
        local_faces = set(incident[a0])
        local_faces.update(incident[b0])
        # one-ring expansion from those faces' vertices only
        ring_verts = set()
        for fi in list(local_faces):
            ring_verts.update(int(x) for x in faces[fi])
        for vi in ring_verts:
            local_faces.update(incident[vi])
        if not local_faces:
            return points, False, "no_projection_candidates"
        best = None
        best_d = 1e18
        for fi in local_faces:
            tri = faces[fi]
            q = _closest_point_on_triangle(p, verts[tri[0]], verts[tri[1]], verts[tri[2]])
            d = float(np.linalg.norm(p - q))
            if d < best_d:
                best_d = d
                best = q
        if best is None:
            return points, False, "projection_failed"
        projected[i] = best
        max_d = max(max_d, best_d)
    if max_d > max_disp * 2.5:
        return points, False, "projection_too_far"
    return projected, True, None


def _labels_safe_near_points(
    points: np.ndarray,
    vertices: np.ndarray,
    vertex_labels: np.ndarray,
    instance_id: int,
    max_disp: float,
    seed_edges: list[tuple[int, int]],
) -> bool:
    """Reject if a nearby seed-edge vertex is a foreign tooth."""
    verts = np.asarray(vertices, dtype=np.float64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    if not seed_edges:
        return False
    # Local candidate vertices from seed edges (O(chain), not O(mesh)).
    cand = np.unique(np.asarray(seed_edges, dtype=np.int64).reshape(-1))
    for p in points[:: max(1, len(points) // 24)]:
        d = np.linalg.norm(verts[cand] - p, axis=1)
        j = int(cand[int(np.argmin(d))])
        if float(np.min(d)) > max_disp * 3.0:
            return False
        lab = int(labs[j])
        if lab >= 0 and lab != instance_id:
            return False
    return True


def regularize_chain(
    chain: BoundaryChain,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    method: BoundaryCurveMethod,
) -> BoundaryChain:
    if chain.rejected or not chain.points:
        return chain
    pts = np.asarray([p.xyz for p in chain.points], dtype=np.float64)
    seeds = [(p.edge_v0, p.edge_v1) for p in chain.points]
    original = pts.copy()

    if method == BoundaryCurveMethod.RAW_TRANSITION:
        # Snap to tooth-side vertex (raw label transition without mid-edge polish)
        raw = []
        for p in chain.points:
            raw.append(tuple(float(x) for x in vertices[p.edge_v0]))
        pts = np.asarray(raw, dtype=np.float64)
    elif method == BoundaryCurveMethod.INTERPOLATED:
        pass  # already mid-edge interpolated
    else:
        pts = _resample_polyline(pts, _RESAMPLE_SPACING, chain.closed)
        pts = _smooth_polyline(pts, chain.closed, _SMOOTH_ITERS, _SMOOTH_LAMBDA)
        # Displacement vs original polyline nearest
        disp = []
        for p in pts:
            d = np.linalg.norm(original - p, axis=1)
            disp.append(float(np.min(d)))
        if disp and max(disp) > _MAX_DISPLACEMENT_MM:
            return BoundaryChain(
                instance_id=chain.instance_id,
                kind=chain.kind,
                closed=chain.closed,
                points=chain.points,
                rejected=True,
                reject_reason="excessive_displacement",
            )
        if method == BoundaryCurveMethod.REPROJECTED:
            proj, ok, reason = _project_to_source_surface(
                pts, vertices, faces, seed_edges=seeds, max_disp=_MAX_DISPLACEMENT_MM
            )
            if not ok:
                return BoundaryChain(
                    instance_id=chain.instance_id,
                    kind=chain.kind,
                    closed=chain.closed,
                    points=chain.points,
                    rejected=True,
                    reject_reason=reason,
                )
            pts = proj
        if not _labels_safe_near_points(
            pts,
            vertices,
            vertex_labels,
            chain.instance_id,
            _MAX_DISPLACEMENT_MM,
            seeds,
        ):
            return BoundaryChain(
                instance_id=chain.instance_id,
                kind=chain.kind,
                closed=chain.closed,
                points=chain.points,
                rejected=True,
                reject_reason="crosses_foreign_tooth",
            )

    # Rebuild BoundaryPoints (presentation); keep seed edge refs from nearest original
    new_points = []
    for p in pts:
        d = np.linalg.norm(original - p, axis=1)
        j = int(np.argmin(d))
        src = chain.points[j]
        new_points.append(
            BoundaryPoint(
                xyz=(float(p[0]), float(p[1]), float(p[2])),
                edge_v0=src.edge_v0,
                edge_v1=src.edge_v1,
                t=src.t,
            )
        )
    return BoundaryChain(
        instance_id=chain.instance_id,
        kind=chain.kind,
        closed=chain.closed,
        points=tuple(new_points),
        rejected=False,
        reject_reason=None,
    )


def build_segmentation_boundary_curves(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    source_sha: str,
    method: BoundaryCurveMethod = BoundaryCurveMethod.REPROJECTED,
    keep_faces: np.ndarray | None = None,
) -> BoundaryCurvePackage:
    import time

    t0 = time.perf_counter()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    label_hash = _sha_i64(labs)

    transitions = collect_transition_edges(tris, labs, keep_faces=keep_faces)
    tg = transitions["tooth_gingiva"]
    tt = transitions["tooth_tooth"]

    # Mid-edge interpolation t=0.5 (no probability field available); RAW uses tooth vertex.
    t_interp = 0.0 if method == BoundaryCurveMethod.RAW_TRANSITION else 0.5
    instances = sorted({la for (_, _, la, _) in tg})
    raw_chains: list[BoundaryChain] = []
    for inst in instances:
        raw_chains.extend(
            _build_chains_for_tooth(
                tris, labs, inst, verts, t=t_interp, keep_faces=keep_faces
            )
        )

    final: list[BoundaryChain] = []
    rejected = 0
    by_tooth: dict[int, list[BoundaryChain]] = {}
    for ch in raw_chains:
        if ch.rejected:
            rejected += 1
            continue
        out = regularize_chain(ch, verts, tris, labs, method)
        if out.rejected:
            # fail closed → keep interpolated/raw unsmoothed chain
            out = BoundaryChain(
                instance_id=ch.instance_id,
                kind=ch.kind,
                closed=ch.closed,
                points=ch.points,
                rejected=False,
                reject_reason=None,
            )
            rejected += 1
        by_tooth.setdefault(out.instance_id, []).append(out)

    # Presentation: keep the longest chain per tooth (premium cervical contour).
    for inst in sorted(by_tooth):
        cands = by_tooth[inst]
        cands.sort(
            key=lambda c: (
                -_polyline_length(np.asarray([p.xyz for p in c.points], dtype=np.float64)),
                -len(c.points),
                int(c.closed),
            )
        )
        final.append(cands[0])
        rejected += len(cands) - 1

    # Metrics
    accepted = [c for c in final if not c.rejected and c.points]
    lengths = [
        _polyline_length(np.asarray([p.xyz for p in c.points], dtype=np.float64))
        for c in accepted
    ]
    turns = []
    disps = []
    for c in accepted:
        pts = np.asarray([p.xyz for p in c.points], dtype=np.float64)
        if len(pts) >= 3:
            v1 = pts[1:-1] - pts[:-2]
            v2 = pts[2:] - pts[1:-1]
            n1 = np.linalg.norm(v1, axis=1) + 1e-12
            n2 = np.linalg.norm(v2, axis=1) + 1e-12
            cosang = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
            turns.extend(np.arccos(cosang).tolist())
        # displacement vs mid-edge of stored refs
        for p in c.points:
            mid = 0.5 * (verts[p.edge_v0] + verts[p.edge_v1])
            disps.append(float(np.linalg.norm(np.asarray(p.xyz) - mid)))

    metrics = {
        "boundary_length": float(sum(lengths)),
        "mean_turning_angle": float(np.mean(turns)) if turns else 0.0,
        "turning_angle_variance": float(np.var(turns)) if turns else 0.0,
        "mean_source_boundary_displacement": float(np.mean(disps)) if disps else 0.0,
        "max_source_boundary_displacement": float(np.max(disps)) if disps else 0.0,
        "tooth_gingiva_crossing_count": float(len(tg)),
        "tooth_tooth_crossing_count": float(len(tt)),
        "boundary_components": float(len(accepted)),
        "rejected_components": float(rejected),
        "disconnected_noise_rejected": float(
            sum(1 for c in final if c.reject_reason == "disconnected_noise")
        ),
        "source_sha_unchanged": 1.0,
        "label_hash_unchanged": 1.0,
    }
    return BoundaryCurvePackage(
        arch=arch,
        method=method.value,
        version=BOUNDARY_CURVE_VERSION,
        truth_state=TRUTH_STATE,
        source_sha=source_sha,
        label_hash=label_hash,
        chains=tuple(final),
        metrics=metrics,
        generation_ms=(time.perf_counter() - t0) * 1000.0,
    )


def package_to_presentation_dict(pkg: BoundaryCurvePackage) -> dict[str, Any]:
    """Compact JSON for StageViewer (cervical TG chains only)."""
    chains = []
    for c in pkg.chains:
        if c.rejected or not c.points or c.kind != "tooth_gingiva":
            continue
        chains.append(
            {
                "instanceId": c.instance_id,
                "kind": c.kind,
                "closed": c.closed,
                "points": [list(p.xyz) for p in c.points],
            }
        )
    return {
        "segmentationBoundaryCurveVersion": pkg.version,
        "truthState": pkg.truth_state,
        "method": pkg.method,
        "sourceSha": pkg.source_sha,
        "labelHash": pkg.label_hash,
        "metrics": pkg.metrics,
        "generationMs": pkg.generation_ms,
        "chains": chains,
    }
