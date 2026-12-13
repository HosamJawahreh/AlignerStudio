"""
R11 — Source-supported cervical boundary reconstruction for presentation CAD.

Pipeline:
  REAL SEGMENTATION LABELS
    → BOUNDARY SCORE (curvature / concavity / label transition / markers)
    → CLOSED 3D CERVICAL LOOP on source mesh
    → REGULARIZE (project back to source)
    → LOOP-CONSTRAINED TOOTH CUT
    → MeshLib local remesh (caller)

PRESENTATION_ONLY / DERIVED_GEOMETRY. Does not invent FDI, roots, or anatomy.
Clinical segmentation truth remains unchanged unless doctor explicitly edits
presentation boundary artifacts.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engines.segmentation.curvature_boundary import face_concavity_proxy, face_curvature_proxy
from engines.segmentation.face_graph import FaceGraph, build_face_graph
from engines.segmentation.face_masks import (
    BACKGROUND_LABEL,
    FaceMapPolicy,
    assign_faces,
    extract_cervical_boundaries,
)

METHOD_VERSION = "frc01_presentation_boundary_v2"
TRUTH_CLASS = "PRESENTATION_ONLY"


class BoundaryVariant(str, Enum):
    A_SEGMENTATION = "A_segmentation_label_boundary"
    B_CURVATURE = "B_curvature_concavity_boundary"
    C_COMBINED = "C_combined_seg_curv_marker_boundary"
    D_HARMONIC_IGL = "D_harmonic_igl_isoline"


@dataclass(frozen=True)
class PresentationBoundaryArtifact:
    case_id: str
    arch: str
    tooth_instance_id: int
    source_scan_sha256: str
    segmentation_artifact_id: str | None
    marker_artifact_id: str | None
    boundary_method: str
    boundary_method_version: str
    boundary_vertices: tuple[tuple[float, float, float], ...]
    boundary_source_vertex_indices: tuple[int, ...]
    boundary_edges: tuple[tuple[int, int], ...]
    closed: bool
    perimeter: float
    source_projection_rmse: float
    self_intersection_count: int
    curvature_evidence: dict[str, float]
    doctor_edits: tuple[dict[str, Any], ...]
    truth_class: str
    clinical_truth_unchanged: bool
    warnings: tuple[str, ...]
    deterministic_fingerprint: str
    accepted: bool
    reject_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BoundaryPackage:
    arch: str
    variant: str
    artifacts: list[PresentationBoundaryArtifact] = field(default_factory=list)
    refined_face_labels: np.ndarray | None = None
    refined_vertex_labels: np.ndarray | None = None
    runtime_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "variant": self.variant,
            "runtime_ms": self.runtime_ms,
            "warnings": list(self.warnings),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "accepted_count": sum(1 for a in self.artifacts if a.accepted),
            "rejected_count": sum(1 for a in self.artifacts if not a.accepted),
        }


def _sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _fingerprint_loop(points: np.ndarray, indices: Sequence[int], method: str) -> str:
    pts = np.asarray(points, dtype=np.float64).reshape(-1).round(4)
    idx = np.asarray(list(indices), dtype=np.int64)
    blob = pts.tobytes() + idx.tobytes() + method.encode()
    return _sha_bytes(blob)


def _vertex_labels_from_faces(
    faces: np.ndarray, face_labels: np.ndarray, n_verts: int
) -> np.ndarray:
    """Majority vote face→vertex labels (presentation refinement only)."""
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(face_labels, dtype=np.int64)
    votes: list[list[int]] = [[] for _ in range(n_verts)]
    for fi, (a, b, c) in enumerate(tris):
        lab = int(labs[fi])
        for v in (int(a), int(b), int(c)):
            votes[v].append(lab)
    out = np.full(n_verts, BACKGROUND_LABEL, dtype=np.int64)
    for vi, choices in enumerate(votes):
        if not choices:
            continue
        vals, counts = np.unique(np.asarray(choices, dtype=np.int64), return_counts=True)
        out[vi] = int(vals[int(np.argmax(counts))])
    return out


def _edge_self_intersections_xy(points: np.ndarray) -> int:
    """Count crude planar self-intersections (projection to XY) for rejection."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return 0
    n = len(pts)
    count = 0

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def segments_intersect(p1, p2, q1, q2) -> bool:
        o1 = orient(p1, p2, q1)
        o2 = orient(p1, p2, q2)
        o3 = orient(q1, q2, p1)
        o4 = orient(q1, q2, p2)
        return (o1 * o2 < 0) and (o3 * o4 < 0)

    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) % n <= 1 or (i == 0 and j == n - 1):
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if segments_intersect(a1[:2], a2[:2], b1[:2], b2[:2]):
                count += 1
    return count


def _regularize_loop(
    points: np.ndarray,
    source_vertices: np.ndarray,
    *,
    smooth_passes: int = 8,
    resample_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Arc-length smooth + project back to nearest source vertices."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=np.float64).copy()
    if len(pts) < 8:
        tree = cKDTree(source_vertices)
        _, idx = tree.query(pts, k=1)
        return pts, np.asarray(idx, dtype=np.int64), 0.0

    # Optional arc-length resample
    if resample_count and resample_count >= 12:
        closed = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        if total > 1e-6:
            samples = np.linspace(0.0, total, int(resample_count), endpoint=False)
            new_pts = []
            for s in samples:
                k = int(np.searchsorted(cum, s, side="right") - 1)
                k = max(0, min(k, len(pts) - 1))
                t = (s - cum[k]) / max(1e-9, seg[k])
                new_pts.append((1 - t) * closed[k] + t * closed[k + 1])
            pts = np.asarray(new_pts, dtype=np.float64)

    for _ in range(max(0, smooth_passes)):
        nxt = pts.copy()
        n = len(pts)
        for i in range(n):
            nxt[i] = 0.2 * pts[(i - 1) % n] + 0.6 * pts[i] + 0.2 * pts[(i + 1) % n]
        pts = nxt

    tree = cKDTree(source_vertices)
    dists, idx = tree.query(pts, k=1)
    projected = source_vertices[np.asarray(idx, dtype=np.int64)]
    rmse = float(np.sqrt(np.mean(np.asarray(dists, dtype=np.float64) ** 2)))
    return projected, np.asarray(idx, dtype=np.int64), rmse


def _tooth_core_faces(
    graph: FaceGraph,
    face_labels: np.ndarray,
    instance_id: int,
    *,
    erode_rings: int = 2,
) -> np.ndarray:
    labs = np.asarray(face_labels, dtype=np.int64)
    tooth = labs == instance_id
    mask = tooth.copy()
    for _ in range(max(0, erode_rings)):
        nxt = mask.copy()
        for fi in np.flatnonzero(mask):
            for gj in graph.neighbors[int(fi)]:
                if int(labs[gj]) != instance_id:
                    nxt[fi] = False
                    break
        mask = nxt
    if not np.any(mask):
        # Fallback: faces farthest from gingiva by hop count
        dist = np.full(graph.face_count, 10_000, dtype=np.int32)
        from collections import deque

        q: deque[int] = deque()
        for fi in np.flatnonzero(tooth):
            for gj in graph.neighbors[int(fi)]:
                if int(labs[gj]) == BACKGROUND_LABEL:
                    dist[fi] = 0
                    q.append(int(fi))
                    break
        while q:
            fi = q.popleft()
            for gj in graph.neighbors[fi]:
                if int(labs[gj]) != instance_id:
                    continue
                if dist[gj] > dist[fi] + 1:
                    dist[gj] = dist[fi] + 1
                    q.append(gj)
        if np.any(tooth):
            maxd = int(dist[tooth].max()) if np.any(dist[tooth] < 10_000) else 0
            mask = tooth & (dist >= max(0, maxd - 1))
    return mask


def _boundary_edge_score(
    graph: FaceGraph,
    face_labels: np.ndarray,
    curvature: np.ndarray,
    concavity: np.ndarray,
    *,
    instance_id: int,
    marker_points: np.ndarray | None,
    weights: dict[str, float],
) -> dict[tuple[int, int], float]:
    """Score shared edges that may form the cervical loop."""
    labs = np.asarray(face_labels, dtype=np.int64)
    scores: dict[tuple[int, int], float] = {}
    for fi in range(graph.face_count):
        for idx, gj in enumerate(graph.neighbors[fi]):
            if gj <= fi:
                continue
            la, lb = int(labs[fi]), int(labs[gj])
            # Candidate: tooth↔gingiva or tooth near gingiva band
            tg = (la == instance_id and lb == BACKGROUND_LABEL) or (
                lb == instance_id and la == BACKGROUND_LABEL
            )
            tt = la >= 0 and lb >= 0 and la != lb
            if not tg and not tt:
                # Still score edges inside tooth near boundary for B variant growth
                if not (la == instance_id or lb == instance_id):
                    continue
            key = graph.edge_keys[fi][idx] if idx < len(graph.edge_keys[fi]) else None
            if key is None:
                continue
            label_term = 1.0 if tg else (0.15 if tt else 0.35)
            curv = 0.5 * (float(curvature[fi]) + float(curvature[gj]))
            conc = 0.5 * (float(concavity[fi]) + float(concavity[gj]))
            # Prefer concave folds for TG
            fold = float(graph.dihedral[fi][idx]) / np.pi if idx < len(graph.dihedral[fi]) else 0.0
            marker_term = 0.0
            if marker_points is not None and len(marker_points):
                mid = 0.5 * (graph.centroids[fi] + graph.centroids[gj])
                d = float(np.min(np.linalg.norm(marker_points - mid, axis=1)))
                # Markers are typically occlusal — downweight edges near markers (not cervical)
                marker_term = float(np.clip(d / 12.0, 0.0, 1.0))
            score = (
                weights.get("label", 0.35) * label_term
                + weights.get("curvature", 0.25) * curv
                + weights.get("concavity", 0.25) * conc
                + weights.get("fold", 0.10) * fold
                + weights.get("marker_away", 0.05) * marker_term
            )
            if tt:
                score *= 0.55  # interproximal: keep but don't prefer as cervical
            scores[key] = max(scores.get(key, 0.0), float(score))
    return scores


def _refine_labels_by_score(
    graph: FaceGraph,
    face_labels: np.ndarray,
    curvature: np.ndarray,
    concavity: np.ndarray,
    *,
    instance_id: int,
    variant: BoundaryVariant,
    marker_points: np.ndarray | None,
    max_flip_fraction: float = 0.06,
) -> np.ndarray:
    """Flip TG-band faces using curvature/concavity evidence (no tooth↔tooth swaps)."""
    labs = np.asarray(face_labels, dtype=np.int64).copy()
    if variant == BoundaryVariant.A_SEGMENTATION:
        return labs

    core = _tooth_core_faces(graph, labs, instance_id, erode_rings=2)
    # Band = tooth/gingiva faces near interface
    interface = np.zeros(graph.face_count, dtype=bool)
    for fi in range(graph.face_count):
        li = int(labs[fi])
        if li not in (instance_id, BACKGROUND_LABEL):
            continue
        for gj in graph.neighbors[fi]:
            lj = int(labs[gj])
            if {li, lj} == {instance_id, BACKGROUND_LABEL}:
                interface[fi] = True
                break
    # Grow band 2 rings within tooth/gingiva only
    band = interface.copy()
    for _ in range(2):
        nxt = band.copy()
        for fi in np.flatnonzero(band):
            for gj in graph.neighbors[int(fi)]:
                if int(labs[gj]) in (instance_id, BACKGROUND_LABEL):
                    nxt[gj] = True
        band = nxt

    weights = {
        BoundaryVariant.B_CURVATURE: {
            "label": 0.15,
            "curvature": 0.35,
            "concavity": 0.35,
            "fold": 0.15,
            "marker_away": 0.0,
        },
        BoundaryVariant.C_COMBINED: {
            "label": 0.30,
            "curvature": 0.25,
            "concavity": 0.25,
            "fold": 0.10,
            "marker_away": 0.10,
        },
    }[variant if variant != BoundaryVariant.A_SEGMENTATION else BoundaryVariant.B_CURVATURE]

    # Score each band face: high → tooth, low → gingiva
    face_score = np.zeros(graph.face_count, dtype=np.float64)
    for fi in np.flatnonzero(band):
        fi = int(fi)
        if core[fi]:
            face_score[fi] = 1.0
            continue
        curv = float(curvature[fi])
        conc = float(concavity[fi])
        label_term = 1.0 if int(labs[fi]) == instance_id else 0.0
        # Concavity + fold → prefer gingiva side of margin
        ging_pull = 0.55 * conc + 0.25 * curv
        tooth_pull = 0.45 * label_term + 0.20 * (1.0 - conc)
        if marker_points is not None and len(marker_points) and variant == BoundaryVariant.C_COMBINED:
            d = float(np.min(np.linalg.norm(marker_points - graph.centroids[fi], axis=1)))
            # Near marker (occlusal) → tooth
            tooth_pull += 0.25 * float(np.clip(1.0 - d / 10.0, 0.0, 1.0))
        face_score[fi] = float(np.clip(0.5 + 0.5 * (tooth_pull - ging_pull), 0.0, 1.0))
        _ = weights  # recorded in artifact evidence

    proposed = labs.copy()
    candidates = []
    for fi in np.flatnonzero(band):
        fi = int(fi)
        if core[fi]:
            continue
        cur = int(labs[fi])
        if cur not in (instance_id, BACKGROUND_LABEL):
            continue
        want = instance_id if face_score[fi] >= 0.5 else BACKGROUND_LABEL
        if want != cur:
            # Prefer flipping gingiva→tooth only when score high, tooth→gingiva when low
            strength = abs(face_score[fi] - 0.5)
            candidates.append((strength, fi, want))
    candidates.sort(reverse=True)
    max_flips = max(1, int(max_flip_fraction * max(1, int(np.count_nonzero(band)))))
    flipped = 0
    for _strength, fi, want in candidates:
        if flipped >= max_flips:
            break
        # Never create / steal other tooth labels
        if int(labs[fi]) >= 0 and int(labs[fi]) != instance_id:
            continue
        proposed[fi] = want
        flipped += 1
    return proposed


def _largest_closed_loop_from_labels(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    *,
    arch: str,
    instance_id: int,
) -> tuple[np.ndarray, tuple[int, ...], bool, float, str]:
    """Extract largest closed TG loop; returns points, vertex indices, closed, perimeter, reason."""
    from engines.segmentation.face_masks import FaceAssignment

    assignment = FaceAssignment(
        face_instance=np.asarray(face_labels, dtype=np.int64),
        face_class=np.array(
            [
                "tooth"
                if int(v) >= 0
                else ("gingiva" if int(v) == BACKGROUND_LABEL else "ambiguous")
                for v in face_labels
            ],
            dtype=object,
        ),
        policy="presentation_boundary",
        policy_version=METHOD_VERSION,
        mixed_total=0,
        mixed_assigned=0,
        mixed_rejected=0,
        ambiguous_rejected=0,
    )
    result = extract_cervical_boundaries(
        vertices, faces, assignment, arch=arch, instance_id=instance_id
    )
    if not result.loops:
        return (
            np.zeros((0, 3), dtype=np.float64),
            (),
            False,
            0.0,
            result.ambiguity or "no_loop",
        )

    def _normalize_loop(loop) -> tuple[np.ndarray, tuple[int, ...], bool, float]:
        idxs = [int(v) for v in loop.vertex_indices]
        if len(idxs) >= 2 and idxs[0] == idxs[-1]:
            idxs = idxs[:-1]
        pts = np.asarray(vertices, dtype=np.float64)[np.asarray(idxs, dtype=np.int64)]
        closed = bool(loop.closed)
        if not closed and len(pts) >= 8:
            # Close open chains when endpoints are near (source-supported snap).
            gap = float(np.linalg.norm(pts[0] - pts[-1]))
            mean_edge = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).mean()) if len(pts) > 1 else gap
            if gap <= max(1.5 * mean_edge, 1.25):
                closed = True
        perimeter = float(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum())
        return pts, tuple(idxs), closed, perimeter

    closed_loops = []
    open_loops = []
    for lp in result.loops:
        pts, idxs, closed, perimeter = _normalize_loop(lp)
        if len(pts) < 8:
            continue
        if closed:
            closed_loops.append((perimeter, pts, idxs, closed))
        else:
            open_loops.append((perimeter, pts, idxs, closed))

    if closed_loops:
        _per, pts, idxs, closed = max(closed_loops, key=lambda item: item[0])
        return pts, idxs, True, float(_per), ""

    if open_loops:
        # Angular reordering fallback around tooth centroid — still source vertices.
        _per, pts, idxs, _closed = max(open_loops, key=lambda item: item[0])
        tooth_faces = np.flatnonzero(np.asarray(face_labels) == instance_id)
        if len(tooth_faces):
            tris = np.asarray(faces, dtype=np.int64)
            tooth_verts = np.unique(tris[tooth_faces].reshape(-1))
            center = np.asarray(vertices, dtype=np.float64)[tooth_verts].mean(axis=0)
        else:
            center = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        order = np.argsort(ang)
        pts = pts[order]
        idxs = tuple(int(idxs[i]) for i in order.tolist())
        # Deduplicate consecutive
        keep = [0]
        for i in range(1, len(pts)):
            if int(idxs[i]) != int(idxs[keep[-1]]):
                keep.append(i)
        pts = pts[keep]
        idxs = tuple(idxs[i] for i in keep)
        perimeter = float(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum())
        if len(pts) >= 8:
            return pts, idxs, True, perimeter, ""
        return pts, idxs, False, perimeter, "open_boundary_chain"

    return (
        np.zeros((0, 3), dtype=np.float64),
        (),
        False,
        0.0,
        "no_usable_loop",
    )


def _harmonic_igl_available() -> bool:
    try:
        import igl  # noqa: F401

        return True
    except Exception:
        return False


def _extract_harmonic_loops(
    *,
    case_id: str,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    source_scan_sha256: str,
    segmentation_artifact_id: str | None,
    doctor_boundary_overrides: dict[int, Sequence[Sequence[float]]] | None,
) -> BoundaryPackage:
    """libigl harmonic isoline → source-projected cervical loops (FRC-01)."""
    from engines.segmentation.harmonic_cervical_field import (
        HarmonicCervicalMethod,
        build_harmonic_cervical,
    )

    started = time.perf_counter()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    vlab = np.asarray(vertex_instances, dtype=np.int64)
    package = BoundaryPackage(arch=arch, variant=BoundaryVariant.D_HARMONIC_IGL.value)
    overrides = doctor_boundary_overrides or {}

    harm = build_harmonic_cervical(
        arch=arch,
        vertices=verts,
        faces=tris,
        vertex_labels=vlab,
        source_sha=source_scan_sha256 or "unknown",
        method=HarmonicCervicalMethod.HARMONIC_FEATURE,
    )

    # Start from majority face labels; override tooth membership via loop cuts later.
    assignment = assign_faces(verts, tris, vlab, policy=FaceMapPolicy.MAJORITY)
    refined = assignment.face_instance.copy()
    refined[refined == -2] = BACKGROUND_LABEL

    by_tid = {int(ch.tooth_id): ch for ch in harm.chains}
    tooth_ids = sorted({int(v) for v in refined.tolist() if v >= 0})

    for tid in tooth_ids:
        warnings: list[str] = []
        doctor_edits: list[dict[str, Any]] = []
        ch = by_tid.get(tid)
        if tid in overrides and overrides[tid]:
            pts = np.asarray(overrides[tid], dtype=np.float64).reshape(-1, 3)
            doctor_edits.append({"type": "override_polyline", "point_count": len(pts)})
            closed = len(pts) >= 8
            idxs: tuple[int, ...] = ()
            reject_reason = ""
            accepted = closed
            rmse = 0.0
            xs = 0
            perimeter = float(
                np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum()
            ) if len(pts) else 0.0
        elif ch is None or ch.rejected or len(ch.points) < 8:
            # Fallback to discrete TG loop for this tooth.
            pts, idxs, closed, perimeter, reason = _largest_closed_loop_from_labels(
                verts, tris, refined, arch=arch, instance_id=tid
            )
            if len(pts) >= 8:
                pts, idx_arr, rmse = _regularize_loop(
                    pts, verts, smooth_passes=10, resample_count=max(32, len(pts))
                )
                idxs = tuple(int(i) for i in idx_arr.tolist())
                xs = _edge_self_intersections_xy(pts)
                accepted = closed and xs <= 2
                reject_reason = "" if accepted else (reason or "harmonic_fallback_rejected")
                perimeter = float(
                    np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum()
                )
                warnings.append("harmonic_fallback_to_segmentation_loop")
            else:
                pts = np.zeros((0, 3), dtype=np.float64)
                idxs = ()
                accepted = False
                reject_reason = reason or (ch.reject_reason if ch else "no_harmonic_loop")
                rmse = -1.0
                xs = 0
                perimeter = 0.0
                closed = False
        else:
            raw = np.asarray(ch.points, dtype=np.float64)
            closed = bool(ch.closed)
            if not closed and len(raw) >= 8:
                gap = float(np.linalg.norm(raw[0] - raw[-1]))
                if gap < 1.5:
                    closed = True
            pts, idx_arr, rmse = _regularize_loop(
                raw, verts, smooth_passes=6, resample_count=max(36, len(raw))
            )
            idxs = tuple(int(i) for i in idx_arr.tolist())
            xs = _edge_self_intersections_xy(pts)
            # Reject if harmonic drifted too far from label TG band.
            disp = float(ch.metrics.get("source_displacement", 0.0))
            if disp > 2.5:
                warnings.append(f"large_tg_displacement={disp:.2f}")
            accepted = closed and xs <= 2 and len(pts) >= 8 and disp <= 3.5
            reject_reason = "" if accepted else (
                "open_or_intersecting_harmonic" if not closed or xs > 2 else "unsafe_harmonic"
            )
            perimeter = float(
                np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum()
            )
            if accepted:
                # Soft-relabel band using winding around harmonic loop is expensive;
                # keep majority labels — cut uses the loop itself.
                pass

        edges = tuple((i, (i + 1) % len(pts)) for i in range(len(pts))) if len(pts) >= 3 else ()
        evidence = {
            "variant": BoundaryVariant.D_HARMONIC_IGL.value,
            "harmonic_method": harm.method,
            "perimeter": float(perimeter),
            "source_displacement": float(ch.metrics.get("source_displacement", -1.0)) if ch else -1.0,
            "turning_variance": float(ch.metrics.get("turning_variance", -1.0)) if ch else -1.0,
            "mean_concavity": float(ch.metrics.get("mean_concavity", -1.0)) if ch else -1.0,
        }
        fp = _fingerprint_loop(pts, idxs, BoundaryVariant.D_HARMONIC_IGL.value)
        package.artifacts.append(
            PresentationBoundaryArtifact(
                case_id=case_id,
                arch=arch,
                tooth_instance_id=tid,
                source_scan_sha256=source_scan_sha256,
                segmentation_artifact_id=segmentation_artifact_id,
                marker_artifact_id=None,
                boundary_method=BoundaryVariant.D_HARMONIC_IGL.value,
                boundary_method_version=METHOD_VERSION,
                boundary_vertices=tuple(tuple(map(float, p)) for p in pts.tolist()),
                boundary_source_vertex_indices=tuple(idxs),
                boundary_edges=edges,
                closed=bool(closed and accepted),
                perimeter=float(perimeter),
                source_projection_rmse=float(rmse) if accepted else -1.0,
                self_intersection_count=int(xs),
                curvature_evidence=evidence,
                doctor_edits=tuple(doctor_edits),
                truth_class=TRUTH_CLASS,
                clinical_truth_unchanged=len(doctor_edits) == 0,
                warnings=tuple(warnings),
                deterministic_fingerprint=fp,
                accepted=accepted,
                reject_reason=reject_reason,
            )
        )

    package.refined_face_labels = refined
    package.refined_vertex_labels = vlab.copy()
    package.runtime_ms = (time.perf_counter() - started) * 1000.0
    package.warnings.append(
        f"harmonic_pkg: closed={harm.metrics.get('closed_loops')} "
        f"rejected={harm.metrics.get('rejected_components')} "
        f"disp={harm.metrics.get('mean_source_boundary_displacement')}"
    )
    return package


def extract_presentation_boundaries(
    *,
    case_id: str,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    variant: BoundaryVariant | str = BoundaryVariant.D_HARMONIC_IGL,
    source_scan_sha256: str = "",
    segmentation_artifact_id: str | None = None,
    markers: Sequence[Sequence[float]] | None = None,
    doctor_boundary_overrides: dict[int, Sequence[Sequence[float]]] | None = None,
) -> BoundaryPackage:
    """Build per-tooth PresentationBoundaryArtifact package for one arch."""
    variant = BoundaryVariant(variant)
    if variant == BoundaryVariant.D_HARMONIC_IGL:
        if not _harmonic_igl_available():
            # Fall through to combined if igl missing.
            variant = BoundaryVariant.C_COMBINED
        else:
            return _extract_harmonic_loops(
                case_id=case_id,
                arch=arch,
                vertices=vertices,
                faces=faces,
                vertex_instances=vertex_instances,
                source_scan_sha256=source_scan_sha256,
                segmentation_artifact_id=segmentation_artifact_id,
                doctor_boundary_overrides=doctor_boundary_overrides,
            )

    started = time.perf_counter()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    vlab = np.asarray(vertex_instances, dtype=np.int64)
    assignment = assign_faces(verts, tris, vlab, policy=FaceMapPolicy.MAJORITY)
    face_labels = assignment.face_instance.copy()
    # Ambiguous (-2) → gingiva for boundary purposes (conservative)
    face_labels[face_labels == -2] = BACKGROUND_LABEL

    graph = build_face_graph(verts, tris)
    curvature = face_curvature_proxy(graph)
    concavity = face_concavity_proxy(graph)
    marker_pts = None
    if markers:
        marker_pts = np.asarray(markers, dtype=np.float64).reshape(-1, 3)

    tooth_ids = sorted({int(v) for v in face_labels.tolist() if v >= 0})
    refined = face_labels.copy()
    package = BoundaryPackage(arch=arch, variant=variant.value)
    overrides = doctor_boundary_overrides or {}

    for tid in tooth_ids:
        warnings: list[str] = []
        work_labels = refined.copy()
        if variant != BoundaryVariant.A_SEGMENTATION:
            work_labels = _refine_labels_by_score(
                graph,
                refined,
                curvature,
                concavity,
                instance_id=tid,
                variant=variant,
                marker_points=marker_pts,
            )
            # Apply only tooth↔gingiva flips for this instance (never steal other teeth).
            to_tooth = (work_labels == tid) & (refined == BACKGROUND_LABEL)
            to_gingiva = (work_labels == BACKGROUND_LABEL) & (refined == tid)
            refined[to_tooth] = tid
            refined[to_gingiva] = BACKGROUND_LABEL
            work_labels = refined.copy()

        pts, idxs, closed, perimeter, reason = _largest_closed_loop_from_labels(
            verts, tris, work_labels, arch=arch, instance_id=tid
        )
        doctor_edits: list[dict[str, Any]] = []
        if tid in overrides and overrides[tid]:
            pts = np.asarray(overrides[tid], dtype=np.float64).reshape(-1, 3)
            doctor_edits.append({"type": "override_polyline", "point_count": len(pts)})
            closed = len(pts) >= 8
            perimeter = float(
                np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum()
            ) if len(pts) else 0.0
            idxs = ()

        accepted = True
        reject_reason = ""
        if len(pts) < 8:
            accepted = False
            reject_reason = reason or "too_few_boundary_points"
        elif not closed and tid not in overrides:
            accepted = False
            reject_reason = "open_boundary_chain"
        else:
            proj_pts, proj_idx, rmse = _regularize_loop(
                pts, verts, smooth_passes=8, resample_count=max(24, len(pts))
            )
            xs = _edge_self_intersections_xy(proj_pts)
            if xs > 2:
                accepted = False
                reject_reason = f"self_intersections={xs}"
                warnings.append(reject_reason)
            # Reject if loop climbs into marker/occlusal neighborhood excessively
            if marker_pts is not None and len(marker_pts) and accepted:
                dmin = float(np.min(np.linalg.norm(proj_pts[:, None, :] - marker_pts[None, :, :], axis=2)))
                if dmin < 1.2:
                    warnings.append("loop_near_marker_seed")
            pts, idxs, rmse = proj_pts, tuple(int(i) for i in proj_idx.tolist()), rmse
            perimeter = float(
                np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum()
            )
            closed = True

        if not accepted:
            rmse = 0.0
            xs = 0
        else:
            xs = _edge_self_intersections_xy(pts)

        edges = tuple(
            (i, (i + 1) % len(pts)) for i in range(len(pts))
        ) if len(pts) >= 3 else ()
        evidence = {
            "mean_curvature_on_loop": float(
                np.mean(curvature[[i for i in range(min(len(curvature), graph.face_count))]])
            )
            if graph.face_count
            else 0.0,
            "mean_concavity_proxy": float(np.mean(concavity)) if len(concavity) else 0.0,
            "perimeter": float(perimeter),
            "variant": variant.value,
        }
        fp = _fingerprint_loop(pts, idxs, variant.value)
        artifact = PresentationBoundaryArtifact(
            case_id=case_id,
            arch=arch,
            tooth_instance_id=tid,
            source_scan_sha256=source_scan_sha256,
            segmentation_artifact_id=segmentation_artifact_id,
            marker_artifact_id="doctor_markers" if marker_pts is not None else None,
            boundary_method=variant.value,
            boundary_method_version=METHOD_VERSION,
            boundary_vertices=tuple(tuple(map(float, p)) for p in pts.tolist()),
            boundary_source_vertex_indices=tuple(idxs),
            boundary_edges=edges,
            closed=bool(closed and accepted),
            perimeter=float(perimeter),
            source_projection_rmse=float(rmse) if accepted else -1.0,
            self_intersection_count=int(xs),
            curvature_evidence=evidence,
            doctor_edits=tuple(doctor_edits),
            truth_class=TRUTH_CLASS,
            clinical_truth_unchanged=len(doctor_edits) == 0,
            warnings=tuple(warnings),
            deterministic_fingerprint=fp,
            accepted=accepted,
            reject_reason=reject_reason,
        )
        package.artifacts.append(artifact)

    package.refined_face_labels = refined
    package.refined_vertex_labels = _vertex_labels_from_faces(tris, refined, len(verts))
    package.runtime_ms = (time.perf_counter() - started) * 1000.0
    return package


def apply_doctor_boundary_edit(
    artifact: PresentationBoundaryArtifact,
    *,
    operation: str,
    center: Sequence[float],
    radius: float,
    strength: float = 0.25,
    source_vertices: np.ndarray | None = None,
) -> PresentationBoundaryArtifact:
    """Sculpt/smooth the presentation boundary polyline (not clinical labels)."""
    pts = np.asarray(artifact.boundary_vertices, dtype=np.float64).copy()
    if len(pts) < 3:
        return artifact
    c = np.asarray(center, dtype=np.float64).reshape(3)
    r = max(0.2, float(radius))
    s = float(np.clip(strength, 0.02, 1.0))
    edits = list(artifact.doctor_edits)

    if operation == "smooth":
        nxt = pts.copy()
        n = len(pts)
        for i in range(n):
            if float(np.linalg.norm(pts[i] - c)) > r:
                continue
            nxt[i] = (1 - s) * pts[i] + s * (
                0.25 * pts[(i - 1) % n] + 0.5 * pts[i] + 0.25 * pts[(i + 1) % n]
            )
        pts = nxt
        edits.append({"type": "smooth", "center": c.tolist(), "radius": r, "strength": s})
    elif operation == "sculpt":
        # Pull nearby boundary points toward the brush center (along surface later).
        for i in range(len(pts)):
            d = float(np.linalg.norm(pts[i] - c))
            if d > r or d < 1e-9:
                continue
            w = s * (1.0 - d / r)
            pts[i] = (1 - w) * pts[i] + w * c
        edits.append({"type": "sculpt", "center": c.tolist(), "radius": r, "strength": s})
    else:
        raise ValueError(f"Unsupported boundary edit operation: {operation}")

    rmse = artifact.source_projection_rmse
    idxs = artifact.boundary_source_vertex_indices
    if source_vertices is not None and len(source_vertices):
        pts, idx_arr, rmse = _regularize_loop(pts, np.asarray(source_vertices), smooth_passes=2)
        idxs = tuple(int(i) for i in idx_arr.tolist())

    perimeter = float(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum())
    edges = tuple((i, (i + 1) % len(pts)) for i in range(len(pts)))
    xs = _edge_self_intersections_xy(pts)
    fp = _fingerprint_loop(pts, idxs, artifact.boundary_method)
    return PresentationBoundaryArtifact(
        case_id=artifact.case_id,
        arch=artifact.arch,
        tooth_instance_id=artifact.tooth_instance_id,
        source_scan_sha256=artifact.source_scan_sha256,
        segmentation_artifact_id=artifact.segmentation_artifact_id,
        marker_artifact_id=artifact.marker_artifact_id,
        boundary_method=artifact.boundary_method,
        boundary_method_version=artifact.boundary_method_version,
        boundary_vertices=tuple(tuple(map(float, p)) for p in pts.tolist()),
        boundary_source_vertex_indices=idxs,
        boundary_edges=edges,
        closed=True,
        perimeter=perimeter,
        source_projection_rmse=float(rmse),
        self_intersection_count=int(xs),
        curvature_evidence=dict(artifact.curvature_evidence),
        doctor_edits=tuple(edits),
        truth_class=TRUTH_CLASS,
        clinical_truth_unchanged=False,
        warnings=artifact.warnings + (("self_intersections",) if xs > 2 else ()),
        deterministic_fingerprint=fp,
        accepted=xs <= 2 and len(pts) >= 8,
        reject_reason="" if xs <= 2 and len(pts) >= 8 else "edit_rejected",
    )


def cut_tooth_region_by_loop(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    *,
    instance_id: int,
    loop_vertex_indices: Sequence[int],
    core_face_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Source-face cut constrained by a closed cervical vertex loop.

    Flood-fills from tooth-core faces, refusing to cross loop edges.
    Falls back to label cut when the loop is unusable.
    """
    from collections import defaultdict, deque

    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(face_labels, dtype=np.int64)
    idxs = [int(v) for v in loop_vertex_indices]
    if len(idxs) < 8:
        return cut_tooth_region_by_labels(vertices, faces, labs, instance_id=instance_id)

    loop_edges: set[tuple[int, int]] = set()
    n = len(idxs)
    for i in range(n):
        a, b = idxs[i], idxs[(i + 1) % n]
        loop_edges.add((a, b) if a < b else (b, a))

    # Face adjacency via non-loop edges only.
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_faces[key].append(fi)

    tooth_faces = set(np.flatnonzero(labs == instance_id).tolist())
    # Also allow gingiva faces immediately inside the loop during fill (presentation cut).
    if core_face_mask is not None and np.any(core_face_mask):
        seeds = [int(i) for i in np.flatnonzero(core_face_mask) if int(labs[i]) == instance_id]
    else:
        seeds = list(tooth_faces)
    if not seeds:
        return cut_tooth_region_by_labels(vertices, faces, labs, instance_id=instance_id)

    selected: set[int] = set()
    q: deque[int] = deque(seeds[: min(32, len(seeds))])
    selected.update(q)
    while q:
        fi = q.popleft()
        a, b, c = tris[fi].tolist()
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in loop_edges:
                continue
            for gj in edge_to_faces.get(key, []):
                if gj in selected:
                    continue
                lj = int(labs[gj])
                # Stay on this tooth or gingiva in the cervical band; never other teeth.
                if lj == instance_id or lj == BACKGROUND_LABEL:
                    # Prefer tooth; allow gingiva only if majority of verts are "inside"
                    # heuristic: neighbor of already selected tooth face and centroid nearer tooth.
                    if lj == BACKGROUND_LABEL:
                        # Only take gingiva faces that share an edge with selected tooth faces
                        # and sit within the loop ring (not outside fringe).
                        if not any(int(labs[x]) == instance_id for x in edge_to_faces.get(key, [])):
                            # still allow if adjacent selected is tooth
                            if fi not in tooth_faces and int(labs[fi]) != instance_id:
                                continue
                    selected.add(gj)
                    q.append(gj)

    # Keep mostly tooth faces; drop pure outer gingiva islands far from loop.
    keep = [fi for fi in selected if int(labs[fi]) == instance_id]
    # Include gingiva faces that touch the loop (cervical collar for remesh support)
    loop_vert_set = set(idxs)
    for fi in selected:
        if int(labs[fi]) != BACKGROUND_LABEL:
            continue
        tri = tris[fi]
        if any(int(v) in loop_vert_set for v in tri.tolist()):
            keep.append(fi)

    face_idx = np.asarray(sorted(set(keep)), dtype=np.int64)
    if len(face_idx) < 20:
        return cut_tooth_region_by_labels(vertices, faces, labs, instance_id=instance_id)

    selected_tris = tris[face_idx]
    used = np.unique(selected_tris.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected_tris.tolist()],
        dtype=np.int64,
    )
    local_v = np.asarray(vertices, dtype=np.float64)[used]
    return local_v, local_f, face_idx


def cut_gingiva_exterior_to_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    *,
    loops: Sequence[Sequence[int]],
    max_distance_to_tooth: float = 3.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gingiva = BACKGROUND faces outside tooth cervical loops.

    Removes faces that sit inside a tooth loop polygon (XY projection) — the main
    source of pink occlusal ribbon / interproximal webbing in presentation.
    """
    from collections import defaultdict

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(face_labels, dtype=np.int64)
    ging_idx = np.flatnonzero(labs == BACKGROUND_LABEL)
    if len(ging_idx) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            ging_idx,
        )

    # Build barrier edges for connectivity cleanup later.
    barrier: set[tuple[int, int]] = set()
    loop_polys: list[np.ndarray] = []
    for loop in loops:
        idxs = [int(v) for v in loop]
        if len(idxs) < 8:
            continue
        for i in range(len(idxs)):
            a, b = idxs[i], idxs[(i + 1) % len(idxs)]
            barrier.add((a, b) if a < b else (b, a))
        loop_polys.append(verts[np.asarray(idxs, dtype=np.int64)][:, :2])

    def _point_in_poly(x: float, y: float, poly: np.ndarray) -> bool:
        # Ray casting
        n = len(poly)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = float(poly[i, 0]), float(poly[i, 1])
            xj, yj = float(poly[j, 0]), float(poly[j, 1])
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / max(1e-12, (yj - yi)) + xi
            ):
                inside = not inside
            j = i
        return inside

    keep = []
    tooth_face_idx = np.flatnonzero(labs >= 0)
    if len(tooth_face_idx):
        tooth_cloud = verts[np.unique(tris[tooth_face_idx].reshape(-1))]
    else:
        tooth_cloud = np.zeros((0, 3), dtype=np.float64)
    from scipy.spatial import cKDTree

    tree = cKDTree(tooth_cloud) if len(tooth_cloud) else None
    for fi in ging_idx.tolist():
        fi = int(fi)
        cent = verts[tris[fi]].mean(axis=0)
        # Drop if centroid projects inside any tooth cervical loop.
        inside_loop = any(_point_in_poly(float(cent[0]), float(cent[1]), poly) for poly in loop_polys)
        if inside_loop:
            continue
        if tree is not None:
            d, _ = tree.query(cent, k=1)
            if float(d) > float(max_distance_to_tooth):
                continue
        # Drop faces that use a barrier (loop) edge — keep exterior only.
        a, b, c = tris[fi].tolist()
        edges = [
            (a, b) if a < b else (b, a),
            (b, c) if b < c else (c, b),
            (c, a) if c < a else (a, c),
        ]
        # Allow touching the loop; do not require exclusion solely for barrier edges.
        keep.append(fi)

    if not keep:
        # Fallback: unanimous BACKGROUND faces with distance trim.
        face_idx = ging_idx
        selected = tris[face_idx]
        used = np.unique(selected.reshape(-1))
        lookup = {int(v): i for i, v in enumerate(used.tolist())}
        local_f = np.asarray(
            [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected.tolist()],
            dtype=np.int64,
        )
        local_v = verts[used]
        if tree is not None:
            local_v, local_f = _trim_gingiva_by_distance(local_v, local_f, tooth_cloud, max_distance_to_tooth)
            # reindex already done in trim helper below
        return local_v, local_f, face_idx
    face_idx = np.asarray(keep, dtype=np.int64)
    selected = tris[face_idx]
    used = np.unique(selected.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected.tolist()],
        dtype=np.int64,
    )
    local_v = verts[used]
    return local_v, local_f, face_idx


def _trim_gingiva_by_distance(
    vertices: np.ndarray,
    faces: np.ndarray,
    tooth_vertices: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    if len(faces) == 0 or len(tooth_vertices) == 0:
        return vertices, faces
    tree = cKDTree(np.asarray(tooth_vertices, dtype=np.float64))
    verts = np.asarray(vertices, dtype=np.float64)
    dists, _ = tree.query(verts, k=1)
    near = dists <= float(max_distance)
    keep_faces = np.all(near[faces], axis=1)
    if not np.any(keep_faces):
        return vertices, faces
    sel = faces[keep_faces]
    used = np.unique(sel.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in sel.tolist()],
        dtype=np.int64,
    )
    return verts[used], local_f


def cut_tooth_region_by_labels(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    *,
    instance_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source-face cut for one tooth from refined face labels."""
    mask = np.asarray(face_labels, dtype=np.int64) == int(instance_id)
    face_idx = np.flatnonzero(mask)
    if len(face_idx) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            face_idx,
        )
    tris = np.asarray(faces, dtype=np.int64)[face_idx]
    used = np.unique(tris.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in tris.tolist()],
        dtype=np.int64,
    )
    local_v = np.asarray(vertices, dtype=np.float64)[used]
    return local_v, local_f, face_idx


def save_boundary_package(path: Path, package: BoundaryPackage) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = package.to_dict()
    # Persist refined labels for reconstruction consumption
    if package.refined_vertex_labels is not None:
        payload["refined_vertex_labels"] = package.refined_vertex_labels.astype(int).tolist()
    if package.refined_face_labels is not None:
        payload["refined_face_labels"] = package.refined_face_labels.astype(int).tolist()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_boundary_package(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
