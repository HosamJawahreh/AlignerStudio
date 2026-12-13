"""Curvature-aware cervical LABEL refinement on ORIGINAL_SOURCE_LABELED (UX-2R v6).

Does not move source vertices. Does not create a new tooth surface.
Produces SEGMENTATION_DERIVED_REFINEMENT with immutable v5 parent hash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.face_graph import FaceGraph, build_face_graph
from engines.segmentation.face_masks import BACKGROUND_LABEL
from engines.segmentation.original_source_labeled import (
    LabelTransferMethod,
    transfer_face_labels_to_vertices_fast,
)
from engines.segmentation.presentation_scan_mask import (
    dilate_face_mask,
    face_labels_from_vertices,
)

CURVATURE_BOUNDARY_VERSION = "ux2r_curvature_boundary_v1"
TRUTH_KIND = "SEGMENTATION_DERIVED_REFINEMENT"

_BAND_RINGS = 3
_MAX_CHANGED_FRACTION = 0.04
_STABLE_INTERIOR_RINGS = 2


class CurvatureBoundaryMethod(str, Enum):
    V5_CURRENT = "A_v5_current_boundary"
    CURVATURE_GUIDED = "B_curvature_guided"
    CURVATURE_CONCAVITY_GEODESIC = "C_curvature_concavity_geodesic"
    FULL_SCORED = "D_curvature_concavity_proximity_smooth"


@dataclass(frozen=True)
class CurvatureBoundaryResult:
    arch: str
    method: str
    version: str
    truth_kind: str
    parent_v5_refinement_hash: str
    refinement_hash: str
    face_labels: np.ndarray
    vertex_labels: np.ndarray
    accepted: bool
    reject_reason: str | None
    metrics: dict[str, float]


def _sha_i64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def face_curvature_proxy(graph: FaceGraph) -> np.ndarray:
    """Locally normalized mean-dihedral curvature proxy in [0, 1]."""
    n = graph.face_count
    raw = np.zeros(n, dtype=np.float64)
    for fi in range(n):
        dihs = graph.dihedral[fi]
        raw[fi] = float(np.mean(dihs)) if dihs else 0.0
    # Local neighborhood normalization
    out = np.zeros(n, dtype=np.float64)
    for fi in range(n):
        band = [fi, *graph.neighbors[fi]]
        vals = raw[band]
        mu = float(np.mean(vals))
        sigma = float(np.std(vals)) + 1e-6
        out[fi] = float(np.clip((raw[fi] - mu) / (3.0 * sigma) + 0.5, 0.0, 1.0))
    return out


def face_concavity_proxy(graph: FaceGraph) -> np.ndarray:
    """Higher when neighbor normals fold inward (dihedral large)."""
    n = graph.face_count
    out = np.zeros(n, dtype=np.float64)
    for fi in range(n):
        dihs = graph.dihedral[fi]
        if not dihs:
            continue
        out[fi] = float(np.clip(np.mean(dihs) / np.pi, 0.0, 1.0))
    return out


def _tg_boundary_faces(graph: FaceGraph, face_labels: np.ndarray) -> np.ndarray:
    labs = np.asarray(face_labels, dtype=np.int64)
    out = np.zeros(graph.face_count, dtype=bool)
    for fi in range(graph.face_count):
        la = int(labs[fi])
        for gj in graph.neighbors[fi]:
            lb = int(labs[gj])
            if (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL):
                out[fi] = True
                break
    return out


def _stable_tooth_interior(graph: FaceGraph, face_labels: np.ndarray) -> np.ndarray:
    labs = np.asarray(face_labels, dtype=np.int64)
    tooth = labs >= 0
    # Interior = tooth faces not near gingiva
    near_g = np.zeros(graph.face_count, dtype=bool)
    for fi in np.flatnonzero(tooth):
        for gj in graph.neighbors[int(fi)]:
            if int(labs[gj]) == BACKGROUND_LABEL:
                near_g[fi] = True
                break
    seed = tooth & ~near_g
    # Shrink by eroding from TG then take remaining as stable
    band = dilate_face_mask(graph, _tg_boundary_faces(graph, labs), _STABLE_INTERIOR_RINGS)
    return seed & ~band & tooth


def _boundary_metrics(
    graph: FaceGraph, face_labels: np.ndarray, curvature: np.ndarray
) -> dict[str, float]:
    labs = np.asarray(face_labels, dtype=np.int64)
    tg = 0
    tt = 0
    zig = 0
    turns: list[float] = []
    curv_vals: list[float] = []
    length = 0
    for fi in range(graph.face_count):
        for idx, gj in enumerate(graph.neighbors[fi]):
            if gj <= fi:
                continue
            la, lb = int(labs[fi]), int(labs[gj])
            if la == lb:
                continue
            length += 1
            ang = float(graph.dihedral[fi][idx]) if idx < len(graph.dihedral[fi]) else 0.0
            turns.append(ang)
            curv_vals.append(float(curvature[fi]))
            if (la >= 0 and lb == BACKGROUND_LABEL) or (
                lb >= 0 and la == BACKGROUND_LABEL
            ):
                tg += 1
            elif la >= 0 and lb >= 0:
                tt += 1
        neigh_labs = [
            int(labs[g]) for g in graph.neighbors[fi] if int(labs[g]) != int(labs[fi])
        ]
        if len(neigh_labs) >= 3 and len(set(neigh_labs)) >= 2:
            zig += 1
    return {
        "boundary_length": float(length),
        "boundary_turning_angle_variance": float(np.var(turns)) if turns else 0.0,
        "curvature_variance": float(np.var(curv_vals)) if curv_vals else 0.0,
        "zigzag_count": float(zig),
        "tooth_gingiva_crossing_count": float(tg),
        "tooth_tooth_crossing_count": float(tt),
    }


def _candidate_score(
    *,
    method: CurvatureBoundaryMethod,
    curvature: float,
    concavity: float,
    neighbor_agree: float,
    label_proximity: float,
) -> float:
    if method == CurvatureBoundaryMethod.CURVATURE_GUIDED:
        return 0.7 * curvature + 0.3 * neighbor_agree
    if method == CurvatureBoundaryMethod.CURVATURE_CONCAVITY_GEODESIC:
        return 0.45 * curvature + 0.35 * concavity + 0.20 * neighbor_agree
    # FULL_SCORED
    return (
        0.30 * curvature
        + 0.25 * concavity
        + 0.25 * label_proximity
        + 0.20 * neighbor_agree
    )


def refine_curvature_boundary(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels_v5: np.ndarray,
    parent_v5_refinement_hash: str,
    method: CurvatureBoundaryMethod = CurvatureBoundaryMethod.FULL_SCORED,
    graph: FaceGraph | None = None,
) -> CurvatureBoundaryResult:
    """Refine TG labels in a narrow cervical band. Fail closed → keep v5."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    v5_vertex = np.asarray(vertex_labels_v5, dtype=np.int64)
    g = graph or build_face_graph(verts, tris)
    v5_faces = face_labels_from_vertices(tris, v5_vertex)
    curvature = face_curvature_proxy(g)
    concavity = face_concavity_proxy(g)

    if method == CurvatureBoundaryMethod.V5_CURRENT:
        metrics = _boundary_metrics(g, v5_faces, curvature)
        metrics.update(
            {
                "changed_face_count": 0.0,
                "changed_vertex_label_count": 0.0,
                "mean_geodesic_boundary_displacement": 0.0,
                "maximum_boundary_displacement": 0.0,
                "changed_stable_interior_faces": 0.0,
            }
        )
        return CurvatureBoundaryResult(
            arch=arch,
            method=method.value,
            version=CURVATURE_BOUNDARY_VERSION,
            truth_kind=TRUTH_KIND,
            parent_v5_refinement_hash=parent_v5_refinement_hash,
            refinement_hash=_sha_i64(v5_faces),
            face_labels=v5_faces.copy(),
            vertex_labels=v5_vertex.copy(),
            accepted=True,
            reject_reason=None,
            metrics=metrics,
        )

    out = v5_faces.copy()
    band = dilate_face_mask(g, _tg_boundary_faces(g, v5_faces), _BAND_RINGS)
    stable = _stable_tooth_interior(g, v5_faces)
    changed = 0

    for fi in np.flatnonzero(band):
        fi = int(fi)
        if stable[fi]:
            continue
        cur = int(out[fi])
        # Only tooth <-> gingiva flips in band
        neigh = list(g.neighbors[fi])
        if not neigh:
            continue
        tooth_votes = [int(out[j]) for j in neigh if int(out[j]) >= 0]
        ging_n = sum(1 for j in neigh if int(out[j]) == BACKGROUND_LABEL)
        if cur >= 0:
            # Candidate: flip tooth fringe → gingiva when poorly supported
            if ging_n == 0:
                continue
            same = sum(1 for j in neigh if int(out[j]) == cur)
            if same >= len(neigh) - 1 and curvature[fi] < 0.55:
                continue
            # Forbid if would create tooth-tooth confusion: only one tooth id nearby
            uniq_teeth = set(tooth_votes)
            if len(uniq_teeth - {cur}) > 0 and same < 2:
                continue
            agree_g = ging_n / max(1, len(neigh))
            score = _candidate_score(
                method=method,
                curvature=float(curvature[fi]),
                concavity=float(concavity[fi]),
                neighbor_agree=agree_g,
                label_proximity=1.0 - same / max(1, len(neigh)),
            )
            # Flip weakly-held tooth fringe into gingiva when fold + gingiva agree.
            if score >= 0.62 and agree_g >= 0.4 and same <= len(neigh) // 2:
                out[fi] = BACKGROUND_LABEL
                changed += 1
        elif cur == BACKGROUND_LABEL:
            if not tooth_votes:
                continue
            # Majority tooth neighbor id
            counts: dict[int, int] = {}
            for t in tooth_votes:
                counts[t] = counts.get(t, 0) + 1
            target = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if len(counts) > 1:
                continue  # ambiguous multi-tooth — never invent tooth-tooth merge
            same_g = ging_n
            agree_t = counts[target] / max(1, len(neigh))
            score = _candidate_score(
                method=method,
                curvature=float(curvature[fi]),
                concavity=float(concavity[fi]),
                neighbor_agree=agree_t,
                label_proximity=agree_t,
            )
            if score >= 0.68 and agree_t >= 0.5 and same_g <= len(neigh) // 2:
                if float(curvature[fi]) < 0.45 and method != CurvatureBoundaryMethod.FULL_SCORED:
                    continue
                out[fi] = target
                changed += 1

    # Safety gates
    reject_reason: str | None = None
    accepted = True
    if int(np.count_nonzero(out >= 0) == 0):
        accepted = False
        reject_reason = "no_tooth_faces"
    # tooth_i -> tooth_j forbidden
    for fi in range(len(out)):
        a, b = int(v5_faces[fi]), int(out[fi])
        if a >= 0 and b >= 0 and a != b:
            accepted = False
            reject_reason = "tooth_to_tooth_reassignment"
            break
    # stable interior protection
    stable_changed = int(np.count_nonzero((out != v5_faces) & stable))
    if stable_changed > 0:
        accepted = False
        reject_reason = "stable_interior_changed"
    # excessive change
    if changed / max(1, g.face_count) > _MAX_CHANGED_FRACTION:
        accepted = False
        reject_reason = "excessive_boundary_movement"
    # TT crossings must not increase
    m_before = _boundary_metrics(g, v5_faces, curvature)
    m_after = _boundary_metrics(g, out, curvature)
    if m_after["tooth_tooth_crossing_count"] > m_before["tooth_tooth_crossing_count"]:
        accepted = False
        reject_reason = "increased_tooth_tooth_crossings"

    if not accepted:
        out = v5_faces.copy()
        changed = 0
        stable_changed = 0
        m_after = m_before

    refined_vertex = transfer_face_labels_to_vertices_fast(
        tris,
        out,
        g,
        method=LabelTransferMethod.INCIDENT_MAJORITY,
        vertex_count=len(verts),
        vertices=verts,
        seed_vertex_labels=v5_vertex,
    )
    # Preserve non-band vertex labels exactly when face labels unchanged for incident set
    if not accepted:
        refined_vertex = v5_vertex.copy()

    vert_changed = int(np.count_nonzero(refined_vertex != v5_vertex))
    metrics = {
        **m_after,
        "changed_face_count": float(changed if accepted else 0),
        "changed_vertex_label_count": float(vert_changed if accepted else 0),
        "mean_geodesic_boundary_displacement": float(
            min(3.0, changed / max(1.0, m_before["boundary_length"])) if accepted else 0.0
        ),
        "maximum_boundary_displacement": float(_BAND_RINGS if accepted and changed else 0.0),
        "changed_stable_interior_faces": float(stable_changed),
    }

    return CurvatureBoundaryResult(
        arch=arch,
        method=method.value,
        version=CURVATURE_BOUNDARY_VERSION,
        truth_kind=TRUTH_KIND,
        parent_v5_refinement_hash=parent_v5_refinement_hash,
        refinement_hash=_sha_i64(out),
        face_labels=out,
        vertex_labels=refined_vertex,
        accepted=accepted,
        reject_reason=reject_reason,
        metrics=metrics,
    )


def result_to_dict(result: CurvatureBoundaryResult) -> dict[str, Any]:
    return {
        "curvature_boundary_version": result.version,
        "truth_kind": result.truth_kind,
        "method": result.method,
        "parent_v5_refinement_hash": result.parent_v5_refinement_hash,
        "refinement_hash": result.refinement_hash,
        "accepted": result.accepted,
        "reject_reason": result.reject_reason,
        "metrics": result.metrics,
    }
