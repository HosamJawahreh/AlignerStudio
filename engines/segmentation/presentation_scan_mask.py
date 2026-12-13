"""PRESENTATION_SCAN_MASK — hide peripheral scan fringe without mutating source (UX-2R v6).

Canonical ORIGINAL_SOURCE_LABELED geometry stays untouched.
This module only produces a PRESENTATION_ONLY keep-face mask.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.face_graph import FaceGraph, build_face_graph
from engines.segmentation.face_masks import BACKGROUND_LABEL

PRESENTATION_SCAN_MASK_VERSION = "ux2r_presentation_scan_mask_v1"
TRUTH_STATE = "PRESENTATION_ONLY"

# Fail-closed caps
_MAX_HIDE_FRACTION = 0.18
_MAX_BOUNDARY_RINGS = 14
_CERVICAL_PROTECT_RINGS = 5
_TINY_COMPONENT_FACES = 120
_HIDE_SMOOTH_RINGS = 2


class PresentationTrimMethod(str, Enum):
    FULL_SOURCE = "A_full_source"
    CONSERVATIVE_TRIM = "B_conservative_presentation_trim"
    TRIM_PLUS_CLEANUP = "C_trim_plus_peripheral_cleanup"


@dataclass(frozen=True)
class PresentationScanMask:
    arch: str
    method: str
    version: str
    truth_state: str
    source_sha: str
    source_face_count: int
    source_vertex_count: int
    keep_faces: np.ndarray  # bool[F]
    hidden_face_count: int
    hidden_vertex_count: int
    retained_coverage: float
    peripheral_component_count: int
    rejected: bool
    reject_reason: str | None
    mask_hash: str


def _sha_bools(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _boundary_faces(faces: np.ndarray, face_count: int) -> np.ndarray:
    """Faces incident to an open (non-manifold-paired) mesh edge."""
    from collections import defaultdict

    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(np.asarray(faces, dtype=np.int64)):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    is_boundary = np.zeros(face_count, dtype=bool)
    for flist in edge_faces.values():
        if len(flist) == 1:
            is_boundary[flist[0]] = True
    return is_boundary


def dilate_face_mask(
    graph: FaceGraph, seed: np.ndarray, rings: int
) -> np.ndarray:
    out = np.asarray(seed, dtype=bool).copy()
    frontier = np.flatnonzero(out).tolist()
    for _ in range(max(0, rings)):
        nxt: list[int] = []
        for fi in frontier:
            for gj in graph.neighbors[fi]:
                if not out[gj]:
                    out[gj] = True
                    nxt.append(gj)
        frontier = nxt
        if not frontier:
            break
    return out


def face_labels_from_vertices(
    faces: np.ndarray, vertex_labels: np.ndarray
) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    out = np.empty(len(faces), dtype=np.int64)
    for i, (a, b, c) in enumerate(faces):
        votes = (int(labs[a]), int(labs[b]), int(labs[c]))
        counts: dict[int, int] = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        out[i] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return out


def _connected_components(graph: FaceGraph, active: np.ndarray) -> list[np.ndarray]:
    visited = np.zeros(graph.face_count, dtype=bool)
    comps: list[np.ndarray] = []
    for start in np.flatnonzero(active):
        if visited[start]:
            continue
        stack = [int(start)]
        visited[start] = True
        members: list[int] = []
        while stack:
            u = stack.pop()
            members.append(u)
            for v in graph.neighbors[u]:
                if active[v] and not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(np.asarray(members, dtype=np.int64))
    comps.sort(key=lambda c: (-len(c), int(c.min()) if len(c) else 0))
    return comps


def _hidden_vertex_count(faces: np.ndarray, keep: np.ndarray, vertex_count: int) -> int:
    """Vertices that appear only on hidden faces (presentation coverage proxy)."""
    faces = np.asarray(faces, dtype=np.int64)
    keep = np.asarray(keep, dtype=bool)
    on_keep = np.zeros(vertex_count, dtype=bool)
    on_any = np.zeros(vertex_count, dtype=bool)
    for fi, tri in enumerate(faces):
        on_any[tri] = True
        if keep[fi]:
            on_keep[tri] = True
    return int(np.count_nonzero(on_any & ~on_keep))


def build_presentation_scan_mask(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    source_sha: str,
    method: PresentationTrimMethod = PresentationTrimMethod.CONSERVATIVE_TRIM,
    graph: FaceGraph | None = None,
) -> PresentationScanMask:
    """Build PRESENTATION_ONLY keep-face mask. Source arrays are never modified."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    n_faces = len(tris)
    n_verts = len(verts)
    keep = np.ones(n_faces, dtype=bool)
    rejected = False
    reject_reason: str | None = None
    peripheral_components = 0

    if method == PresentationTrimMethod.FULL_SOURCE or n_faces == 0:
        return PresentationScanMask(
            arch=arch,
            method=method.value,
            version=PRESENTATION_SCAN_MASK_VERSION,
            truth_state=TRUTH_STATE,
            source_sha=source_sha,
            source_face_count=n_faces,
            source_vertex_count=n_verts,
            keep_faces=keep,
            hidden_face_count=0,
            hidden_vertex_count=0,
            retained_coverage=1.0,
            peripheral_component_count=0,
            rejected=False,
            reject_reason=None,
            mask_hash=_sha_bools(keep),
        )

    g = graph or build_face_graph(verts, tris)
    face_lab = face_labels_from_vertices(tris, labs)
    tooth_faces = face_lab >= 0
    gingiva_faces = face_lab == BACKGROUND_LABEL

    # Protect tooth faces and a cervical collar of gingiva near teeth.
    protect = dilate_face_mask(g, tooth_faces, _CERVICAL_PROTECT_RINGS)

    boundary = _boundary_faces(tris, n_faces)
    fringe_band = dilate_face_mask(g, boundary, _MAX_BOUNDARY_RINGS)

    # Hide only gingiva in the peripheral fringe band, never protected cervical/tooth.
    hide = fringe_band & gingiva_faces & ~protect

    # Morphological smooth of the hide set (presentation silhouette only).
    if np.any(hide):
        hide = dilate_face_mask(g, hide, _HIDE_SMOOTH_RINGS) & gingiva_faces & ~protect

    if method == PresentationTrimMethod.TRIM_PLUS_CLEANUP:
        # Additionally hide tiny gingiva-only components outside the main body.
        comps = _connected_components(g, np.ones(n_faces, dtype=bool))
        if comps:
            for comp in comps[1:]:
                if len(comp) > _TINY_COMPONENT_FACES:
                    continue
                if np.any(tooth_faces[comp]):
                    continue  # never drop a tooth-bearing component
                if np.any(protect[comp]):
                    continue
                peripheral_components += 1
                hide[comp] = True

    # Fail closed: never hide tooth faces; never hide too much.
    if np.any(hide & tooth_faces):
        hide[:] = False
        rejected = True
        reject_reason = "would_hide_tooth_faces"
    hide_count = int(np.count_nonzero(hide))
    if hide_count / max(1, n_faces) > _MAX_HIDE_FRACTION:
        hide[:] = False
        rejected = True
        reject_reason = "hide_fraction_exceeded"
    # Fail closed if cervical protect would be materially bitten (should be empty by construction)
    if np.any(hide & protect & gingiva_faces & ~fringe_band):
        hide[:] = False
        rejected = True
        reject_reason = "would_hide_protected_cervical"

    keep = ~hide
    if not bool(np.any(keep)):
        keep = np.ones(n_faces, dtype=bool)
        rejected = True
        reject_reason = "empty_keep_mask"

    hidden = int(np.count_nonzero(~keep))
    return PresentationScanMask(
        arch=arch,
        method=method.value,
        version=PRESENTATION_SCAN_MASK_VERSION,
        truth_state=TRUTH_STATE,
        source_sha=source_sha,
        source_face_count=n_faces,
        source_vertex_count=n_verts,
        keep_faces=keep,
        hidden_face_count=hidden,
        hidden_vertex_count=_hidden_vertex_count(tris, keep, n_verts),
        retained_coverage=float(np.count_nonzero(keep) / max(1, n_faces)),
        peripheral_component_count=peripheral_components,
        rejected=rejected,
        reject_reason=reject_reason,
        mask_hash=_sha_bools(keep),
    )


def mask_to_dict(mask: PresentationScanMask) -> dict[str, Any]:
    return {
        "presentation_scan_mask_version": mask.version,
        "truth_state": mask.truth_state,
        "method": mask.method,
        "source_sha": mask.source_sha,
        "source_face_count": mask.source_face_count,
        "source_vertex_count": mask.source_vertex_count,
        "hidden_face_count": mask.hidden_face_count,
        "hidden_vertex_count": mask.hidden_vertex_count,
        "retained_coverage": mask.retained_coverage,
        "peripheral_component_count": mask.peripheral_component_count,
        "rejected": mask.rejected,
        "reject_reason": mask.reject_reason,
        "mask_hash": mask.mask_hash,
        "keep_faces": mask.keep_faces.astype(bool).tolist(),
    }
