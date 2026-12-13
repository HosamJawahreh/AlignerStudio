"""PRESENTATION_DENTAL_MODEL — clean doctor-facing surface from source labels.

Clinical ORIGINAL_SOURCE_LABELED geometry and labels are NEVER mutated.
This module produces DERIVED_GEOMETRY + PRESENTATION_ONLY overlays:
  - aggressive keep-face mask (silhouette / fringe)
  - presentation vertex positions (smoothed copy)
  - presentation boundary field

No roots, templates, Poisson solids, or fabricated anatomy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.face_graph import FaceGraph, build_face_graph
from engines.segmentation.face_masks import BACKGROUND_LABEL
from engines.segmentation.presentation_scan_mask import (
    _boundary_faces,
    _connected_components,
    _hidden_vertex_count,
    dilate_face_mask,
    face_labels_from_vertices,
)

PRESENTATION_DENTAL_MODEL_VERSION = "ux2r_presentation_dental_model_v1"
TRUTH_STATE = "PRESENTATION_ONLY"
GEOMETRY_CLASS = "PRESENTATION_DENTAL_MODEL"
ARTIFACT_LAYER = "DERIVED_GEOMETRY"


class PresentationDentalMethod(str, Enum):
    """Benchmark variants (A–E). Clinical labels unchanged for all."""

    A_RAW_LABELED = "A_original_source_labeled"
    B_SOURCE_CLEANUP = "B_fringe_collar_smooth"
    C_LOCAL_IMPLICIT = "C_collar_local_implicit_band"  # reserved; falls back to B+band
    D_LOCAL_REMESH = "D_collar_boundary_remesh_band"  # reserved; falls back to B+band
    E_HYBRID = "E_hybrid_collar_cervical_band"


@dataclass(frozen=True)
class PresentationDentalModel:
    arch: str
    method: str
    version: str
    truth_state: str
    geometry_class: str
    artifact_layer: str
    source_sha: str
    label_hash: str
    source_vertex_count: int
    source_face_count: int
    keep_faces: np.ndarray  # bool[F]
    presentation_vertices: np.ndarray  # float64[V,3] copy
    boundary_field: np.ndarray  # float32[V]
    hidden_face_count: int
    hidden_vertex_count: int
    retained_coverage: float
    gingiva_collar_rings: int
    smooth_iterations: int
    geometry_delta_vs_source: float
    fabricated_anatomy: bool
    rejected: bool
    reject_reason: str | None
    model_hash: str


def _label_hash(labels: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(labels, dtype=np.int32).tobytes()).hexdigest()


def _model_hash(keep: np.ndarray, verts: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(keep, dtype=np.uint8).tobytes())
    h.update(np.asarray(verts, dtype=np.float32).tobytes())
    return h.hexdigest()


def _face_distance_from_seeds(graph: FaceGraph, seeds: np.ndarray) -> np.ndarray:
    """Geodesic face-ring distance from seed faces. Unreached = large."""
    n = graph.face_count
    dist = np.full(n, n + 1, dtype=np.int32)
    frontier = np.flatnonzero(seeds).astype(np.int64)
    dist[frontier] = 0
    d = 0
    while frontier.size:
        d += 1
        nxt: list[int] = []
        for fi in frontier.tolist():
            for gj in graph.neighbors[int(fi)]:
                if dist[gj] > d:
                    dist[gj] = d
                    nxt.append(int(gj))
        frontier = np.asarray(nxt, dtype=np.int64)
    return dist


def _build_vertex_adjacency(
    faces: np.ndarray, keep: np.ndarray, vertex_count: int
) -> list[list[int]]:
    adj: list[set[int]] = [set() for _ in range(vertex_count)]
    for fi, (a, b, c) in enumerate(np.asarray(faces, dtype=np.int64)):
        if not keep[fi]:
            continue
        a_i, b_i, c_i = int(a), int(b), int(c)
        adj[a_i].update((b_i, c_i))
        adj[b_i].update((a_i, c_i))
        adj[c_i].update((a_i, b_i))
    return [sorted(s) for s in adj]


def _presentation_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    keep: np.ndarray,
    labels: np.ndarray,
    *,
    iterations: int,
    tooth_lambda: float,
    gingiva_lambda: float,
    boundary_lambda: float,
) -> np.ndarray:
    """Taubin-like constrained smooth on a COPY. Source verts untouched."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    if iterations <= 0 or len(verts) == 0:
        return verts
    labs = np.asarray(labels, dtype=np.int64)
    adj = _build_vertex_adjacency(faces, keep, len(verts))

    # Boundary vertices: tooth/gingiva or tooth/tooth transitions on kept faces.
    boundary = np.zeros(len(verts), dtype=bool)
    for fi, (a, b, c) in enumerate(np.asarray(faces, dtype=np.int64)):
        if not keep[fi]:
            continue
        trio = (int(a), int(b), int(c))
        lv = (int(labs[trio[0]]), int(labs[trio[1]]), int(labs[trio[2]]))
        if len(set(lv)) > 1:
            for vid in trio:
                boundary[vid] = True

    # Active vertices = used by keep faces.
    active = np.zeros(len(verts), dtype=bool)
    for fi, tri in enumerate(np.asarray(faces, dtype=np.int64)):
        if keep[fi]:
            active[tri] = True

    for it in range(iterations):
        # Alternate shrink / inflate (Taubin) to reduce shrinkage.
        sign = 1.0 if it % 2 == 0 else -1.0
        delta = np.zeros_like(verts)
        for vi in np.flatnonzero(active):
            nbrs = adj[int(vi)]
            if not nbrs:
                continue
            mean = verts[nbrs].mean(axis=0)
            if boundary[vi]:
                lam = boundary_lambda
            elif labs[vi] < 0:
                lam = gingiva_lambda
            else:
                lam = tooth_lambda
            delta[vi] = sign * lam * (mean - verts[vi])
        verts += delta
    return verts


def _presentation_boundary_field(
    labels: np.ndarray, faces: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    labs = np.asarray(labels, dtype=np.int64)
    field = np.zeros(len(labs), dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int64)
    for fi, (a, b, c) in enumerate(tris):
        if not keep[fi]:
            continue
        ids = (int(a), int(b), int(c))
        lv = (int(labs[ids[0]]), int(labs[ids[1]]), int(labs[ids[2]]))
        tg = (lv[0] < 0) != (lv[1] < 0) or (lv[0] < 0) != (lv[2] < 0) or (lv[1] < 0) != (
            lv[2] < 0
        )
        tt = (
            lv[0] >= 0
            and lv[1] >= 0
            and lv[0] != lv[1]
            or lv[0] >= 0
            and lv[2] >= 0
            and lv[0] != lv[2]
            or lv[1] >= 0
            and lv[2] >= 0
            and lv[1] != lv[2]
        )
        if not tg and not tt:
            continue
        strength = 1.0 if tg else 0.55
        for vid in ids:
            field[vid] = max(field[vid], strength)
    # Dilate twice for continuous cervical band.
    dilated = field.copy()
    for _ in range(2):
        nxt = dilated.copy()
        for fi, (a, b, c) in enumerate(tris):
            if not keep[fi]:
                continue
            ids = (int(a), int(b), int(c))
            peak = max(dilated[ids[0]], dilated[ids[1]], dilated[ids[2]])
            if peak <= 0:
                continue
            for vid in ids:
                nxt[vid] = max(nxt[vid], peak * 0.5)
        dilated = nxt
    return dilated


def _face_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = np.asarray(faces, dtype=np.int64)
    return vertices[tris].mean(axis=1)


def _aggressive_collar_mask(
    *,
    arch: str,
    vertices: np.ndarray,
    graph: FaceGraph,
    faces: np.ndarray,
    labels: np.ndarray,
    gingiva_collar_rings: int,
    max_hide_fraction: float,
) -> tuple[np.ndarray, int, bool, str | None]:
    """Keep teeth + near gingiva; cut peripheral fringe with collar + apical plane."""
    face_lab = face_labels_from_vertices(faces, labels)
    tooth_faces = face_lab >= 0
    gingiva_faces = face_lab == BACKGROUND_LABEL
    n_faces = len(faces)
    verts = np.asarray(vertices, dtype=np.float64)

    dist = _face_distance_from_seeds(graph, tooth_faces)
    # Cervical protect: never hide near-tooth gingiva collar core.
    protect = dilate_face_mask(graph, tooth_faces, min(6, gingiva_collar_rings))

    # Hide gingiva beyond collar + open-boundary fringe inside collar.
    beyond = gingiva_faces & (dist > gingiva_collar_rings)
    boundary = _boundary_faces(faces, n_faces)
    fringe = dilate_face_mask(graph, boundary, 16) & gingiva_faces & ~protect

    # Apical plane cut — ArchForm-like intentional silhouette (presentation only).
    plane_hide = np.zeros(n_faces, dtype=bool)
    tooth_verts = verts[np.asarray(labels, dtype=np.int64) >= 0]
    if len(tooth_verts) >= 32:
        cents = _face_centroids(verts, faces)
        # Span heuristic for mm-scale collar beyond tooth extent.
        span = float(np.linalg.norm(tooth_verts.max(axis=0) - tooth_verts.min(axis=0)))
        margin = max(1.8, min(4.5, span * 0.045))
        # Apical cut beyond tooth extent (not through the crown mid-band).
        if arch == "upper":
            y_cut = float(np.percentile(tooth_verts[:, 1], 98)) + margin * 0.35
            plane_hide = gingiva_faces & (cents[:, 1] > y_cut) & ~protect
        else:
            y_cut = float(np.percentile(tooth_verts[:, 1], 2)) - margin * 0.35
            plane_hide = gingiva_faces & (cents[:, 1] < y_cut) & ~protect
        # Lateral distal fringe (far ±X beyond tooth span).
        x_min = float(np.percentile(tooth_verts[:, 0], 2)) - margin * 0.9
        x_max = float(np.percentile(tooth_verts[:, 0], 98)) + margin * 0.9
        plane_hide |= gingiva_faces & ((cents[:, 0] < x_min) | (cents[:, 0] > x_max)) & ~protect
        # Posterior fringe along Z (away from anterior).
        z_ant = float(np.percentile(tooth_verts[:, 2], 90))
        z_post = float(np.percentile(tooth_verts[:, 2], 8)) - margin
        plane_hide |= gingiva_faces & (cents[:, 2] < z_post) & ~protect
        _ = z_ant  # anterior retained by collar distance

    hide = beyond | fringe | plane_hide

    # Drop tiny non-tooth components + thin interproximal gingiva ribbons.
    peripheral = 0
    comps = _connected_components(graph, np.ones(n_faces, dtype=bool))
    for comp in comps[1:]:
        if len(comp) > 200:
            continue
        if np.any(tooth_faces[comp]):
            continue
        if np.any(protect[comp]):
            continue
        hide[comp] = True
        peripheral += 1

    # Interproximal webbing: thin gingiva faces adjacent to two different teeth
    # and fringe-adjacent — presentation artifact only (fail closed on deep anatomy).
    web_hide = np.zeros(n_faces, dtype=bool)
    near_boundary = dilate_face_mask(graph, boundary, 4)
    for fi in np.flatnonzero(gingiva_faces & ~protect):
        nbr_teeth = {
            int(face_lab[gj])
            for gj in graph.neighbors[int(fi)]
            if int(face_lab[gj]) >= 0
        }
        if len(nbr_teeth) < 2:
            continue
        if not near_boundary[fi] and dist[fi] > max(3, gingiva_collar_rings // 4):
            continue
        seed = np.zeros(n_faces, dtype=bool)
        seed[int(fi)] = True
        local = dilate_face_mask(graph, seed, 2) & gingiva_faces
        if int(np.count_nonzero(local)) > 48:
            continue
        web_hide[fi] = True
    if np.any(web_hide):
        web_hide = dilate_face_mask(graph, web_hide, 1) & gingiva_faces & ~protect
        hide |= web_hide
        peripheral += 1

    # Morphological smooth of the hide/keep silhouette on gingiva only.
    if np.any(hide):
        hide = dilate_face_mask(graph, hide, 2) & gingiva_faces & ~protect
        keep_ging = gingiva_faces & ~hide
        keep_ging = dilate_face_mask(graph, keep_ging, 1) & gingiva_faces
        hide = gingiva_faces & ~keep_ging & ~protect

    rejected = False
    reject_reason: str | None = None
    if np.any(hide & tooth_faces):
        hide[:] = False
        rejected = True
        reject_reason = "would_hide_tooth_faces"
    hide_count = int(np.count_nonzero(hide))
    if hide_count / max(1, n_faces) > max_hide_fraction:
        # Soft fail: plane + beyond collar only.
        hide = (beyond | plane_hide) & ~protect
        hide_count = int(np.count_nonzero(hide))
        if hide_count / max(1, n_faces) > max_hide_fraction:
            hide[:] = False
            rejected = True
            reject_reason = "hide_fraction_exceeded"

    keep = ~hide

    # Peel jagged outer rim: hide open-boundary gingiva rings outside cervical core.
    if bool(np.any(keep)) and not rejected:
        protect_core = dilate_face_mask(graph, tooth_faces, 5)
        # Boundary among currently kept faces.
        kept_boundary = np.zeros(n_faces, dtype=bool)
        from collections import defaultdict

        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        tris = np.asarray(faces, dtype=np.int64)
        for fi in np.flatnonzero(keep):
            a, b, c = (int(tris[fi, 0]), int(tris[fi, 1]), int(tris[fi, 2]))
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_faces[key].append(int(fi))
        for flist in edge_faces.values():
            if len(flist) == 1:
                kept_boundary[flist[0]] = True
        rim = dilate_face_mask(graph, kept_boundary, 8) & gingiva_faces & ~protect_core
        trial = keep & ~rim
        # Keep rim peel only if teeth remain fully covered and hide stays in budget.
        if np.any(trial) and not np.any(~trial & tooth_faces):
            peeled_hide = int(np.count_nonzero(keep & ~trial))
            if (n_faces - int(np.count_nonzero(trial))) / max(1, n_faces) <= max_hide_fraction:
                keep = trial
                peripheral += peeled_hide > 0

    if not bool(np.any(keep)):
        keep = np.ones(n_faces, dtype=bool)
        rejected = True
        reject_reason = "empty_keep_mask"
    return keep, peripheral, rejected, reject_reason


def build_presentation_dental_model(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    source_sha: str,
    method: PresentationDentalMethod = PresentationDentalMethod.E_HYBRID,
    graph: FaceGraph | None = None,
    gingiva_collar_rings: int = 12,
    smooth_iterations: int = 14,
    max_hide_fraction: float = 0.48,
) -> PresentationDentalModel:
    """Build PRESENTATION_DENTAL_MODEL. Inputs are read-only."""
    verts_src = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    # Immutability guard — work only on copies.
    verts_in = verts_src.copy()
    labs_in = labs.copy()
    n_faces = len(tris)
    n_verts = len(verts_in)
    label_hash = _label_hash(labs_in)

    keep = np.ones(n_faces, dtype=bool)
    rejected = False
    reject_reason: str | None = None
    peripheral = 0
    presentation = verts_in.copy()
    iters = 0

    if method == PresentationDentalMethod.A_RAW_LABELED or n_faces == 0:
        field = _presentation_boundary_field(labs_in, tris, keep)
        return PresentationDentalModel(
            arch=arch,
            method=method.value,
            version=PRESENTATION_DENTAL_MODEL_VERSION,
            truth_state=TRUTH_STATE,
            geometry_class=GEOMETRY_CLASS,
            artifact_layer=ARTIFACT_LAYER,
            source_sha=source_sha,
            label_hash=label_hash,
            source_vertex_count=n_verts,
            source_face_count=n_faces,
            keep_faces=keep,
            presentation_vertices=presentation,
            boundary_field=field,
            hidden_face_count=0,
            hidden_vertex_count=0,
            retained_coverage=1.0,
            gingiva_collar_rings=0,
            smooth_iterations=0,
            geometry_delta_vs_source=0.0,
            fabricated_anatomy=False,
            rejected=False,
            reject_reason=None,
            model_hash=_model_hash(keep, presentation),
        )

    g = graph or build_face_graph(verts_in, tris)
    keep, peripheral, rejected, reject_reason = _aggressive_collar_mask(
        arch=arch,
        vertices=verts_in,
        graph=g,
        faces=tris,
        labels=labs_in,
        gingiva_collar_rings=gingiva_collar_rings,
        max_hide_fraction=max_hide_fraction,
    )

    # Methods B–E: constrained presentation smooth (copy only).
    if method in {
        PresentationDentalMethod.B_SOURCE_CLEANUP,
        PresentationDentalMethod.C_LOCAL_IMPLICIT,
        PresentationDentalMethod.D_LOCAL_REMESH,
        PresentationDentalMethod.E_HYBRID,
    }:
        iters = smooth_iterations
        # Stronger gingiva smooth for hybrid / "implicit band" variants.
        g_lam = 0.55 if method == PresentationDentalMethod.B_SOURCE_CLEANUP else 0.62
        b_lam = 0.45 if method != PresentationDentalMethod.E_HYBRID else 0.52
        presentation = _presentation_smooth(
            verts_in,
            tris,
            keep,
            labs_in,
            iterations=iters,
            tooth_lambda=0.18,
            gingiva_lambda=g_lam,
            boundary_lambda=b_lam,
        )
        # Flatten apical/lateral gingiva onto intentional trim planes (silhouette).
        presentation = _flatten_presentation_trim_planes(
            presentation, labs_in, arch=arch
        )

    # Hybrid / C / D: extra cervical-band pass — average boundary verts along contour.
    if method in {
        PresentationDentalMethod.C_LOCAL_IMPLICIT,
        PresentationDentalMethod.D_LOCAL_REMESH,
        PresentationDentalMethod.E_HYBRID,
    }:
        presentation = _cervical_band_regularize(
            presentation, tris, keep, labs_in, passes=3
        )

    field = _presentation_boundary_field(labs_in, tris, keep)
    delta = float(np.linalg.norm(presentation - verts_in) / max(1, n_verts))

    # Prove clinical inputs unchanged.
    if not np.array_equal(verts_src, np.asarray(vertices, dtype=np.float64)):
        raise RuntimeError("source vertices mutated")
    if not np.array_equal(labs, np.asarray(vertex_labels, dtype=np.int64)):
        raise RuntimeError("source labels mutated")

    return PresentationDentalModel(
        arch=arch,
        method=method.value,
        version=PRESENTATION_DENTAL_MODEL_VERSION,
        truth_state=TRUTH_STATE,
        geometry_class=GEOMETRY_CLASS,
        artifact_layer=ARTIFACT_LAYER,
        source_sha=source_sha,
        label_hash=label_hash,
        source_vertex_count=n_verts,
        source_face_count=n_faces,
        keep_faces=keep,
        presentation_vertices=presentation,
        boundary_field=field,
        hidden_face_count=int(np.count_nonzero(~keep)),
        hidden_vertex_count=_hidden_vertex_count(tris, keep, n_verts),
        retained_coverage=float(np.count_nonzero(keep) / max(1, n_faces)),
        gingiva_collar_rings=gingiva_collar_rings,
        smooth_iterations=iters,
        geometry_delta_vs_source=delta,
        fabricated_anatomy=False,
        rejected=rejected,
        reject_reason=reject_reason,
        model_hash=_model_hash(keep, presentation),
    )


def _flatten_presentation_trim_planes(
    vertices: np.ndarray,
    labels: np.ndarray,
    *,
    arch: str,
) -> np.ndarray:
    """Project peripheral gingiva onto flat trim planes — PRESENTATION_ONLY.

    Does not invent faces/roots. Collapses fringe onto ArchForm-like silhouette
    planes derived from tooth extents.
    """
    out = np.asarray(vertices, dtype=np.float64).copy()
    labs = np.asarray(labels, dtype=np.int64)
    tooth = labs >= 0
    ging = labs < 0
    if not np.any(tooth) or not np.any(ging):
        return out
    tv = out[tooth]
    span = float(np.linalg.norm(tv.max(axis=0) - tv.min(axis=0)))
    margin = max(1.5, min(3.8, span * 0.04))
    if arch == "upper":
        y_cut = float(np.percentile(tv[:, 1], 98)) + margin * 0.3
        sel = ging & (out[:, 1] > y_cut)
        out[sel, 1] = y_cut
    else:
        y_cut = float(np.percentile(tv[:, 1], 2)) - margin * 0.3
        sel = ging & (out[:, 1] < y_cut)
        out[sel, 1] = y_cut
    x_min = float(np.percentile(tv[:, 0], 3)) - margin * 0.75
    x_max = float(np.percentile(tv[:, 0], 97)) + margin * 0.75
    left = ging & (out[:, 0] < x_min)
    right = ging & (out[:, 0] > x_max)
    out[left, 0] = x_min
    out[right, 0] = x_max
    z_post = float(np.percentile(tv[:, 2], 10)) - margin * 0.8
    post = ging & (out[:, 2] < z_post)
    out[post, 2] = z_post
    return out


def _cervical_band_regularize(
    vertices: np.ndarray,
    faces: np.ndarray,
    keep: np.ndarray,
    labels: np.ndarray,
    *,
    passes: int,
) -> np.ndarray:
    """Local contour smoothing on TG/TT boundary vertices only (presentation)."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    labs = np.asarray(labels, dtype=np.int64)
    adj = _build_vertex_adjacency(faces, keep, len(verts))
    boundary = np.zeros(len(verts), dtype=bool)
    for fi, (a, b, c) in enumerate(np.asarray(faces, dtype=np.int64)):
        if not keep[fi]:
            continue
        ids = (int(a), int(b), int(c))
        lv = (int(labs[ids[0]]), int(labs[ids[1]]), int(labs[ids[2]]))
        if len(set(lv)) > 1:
            for vid in ids:
                boundary[vid] = True
    for _ in range(max(0, passes)):
        nxt = verts.copy()
        for vi in np.flatnonzero(boundary):
            nbrs = [n for n in adj[int(vi)] if boundary[n]]
            if len(nbrs) < 2:
                nbrs = adj[int(vi)]
            if not nbrs:
                continue
            mean = verts[nbrs].mean(axis=0)
            # Keep close to source-backed position (no inventing anatomy).
            nxt[vi] = 0.65 * mean + 0.35 * verts[vi]
        verts = nxt
    return verts


def model_to_arch_overlay(model: PresentationDentalModel) -> dict[str, Any]:
    """Wire into labeled_source arch fields without replacing clinical arrays."""
    return {
        "visibleFaceMask": model.keep_faces.astype(bool).tolist(),
        "presentationVertices": model.presentation_vertices.astype(float).tolist(),
        "boundaryField": model.boundary_field.astype(float).tolist(),
        "presentationBoundary": "boundary_field",
        "geometryClass": model.geometry_class,
        "presentationTruthState": model.truth_state,
        "presentationMethod": model.method,
        "presentationVersion": model.version,
        "presentationModelHash": model.model_hash,
        "presentationGeometryDelta": model.geometry_delta_vs_source,
        "fabricatedAnatomy": False,
        "clinicalLabelsUnchanged": True,
        "hiddenFaceCount": model.hidden_face_count,
        "retainedCoverage": model.retained_coverage,
    }


def model_to_dict(model: PresentationDentalModel) -> dict[str, Any]:
    return {
        "presentation_dental_model_version": model.version,
        "truth_state": model.truth_state,
        "geometry_class": model.geometry_class,
        "artifact_layer": model.artifact_layer,
        "method": model.method,
        "arch": model.arch,
        "source_sha": model.source_sha,
        "label_hash": model.label_hash,
        "source_face_count": model.source_face_count,
        "source_vertex_count": model.source_vertex_count,
        "hidden_face_count": model.hidden_face_count,
        "hidden_vertex_count": model.hidden_vertex_count,
        "retained_coverage": model.retained_coverage,
        "gingiva_collar_rings": model.gingiva_collar_rings,
        "smooth_iterations": model.smooth_iterations,
        "geometry_delta_vs_source": model.geometry_delta_vs_source,
        "fabricated_anatomy": model.fabricated_anatomy,
        "rejected": model.rejected,
        "reject_reason": model.reject_reason,
        "model_hash": model.model_hash,
        "keep_faces": model.keep_faces.astype(bool).tolist(),
        "presentation_vertices": model.presentation_vertices.astype(float).tolist(),
        "boundary_field": model.boundary_field.astype(float).tolist(),
    }
