"""ORIGINAL_SOURCE_LABELED — high-res source-backed segmentation presentation (UX-2R v5).

Source geometry remains byte/coordinate/topology identical.
No extraction, remesh, cap, or fairing of the segmentation view mesh.

FROZEN for UX-2R v6: presentation trim / curvature boundary are layers ABOVE this
module. Do not mutate this representation or replace it with reconstructed meshes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.boundary_refinement import (
    apply_island_cleanup,
    model_prediction_snapshot,
    refine_graphcut_icm,
)
from engines.segmentation.face_graph import FaceGraph
from engines.segmentation.face_masks import BACKGROUND_LABEL

AMBIGUOUS_LABEL = -2

LABEL_TRANSFER_VERSION = "ux2r_highres_label_transfer_v1"
SURFACE_MODE = "ORIGINAL_SOURCE_LABELED"


class LabelTransferMethod(str, Enum):
    NEAREST_FACE = "A_nearest_incident_face_majority"
    NORMAL_AWARE = "B_normal_aware_incident"
    GEODESIC_LOCAL = "C_geodesic_local_neighborhood"
    INCIDENT_MAJORITY = "D_incident_face_majority"  # verified inverse of majority map


@dataclass(frozen=True)
class OriginalSourceLabeledArch:
    arch: str
    source_sha: str
    prepared_sha: str | None
    source_vertex_count: int
    source_face_count: int
    vertices: np.ndarray  # identical to source
    faces: np.ndarray
    vertex_labels_model: np.ndarray  # immutable MODEL_PREDICTION (vertex)
    vertex_labels_refined: np.ndarray  # after transfer from graph-cut faces
    face_labels_model: np.ndarray
    face_labels_graphcut: np.ndarray
    model_snapshot_hash: str
    refinement_hash: str
    label_transfer_method: str
    label_transfer_version: str
    geometry_delta: float
    truth_state: str
    clinical_verification: bool


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def geometry_delta(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if len(a) else 0.0


def transfer_face_labels_to_vertices_fast(
    faces: np.ndarray,
    face_labels: np.ndarray,
    graph: FaceGraph,
    *,
    method: LabelTransferMethod,
    vertex_count: int,
    vertices: np.ndarray | None = None,
    seed_vertex_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Optimized transfer using precomputed incidence."""
    face_labels = np.asarray(face_labels, dtype=np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    verts = (
        np.asarray(vertices, dtype=np.float64)
        if vertices is not None
        else None
    )
    out = (
        np.asarray(seed_vertex_labels, dtype=np.int64).copy()
        if seed_vertex_labels is not None
        else np.full(vertex_count, BACKGROUND_LABEL, dtype=np.int64)
    )
    incident: list[list[int]] = [[] for _ in range(vertex_count)]
    for fi, tri in enumerate(faces):
        for vi in tri:
            incident[int(vi)].append(fi)

    for vi in range(vertex_count):
        faces_i = incident[vi]
        if not faces_i:
            continue
        # Never invent labels: ignore ambiguous faces; keep seed when no decisive vote.
        decisive = [fi for fi in faces_i if int(face_labels[fi]) != AMBIGUOUS_LABEL]
        if not decisive:
            continue
        if method == LabelTransferMethod.NEAREST_FACE:
            vpos = verts[vi] if verts is not None else graph.centroids[decisive].mean(axis=0)
            best = min(
                decisive,
                key=lambda fi: float(np.linalg.norm(graph.centroids[fi] - vpos)),
            )
            out[vi] = int(face_labels[best])
        elif method == LabelTransferMethod.NORMAL_AWARE:
            nrm = graph.normals[decisive].mean(axis=0)
            nlen = float(np.linalg.norm(nrm))
            if nlen > 1e-12:
                nrm /= nlen
            scores: dict[int, float] = {}
            for fi in decisive:
                w = max(0.05, float(np.dot(graph.normals[fi], nrm)))
                lab = int(face_labels[fi])
                scores[lab] = scores.get(lab, 0.0) + w
            out[vi] = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        elif method == LabelTransferMethod.GEODESIC_LOCAL:
            band = set(decisive)
            for fi in list(decisive):
                band.update(
                    gj
                    for gj in graph.neighbors[fi]
                    if int(face_labels[gj]) != AMBIGUOUS_LABEL
                )
            counts: dict[int, int] = {}
            for fi in band:
                lab = int(face_labels[fi])
                if lab == AMBIGUOUS_LABEL:
                    continue
                counts[lab] = counts.get(lab, 0) + 1
            if counts:
                out[vi] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        else:
            counts = {}
            for fi in decisive:
                lab = int(face_labels[fi])
                counts[lab] = counts.get(lab, 0) + 1
            out[vi] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return out


def build_original_source_labeled(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    source_sha: str,
    prepared_sha: str | None = None,
    transfer: LabelTransferMethod = LabelTransferMethod.INCIDENT_MAJORITY,
) -> OriginalSourceLabeledArch:
    """Build SEGMENTED presentation package on the original source mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_instances, dtype=np.int64)
    source_ref = verts.copy()

    model, graph = model_prediction_snapshot(
        verts, tris, labs, source_sha256=source_sha, prepared_sha256=prepared_sha
    )
    graphcut = refine_graphcut_icm(model, graph)
    graphcut, _ = apply_island_cleanup(graphcut, graph)

    refined_vertex = transfer_face_labels_to_vertices_fast(
        tris,
        graphcut.face_instance,
        graph,
        method=transfer,
        vertex_count=len(verts),
        vertices=verts,
        seed_vertex_labels=labs,
    )

    delta = geometry_delta(source_ref, verts)
    return OriginalSourceLabeledArch(
        arch=arch,
        source_sha=source_sha,
        prepared_sha=prepared_sha or source_sha,
        source_vertex_count=int(len(verts)),
        source_face_count=int(len(tris)),
        vertices=verts,
        faces=tris,
        vertex_labels_model=labs.copy(),
        vertex_labels_refined=refined_vertex,
        face_labels_model=model.face_instance.copy(),
        face_labels_graphcut=graphcut.face_instance.copy(),
        model_snapshot_hash=model.snapshot_sha256,
        refinement_hash=graphcut.snapshot_sha256,
        label_transfer_method=transfer.value,
        label_transfer_version=LABEL_TRANSFER_VERSION,
        geometry_delta=delta,
        truth_state="SEGMENTED",
        clinical_verification=False,
    )


def package_to_dict(arch_pack: OriginalSourceLabeledArch) -> dict[str, Any]:
    return {
        "segmentation_surface_mode": SURFACE_MODE,
        "arch": arch_pack.arch,
        "source_sha": arch_pack.source_sha,
        "prepared_sha": arch_pack.prepared_sha,
        "source_vertex_count": arch_pack.source_vertex_count,
        "source_face_count": arch_pack.source_face_count,
        "model_snapshot_hash": arch_pack.model_snapshot_hash,
        "refinement_hash": arch_pack.refinement_hash,
        "label_domain": "per_vertex",
        "label_transfer_method": arch_pack.label_transfer_method,
        "label_transfer_version": arch_pack.label_transfer_version,
        "geometry_delta": arch_pack.geometry_delta,
        "changed_geometry": arch_pack.geometry_delta != 0.0,
        "truth_state": arch_pack.truth_state,
        "clinical_verification": arch_pack.clinical_verification,
        "vertices": arch_pack.vertices.tolist(),
        "faces": arch_pack.faces.tolist(),
        "vertex_labels_model": arch_pack.vertex_labels_model.tolist(),
        "vertex_labels_refined": arch_pack.vertex_labels_refined.tolist(),
    }


def label_metrics(
    graph: FaceGraph,
    vertex_labels: np.ndarray,
    faces: np.ndarray,
) -> dict[str, float]:
    """Boundary / island proxies on vertex-labeled source mesh."""
    faces = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    # Face labels via majority for crossing counts
    face_lab = np.empty(len(faces), dtype=np.int64)
    for i, (a, b, c) in enumerate(faces):
        votes = [int(labs[a]), int(labs[b]), int(labs[c])]
        # majority
        counts: dict[int, int] = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        face_lab[i] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    tg = 0
    tt = 0
    zig = 0
    for fi in range(graph.face_count):
        for gj in graph.neighbors[fi]:
            if gj <= fi:
                continue
            la, lb = int(face_lab[fi]), int(face_lab[gj])
            if la == lb:
                continue
            if (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL):
                tg += 1
            elif la >= 0 and lb >= 0:
                tt += 1
        foreign = [
            int(face_lab[g])
            for g in graph.neighbors[fi]
            if int(face_lab[g]) != int(face_lab[fi])
        ]
        if len(foreign) >= 3 and len(set(foreign)) >= 2:
            zig += 1

    # Isolated tiny components (vertex-connected same label)
    visited = np.zeros(len(labs), dtype=bool)
    islands = 0
    # Build vertex adjacency from faces
    adj: list[set[int]] = [set() for _ in range(len(labs))]
    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    for vi in range(len(labs)):
        if visited[vi] or int(labs[vi]) < 0:
            continue
        # BFS component size
        stack = [vi]
        visited[vi] = True
        size = 0
        lab = int(labs[vi])
        while stack:
            u = stack.pop()
            size += 1
            for w in adj[u]:
                if not visited[w] and int(labs[w]) == lab:
                    visited[w] = True
                    stack.append(w)
        if size < 40:
            islands += 1

    return {
        "tooth_gingiva_crossing_count": float(tg),
        "tooth_tooth_crossing_count": float(tt),
        "one_ring_boundary_zigzags": float(zig),
        "tiny_tooth_islands": float(islands),
        "source_geometry_delta": 0.0,
    }


def boundary_field_concavity(
    graph: FaceGraph,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
) -> np.ndarray:
    """Presentation-only scalar field in [0,1] near TG boundary (not clinical truth)."""
    labs = np.asarray(vertex_labels, dtype=np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    field = np.zeros(len(labs), dtype=np.float64)
    for fi in range(graph.face_count):
        a, b, c = (int(x) for x in faces[fi])
        corners = [labs[a], labs[b], labs[c]]
        has_t = any(x >= 0 for x in corners)
        has_g = any(x == BACKGROUND_LABEL for x in corners)
        if not (has_t and has_g):
            continue
        # Concavity proxy from dihedral mean
        dihs = graph.dihedral[fi]
        fold = float(np.mean(dihs)) if dihs else 0.0
        strength = float(np.clip(fold / np.pi, 0.0, 1.0))
        for vi in (a, b, c):
            field[vi] = max(field[vi], 0.55 + 0.45 * strength)
    return field
