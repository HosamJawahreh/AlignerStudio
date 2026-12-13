"""Provenance-preserving segmentation boundary refinement.

Layers (never conflated):
  MODEL_PREDICTION              — immutable face labels from model/fixture mapping
  SEGMENTATION_DERIVED_REFINEMENT — deterministic graph/boundary post-process
  PRESENTATION_GEOMETRY         — optional curve smoothing only (not label truth)

Does not deform source vertices. Does not invent FDI or anatomy.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np

from engines.segmentation.face_graph import FACE_GRAPH_VERSION, FaceGraph, build_face_graph
from engines.segmentation.face_masks import (
    BACKGROUND_LABEL,
    FACE_MAP_VERSION,
    FaceMapPolicy,
    assign_faces,
    extract_cervical_boundaries,
    extract_gingiva_face_mask,
    extract_tooth_face_masks,
)

REFINEMENT_VERSION = "ux2r_boundary_refinement_v1"
UNARY_PRIOR_VERSION = "fixed_conservative_prior_v1"  # DERIVED, not model confidence


class RefinementMethod(str, Enum):
    MAJORITY = "majority_baseline"
    GRAPH_CUT = "graphcut_icm"
    BOUNDARY_LOCAL = "boundary_local"


class LayerKind(str, Enum):
    MODEL_PREDICTION = "MODEL_PREDICTION"
    SEGMENTATION_DERIVED_REFINEMENT = "SEGMENTATION_DERIVED_REFINEMENT"
    PRESENTATION_GEOMETRY = "PRESENTATION_GEOMETRY"


@dataclass(frozen=True)
class LabelSnapshot:
    """Immutable label map snapshot with provenance."""

    layer: str
    method: str
    method_version: str
    face_instance: np.ndarray
    source_sha256: str | None
    prepared_sha256: str | None
    snapshot_sha256: str
    notes: str

    def digest(self) -> str:
        return self.snapshot_sha256


def _hash_labels(face_instance: np.ndarray, *, salt: str) -> str:
    h = hashlib.sha256()
    h.update(salt.encode())
    h.update(np.asarray(face_instance, dtype=np.int64).tobytes())
    return h.hexdigest()


def model_prediction_snapshot(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    source_sha256: str | None = None,
    prepared_sha256: str | None = None,
) -> tuple[LabelSnapshot, FaceGraph]:
    """Layer 1: majority face map from immutable vertex labels (MODEL_PREDICTION)."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    tris = np.asarray(faces, dtype=np.int64).copy()
    labels = np.asarray(vertex_instances, dtype=np.int64).copy()
    assignment = assign_faces(verts, tris, labels, policy=FaceMapPolicy.MAJORITY)
    graph = build_face_graph(verts, tris)
    face_inst = np.asarray(assignment.face_instance, dtype=np.int64).copy()
    snap = LabelSnapshot(
        layer=LayerKind.MODEL_PREDICTION.value,
        method=RefinementMethod.MAJORITY.value,
        method_version=f"{FACE_MAP_VERSION}+{FACE_GRAPH_VERSION}",
        face_instance=face_inst,
        source_sha256=source_sha256,
        prepared_sha256=prepared_sha256,
        snapshot_sha256=_hash_labels(face_inst, salt="MODEL_PREDICTION"),
        notes=(
            "Immutable model/fixture-derived face labels (majority mapping). "
            "Not a clinical verification. Not FDI."
        ),
    )
    return snap, graph


def _pairwise_weight(
    graph: FaceGraph,
    fa: int,
    fb: int,
    dihedral: float,
    label_a: int,
    label_b: int,
) -> float:
    """High weight = prefer same label; low = cutting is cheap (boundary OK)."""
    if label_a == label_b:
        return 0.0
    na, nb = graph.normals[fa], graph.normals[fb]
    nsim = float(np.clip(np.dot(na, nb), -1.0, 1.0))
    dist = float(np.linalg.norm(graph.centroids[fa] - graph.centroids[fb]))
    # Concave / sharp fold (dihedral away from 0): cheap cut.
    fold = min(dihedral, abs(np.pi - dihedral))
    # Tooth↔gingiva or tooth↔tooth already different: protect anatomical cut.
    tooth_ging = (label_a >= 0 and label_b == BACKGROUND_LABEL) or (
        label_b >= 0 and label_a == BACKGROUND_LABEL
    )
    tooth_tooth = label_a >= 0 and label_b >= 0 and label_a != label_b
    if tooth_ging:
        # Cervical often concave: keep cut cheap when folded.
        return max(0.05, 0.35 * (nsim + 1.0) * np.exp(-fold * 2.0) * np.exp(-dist * 0.15))
    if tooth_tooth:
        # Never merge teeth cheaply.
        return 2.5 + 1.5 * max(0.0, nsim)
    # Ambiguous/other
    return 0.8 * (nsim + 1.0) * np.exp(-fold) * np.exp(-dist * 0.1)


def _boundary_band(graph: FaceGraph, labels: np.ndarray, *, rings: int) -> np.ndarray:
    n = graph.face_count
    band = np.zeros(n, dtype=bool)
    for fi in range(n):
        for gj in graph.neighbors[fi]:
            if labels[fi] != labels[gj]:
                band[fi] = True
                break
    frontier = set(np.flatnonzero(band).tolist())
    for _ in range(max(0, rings - 1)):
        nxt: set[int] = set()
        for fi in frontier:
            for gj in graph.neighbors[fi]:
                if not band[gj]:
                    band[gj] = True
                    nxt.add(gj)
        frontier = nxt
        if not frontier:
            break
    return band


def refine_graphcut_icm(
    model: LabelSnapshot,
    graph: FaceGraph,
    *,
    unary_mismatch: float = 3.0,
    iterations: int = 4,
    influence_rings: int = 4,
) -> LabelSnapshot:
    """Deterministic multi-label ICM refinement (MeshSegNet-inspired, not a copy).

    Unary strongly favors MODEL_PREDICTION labels using a fixed conservative prior
    (DERIVED — not model confidence). Updates are applied in an influence band
    around current cuts (wide rings) so tooth interiors stay locked to the model.
    """
    if model.layer != LayerKind.MODEL_PREDICTION.value:
        raise ValueError("graph-cut must start from MODEL_PREDICTION snapshot")
    labels = np.asarray(model.face_instance, dtype=np.int64).copy()
    original = labels.copy()
    n = graph.face_count
    if n == 0:
        return model

    active = _boundary_band(graph, labels, rings=influence_rings)

    # Candidate labels per face: original + neighbor labels (deterministic set).
    for _ in range(iterations):
        changed = 0
        for fi in range(n):
            if not active[fi]:
                continue
            candidates = {int(original[fi]), int(labels[fi])}
            for gj in graph.neighbors[fi]:
                candidates.add(int(labels[gj]))
                candidates.add(int(original[gj]))
            best_l = int(labels[fi])
            best_e = None
            orig_l = int(original[fi])
            for cand in sorted(candidates):
                # Hard tooth-to-tooth protection: never reassign tooth→other tooth.
                if orig_l >= 0 and cand >= 0 and cand != orig_l:
                    continue
                # Unary
                e = 0.0 if cand == orig_l else unary_mismatch
                # Pairwise with current neighbor labels
                for gi, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                    e += _pairwise_weight(graph, fi, gi, ang, cand, int(labels[gi]))
                if best_e is None or e < best_e - 1e-12 or (
                    abs(e - best_e) <= 1e-12 and cand < best_l
                ):
                    best_e = e
                    best_l = cand
            if best_l != int(labels[fi]):
                labels[fi] = best_l
                changed += 1
        if changed == 0:
            break

    return LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=RefinementMethod.GRAPH_CUT.value,
        method_version=REFINEMENT_VERSION,
        face_instance=labels,
        source_sha256=model.source_sha256,
        prepared_sha256=model.prepared_sha256,
        snapshot_sha256=_hash_labels(labels, salt=f"GRAPHCUT:{model.snapshot_sha256}"),
        notes=(
            f"DERIVED graph-cut ICM refinement. unary={UNARY_PRIOR_VERSION} "
            f"mismatch={unary_mismatch}; iterations<={iterations}. "
            "Not AI prediction. Not clinical verification."
        ),
    )


def refine_boundary_local(
    model: LabelSnapshot,
    graph: FaceGraph,
    *,
    ring_width: int = 2,
    unary_mismatch: float = 2.5,
    iterations: int = 3,
) -> LabelSnapshot:
    """Boundary-band-only ICM: expand rings around current label cuts, refine locally."""
    labels = np.asarray(model.face_instance, dtype=np.int64).copy()
    original = labels.copy()
    n = graph.face_count
    if n == 0:
        return model

    band = _boundary_band(graph, labels, rings=ring_width)

    # Local ICM inside band only
    for _ in range(iterations):
        changed = 0
        for fi in np.flatnonzero(band).tolist():
            candidates = {int(original[fi]), int(labels[fi])}
            for gj in graph.neighbors[fi]:
                candidates.add(int(labels[gj]))
            best_l = int(labels[fi])
            best_e = None
            orig_l = int(original[fi])
            for cand in sorted(candidates):
                if orig_l >= 0 and cand >= 0 and cand != orig_l:
                    continue
                e = 0.0 if cand == orig_l else unary_mismatch
                for gi, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                    e += _pairwise_weight(graph, fi, gi, ang, cand, int(labels[gi]))
                if best_e is None or e < best_e - 1e-12 or (
                    abs(e - best_e) <= 1e-12 and cand < best_l
                ):
                    best_e = e
                    best_l = cand
            if best_l != int(labels[fi]):
                labels[fi] = best_l
                changed += 1
        if changed == 0:
            break

    return LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=RefinementMethod.BOUNDARY_LOCAL.value,
        method_version=REFINEMENT_VERSION,
        face_instance=labels,
        source_sha256=model.source_sha256,
        prepared_sha256=model.prepared_sha256,
        snapshot_sha256=_hash_labels(labels, salt=f"BNDLOCAL:{model.snapshot_sha256}"),
        notes=(
            f"DERIVED boundary-local refinement (ring_width={ring_width}). "
            "MeshLoopSmooth is presentation-only and not applied to labels. "
            "Not AI prediction."
        ),
    )


@dataclass(frozen=True)
class IslandRecord:
    label: int
    face_indices: tuple[int, ...]
    area: float
    classification: str  # legitimate_gingiva | tooth_leakage | ambiguous
    action: str  # keep | reassign | requires_review
    reassign_to: int | None


def classify_islands(
    graph: FaceGraph,
    face_instance: np.ndarray,
    *,
    min_area: float = 0.35,
    max_leak_area: float = 1.25,
) -> tuple[list[IslandRecord], np.ndarray]:
    """Detect tiny connected components; high-confidence tooth leakage may reassign."""
    labels = np.asarray(face_instance, dtype=np.int64).copy()
    n = graph.face_count
    visited = np.zeros(n, dtype=bool)
    records: list[IslandRecord] = []

    for seed in range(n):
        if visited[seed]:
            continue
        lab = int(labels[seed])
        stack = [seed]
        visited[seed] = True
        comp: list[int] = []
        while stack:
            fi = stack.pop()
            comp.append(fi)
            for gj in graph.neighbors[fi]:
                if not visited[gj] and int(labels[gj]) == lab:
                    visited[gj] = True
                    stack.append(gj)
        area = float(graph.areas[np.asarray(comp, dtype=np.int64)].sum())
        # Neighbor label histogram outside component
        neigh_counts: dict[int, int] = {}
        comp_set = set(comp)
        for fi in comp:
            for gj in graph.neighbors[fi]:
                if gj in comp_set:
                    continue
                lj = int(labels[gj])
                neigh_counts[lj] = neigh_counts.get(lj, 0) + 1
        dominant = None
        if neigh_counts:
            dominant = max(neigh_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]

        classification = "legitimate_gingiva"
        action = "keep"
        reassign_to = None
        if area < min_area and lab == BACKGROUND_LABEL and dominant is not None and dominant >= 0:
            # Tiny gingiva island touching one tooth → likely leakage into interproximal.
            if area <= max_leak_area and neigh_counts.get(dominant, 0) >= 3:
                classification = "tooth_leakage"
                action = "reassign"
                reassign_to = int(dominant)
            else:
                classification = "ambiguous"
                action = "requires_review"
        elif area < min_area and lab >= 0 and dominant == BACKGROUND_LABEL:
            classification = "ambiguous"
            action = "requires_review"
        elif area < min_area:
            classification = "ambiguous"
            action = "requires_review"

        rec = IslandRecord(
            label=lab,
            face_indices=tuple(comp),
            area=area,
            classification=classification,
            action=action,
            reassign_to=reassign_to,
        )
        records.append(rec)
        if action == "reassign" and reassign_to is not None:
            for fi in comp:
                labels[fi] = reassign_to

    return records, labels


def apply_island_cleanup(
    refined: LabelSnapshot,
    graph: FaceGraph,
) -> tuple[LabelSnapshot, list[IslandRecord]]:
    records, labels = classify_islands(graph, refined.face_instance)
    if np.array_equal(labels, refined.face_instance):
        return refined, records
    return (
        LabelSnapshot(
            layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
            method=refined.method + "+island_cleanup",
            method_version=REFINEMENT_VERSION,
            face_instance=labels,
            source_sha256=refined.source_sha256,
            prepared_sha256=refined.prepared_sha256,
            snapshot_sha256=_hash_labels(labels, salt=f"ISLAND:{refined.snapshot_sha256}"),
            notes=refined.notes + " Island cleanup applied (high-confidence leakage only).",
        ),
        records,
    )


def boundary_smoothness(graph: FaceGraph, face_instance: np.ndarray) -> dict[str, float]:
    """Boundary edge metrics: count, mean dihedral on cuts, oscillation proxy."""
    labels = np.asarray(face_instance, dtype=np.int64)
    cut_angles: list[float] = []
    cut_edges = 0
    tooth_ging_cuts = 0
    tooth_tooth_cuts = 0
    for fi in range(graph.face_count):
        for gj, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
            if gj <= fi:
                continue
            la, lb = int(labels[fi]), int(labels[gj])
            if la == lb:
                continue
            cut_edges += 1
            cut_angles.append(float(ang))
            if (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL):
                tooth_ging_cuts += 1
            elif la >= 0 and lb >= 0:
                tooth_tooth_cuts += 1
    arr = np.asarray(cut_angles, dtype=np.float64) if cut_angles else np.zeros(0)
    return {
        "boundary_edge_count": float(cut_edges),
        "mean_cut_dihedral": float(arr.mean()) if len(arr) else 0.0,
        "cut_dihedral_variance": float(arr.var()) if len(arr) else 0.0,
        "tooth_gingiva_crossing_count": float(tooth_ging_cuts),
        "tooth_tooth_crossing_count": float(tooth_tooth_cuts),
        # Smoothness score: prefer fewer oscillating (high-variance) cuts.
        "boundary_smoothness_score": float(
            1.0 / (1.0 + (arr.var() if len(arr) else 0.0) + 0.001 * cut_edges)
        ),
    }


def quality_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    graph: FaceGraph,
    snapshot: LabelSnapshot,
    *,
    arch: str,
    source_vertices_ref: np.ndarray,
) -> dict[str, Any]:
    """Face-level quality metrics; source distance must be zero for label-only work."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    # Fake FaceAssignment-like for extract helpers
    from engines.segmentation.face_masks import FaceAssignment

    face_class = np.empty(len(snapshot.face_instance), dtype=object)
    for i, lab in enumerate(snapshot.face_instance.tolist()):
        if lab == BACKGROUND_LABEL:
            face_class[i] = "gingiva"
        elif lab >= 0:
            face_class[i] = "tooth"
        else:
            face_class[i] = "ambiguous"
    assignment = FaceAssignment(
        face_instance=snapshot.face_instance,
        face_class=face_class,
        policy=snapshot.method,
        policy_version=snapshot.method_version,
        mixed_total=0,
        mixed_assigned=0,
        mixed_rejected=0,
        ambiguous_rejected=int(np.count_nonzero(snapshot.face_instance == -2)),
    )
    masks = extract_tooth_face_masks(verts, tris, assignment, arch=arch)
    ging_v, ging_f, ging_stats = extract_gingiva_face_mask(verts, tris, assignment)
    islands, _ = classify_islands(graph, snapshot.face_instance)
    tiny = [r for r in islands if r.area < 0.35]
    leakage = [r for r in tiny if r.classification == "tooth_leakage"]
    ambiguous = [r for r in tiny if r.action == "requires_review"]
    bnd = boundary_smoothness(graph, snapshot.face_instance)
    perimeters = []
    for mask in masks:
        br = extract_cervical_boundaries(
            verts, tris, assignment, arch=arch, instance_id=mask.instance_id
        )
        perimeters.append(
            {
                "instance_id": mask.instance_id,
                "loop_count": br.loop_count,
                "perimeter_sum": float(sum(loop.perimeter for loop in br.loops)),
                "readiness": br.readiness,
            }
        )
    src_delta = float(np.max(np.abs(verts - np.asarray(source_vertices_ref, dtype=np.float64))))
    return {
        "layer": snapshot.layer,
        "method": snapshot.method,
        "method_version": snapshot.method_version,
        "snapshot_sha256": snapshot.snapshot_sha256,
        "tooth_face_count": int(sum(len(m.source_face_indices) for m in masks)),
        "gingiva_face_count": int(ging_stats.get("face_count") or 0),
        "tooth_count": len(masks),
        "mean_components_per_tooth": float(np.mean([m.connected_components for m in masks]))
        if masks
        else 0.0,
        "isolated_tiny_components": len(tiny),
        "tooth_leakage_islands": len(leakage),
        "ambiguous_islands": len(ambiguous),
        "cervical": perimeters,
        **bnd,
        "source_vertex_delta_max": src_delta,
        "geometry_deformation": src_delta,
        "source_face_retention": 1.0,
        "fdi_fabricated": False,
    }


def run_all_methods(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    arch: str,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """Run A/B/C refinement and return snapshots + metrics."""
    import time

    source_ref = np.asarray(vertices, dtype=np.float64).copy()
    t0 = time.perf_counter()
    model, graph = model_prediction_snapshot(
        vertices, faces, vertex_instances, source_sha256=source_sha256
    )
    t_model = time.perf_counter()

    graphcut = refine_graphcut_icm(model, graph)
    graphcut, islands_b = apply_island_cleanup(graphcut, graph)
    t_gc = time.perf_counter()

    local = refine_boundary_local(model, graph)
    local, islands_c = apply_island_cleanup(local, graph)
    t_loc = time.perf_counter()

    # Baseline A = model prediction (+ optional island report only, no mutation for A metrics)
    islands_a, _ = classify_islands(graph, model.face_instance)

    metrics_a = quality_metrics(vertices, faces, graph, model, arch=arch, source_vertices_ref=source_ref)
    metrics_b = quality_metrics(vertices, faces, graph, graphcut, arch=arch, source_vertices_ref=source_ref)
    metrics_c = quality_metrics(vertices, faces, graph, local, arch=arch, source_vertices_ref=source_ref)
    metrics_a["runtime_ms"] = (t_model - t0) * 1000
    metrics_b["runtime_ms"] = (t_gc - t_model) * 1000
    metrics_c["runtime_ms"] = (t_loc - t_gc) * 1000

    assert metrics_a["source_vertex_delta_max"] == 0.0
    assert metrics_b["source_vertex_delta_max"] == 0.0
    assert metrics_c["source_vertex_delta_max"] == 0.0

    winner, reason = select_winner(metrics_a, metrics_b, metrics_c)
    return {
        "arch": arch,
        "model": _snap_dict(model),
        "graphcut": _snap_dict(graphcut),
        "boundary_local": _snap_dict(local),
        "metrics": {"majority": metrics_a, "graphcut": metrics_b, "boundary_local": metrics_c},
        "islands": {
            "majority": [asdict(r) for r in islands_a if r.area < 0.35][:40],
            "graphcut": [asdict(r) for r in islands_b if r.area < 0.35][:40],
            "boundary_local": [asdict(r) for r in islands_c if r.area < 0.35][:40],
        },
        "winner": winner,
        "winner_reason": reason,
        "graph": graph.to_meta(),
        "total_runtime_ms": (t_loc - t0) * 1000,
    }


def select_winner(a: dict[str, Any], b: dict[str, Any], c: dict[str, Any]) -> tuple[str, str]:
    """Select refinement by metrics: leakage/cervical first; contact edges secondary."""

    def score(m: dict[str, Any]) -> float:
        if m["source_vertex_delta_max"] > 0:
            return -1e9
        # Tooth–tooth shared edges often rise when interproximal gingiva strands
        # are cleaned (contact becomes direct). Weight that lightly vs leakage.
        return (
            -25.0 * m["tooth_leakage_islands"]
            - 6.0 * m["ambiguous_islands"]
            - 0.02 * m["tooth_gingiva_crossing_count"]
            - 0.35 * m["tooth_tooth_crossing_count"]
            - 2.0 * max(0.0, m["mean_components_per_tooth"] - 1.0)
            + 40.0 * m["boundary_smoothness_score"]
            - 0.0003 * m["boundary_edge_count"]
        )

    scores = {
        "majority": score(a),
        "graphcut": score(b),
        "boundary_local": score(c),
    }
    best = max(scores.items(), key=lambda kv: (kv[1], 0 if kv[0] == "majority" else 1))
    if best[0] != "majority" and best[1] < scores["majority"]:
        return "majority", "derived methods did not improve primary metrics"
    reason = (
        f"{best[0]} score={best[1]:.3f} "
        f"(majority={scores['majority']:.3f}, graphcut={scores['graphcut']:.3f}, "
        f"boundary_local={scores['boundary_local']:.3f}); "
        f"leakage {a['tooth_leakage_islands']}→{b['tooth_leakage_islands']} (graphcut), "
        f"tg_cross {a['tooth_gingiva_crossing_count']}→{b['tooth_gingiva_crossing_count']}"
    )
    return best[0], reason


def _snap_dict(snap: LabelSnapshot) -> dict[str, Any]:
    return {
        "layer": snap.layer,
        "method": snap.method,
        "method_version": snap.method_version,
        "snapshot_sha256": snap.snapshot_sha256,
        "source_sha256": snap.source_sha256,
        "prepared_sha256": snap.prepared_sha256,
        "notes": snap.notes,
        "face_instance": snap.face_instance,  # caller may drop for JSON
    }


def labels_to_assignment_arrays(face_instance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    face_class = np.empty(len(face_instance), dtype=object)
    for i, lab in enumerate(np.asarray(face_instance, dtype=np.int64).tolist()):
        if lab == BACKGROUND_LABEL:
            face_class[i] = "gingiva"
        elif lab >= 0:
            face_class[i] = "tooth"
        else:
            face_class[i] = "ambiguous"
    return np.asarray(face_instance, dtype=np.int64), face_class
