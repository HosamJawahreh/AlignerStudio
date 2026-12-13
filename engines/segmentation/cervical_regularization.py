"""Cervical boundary regularization on top of graph-cut refinement.

Pipeline:
  MODEL_PREDICTION
    -> GRAPH_CUT_REFINEMENT
    -> CERVICAL_BOUNDARY_REGULARIZATION  (this module)
    -> SEGMENTATION_DERIVED_REFINEMENT

Label-boundary smoothing only. Source coordinates never change.
Tooth_i -> tooth_j reassignment is forbidden.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.boundary_refinement import (
    LabelSnapshot,
    LayerKind,
    _hash_labels,
    apply_island_cleanup,
    classify_islands,
    model_prediction_snapshot,
    refine_graphcut_icm,
)
from engines.segmentation.face_graph import FaceGraph
from engines.segmentation.face_masks import BACKGROUND_LABEL

REGULARIZATION_VERSION = "ux2r_cervical_regularization_v1"


class RegularizationMethod(str, Enum):
    CURRENT_GRAPH_CUT = "current_graph_cut"
    BOUNDARY_LENGTH_CURVATURE = "graphcut_plus_length_curvature"
    LOCAL_CERVICAL_CONTOUR = "local_cervical_contour"


@dataclass(frozen=True)
class CervicalBand:
    tooth_id: int
    face_indices: tuple[int, ...]
    interface_edge_count: int
    rejected: bool
    reject_reason: str
    mean_width_rings: int


@dataclass(frozen=True)
class FringeRecord:
    label: int
    face_indices: tuple[int, ...]
    area: float
    classification: str  # true_gingiva | tooth_leakage | isolated_ambiguous
    action: str  # keep | reassign | review_required
    reassign_to: int | None


def _boundary_faces(graph: FaceGraph, labels: np.ndarray) -> np.ndarray:
    n = graph.face_count
    band = np.zeros(n, dtype=bool)
    for fi in range(n):
        li = int(labels[fi])
        for gj in graph.neighbors[fi]:
            if int(labels[gj]) != li:
                band[fi] = True
                break
    return band


def _grow(graph: FaceGraph, seed: np.ndarray, rings: int) -> np.ndarray:
    out = seed.copy()
    frontier = set(np.flatnonzero(seed).tolist())
    for _ in range(max(0, rings)):
        nxt: set[int] = set()
        for fi in frontier:
            for gj in graph.neighbors[fi]:
                if not out[gj]:
                    out[gj] = True
                    nxt.add(gj)
        frontier = nxt
        if not frontier:
            break
    return out


def stable_seeds(
    graph: FaceGraph,
    labels: np.ndarray,
    *,
    tooth_interior_rings: int = 3,
    gingiva_clearance_rings: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """High-confidence interior tooth seeds + gingiva seeds away from cervical interface."""
    labels = np.asarray(labels, dtype=np.int64)
    interface = _boundary_faces(graph, labels)
    near_interface = _grow(graph, interface, gingiva_clearance_rings)

    tooth_seed = np.zeros(graph.face_count, dtype=bool)
    ging_seed = np.zeros(graph.face_count, dtype=bool)
    # Tooth interiors: tooth faces not near any label cut, then erode by requiring
    # distance from interface via not being in grown interface band.
    for fi in range(graph.face_count):
        lab = int(labels[fi])
        if lab >= 0 and not near_interface[fi]:
            tooth_seed[fi] = True
        if lab == BACKGROUND_LABEL and not near_interface[fi]:
            ging_seed[fi] = True

    # Further shrink tooth seeds by one ring from their own boundary for stability.
    if tooth_interior_rings > 0:
        tooth_boundary = np.zeros(graph.face_count, dtype=bool)
        for fi in np.flatnonzero(tooth_seed).tolist():
            for gj in graph.neighbors[fi]:
                if not tooth_seed[gj]:
                    tooth_boundary[fi] = True
                    break
        shrink = _grow(graph, tooth_boundary, max(0, tooth_interior_rings - 1))
        tooth_seed = tooth_seed & ~shrink
    return tooth_seed, ging_seed


def build_cervical_bands(
    graph: FaceGraph,
    labels: np.ndarray,
    *,
    ring_width: int = 2,
    max_band_fraction: float = 0.35,
) -> list[CervicalBand]:
    """Per-tooth cervical interface bands; reject ambiguous/crossing bands."""
    labels = np.asarray(labels, dtype=np.int64)
    tooth_ids = sorted({int(v) for v in labels.tolist() if v >= 0})
    bands: list[CervicalBand] = []
    n = graph.face_count

    for tid in tooth_ids:
        interface = np.zeros(n, dtype=bool)
        iface_edges = 0
        crosses_other = False
        for fi in range(n):
            if int(labels[fi]) != tid:
                continue
            for gj, _ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                lj = int(labels[gj])
                if lj == BACKGROUND_LABEL:
                    interface[fi] = True
                    interface[gj] = True
                    iface_edges += 1
                elif lj >= 0 and lj != tid:
                    crosses_other = True
        if iface_edges < 6:
            bands.append(
                CervicalBand(
                    tooth_id=tid,
                    face_indices=(),
                    interface_edge_count=iface_edges,
                    rejected=True,
                    reject_reason="insufficient_interface",
                    mean_width_rings=ring_width,
                )
            )
            continue
        if crosses_other:
            # Still allow band but flag; do not reject solely for contact edges.
            pass
        band = _grow(graph, interface, ring_width)
        # Restrict band faces to only this tooth or gingiva.
        allowed = []
        for fi in np.flatnonzero(band).tolist():
            lab = int(labels[fi])
            if lab == tid or lab == BACKGROUND_LABEL:
                allowed.append(fi)
            elif lab >= 0 and lab != tid:
                # Strip other-tooth faces from band.
                continue
        if not allowed:
            bands.append(
                CervicalBand(
                    tooth_id=tid,
                    face_indices=(),
                    interface_edge_count=iface_edges,
                    rejected=True,
                    reject_reason="empty_allowed_band",
                    mean_width_rings=ring_width,
                )
            )
            continue
        tooth_count = int(np.count_nonzero(labels == tid))
        if tooth_count > 0 and len(allowed) / tooth_count > max_band_fraction:
            bands.append(
                CervicalBand(
                    tooth_id=tid,
                    face_indices=tuple(sorted(allowed)),
                    interface_edge_count=iface_edges,
                    rejected=True,
                    reject_reason="excessive_width",
                    mean_width_rings=ring_width,
                )
            )
            continue
        # Connected component check on allowed band
        allowed_set = set(allowed)
        seed = allowed[0]
        seen = {seed}
        stack = [seed]
        while stack:
            fi = stack.pop()
            for gj in graph.neighbors[fi]:
                if gj in allowed_set and gj not in seen:
                    seen.add(gj)
                    stack.append(gj)
        if len(seen) < len(allowed_set) * 0.85:
            bands.append(
                CervicalBand(
                    tooth_id=tid,
                    face_indices=tuple(sorted(allowed)),
                    interface_edge_count=iface_edges,
                    rejected=True,
                    reject_reason="disconnected_band",
                    mean_width_rings=ring_width,
                )
            )
            continue
        bands.append(
            CervicalBand(
                tooth_id=tid,
                face_indices=tuple(sorted(allowed)),
                interface_edge_count=iface_edges,
                rejected=False,
                reject_reason="",
                mean_width_rings=ring_width,
            )
        )
    return bands


def _cut_edge_records(
    graph: FaceGraph,
    labels: np.ndarray,
    *,
    tooth_id: int | None = None,
) -> list[tuple[int, int, float, tuple[int, int]]]:
    """Return (fa, fb, dihedral, edge_key) for tooth↔gingiva cuts."""
    out: list[tuple[int, int, float, tuple[int, int]]] = []
    labels = np.asarray(labels, dtype=np.int64)
    for fi in range(graph.face_count):
        for gj, ang, ek in zip(
            graph.neighbors[fi], graph.dihedral[fi], graph.edge_keys[fi], strict=True
        ):
            if gj <= fi:
                continue
            la, lb = int(labels[fi]), int(labels[gj])
            tg = (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL)
            if not tg:
                continue
            if tooth_id is not None and la != tooth_id and lb != tooth_id:
                continue
            if tooth_id is not None and not (la == tooth_id or lb == tooth_id):
                continue
            out.append((fi, gj, float(ang), ek))
    return out


def boundary_geometry_metrics(graph: FaceGraph, labels: np.ndarray) -> dict[str, float]:
    """Deterministic boundary quality metrics (label boundary, not mesh smooth)."""
    labels = np.asarray(labels, dtype=np.int64)
    cut_edges = 0
    tg = 0
    tt = 0
    lengths: list[float] = []
    turnings: list[float] = []
    zigzags = 0

    # Map vertex -> ordered cut neighbors for turning
    from collections import defaultdict

    cut_adj: dict[int, list[int]] = defaultdict(list)
    edge_seen: set[tuple[int, int]] = set()

    for fi in range(graph.face_count):
        for gj, _ang, ek in zip(
            graph.neighbors[fi], graph.dihedral[fi], graph.edge_keys[fi], strict=True
        ):
            if gj <= fi:
                continue
            la, lb = int(labels[fi]), int(labels[gj])
            if la == lb:
                continue
            cut_edges += 1
            if (la >= 0 and lb == BACKGROUND_LABEL) or (lb >= 0 and la == BACKGROUND_LABEL):
                tg += 1
            elif la >= 0 and lb >= 0:
                tt += 1
            a, b = ek
            if (a, b) not in edge_seen:
                edge_seen.add((a, b))
                # Edge-length proxy: adjacent face centroid distance.
                lengths.append(
                    float(np.linalg.norm(graph.centroids[fi] - graph.centroids[gj]))
                )
                cut_adj[a].append(b)
                cut_adj[b].append(a)

    # Zigzag proxy: faces with >=3 different-label neighbors of alternating kinds
    for fi in range(graph.face_count):
        labs = [int(labels[gj]) for gj in graph.neighbors[fi]]
        if not labs:
            continue
        self_l = int(labels[fi])
        foreign = [x for x in labs if x != self_l]
        if len(foreign) >= 3 and len(set(foreign)) >= 2:
            zigzags += 1

    # Turning variance proxy from successive cut-edge directions (centroid-based)
    dirs: list[np.ndarray] = []
    for fi, gj, _ang, _ek in _cut_edge_records(graph, labels):
        d = graph.centroids[gj] - graph.centroids[fi]
        nrm = float(np.linalg.norm(d))
        if nrm > 1e-9:
            dirs.append(d / nrm)
    for i in range(1, len(dirs)):
        c = float(np.clip(np.dot(dirs[i - 1], dirs[i]), -1.0, 1.0))
        turnings.append(float(np.arccos(c)))

    arr_len = np.asarray(lengths, dtype=np.float64) if lengths else np.zeros(0)
    arr_turn = np.asarray(turnings, dtype=np.float64) if turnings else np.zeros(0)
    boundary_length = float(arr_len.sum()) if len(arr_len) else 0.0
    # Normalize by sqrt(tooth area proxy) ~ mean face area * sqrt(n_cuts)
    mean_area = float(graph.areas.mean()) if graph.face_count else 1.0
    norm = boundary_length / max(1e-6, np.sqrt(max(mean_area, 1e-6) * max(tg, 1)))
    return {
        "boundary_edge_count": float(cut_edges),
        "tooth_gingiva_crossing_count": float(tg),
        "tooth_tooth_crossing_count": float(tt),
        "boundary_length": boundary_length,
        "normalized_boundary_length": float(norm),
        "boundary_turning_angle_variance": float(arr_turn.var()) if len(arr_turn) else 0.0,
        "boundary_roughness_proxy": float(arr_turn.mean()) if len(arr_turn) else 0.0,
        "one_ring_boundary_zigzags": float(zigzags),
    }


def classify_fringe(
    graph: FaceGraph,
    labels: np.ndarray,
    bands: list[CervicalBand],
    *,
    min_area: float = 0.25,
    max_auto_area: float = 0.9,
) -> tuple[list[FringeRecord], np.ndarray]:
    """Classify residual gingiva/tooth fringe; auto-clean only high-confidence leakage."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    band_faces: set[int] = set()
    for b in bands:
        if not b.rejected:
            band_faces.update(b.face_indices)

    records_raw, _ = classify_islands(graph, labels, min_area=min_area, max_leak_area=max_auto_area)
    out_labels = labels.copy()
    fringe: list[FringeRecord] = []
    for rec in records_raw:
        if rec.area >= min_area:
            continue
        faces = rec.face_indices
        in_band = sum(1 for f in faces if f in band_faces)
        classification = "isolated_ambiguous"
        action = "review_required"
        reassign_to = None
        if (
            rec.label == BACKGROUND_LABEL
            and rec.action == "reassign"
            and rec.reassign_to is not None
        ):
            if in_band >= max(1, len(faces) // 2) and rec.area <= max_auto_area:
                classification = "tooth_leakage"
                action = "reassign"
                reassign_to = rec.reassign_to
            else:
                classification = "isolated_ambiguous"
                action = "review_required"
        elif rec.label == BACKGROUND_LABEL:
            classification = "true_gingiva" if in_band == 0 else "isolated_ambiguous"
            action = "keep" if classification == "true_gingiva" else "review_required"
        else:
            classification = "isolated_ambiguous"
            action = "review_required"

        fringe.append(
            FringeRecord(
                label=rec.label,
                face_indices=faces,
                area=rec.area,
                classification=classification,
                action=action,
                reassign_to=reassign_to,
            )
        )
        if action == "reassign" and reassign_to is not None:
            for fi in faces:
                out_labels[fi] = reassign_to
    return fringe, out_labels


def regularize_length_curvature(
    graph: FaceGraph,
    base: LabelSnapshot,
    *,
    ring_width: int = 2,
    iterations: int = 5,
    unary_keep: float = 1.2,
    length_weight: float = 1.8,
    turn_weight: float = 1.1,
    move_threshold: float = 1.8,
) -> tuple[LabelSnapshot, list[CervicalBand], list[FringeRecord]]:
    """Method B: ICM in cervical bands with length/curvature penalties (label only)."""
    labels = np.asarray(base.face_instance, dtype=np.int64).copy()
    original = labels.copy()  # graph-cut / prior refinement — freeze tooth IDs
    tooth_seed, ging_seed = stable_seeds(graph, labels)
    bands = build_cervical_bands(graph, labels, ring_width=ring_width)
    active: set[int] = set()
    tooth_of_face: dict[int, int] = {}
    for band in bands:
        if band.rejected:
            continue
        for fi in band.face_indices:
            # Never touch stable seeds
            if tooth_seed[fi] or ging_seed[fi]:
                continue
            lab = int(labels[fi])
            if lab >= 0:
                tooth_of_face[fi] = lab
            active.add(fi)

    for _ in range(iterations):
        changed = 0
        for fi in sorted(active):
            cur = int(labels[fi])
            # Determine local tooth id for this band face
            tid = tooth_of_face.get(fi)
            if tid is None:
                # Infer from neighbors
                votes: dict[int, int] = {}
                for gj in graph.neighbors[fi]:
                    lj = int(labels[gj])
                    if lj >= 0:
                        votes[lj] = votes.get(lj, 0) + 1
                if not votes:
                    continue
                tid = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                tooth_of_face[fi] = tid
            # Only tooth_i <-> gingiva
            candidates = [tid, BACKGROUND_LABEL]
            # Hard freeze: if original was another tooth, keep it
            if int(original[fi]) >= 0 and int(original[fi]) != tid:
                continue
            best = cur
            best_e = None
            for cand in candidates:
                if int(original[fi]) >= 0 and cand >= 0 and cand != int(original[fi]):
                    continue
                e = 0.0 if cand == cur else unary_keep * 0.35
                if cand != int(original[fi]):
                    e += unary_keep
                # Distance from current boundary: discourage large moves
                dist_to_cut = 0
                stack = [fi]
                seen = {fi}
                found = False
                for _d in range(int(move_threshold) + 1):
                    nxt = []
                    for s in stack:
                        for gj in graph.neighbors[s]:
                            if int(labels[gj]) != int(labels[s]):
                                found = True
                                dist_to_cut = _d
                                break
                            if gj not in seen:
                                seen.add(gj)
                                nxt.append(gj)
                        if found:
                            break
                    if found:
                        break
                    stack = nxt
                if cand != cur and dist_to_cut > move_threshold:
                    e += 5.0
                # Pairwise length + curvature-ish
                for gj, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                    lj = int(labels[gj])
                    if cand == lj:
                        continue
                    # Strong penalty crossing another tooth
                    if cand >= 0 and lj >= 0 and cand != lj:
                        e += 50.0
                        continue
                    if lj >= 0 and cand == BACKGROUND_LABEL and lj != tid:
                        e += 50.0
                        continue
                    # Length penalty for creating a cut
                    e += length_weight
                    # Prefer concave/fold cuts (cheap), penalize flat cuts (smooth interior)
                    fold = min(ang, abs(np.pi - ang))
                    e += turn_weight * max(0.0, 1.2 - fold)  # flatter => costlier cut
                better = best_e is None or e < best_e - 1e-12
                tie = best_e is not None and abs(e - best_e) <= 1e-12 and cand < best
                if better or tie:
                    best_e = e
                    best = cand
            if best != cur:
                labels[fi] = best
                changed += 1
        if changed == 0:
            break

    fringe, labels = classify_fringe(graph, labels, bands)
    snap = LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=RegularizationMethod.BOUNDARY_LENGTH_CURVATURE.value,
        method_version=REGULARIZATION_VERSION,
        face_instance=labels,
        source_sha256=base.source_sha256,
        prepared_sha256=base.prepared_sha256,
        snapshot_sha256=_hash_labels(
            labels, salt=f"CERV_LEN:{base.snapshot_sha256}:{REGULARIZATION_VERSION}"
        ),
        notes=(
            "CERVICAL_BOUNDARY_REGULARIZATION length/curvature ICM inside cervical bands. "
            "Derived from graph-cut refinement. Not AI prediction. Not clinical verification."
        ),
    )
    return snap, bands, fringe


def regularize_local_contour(
    graph: FaceGraph,
    base: LabelSnapshot,
    *,
    ring_width: int = 2,
    max_passes: int = 4,
) -> tuple[LabelSnapshot, list[CervicalBand], list[FringeRecord]]:
    """Method C: remove one-ring zigzags / protrusions along cervical contour."""
    labels = np.asarray(base.face_instance, dtype=np.int64).copy()
    original = labels.copy()
    tooth_seed, ging_seed = stable_seeds(graph, labels)
    bands = build_cervical_bands(graph, labels, ring_width=ring_width)
    band_map: dict[int, int] = {}
    for band in bands:
        if band.rejected:
            continue
        for fi in band.face_indices:
            if tooth_seed[fi] or ging_seed[fi]:
                continue
            band_map[fi] = band.tooth_id

    for _ in range(max_passes):
        flips = 0
        # Zigzag faces: majority of neighbors disagree with self, only tooth/gingiva
        for fi, tid in sorted(band_map.items()):
            cur = int(labels[fi])
            if cur not in (tid, BACKGROUND_LABEL):
                continue
            orig = int(original[fi])
            if orig >= 0 and orig != tid and orig != BACKGROUND_LABEL:
                continue
            votes = {tid: 0, BACKGROUND_LABEL: 0}
            foreign_tooth = 0
            for gj in graph.neighbors[fi]:
                lj = int(labels[gj])
                if lj == tid or lj == BACKGROUND_LABEL:
                    votes[lj] = votes.get(lj, 0) + 1
                elif lj >= 0:
                    foreign_tooth += 1
            if foreign_tooth:
                continue
            # Flip only singleton protrusions (1-2 neighbors agree with self, rest opposite)
            agree = votes.get(cur, 0)
            opposite = BACKGROUND_LABEL if cur == tid else tid
            opp = votes.get(opposite, 0)
            deg = agree + opp
            if deg < 3:
                continue
            if agree <= 1 and opp >= 2:
                # Geometry evidence: if dihedral to opposite neighbors is folded, allow flip
                fold_ok = 0
                for gj, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                    if int(labels[gj]) == opposite:
                        fold = min(ang, abs(np.pi - ang))
                        if fold > 0.35:
                            fold_ok += 1
                if fold_ok >= 1 or agree == 0:
                    # Hard constraints
                    if opposite >= 0 and int(original[fi]) >= 0 and opposite != int(original[fi]):
                        if int(original[fi]) != BACKGROUND_LABEL:
                            continue
                    labels[fi] = opposite
                    flips += 1
        if flips == 0:
            break

    fringe, labels = classify_fringe(graph, labels, bands)
    snap = LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=RegularizationMethod.LOCAL_CERVICAL_CONTOUR.value,
        method_version=REGULARIZATION_VERSION,
        face_instance=labels,
        source_sha256=base.source_sha256,
        prepared_sha256=base.prepared_sha256,
        snapshot_sha256=_hash_labels(
            labels, salt=f"CERV_CONTOUR:{base.snapshot_sha256}:{REGULARIZATION_VERSION}"
        ),
        notes=(
            "CERVICAL_BOUNDARY_REGULARIZATION local contour de-zigzag in cervical bands. "
            "Derived from graph-cut refinement. Not AI prediction. Not clinical verification."
        ),
    )
    return snap, bands, fringe


def changed_face_stats(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    b = np.asarray(before, dtype=np.int64)
    a = np.asarray(after, dtype=np.int64)
    changed = int(np.count_nonzero(a != b))
    return {
        "changed_face_count": float(changed),
        "changed_face_percentage": float(100.0 * changed / max(1, len(b))),
    }


def run_regularization_suite(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    arch: str,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """A=graph-cut, B=length/curvature, C=local contour (+ metrics)."""
    import time

    from engines.segmentation.boundary_refinement import quality_metrics

    source_ref = np.asarray(vertices, dtype=np.float64).copy()
    t0 = time.perf_counter()
    model, graph = model_prediction_snapshot(
        vertices, faces, vertex_instances, source_sha256=source_sha256
    )
    graphcut = refine_graphcut_icm(model, graph)
    graphcut, _ = apply_island_cleanup(graphcut, graph)
    t_a = time.perf_counter()

    b_snap, b_bands, b_fringe = regularize_length_curvature(graph, graphcut)
    t_b = time.perf_counter()
    c_snap, c_bands, c_fringe = regularize_local_contour(graph, graphcut)
    t_c = time.perf_counter()

    def pack(
        snap: LabelSnapshot,
        bands: list[CervicalBand],
        fringe: list[FringeRecord],
        runtime_ms: float,
    ):
        base_m = quality_metrics(
            vertices, faces, graph, snap, arch=arch, source_vertices_ref=source_ref
        )
        geom = boundary_geometry_metrics(graph, snap.face_instance)
        ch = changed_face_stats(graphcut.face_instance, snap.face_instance)
        fringe_area = float(
            sum(f.area for f in fringe if f.classification != "true_gingiva")
        )
        fringe_comp = len(
            [f for f in fringe if f.classification != "true_gingiva"]
        )
        return {
            "snapshot": {
                "layer": snap.layer,
                "method": snap.method,
                "method_version": snap.method_version,
                "snapshot_sha256": snap.snapshot_sha256,
                "notes": snap.notes,
                "parent_graphcut_sha256": graphcut.snapshot_sha256,
                "model_prediction_sha256": model.snapshot_sha256,
            },
            "metrics": {
                **base_m,
                **geom,
                **ch,
                "gingiva_fringe_components": fringe_comp,
                "fringe_total_area": fringe_area,
                "runtime_ms": runtime_ms,
                "source_geometry_delta": base_m["source_vertex_delta_max"],
                "clinical_verification": False,
                "truth_state": LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
            },
            "bands": [asdict(b) for b in bands],
            "fringe": [asdict(f) for f in fringe[:80]],
            "face_instance": snap.face_instance,
        }

    bands_a = build_cervical_bands(graph, graphcut.face_instance)
    pack_a = pack(graphcut, bands_a, [], (t_a - t0) * 1000)
    # A changed vs itself = 0
    pack_a["metrics"].update(
        changed_face_stats(graphcut.face_instance, graphcut.face_instance)
    )
    pack_a["metrics"].update(
        boundary_geometry_metrics(graph, graphcut.face_instance)
    )
    fa, _ = classify_fringe(graph, graphcut.face_instance, bands_a)
    pack_a["fringe"] = [asdict(f) for f in fa[:80]]
    pack_a["metrics"]["gingiva_fringe_components"] = len(
        [f for f in fa if f.classification != "true_gingiva"]
    )
    pack_a["metrics"]["fringe_total_area"] = float(
        sum(f.area for f in fa if f.classification != "true_gingiva")
    )

    pack_b = pack(b_snap, b_bands, b_fringe, (t_b - t_a) * 1000)
    pack_c = pack(c_snap, c_bands, c_fringe, (t_c - t_b) * 1000)

    winner, reason = select_regularization_winner(
        pack_a["metrics"], pack_b["metrics"], pack_c["metrics"]
    )
    return {
        "arch": arch,
        "model_prediction_sha256": model.snapshot_sha256,
        "graphcut_sha256": graphcut.snapshot_sha256,
        "A_current_graph_cut": {k: v for k, v in pack_a.items() if k != "face_instance"},
        "B_length_curvature": {k: v for k, v in pack_b.items() if k != "face_instance"},
        "C_local_contour": {k: v for k, v in pack_c.items() if k != "face_instance"},
        "labels": {
            "A": pack_a["face_instance"],
            "B": pack_b["face_instance"],
            "C": pack_c["face_instance"],
        },
        "winner": winner,
        "winner_reason": reason,
        "total_runtime_ms": (t_c - t0) * 1000,
        "graph": graph,
        "source_ref": source_ref,
        "model": model,
        "graphcut": graphcut,
        "b_snap": b_snap,
        "c_snap": c_snap,
    }


def select_regularization_winner(
    a: dict[str, Any], b: dict[str, Any], c: dict[str, Any]
) -> tuple[str, str]:
    """Prefer lower fringe/roughness/zigzag without tooth-tooth corruption or large moves."""

    def score(m: dict[str, Any]) -> float:
        if m.get("source_geometry_delta", m.get("source_vertex_delta_max", 0)) > 0:
            return -1e12
        tt_cap = a.get("tooth_tooth_crossing_count", 0) * 1.35 + 20
        if m.get("tooth_tooth_crossing_count", 0) > tt_cap:
            return -1e9
        # Never accept a method that creates new tooth-leakage islands vs graph-cut baseline.
        if m.get("tooth_leakage_islands", 0) > a.get("tooth_leakage_islands", 0):
            return -1e8
        return (
            -30.0 * m.get("tooth_leakage_islands", 0)
            - 12.0 * m.get("gingiva_fringe_components", 0)
            - 4.0 * m.get("fringe_total_area", 0.0)
            - 8.0 * m.get("one_ring_boundary_zigzags", 0)
            - 15.0 * m.get("boundary_turning_angle_variance", 0.0)
            - 6.0 * m.get("boundary_roughness_proxy", 0.0)
            - 0.01 * m.get("normalized_boundary_length", 0.0)
            - 0.5 * m.get("changed_face_percentage", 0.0)
            - 0.02 * m.get("tooth_gingiva_crossing_count", 0)
        )

    scores = {"A": score(a), "B": score(b), "C": score(c)}
    best = max(scores.items(), key=lambda kv: (kv[1], 0 if kv[0] == "A" else 1))
    # Require material improvement over A
    if best[0] != "A" and best[1] < scores["A"] + 5.0:
        return "A", (
            f"B/C did not materially beat A (A={scores['A']:.2f}, B={scores['B']:.2f}, "
            f"C={scores['C']:.2f}); keep CURRENT_GRAPH_CUT"
        )
    return best[0], (
        f"{best[0]} score={best[1]:.2f} (A={scores['A']:.2f}, B={scores['B']:.2f}, "
        f"C={scores['C']:.2f}); zigzags A={a.get('one_ring_boundary_zigzags')}→"
        f"B={b.get('one_ring_boundary_zigzags')}/C={c.get('one_ring_boundary_zigzags')}; "
        f"fringe A={a.get('gingiva_fringe_components')}→B={b.get('gingiva_fringe_components')}"
    )
