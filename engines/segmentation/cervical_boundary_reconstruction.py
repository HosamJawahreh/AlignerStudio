"""Cervical boundary field + reconstruction on top of graph-cut (UX-2R v3).

Pipeline:
  MODEL_PREDICTION
    -> GRAPH_CUT_REFINEMENT
    -> CERVICAL_BOUNDARY_FIELD
    -> CERVICAL_BOUNDARY_RECONSTRUCTION
    -> SEGMENTATION_DERIVED_REFINEMENT

Label/presentation refinement only. Source coordinates never change.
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
    model_prediction_snapshot,
    quality_metrics,
    refine_graphcut_icm,
)
from engines.segmentation.cervical_regularization import (
    CervicalBand,
    FringeRecord,
    boundary_geometry_metrics,
    build_cervical_bands,
    changed_face_stats,
    classify_fringe,
    stable_seeds,
)
from engines.segmentation.face_graph import FaceGraph
from engines.segmentation.face_masks import BACKGROUND_LABEL

RECONSTRUCTION_VERSION = "ux2r_cervical_boundary_reconstruction_v1"


class FieldMethod(str, Enum):
    HARMONIC_GEODESIC = "harmonic_geodesic"
    CURVATURE_WEIGHTED = "curvature_concavity_weighted"
    DISCRETE_BOUNDARY = "discrete_boundary"


class ReconstructionVariant(str, Enum):
    A_DISCRETE = "A_current_graph_cut_discrete"
    B1_HARMONIC_RELABEL = "B1_harmonic_field_relabel"
    B1_CURVATURE_RELABEL = "B1_curvature_field_relabel"
    B2_PRESENTATION = "B2_presentation_contour_labels_frozen"
    C2_ONE_RING_CLOSING = "C2_one_ring_morphological_closing"
    C3_TWO_RING_CLOSING = "C3_two_ring_morphological_closing"


@dataclass(frozen=True)
class ContourRecord:
    tooth_id: int
    accepted: bool
    reject_reason: str
    field_method: str
    isovalue: float
    perimeter: float
    polyline: tuple[tuple[float, float, float], ...]
    band_face_count: int


@dataclass(frozen=True)
class PresentationBoundary:
    """PRESENTATION_ONLY contour; never claims sub-triangle clinical truth."""

    tooth_id: int
    polyline: tuple[tuple[float, float, float], ...]
    geometry_classification: str
    notes: str


def _edge_weight(
    graph: FaceGraph,
    fa: int,
    fb: int,
    ang: float,
    *,
    curvature_mode: bool,
) -> float:
    dist = float(np.linalg.norm(graph.centroids[fa] - graph.centroids[fb]))
    nsim = float(
        np.clip(np.dot(graph.normals[fa], graph.normals[fb]), -1.0, 1.0)
    )
    # Prefer traversing along folds (concave TG) when curvature_mode.
    fold = min(ang, abs(np.pi - ang))
    if curvature_mode:
        # Higher weight on flatter/smooth links → smoother harmonic; cheaper on folds.
        w = (0.35 + 0.65 * max(0.0, nsim)) / max(1e-4, dist) * (0.55 + 0.9 * fold)
    else:
        w = (0.45 + 0.55 * max(0.0, nsim)) / max(1e-4, dist)
    return max(1e-6, float(w))


def _geodesic_band_distance(
    graph: FaceGraph,
    band_set: set[int],
    seeds: np.ndarray,
) -> dict[int, float]:
    """Dijkstra geodesic (centroid) distance inside band from seed faces."""
    import heapq

    dist: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    for fi in np.flatnonzero(seeds).tolist():
        if fi in band_set:
            dist[fi] = 0.0
            heapq.heappush(heap, (0.0, fi))
    while heap:
        d, fi = heapq.heappop(heap)
        if d > dist.get(fi, 1e30):
            continue
        for gj in graph.neighbors[fi]:
            if gj not in band_set:
                continue
            step = float(np.linalg.norm(graph.centroids[fi] - graph.centroids[gj]))
            nd = d + step
            if nd < dist.get(gj, 1e30):
                dist[gj] = nd
                heapq.heappush(heap, (nd, gj))
    return dist


def compute_boundary_field(
    graph: FaceGraph,
    labels: np.ndarray,
    band: CervicalBand,
    *,
    method: FieldMethod,
    tooth_seed: np.ndarray,
    ging_seed: np.ndarray,
    iterations: int = 48,
) -> np.ndarray:
    """Continuous scalar field on faces: ~1 tooth, ~0 gingiva. Outside band = nan."""
    labels = np.asarray(labels, dtype=np.int64)
    field = np.full(graph.face_count, np.nan, dtype=np.float64)
    if band.rejected or not band.face_indices:
        return field

    tid = band.tooth_id
    band_set = set(band.face_indices)
    # Seed values
    for fi in band.face_indices:
        if tooth_seed[fi] and int(labels[fi]) == tid:
            field[fi] = 1.0
        elif ging_seed[fi] and int(labels[fi]) == BACKGROUND_LABEL:
            field[fi] = 0.0
        elif int(labels[fi]) == tid:
            field[fi] = 0.75
        elif int(labels[fi]) == BACKGROUND_LABEL:
            field[fi] = 0.25
        else:
            # Other tooth — clamp as hard barrier (not free).
            field[fi] = np.nan

    if method == FieldMethod.DISCRETE_BOUNDARY:
        for fi in band.face_indices:
            lab = int(labels[fi])
            if lab == tid:
                field[fi] = 1.0
            elif lab == BACKGROUND_LABEL:
                field[fi] = 0.0
        return field

    # Soft Dirichlet from geodesic blend as warm start
    d_tooth = _geodesic_band_distance(graph, band_set, tooth_seed & (labels == tid))
    d_ging = _geodesic_band_distance(
        graph, band_set, ging_seed & (labels == BACKGROUND_LABEL)
    )
    for fi in band.face_indices:
        if tooth_seed[fi] and int(labels[fi]) == tid:
            field[fi] = 1.0
            continue
        if ging_seed[fi] and int(labels[fi]) == BACKGROUND_LABEL:
            field[fi] = 0.0
            continue
        if int(labels[fi]) not in (tid, BACKGROUND_LABEL):
            continue
        dt = d_tooth.get(fi, 1e3)
        dg = d_ging.get(fi, 1e3)
        field[fi] = float(dg / max(1e-6, dt + dg))

    curvature_mode = method == FieldMethod.CURVATURE_WEIGHTED
    free = [
        fi
        for fi in band.face_indices
        if int(labels[fi]) in (tid, BACKGROUND_LABEL)
        and not (tooth_seed[fi] and int(labels[fi]) == tid)
        and not (ging_seed[fi] and int(labels[fi]) == BACKGROUND_LABEL)
    ]
    fixed = set(band.face_indices) - set(free)

    for _ in range(max(1, iterations)):
        nxt = field.copy()
        for fi in free:
            num = 0.0
            den = 0.0
            for gj, ang in zip(graph.neighbors[fi], graph.dihedral[fi], strict=True):
                if gj not in band_set:
                    continue
                if np.isnan(field[gj]):
                    continue
                w = _edge_weight(graph, fi, gj, float(ang), curvature_mode=curvature_mode)
                # Concavity bias: pull toward gingiva across sharp folds
                if curvature_mode and float(ang) > 0.55:
                    w *= 1.15
                num += w * float(field[gj])
                den += w
            if den > 0:
                nxt[fi] = num / den
        for fi in fixed:
            nxt[fi] = field[fi]
        field = nxt
    return field


def extract_isocontour(
    graph: FaceGraph,
    field: np.ndarray,
    band: CervicalBand,
    *,
    isovalue: float = 0.5,
) -> tuple[tuple[tuple[float, float, float], ...], float]:
    """Polyline of midpoints where field crosses isovalue across band edges."""
    if band.rejected:
        return (), 0.0
    pts: list[tuple[float, float, float]] = []
    length = 0.0
    band_set = set(band.face_indices)
    seen: set[tuple[int, int]] = set()
    for fi in band.face_indices:
        va = field[fi]
        if np.isnan(va):
            continue
        for gj, _ek in zip(graph.neighbors[fi], graph.edge_keys[fi], strict=True):
            if gj <= fi or gj not in band_set:
                continue
            vb = field[gj]
            if np.isnan(vb):
                continue
            if (va - isovalue) * (vb - isovalue) > 0:
                continue
            key = (fi, gj)
            if key in seen:
                continue
            seen.add(key)
            # Dual midpoint between face centroids (source mesh unchanged).
            t = 0.5
            if abs(float(vb - va)) > 1e-12:
                t = float((isovalue - va) / (vb - va))
                t = float(np.clip(t, 0.0, 1.0))
            p = (1.0 - t) * graph.centroids[fi] + t * graph.centroids[gj]
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    if len(pts) >= 2:
        arr = np.asarray(pts, dtype=np.float64)
        # Order by angle around centroid for a coherent loop proxy
        c = arr.mean(axis=0)
        ang = np.arctan2(arr[:, 1] - c[1], arr[:, 0] - c[0])
        order = np.argsort(ang)
        arr = arr[order]
        pts = [tuple(map(float, row)) for row in arr]
        length = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
        length += float(np.linalg.norm(arr[0] - arr[-1]))
    return tuple(pts), length


def validate_contour(
    graph: FaceGraph,
    labels: np.ndarray,
    band: CervicalBand,
    field: np.ndarray,
    *,
    proposed_labels: np.ndarray,
    base_perimeter: float,
    new_perimeter: float,
) -> tuple[bool, str]:
    """Reject unsafe reconstructed contours."""
    if band.rejected:
        return False, band.reject_reason or "band_rejected"
    tid = band.tooth_id
    band_set = set(band.face_indices)

    # Cross another tooth?
    for fi in band.face_indices:
        if int(proposed_labels[fi]) == tid:
            for gj in graph.neighbors[fi]:
                lj = int(proposed_labels[gj])
                if lj >= 0 and lj != tid and gj in band_set:
                    # Contact is OK at band edge; contamination = relabeling other tooth
                    pass
        if int(labels[fi]) >= 0 and int(labels[fi]) != tid:
            if int(proposed_labels[fi]) != int(labels[fi]):
                return False, "crosses_or_mutates_other_tooth"

    # Leave band: proposed tooth faces outside band for this tid that were gingiva
    # (we only write inside band — OK)

    # Disconnected tooth region inside band?
    tooth_faces = [fi for fi in band.face_indices if int(proposed_labels[fi]) == tid]
    if not tooth_faces:
        return False, "empty_tooth_in_band"
    seen = {tooth_faces[0]}
    stack = [tooth_faces[0]]
    while stack:
        fi = stack.pop()
        for gj in graph.neighbors[fi]:
            if gj in band_set and int(proposed_labels[gj]) == tid and gj not in seen:
                seen.add(gj)
                stack.append(gj)
    if len(seen) < len(tooth_faces) * 0.9:
        return False, "disconnected_tooth_region"

    # Abnormal perimeter change
    if base_perimeter > 1e-6:
        ratio = new_perimeter / base_perimeter
        if ratio < 0.45 or ratio > 2.2:
            return False, "abnormal_perimeter_change"

    # Ambiguous: field near 0.5 for most band
    vals = [float(field[fi]) for fi in band.face_indices if not np.isnan(field[fi])]
    if vals:
        near = sum(1 for v in vals if abs(v - 0.5) < 0.08)
        if near > 0.55 * len(vals):
            return False, "ambiguous_competing_field"

    return True, ""


def relabel_from_field(
    graph: FaceGraph,
    labels: np.ndarray,
    band: CervicalBand,
    field: np.ndarray,
    *,
    tooth_seed: np.ndarray,
    ging_seed: np.ndarray,
    isovalue: float = 0.5,
) -> np.ndarray:
    """B1: reclassify only band faces (tooth_i <-> gingiva)."""
    out = np.asarray(labels, dtype=np.int64).copy()
    if band.rejected:
        return out
    tid = band.tooth_id
    for fi in band.face_indices:
        if tooth_seed[fi] or ging_seed[fi]:
            continue
        cur = int(out[fi])
        if cur >= 0 and cur != tid:
            continue  # never tooth_i -> tooth_j
        v = field[fi]
        if np.isnan(v):
            continue
        out[fi] = tid if v >= isovalue else BACKGROUND_LABEL
    return out


def morphological_closing(
    graph: FaceGraph,
    labels: np.ndarray,
    bands: list[CervicalBand],
    *,
    rings: int,
    tooth_seed: np.ndarray,
    max_area_change_frac: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Label-space closing (dilate then erode) inside cervical bands only."""
    out = np.asarray(labels, dtype=np.int64).copy()
    meta: dict[str, Any] = {"rings": rings, "teeth": {}}
    if rings <= 0:
        return out, meta

    band_faces: set[int] = set()
    tooth_of: dict[int, int] = {}
    for b in bands:
        if b.rejected:
            continue
        for fi in b.face_indices:
            band_faces.add(fi)
            tooth_of[fi] = b.tooth_id

    for tid in sorted({b.tooth_id for b in bands if not b.rejected}):
        before = int(np.count_nonzero(out == tid))
        # Dilate: gingiva in band adjacent to tid -> tid
        cur = out.copy()
        for _ in range(rings):
            nxt = cur.copy()
            for fi in band_faces:
                if tooth_of.get(fi) != tid:
                    continue
                if tooth_seed[fi]:
                    continue
                if int(cur[fi]) != BACKGROUND_LABEL:
                    continue
                if any(int(cur[g]) == tid for g in graph.neighbors[fi]):
                    # Barrier: neighbor other tooth blocks
                    if any(
                        int(cur[g]) >= 0 and int(cur[g]) != tid
                        for g in graph.neighbors[fi]
                    ):
                        continue
                    nxt[fi] = tid
            cur = nxt
        # Erode: tid in band with gingiva neighbor -> gingiva (not seeds)
        for _ in range(rings):
            nxt = cur.copy()
            for fi in band_faces:
                if tooth_of.get(fi) != tid:
                    continue
                if tooth_seed[fi]:
                    continue
                if int(cur[fi]) != tid:
                    continue
                if any(int(cur[g]) == BACKGROUND_LABEL for g in graph.neighbors[fi]):
                    if any(
                        int(cur[g]) >= 0 and int(cur[g]) != tid
                        for g in graph.neighbors[fi]
                    ):
                        continue
                    nxt[fi] = BACKGROUND_LABEL
            cur = nxt
        after = int(np.count_nonzero(cur == tid))
        frac = abs(after - before) / max(1, before)
        if frac > max_area_change_frac:
            meta["teeth"][str(tid)] = {
                "applied": False,
                "reject": "area_change",
                "frac": frac,
            }
            continue
        # Apply only this tooth's band changes
        for fi in band_faces:
            if tooth_of.get(fi) == tid:
                out[fi] = cur[fi]
        meta["teeth"][str(tid)] = {"applied": True, "frac": frac}
    return out, meta


def reconstruct_tooth_contour(
    graph: FaceGraph,
    labels: np.ndarray,
    band: CervicalBand,
    *,
    field_method: FieldMethod,
    tooth_seed: np.ndarray,
    ging_seed: np.ndarray,
) -> tuple[ContourRecord, np.ndarray, np.ndarray]:
    """Field + contour + proposed B1 labels for one tooth."""
    field = compute_boundary_field(
        graph,
        labels,
        band,
        method=field_method,
        tooth_seed=tooth_seed,
        ging_seed=ging_seed,
    )
    base_poly, base_len = extract_isocontour(
        graph,
        np.where(
            np.isnan(field),
            np.where(np.asarray(labels) == band.tooth_id, 1.0, 0.0),
            field,
        ),
        band,
    )
    # Discrete baseline perimeter from current labels
    disc = np.full(graph.face_count, np.nan)
    for fi in band.face_indices:
        lab = int(labels[fi])
        if lab == band.tooth_id:
            disc[fi] = 1.0
        elif lab == BACKGROUND_LABEL:
            disc[fi] = 0.0
    _, disc_len = extract_isocontour(graph, disc, band)
    proposed = relabel_from_field(
        graph, labels, band, field, tooth_seed=tooth_seed, ging_seed=ging_seed
    )
    poly, perim = extract_isocontour(graph, field, band)
    ok, reason = validate_contour(
        graph,
        labels,
        band,
        field,
        proposed_labels=proposed,
        base_perimeter=disc_len if disc_len > 0 else base_len,
        new_perimeter=perim,
    )
    rec = ContourRecord(
        tooth_id=band.tooth_id,
        accepted=ok,
        reject_reason=reason,
        field_method=field_method.value,
        isovalue=0.5,
        perimeter=perim,
        polyline=poly if ok else (),
        band_face_count=len(band.face_indices),
    )
    if not ok:
        proposed = np.asarray(labels, dtype=np.int64).copy()
    return rec, field, proposed


def apply_b1_reconstruction(
    graph: FaceGraph,
    base: LabelSnapshot,
    *,
    field_method: FieldMethod,
) -> tuple[LabelSnapshot, list[ContourRecord], list[PresentationBoundary], list[FringeRecord]]:
    labels = np.asarray(base.face_instance, dtype=np.int64).copy()
    tooth_seed, ging_seed = stable_seeds(graph, labels)
    bands = build_cervical_bands(graph, labels, ring_width=2)
    contours: list[ContourRecord] = []
    presentation: list[PresentationBoundary] = []
    out = labels.copy()
    for band in bands:
        rec, _field, proposed = reconstruct_tooth_contour(
            graph,
            labels,
            band,
            field_method=field_method,
            tooth_seed=tooth_seed,
            ging_seed=ging_seed,
        )
        contours.append(rec)
        if rec.accepted:
            for fi in band.face_indices:
                # Merge: only overwrite tooth_id or gingiva
                cur = int(out[fi])
                prop = int(proposed[fi])
                if cur >= 0 and cur != band.tooth_id:
                    continue
                if prop == band.tooth_id or prop == BACKGROUND_LABEL:
                    out[fi] = prop
            presentation.append(
                PresentationBoundary(
                    tooth_id=band.tooth_id,
                    polyline=rec.polyline,
                    geometry_classification="SEGMENTATION_DERIVED_REFINEMENT",
                    notes=(
                        "Isocontour on source face dual from continuous field. "
                        "Not sub-triangle clinical truth. Not AI prediction."
                    ),
                )
            )
    fringe, out = classify_fringe(
        graph, out, build_cervical_bands(graph, out, ring_width=2)
    )
    snap = LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=f"cervical_field_{field_method.value}_b1",
        method_version=RECONSTRUCTION_VERSION,
        face_instance=out,
        source_sha256=base.source_sha256,
        prepared_sha256=base.prepared_sha256,
        snapshot_sha256=_hash_labels(
            out, salt=f"CERV_RECON_B1:{field_method.value}:{base.snapshot_sha256}"
        ),
        notes=(
            "CERVICAL_BOUNDARY_RECONSTRUCTION B1 field isocontour relabel in band. "
            "Derived from graph-cut. Not AI prediction. Not clinical verification."
        ),
    )
    return snap, contours, presentation, fringe


def apply_b2_presentation(
    graph: FaceGraph,
    base: LabelSnapshot,
    *,
    field_method: FieldMethod = FieldMethod.HARMONIC_GEODESIC,
) -> tuple[LabelSnapshot, list[ContourRecord], list[PresentationBoundary], list[FringeRecord]]:
    """B2: freeze face labels; attach presentation contours only."""
    labels = np.asarray(base.face_instance, dtype=np.int64).copy()
    tooth_seed, ging_seed = stable_seeds(graph, labels)
    bands = build_cervical_bands(graph, labels, ring_width=2)
    contours: list[ContourRecord] = []
    presentation: list[PresentationBoundary] = []
    for band in bands:
        rec, _field, _prop = reconstruct_tooth_contour(
            graph,
            labels,
            band,
            field_method=field_method,
            tooth_seed=tooth_seed,
            ging_seed=ging_seed,
        )
        # For B2, accept contour for presentation even if relabel would be rejected,
        # but still require non-empty polyline and band not rejected.
        contours.append(rec)
        if not band.rejected and rec.polyline:
            presentation.append(
                PresentationBoundary(
                    tooth_id=band.tooth_id,
                    polyline=rec.polyline,
                    geometry_classification="PRESENTATION_ONLY",
                    notes=(
                        "PRESENTATION_ONLY cervical contour from field. "
                        "Underlying face labels unchanged (graph-cut). "
                        "Not source segmentation truth."
                    ),
                )
            )
    fringe, _ = classify_fringe(graph, labels, bands)
    snap = LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method="cervical_field_b2_presentation",
        method_version=RECONSTRUCTION_VERSION,
        face_instance=labels,  # immutable vs graph-cut labels
        source_sha256=base.source_sha256,
        prepared_sha256=base.prepared_sha256,
        snapshot_sha256=_hash_labels(
            labels, salt=f"CERV_RECON_B2:{field_method.value}:{base.snapshot_sha256}"
        ),
        notes=(
            "CERVICAL_BOUNDARY_RECONSTRUCTION B2 presentation contours only. "
            "Face labels identical to graph-cut parent. Not clinical verification."
        ),
    )
    return snap, contours, presentation, fringe


def apply_morph_closing_variant(
    graph: FaceGraph,
    base: LabelSnapshot,
    *,
    rings: int,
) -> tuple[LabelSnapshot, list[FringeRecord], dict[str, Any]]:
    labels = np.asarray(base.face_instance, dtype=np.int64).copy()
    tooth_seed, _ging = stable_seeds(graph, labels)
    bands = build_cervical_bands(graph, labels, ring_width=2)
    closed, meta = morphological_closing(
        graph, labels, bands, rings=rings, tooth_seed=tooth_seed
    )
    fringe, closed = classify_fringe(
        graph, closed, build_cervical_bands(graph, closed, ring_width=2)
    )
    snap = LabelSnapshot(
        layer=LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
        method=f"morphological_closing_{rings}ring",
        method_version=RECONSTRUCTION_VERSION,
        face_instance=closed,
        source_sha256=base.source_sha256,
        prepared_sha256=base.prepared_sha256,
        snapshot_sha256=_hash_labels(
            closed, salt=f"CERV_MORPH_{rings}:{base.snapshot_sha256}"
        ),
        notes=(
            f"Label-space morphological closing ({rings}-ring) in cervical band. "
            "Benchmark only. Not AI prediction. Not clinical verification."
        ),
    )
    return snap, fringe, meta


def run_reconstruction_suite(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    arch: str,
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """A / B1-harmonic / B1-curvature / B2 / C2 / C3 benchmark pack."""
    import time

    source_ref = np.asarray(vertices, dtype=np.float64).copy()
    t0 = time.perf_counter()
    model, graph = model_prediction_snapshot(
        vertices, faces, vertex_instances, source_sha256=source_sha256
    )
    graphcut = refine_graphcut_icm(model, graph)
    graphcut, _ = apply_island_cleanup(graphcut, graph)
    t_a = time.perf_counter()

    b1h, c_b1h, p_b1h, f_b1h = apply_b1_reconstruction(
        graph, graphcut, field_method=FieldMethod.HARMONIC_GEODESIC
    )
    t_b1h = time.perf_counter()
    b1c, c_b1c, p_b1c, f_b1c = apply_b1_reconstruction(
        graph, graphcut, field_method=FieldMethod.CURVATURE_WEIGHTED
    )
    t_b1c = time.perf_counter()
    b2, c_b2, p_b2, f_b2 = apply_b2_presentation(graph, graphcut)
    t_b2 = time.perf_counter()
    c2, f_c2, meta_c2 = apply_morph_closing_variant(graph, graphcut, rings=1)
    t_c2 = time.perf_counter()
    c3, f_c3, meta_c3 = apply_morph_closing_variant(graph, graphcut, rings=2)
    t_c3 = time.perf_counter()

    def pack(
        snap: LabelSnapshot,
        fringe: list[FringeRecord],
        runtime_ms: float,
        *,
        contours: list[ContourRecord] | None = None,
        presentation: list[PresentationBoundary] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        accepted = [c for c in (contours or []) if c.accepted]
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
                "cervical_boundary_length": float(
                    sum(c.perimeter for c in accepted)
                ),
                "accepted_contour_count": len(accepted),
                "rejected_contour_count": len(contours or []) - len(accepted),
                "presentation_contour_count": len(presentation or []),
                "runtime_ms": runtime_ms,
                "source_geometry_delta": base_m["source_vertex_delta_max"],
                "clinical_verification": False,
                "truth_state": LayerKind.SEGMENTATION_DERIVED_REFINEMENT.value,
            },
            "contours": [asdict(c) for c in (contours or [])[:40]],
            "presentation": [asdict(p) for p in (presentation or [])[:40]],
            "fringe": [asdict(f) for f in fringe[:80]],
            "extra": extra or {},
            "face_instance": snap.face_instance,
            "snap": snap,
        }

    bands_a = build_cervical_bands(graph, graphcut.face_instance)
    fa, _ = classify_fringe(graph, graphcut.face_instance, bands_a)
    pack_a = pack(graphcut, fa, (t_a - t0) * 1000)
    pack_a["metrics"].update(
        changed_face_stats(graphcut.face_instance, graphcut.face_instance)
    )

    packs = {
        ReconstructionVariant.A_DISCRETE.value: pack_a,
        ReconstructionVariant.B1_HARMONIC_RELABEL.value: pack(
            b1h, f_b1h, (t_b1h - t_a) * 1000, contours=c_b1h, presentation=p_b1h
        ),
        ReconstructionVariant.B1_CURVATURE_RELABEL.value: pack(
            b1c, f_b1c, (t_b1c - t_b1h) * 1000, contours=c_b1c, presentation=p_b1c
        ),
        ReconstructionVariant.B2_PRESENTATION.value: pack(
            b2, f_b2, (t_b2 - t_b1c) * 1000, contours=c_b2, presentation=p_b2
        ),
        ReconstructionVariant.C2_ONE_RING_CLOSING.value: pack(
            c2, f_c2, (t_c2 - t_b2) * 1000, extra=meta_c2
        ),
        ReconstructionVariant.C3_TWO_RING_CLOSING.value: pack(
            c3, f_c3, (t_c3 - t_c2) * 1000, extra=meta_c3
        ),
    }

    winner, reason = select_reconstruction_winner(
        {k: v["metrics"] for k, v in packs.items()}
    )
    return {
        "arch": arch,
        "model_prediction_sha256": model.snapshot_sha256,
        "graphcut_sha256": graphcut.snapshot_sha256,
        "methods": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("face_instance", "snap")}
            for k, v in packs.items()
        },
        "labels": {k: v["face_instance"] for k, v in packs.items()},
        "snaps": {k: v["snap"] for k, v in packs.items()},
        "winner": winner,
        "winner_reason": reason,
        "total_runtime_ms": (t_c3 - t0) * 1000,
        "graph": graph,
        "model": model,
        "graphcut": graphcut,
        "source_ref": source_ref,
    }


def select_reconstruction_winner(metrics: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Prefer cleaner boundary without leakage/TT regression or geometry delta."""
    a = metrics[ReconstructionVariant.A_DISCRETE.value]

    def score(name: str, m: dict[str, Any]) -> float:
        if m.get("source_geometry_delta", m.get("source_vertex_delta_max", 0)) > 0:
            return -1e12
        if m.get("tooth_leakage_islands", 0) > a.get("tooth_leakage_islands", 0):
            return -1e8
        if m.get("tooth_tooth_crossing_count", 0) > a.get(
            "tooth_tooth_crossing_count", 0
        ) * 1.35 + 20:
            return -1e9
        # B2 never changes labels — score presentation utility lightly, prefer A for prod
        if name == ReconstructionVariant.B2_PRESENTATION.value:
            return (
                -12.0 * m.get("gingiva_fringe_components", 0)
                - 8.0 * m.get("one_ring_boundary_zigzags", 0)
                - 0.5  # slight preference against B2 as production label method
            )
        return (
            -30.0 * m.get("tooth_leakage_islands", 0)
            - 12.0 * m.get("gingiva_fringe_components", 0)
            - 4.0 * m.get("fringe_total_area", 0.0)
            - 10.0 * m.get("one_ring_boundary_zigzags", 0)
            - 18.0 * m.get("boundary_turning_angle_variance", 0.0)
            - 8.0 * m.get("boundary_roughness_proxy", 0.0)
            - 0.01 * m.get("normalized_boundary_length", 0.0)
            - 0.4 * m.get("changed_face_percentage", 0.0)
        )

    scores = {k: score(k, v) for k, v in metrics.items()}
    # B2 is presentation-only — never a production label winner.
    label_scores = {
        k: s
        for k, s in scores.items()
        if k != ReconstructionVariant.B2_PRESENTATION.value
    }
    best = max(
        label_scores.items(),
        key=lambda kv: (
            kv[1],
            kv[0] == ReconstructionVariant.A_DISCRETE.value,
        ),
    )
    # Material improvement required vs A
    a_score = scores[ReconstructionVariant.A_DISCRETE.value]
    if best[0] != ReconstructionVariant.A_DISCRETE.value and best[1] < a_score + 8.0:
        return ReconstructionVariant.A_DISCRETE.value, (
            f"No material numeric win over A "
            f"(A={a_score:.2f}, best={best[0]}:{best[1]:.2f}); "
            "keep CURRENT_GRAPH_CUT"
        )
    return best[0], (
        f"{best[0]} score={best[1]:.2f}; "
        + ", ".join(f"{k.split('_')[0]}={scores[k]:.1f}" for k in list(scores)[:4])
    )
