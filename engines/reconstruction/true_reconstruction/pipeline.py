"""R12 true reconstruction orchestration (A/B/C/D modes)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from engines.reconstruction.meshlib_presentation import RemeshedPart, _boundary_edge_count
from engines.reconstruction.true_reconstruction.cervical_loops import (
    normalize_cervical_loop,
    order_loops_along_arch,
)
from engines.reconstruction.true_reconstruction.crown_augmentation import augment_crown
from engines.reconstruction.true_reconstruction.gingival_cage import reconstruct_gingival_cage
from engines.reconstruction.true_reconstruction.interproximal import (
    detect_neighbor_pairs,
    interproximal_report,
    mask_raw_papilla_faces,
)

METHOD = "r12_true_dental_reconstruction"
METHOD_VERSION = "1.0.0"


class ReconstructionMode(str, Enum):
    """A/B/C/D experiment modes."""

    A_CURRENT_MESHLIB = "A_current_r11_meshlib"
    B_CROWN_ONLY = "B_crown_augmentation_only"
    C_GINGIVA_CAGE_ONLY = "C_gingiva_cage_only"
    D_FULL = "D_crown_plus_gingiva_cage"


@dataclass
class TrueReconstructionSummary:
    method: str = METHOD
    method_version: str = METHOD_VERSION
    mode: str = ReconstructionMode.D_FULL.value
    tooth_count: int = 0
    has_gingiva: bool = False
    warnings: list[str] = field(default_factory=list)
    truth_class: str = "PRESENTATION_ONLY"
    clinical_truth_unchanged: bool = True
    provenance: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    boundary: dict[str, Any] = field(default_factory=dict)


def _arch_center(vertices: np.ndarray, labels: np.ndarray) -> np.ndarray:
    tooth = np.asarray(vertices, dtype=np.float64)[np.asarray(labels, dtype=np.int64) >= 0]
    if len(tooth) == 0:
        return np.asarray(vertices, dtype=np.float64).mean(axis=0)
    return tooth.mean(axis=0)


def _neighbor_cloud(
    vertices: np.ndarray,
    labels: np.ndarray,
    instance_id: int,
) -> np.ndarray:
    labs = np.asarray(labels, dtype=np.int64)
    mask = (labs >= 0) & (labs != int(instance_id))
    return np.asarray(vertices, dtype=np.float64)[mask]


def reconstruct_arch_true(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    mode: ReconstructionMode | str = ReconstructionMode.D_FULL,
    case_id: str = "",
    boundary_variant: str = "A_segmentation_label_boundary",
    doctor_boundary_overrides: dict[int, list[list[float]]] | None = None,
    source_scan_sha256: str = "",
    segmentation_artifact_id: str | None = None,
    markers: list[list[float]] | None = None,
    precomputed_boundary_package: Any | None = None,
) -> tuple[list[RemeshedPart], dict[str, Any], Any]:
    """
    True two-stage reconstruction for one arch.

    Modes:
      A — current MeshLib presentation (baseline)
      B — crown augmentation + current gingiva remesh
      C — current tooth remesh + gingival cage
      D — crown augmentation + gingival cage (north-star)
    """
    mode_enum = ReconstructionMode(mode) if not isinstance(mode, ReconstructionMode) else mode
    t0 = time.perf_counter()
    warnings: list[str] = []

    # Mode A: pure current path.
    if mode_enum is ReconstructionMode.A_CURRENT_MESHLIB:
        from engines.reconstruction.meshlib_presentation import reconstruct_arch_presentation

        parts, summary, pkg = reconstruct_arch_presentation(
            arch=arch,
            vertices=vertices,
            faces=faces,
            vertex_instances=vertex_instances,
            case_id=case_id,
            boundary_variant=boundary_variant,
            doctor_boundary_overrides=doctor_boundary_overrides,
            source_scan_sha256=source_scan_sha256,
            segmentation_artifact_id=segmentation_artifact_id,
            markers=markers,
            precomputed_boundary_package=precomputed_boundary_package,
        )
        summary = {
            **summary,
            "r12_mode": mode_enum.value,
            "r12_method": METHOD,
            "r12_method_version": METHOD_VERSION,
        }
        return parts, summary, pkg

    from engines.reconstruction.presentation_boundary import (
        BoundaryVariant,
        cut_tooth_region_by_labels,
        extract_presentation_boundaries,
    )
    from engines.reconstruction.meshlib_presentation import remesh_source_constrained
    from engines.segmentation.face_masks import FaceMapPolicy, assign_faces

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labels = np.asarray(vertex_instances, dtype=np.int64)

    if precomputed_boundary_package is not None:
        boundary_pkg = precomputed_boundary_package
    else:
        boundary_pkg = extract_presentation_boundaries(
            case_id=case_id or "unknown",
            arch=arch,
            vertices=verts,
            faces=tris,
            vertex_instances=labels,
            variant=BoundaryVariant(boundary_variant),
            source_scan_sha256=source_scan_sha256,
            segmentation_artifact_id=segmentation_artifact_id,
            markers=markers,
            doctor_boundary_overrides=doctor_boundary_overrides,
        )

    face_labels = boundary_pkg.refined_face_labels
    if face_labels is None:
        face_labels = assign_faces(
            verts, tris, labels, policy=FaceMapPolicy.MAJORITY
        ).face_instance.copy()
        face_labels[face_labels == -2] = -1

    arch_c = _arch_center(verts, labels)
    tooth_ids = sorted({int(v) for v in face_labels.tolist() if v >= 0})
    parts: list[RemeshedPart] = []
    crown_loops_raw: dict[int, np.ndarray] = {}
    crown_results = []

    do_crown = mode_enum in (ReconstructionMode.B_CROWN_ONLY, ReconstructionMode.D_FULL)
    do_cage = mode_enum in (ReconstructionMode.C_GINGIVA_CAGE_ONLY, ReconstructionMode.D_FULL)

    # --- Teeth ---
    for instance_id in tooth_ids:
        t_tooth = time.perf_counter()
        art = next(
            (a for a in boundary_pkg.artifacts if a.tooth_instance_id == instance_id),
            None,
        )
        local_v, local_f, face_idx = cut_tooth_region_by_labels(
            verts, tris, face_labels, instance_id=instance_id
        )
        if len(local_f) < 20:
            warnings.append(f"{arch}:{instance_id}: too few faces; skipped")
            continue

        doctor_loop = None
        parent_fp = ""
        if art is not None and art.accepted and art.boundary_vertices:
            doctor_loop = [list(p) for p in art.boundary_vertices]
            parent_fp = art.deterministic_fingerprint

        be_before = _boundary_edge_count(local_f)
        if do_crown:
            neigh = _neighbor_cloud(verts, labels, instance_id)
            aug = augment_crown(
                instance_id=instance_id,
                vertices=local_v,
                faces=local_f,
                doctor_loop=doctor_loop,
                neighbor_tooth_points=neigh if len(neigh) else None,
                case_id=case_id,
                source_scan_sha256=source_scan_sha256,
                parent_boundary_fingerprint=parent_fp,
            )
            out_v, out_f = aug.vertices, aug.faces
            # Prefer doctor/source cervical loop — remesh hole-fill closes mesh boundaries.
            if doctor_loop is not None and len(doctor_loop) >= 8:
                crown_loops_raw[instance_id] = np.asarray(doctor_loop, dtype=np.float64)
            elif len(aug.cervical_loop) >= 8:
                crown_loops_raw[instance_id] = aug.cervical_loop
            else:
                crown_loops_raw[instance_id] = np.zeros((0, 3), dtype=np.float64)
            crown_results.append(aug)
            stats = {
                **aug.stats,
                "cut_method": "unanimous_tooth_faces",
                "crown_augmentation": True,
                "provenance": aug.provenance,
                "source_face_count": int(len(face_idx)),
            }
        else:
            # Current MeshLib tooth remesh (for mode C).
            out_v, out_f, remesh_stats = remesh_source_constrained(
                local_v,
                local_f,
                target_edge_len=0.26,
                relax_iters=2,
                project=True,
                fill_small_holes=True,
            )
            if doctor_loop is not None and len(doctor_loop) >= 8:
                crown_loops_raw[instance_id] = np.asarray(doctor_loop, dtype=np.float64)
            else:
                from engines.reconstruction.true_reconstruction.crown_augmentation import (
                    _extract_cervical_polyline,
                )

                crown_loops_raw[instance_id] = _extract_cervical_polyline(out_v, out_f)
            stats = {
                **remesh_stats,
                "cut_method": "unanimous_tooth_faces",
                "crown_augmentation": False,
                "source_face_count": int(len(face_idx)),
            }

        parts.append(
            RemeshedPart(
                instance_id=instance_id,
                role="tooth",
                vertices=out_v,
                faces=out_f,
                source_vertex_count=int(len(local_v)),
                source_face_count=int(len(local_f)),
                boundary_edges_before=be_before,
                boundary_edges_after=_boundary_edge_count(out_f),
                runtime_ms=(time.perf_counter() - t_tooth) * 1000.0,
                stats=stats,
            )
        )

    # --- Normalize cervical loops (fallback from tooth cloud when boundary missing) ---
    normalized = []
    for instance_id, loop_pts in crown_loops_raw.items():
        tooth_part = next((p for p in parts if p.instance_id == instance_id), None)
        crown_v = tooth_part.vertices if tooth_part is not None else verts
        art = next(
            (a for a in boundary_pkg.artifacts if a.tooth_instance_id == instance_id),
            None,
        )
        pts = np.asarray(loop_pts, dtype=np.float64)
        if len(pts) < 8 and tooth_part is not None and len(tooth_part.vertices) >= 16:
            # Source-constrained fallback: apical ring of the tooth cloud (not FDI / not invented tooth).
            tv = np.asarray(tooth_part.vertices, dtype=np.float64)
            z = tv[:, 2]
            z_lo = float(np.percentile(z, 8))
            z_hi = float(np.percentile(z, 22))
            band = tv[(z >= z_lo) & (z <= z_hi)]
            if len(band) >= 16:
                cxy = band[:, :2].mean(axis=0)
                ang = np.arctan2(band[:, 1] - cxy[1], band[:, 0] - cxy[0])
                order = np.argsort(ang)
                # Take evenly spaced samples around the apical band.
                sel = order[np.linspace(0, len(order) - 1, 48).astype(int)]
                pts = band[sel]
                crown_loops_raw[instance_id] = pts

        neigh_pts = [
            crown_loops_raw[oid]
            for oid in crown_loops_raw
            if oid != instance_id and len(np.asarray(crown_loops_raw[oid])) >= 8
        ]
        norm = normalize_cervical_loop(
            instance_id=instance_id,
            loop_points=pts,
            crown_vertices=crown_v,
            arch_center=arch_c,
            neighbor_loops=neigh_pts,
            case_id=case_id,
            source_scan_sha256=source_scan_sha256,
            parent_boundary_fingerprint=art.deterministic_fingerprint if art else "",
        )
        normalized.append(norm)
        if not norm.accepted:
            warnings.append(f"{arch}:{instance_id}: cervical loop rejected ({norm.reject_reason})")

    ordered = order_loops_along_arch(normalized, arch_c)
    pairs = detect_neighbor_pairs(ordered)

    # Papilla mask on raw source (constraint hygiene; cage does not use raw topology).
    papilla_keep = mask_raw_papilla_faces(verts, tris, face_labels, pairs)
    papilla_dropped = int(np.count_nonzero(~papilla_keep & (face_labels == -1)))

    # --- Gingiva ---
    t_g = time.perf_counter()
    if do_cage:
        tooth_cloud = (
            np.concatenate([p.vertices for p in parts if p.role == "tooth"], axis=0)
            if any(p.role == "tooth" for p in parts)
            else np.zeros((0, 3), dtype=np.float64)
        )
        cage = reconstruct_gingival_cage(
            ordered,
            pairs,
            case_id=case_id,
            source_scan_sha256=source_scan_sha256,
            arch=arch,
            subdivide=True,
            tooth_vertices=tooth_cloud,
        )
        if len(cage.faces) >= 40:
            parts.append(
                RemeshedPart(
                    instance_id=-1,
                    role="gingiva",
                    vertices=cage.vertices,
                    faces=cage.faces,
                    source_vertex_count=0,
                    source_face_count=0,
                    boundary_edges_before=0,
                    boundary_edges_after=_boundary_edge_count(cage.faces),
                    runtime_ms=(time.perf_counter() - t_g) * 1000.0,
                    stats={
                        **cage.stats,
                        "cut_method": "gingival_arch_cage",
                        "papilla_faces_ignored": papilla_dropped,
                        "provenance": cage.provenance,
                        "interproximal": interproximal_report(pairs, cage.tween_curves),
                        "central_curve_len": cage.stats.get("central_len"),
                        "tween_count": len(cage.tween_curves),
                    },
                )
            )
        else:
            warnings.append(f"{arch}: gingival cage too small ({len(cage.faces)} faces)")
            # Fallback to exterior remesh so Verify still has pink tissue.
            do_cage = False

    if not do_cage:
        # Mode B or cage failure: current exterior-to-loops gingiva remesh.
        from engines.reconstruction.presentation_boundary import cut_gingiva_exterior_to_loops
        from engines.reconstruction.meshlib_presentation import _drop_tiny_components

        loops_idx = [
            a.boundary_source_vertex_indices
            for a in boundary_pkg.artifacts
            if a.accepted and a.boundary_source_vertex_indices
        ]
        g_v, g_f, g_idx = cut_gingiva_exterior_to_loops(
            verts, tris, face_labels, loops=loops_idx, max_distance_to_tooth=3.2
        )
        # Also drop papilla corridor faces if still present after reindex — approximate by distance.
        g_v, g_f, dropped = _drop_tiny_components(g_v, g_f, min_faces=80)
        if len(g_f) >= 80:
            out_v, out_f, stats = remesh_source_constrained(
                g_v,
                g_f,
                target_edge_len=0.35,
                relax_iters=5,
                project=True,
                fill_small_holes=True,
                max_hole_edges=200,
            )
            parts.append(
                RemeshedPart(
                    instance_id=-1,
                    role="gingiva",
                    vertices=out_v,
                    faces=out_f,
                    source_vertex_count=int(len(g_v)),
                    source_face_count=int(len(g_f)),
                    boundary_edges_before=_boundary_edge_count(g_f),
                    boundary_edges_after=_boundary_edge_count(out_f),
                    runtime_ms=(time.perf_counter() - t_g) * 1000.0,
                    stats={
                        **stats,
                        "cut_method": "exterior_to_loops",
                        "papilla_faces_ignored": papilla_dropped,
                        "source_faces": int(len(g_idx)),
                        "dropped": dropped,
                    },
                )
            )
        else:
            warnings.append(f"{arch}: gingiva faces too few ({len(g_f)})")

    summary = {
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "r12_mode": mode_enum.value,
        "library": "MeshLib+numpy+scipy",
        "library_version": METHOD_VERSION,
        "tooth_count": sum(1 for p in parts if p.role == "tooth"),
        "has_gingiva": any(p.role == "gingiva" for p in parts),
        "warnings": warnings + list(boundary_pkg.warnings),
        "truth_class": "PRESENTATION_ONLY",
        "clinical_truth_unchanged": True,
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
        "boundary": {
            "variant": boundary_pkg.variant,
            "accepted": sum(1 for a in boundary_pkg.artifacts if a.accepted),
            "rejected": sum(1 for a in boundary_pkg.artifacts if not a.accepted),
            "normalized_loops": sum(1 for L in normalized if L.accepted),
            "neighbor_pairs": len(pairs),
            "papilla_faces_ignored": papilla_dropped,
        },
        "crown_augmentation": do_crown
        or mode_enum is ReconstructionMode.B_CROWN_ONLY,
        "gingival_cage": mode_enum
        in (ReconstructionMode.C_GINGIVA_CAGE_ONLY, ReconstructionMode.D_FULL),
    }
    return parts, summary, boundary_pkg
