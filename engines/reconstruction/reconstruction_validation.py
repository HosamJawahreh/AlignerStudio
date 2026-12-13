"""Validation gates for automatic tooth reconstruction (UX-2R v4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh

from engines.reconstruction.metrics import compute_metrics, source_distances

# Conservative patient-specific fidelity gates (mm-ish scan units).
MAX_MEAN_DEVIATION = 0.28
MAX_P95_DEVIATION = 0.55
MAX_HAUSDORFF = 1.25


@dataclass(frozen=True)
class ToothReconstructionReport:
    tooth_ref: str
    method: str
    method_version: str
    source_face_coverage: float
    source_vertex_coverage: float
    mean_source_deviation: float | None
    p95_source_deviation: float | None
    hausdorff_approx: float | None
    max_deviation: float | None
    boundary_edge_count: int
    triangle_count: int
    watertight: bool
    truth: str
    source_sha: str | None
    segmentation_snapshot_hash: str | None
    accepted: bool
    reject_reason: str
    presentation_family: str | None
    family_truth: str | None


def fidelity_gate(
    *,
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    out_vertices: np.ndarray,
    out_faces: np.ndarray,
    tooth_ref: str,
    method: str,
    method_version: str,
    source_sha: str | None = None,
    segmentation_snapshot_hash: str | None = None,
    presentation_family: str | None = None,
    family_truth: str | None = None,
) -> ToothReconstructionReport:
    src_v = np.asarray(source_vertices, dtype=np.float64)
    out_mesh = trimesh.Trimesh(
        vertices=np.asarray(out_vertices, dtype=np.float64),
        faces=np.asarray(out_faces, dtype=np.int64),
        process=False,
    )
    metrics = compute_metrics(vertices=out_vertices, faces=out_faces, source_vertices=src_v)
    mean_d, p95_d, haus = source_distances(src_v, out_mesh)
    # Coverage proxies: fraction of source verts within mean gate ball of output.
    coverage_v = 0.0
    if mean_d is not None and len(src_v):
        try:
            _c, dist, _ = trimesh.proximity.closest_point(out_mesh, src_v)
            dist = np.asarray(dist, dtype=np.float64)
            coverage_v = float(np.mean(dist < MAX_MEAN_DEVIATION * 2.5))
        except Exception:
            coverage_v = 0.0
    coverage_f = float(min(1.0, len(out_faces) / max(1, len(source_faces))))

    reject = ""
    accepted = True
    if mean_d is not None and mean_d > MAX_MEAN_DEVIATION:
        accepted = False
        reject = f"mean_deviation:{mean_d:.4f}"
    elif p95_d is not None and p95_d > MAX_P95_DEVIATION:
        accepted = False
        reject = f"p95_deviation:{p95_d:.4f}"
    elif haus is not None and haus > MAX_HAUSDORFF:
        accepted = False
        reject = f"hausdorff:{haus:.4f}"
    elif coverage_v < 0.72:
        accepted = False
        reject = f"low_source_coverage:{coverage_v:.3f}"
    elif len(out_faces) == 0:
        accepted = False
        reject = "empty_output"

    return ToothReconstructionReport(
        tooth_ref=tooth_ref,
        method=method,
        method_version=method_version,
        source_face_coverage=coverage_f,
        source_vertex_coverage=coverage_v,
        mean_source_deviation=mean_d,
        p95_source_deviation=p95_d,
        hausdorff_approx=haus,
        max_deviation=haus,
        boundary_edge_count=metrics.boundary_edge_count,
        triangle_count=metrics.triangle_count,
        watertight=metrics.is_watertight,
        truth="DERIVED_GEOMETRY / PRESENTATION_ONLY",
        source_sha=source_sha,
        segmentation_snapshot_hash=segmentation_snapshot_hash,
        accepted=accepted,
        reject_reason=reject,
        presentation_family=presentation_family,
        family_truth=family_truth,
    )


def report_to_dict(report: ToothReconstructionReport) -> dict[str, Any]:
    return {
        "tooth_ref": report.tooth_ref,
        "method": report.method,
        "method_version": report.method_version,
        "source_face_coverage": report.source_face_coverage,
        "source_vertex_coverage": report.source_vertex_coverage,
        "mean_source_deviation": report.mean_source_deviation,
        "p95_source_deviation": report.p95_source_deviation,
        "hausdorff_approx": report.hausdorff_approx,
        "max_deviation": report.max_deviation,
        "boundary_edge_count": report.boundary_edge_count,
        "triangle_count": report.triangle_count,
        "watertight": report.watertight,
        "truth": report.truth,
        "source_sha": report.source_sha,
        "segmentation_snapshot_hash": report.segmentation_snapshot_hash,
        "accepted": report.accepted,
        "reject_reason": report.reject_reason,
        "presentation_family": report.presentation_family,
        "family_truth": report.family_truth,
    }
