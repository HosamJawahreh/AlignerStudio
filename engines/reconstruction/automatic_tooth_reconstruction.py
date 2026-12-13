"""Automatic tooth reconstruction benchmark + product candidate (UX-2R v4).

Contract: automatic-tooth-reconstruction-1

Architecture:
  MODEL_PREDICTION / GRAPH_CUT → SEGMENTATION_TRUTH (immutable)
    → AUTOMATIC_TOOTH_RECONSTRUCTION → PRESENTATION CAD SURFACE

Layers stay separate. No fabricated roots/FDI/clinical verification.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from adapters.toothinstancenet.fixture import ARTIFACT_ID, _load_indexed_stl
from engines.reconstruction.cervical_reconstruction import reconstruct_cervical_loop
from engines.reconstruction.gingiva_reconstruction import reconstruct_gingiva_presentation
from engines.reconstruction.pipeline import (
    DEFAULT_FIXTURE,
    DEFAULT_STITCH_MODE,
    PresentationMesh,
    _cervical_close_tooth,
    _round_mesh,
)
from engines.reconstruction.reconstruction_validation import (
    fidelity_gate,
    report_to_dict,
)
from engines.reconstruction.source_face import (
    SourceFaceTooth,
    extract_source_gingiva,
    reconstruct_source_faces,
)
from engines.reconstruction.template_fitting import (
    FAMILY_TRUTH,
    blend_prior_with_source,
    build_self_shape_prior,
    classify_presentation_family,
)
from engines.reconstruction.worker_client import call_worker, ensure_worker_built

CONTRACT_ID = "automatic-tooth-reconstruction-1"
METHOD_VERSION = "ux2r_automatic_tooth_reconstruction_v1"


class ReconstructionArchMethod(str, Enum):
    RAW_SOURCE_FACE = "RAW_source_face_graphcut_partition"
    A_SOURCE_CONSTRAINED = "A_source_constrained_cad_fair"
    B_TEMPLATE_GUIDED = "B_self_shape_prior_template"
    C_HYBRID = "C_hybrid_prior_plus_crown_projection"


@dataclass
class AutoReconResult:
    method: str
    method_version: str
    contract_id: str
    case_id: str
    runtime_ms: float
    meshes: list[PresentationMesh]
    tooth_reports: list[dict[str, Any]]
    cervical_reports: list[dict[str, Any]]
    gingiva_meta: dict[str, Any]
    validation_ok: bool
    findings: list[str]
    truth_state: str = "PRESENTATION_ONLY"
    clinical_segmentation_unchanged: bool = True
    source_geometry_unchanged: bool = True
    template_provenance: dict[str, Any] = field(default_factory=dict)
    source_shas: dict[str, str] = field(default_factory=dict)
    segmentation_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "meshes": [asdict(m) for m in self.meshes],
        }


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_arch(root: Path, arch: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    vertices, faces = _load_indexed_stl(root / f"{arch}.stl")
    payload = json.loads((root / f"{arch}.json").read_text(encoding="utf-8"))
    instances = np.asarray(payload["instances"], dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    return verts, tris, instances, _sha_file(root / f"{arch}.stl")


def _fair_tooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    smooth_iterations: int,
    remesh_passes: int,
    projection_blend: float,
    remesh_edge: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ensure_worker_built()
    params: dict[str, Any] = {
        "smoothIterations": int(smooth_iterations),
        "remeshPasses": int(remesh_passes),
        "sourceProjectionBlend": float(projection_blend),
    }
    if remesh_edge is not None:
        params["remeshTargetEdgeLength"] = float(remesh_edge)
    result = call_worker(
        op="tooth_cad_fair",
        vertices=vertices.tolist(),
        faces=faces.tolist(),
        params=params,
        timeout_s=180,
    )
    if not result.ok or not result.faces:
        return vertices, faces, {
            "ok": False,
            "error": result.error,
            "runtime_ms": result.runtime_ms,
        }
    return (
        np.asarray(result.vertices, dtype=np.float64),
        np.asarray(result.faces, dtype=np.int64),
        {
            "ok": True,
            "runtime_ms": result.runtime_ms,
            "boundary_edges_before": result.raw.get("boundaryEdgesBefore"),
            "boundary_edges_after": result.raw.get("boundaryEdgesAfter"),
            "geometry_classification": result.raw.get("geometryClassification"),
            "derived_triangle_count": result.raw.get("derivedTriangleCount"),
        },
    )


def _reconstruct_one_tooth(
    tooth: SourceFaceTooth,
    *,
    method: ReconstructionArchMethod,
    gingiva_v: np.ndarray,
    gingiva_f: np.ndarray,
    source_sha: str,
    seg_hash: str,
    arch_tooth_count: int,
) -> dict[str, Any]:
    src_v = np.asarray(tooth.vertices, dtype=np.float64)
    src_f = np.asarray(tooth.faces, dtype=np.int64)
    family = classify_presentation_family(src_v, src_f, arch_tooth_count=arch_tooth_count)
    cervical = reconstruct_cervical_loop(src_v, src_f)

    fair_meta: dict[str, Any] = {"ok": True, "skipped": True}
    template_meta: dict[str, Any] = {
        "external_templates_used": False,
        "prior": "none",
        "presentation_family": family.family.value,
        "family_truth": family.truth,
        "license": "n/a — self-derived prior only",
    }

    if method == ReconstructionArchMethod.RAW_SOURCE_FACE:
        out_v, out_f = src_v, src_f
    elif method == ReconstructionArchMethod.A_SOURCE_CONSTRAINED:
        out_v, out_f, fair_meta = _fair_tooth(
            src_v,
            src_f,
            smooth_iterations=10,
            remesh_passes=5,
            projection_blend=0.9,
        )
    elif method == ReconstructionArchMethod.B_TEMPLATE_GUIDED:
        prior_v, prior_f = build_self_shape_prior(src_v, src_f, smooth_iterations=48, alpha=0.4)
        blended = blend_prior_with_source(prior_v, src_v, src_f, crown_blend=0.7)
        out_v, out_f, fair_meta = _fair_tooth(
            blended,
            prior_f,
            smooth_iterations=6,
            remesh_passes=4,
            projection_blend=0.8,
        )
        template_meta["prior"] = "SELF_SHAPE_PRIOR"
        template_meta["prior_truth"] = FAMILY_TRUTH
    else:  # C hybrid
        prior_v, prior_f = build_self_shape_prior(src_v, src_f, smooth_iterations=28, alpha=0.32)
        blended = blend_prior_with_source(prior_v, src_v, src_f, crown_blend=0.88)
        out_v, out_f, fair_meta = _fair_tooth(
            blended,
            prior_f,
            smooth_iterations=8,
            remesh_passes=5,
            projection_blend=0.92,
        )
        template_meta["prior"] = "SELF_SHAPE_PRIOR+CROWN_PROJECTION"
        template_meta["prior_truth"] = FAMILY_TRUTH

    # Join to gingiva via existing stitch (presentation)
    closed = _cervical_close_tooth(
        out_v,
        out_f,
        gingiva_vertices=gingiva_v if len(gingiva_f) else None,
        gingiva_faces=gingiva_f if len(gingiva_f) else None,
        stitch_mode=DEFAULT_STITCH_MODE,
    )
    if closed.get("ok"):
        out_v = np.asarray(closed["vertices"], dtype=np.float64)
        out_f = np.asarray(closed["faces"], dtype=np.int64)

    report = fidelity_gate(
        source_vertices=src_v,
        source_faces=src_f,
        out_vertices=out_v,
        out_faces=out_f,
        tooth_ref=tooth.tooth_ref,
        method=method.value,
        method_version=METHOD_VERSION,
        source_sha=source_sha,
        segmentation_snapshot_hash=seg_hash,
        presentation_family=family.family.value,
        family_truth=family.truth,
    )
    if not report.accepted and method != ReconstructionArchMethod.RAW_SOURCE_FACE:
        # Fail closed to source-constrained fair if hybrid/template drifts too far
        out_v, out_f, fair_meta = _fair_tooth(
            src_v, src_f, smooth_iterations=8, remesh_passes=3, projection_blend=0.95
        )
        report = fidelity_gate(
            source_vertices=src_v,
            source_faces=src_f,
            out_vertices=out_v,
            out_faces=out_f,
            tooth_ref=tooth.tooth_ref,
            method=method.value + "+fallback_A",
            method_version=METHOD_VERSION,
            source_sha=source_sha,
            segmentation_snapshot_hash=seg_hash,
            presentation_family=family.family.value,
            family_truth=family.truth,
        )

    return {
        "tooth": tooth,
        "out_v": out_v,
        "out_f": out_f,
        "report": report,
        "cervical": cervical,
        "fair_meta": fair_meta,
        "closed": closed,
        "template_meta": template_meta,
        "family": family,
    }


def run_automatic_reconstruction(
    *,
    method: ReconstructionArchMethod,
    case_id: str = ARTIFACT_ID,
    fixture_root: Path | None = None,
    arches: tuple[str, ...] = ("upper", "lower"),
    max_workers: int = 2,
) -> AutoReconResult:
    root = Path(fixture_root or DEFAULT_FIXTURE)
    ensure_worker_built()
    t0 = time.perf_counter()
    presentation: list[PresentationMesh] = []
    tooth_reports: list[dict[str, Any]] = []
    cervical_reports: list[dict[str, Any]] = []
    findings: list[str] = []
    source_shas: dict[str, str] = {}
    gingiva_meta: dict[str, Any] = {}
    template_provenance = {
        "external_tooth_templates": False,
        "reason": "No lawful bundled tooth-template library; using SELF_SHAPE_PRIOR only",
        "fdi_used": False,
        "roots_fabricated": False,
    }
    seg_parts: list[str] = []

    for arch in arches:
        verts, faces, instances, stl_sha = _load_arch(root, arch)
        source_shas[arch] = stl_sha
        teeth, classified = reconstruct_source_faces(
            arch=arch,
            vertices=verts,
            faces=faces,
            vertex_instances=instances,
            include_mixed_as_nearest=True,
        )
        seg_parts.append(
            hashlib.sha256(classified.face_instance.tobytes()).hexdigest()[:16]
        )
        gingiva_v, gingiva_f, g_stats = extract_source_gingiva(
            classified, mode="non_tooth_source", min_component_triangles=80
        )
        gingiva_v, gingiva_f, polish = reconstruct_gingiva_presentation(gingiva_v, gingiva_f)
        gingiva_meta[arch] = {"extract": g_stats, "polish": polish}

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _reconstruct_one_tooth,
                    tooth,
                    method=method,
                    gingiva_v=gingiva_v,
                    gingiva_f=gingiva_f,
                    source_sha=stl_sha,
                    seg_hash=seg_parts[-1],
                    arch_tooth_count=len(teeth),
                )
                for tooth in teeth
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda item: item["tooth"].instance_id)

        for item in results:
            tooth = item["tooth"]
            out_v, out_f = item["out_v"], item["out_f"]
            report = item["report"]
            tooth_reports.append(report_to_dict(report))
            cervical_reports.append(
                {
                    "tooth_ref": tooth.tooth_ref,
                    "accepted": item["cervical"].accepted,
                    "reject_reason": item["cervical"].reject_reason,
                    "perimeter": item["cervical"].perimeter,
                    "truth": item["cervical"].truth,
                }
            )
            if not report.accepted:
                findings.append(f"{tooth.tooth_ref}: fidelity rejected ({report.reject_reason})")
            v_list, f_list = _round_mesh(out_v.tolist(), out_f.tolist())
            presentation.append(
                PresentationMesh(
                    tooth_ref=tooth.tooth_ref,
                    instance_id=tooth.instance_id,
                    arch=arch,
                    role="tooth",
                    vertices=v_list,
                    faces=f_list,
                    geometry_classification="PRESENTATION_ONLY_DERIVED_GEOMETRY",
                    derived_triangle_count=int(
                        item["fair_meta"].get("derived_triangle_count") or len(f_list)
                    ),
                    boundary_edges_before=int(
                        item["fair_meta"].get("boundary_edges_before") or -1
                    ),
                    boundary_edges_after=int(
                        item["fair_meta"].get("boundary_edges_after") or -1
                    ),
                )
            )

        if len(gingiva_f):
            gv, gf = _round_mesh(gingiva_v.tolist(), gingiva_f.tolist())
            presentation.append(
                PresentationMesh(
                    tooth_ref=f"{arch}:gingiva:observed",
                    instance_id=-1,
                    arch=arch,
                    role="gingiva",
                    vertices=gv,
                    faces=gf,
                    geometry_classification=str(
                        polish.get("geometry_classification")
                        or "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA"
                    ),
                    derived_triangle_count=0,
                    boundary_edges_before=int(polish.get("boundary_edges_before") or -1),
                    boundary_edges_after=int(polish.get("boundary_edges_after") or -1),
                )
            )

    hard = [f for f in findings if "empty" in f]
    return AutoReconResult(
        method=method.value,
        method_version=METHOD_VERSION,
        contract_id=CONTRACT_ID,
        case_id=case_id,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        meshes=presentation,
        tooth_reports=tooth_reports,
        cervical_reports=cervical_reports,
        gingiva_meta=gingiva_meta,
        validation_ok=len(hard) == 0 and len(presentation) > 0,
        findings=findings,
        template_provenance=template_provenance,
        source_shas=source_shas,
        segmentation_hash="+".join(seg_parts),
    )


def select_auto_recon_winner(
    metrics: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Prefer hybrid if fidelity OK and proxies improve; else A; reject drifting B."""
    a = metrics.get(ReconstructionArchMethod.A_SOURCE_CONSTRAINED.value, {})
    b = metrics.get(ReconstructionArchMethod.B_TEMPLATE_GUIDED.value, {})
    c = metrics.get(ReconstructionArchMethod.C_HYBRID.value, {})

    def score(m: dict[str, Any]) -> float:
        if not m.get("fidelity_pass_rate", 0) >= 0.85:
            return -1e9
        if m.get("mean_deviation", 9) > 0.28:
            return -1e8
        return (
            -40.0 * (1.0 - float(m.get("fidelity_pass_rate", 0)))
            - 8.0 * float(m.get("mean_boundary_edges", 0)) / 100.0
            - 25.0 * float(m.get("mean_deviation", 0))
            - 0.01 * float(m.get("runtime_ms", 0))
            + 5.0 * float(m.get("mean_source_coverage", 0))
        )

    scores = {
        ReconstructionArchMethod.A_SOURCE_CONSTRAINED.value: score(a),
        ReconstructionArchMethod.B_TEMPLATE_GUIDED.value: score(b),
        ReconstructionArchMethod.C_HYBRID.value: score(c),
    }
    # B rejected if fidelity worse than A materially
    if b.get("mean_deviation", 9) > a.get("mean_deviation", 9) * 1.35 + 0.05:
        scores[ReconstructionArchMethod.B_TEMPLATE_GUIDED.value] = -1e8

    best = max(scores.items(), key=lambda kv: kv[1])
    a_score = scores[ReconstructionArchMethod.A_SOURCE_CONSTRAINED.value]
    if best[1] < a_score + 2.0:
        # Require material win; otherwise keep A (or RAW if A also failed)
        if a_score > -1e7:
            return (
                ReconstructionArchMethod.A_SOURCE_CONSTRAINED.value,
                f"No material win over A (A={a_score:.2f}, best={best[0]}:{best[1]:.2f})",
            )
        return (
            ReconstructionArchMethod.RAW_SOURCE_FACE.value,
            "A/B/C fidelity failed; keep RAW source-face presentation",
        )
    return best[0], f"{best[0]} score={best[1]:.2f} (A={a_score:.2f})"


def aggregate_method_metrics(result: AutoReconResult) -> dict[str, Any]:
    reports = result.tooth_reports
    if not reports:
        return {
            "fidelity_pass_rate": 0.0,
            "mean_deviation": 9.0,
            "mean_boundary_edges": 0.0,
            "mean_source_coverage": 0.0,
            "runtime_ms": result.runtime_ms,
            "tooth_count": 0,
        }
    means = [r["mean_source_deviation"] for r in reports if r["mean_source_deviation"] is not None]
    return {
        "fidelity_pass_rate": float(np.mean([1.0 if r["accepted"] else 0.0 for r in reports])),
        "mean_deviation": float(np.mean(means)) if means else 9.0,
        "mean_boundary_edges": float(np.mean([r["boundary_edge_count"] for r in reports])),
        "mean_source_coverage": float(np.mean([r["source_vertex_coverage"] for r in reports])),
        "mean_hausdorff": float(
            np.mean([r["hausdorff_approx"] for r in reports if r["hausdorff_approx"] is not None])
        )
        if any(r["hausdorff_approx"] is not None for r in reports)
        else None,
        "runtime_ms": result.runtime_ms,
        "tooth_count": len(reports),
        "findings": len(result.findings),
    }
