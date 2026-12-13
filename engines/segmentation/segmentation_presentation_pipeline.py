"""Canonical production segmentation presentation pipeline (UX-2R).

Builds ORIGINAL_SOURCE_LABELED (clinical) + PRESENTATION_DENTAL_MODEL overlays
for every case that has source-backed instance labels. Demo and Create Case
must use this same path — no viewer shortcut.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from engines.segmentation.original_source_labeled import (
    SURFACE_MODE,
    LabelTransferMethod,
    build_original_source_labeled,
)
from engines.segmentation.presentation_cervical_labels import (
    build_presentation_cervical_labels,
)
from engines.segmentation.presentation_dental_model import (
    PresentationDentalMethod,
    build_presentation_dental_model,
    model_to_arch_overlay,
    model_to_dict,
)
from engines.segmentation.segmentation_boundary_curve import (
    BoundaryCurveMethod,
    build_segmentation_boundary_curves,
    package_to_presentation_dict,
)

PIPELINE_VERSION = "ux2r_segmentation_presentation_pipeline_v1"
PROMOTED_METHOD = PresentationDentalMethod.E_HYBRID


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source_arch_from_fixture(
    fixture_dir: Path, arch: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load artifact-member STL + instance labels (fixture / verified lineage)."""
    from adapters.toothinstancenet.fixture import _load_indexed_stl

    stl = fixture_dir / f"{arch}.stl"
    js = fixture_dir / f"{arch}.json"
    verts, faces = _load_indexed_stl(stl)
    instances = np.asarray(json.loads(js.read_text(encoding="utf-8"))["instances"], dtype=np.int64)
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        instances,
        _sha_file(stl),
    )


def load_source_arch_from_paths(
    *,
    mesh_path: Path,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    from adapters.toothinstancenet.fixture import _load_indexed_stl

    verts, faces = _load_indexed_stl(mesh_path)
    labs = np.asarray(labels, dtype=np.int64)
    if len(labs) != len(verts):
        raise ValueError(
            f"Label count {len(labs)} does not match vertex count {len(verts)} for {mesh_path}"
        )
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        labs,
        _sha_file(mesh_path),
    )


def build_arch_presentation(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    source_sha: str,
    prepared_sha: str | None = None,
    method: PresentationDentalMethod = PROMOTED_METHOD,
) -> dict[str, Any]:
    """Build one arch entry: clinical arrays + presentation overlays."""
    t0 = time.perf_counter()
    clinical = build_original_source_labeled(
        arch=arch,
        vertices=vertices,
        faces=faces,
        vertex_instances=vertex_instances,
        source_sha=source_sha,
        prepared_sha=prepared_sha or source_sha,
        transfer=LabelTransferMethod.INCIDENT_MAJORITY,
    )
    # Clinical truth for coloring identity / picking: refined labels on source.
    clinical_labels = clinical.vertex_labels_refined
    assert clinical.geometry_delta == 0.0

    presentation = build_presentation_dental_model(
        arch=arch,
        vertices=clinical.vertices,
        faces=clinical.faces,
        vertex_labels=clinical_labels,
        source_sha=source_sha,
        method=method,
    )
    curves = build_segmentation_boundary_curves(
        arch=arch,
        vertices=clinical.vertices,
        faces=clinical.faces,
        vertex_labels=clinical_labels,
        source_sha=source_sha,
        method=BoundaryCurveMethod.REPROJECTED,
        keep_faces=presentation.keep_faces,
    )
    curve_dict = package_to_presentation_dict(curves)
    cervical = build_presentation_cervical_labels(
        vertices=clinical.vertices,
        faces=clinical.faces,
        clinical_labels=clinical_labels,
        chains=list(curve_dict.get("chains") or []),
        keep_faces=presentation.keep_faces,
    )
    overlay = model_to_arch_overlay(presentation)
    entry: dict[str, Any] = {
        "arch": arch,
        "vertices": clinical.vertices.astype(float).tolist(),
        "faces": clinical.faces.astype(int).tolist(),
        "vertexLabels": clinical_labels.astype(int).tolist(),
        "sourceSha": source_sha,
        "truthState": "SEGMENTED",
        "geometryDelta": 0,
        "clinicalLabelsUnchanged": True,
        "visibleFaceMask": overlay["visibleFaceMask"],
        "presentationVertices": overlay["presentationVertices"],
        "boundaryField": overlay["boundaryField"],
        "presentationBoundary": "boundary_field",
        "geometryClass": overlay["geometryClass"],
        "presentationTruthState": overlay["presentationTruthState"],
        "presentationMethod": overlay["presentationMethod"],
        "presentationVersion": overlay["presentationVersion"],
        "presentationModelHash": overlay["presentationModelHash"],
        "presentationGeometryDelta": overlay["presentationGeometryDelta"],
        "cervicalBoundaryCurves": curve_dict,
        "fabricatedAnatomy": False,
    }
    if cervical is not None and not cervical.rejected:
        entry["presentationVertexLabels"] = cervical.presentation_vertex_labels.astype(int).tolist()
        entry["presentationCervicalLabels"] = {
            "version": cervical.version,
            "relabeledCount": cervical.relabeled_count,
            "relabelFraction": cervical.relabel_fraction,
            "clinicalLabelHash": cervical.clinical_label_hash,
            "presentationLabelHash": cervical.presentation_label_hash,
            "rejected": False,
        }
    else:
        entry["presentationCervicalLabels"] = {
            "version": "ux2r_presentation_cervical_labels_v1",
            "rejected": True,
            "rejectReason": None if cervical is None else cervical.reject_reason,
        }
    entry["_timing_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    entry["_presentation_model"] = model_to_dict(presentation)
    return entry


def build_segmentation_presentation_package(
    case_id: str,
    arches: list[dict[str, Any]],
    *,
    method: PresentationDentalMethod = PROMOTED_METHOD,
    algorithm: str = "canonical_segmentation_presentation",
) -> dict[str, Any]:
    """Build full latest.original_source_labeled.json payload for a case."""
    labeled: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    for arch_in in arches:
        entry = build_arch_presentation(
            arch=str(arch_in["arch"]),
            vertices=np.asarray(arch_in["vertices"], dtype=np.float64),
            faces=np.asarray(arch_in["faces"], dtype=np.int64),
            vertex_instances=np.asarray(arch_in["vertex_instances"], dtype=np.int64),
            source_sha=str(arch_in["source_sha"]),
            prepared_sha=arch_in.get("prepared_sha"),
            method=method,
        )
        models.append(entry.pop("_presentation_model"))
        entry.pop("_timing_ms", None)
        labeled.append(entry)

    return {
        "case_id": case_id,
        "phase": "SEGMENTED",
        "reconstruction_run_id": f"{PIPELINE_VERSION}-{method.value}",
        "algorithm": algorithm,
        "algorithm_version": PIPELINE_VERSION,
        "truth_state": "SEGMENTED",
        "segmentation_surface_mode": SURFACE_MODE,
        "labeled_source": labeled,
        "teeth": [],
        "gingiva": [],
        "validation_ok": True,
        "clinical_segmentation_unchanged": True,
        "arches": [a["arch"] for a in labeled],
        "presentation_dental_model": {
            "version": "ux2r_presentation_dental_model_v1",
            "truth_state": "PRESENTATION_ONLY",
            "geometry_class": "PRESENTATION_DENTAL_MODEL",
            "promoted_method": method.value,
            "clinical_segmentation_unchanged": True,
            "arches": models,
        },
        "pipeline": {
            "version": PIPELINE_VERSION,
            "canonical": True,
            "demo_shortcut": False,
        },
    }


def build_package_from_fixture_dir(
    *,
    case_id: str,
    fixture_dir: Path,
    method: PresentationDentalMethod = PROMOTED_METHOD,
) -> dict[str, Any]:
    arches = []
    for arch in ("upper", "lower"):
        v, f, lab, sha = load_source_arch_from_fixture(fixture_dir, arch)
        arches.append(
            {
                "arch": arch,
                "vertices": v,
                "faces": f,
                "vertex_instances": lab,
                "source_sha": sha,
                "prepared_sha": sha,
            }
        )
    return build_segmentation_presentation_package(
        case_id=case_id, arches=arches, method=method
    )
