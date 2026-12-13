"""Verified case-bound Screen 2 gingiva design preview service."""

from __future__ import annotations

import gzip
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from adapters.toothinstancenet.fixture import _load_indexed_stl
from engines.reconstruction.gingiva_design import GingivaDesignError
from engines.reconstruction.scan_base_design import (
    ScanBaseDesignError,
    ScanBaseDesignParams,
    generate_scan_base,
)
from engines.reconstruction.tooth_constrained_gingiva import (
    ToothConstrainedGingivaParams,
    extract_source_bound_tooth_meshes,
    generate_tooth_constrained_gingiva,
)

from app import cervical_presentation, segmentation_runs
from app.store import case_store
from domain.resource_paths import resource_path

S7_3_RESEARCH_ROOT = resource_path("research", "s7_3_premium_geometry_20261209")


class GingivaDesignServiceError(ValueError):
    """A source-bound preview input was missing, stale or invalid."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def build_case_gingiva_design(
    case_id: str,
    arch: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a separate proposal from frozen TGNet labels and cervical tooth meshes."""
    case = case_store.get(case_id)
    if case is None:
        raise GingivaDesignServiceError("case not found")
    asset = next((item for item in case.meshes if item.arch == arch), None)
    if asset is None or not Path(asset.file_path).is_file():
        raise GingivaDesignServiceError(f"the exact {arch} source scan is unavailable")
    source_path = Path(asset.file_path)
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    run = segmentation_runs.load_run(case_id, arch, source_sha)
    result = run.get("result") if run.get("state") == "ready" else None
    if not isinstance(result, dict) or result.get("backend") != "toothgroupnet":
        raise GingivaDesignServiceError("a current, completed TGNet run is required")
    if result.get("source_mesh_sha256") != source_sha:
        raise GingivaDesignServiceError("TGNet labels are not bound to this source scan")
    artifact = result.get("segmentation_artifact") or {}
    artifact_path = Path(str(artifact.get("path") or ""))
    if (
        not artifact_path.is_file()
        or hashlib.sha256(artifact_path.read_bytes()).hexdigest() != artifact.get("sha256")
        or artifact.get("source_mesh_sha256") != source_sha
    ):
        raise GingivaDesignServiceError("TGNet label artifact is missing or has a hash mismatch")
    vertices, faces = _load_indexed_stl(source_path)
    source_vertices = np.asarray(vertices, dtype=np.float64)
    source_faces = np.asarray(faces, dtype=np.int64)
    with np.load(artifact_path, allow_pickle=False) as labels:
        required = {"source_face_ids", "face_instance_labels", "face_semantic_labels"}
        if not required.issubset(labels.files):
            raise GingivaDesignServiceError("TGNet artifact lacks exact source-face mapping arrays")
        source_face_ids = np.asarray(labels["source_face_ids"], dtype=np.int64)
        instances = np.asarray(labels["face_instance_labels"], dtype=np.int32)
        semantics = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
    expected_face_ids = np.arange(len(source_faces), dtype=np.int64)
    if (
        len(source_faces) != int(result.get("source_face_count", len(source_faces)))
        or not np.array_equal(source_face_ids, expected_face_ids)
        or instances.shape != expected_face_ids.shape
        or semantics.shape != expected_face_ids.shape
    ):
        raise GingivaDesignServiceError("source face identity is not an exact identity mapping")
    observed_face_ids = np.flatnonzero((instances == 0) & (semantics == 0)).astype(np.int64)
    try:
        teeth, tooth_mesh_mapping = extract_source_bound_tooth_meshes(
            source_vertices,
            source_faces,
            semantics,
            instances,
            arch=arch,
        )
        proposal = generate_tooth_constrained_gingiva(
            source_vertices,
            source_faces,
            semantics,
            instances,
            teeth,
            arch=arch,
            source_sha256=source_sha,
            params=ToothConstrainedGingivaParams(**(parameters or {})),
        )
    except (TypeError, GingivaDesignError) as error:
        raise GingivaDesignServiceError(str(error)) from error
    proposal.pop("source_face_ids", None)
    proposal["source_face_count"] = int(len(source_faces))
    proposal["observed_source_face_count"] = int(len(observed_face_ids))
    proposal["tooth_mesh_mapping"] = tooth_mesh_mapping
    proposal["segmentation_artifact_sha256"] = str(artifact["sha256"])
    proposal["mapping_status"] = "verified_original_stl_triangle_record_order"
    proposal["run_created_at"] = datetime.now(UTC).isoformat()
    payload = _jsonable(proposal)
    run_id = datetime.now(UTC).strftime("run_%Y%m%dT%H%M%S_%fZ")
    evidence_dir = S7_3_RESEARCH_ROOT / "gingiva_design_runs" / run_id / case_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    artifact_file = evidence_dir / f"{arch}.gingiva-design.json.gz"
    with gzip.open(artifact_file, "xb") as output:
        output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    payload["artifact_path"] = str(artifact_file)
    payload["artifact_sha256"] = hashlib.sha256(artifact_file.read_bytes()).hexdigest()
    # Keep the complete per-face lineage in the compressed artifact.  The Screen 2 renderer
    # only needs a compact class tag per face; sending every source vertex list, local frame,
    # and collision example alongside the geometry made real-arch responses unnecessarily
    # large and caused the preview request to stall in the browser.
    viewer_payload = payload.copy()
    viewer_payload["face_provenance"] = [
        {
            "kind": item.get("kind", "designed_collar"),
            "source_face_id": int(item.get("source_face_id", -1)),
            "synthetic": False,
        }
        for item in payload["face_provenance"]
    ]
    for key in (
        "source_vertex_ids",
        "face_source_ids",
        "boundary_vertex_ids",
        "boundary_invalid_vertex_ids",
        "cervical_boundary_distance_matrix_mm",
        "self_intersection_examples",
        "tooth_intersection_examples",
        "tooth_adjacency",
        "ambiguous_tooth_adjacency",
        "shared_source_face_lineage",
        "tooth_mesh_mapping",
    ):
        viewer_payload.pop(key, None)
    return viewer_payload


def build_case_scan_base_preview(
    case_id: str,
    arch: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an isolated standalone support-base component; source scan stays untouched."""
    case = case_store.get(case_id)
    if case is None:
        raise GingivaDesignServiceError("case not found")
    asset = next((item for item in case.meshes if item.arch == arch), None)
    if asset is None or not Path(asset.file_path).is_file():
        raise GingivaDesignServiceError(f"the exact {arch} source scan is unavailable")
    source_path = Path(asset.file_path)
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    vertices, faces = _load_indexed_stl(source_path)
    protected_components: list[dict[str, Any]] | None = None
    protected_component_artifacts: dict[str, str] = {}
    params_payload = parameters or {}
    if bool(params_payload.get("integrate_with_scan")):
        run = segmentation_runs.load_run(case_id, arch, source_sha)
        run_result = run.get("result") if run.get("state") == "ready" else None
        if (
            not isinstance(run_result, dict)
            or run_result.get("backend") != "toothgroupnet"
            or run_result.get("source_mesh_sha256") != source_sha
        ):
            raise GingivaDesignServiceError(
                "scan-integrated preview requires current source-bound TGNet labels"
            )
        label_artifact = run_result.get("segmentation_artifact") or {}
        label_path = Path(str(label_artifact.get("path") or ""))
        if (
            not label_path.is_file()
            or hashlib.sha256(label_path.read_bytes()).hexdigest() != label_artifact.get("sha256")
            or label_artifact.get("source_mesh_sha256") != source_sha
        ):
            raise GingivaDesignServiceError(
                "scan-integrated preview labels are missing or have a hash mismatch"
            )
        with np.load(label_path, allow_pickle=False) as labels:
            required = {"source_face_ids", "face_instance_labels", "face_semantic_labels"}
            if not required.issubset(labels.files):
                raise GingivaDesignServiceError(
                    "scan-integrated preview labels lack source-face identity arrays"
                )
            source_face_ids = np.asarray(labels["source_face_ids"], dtype=np.int64)
            instances = np.asarray(labels["face_instance_labels"], dtype=np.int32)
            semantics = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
        source_faces = np.asarray(faces, dtype=np.int64)
        expected_ids = np.arange(len(source_faces), dtype=np.int64)
        if (
            not np.array_equal(source_face_ids, expected_ids)
            or instances.shape != expected_ids.shape
            or semantics.shape != expected_ids.shape
        ):
            raise GingivaDesignServiceError(
                "scan-integrated preview requires exact original source-face mapping"
            )
        protected_components = []
        tooth_package = cervical_presentation.load_presentation(case_id, arch, source_path)
        tooth_source_sha = ((tooth_package or {}).get("provenance") or {}).get("source_sha256")
        if tooth_source_sha != source_sha or not tooth_package.get("teeth"):
            raise GingivaDesignServiceError(
                "source-bound tooth meshes are unavailable for base-clearance checks"
            )
        for tooth in tooth_package["teeth"]:
            protected_components.append(
                {
                    "kind": "tooth",
                    "component_ref": str(tooth["tooth_ref"]),
                    "vertices": tooth["vertices"],
                    "faces": tooth["faces"],
                }
            )
        observed_ids = np.flatnonzero((instances == 0) & (semantics == 0)).astype(np.int64)
        observed_faces = source_faces[observed_ids]
        observed_vertices = np.unique(observed_faces)
        local_vertex_ids = np.full(len(vertices), -1, dtype=np.int64)
        local_vertex_ids[observed_vertices] = np.arange(len(observed_vertices), dtype=np.int64)
        protected_components.append(
            {
                "kind": "observed_gingiva",
                "component_ref": "tgnet:observed-gingiva",
                "vertices": np.asarray(vertices, dtype=np.float64)[observed_vertices],
                "faces": local_vertex_ids[observed_faces],
            }
        )
        protected_component_artifacts = {
            "segmentation_artifact_sha256": str(label_artifact["sha256"]),
            "cervical_package_sha256": hashlib.sha256(
                json.dumps(tooth_package, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "observed_source_face_count": int(len(observed_ids)),
        }
    try:
        proposal = generate_scan_base(
            vertices,
            faces,
            arch=arch,
            case_id=case_id,
            source_sha256=source_sha,
            params=ScanBaseDesignParams(**params_payload),
            protected_components=protected_components,
        )
    except (TypeError, ScanBaseDesignError, RuntimeError) as error:
        raise GingivaDesignServiceError(str(error)) from error
    payload = _jsonable(proposal)
    payload["protected_component_artifacts"] = protected_component_artifacts
    run_id = datetime.now(UTC).strftime("run_%Y%m%dT%H%M%S_%fZ")
    evidence_dir = S7_3_RESEARCH_ROOT / "base_design_runs" / run_id / case_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    artifact_file = evidence_dir / f"{arch}.scan-base-design.json.gz"
    with gzip.open(artifact_file, "xb") as output:
        output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    payload["artifact_path"] = str(artifact_file)
    payload["artifact_sha256"] = hashlib.sha256(artifact_file.read_bytes()).hexdigest()
    return payload
