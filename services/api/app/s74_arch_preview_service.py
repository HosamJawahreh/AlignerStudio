"""Screen 2 geometry-engine preview service; never changes case records or source geometry."""

from __future__ import annotations

import gzip
import hashlib
import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from adapters.toothinstancenet.fixture import _load_indexed_stl
from engines.reconstruction.gingiva_design import GingivaDesignError, extract_cervical_margin
from engines.reconstruction.s7_4_arch_reconstruction import (
    ArchAssemblyValidator,
    ArchGingivaBuilder,
    PrintableModelExporter,
    PrintableStudyBaseBuilder,
    StudyBaseParams,
)
from engines.reconstruction.tooth_constrained_gingiva import (
    _recover_cervical_cycles,
    extract_source_bound_tooth_meshes,
)

from app import segmentation_runs
from app.store import case_store
from domain.resource_paths import resource_path

ROOT = resource_path("research", "s7_5_geometry_integration_20261209T163734Z")


class S74PreviewError(ValueError):
    """The current case does not support a verified S7.4 preview."""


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


def _make_arch(case_id: str, arch: str, base_params: dict[str, Any] | None) -> dict[str, Any]:
    case = case_store.get(case_id)
    if case is None:
        raise S74PreviewError("case not found")
    asset = next((item for item in case.meshes if item.arch == arch), None)
    if asset is None or not Path(asset.file_path).is_file():
        raise S74PreviewError(f"the exact {arch} source scan is unavailable")
    source_path = Path(asset.file_path)
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    run = segmentation_runs.load_run(case_id, arch, source_sha)
    result = run.get("result") if run.get("state") == "ready" else None
    if not isinstance(result, dict) or result.get("backend") != "toothgroupnet":
        raise S74PreviewError("a current completed TGNet segmentation is required")
    if result.get("source_mesh_sha256") != source_sha:
        raise S74PreviewError("segmentation is not bound to the exact current source scan")
    artifact = result.get("segmentation_artifact") or {}
    labels_path = Path(str(artifact.get("path") or ""))
    if (
        not labels_path.is_file()
        or hashlib.sha256(labels_path.read_bytes()).hexdigest() != artifact.get("sha256")
        or artifact.get("source_mesh_sha256") != source_sha
    ):
        raise S74PreviewError("frozen label artifact is missing or has a hash mismatch")
    vertices, faces = _load_indexed_stl(source_path)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    with np.load(labels_path, allow_pickle=False) as labels:
        required = {"source_face_ids", "face_instance_labels", "face_semantic_labels"}
        if not required.issubset(labels.files):
            raise S74PreviewError("TGNet artifact lacks exact source-face identity arrays")
        source_face_ids = np.asarray(labels["source_face_ids"], dtype=np.int64)
        instances = np.asarray(labels["face_instance_labels"], dtype=np.int32)
        semantic = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
    if (
        not np.array_equal(source_face_ids, np.arange(len(faces), dtype=np.int64))
        or instances.shape != (len(faces),)
        or semantic.shape != (len(faces),)
    ):
        raise S74PreviewError("TGNet labels do not map exactly to source face order")

    start = datetime.now(UTC)
    started_at = time.perf_counter()
    gingiva = ArchGingivaBuilder().build(
        vertices,
        faces,
        semantic,
        instances,
        arch=arch,
        source_sha256=source_sha,
    )
    teeth, _ = extract_source_bound_tooth_meshes(vertices, faces, semantic, instances, arch=arch)
    root_axes = []
    for tooth in teeth:
        try:
            loop = extract_cervical_margin(tooth["vertices"], tooth["faces"])
        except GingivaDesignError as error:
            loops = _recover_cervical_cycles(tooth["vertices"], tooth["faces"])
            if not loops:
                raise S74PreviewError(f"{tooth['tooth_ref']} has no safe root direction") from error
            loop = max(loops, key=len)
        axis = tooth["vertices"].mean(axis=0) - tooth["vertices"][loop].mean(axis=0)
        if np.linalg.norm(axis) <= 1e-8:
            raise S74PreviewError(f"{tooth['tooth_ref']} has an unstable local axis")
        root_axes.append(axis / np.linalg.norm(axis))
    floor_normal = -np.mean(root_axes, axis=0)
    if np.linalg.norm(floor_normal) <= 1e-8:
        raise S74PreviewError("teeth do not define a stable arch base direction")
    floor_normal /= np.linalg.norm(floor_normal)
    gum_faces = np.flatnonzero((semantic == 0) & (instances == 0))
    support_ids = np.unique(faces[gum_faces])
    base = PrintableStudyBaseBuilder().build(
        vertices[support_ids],
        arch=arch,
        case_id=case_id,
        source_sha256=source_sha,
        floor_origin=vertices[support_ids].mean(axis=0),
        floor_normal=floor_normal,
        params=StudyBaseParams(**(base_params or {})),
    )
    assembly = ArchAssemblyValidator().validate(
        source_vertices=vertices,
        source_faces=faces,
        gingiva=gingiva,
        base=base,
        tooth_meshes=teeth,
    )
    export = PrintableModelExporter().export_stl(base["vertices"], base["faces"])
    runtime_seconds = time.perf_counter() - started_at
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    stamp = start.strftime("run_%Y%m%dT%H%M%S_%fZ")
    folder = ROOT / "preview_runs" / stamp / case_id
    folder.mkdir(parents=True, exist_ok=False)
    base_stl = folder / f"{arch}.study-base.stl"
    base_stl.write_bytes(export["bytes"])
    payload = {
        "schema": "s7_5_screen2_reconstruction_preview/v1",
        "case_id": case_id,
        "arch": arch,
        "source_sha256": source_sha,
        "labels_sha256": artifact["sha256"],
        "source_face_mapping": "verified_identity",
        "requires_review": True,
        "production_eligible": False,
        "gingiva": gingiva,
        "base": base,
        "assembly": assembly,
        "base_export": {key: value for key, value in export.items() if key != "bytes"},
        "base_stl_path": str(base_stl),
        "created_at": start.isoformat(),
        "execution": {
            "runtime_seconds": runtime_seconds,
            "process_peak_rss_bytes": peak_rss_bytes,
            "cpu": "CPU MeshLib/libigl/OpenVDB path",
        },
    }
    artifact_path = folder / f"{arch}.s7-5-preview.json.gz"
    with gzip.open(artifact_path, "xb") as output:
        output.write(json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode())
    response = {
        "schema": payload["schema"],
        "case_id": case_id,
        "arch": arch,
        "source_sha256": source_sha,
        "labels_sha256": artifact["sha256"],
        "requires_review": True,
        "production_eligible": False,
        "gingiva": {
            "schema": "gingiva_design_proposal/v2",
            "arch": arch,
            "source_sha256": source_sha,
            "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
            "clinical_geometry": False,
            "requires_review": True,
            "acceptance_state": gingiva["acceptance_state"],
            "vertices": gingiva["vertices"],
            "faces": gingiva["faces"],
            "face_provenance": gingiva["face_provenance"],
            "collar_count": gingiva["collar_count"],
            "papilla_count": gingiva["papilla_count"],
            "quality": gingiva["quality"],
            "geometry_gates": gingiva["geometry_gates"],
            "artifact_path": str(artifact_path),
            "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        },
        "base": {
            "schema": "s7_4_study_base/v1",
            "vertices": base["vertices"],
            "faces": base["faces"],
            "integrity": base["integrity"],
            "measured_depth_mm": base["measured_depth_mm"],
            "perimeter_length_mm": base["perimeter_length_mm"],
            "floor_flatness_p95_mm": base["floor_flatness_p95_mm"],
            "minimum_wall_thickness_mm": base["minimum_wall_thickness_mm"],
            "self_collision_pair_count": base["self_collision_pair_count"],
            "acceptance_state": base["acceptance_state"],
            "stl_path": str(base_stl),
            "roundtrip_valid": export["roundtrip_valid"],
        },
        "assembly": assembly,
        "artifact_path": str(artifact_path),
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "execution": payload["execution"],
    }
    return _jsonable(response)


def build_s74_screen2_preview(case_id: str, arch: str, parameters: dict[str, Any] | None = None):
    if arch not in {"upper", "lower"}:
        raise S74PreviewError("arch must be upper or lower")
    return _make_arch(case_id, arch, parameters)


# The legacy function name is retained for old clients; Screen 2 now routes its
# reconstruction-engine control through the versioned S7.5 evidence location above.
build_screen2_reconstruction_preview = build_s74_screen2_preview
