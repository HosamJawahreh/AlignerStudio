"""Emit canonical segmentation presentation packages after Analyze.

Never substitutes fixture STL geometry into a live Create Case unless the
uploaded scan SHA matches the verified fixture lineage.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import struct
from typing import Any

from app.reconstruction_store import save_labeled_source_package
from domain.resource_paths import resource_path

logger = logging.getLogger(__name__)


def _build_real_arch_source_package(arch: str, result: dict[str, Any]) -> dict[str, Any] | None:
    """Build a source-mapped presentation from a persisted real TGNet/S4 result.

    This path never runs inference or relabels faces. It accepts only the exact uploaded
    binary STL triangle order, verified TGNet face artifact, and verified S4 gingiva face set.
    """
    import hashlib

    import numpy as np

    if (
        result.get("backend") != "toothgroupnet"
        or result.get("source_kind") != "uploaded_real_case"
        or result.get("segmentation_truth_state") != "requires_review"
    ):
        return None
    source_path_value = result.get("source_mesh_path")
    source_sha = str(result.get("source_mesh_sha256") or "")
    artifact = result.get("segmentation_artifact") or {}
    gingiva = result.get("gingiva_segmentation") or {}
    artifact_path = Path(str(artifact.get("path") or ""))
    if not source_path_value or not artifact_path.is_file() or not source_sha:
        return None
    source_path = Path(str(source_path_value))
    if not source_path.is_file():
        return None
    source_bytes = source_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != source_sha:
        return None
    if (
        gingiva.get("schema") != "s4_gingiva_segmentation/v1"
        or gingiva.get("source_mesh_sha256") != source_sha
        or (gingiva.get("source_face_mapping") or {}).get("status") != "verified_identity"
        or not (gingiva.get("quality") or {}).get("source_face_mapping_exact")
        or not (gingiva.get("quality") or {}).get("source_topology_preserved")
    ):
        return None
    if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != artifact.get("sha256"):
        return None
    if len(source_bytes) < 84:
        return None
    triangle_count = struct.unpack_from("<I", source_bytes, 80)[0]
    if len(source_bytes) != 84 + triangle_count * 50:
        return None
    if triangle_count != int(gingiva.get("mapped_face_count") or -1):
        return None

    with np.load(artifact_path, allow_pickle=False) as data:
        required = {"source_face_ids", "face_instance_labels", "face_semantic_labels"}
        if not required.issubset(data.files):
            return None
        source_ids = np.asarray(data["source_face_ids"], dtype=np.int64)
        face_instances = np.asarray(data["face_instance_labels"], dtype=np.int32)
        face_semantics = np.asarray(data["face_semantic_labels"], dtype=np.int32)
        if (
            source_ids.shape != (triangle_count,)
            or not np.array_equal(source_ids, np.arange(triangle_count, dtype=np.int64))
            or face_instances.shape != source_ids.shape
            or face_semantics.shape != source_ids.shape
        ):
            return None
        s4_ids = np.asarray(gingiva.get("source_face_indices") or [], dtype=np.int64)
        expected_s4 = np.flatnonzero((face_instances == 0) & (face_semantics == 0))
        if not np.array_equal(s4_ids, expected_s4):
            return None
        # Binary STL record corner order is the source face identity. Deduplicate coordinates
        # only for the indexed viewer mesh; face order is retained exactly.
        records = np.frombuffer(
            source_bytes,
            dtype=np.dtype(
                [("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("attribute", "<u2")]
            ),
            count=triangle_count,
            offset=84,
        )
        from adapters.toothinstancenet.fixture import _load_indexed_stl

        indexed_vertices, indexed_faces = _load_indexed_stl(source_path)
        vertices = np.asarray(indexed_vertices, dtype=np.float64)
        faces = np.asarray(indexed_faces, dtype=np.int64)
        if faces.shape != (triangle_count, 3) or not np.array_equal(
            vertices[faces].astype(np.float32), records["corners"]
        ):
            return None

        # Vertex colors are only a view of frozen per-face labels. Any vertex incident to
        # conflicting face labels remains uncertain; no majority relabeling is performed.
        per_vertex: list[set[int]] = [set() for _ in range(len(vertices))]
        for face_id, tri in enumerate(faces):
            for vertex_id in tri:
                per_vertex[int(vertex_id)].add(int(face_instances[face_id]))
        vertex_labels = np.full(len(vertices), -2, dtype=np.int32)
        for vertex_id, values in enumerate(per_vertex):
            if len(values) == 1:
                label = next(iter(values))
                vertex_labels[vertex_id] = -1 if label == 0 else label if label > 0 else -2

        face_labels = np.where(
            face_instances == 0,
            -1,
            np.where(face_instances > 0, face_instances, -2),
        ).astype(np.int32)
        source_face_indices = np.arange(triangle_count, dtype=np.int64)
        return {
            "arch": arch,
            "vertices": vertices.tolist(),
            "faces": faces.tolist(),
            "vertexLabels": vertex_labels.tolist(),
            "faceLabels": face_labels.tolist(),
            "sourceFaceIndices": source_face_indices.tolist(),
            "observedGingivaFaceIndices": s4_ids.tolist(),
            "sourceSha": source_sha,
            "truthState": "SEGMENTED",
            "geometryDelta": 0,
            "clinicalLabelsUnchanged": True,
            "segmentationArtifactSha256": artifact.get("sha256"),
            "gingivaArtifactSha256": (gingiva.get("labels_artifact") or {}).get("sha256"),
            "presentationBoundary": "flat",
            "fabricatedAnatomy": False,
            "sourceFaceMapping": "verified_binary_stl_triangle_record_order",
            "uncertainFaceCount": int(np.count_nonzero(face_instances < 0)),
        }


def build_package_from_real_runs(
    case_id: str,
    upper_result: dict[str, Any],
    lower_result: dict[str, Any],
) -> dict[str, Any] | None:
    """Create a source-bound Screen 2 view from existing persisted real inference results."""
    upper = _build_real_arch_source_package("upper", upper_result)
    lower = _build_real_arch_source_package("lower", lower_result)
    if upper is None or lower is None:
        return None
    return {
        "case_id": case_id,
        "phase": "SEGMENTED",
        "reconstruction_run_id": "tgnet_s4_source_face_presentation_v1",
        "algorithm": "immutable_real_tgnet_face_labels",
        "algorithm_version": "1.0.0",
        "truth_state": "SEGMENTED",
        "segmentation_surface_mode": "ORIGINAL_SOURCE_LABELED",
        "labeled_source": [upper, lower],
        "teeth": [],
        "gingiva": [],
        "validation_ok": True,
        "clinical_segmentation_unchanged": True,
        "arches": ["upper", "lower"],
        "provenance": {
            "observed_gingiva": "S4 source-face partition",
            "designed_gingiva": "not_generated",
            "generated_scan_base": "not_generated",
            "all_predictions_require_review": True,
        },
    }


def _fixture_dir() -> Path | None:
    env_key = "ALIGNERSTUDIO_TOOTHINSTANCENET_VALIDATED_FIXTURE_DIR"
    configured = str(os.environ.get(env_key) or "").strip()
    if configured:
        path = Path(configured)
        if path.is_dir():
            return path
    fallback = resource_path("fixtures", "official_real_case_stage2_verified_v1")
    return fallback if fallback.is_dir() else None


def _fixture_arch_sha(fixture_dir: Path, arch: str) -> str | None:
    from engines.reconstruction.case_source import sha256_file

    for name in (f"{arch}.stl", f"{arch}_source.stl", f"source_{arch}.stl"):
        path = fixture_dir / name
        if path.is_file():
            return sha256_file(path)
    # Nested common layouts used by verified demos.
    nested = fixture_dir / arch / f"{arch}.stl"
    if nested.is_file():
        return sha256_file(nested)
    return None


def _upload_sha(payload: dict[str, Any] | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    for key in ("source_mesh_sha256", "source_sha256", "sha256", "sourceSha"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    mesh = payload.get("mesh")
    if isinstance(mesh, dict):
        for key in ("sha256", "source_sha256"):
            value = mesh.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def case_matches_fixture_lineage(
    *,
    fixture_dir: Path,
    upper_payload: dict[str, Any] | None,
    lower_payload: dict[str, Any] | None,
) -> bool:
    """True only when both arches explicitly match verified fixture member SHAs."""
    if bool(upper_payload and upper_payload.get("fixture")) and bool(
        lower_payload and lower_payload.get("fixture")
    ):
        return True
    upper_sha = _upload_sha(upper_payload)
    lower_sha = _upload_sha(lower_payload)
    fixture_upper = _fixture_arch_sha(fixture_dir, "upper")
    fixture_lower = _fixture_arch_sha(fixture_dir, "lower")
    if not (upper_sha and lower_sha and fixture_upper and fixture_lower):
        return False
    return upper_sha == fixture_upper and lower_sha == fixture_lower


def emit_segmentation_presentation_for_case(
    case_id: str,
    *,
    upper_payload: dict[str, Any] | None = None,
    lower_payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build and persist latest.original_source_labeled.json when lineage matches.

    For TEST_FIXTURE / verified lineage: load artifact-member source + labels.
    For real cases without matching SHA: skip honestly (do not substitute fixture STL).
    """
    from engines.segmentation.segmentation_presentation_pipeline import (
        build_package_from_fixture_dir,
    )

    upper_ok = bool(upper_payload) and str(upper_payload.get("state") or "") in {
        "identification_incomplete",
        "planning_ready",
        "segmentation_ready",
    }
    lower_ok = bool(lower_payload) and str(lower_payload.get("state") or "") in {
        "identification_incomplete",
        "planning_ready",
        "segmentation_ready",
    }
    if upper_payload is not None:
        upper_ok = upper_ok or bool(upper_payload.get("fixture")) or int(
            upper_payload.get("tooth_instance_count") or 0
        ) >= 14
    if lower_payload is not None:
        lower_ok = lower_ok or bool(lower_payload.get("fixture")) or int(
            lower_payload.get("tooth_instance_count") or 0
        ) >= 14
    if not (upper_ok and lower_ok):
        logger.info(
            "SEGMENTATION_PRESENTATION_SKIP case_id=%s reason=arches_not_ready",
            case_id,
        )
        return None

    # Genuine uploaded TGNet runs use their persisted exact source-face/S4 artifacts.
    # This does not rerun inference and does not change frozen semantic or instance labels.
    real_package = build_package_from_real_runs(case_id, upper_payload or {}, lower_payload or {})
    if real_package is not None:
        path = save_labeled_source_package(case_id, real_package)
        logger.info(
            "SEGMENTATION_PRESENTATION_EMITTED case_id=%s path=%s arches=upper,lower mode=real_source_faces",
            case_id,
            path,
        )
        return real_package

    fixture = _fixture_dir()
    if fixture is None:
        logger.warning(
            "SEGMENTATION_PRESENTATION_SKIP case_id=%s reason=no_verified_source_or_fixture",
            case_id,
        )
        return None

    if not case_matches_fixture_lineage(
        fixture_dir=fixture,
        upper_payload=upper_payload,
        lower_payload=lower_payload,
    ):
        logger.info(
            "SEGMENTATION_PRESENTATION_SKIP case_id=%s reason=fixture_lineage_mismatch",
            case_id,
        )
        return None

    try:
        package = build_package_from_fixture_dir(case_id=case_id, fixture_dir=fixture)
        path = save_labeled_source_package(case_id, package)
        logger.info(
            "SEGMENTATION_PRESENTATION_EMITTED case_id=%s path=%s arches=%s",
            case_id,
            path,
            package.get("arches"),
        )
        return package
    except Exception as error:  # noqa: BLE001 — presentation must not crash Analyze
        logger.warning(
            "SEGMENTATION_PRESENTATION_FAILED case_id=%s error=%s",
            case_id,
            error,
        )
        return None
