"""Server-side seal for the FV-04.4 external A100 evidence ZIP.

The outer ZIP digest is checked before the evidence JSON is parsed. This module
does not execute ToothInstanceNet, does not rewrite the FV-03.2 bundle, and does
not treat a client server_seal as authority.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import zipfile
from typing import Any

import numpy as np

from adapters.toothinstancenet.contract import ToothInstanceNetConfig
from domain.tooth.segmentation_review import SEMANTIC_IDENTITY_NOT_ESTABLISHED
from engines.segmentation.fv03_1_runtime import (
    PINNED_CHECKPOINT_FILENAME,
    PINNED_CHECKPOINT_SHA256,
)
from engines.segmentation.fv03_2_a100_import import (
    UNCLUSTERED_INSTANCE_ID,
    _instance_groups,
    _point_geometry_reasons,
    _RawOutputUnpickler,
    read_raw_instance_outputs,
)
from engines.segmentation.fv03_2_evidence import (
    PREDICTION_PREPROCESSING_PIPELINE,
    confidence_summary,
    model_class_summary,
    sha256_canonical,
)
from engines.validation.geometric_engine import validate_mesh_geometry

FV044_EVIDENCE_SCHEMA = "fv04.4-real-a100-evidence-1"
FV044_EVIDENCE_VERSION = "fv04.4-external-evidence-1"
FV044_EVIDENCE_NAME = "fv044_real_a100_evidence.json"
FV044_RAW_OUTPUT_NAME = "raw_instance_outputs.pt"
FV044_BUNDLE_FILES = (FV044_EVIDENCE_NAME, FV044_RAW_OUTPUT_NAME)
FV044_BUNDLE_SHA256 = "a0acd54741cb28fd46650485e9f5ba8dff7519f773ef0eaa0f9772d649bd808c"
FV044_PREPARED_SHA256 = "96e23a65e6a0eaa5550704be628dd3d27c6c5813213f6ea6b48b386d5178bd1e"
FV044_RAW_OUTPUT_SHA256 = "d72253ef53efb8c9a49c481c8fcec3f275f761ae36be84fec94ce10d7bf3db2a"
FV044_CASE_ID = "b48f1546-58db-4b7b-b74d-6e9ecba29ade"
FV044_ARCH = "upper"
FV044_GPU = "NVIDIA A100-SXM4-80GB"
FV044_PYTORCH = "2.11.0+cu128"
FV044_CUDA = "12.8"
FV044_PARAMETER_COUNT = 9212776
FV044_INPUT_POINTS = 86401
FV044_TRIANGLE_COUNT = 171139
FV044_DOWNSAMPLE_POINTS = 21219
FV044_IMPLEMENTATION = "teethland.data.datasets.TeethSegDataset"
FV044_CONFIDENCE_TYPE = "MODEL_PREDICTION_CONFIDENCE"
_NOT_ESTABLISHED = "NOT_ESTABLISHED"
_MODEL_VERSION = ToothInstanceNetConfig.model_version


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def bundle_declares_fv044(bundle: bytes) -> bool:
    """True when the ZIP directory names the FV-04.4 evidence member.

    This reads the ZIP directory only. Evidence JSON is not parsed here.
    """
    try:
        names = zipfile.ZipFile(io.BytesIO(bundle)).namelist()
    except zipfile.BadZipFile:
        return False
    return FV044_EVIDENCE_NAME in names


def _refused(
    blockers: list[str],
    *,
    ignored_verified: bool,
    ignored_server_seal: bool,
) -> dict[str, Any]:
    unique = _unique(blockers)
    return {
        "sealed": False,
        "server_seal": "REFUSED",
        "blockers": unique,
        "primary_blocker": unique[0] if unique else None,
        "execution_origin": "EXTERNAL_CUDA",
        "native_execution": False,
        "local_native": False,
        "real_inference": False,
        "inference_executed_by_this_process": False,
        "clinically_verified": False,
        "clinical_accuracy": _NOT_ESTABLISHED,
        "doctor_clinical_approval": _NOT_ESTABLISHED,
        "quality_evaluation": "NOT_AVAILABLE",
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "fdi_mapping": _NOT_ESTABLISHED,
        "validation_status": "INVALID",
        "validation": {
            "engine": "GeometricValidationEngine.validate_mesh_geometry",
            "passed": False,
            "status": "INVALID",
            "reasons": unique,
            "repaired": False,
            "clinical_validation": False,
        },
        "ignored_client_verified": ignored_verified,
        "ignored_client_server_seal": ignored_server_seal,
        "evidence": None,
        "evidence_sha256": None,
        "instance_specs": [],
        "geometry_kind": "preprocessed_points",
        "run_id": None,
        "vertex_index_map_status": "NOT_AVAILABLE",
        "vertex_index_map_reasons": ["downsample_to_prepared_vertex_map_absent"],
    }


def _load_torch_dict(raw_bytes: bytes) -> dict[str, Any]:
    archive = zipfile.ZipFile(io.BytesIO(raw_bytes))
    names = archive.namelist()
    prefix = "raw_instance_outputs"
    if not any(name.startswith(prefix + "/") for name in names):
        roots = {name.split("/", 1)[0] for name in names if "/" in name}
        if len(roots) != 1:
            raise ValueError("raw_output_invalid")
        prefix = next(iter(roots))
    byteorder = archive.read(f"{prefix}/byteorder").decode("utf-8").strip()
    pickle_bytes = archive.read(f"{prefix}/data.pkl")
    storages = {
        name.rsplit("/", 1)[-1]: archive.read(name)
        for name in names
        if name.startswith(f"{prefix}/data/") and not name.endswith("/")
    }
    loaded = _RawOutputUnpickler(io.BytesIO(pickle_bytes), storages, byteorder).load()
    if not isinstance(loaded, dict):
        raise ValueError("raw_output_invalid")
    return loaded


def _model_matches(model: dict[str, Any]) -> bool:
    if model.get("in_channels") != ToothInstanceNetConfig.in_channels:
        return False
    if model.get("num_classes") != ToothInstanceNetConfig.num_classes:
        return False
    if model.get("seed") != 123456 or model.get("stratified_union") is not False:
        return False
    if list(model.get("channels_list") or []) != list(ToothInstanceNetConfig.channels_list):
        return False
    if list(model.get("depths") or []) != list(ToothInstanceNetConfig.depths):
        return False
    if list(model.get("heads_list") or []) != list(ToothInstanceNetConfig.heads_list):
        return False
    windows = model.get("window_sizes")
    expected = ToothInstanceNetConfig.window_sizes
    if not isinstance(windows, list) or len(windows) != len(expected):
        return False
    for got, want in zip(windows, expected, strict=True):
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            return False
        if abs(float(got) - float(want)) > 1e-9:
            return False
    return True


def _member_blockers(names: list[str]) -> list[str]:
    present = set(names)
    required = set(FV044_BUNDLE_FILES)
    blockers: list[str] = []
    if required - present:
        blockers.append("bundle_member_missing")
    if present - required:
        blockers.append("bundle_member_unexpected")
    return blockers


def import_fv044_evidence_bundle(
    payload: dict[str, Any] | None,
    bundle: bytes | None,
    *,
    case_id: str,
    arch: str | None,
    prepared_artifact_present: bool,
    prepared_sha256: str | None,
    prepared_vertices: np.ndarray | None,
    prepared_faces: np.ndarray | None,
    source_sha256: str | None,
) -> dict[str, Any]:
    """Seal one FV-04.4 bundle against the pinned ZIP digest."""
    return _import_fv044_evidence_bundle(
        payload,
        bundle,
        case_id=case_id,
        arch=arch,
        prepared_artifact_present=prepared_artifact_present,
        prepared_sha256=prepared_sha256,
        prepared_vertices=prepared_vertices,
        prepared_faces=prepared_faces,
        source_sha256=source_sha256,
        expected_bundle_sha256=FV044_BUNDLE_SHA256,
    )


def _import_fv044_evidence_bundle(
    payload: dict[str, Any] | None,
    bundle: bytes | None,
    *,
    case_id: str,
    arch: str | None,
    prepared_artifact_present: bool,
    prepared_sha256: str | None,
    prepared_vertices: np.ndarray | None,
    prepared_faces: np.ndarray | None,
    source_sha256: str | None,
    expected_bundle_sha256: str,
) -> dict[str, Any]:
    """Check one digest, then the evidence fields. The digest is not client input."""
    body = payload if isinstance(payload, dict) else {}
    ignored_verified = any(key in body for key in ("verified", "clinically_verified", "passed"))
    ignored_server_seal = "server_seal" in body
    expected_sha = expected_bundle_sha256
    if not isinstance(bundle, (bytes, bytearray)) or not bundle:
        return _refused(
            ["bundle_missing"],
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    bundle_bytes = bytes(bundle)
    if _sha256_bytes(bundle_bytes) != expected_sha:
        return _refused(
            ["bundle_sha_mismatch"],
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )

    try:
        archive = zipfile.ZipFile(io.BytesIO(bundle_bytes))
    except zipfile.BadZipFile:
        return _refused(
            ["bundle_not_zip"],
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    names = archive.namelist()
    member_blockers = _member_blockers(names)
    if member_blockers:
        return _refused(
            member_blockers,
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    try:
        evidence = json.loads(archive.read(FV044_EVIDENCE_NAME).decode("utf-8"))
    except (KeyError, UnicodeError, json.JSONDecodeError):
        return _refused(
            ["bundle_json_invalid"],
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    raw_bytes = archive.read(FV044_RAW_OUTPUT_NAME)
    if not isinstance(evidence, dict):
        return _refused(
            ["bundle_json_invalid"],
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    if "server_seal" in evidence:
        ignored_server_seal = True

    blockers: list[str] = []
    if evidence.get("contract") != FV044_EVIDENCE_SCHEMA:
        blockers.append("evidence_contract_mismatch")
    if evidence.get("case_id") != FV044_CASE_ID or case_id != FV044_CASE_ID:
        blockers.append("case_id_mismatch")
    if evidence.get("arch") != FV044_ARCH or arch != FV044_ARCH:
        blockers.append("arch_mismatch")
    if evidence.get("genuine_external_inference_completed") is not True:
        blockers.append("genuine_external_inference_missing")
    if evidence.get("execution_origin") != "EXTERNAL_CUDA":
        blockers.append("execution_origin_mismatch")
    if evidence.get("native_execution") is not False:
        blockers.append("native_execution_refused")
    if evidence.get("inference_executed_by_this_process") is not True:
        blockers.append("inference_not_executed_by_process")

    prepared = evidence.get("prepared_input")
    prepared = prepared if isinstance(prepared, dict) else {}
    prepared_claim = prepared.get("sha256")
    if (
        prepared_claim != FV044_PREPARED_SHA256
        or prepared_sha256 != FV044_PREPARED_SHA256
        or not prepared_artifact_present
    ):
        blockers.append("prepared_sha256_mismatch")
    if prepared.get("point_count") != FV044_INPUT_POINTS:
        blockers.append("prepared_point_count_mismatch")
    if prepared.get("triangle_count") != FV044_TRIANGLE_COUNT:
        blockers.append("prepared_triangle_count_mismatch")

    checkpoint = evidence.get("checkpoint")
    checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
    checkpoint_sha = checkpoint.get("sha256")
    if checkpoint_sha != PINNED_CHECKPOINT_SHA256 or checkpoint_sha != (
        "100c68a9b120402cc75539eff6347bd998bce8b1d4f01550638f471797d70803"
    ):
        blockers.append("checkpoint_sha256_mismatch")
    if checkpoint.get("parameter_count") != FV044_PARAMETER_COUNT:
        blockers.append("checkpoint_parameter_count_mismatch")

    raw_output = evidence.get("raw_output")
    raw_output = raw_output if isinstance(raw_output, dict) else {}
    raw_sha = _sha256_bytes(raw_bytes)
    if (
        raw_output.get("sha256") != FV044_RAW_OUTPUT_SHA256
        or raw_sha != FV044_RAW_OUTPUT_SHA256
        or raw_output.get("sha256") != raw_sha
        or raw_output.get("path") != FV044_RAW_OUTPUT_NAME
    ):
        blockers.append("raw_output_sha256_mismatch")

    runtime = evidence.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    if (
        runtime.get("gpu") != FV044_GPU
        or runtime.get("pytorch") != FV044_PYTORCH
        or runtime.get("cuda") != FV044_CUDA
    ):
        blockers.append("runtime_mismatch")

    model = evidence.get("model")
    model = model if isinstance(model, dict) else {}
    if not _model_matches(model):
        blockers.append("model_contract_mismatch")

    preprocessing = evidence.get("preprocessing")
    preprocessing = preprocessing if isinstance(preprocessing, dict) else {}
    pipeline = preprocessing.get("pipeline")
    index_sha = preprocessing.get("ud_downsample_idxs_sha256")
    index_sha_ok = isinstance(index_sha, str) and len(index_sha) == 64
    if (
        preprocessing.get("implementation") != FV044_IMPLEMENTATION
        or preprocessing.get("input_points") != FV044_INPUT_POINTS
        or preprocessing.get("downsample_count") != FV044_DOWNSAMPLE_POINTS
        or preprocessing.get("features_channels") != ToothInstanceNetConfig.in_channels
        or list(pipeline or []) != list(PREDICTION_PREPROCESSING_PIPELINE)
        or not index_sha_ok
    ):
        blockers.append("preprocessing_invalid")

    semantic = evidence.get("semantic_prediction")
    semantic = semantic if isinstance(semantic, dict) else {}
    class_ids = semantic.get("class_ids")
    confidences = semantic.get("confidence")
    if semantic.get("clinical_accuracy") != _NOT_ESTABLISHED:
        blockers.append("clinical_accuracy_claimed")
    if semantic.get("doctor_clinical_approval") != _NOT_ESTABLISHED:
        blockers.append("doctor_approval_claimed")
    if semantic.get("fdi_mapping") != _NOT_ESTABLISHED:
        blockers.append("fdi_claimed")
    if semantic.get("confidence_semantics") != FV044_CONFIDENCE_TYPE:
        blockers.append("confidence_semantics_invalid")
    if not isinstance(class_ids, list) or not isinstance(confidences, list):
        blockers.append("semantic_provenance_invalid")
        class_ids = []
        confidences = []

    clustering = evidence.get("clustering")
    clustering = clustering if isinstance(clustering, dict) else {}

    coordinates = None
    instance_ids = None
    valid_ids: list[int] = []
    unclustered = 0
    if "raw_output_sha256_mismatch" not in blockers:
        try:
            parsed = read_raw_instance_outputs(raw_bytes)
            loaded = _load_torch_dict(raw_bytes)
        except (ValueError, zipfile.BadZipFile, pickle.UnpicklingError, KeyError, OSError):
            blockers.append("raw_output_invalid")
        else:
            coordinates = parsed["coordinates"]
            instance_ids = parsed["instance_ids"]
            if len(instance_ids) != FV044_DOWNSAMPLE_POINTS:
                blockers.append("preprocessing_point_count_mismatch")
            if any(int(value) < UNCLUSTERED_INSTANCE_ID for value in instance_ids.tolist()):
                blockers.append("instance_id_invalid")
            valid_ids, unclustered = _instance_groups(instance_ids)
            if not valid_ids:
                blockers.append("instance_ids_missing")
            elif valid_ids != list(range(len(valid_ids))):
                blockers.append("instance_id_sequence_invalid")
            if clustering.get("algorithm") != "learned_region_cluster":
                blockers.append("instance_summary_mismatch")
            if clustering.get("valid_instance_count") != len(valid_ids):
                blockers.append("instance_summary_mismatch")
            if clustering.get("unclustered_count") != unclustered:
                blockers.append("instance_summary_mismatch")
            if clustering.get("instance_ids") != valid_ids:
                blockers.append("instance_summary_mismatch")
            tensor_classes = np.asarray(loaded.get("class_ids"))
            tensor_confidence = np.asarray(loaded.get("confidence"), dtype=np.float64)
            if tensor_classes.ndim != 1 or tensor_confidence.ndim != 1:
                blockers.append("semantic_provenance_invalid")
            elif valid_ids and (
                len(class_ids) != len(valid_ids)
                or len(confidences) != len(valid_ids)
                or len(tensor_classes) != len(valid_ids)
            ):
                blockers.append("semantic_provenance_invalid")
            else:
                claimed_classes = []
                for class_id, confidence in zip(class_ids, confidences, strict=False):
                    class_ok = isinstance(class_id, int) and not isinstance(class_id, bool)
                    confidence_ok = (
                        not isinstance(confidence, bool)
                        and isinstance(confidence, (int, float))
                        and np.isfinite(confidence)
                        and 0.0 <= float(confidence) <= 1.0
                    )
                    if not class_ok or not 0 <= class_id < ToothInstanceNetConfig.num_classes:
                        blockers.append("semantic_provenance_invalid")
                        break
                    if not confidence_ok:
                        blockers.append("semantic_provenance_invalid")
                        break
                    claimed_classes.append(int(class_id))
                else:
                    if claimed_classes != tensor_classes.astype(np.int64).tolist():
                        blockers.append("semantic_provenance_invalid")
                    elif not np.allclose(
                        np.asarray(confidences, dtype=np.float64),
                        tensor_confidence,
                        rtol=1e-5,
                        atol=1e-5,
                    ):
                        blockers.append("semantic_provenance_invalid")

    if not blockers:
        if prepared_vertices is None or prepared_faces is None:
            blockers.append("prepared_geometry_unavailable")
        else:
            prepared_check = validate_mesh_geometry(prepared_vertices, prepared_faces)
            if not prepared_check["passed"]:
                blockers.append(f"invalid_geometry:{prepared_check['reason']}")
        if coordinates is not None and instance_ids is not None and valid_ids:
            blockers.extend(_point_geometry_reasons(coordinates, instance_ids, valid_ids))

    unique = _unique(blockers)
    if unique:
        return _refused(
            unique,
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )

    assert coordinates is not None and instance_ids is not None
    specs = []
    rows = []
    for index, instance_id in enumerate(valid_ids):
        class_id = int(class_ids[index])
        confidence = float(confidences[index])
        selected = np.flatnonzero(instance_ids == instance_id)
        point_indices = [int(value) for value in selected.tolist()]
        specs.append(
            {
                "instance_id": str(instance_id),
                "point_indices": point_indices,
                "raw_model_class": class_id,
                "confidence": confidence,
                "confidence_available": True,
            }
        )
        rows.append(
            {
                "instance_id": str(instance_id),
                "point_count": len(point_indices),
                "raw_model_class": class_id,
                "model_class_is_fdi": False,
                "confidence": confidence,
                "confidence_available": True,
                "confidence_label": "model_confidence",
            }
        )
    class_rows = [
        {
            "raw_model_class": item["raw_model_class"],
            "confidence": item["confidence"],
            "confidence_available": True,
        }
        for item in rows
    ]
    validation = {
        "engine": "GeometricValidationEngine.validate_mesh_geometry",
        "passed": True,
        "status": "PASSED",
        "reasons": [],
        "repaired": False,
        "clinical_validation": False,
    }
    recorded_index_sha = str(preprocessing.get("ud_downsample_idxs_sha256"))
    identity = {
        "evidence_version": FV044_EVIDENCE_VERSION,
        "schema": FV044_EVIDENCE_SCHEMA,
        "run_id": f"fv044-a100-{FV044_RAW_OUTPUT_SHA256[:16]}",
        "case_id": FV044_CASE_ID,
        "arch": FV044_ARCH,
        "execution_origin": "EXTERNAL_CUDA",
        "native_execution": False,
        "local_native": False,
        "inference_executed_by_this_process": True,
        "genuine_external_inference_completed": True,
        "runtime": {
            "device": FV044_GPU,
            "pytorch": FV044_PYTORCH,
            "cuda": FV044_CUDA,
            "seed": 123456,
        },
        "model_identifier": PINNED_CHECKPOINT_FILENAME,
        "model_version": _MODEL_VERSION,
        "checkpoint_sha256": PINNED_CHECKPOINT_SHA256,
        "claims_reference_checkpoint": True,
        "prepared_input_sha256": FV044_PREPARED_SHA256,
        "source_sha256": source_sha256,
        "preprocessing": {
            "implementation": FV044_IMPLEMENTATION,
            "norm": True,
            "clean": True,
            "uniform_density_voxel_size": float(
                ToothInstanceNetConfig.uniform_density_voxel_size
            ),
            "input_channels": int(ToothInstanceNetConfig.in_channels),
            "input_points": FV044_INPUT_POINTS,
            "downsample_points": FV044_DOWNSAMPLE_POINTS,
            "pipeline": list(PREDICTION_PREPROCESSING_PIPELINE),
            "rng_seed": 123456,
            "rng_seed_status": "RECORDED",
            "recorded_ud_downsample_idxs_sha256": recorded_index_sha,
            "vertex_index_map_status": "NOT_AVAILABLE",
        },
        "reproducibility_status": "REPRODUCIBLE",
        "inference_determinism": "NOT_CLAIMED",
        "raw_output_sha256": FV044_RAW_OUTPUT_SHA256,
        "bundle_sha256": FV044_BUNDLE_SHA256,
        "instance_ids": valid_ids,
        "instance_point_counts": [item["point_count"] for item in rows],
        "unclustered_points": unclustered,
        "model_class_summary": model_class_summary(class_rows),
        "confidence_summary": confidence_summary(class_rows),
        "semantic_prediction": {
            "provenance": "MODEL_PREDICTION",
            "confidence_type": FV044_CONFIDENCE_TYPE,
            "class_count": int(ToothInstanceNetConfig.num_classes),
            "model_class_is_fdi": False,
            "fdi_established": False,
            "fdi_mapping": _NOT_ESTABLISHED,
            "clinical_accuracy": _NOT_ESTABLISHED,
            "doctor_clinical_approval": _NOT_ESTABLISHED,
        },
        "deterministic_validation": {
            "passed": True,
            "status": "PASSED",
            "reasons": [],
            "repaired": False,
        },
        "real_inference": True,
        "clinically_verified": False,
        "clinical_accuracy": _NOT_ESTABLISHED,
        "doctor_clinical_approval": _NOT_ESTABLISHED,
        "doctor_acceptance": False,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "quality_evaluation": "NOT_AVAILABLE",
        "vertex_index_map_status": "NOT_AVAILABLE",
        "vertex_index_map_reasons": ["downsample_to_prepared_vertex_map_absent"],
    }
    evidence_sha = sha256_canonical(identity)
    sealed_evidence = {
        **identity,
        "immutable": True,
        "sealed": True,
        "evidence_sha256": evidence_sha,
        "original_model_output_immutable": True,
        "raw_model_output": {"schema": "fv04.4-a100-instances-1", "instances": rows},
    }
    return {
        "sealed": True,
        "server_seal": "SEALED",
        "blockers": [],
        "primary_blocker": None,
        "execution_origin": "EXTERNAL_CUDA",
        "native_execution": False,
        "local_native": False,
        "real_inference": True,
        "inference_executed_by_this_process": True,
        "clinically_verified": False,
        "clinical_accuracy": _NOT_ESTABLISHED,
        "doctor_clinical_approval": _NOT_ESTABLISHED,
        "quality_evaluation": "NOT_AVAILABLE",
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "fdi_mapping": _NOT_ESTABLISHED,
        "validation_status": "PASSED",
        "validation": validation,
        "reproducibility_status": "REPRODUCIBLE",
        "ignored_client_verified": ignored_verified,
        "ignored_client_server_seal": ignored_server_seal,
        "evidence": sealed_evidence,
        "evidence_sha256": evidence_sha,
        "raw_model_output": sealed_evidence["raw_model_output"],
        "instance_specs": specs,
        "checkpoint_sha256": PINNED_CHECKPOINT_SHA256,
        "prepared_input_sha256": FV044_PREPARED_SHA256,
        "source_sha256": source_sha256,
        "runtime": identity["runtime"],
        "preprocessing": identity["preprocessing"],
        "model_version": _MODEL_VERSION,
        "model_identifier": PINNED_CHECKPOINT_FILENAME,
        "instance_clustering": {"algorithm": "learned_region_cluster"},
        "geometry_kind": "preprocessed_points",
        "run_id": identity["run_id"],
        "vertex_index_map_status": "NOT_AVAILABLE",
        "vertex_index_map_reasons": ["downsample_to_prepared_vertex_map_absent"],
    }
