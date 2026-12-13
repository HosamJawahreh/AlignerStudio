"""Server-side seal for the verified A100 FV-03.2 evidence ZIP.

Reads the transferred bundle. Does not modify it, does not execute ToothInstanceNet,
and does not treat client verified, sealed, or PASS flags as authority.
"""

from __future__ import annotations

import collections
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
from engines.segmentation.fv03_2_evidence import (
    EXTERNAL_EVIDENCE_VERSION,
    confidence_summary,
    model_class_summary,
    sha256_canonical,
)
from engines.validation.geometric_engine import validate_mesh_geometry

A100_EVIDENCE_SCHEMA = "FV-03.2_REAL_A100_EVIDENCE"
A100_EVIDENCE_NAME = "fv032_real_a100_evidence.json"
A100_SUMMARY_NAME = "real_a100_instance_segmentation_summary.json"
A100_RAW_OUTPUT_NAME = "raw_instance_outputs.pt"
A100_BUNDLE_FILES = (A100_EVIDENCE_NAME, A100_SUMMARY_NAME, A100_RAW_OUTPUT_NAME)
A100_CONFIDENCE_TYPE = "MODEL_PREDICTION_CONFIDENCE"
UNCLUSTERED_INSTANCE_ID = -1

_EXPECTED_VOXEL = float(ToothInstanceNetConfig.uniform_density_voxel_size)
_EXPECTED_CHANNELS = int(ToothInstanceNetConfig.in_channels)
_EXPECTED_CLASSES = int(ToothInstanceNetConfig.num_classes)
_MODEL_VERSION = ToothInstanceNetConfig.model_version

_STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("|i1"),
    "ByteStorage": np.dtype("|u1"),
    "BoolStorage": np.dtype("|b1"),
}
_REQUIRED_TENSORS = ("coordinates", "instance_ids")
_PREPROCESSING_FIELDS = (
    "norm",
    "clean",
    "uniform_density_voxel_size",
    "input_channels",
    "input_points",
    "downsample_points",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _present_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def read_a100_bundle(bundle: bytes) -> dict[str, Any]:
    """Read the three bundle members. The ZIP bytes are not rewritten."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(bundle))
    except zipfile.BadZipFile as exc:
        raise ValueError("bundle_not_zip") from exc
    names = set(archive.namelist())
    missing = [name for name in A100_BUNDLE_FILES if name not in names]
    if missing:
        raise ValueError("bundle_member_missing:" + ",".join(missing))
    evidence_bytes = archive.read(A100_EVIDENCE_NAME)
    summary_bytes = archive.read(A100_SUMMARY_NAME)
    raw_bytes = archive.read(A100_RAW_OUTPUT_NAME)
    try:
        evidence = json.loads(evidence_bytes.decode("utf-8"))
        summary = json.loads(summary_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("bundle_json_invalid") from exc
    if not isinstance(evidence, dict) or not isinstance(summary, dict):
        raise ValueError("bundle_json_invalid")
    return {
        "evidence": evidence,
        "summary": summary,
        "raw_bytes": raw_bytes,
        "raw_sha256": _sha256_bytes(raw_bytes),
    }


def _rebuild_tensor(
    storage: np.ndarray,
    offset: int,
    size: Any,
    stride: Any,
    *_ignored: Any,
) -> np.ndarray:
    shape = tuple(int(value) for value in size)
    itemsize = int(storage.dtype.itemsize)
    strides = tuple(int(value) * itemsize for value in stride)
    view = np.ndarray(
        shape,
        dtype=storage.dtype,
        buffer=storage,
        offset=int(offset) * itemsize,
        strides=strides,
    )
    return np.array(view, copy=True)


class _RawOutputUnpickler(pickle.Unpickler):
    """Load only tensor rebuilds from a PyTorch ZIP. Other globals are refused."""

    def __init__(self, file: io.BytesIO, storages: dict[str, bytes], byteorder: str) -> None:
        super().__init__(file)
        self._storages = storages
        self._byteorder = byteorder

    def persistent_load(self, pid: Any) -> np.ndarray:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError("unsupported persistent id")
        _kind, storage_type, key, _location, numel = pid[:5]
        name = getattr(storage_type, "__name__", "")
        dtype = _STORAGE_DTYPES.get(name)
        if dtype is None:
            raise pickle.UnpicklingError(f"unsupported storage {name}")
        if self._byteorder == "big":
            dtype = dtype.newbyteorder(">")
        raw = self._storages.get(str(key))
        if raw is None:
            raise pickle.UnpicklingError(f"missing storage {key}")
        count = int(numel)
        array = np.frombuffer(raw, dtype=dtype, count=count).copy()
        if array.shape[0] != count:
            raise pickle.UnpicklingError("storage length mismatch")
        return array

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name in _STORAGE_DTYPES:
            return type(name, (), {})
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def read_raw_instance_outputs(raw_bytes: bytes) -> dict[str, np.ndarray]:
    """Read coordinates and instance ids from raw_instance_outputs.pt without PyTorch."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("raw_output_invalid") from exc
    prefix = "raw_instance_outputs"
    names = archive.namelist()
    if not any(name.startswith(prefix + "/") for name in names):
        roots = {name.split("/", 1)[0] for name in names if "/" in name}
        if len(roots) != 1:
            raise ValueError("raw_output_invalid")
        prefix = next(iter(roots))
    try:
        byteorder = archive.read(f"{prefix}/byteorder").decode("utf-8").strip()
        pickle_bytes = archive.read(f"{prefix}/data.pkl")
    except KeyError as exc:
        raise ValueError("raw_output_invalid") from exc
    storages = {
        name.rsplit("/", 1)[-1]: archive.read(name)
        for name in names
        if name.startswith(f"{prefix}/data/") and not name.endswith("/")
    }
    try:
        loaded = _RawOutputUnpickler(io.BytesIO(pickle_bytes), storages, byteorder).load()
    except (pickle.UnpicklingError, ValueError, EOFError) as exc:
        raise ValueError("raw_output_invalid") from exc
    if not isinstance(loaded, dict):
        raise ValueError("raw_output_invalid")
    missing = [key for key in _REQUIRED_TENSORS if key not in loaded]
    if missing:
        raise ValueError("raw_output_invalid")
    coordinates = np.asarray(loaded["coordinates"])
    instance_ids = np.asarray(loaded["instance_ids"])
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or instance_ids.ndim != 1:
        raise ValueError("raw_output_invalid")
    if len(coordinates) != len(instance_ids) or len(instance_ids) == 0:
        raise ValueError("raw_output_invalid")
    if not np.issubdtype(instance_ids.dtype, np.integer):
        raise ValueError("raw_output_invalid")
    return {"coordinates": coordinates, "instance_ids": instance_ids.astype(np.int64, copy=False)}


def _instance_groups(instance_ids: np.ndarray) -> tuple[list[int], int]:
    valid = sorted(
        {
            int(value)
            for value in instance_ids.tolist()
            if int(value) != UNCLUSTERED_INSTANCE_ID
        }
    )
    unclustered = int(np.sum(instance_ids == UNCLUSTERED_INSTANCE_ID))
    return valid, unclustered


def _point_geometry_reasons(
    coordinates: np.ndarray,
    instance_ids: np.ndarray,
    valid_ids: list[int],
) -> list[str]:
    import trimesh

    reasons: list[str] = []
    if not np.isfinite(coordinates).all():
        return ["invalid_geometry:non-finite coordinate"]
    points = np.asarray(coordinates, dtype=np.float64)
    for instance_id in valid_ids:
        subset = points[instance_ids == instance_id]
        if len(subset) < 4:
            reasons.append("invalid_geometry:insufficient_points")
            continue
        try:
            hull = trimesh.points.PointCloud(subset).convex_hull
            check = validate_mesh_geometry(np.asarray(hull.vertices), np.asarray(hull.faces))
        except Exception:
            reasons.append("invalid_geometry:degenerate_instance")
            continue
        if not check["passed"]:
            reasons.append(f"invalid_geometry:{check['reason']}")
    return _unique(reasons)


def _refused(
    blockers: list[str],
    *,
    origin: str,
    ignored_verified: bool,
    ignored_server_seal: bool,
) -> dict[str, Any]:
    unique = _unique(blockers)
    return {
        "sealed": False,
        "server_seal": "REFUSED",
        "blockers": unique,
        "primary_blocker": unique[0] if unique else None,
        "execution_origin": origin
        if origin in {"EXTERNAL_CUDA", "LOCAL_NATIVE", "SIMULATED", "UNKNOWN"}
        else "UNKNOWN",
        "native_execution": False,
        "local_native": False,
        "real_inference": False,
        "inference_executed_by_this_process": False,
        "clinically_verified": False,
        "clinical_accuracy": "NOT_ESTABLISHED",
        "quality_evaluation": "NOT_AVAILABLE",
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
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
    }


def import_a100_evidence_bundle(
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
    """Validate one A100 ZIP. A passing result is the only SEALED state this function returns."""
    client_payload = payload if isinstance(payload, dict) else {}
    blockers: list[str] = []
    if bundle is None:
        evidence = client_payload if client_payload.get("schema") == A100_EVIDENCE_SCHEMA else {}
        ignored_verified = "verified" in evidence or "verified" in client_payload
        ignored_server_seal = "server_seal" in evidence or "server_seal" in client_payload
        blockers.append("raw_output_missing")
        origin = str(evidence.get("execution_origin") or "UNKNOWN")
        return _refused(
            blockers,
            origin=origin,
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
    try:
        opened = read_a100_bundle(bundle)
    except ValueError as exc:
        return _refused(
            [str(exc)],
            origin="UNKNOWN",
            ignored_verified="verified" in client_payload,
            ignored_server_seal="server_seal" in client_payload,
        )
    evidence = opened["evidence"]
    summary = opened["summary"]
    raw_sha = str(opened["raw_sha256"])
    ignored_verified = "verified" in evidence or "verified" in client_payload
    ignored_server_seal = "server_seal" in evidence or "server_seal" in client_payload
    # Client seal and validation maps are not read as results.
    origin = evidence.get("execution_origin")
    if origin != "EXTERNAL_CUDA":
        blockers.append("execution_origin_not_external_cuda")
        origin = origin if isinstance(origin, str) else "UNKNOWN"
    if evidence.get("native_execution") is True or evidence.get("local_native") is True:
        blockers.append("external_import_cannot_become_local_native")
    if summary.get("native_execution") is True:
        blockers.append("external_import_cannot_become_local_native")
    if summary.get("execution_origin") not in {None, "EXTERNAL_CUDA"}:
        blockers.append("execution_origin_not_external_cuda")
    if evidence.get("inference_executed_by_this_process") is not True:
        blockers.append("inference_not_executed_by_external_process")
    if summary.get("inference_executed_by_this_process") not in {None, True}:
        blockers.append("inference_not_executed_by_external_process")

    case = evidence.get("case") if isinstance(evidence.get("case"), dict) else {}
    evidence_arch = case.get("arch")
    if arch not in {"upper", "lower"}:
        blockers.append("arch_missing")
    elif evidence_arch != arch:
        blockers.append("arch_mismatch")
    if evidence.get("case_id") not in {None, case_id}:
        blockers.append("case_id_mismatch")

    runtime = evidence.get("runtime") if isinstance(evidence.get("runtime"), dict) else None
    device = None
    execution = None
    seed = None
    if runtime is None:
        blockers.append("runtime_missing")
    else:
        device = _present_text(runtime.get("device"))
        execution = _present_text(runtime.get("execution"))
        if device is None or execution is None:
            blockers.append("runtime_metadata_missing")
        seed = _as_int(runtime.get("seed"))
        if seed is None:
            blockers.append("seed_missing")

    preprocessing_value = evidence.get("preprocessing")
    preprocessing = preprocessing_value if isinstance(preprocessing_value, dict) else None
    input_points = None
    downsample_points = None
    if preprocessing is None:
        blockers.append("preprocessing_missing")
    elif any(field not in preprocessing for field in _PREPROCESSING_FIELDS):
        blockers.append("preprocessing_metadata_missing")
    else:
        voxel = preprocessing.get("uniform_density_voxel_size")
        channels = preprocessing.get("input_channels")
        input_points = _as_int(preprocessing.get("input_points"))
        downsample_points = _as_int(preprocessing.get("downsample_points"))
        if (
            preprocessing.get("norm") is not True
            or preprocessing.get("clean") is not True
            or not isinstance(voxel, (int, float))
            or isinstance(voxel, bool)
            or abs(float(voxel) - _EXPECTED_VOXEL) > 1e-9
            or channels != _EXPECTED_CHANNELS
            or input_points is None
            or downsample_points is None
            or input_points < downsample_points
            or downsample_points <= 0
        ):
            blockers.append("preprocessing_mismatch")

    checkpoint = evidence.get("checkpoint") if isinstance(evidence.get("checkpoint"), dict) else {}
    checkpoint_sha = _present_text(checkpoint.get("sha256"))
    if checkpoint_sha is None:
        blockers.append("checkpoint_sha_missing")
    elif checkpoint_sha != PINNED_CHECKPOINT_SHA256:
        blockers.append("checkpoint_sha_mismatch")

    claimed_prepared = _present_text(case.get("prepared_scan_sha256"))
    if not prepared_artifact_present or not prepared_sha256:
        blockers.append("prepared_artifact_missing")
    elif claimed_prepared != prepared_sha256:
        blockers.append("prepared_sha_mismatch")

    raw_output = evidence.get("raw_output") if isinstance(evidence.get("raw_output"), dict) else {}
    claimed_raw = _present_text(raw_output.get("sha256"))
    summary_raw = _present_text(summary.get("raw_output_sha256"))
    if claimed_raw is None:
        blockers.append("raw_output_sha_missing")
    elif claimed_raw != raw_sha:
        blockers.append("raw_output_sha_mismatch")
    if summary_raw is not None and summary_raw != raw_sha:
        blockers.append("raw_output_sha_mismatch")

    clinical_value = evidence.get("clinical_status")
    clinical = clinical_value if isinstance(clinical_value, dict) else {}
    accuracy_claimed = clinical.get("clinical_accuracy_established") is True
    summary_accuracy = summary.get("clinical_accuracy_established") is True
    if accuracy_claimed or summary_accuracy:
        blockers.append("clinical_accuracy_claimed")
    if clinical.get("doctor_acceptance") is True or summary.get("doctor_acceptance") is True:
        blockers.append("doctor_acceptance_claimed")
    semantic_value = evidence.get("semantic_prediction")
    semantic = semantic_value if isinstance(semantic_value, dict) else None
    if semantic is None:
        blockers.append("semantic_provenance_missing")
        semantic = {}
    if semantic.get("fdi_established") is not False or summary.get("fdi_established") is True:
        blockers.append("fdi_claimed")
    if semantic.get("confidence_type") != A100_CONFIDENCE_TYPE:
        blockers.append("semantic_confidence_not_model_prediction")
    class_count = semantic.get("class_count")
    class_ids = semantic.get("predicted_class_ids")
    confidences = semantic.get("model_confidences")
    classes_ok = isinstance(class_ids, list) and isinstance(confidences, list)
    if class_count != _EXPECTED_CLASSES or not classes_ok:
        blockers.append("semantic_provenance_invalid")
        class_ids = []
        confidences = []
    elif len(class_ids) != len(confidences):
        blockers.append("semantic_provenance_invalid")

    coordinates = None
    instance_ids = None
    valid_ids: list[int] = []
    unclustered = 0
    try:
        parsed = read_raw_instance_outputs(opened["raw_bytes"])
    except (ValueError, zipfile.BadZipFile):
        blockers.append("raw_output_invalid")
    else:
        coordinates = parsed["coordinates"]
        instance_ids = parsed["instance_ids"]
        if downsample_points is not None and len(instance_ids) != downsample_points:
            blockers.append("preprocessing_point_count_mismatch")
        if any(int(value) < UNCLUSTERED_INSTANCE_ID for value in instance_ids.tolist()):
            blockers.append("instance_id_invalid")
        valid_ids, unclustered = _instance_groups(instance_ids)
        if not valid_ids:
            blockers.append("instance_ids_missing")
        elif valid_ids != list(range(len(valid_ids))):
            blockers.append("instance_id_sequence_invalid")
        counts = {
            instance_id: int(np.sum(instance_ids == instance_id)) for instance_id in valid_ids
        }
        recorded = evidence.get("instance_segmentation")
        recorded = recorded if isinstance(recorded, dict) else {}
        if recorded.get("valid_instance_count") not in {None, len(valid_ids)}:
            blockers.append("instance_summary_mismatch")
        if recorded.get("unclustered_points") not in {None, unclustered}:
            blockers.append("instance_summary_mismatch")
        if counts:
            min_size = min(counts.values())
            max_size = max(counts.values())
            if recorded.get("min_instance_size") not in {None, min_size}:
                blockers.append("instance_summary_mismatch")
            if recorded.get("max_instance_size") not in {None, max_size}:
                blockers.append("instance_summary_mismatch")
            if summary.get("valid_instance_count") not in {None, len(valid_ids)}:
                blockers.append("instance_summary_mismatch")
            if summary.get("unclustered_points") not in {None, unclustered}:
                blockers.append("instance_summary_mismatch")
            if summary.get("min_instance_size") not in {None, min_size}:
                blockers.append("instance_summary_mismatch")
            if summary.get("max_instance_size") not in {None, max_size}:
                blockers.append("instance_summary_mismatch")
        if isinstance(class_ids, list) and valid_ids and len(class_ids) != len(valid_ids):
            blockers.append("semantic_instance_count_mismatch")
        if isinstance(class_ids, list):
            for class_id, confidence in zip(class_ids, confidences, strict=False):
                class_ok = isinstance(class_id, int) and not isinstance(class_id, bool)
                if not class_ok or not 0 <= class_id < _EXPECTED_CLASSES:
                    blockers.append("semantic_provenance_invalid")
                    break
                if (
                    isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not np.isfinite(confidence)
                    or not 0.0 <= float(confidence) <= 1.0
                ):
                    blockers.append("semantic_provenance_invalid")
                    break

    mesh_reasons: list[str] = []
    if not blockers:
        if prepared_vertices is None or prepared_faces is None:
            mesh_reasons.append("prepared_geometry_unavailable")
        else:
            prepared_check = validate_mesh_geometry(prepared_vertices, prepared_faces)
            if not prepared_check["passed"]:
                mesh_reasons.append(f"invalid_geometry:{prepared_check['reason']}")
        if coordinates is not None and instance_ids is not None and valid_ids:
            mesh_reasons.extend(_point_geometry_reasons(coordinates, instance_ids, valid_ids))
    blockers.extend(mesh_reasons)
    unique = _unique(blockers)
    if unique:
        refused = _refused(
            unique,
            origin=str(origin or "UNKNOWN"),
            ignored_verified=ignored_verified,
            ignored_server_seal=ignored_server_seal,
        )
        if origin == "EXTERNAL_CUDA":
            refused["execution_origin"] = "EXTERNAL_CUDA"
        return refused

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
    identity = {
        "evidence_version": EXTERNAL_EVIDENCE_VERSION,
        "schema": A100_EVIDENCE_SCHEMA,
        "run_id": f"fv032-a100-{raw_sha[:16]}",
        "case_id": case_id,
        "arch": arch,
        "execution_origin": "EXTERNAL_CUDA",
        "native_execution": False,
        "local_native": False,
        "inference_executed_by_this_process": True,
        "runtime": {"device": device, "execution": execution, "seed": seed},
        "model_identifier": PINNED_CHECKPOINT_FILENAME,
        "model_version": _MODEL_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "claims_reference_checkpoint": True,
        "prepared_input_sha256": prepared_sha256,
        "source_sha256": source_sha256,
        "preprocessing": {
            "norm": True,
            "clean": True,
            "uniform_density_voxel_size": _EXPECTED_VOXEL,
            "input_channels": _EXPECTED_CHANNELS,
            "input_points": input_points,
            "downsample_points": downsample_points,
            "rng_seed": seed,
            "rng_seed_status": "RECORDED",
        },
        "reproducibility_status": "REPRODUCIBLE",
        "inference_determinism": "NOT_CLAIMED",
        "raw_output_sha256": raw_sha,
        "instance_ids": valid_ids,
        "instance_point_counts": [item["point_count"] for item in rows],
        "unclustered_points": unclustered,
        "model_class_summary": model_class_summary(class_rows),
        "confidence_summary": confidence_summary(class_rows),
        "semantic_prediction": {
            "provenance": "model_prediction",
            "confidence_type": A100_CONFIDENCE_TYPE,
            "class_count": _EXPECTED_CLASSES,
            "model_class_is_fdi": False,
            "fdi_established": False,
        },
        "deterministic_validation": {
            "passed": True,
            "status": "PASSED",
            "reasons": [],
            "repaired": False,
        },
        "real_inference": True,
        "clinically_verified": False,
        "clinical_accuracy": "NOT_ESTABLISHED",
        "doctor_acceptance": False,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "quality_evaluation": "NOT_AVAILABLE",
    }
    evidence_sha = sha256_canonical(identity)
    sealed_evidence = {
        **identity,
        "immutable": True,
        "sealed": True,
        "evidence_sha256": evidence_sha,
        "original_model_output_immutable": True,
        "raw_model_output": {"schema": "fv03.2-a100-instances-1", "instances": rows},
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
        "clinical_accuracy": "NOT_ESTABLISHED",
        "quality_evaluation": "NOT_AVAILABLE",
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "validation_status": "PASSED",
        "validation": validation,
        "reproducibility_status": "REPRODUCIBLE",
        "ignored_client_verified": ignored_verified,
        "ignored_client_server_seal": ignored_server_seal,
        "evidence": sealed_evidence,
        "evidence_sha256": evidence_sha,
        "raw_model_output": sealed_evidence["raw_model_output"],
        "instance_specs": specs,
        "checkpoint_sha256": checkpoint_sha,
        "prepared_input_sha256": prepared_sha256,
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
