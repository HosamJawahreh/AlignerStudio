"""Production boundary for the pinned official ToothGroupNetwork FinalModel."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np

from adapters.toothgroupnet.contract import (
    ToothGroupNetworkRuntime,
    ToothGroupNetworkUnavailable,
    load_runtime,
    sha256_file,
)
from adapters.toothgroupnet.postprocessing import (
    POSTPROCESSING_CONFIG,
    POSTPROCESSING_STAGE,
    POSTPROCESSING_VERSION,
    REGION_RECOVERY_CONFIG,
    REGION_RECOVERY_STAGE,
    REGION_RECOVERY_VERSION,
    correct_tgnet_geometry_v3,
)
from adapters.toothgroupnet.preprocessing import (
    ToothGroupNetworkInputError,
    TriangleSourceMesh,
    canonicalize_corner_geometry,
    load_triangle_source_mesh,
    write_corner_obj,
)

UNCERTAIN_FACE_LABEL = -2
UNASSIGNED_FACE_LABEL = -1
GINGIVA_INSTANCE_LABEL = 0
REQUIRED_NATIVE_EVIDENCE = frozenset({
    "fps_point_features", "fps_vertex_indices", "fps_semantic_logits_sum",
    "fps_semantic_logits_by_checkpoint", "fps_tooth_mask_logits_sum", "fps_offset_mean",
    "fps_second_stage_logits_by_checkpoint", "fps_second_stage_coverage_by_checkpoint",
    "fps_second_stage_crop_point_indices", "bdl_point_features",
    "bdl_input_vertex_indices", "bdl_logits_mean", "bdl_crop_coverage",
    "bdl_offset_1", "bdl_crop_point_indices",
})

_INFERENCE_LOCK = Lock()
_SEGMENTATION_LOCK = Lock()


class ToothGroupNetworkInferenceError(RuntimeError):
    """The official inference process or exact face reconstruction failed."""


@dataclass(frozen=True)
class ToothGroupNetworkPrediction:
    arch: str
    source_mesh: TriangleSourceMesh
    source_face_ids: np.ndarray
    corner_semantic_labels: np.ndarray
    corner_instance_labels: np.ndarray
    face_semantic_labels: np.ndarray
    face_instance_labels: np.ndarray
    model_runtime: ToothGroupNetworkRuntime
    run_id: str
    runtime_seconds: float
    model_initialization_seconds: float
    inference_seconds: float
    peak_rss_bytes: int
    preprocessing: dict
    artifact: dict
    original_artifact: dict
    postprocessing: dict
    stage_timings: dict
    inference_reuse: dict | None = None

    @property
    def tooth_instance_ids(self) -> tuple[int, ...]:
        return tuple(int(value) for value in np.unique(self.face_instance_labels) if value > 0)

    @property
    def summary(self) -> dict:
        instance = self.face_instance_labels
        semantic = self.face_semantic_labels
        return {
            "arch": self.arch,
            "model_name": "ToothGroupNetwork FinalModel",
            "model_source_revision": self.model_runtime.source_revision,
            "checkpoint_bundle_sha256": self.model_runtime.checkpoint_bundle_sha256,
            "source_mesh_sha256": self.source_mesh.source_sha256,
            "source_face_count": self.source_mesh.face_count,
            "source_corner_count": int(self.source_face_ids.size * 3),
            "mapped_face_count": int(self.source_face_ids.size),
            "face_mapping_status": "verified",
            "face_mapping": "model corner i maps to original source face i // 3; output face order is identity",
            "face_mapping_method": self.source_mesh.mapping_method,
            "tooth_face_count": int(np.count_nonzero(instance > 0)),
            "gingiva_face_count": int(np.count_nonzero(instance == GINGIVA_INSTANCE_LABEL)),
            "uncertain_face_count": int(np.count_nonzero(instance == UNCERTAIN_FACE_LABEL)),
            "unassigned_face_count": int(np.count_nonzero(instance == UNASSIGNED_FACE_LABEL)),
            "semantic_uncertain_face_count": int(np.count_nonzero(semantic == UNCERTAIN_FACE_LABEL)),
            "tooth_instance_count": len(self.tooth_instance_ids),
            "instance_ids": list(self.tooth_instance_ids),
            "raw_semantic_ids": [int(value) for value in np.unique(self.corner_semantic_labels)],
            "raw_instance_ids": [int(value) for value in np.unique(self.corner_instance_labels)],
            "semantic_labels_are_fdi": False,
            "corner_confidence_available": False,
            "runtime_seconds": self.runtime_seconds,
            "model_initialization_seconds": self.model_initialization_seconds,
            "inference_seconds": self.inference_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "source_bytes_modified": False,
            "prediction_is_machine_output_requires_review": True,
            "inference_reuse": self.inference_reuse,
            "postprocessing": self.postprocessing,
        }


class ToothGroupNetworkAdapter:
    """Run official TGNet on an uploaded triangular mesh and map to its source faces."""

    def __init__(self, runtime: ToothGroupNetworkRuntime | None = None) -> None:
        self.runtime = runtime

    def segment(
        self,
        mesh_file_path: str | Path,
        arch: str,
        *,
        output_dir: str | Path,
    ) -> ToothGroupNetworkPrediction:
        with _SEGMENTATION_LOCK:
            return self._segment(mesh_file_path, arch, output_dir=output_dir)

    def _segment(
        self,
        mesh_file_path: str | Path,
        arch: str,
        *,
        output_dir: str | Path,
    ) -> ToothGroupNetworkPrediction:
        if arch not in {"upper", "lower"}:
            raise ToothGroupNetworkInputError(f"Unsupported arch: {arch}")
        started = time.perf_counter()
        runtime = self.runtime or load_runtime()
        source = load_triangle_source_mesh(Path(mesh_file_path))
        positioned, pose = canonicalize_corner_geometry(source.corners)
        run_id = uuid4().hex
        run_root = Path(output_dir)
        run_root.mkdir(parents=True, exist_ok=True)
        process_dir = run_root / run_id
        process_dir.mkdir()
        input_obj = process_dir / f"case_{arch}.obj"
        prediction_npz = process_dir / "corner_predictions.npz"
        log_path = run_root / f"{arch}.{run_id}.inference.log"
        manifest_path = run_root / f"{arch}.{run_id}.manifest.json"
        write_corner_obj(input_obj, positioned, source.face_count)
        obj_sha = sha256_file(input_obj)
        cpu_threads = int(os.environ.get("ALIGNERSTUDIO_TGNET_CPU_THREADS", "4"))
        if not 1 <= cpu_threads <= 64:
            raise ToothGroupNetworkInputError(
                "ALIGNERSTUDIO_TGNET_CPU_THREADS must be between 1 and 64."
            )
        fps_threads = int(os.environ.get("ALIGNERSTUDIO_TGNET_FPS_THREADS", "8"))
        if not 1 <= fps_threads <= 64:
            raise ToothGroupNetworkInputError(
                "ALIGNERSTUDIO_TGNET_FPS_THREADS must be between 1 and 64."
            )
        requested_device = os.environ.get("ALIGNERSTUDIO_TGNET_DEVICE", "auto").strip().lower()
        if requested_device not in {"auto", "cpu", "cuda"}:
            raise ToothGroupNetworkInputError(
                "ALIGNERSTUDIO_TGNET_DEVICE must be auto, cpu, or cuda."
            )
        child_env = {
            **os.environ,
            "ALIGNERSTUDIO_TGNET_CPU_THREADS": str(cpu_threads),
            "ALIGNERSTUDIO_TGNET_FPS_THREADS": str(fps_threads),
            "ALIGNERSTUDIO_TGNET_DEVICE": requested_device,
            "OMP_NUM_THREADS": str(cpu_threads),
            "MKL_NUM_THREADS": str(cpu_threads),
            "PYTHONHASHSEED": "0",
        }
        if requested_device == "cpu":
            child_env["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            str(runtime.python),
            str(runtime.runner_script),
            str(runtime.source_root),
            str(input_obj),
            str(prediction_npz),
            arch,
        ]
        process_started = time.perf_counter()
        inference_reuse = _reuse_exact_inference(
            run_root=run_root,
            arch=arch,
            source_sha=source.source_sha256,
            source_face_count=source.face_count,
            obj_sha=obj_sha,
            runtime=runtime,
            requested_device=requested_device,
            prediction_path=prediction_npz,
            log_path=log_path,
        )
        if inference_reuse:
            completed = subprocess.CompletedProcess(command, 0)
            process_wall_seconds = time.perf_counter() - process_started
        else:
            try:
                completed = _run_inference_process(
                    command,
                    cwd=runtime.source_root,
                    env=child_env,
                    log_path=log_path,
                )
                process_wall_seconds = time.perf_counter() - process_started
            except subprocess.TimeoutExpired as error:
                raise ToothGroupNetworkInferenceError(
                    f"Official TGNet inference exceeded the 900 second limit for {arch}; log: {log_path}"
                ) from error
            except OSError as error:
                raise ToothGroupNetworkUnavailable(f"Could not start official TGNet runtime: {error}") from error
        if completed.returncode != 0 or not prediction_npz.is_file():
            # A CUDA allocation or driver failure can terminate the isolated process
            # with SIGKILL (-9). Retry once on the official CPU-compatible runner
            # rather than publishing a false segmentation failure.
            cpu_log_path: Path | None = None
            should_retry_cpu = (
                requested_device == "auto"
                and completed.returncode == -9
                and not prediction_npz.is_file()
            )
            if should_retry_cpu:
                cpu_env = {
                    **child_env,
                    "ALIGNERSTUDIO_TGNET_DEVICE": "cpu",
                    "CUDA_VISIBLE_DEVICES": "",
                }
                cpu_log_path = run_root / f"{arch}.{run_id}.cpu-fallback.log"
                process_started = time.perf_counter()
                try:
                    completed = _run_inference_process(
                        command,
                        cwd=runtime.source_root,
                        env=cpu_env,
                        log_path=cpu_log_path,
                    )
                    process_wall_seconds = time.perf_counter() - process_started
                except subprocess.TimeoutExpired as error:
                    raise ToothGroupNetworkInferenceError(
                        f"Official TGNet CPU fallback exceeded the 900 second limit for {arch}; log: {cpu_log_path}"
                    ) from error
                except OSError as error:
                    raise ToothGroupNetworkUnavailable(
                        f"Could not start official TGNet CPU fallback: {error}"
                    ) from error
            if completed.returncode != 0 or not prediction_npz.is_file():
                failure_log_path = cpu_log_path or log_path
                tail = _tail_text(failure_log_path)
                raise ToothGroupNetworkInferenceError(
                    f"Official TGNet inference failed for {arch} (exit {completed.returncode}). "
                    f"Runtime log: {tail or str(failure_log_path)}"
                )
        try:
            with np.load(prediction_npz, allow_pickle=False) as output:
                corner_semantic = np.asarray(output["corner_semantic"], dtype=np.int32)
                corner_instance = np.asarray(output["corner_instance"], dtype=np.int32)
                evidence_keys = sorted(
                    key for key in output.files if key.startswith("evidence__")
                )
                model_evidence = {
                    key.removeprefix("evidence__"): np.asarray(output[key]).copy()
                    for key in evidence_keys
                }
            if corner_semantic.shape != (source.face_count * 3,) or corner_instance.shape != (
                source.face_count * 3,
            ):
                raise ToothGroupNetworkInferenceError(
                    "Official TGNet output corner count does not match the original source mesh."
                )
            if not REQUIRED_NATIVE_EVIDENCE.issubset(model_evidence):
                raise ToothGroupNetworkInferenceError(
                    "Official TGNet runner did not preserve all required native prediction evidence."
                )
            if any(
                value.dtype == object or not np.isfinite(value).all()
                for value in model_evidence.values()
            ):
                raise ToothGroupNetworkInferenceError(
                    "Official TGNet model evidence contains an object or non-finite array."
                )
            runner_report = _runner_report(log_path)
        except (OSError, KeyError, ValueError) as error:
            raise ToothGroupNetworkInferenceError(f"Could not validate TGNet output arrays: {error}") from error

        source_sha_after = sha256_file(source.path)
        if source_sha_after != source.source_sha256:
            raise ToothGroupNetworkInferenceError("Source mesh hash changed during model inference.")
        face_semantic = _collapse_corner_labels(corner_semantic, source.face_count)
        face_instance = _collapse_corner_labels(corner_instance, source.face_count)
        # Negative hard labels other than the explicit mixed-corner marker are unassigned.
        face_instance[(face_instance < 0) & (face_instance != UNCERTAIN_FACE_LABEL)] = UNASSIGNED_FACE_LABEL
        face_semantic[(face_semantic < 0) & (face_semantic != UNCERTAIN_FACE_LABEL)] = UNASSIGNED_FACE_LABEL
        source_face_ids = np.arange(source.face_count, dtype=np.int64)
        original_face_instance = face_instance
        original_face_semantic = face_semantic
        output_npz_final = run_root / f"{arch}.{run_id}.labels.npz"
        np.savez_compressed(
            output_npz_final,
            source_face_ids=source_face_ids,
            face_instance_labels=face_instance,
            face_semantic_labels=face_semantic,
            corner_instance_labels=corner_instance,
            corner_semantic_labels=corner_semantic,
        )
        original_artifact_sha = sha256_file(output_npz_final)
        evidence_path = run_root / f"{arch}.{run_id}.soft-evidence.v1.npz"
        np.savez_compressed(evidence_path, **model_evidence)
        evidence_sha = sha256_file(evidence_path)
        geometry_review = correct_tgnet_geometry_v3(
            corners=source.corners,
            source_face_ids=source_face_ids,
            face_instance_labels=face_instance,
            face_semantic_labels=face_semantic,
            corner_instance_labels=corner_instance,
            corner_semantic_labels=corner_semantic,
        )
        v2_result = geometry_review.v2_result
        v2_path = run_root / f"{arch}.{run_id}.postprocessed.v2.npz"
        v2_review_path = run_root / f"{arch}.{run_id}.review.v2.json"
        np.savez_compressed(
            v2_path,
            source_face_ids=source_face_ids,
            face_instance_labels=v2_result.face_instance_labels,
            face_semantic_labels=v2_result.face_semantic_labels,
            corner_instance_labels=corner_instance,
            corner_semantic_labels=corner_semantic,
            original_face_instance_labels=original_face_instance,
            original_face_semantic_labels=original_face_semantic,
            changed_face_ids=v2_result.changed_face_ids,
        )
        _write_json_immutable(
            v2_review_path,
            {
                "schema": "tgnet_correction_review_regions/v2",
                "source_mesh_sha256": source.source_sha256,
                "run_id": run_id,
                "arch": arch,
                "stage": POSTPROCESSING_STAGE,
                "stage_version": POSTPROCESSING_VERSION,
                "changed_faces": list(v2_result.changed_face_records),
                "regions": list(v2_result.review_regions),
            },
        )
        face_instance = geometry_review.face_instance_labels
        face_semantic = geometry_review.face_semantic_labels
        postprocessed_path = run_root / f"{arch}.{run_id}.postprocessed.v3.npz"
        review_path = run_root / f"{arch}.{run_id}.review.v3.json"
        np.savez_compressed(
            postprocessed_path,
            source_face_ids=source_face_ids,
            face_instance_labels=face_instance,
            face_semantic_labels=face_semantic,
            corner_instance_labels=corner_instance,
            corner_semantic_labels=corner_semantic,
            original_face_instance_labels=original_face_instance,
            original_face_semantic_labels=original_face_semantic,
            v2_face_instance_labels=v2_result.face_instance_labels,
            v2_face_semantic_labels=v2_result.face_semantic_labels,
            v2_changed_face_ids=v2_result.changed_face_ids,
            v3_recovered_face_ids=geometry_review.recovered_face_ids,
            changed_face_ids=geometry_review.changed_face_ids,
        )
        _write_json_immutable(
            review_path,
            {
                "schema": "tgnet_correction_review_regions/v3",
                "source_mesh_sha256": source.source_sha256,
                "run_id": run_id,
                "arch": arch,
                "stage": REGION_RECOVERY_STAGE,
                "stage_version": REGION_RECOVERY_VERSION,
                "changed_faces": list(geometry_review.changed_face_records),
                "regions": list(geometry_review.review_regions),
            },
        )
        postprocessed_sha = sha256_file(postprocessed_path)
        review_sha = sha256_file(review_path)
        v2_sha = sha256_file(v2_path)
        v2_review_sha = sha256_file(v2_review_path)
        if sha256_file(source.path) != source.source_sha256:
            raise ToothGroupNetworkInferenceError(
                "Source mesh hash changed during geometry correction postprocessing."
            )
        prediction_npz.unlink(missing_ok=True)
        input_obj.unlink(missing_ok=True)
        process_dir.rmdir()
        runtime_seconds = time.perf_counter() - started
        inference_seconds = 0.0 if inference_reuse else float(runner_report.get("inference_seconds", process_wall_seconds))
        model_initialization_seconds = 0.0 if inference_reuse else float(runner_report.get("model_initialization_seconds", 0.0))
        peak_rss_bytes = 0 if inference_reuse else int(runner_report.get("peak_rss_kib", 0)) * 1024
        stage_timings = {
            "schema": "s2_stage_timings/v1",
            "inference_reuse": inference_reuse,
            "arch": arch,
            "device": "cache" if inference_reuse else (runner_report.get("execution_configuration") or {}).get("device"),
            "source_execution_device": (runner_report.get("execution_configuration") or {}).get("device"),
            "device_requested": requested_device,
            "cuda_device": runner_report.get("cuda_device"),
            "cuda_fallback_reason": runner_report.get("cuda_fallback_reason"),
            "peak_gpu_memory_bytes": 0 if inference_reuse else int(runner_report.get("peak_gpu_memory_bytes", 0)),
            "peak_gpu_reserved_bytes": 0 if inference_reuse else int(runner_report.get("peak_gpu_reserved_bytes", 0)),
            "inference_batch_size": runner_report.get("inference_batch_size", 1),
            "ingest_validate": {
                "wall_seconds": max(0.0, process_started - started),
            },
            "process_spawn": {
                "wall_seconds": max(
                    0.0,
                    process_wall_seconds - model_initialization_seconds - inference_seconds,
                ),
                "cpu_threads": int(
                    (runner_report.get("execution_configuration") or {}).get("torch_num_threads")
                    or cpu_threads
                ),
                "fps_threads": int(
                    (runner_report.get("execution_configuration") or {}).get("fps_num_threads")
                    or fps_threads
                ),
                "device": "cache" if inference_reuse else (
                    (runner_report.get("execution_configuration") or {}).get("device") or "cpu"
                ),
            },
            "checkpoint_load": {"wall_seconds": model_initialization_seconds},
            "segmentation": {"wall_seconds": inference_seconds},
            "postprocessing": {
                "wall_seconds": max(0.0, runtime_seconds - process_wall_seconds),
            },
            "peak_rss_bytes": peak_rss_bytes,
            "cpu_time_seconds": float(runner_report.get("cpu_time_seconds", 0.0)),
            "execution_configuration": runner_report.get("execution_configuration"),
            "thread_count": int(
                (runner_report.get("execution_configuration") or {}).get("torch_num_threads")
                or cpu_threads
            )
            + fps_threads,
        }
        original_artifact = {
            "path": str(output_npz_final),
            "sha256": original_artifact_sha,
            "format": "npz",
            "schema": "tgnet_original_face_labels/v1",
            "source_mesh_sha256": source.source_sha256,
            "run_id": run_id,
            "corner_prediction_arrays_preserved": True,
        }
        postprocessing = {
            "stage": REGION_RECOVERY_STAGE,
            "version": REGION_RECOVERY_VERSION,
            "config": REGION_RECOVERY_CONFIG,
            "summary": geometry_review.summary,
            "v2_rollback_artifact": {
                "path": str(v2_path),
                "sha256": v2_sha,
                "schema": "tgnet_corrected_face_labels/v2",
                "stage": POSTPROCESSING_STAGE,
                "version": POSTPROCESSING_VERSION,
                "config": POSTPROCESSING_CONFIG,
                "review_artifact_path": str(v2_review_path),
                "review_artifact_sha256": v2_review_sha,
            },
            "review_artifact": {
                "path": str(review_path),
                "sha256": review_sha,
                "schema": "tgnet_correction_review_regions/v3",
            },
        }
        artifact = {
            "path": str(postprocessed_path),
            "sha256": postprocessed_sha,
            "format": "npz",
            "schema": "tgnet_corrected_face_labels/v3",
            "source_face_id_array": "source_face_ids",
            "face_instance_array": "face_instance_labels",
            "face_semantic_array": "face_semantic_labels",
            "corner_instance_array": "corner_instance_labels",
            "corner_semantic_array": "corner_semantic_labels",
            "original_face_instance_array": "original_face_instance_labels",
            "original_face_semantic_array": "original_face_semantic_labels",
            "changed_face_id_array": "changed_face_ids",
            "v2_face_instance_array": "v2_face_instance_labels",
            "v2_face_semantic_array": "v2_face_semantic_labels",
            "v2_changed_face_id_array": "v2_changed_face_ids",
            "v3_recovered_face_id_array": "v3_recovered_face_ids",
            "source_mesh_sha256": source.source_sha256,
            "checkpoint_bundle_sha256": runtime.checkpoint_bundle_sha256,
            "run_id": run_id,
            "original_artifact_sha256": original_artifact_sha,
            "original_artifact_path": str(output_npz_final),
            "v2_artifact_sha256": v2_sha,
            "v2_artifact_path": str(v2_path),
            "review_artifact_sha256": review_sha,
            "review_artifact_path": str(review_path),
            "inference_log": str(log_path),
        }
        prediction = ToothGroupNetworkPrediction(
            arch=arch,
            source_mesh=source,
            source_face_ids=source_face_ids,
            corner_semantic_labels=corner_semantic,
            corner_instance_labels=corner_instance,
            face_semantic_labels=face_semantic,
            face_instance_labels=face_instance,
            model_runtime=runtime,
            run_id=run_id,
            runtime_seconds=runtime_seconds,
            model_initialization_seconds=model_initialization_seconds,
            inference_seconds=inference_seconds,
            peak_rss_bytes=peak_rss_bytes,
            preprocessing={
                **pose,
                "source_mesh_sha256": source.source_sha256,
                "source_face_count": source.face_count,
                "source_corner_count": int(source.face_count * 3),
                "source_triangle_mapping": source.mapping_method,
                "prepared_obj_sha256": obj_sha,
                "prepared_obj_vertex_count": int(source.face_count * 3),
                "prepared_obj_face_count": source.face_count,
                "source_file_unchanged_sha256": source_sha_after,
            },
            artifact=artifact,
            original_artifact=original_artifact,
            postprocessing=postprocessing,
            stage_timings=stage_timings,
            inference_reuse=inference_reuse,
        )
        manifest = {
            "schema": "tgnet_inference_run/v3",
            "created_at": datetime.now(UTC).isoformat(),
            "run_id": run_id,
            "arch": arch,
            "source_mesh_path": str(source.path),
            "source_mesh_sha256": source.source_sha256,
            "source_mesh_sha256_after": source_sha_after,
            "model_source_revision": runtime.source_revision,
            "checkpoint_hashes": runtime.checkpoint_hashes,
            "checkpoint_bundle_sha256": runtime.checkpoint_bundle_sha256,
            "checkpoint_load_audit": runner_report.get("checkpoint_load_audit"),
            "randomness": runner_report.get("randomness"),
            "execution_configuration": runner_report.get("execution_configuration"),
            "preprocessing": prediction.preprocessing,
            "prediction_summary": prediction.summary,
            "original_artifact": prediction.original_artifact,
            "model_evidence_artifact": {
                "path": str(evidence_path),
                "sha256": evidence_sha,
                "format": "npz",
                "schema": "tgnet_native_soft_evidence/v1",
                "score_values": "unaltered native model logits, offsets, labels, and crop mappings",
                "source_mesh_sha256": source.source_sha256,
                "source_face_map": "sample vertex indices refer to prepared OBJ order; source corner i maps to face i // 3",
            },
            "postprocessing": prediction.postprocessing,
            "stage_timings": prediction.stage_timings,
            "inference_reuse": inference_reuse,
            "artifact": prediction.artifact,
        }
        _write_json_immutable(manifest_path, manifest)
        return prediction


def _run_inference_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> subprocess.CompletedProcess:
    with _INFERENCE_LOCK:
        with log_path.open("wb") as log:
            return subprocess.run(
                command,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=False,
            )


def _collapse_corner_labels(corner_labels: np.ndarray, face_count: int) -> np.ndarray:
    corners = np.asarray(corner_labels).reshape(face_count, 3)
    labels = np.full(face_count, UNCERTAIN_FACE_LABEL, dtype=np.int32)
    agreement = (corners[:, 0] == corners[:, 1]) & (corners[:, 1] == corners[:, 2])
    labels[agreement] = corners[agreement, 0]
    return labels


def _reuse_exact_inference(
    *,
    run_root: Path,
    arch: str,
    source_sha: str,
    source_face_count: int,
    obj_sha: str,
    runtime: ToothGroupNetworkRuntime,
    requested_device: str,
    prediction_path: Path,
    log_path: Path,
) -> dict | None:
    """Reuse native model output only for byte-identical input and pinned model evidence.

    Every case still gets its own postprocessing, artifacts, review record, and manifest.
    A missing or altered prior artifact simply takes the ordinary inference path.
    """
    root = run_root.parent.parent
    try:
        candidates = sorted(
            root.glob(f"*/toothgroupnet/{arch}.*.manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    for manifest_path in candidates:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("schema") != "tgnet_inference_run/v3"
                or manifest.get("arch") != arch
                or manifest.get("source_mesh_sha256") != source_sha
                or manifest.get("source_mesh_sha256_after") != source_sha
                or manifest.get("model_source_revision") != runtime.source_revision
                or manifest.get("checkpoint_bundle_sha256") != runtime.checkpoint_bundle_sha256
                or manifest.get("checkpoint_hashes") != runtime.checkpoint_hashes
                or (manifest.get("preprocessing") or {}).get("prepared_obj_sha256") != obj_sha
                or (manifest.get("execution_configuration") or {}).get("requested_device") != requested_device
                or (manifest.get("prediction_summary") or {}).get("face_mapping_status") != "verified"
            ):
                continue
            original = manifest.get("original_artifact") or {}
            evidence = manifest.get("model_evidence_artifact") or {}
            artifact = manifest.get("artifact") or {}
            if (
                original.get("schema") != "tgnet_original_face_labels/v1"
                or original.get("source_mesh_sha256") != source_sha
                or evidence.get("schema") != "tgnet_native_soft_evidence/v1"
                or evidence.get("source_mesh_sha256") != source_sha
                or artifact.get("source_mesh_sha256") != source_sha
            ):
                continue
            directory = manifest_path.parent.resolve()
            original_path = Path(str(original["path"]))
            evidence_path = Path(str(evidence["path"]))
            prior_log = Path(str(artifact["inference_log"]))
            if any(path.resolve().parent != directory for path in (original_path, evidence_path, prior_log)):
                continue
            if (
                sha256_file(original_path) != original.get("sha256")
                or sha256_file(evidence_path) != evidence.get("sha256")
                or not _runner_report(prior_log)
            ):
                continue
            with np.load(original_path, allow_pickle=False) as labels, np.load(
                evidence_path, allow_pickle=False
            ) as native:
                if not REQUIRED_NATIVE_EVIDENCE.issubset(native.files):
                    continue
                corner_semantic = np.asarray(labels["corner_semantic_labels"])
                corner_instance = np.asarray(labels["corner_instance_labels"])
                if corner_semantic.shape != (source_face_count * 3,) or corner_instance.shape != (
                    source_face_count * 3,
                ):
                    continue
                arrays = {
                    "corner_semantic": corner_semantic,
                    "corner_instance": corner_instance,
                    **{f"evidence__{key}": np.asarray(native[key]) for key in native.files},
                }
                if any(value.dtype == object or not np.isfinite(value).all() for value in arrays.values()):
                    continue
                np.savez_compressed(prediction_path, **arrays)
            shutil.copyfile(prior_log, log_path)
            return {
                "source_case_id": manifest_path.parent.parent.name,
                "source_run_id": manifest.get("run_id"),
                "source_manifest_sha256": sha256_file(manifest_path),
                "binding": "exact_source_sha256_prepared_obj_sha256_model_revision_checkpoint_bundle",
            }
        except (OSError, KeyError, ValueError, TypeError):
            prediction_path.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)
            continue
    return None


def _runner_report(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    marker = "TGNET_RESULT "
    rows = [line[len(marker) :] for line in text.splitlines() if line.startswith(marker)]
    if not rows:
        return {}
    return json.loads(rows[-1])


def _tail_text(path: Path, max_chars: int = 1800) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
    except OSError:
        return ""


def _write_json_immutable(path: Path, value: dict) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ToothGroupNetworkInferenceError(f"Refusing to overwrite existing run manifest {path}")
        return
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
