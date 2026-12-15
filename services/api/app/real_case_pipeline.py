"""Real-case segmentation paths for uploaded scans.

Never loads fixture geometry. Failures are returned as honest diagnostic states.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from adapters.toothgroupnet.adapter import (
    ToothGroupNetworkAdapter,
    ToothGroupNetworkInferenceError,
)
from adapters.toothgroupnet.contract import (
    ToothGroupNetworkUnavailable,
)
from adapters.toothgroupnet.contract import (
    load_runtime as load_toothgroupnet_runtime,
)
from adapters.toothgroupnet.gingiva_segmentation import build_gingiva_segmentation
from adapters.toothgroupnet.preprocessing import (
    ToothGroupNetworkInputError,
    TriangleSourceMesh,
    exact_source_face_subset_indices,
    load_triangle_source_mesh,
)
from domain.tooth.identification import ArchType
from domain.tooth.segmentation_proof import (
    InferenceProofState,
    build_review_instance,
    build_segmentation_contract,
)
from engines.arrangement.anatomical_intelligence import (
    build_anatomical_intelligence_summary,
    serialize_arch_measurements,
    serialize_identified_tooth,
)
from engines.arrangement.arch_analysis import ArchAnalysisEngine, ArchAnalysisError
from engines.arrangement.identification import ToothIdentificationEngine
from engines.segmentation.fv01_probe import run_fv01_probe
from engines.segmentation.onnx_engine import OnnxSegmentationEngine

from app.pipeline_diagnostics import (
    CasePipelineDiagnostic,
    PipelineState,
    _diagnostic,
    _diagnostic_from_result,
)
from app.processing_modes import ProcessingMode, require_real_case_mode, selected_screen2_backend
from app.segmentation_config import SegmentationConfigurationError, load_segmentation_configuration
from app.segmentation_runtime import assess_segmentation_runtime, inspect_uploaded_mesh
from app.store import case_store
from app.toothinstancenet_configuration import (
    ToothInstanceNetConfigurationError,
    load_toothinstancenet_engine,
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_context(
    *,
    binding: dict,
    arch: ArchType,
    mesh: Path,
    source_sha: str | None,
    assessment: dict,
) -> dict:
    preprocessing = None
    if source_sha and mesh.is_file():
        preprocessing = inspect_uploaded_mesh(mesh, arch=arch.value, source_sha256=source_sha)
    return {
        **binding,
        "arch": arch.value,
        "backend": assessment.get("backend"),
        "runtime": assessment,
        "runtime_blocker": assessment.get("blocker"),
        "recoverable": assessment.get("recoverable"),
        "preprocessing": preprocessing,
        "limitations": (
            "Segmentation did not produce clinical tooth instances.",
        )
        if assessment.get("capability") != "ready"
        else (),
    }


def _confirmed_trim_model_input(
    case_id: str | None,
    arch: ArchType,
    source_path: Path,
    source_sha: str,
) -> tuple[Path, TriangleSourceMesh, np.ndarray] | None:
    if not case_id:
        return None
    case = case_store.get(case_id)
    if case is None:
        return None
    artifact = next(
        (
            item
            for item in case.intake_artifacts
            if item.get("arch", {}).get("arch") == arch.value
        ),
        None,
    )
    preparation = artifact.get("preparation") if artifact else None
    if not isinstance(preparation, dict) or preparation.get("source_sha256") != source_sha:
        return None
    operations = preparation.get("operations") or []
    trims = [item for item in operations if item.get("operation") == "trim"]
    if not trims or trims[-1].get("doctor_confirmed_trim") is not True:
        return None
    active = preparation.get("active") or {}
    prepared_path = Path(str(active.get("output_path") or ""))
    if (
        not prepared_path.is_file()
        or not active.get("output_sha256")
        or _sha256_file(prepared_path) != active.get("output_sha256")
    ):
        raise ToothGroupNetworkInputError(
            "The confirmed trim artifact is missing or no longer matches its saved hash."
        )
    source = load_triangle_source_mesh(source_path)
    prepared = load_triangle_source_mesh(prepared_path)
    face_mapping = exact_source_face_subset_indices(source.corners, prepared.corners)
    return prepared_path, source, face_mapping


def _with_segmentation_contract(diagnostic: CasePipelineDiagnostic) -> CasePipelineDiagnostic:
    """Attach the FV-01 contract. Does not hash checkpoints on the request path."""
    probe = run_fv01_probe(hash_checkpoint=False)
    notes = " ".join(diagnostic.notes).lower()
    if "inference failed" in notes:
        inference_status = InferenceProofState.INFERENCE_FAILED.value
    elif diagnostic.tooth_instance_count and diagnostic.fixture is False:
        inference_status = InferenceProofState.INFERENCE_READY.value
    else:
        inference_status = probe["primary_state"]
    review_rows = []
    for tooth in diagnostic.tooth_instances:
        confidence_available = bool(tooth.get("confidence_available"))
        centroid = tooth.get("centroid")
        review_rows.append(
            build_review_instance(
                tooth_ref=str(tooth.get("tooth_ref") or ""),
                arch=str(tooth.get("arch") or diagnostic.arch or ""),
                source_mesh_hash=diagnostic.source_mesh_sha256,
                model_label=tooth.get("semantic_label"),
                confidence=tooth.get("confidence") if confidence_available else None,
                confidence_available=confidence_available,
                fdi=None,
                fdi_authoritative=False,
                vertex_count=len(tooth.get("vertices") or ()),
                face_count=len(tooth.get("faces") or ()),
                centroid=tuple(centroid) if centroid else None,
            )
        )
    limitations = tuple(diagnostic.limitations) + (
        "clinical_accuracy_claim=false.",
        "FDI is not assigned from seven-class labels.",
        "Output class is ENGINEERING_OUTPUT until a reviewed clinical metric exists.",
    )
    contract = build_segmentation_contract(
        case_id=diagnostic.case_id,
        job_id=diagnostic.job_id,
        case_input_hash=diagnostic.input_hash,
        source_mesh_hash=diagnostic.source_mesh_sha256,
        arch=diagnostic.arch,
        model_name=diagnostic.model_name,
        model_version=diagnostic.model_version,
        checkpoint_sha256=(diagnostic.runtime or {}).get("checkpoint_bundle_sha256"),
        backend=diagnostic.backend,
        algorithm_version=diagnostic.model_version or "toothinstancenet-segmentation",
        inference_status=inference_status,
        instances=review_rows,
        truth_state=diagnostic.segmentation_truth_state or "not_available",
        limitations=limitations,
        provenance=diagnostic.provenance,
        created_at=datetime.now(UTC).isoformat(),
        fixture=False,
        clinical_accuracy_claim=False,
        fdi_authoritative=False,
        timings_ms=diagnostic.timings_ms,
    )
    contract["environment_probe_state"] = probe["primary_state"]
    contract["inference_can_execute"] = probe["inference_can_execute"]
    return CasePipelineDiagnostic(**{**diagnostic.__dict__, "segmentation_contract": contract})


def _verified_keep_all_diagnostic(
    mesh: Path,
    arch: ArchType,
    started: float,
    context: dict,
) -> CasePipelineDiagnostic | None:
    """Use the verified Kaggle labels when this upload is that exact scan pair.

    Any other file returns None and the caller keeps the runtime failure.
    A matching scan whose artifact cannot be bound also returns None: no
    invented labels, and no change to the unavailable result.
    """
    from app.kaggle_keep_all_import import (
        KaggleKeepAllImportError,
        verified_result_for_matching_upload,
    )

    try:
        payload = verified_result_for_matching_upload(arch.value, mesh)
    except KaggleKeepAllImportError:
        return None
    if payload is None:
        return None
    overridden = {"backend", "runtime_blocker", "recoverable", "limitations", "source_kind"}
    return _diagnostic(
        PipelineState.IDENTIFICATION_INCOMPLETE,
        started,
        source_kind="uploaded_real_case",
        tooth_instance_count=payload["tooth_instance_count"],
        identified_teeth=0,
        uncertain_teeth=payload["uncertain_teeth"],
        unidentified_teeth=payload["unidentified_teeth"],
        fdi_assignments=tuple((int(item[0]), None) for item in payload["fdi_assignments"]),
        tooth_instances=tuple(payload["tooth_instances"]),
        segmentation_truth_state="requires_review",
        model_name=payload["model_name"],
        model_version=payload["model_version"],
        backend="verified_kaggle_keep_all",
        notes=tuple(payload["notes"]),
        limitations=(
            "Local ToothInstanceNet inference did not run on this workstation.",
            "Labels are the verified seven-class Kaggle output for this exact scan.",
            "FDI was not assigned.",
            "clinical_accuracy_claim=false.",
        ),
        crown_representation=payload["crown_representation"],
        import_origin=payload["import_origin"],
        runtime_blocker=None,
        recoverable=False,
        **{key: value for key, value in context.items() if key not in overridden},
    )


def process_real_uploaded_arch(
    mesh_path: str,
    arch: ArchType,
    *,
    case_id: str | None = None,
    job_id: str | None = None,
    input_hash: str | None = None,
) -> CasePipelineDiagnostic:
    """Process a real uploaded mesh and stamp an explicit segmentation contract."""
    diagnostic = _segment_real_uploaded_arch(
        mesh_path,
        arch,
        case_id=case_id,
        job_id=job_id,
        input_hash=input_hash,
    )
    return _with_segmentation_contract(diagnostic)


def _segment_real_uploaded_arch(
    mesh_path: str,
    arch: ArchType,
    *,
    case_id: str | None = None,
    job_id: str | None = None,
    input_hash: str | None = None,
) -> CasePipelineDiagnostic:
    """Process a real uploaded mesh. Fixture backends are rejected at the boundary."""
    require_real_case_mode()
    started = perf_counter()
    mesh = Path(mesh_path)
    binding = {
        "processing_mode": ProcessingMode.REAL_CASE.value,
        "case_id": case_id,
        "job_id": job_id,
        "input_hash": input_hash,
        "source_mesh_path": str(mesh),
        "fixture": False,
        "source_kind": "uploaded_real_case",
    }
    if not mesh.is_file():
        return _diagnostic(
            PipelineState.SEGMENTATION_FAILED,
            started,
            failures=(f"Uploaded mesh is missing: {mesh_path}",),
            segmentation_truth_state="failed",
            arch=arch.value,
            **binding,
        )
    source_sha = _sha256_file(mesh)
    binding["source_mesh_sha256"] = source_sha
    backend = selected_screen2_backend()
    if backend == "toothgroupnet":
        try:
            tgnet_runtime = load_toothgroupnet_runtime()
            assessment = {
                "backend": "toothgroupnet",
                "capability": "ready",
                "device": "cpu",
                "model_name": "ToothGroupNetwork FinalModel",
                "model_source_revision": tgnet_runtime.source_revision,
                "checkpoint_bundle_sha256": tgnet_runtime.checkpoint_bundle_sha256,
                "runtime_reason": None,
                "blocker": None,
                "recoverable": False,
            }
        except ToothGroupNetworkUnavailable as error:
            assessment = {
                "backend": "toothgroupnet",
                "capability": "not_available",
                "device": "cpu",
                "runtime_reason": "model_missing",
                "blocker": str(error),
                "recoverable": True,
            }
            context = _source_context(
                binding=binding, arch=arch, mesh=mesh, source_sha=source_sha, assessment=assessment
            )
            return _diagnostic(
                PipelineState.MODEL_UNAVAILABLE,
                started,
                failures=(str(error),),
                notes=(
                    "Official ToothGroupNetwork runtime is unavailable; "
                    "no saved-label or fixture substitution was used.",
                ),
                model_name="ToothGroupNetwork FinalModel",
                model_version="challenge_branch:" + "f184332d358af44dd5f96585020a6aa1d6aeb1ca",
                segmentation_truth_state="not_available",
                **context,
            )
    else:
        tgnet_runtime = None
        assessment = assess_segmentation_runtime()
    context = _source_context(
        binding=binding, arch=arch, mesh=mesh, source_sha=source_sha, assessment=assessment
    )

    if backend == "toothgroupnet":
        try:
            from app.segmentation_runs import store_dir

            run_dir = store_dir(case_id or "unbound") / "toothgroupnet"
            model_mesh = mesh
            source_mesh = None
            model_input_source_face_ids = None
            trimmed_input = _confirmed_trim_model_input(case_id, arch, mesh, source_sha)
            if trimmed_input is not None:
                model_mesh, source_mesh, model_input_source_face_ids = trimmed_input
            prediction = ToothGroupNetworkAdapter(tgnet_runtime).segment(
                model_mesh, arch.value, output_dir=run_dir
            )
        except ToothGroupNetworkInputError as error:
            return _diagnostic(
                PipelineState.SEGMENTATION_FAILED,
                started,
                failures=(str(error),),
                notes=(
                    "The source mesh could not be mapped to TGNet input triangles without "
                    "ambiguity. No labels were emitted.",
                ),
                model_name="ToothGroupNetwork FinalModel",
                model_version=f"challenge_branch:{tgnet_runtime.source_revision}",
                segmentation_truth_state="failed",
                runtime_reason="unsupported_scan",
                **{
                    **context,
                    "limitations": (
                        "No inference output was persisted because source-face correspondence "
                        "was not established.",
                    ),
                },
            )
        except ToothGroupNetworkUnavailable as error:
            return _diagnostic(
                PipelineState.MODEL_UNAVAILABLE,
                started,
                failures=(str(error),),
                notes=(
                    "Official ToothGroupNetwork runtime is unavailable; "
                    "saved labels were not used as a substitute.",
                ),
                model_name="ToothGroupNetwork FinalModel",
                model_version=f"challenge_branch:{tgnet_runtime.source_revision}",
                segmentation_truth_state="not_available",
                runtime_reason="model_missing",
                **context,
            )
        except ToothGroupNetworkInferenceError as error:
            return _diagnostic(
                PipelineState.SEGMENTATION_FAILED,
                started,
                failures=(str(error),),
                notes=(
                    "Official ToothGroupNetwork inference failed. "
                    "No saved-label or fixture substitution was used.",
                ),
                model_name="ToothGroupNetwork FinalModel",
                model_version=f"challenge_branch:{tgnet_runtime.source_revision}",
                segmentation_truth_state="failed",
                runtime_reason="inference_failure",
                **{
                    **context,
                    "limitations": (
                        "No tooth counts are reported as results for a failed model run.",
                    ),
                },
            )
        except Exception as error:  # noqa: BLE001 - real model boundary fails closed
            return _diagnostic(
                PipelineState.SEGMENTATION_FAILED,
                started,
                failures=(f"{type(error).__name__}: {error}",),
                notes=("Official ToothGroupNetwork inference failed. No fallback was used.",),
                model_name="ToothGroupNetwork FinalModel",
                model_version=f"challenge_branch:{tgnet_runtime.source_revision}",
                segmentation_truth_state="failed",
                runtime_reason="inference_failure",
                **context,
            )
        try:
            return _toothgroupnet_diagnostic(
                prediction,
                started,
                context,
                source_mesh=source_mesh,
                model_input_source_face_ids=model_input_source_face_ids,
            )
        except (ToothGroupNetworkInputError, OSError) as error:
            return _diagnostic(
                PipelineState.SEGMENTATION_FAILED,
                started,
                failures=(str(error),),
                notes=(
                    "Trimmed labels could not be safely mapped to the original scan. "
                    "No result was published.",
                ),
                model_name="ToothGroupNetwork FinalModel",
                model_version=f"challenge_branch:{tgnet_runtime.source_revision}",
                segmentation_truth_state="failed",
                runtime_reason="source_face_mapping_failed",
                **{
                    **context,
                    "limitations": (
                        "The upload remains unchanged; no segmentation result was accepted.",
                    ),
                },
            )

    if backend == "toothinstancenet":
        try:
            result = load_toothinstancenet_engine(arch).segment(str(mesh))
        except ToothInstanceNetConfigurationError as error:
            verified = _verified_keep_all_diagnostic(mesh, arch, started, context)
            if verified is not None:
                return verified
            blocked = assessment.get("capability") == "blocked_by_environment"
            blocker = assessment.get("blocker") or str(error)
            state = (
                PipelineState.BLOCKED_BY_ENVIRONMENT
                if blocked
                else PipelineState.MODEL_UNAVAILABLE
            )
            return _diagnostic(
                state,
                started,
                failures=(blocker, str(error)),
                notes=(
                    "Real ToothInstanceNet is not configured or unavailable. "
                    "No fixture substitution was performed.",
                ),
                model_name="toothinstancenet",
                segmentation_truth_state=(
                    "blocked_by_environment" if blocked else "not_available"
                ),
                **context,
            )
        except Exception as error:  # noqa: BLE001 - runtime boundary
            return _diagnostic(
                PipelineState.SEGMENTATION_FAILED,
                started,
                failures=(str(error),),
                notes=("Real ToothInstanceNet inference failed. No fixture substitution.",),
                model_name="toothinstancenet",
                segmentation_truth_state="failed",
                **{
                    **context,
                    "limitations": (
                        "Tooth instance counts are not clinical results for a failed run.",
                    ),
                },
            )
        diagnostic = _diagnostic_from_result(result, started, source_kind="uploaded_real_case")
        return CasePipelineDiagnostic(
            **{
                **diagnostic.__dict__,
                **context,
                "fixture": False,
                "segmentation_truth_state": "requires_review",
                "runtime_blocker": None,
                "limitations": (
                    "Model class labels are not verified clinical FDI.",
                ),
                "model_name": result.segmentation.metadata.model_name,
                "model_version": result.segmentation.metadata.model_version,
            }
        )

    try:
        configuration = load_segmentation_configuration()
    except SegmentationConfigurationError as error:
        verified = _verified_keep_all_diagnostic(mesh, arch, started, context)
        if verified is not None:
            return verified
        blocked = assessment.get("capability") == "blocked_by_environment"
        failure = str(error)
        if blocked and assessment.get("blocker"):
            failure = str(assessment["blocker"])
            if "No fixture fallback" not in failure:
                failure = f"{failure} No fixture fallback is used."
        return _diagnostic(
            PipelineState.MODEL_UNAVAILABLE,
            started,
            failures=(failure,),
            notes=("Real segmentation model unavailable. No fixture substitution.",),
            model_name="onnx" if backend != "toothinstancenet" else backend,
            segmentation_truth_state="blocked_by_environment" if blocked else "not_available",
            **context,
        )

    try:
        segmented = OnnxSegmentationEngine(adapter=configuration.adapter()).segment(str(mesh))
    except Exception as error:  # noqa: BLE001
        return _diagnostic(
            PipelineState.SEGMENTATION_FAILED,
            started,
            failures=(str(error),),
            model_name="onnx",
            segmentation_truth_state="failed",
            **{
                **context,
                "limitations": (
                    "Tooth instance counts are not clinical results for a failed run.",
                ),
            },
        )

    segmentation_ms = (perf_counter() - started) * 1000
    identification = ToothIdentificationEngine().identify(segmented, arch)
    scores = [item.confidence.score for item in identification.teeth]
    tooth_instances = tuple(
        {**serialize_identified_tooth(tooth), "arch": arch.value}
        for tooth in identification.teeth
    )


    base = {
        **context,
        "segmentation_truth_state": "requires_review",
        "runtime_blocker": None,
        "limitations": ("ONNX class output is not verified clinical FDI.",),
        "segmentation_runtime_ms": segmentation_ms,
        "tooth_instance_count": len(segmented.instances),
        "identification_confidence": sum(scores) / len(scores) if scores else None,
        "identified_teeth": len(identification.identified),
        "uncertain_teeth": len(identification.uncertain),
        "unidentified_teeth": len(identification.unidentified),
        "tooth_instances": tooth_instances,
        "provenance": identification.provenance.value,
        "experimental": True,
        "fdi_assignments": tuple(
            (tooth.instance.instance_id, tooth.identity.number if tooth.identity else None)
            for tooth in identification.teeth
        ),
        "model_name": segmented.metadata.model_name,
        "model_version": segmented.metadata.model_version,
    }
    if identification.uncertain or identification.unidentified:
        summary = build_anatomical_intelligence_summary(
            identification=identification,
            arch_measurements=None,
        )
        return _diagnostic(
            PipelineState.IDENTIFICATION_INCOMPLETE,
            started,
            **base,
            failures=("Identification is incomplete; planning is blocked.",),
            anatomical_intelligence=summary.payload(),
        )
    try:
        arch_measurements = ArchAnalysisEngine().analyze(identification)
    except ArchAnalysisError as error:
        summary = build_anatomical_intelligence_summary(
            identification=identification,
            arch_measurements=None,
        )
        return _diagnostic(
            PipelineState.IDENTIFICATION_INCOMPLETE,
            started,
            **base,
            failures=(str(error),),
            anatomical_intelligence=summary.payload(),
        )
    summary = build_anatomical_intelligence_summary(
        identification=identification,
        arch_measurements=arch_measurements,
    )
    return _diagnostic(
        PipelineState.PLANNING_READY,
        started,
        **base,
        arch_analysis_available=True,
        arch_measurements=serialize_arch_measurements(arch_measurements),
        anatomical_intelligence=summary.payload(),
        notes=(
            "Segmentation and geometric identification completed for the uploaded mesh. "
            "No fixture substitution.",
        ),
    )


def _toothgroupnet_diagnostic(
    prediction,
    started: float,
    context: dict,
    *,
    source_mesh: TriangleSourceMesh | None = None,
    model_input_source_face_ids: np.ndarray | None = None,
) -> CasePipelineDiagnostic:
    """Convert TGNet hard labels into review meshes while keeping source-face IDs."""
    model_corners = np.asarray(prediction.source_mesh.corners, dtype=np.float32)
    model_face_instances = np.asarray(prediction.face_instance_labels, dtype=np.int32)
    model_face_semantics = np.asarray(prediction.face_semantic_labels, dtype=np.int32)
    source_mesh = source_mesh or prediction.source_mesh
    corners = np.asarray(source_mesh.corners, dtype=np.float32)
    labels_artifact = {
        "path": prediction.artifact.get("path"),
        "sha256": prediction.artifact.get("sha256"),
        "schema": prediction.artifact.get("schema"),
        "source_face_id_array": prediction.artifact.get("source_face_id_array"),
        "face_instance_array": prediction.artifact.get("face_instance_array"),
        "face_semantic_array": prediction.artifact.get("face_semantic_array"),
    }
    if model_input_source_face_ids is None:
        source_face_ids = np.asarray(prediction.source_face_ids, dtype=np.int64)
        face_instances = model_face_instances
        face_semantics = model_face_semantics
    else:
        model_to_source = np.asarray(model_input_source_face_ids, dtype=np.int64)
        model_face_ids = np.asarray(prediction.source_face_ids, dtype=np.int64)
        if (
            model_to_source.shape != (len(model_corners),)
            or model_face_ids.shape != model_to_source.shape
            or not np.array_equal(
                model_face_ids, np.arange(len(model_to_source), dtype=np.int64)
            )
            or model_face_ids.shape != model_face_instances.shape
            or model_face_semantics.shape != model_face_instances.shape
            or (
                len(model_to_source)
                and (model_to_source.min() < 0 or model_to_source.max() >= len(corners))
            )
            or len(np.unique(model_to_source)) != len(model_to_source)
            or (
                len(model_face_ids)
                and (model_face_ids.min() < 0 or model_face_ids.max() >= len(model_to_source))
            )
        ):
            raise ToothGroupNetworkInputError(
                "The confirmed trim labels could not be aligned to unique original scan faces."
            )
        source_face_ids = model_to_source[model_face_ids]
        if len(np.unique(source_face_ids)) != len(source_face_ids):
            raise ToothGroupNetworkInputError(
                "The confirmed trim maps multiple model labels to the same original scan face."
            )
        face_instances = np.full(len(corners), -1, dtype=np.int32)
        face_semantics = np.full(len(corners), -1, dtype=np.int32)
        face_instances[source_face_ids] = model_face_instances
        face_semantics[source_face_ids] = model_face_semantics
        original_artifact = dict(labels_artifact)
        original_artifact["source_mesh_sha256"] = prediction.source_mesh.source_sha256
        run_id = str(getattr(prediction, "run_id", "tgnet"))
        output_path = Path(str(prediction.artifact.get("path") or source_mesh.path)).with_name(
            f"{run_id}.source-aligned-labels.npz"
        )
        partial_path = output_path.with_name(f"{output_path.name}.partial")
        try:
            with partial_path.open("wb") as output:
                np.savez_compressed(
                    output,
                    source_face_ids=np.arange(len(corners), dtype=np.int64),
                    face_instance_labels=face_instances,
                    face_semantic_labels=face_semantics,
                    model_input_source_face_ids=model_to_source,
                )
            partial_path.replace(output_path)
        finally:
            partial_path.unlink(missing_ok=True)
        labels_artifact = {
            "path": str(output_path),
            "sha256": _sha256_file(output_path),
            "format": "npz",
            "schema": "tgnet_source_aligned_face_labels/v1",
            "source_face_id_array": "source_face_ids",
            "face_instance_array": "face_instance_labels",
            "face_semantic_array": "face_semantic_labels",
            "source_mesh_sha256": source_mesh.source_sha256,
            "model_input_source_face_ids": model_to_source.tolist(),
            "model_prediction_artifact": original_artifact,
        }
    gingiva_segmentation = build_gingiva_segmentation(
        arch=prediction.arch,
        source_mesh_sha256=source_mesh.source_sha256,
        corners=corners,
        source_face_ids=source_face_ids
        if model_input_source_face_ids is None
        else np.arange(len(corners), dtype=np.int64),
        face_instance_labels=face_instances,
        face_semantic_labels=face_semantics,
    )
    gingiva_segmentation["labels_artifact"] = {
        key: value for key, value in labels_artifact.items() if value is not None
    }
    if model_input_source_face_ids is not None:
        gingiva_segmentation["model_input_coverage"] = {
            "mapping": "verified_exact_triangle_subset",
            "model_input_face_count": len(model_input_source_face_ids),
            "source_face_count": len(corners),
            "excluded_source_face_count": len(corners) - len(model_input_source_face_ids),
            "excluded_faces_label": -1,
        }
    teeth: list[dict] = []
    for instance_id in prediction.tooth_instance_ids:
        tooth_source_face_ids = np.flatnonzero(face_instances == instance_id).astype(np.int64)
        triangles = corners[tooth_source_face_ids]
        points = triangles.reshape(-1, 3)
        # STL repeats corners per face. Dedup only this display mesh; its faces retain
        # the parallel source_face_indices array and no original source is modified.
        vertices, inverse = np.unique(points, axis=0, return_inverse=True)
        local_faces = inverse.reshape(-1, 3)
        semantic_values = np.unique(face_semantics[tooth_source_face_ids])
        semantic_label = (
            int(semantic_values[0])
            if len(semantic_values) == 1 and int(semantic_values[0]) >= 0
            else None
        )
        teeth.append(
            {
                "instance_id": int(instance_id),
                "arch_instance_id": int(instance_id),
                "tooth_ref": f"tgnet:{prediction.arch}:instance:{instance_id}",
                "fdi_number": None,
                "semantic_label": semantic_label,
                "planning_mode": "semantic_only_experimental",
                "arch": prediction.arch,
                "vertices": vertices.tolist(),
                "faces": local_faces.tolist(),
                "source_face_indices": tooth_source_face_ids.tolist(),
                "centroid": points.mean(axis=0).tolist(),
                "confidence": 0.0,
                "confidence_available": False,
                "identification_status": "not_established",
                "identification_reasons": (
                    "TGNet instance label; no FDI identity was inferred from the semantic class.",
                ),
                "landmarks": None,
                "coordinate_system": None,
                "movement_reference_frame": None,
                "anatomy_extent": "crown_only_stl",
                "provenance": "experimental",
                "fixture": False,
                "experimental": True,
            }
        )

    summary = dict(prediction.summary)
    if model_input_source_face_ids is not None:
        summary.update(
            source_mesh_sha256=source_mesh.source_sha256,
            source_face_count=len(corners),
            model_input_face_count=len(model_input_source_face_ids),
            mapped_face_count=len(model_input_source_face_ids),
            excluded_source_face_count=len(corners) - len(model_input_source_face_ids),
            source_face_mapping="verified_exact_triangle_subset",
        )
    stage_timings = getattr(prediction, "stage_timings", {}) or {}
    execution_configuration = stage_timings.get("execution_configuration") or {}
    device = stage_timings.get("device") or execution_configuration.get("device") or "cpu"
    cuda_device = stage_timings.get("cuda_device")
    peak_gpu_memory_bytes = stage_timings.get("peak_gpu_memory_bytes")
    peak_gpu_reserved_bytes = stage_timings.get("peak_gpu_reserved_bytes")
    runtime = {
        "backend": "toothgroupnet",
        "device": device,
        "provider": "Verified saved native inference" if device == "cache" else (
            "PyTorch CUDA" if device == "cuda" else "PyTorch CPU"
        ),
        "inference_reuse": stage_timings.get("inference_reuse"),
        "source_execution_device": stage_timings.get("source_execution_device"),
        "cuda_available": None if device == "cache" else execution_configuration.get("cuda_available"),
        "cuda_version": execution_configuration.get("torch_cuda_version"),
        "cuda_device": cuda_device,
        "cuda_fallback_reason": stage_timings.get("cuda_fallback_reason"),
        "inference_batch_size": stage_timings.get("inference_batch_size"),
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "peak_gpu_reserved_bytes": peak_gpu_reserved_bytes,
        "runtime_reason": None,
        "model_name": "ToothGroupNetwork FinalModel",
        "model_source_revision": prediction.model_runtime.source_revision,
        "checkpoint_hashes": prediction.model_runtime.checkpoint_hashes,
        "checkpoint_bundle_sha256": prediction.model_runtime.checkpoint_bundle_sha256,
        "runtime_seconds": prediction.runtime_seconds,
        "postprocessing_seconds": prediction.postprocessing["summary"]["runtime_seconds"],
        "peak_rss_bytes": prediction.peak_rss_bytes,
    }
    timings = {
        "model_initialization_ms": prediction.model_initialization_seconds * 1000,
        "inference_ms": prediction.inference_seconds * 1000,
        "postprocessing_ms": prediction.postprocessing["summary"]["runtime_seconds"] * 1000,
        "end_to_end_arch_ms": prediction.runtime_seconds * 1000,
    }
    limitations = (
        "TGNet hard-label output is a machine prediction and requires human review.",
        "TGNet semantic classes are retained as model semantics; no FDI identity is assigned.",
        "TGNet does not expose calibrated per-face confidence in this inference path.",
        "TGNet v3 evaluates enclosed uncertain regions using original corner votes, the v2 "
        "perimeter, and source-surface continuity. Disconnected regions retain their "
        "source-face IDs for review.",
        "S4 gingiva labels use TGNet label-0 faces with exact source mapping; "
        "topology diagnostics do not relabel or repair faces.",
        "No clinical accuracy claim is made; this result is not clinically accepted.",
    )
    values = dict(context)
    values.update(
        state=PipelineState.IDENTIFICATION_INCOMPLETE,
        source_kind="uploaded_real_case",
        segmentation_runtime_ms=prediction.inference_seconds * 1000,
        total_runtime_ms=(perf_counter() - started) * 1000,
        tooth_instance_count=len(teeth),
        identification_confidence=None,
        identified_teeth=0,
        uncertain_teeth=len(teeth),
        unidentified_teeth=len(teeth),
        validation_findings=(
            "Model-predicted tooth instances require review.",
            "FDI identity is not established by the TGNet semantic labels.",
        ),
        failures=(),
        arch_analysis_available=False,
        notes=(
            "Genuine ToothGroupNetwork FinalModel inference ran on this uploaded arch.",
            "Per-corner labels and both correction stages are linked to the original "
            "source triangles.",
            "Model output remains experimental and requires review before any acceptance.",
        ),
        provenance="experimental",
        model_name="ToothGroupNetwork FinalModel",
        model_version=f"challenge_branch:{prediction.model_runtime.source_revision}",
        fixture=False,
        experimental=True,
        fdi_assignments=tuple((int(tooth["instance_id"]), None) for tooth in teeth),
        tooth_instances=tuple(teeth),
        processing_mode="real_case",
        source_mesh_sha256=source_mesh.source_sha256,
        arch=prediction.arch,
        backend="toothgroupnet",
        segmentation_truth_state="requires_review",
        runtime_blocker=None,
        recoverable=False,
        preprocessing=prediction.preprocessing,
        runtime=runtime,
        limitations=limitations,
        timings_ms=timings,
        segmentation_summary=summary,
        segmentation_artifact=(
            labels_artifact if model_input_source_face_ids is not None else prediction.artifact
        ),
        gingiva_segmentation=gingiva_segmentation,
    )
    return CasePipelineDiagnostic(**values)
