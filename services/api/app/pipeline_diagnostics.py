"""Engineering-only diagnostics for uploaded-case processing; no fixture fallback."""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter

from domain.tooth.identification import ArchType
from engines.arrangement.anatomical_intelligence import (
    build_anatomical_intelligence_summary,
    serialize_arch_measurements,
    serialize_identified_tooth,
)
from engines.arrangement.arch_analysis import ArchAnalysisEngine, ArchAnalysisError

from app.toothinstancenet_configuration import (
    ToothInstanceNetConfigurationError,
    load_validated_fixture_result,
    selected_backend,
)


class PipelineState(StrEnum):
    MODEL_UNAVAILABLE = "model_unavailable"
    BLOCKED_BY_ENVIRONMENT = "blocked_by_environment"
    SEGMENTATION_FAILED = "segmentation_failed"
    IDENTIFICATION_INCOMPLETE = "identification_incomplete"
    PLANNING_UNAVAILABLE = "planning_unavailable"
    PLANNING_READY = "planning_ready"


@dataclass(frozen=True)
class CasePipelineDiagnostic:
    state: PipelineState
    source_kind: str
    segmentation_runtime_ms: float | None
    total_runtime_ms: float
    tooth_instance_count: int
    identification_confidence: float | None
    identified_teeth: int
    uncertain_teeth: int
    unidentified_teeth: int
    validation_findings: tuple[str, ...]
    failures: tuple[str, ...]
    arch_analysis_available: bool
    notes: tuple[str, ...]
    provenance: str = "experimental"
    fixture: bool = False
    experimental: bool = True
    fdi_assignments: tuple[tuple[int, int | None], ...] = ()
    duplicate_fdi_numbers: tuple[int, ...] = ()
    missing_fdi_numbers: tuple[int, ...] = ()
    excluded_fragment_count: int = 0
    tooth_instances: tuple[dict, ...] = ()
    arch_measurements: dict | None = None
    anatomical_intelligence: dict | None = None
    # WP-01 provenance binding — present on real uploads; absent on legacy calls.
    processing_mode: str | None = None
    case_id: str | None = None
    job_id: str | None = None
    input_hash: str | None = None
    source_mesh_path: str | None = None
    source_mesh_sha256: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    arch: str | None = None
    backend: str | None = None
    segmentation_truth_state: str | None = None
    runtime_blocker: str | None = None
    recoverable: bool | None = None
    preprocessing: dict | None = None
    runtime: dict | None = None
    limitations: tuple[str, ...] = ()
    segmentation_contract: dict | None = None
    timings_ms: dict | None = None
    crown_representation: dict | None = None
    import_origin: dict | None = None
    segmentation_summary: dict | None = None
    segmentation_artifact: dict | None = None
    gingiva_segmentation: dict | None = None

    def payload(self) -> dict:
        data = {**asdict(self), "state": self.state.value}
        if data.get("crown_representation") is None:
            data.pop("crown_representation", None)
        if data.get("import_origin") is None:
            data.pop("import_origin", None)
        runtime_reason = None
        if isinstance(self.runtime, dict):
            runtime_reason = self.runtime.get("runtime_reason")
        status, message, retryable = doctor_facing(
            self.state,
            self.segmentation_truth_state,
            self.tooth_instance_count,
            runtime_reason if isinstance(runtime_reason, str) else None,
        )
        data["doctor_status"] = status
        data["doctor_message"] = message
        data["retry_available"] = retryable
        data["runtime_reason"] = runtime_reason if isinstance(runtime_reason, str) else None
        return data


_UNCHANGED = "The prepared scan was not changed."
DOCTOR_RUNTIME_MESSAGES = {
    "model_missing": (
        "Tooth segmentation cannot run on this workstation. "
        "The segmentation model is not installed. " + _UNCHANGED
    ),
    "checkpoint_incompatible": (
        "Tooth segmentation cannot run on this workstation. "
        "The installed model does not match this program. " + _UNCHANGED
    ),
    "pytorch_missing": (
        "Tooth segmentation cannot run on this workstation. "
        "Required segmentation software is not installed. " + _UNCHANGED
    ),
    "cuda_unavailable": (
        "Tooth segmentation cannot run on this workstation. "
        "The graphics processor is not available. " + _UNCHANGED
    ),
    "nvidia_driver_failure": (
        "Tooth segmentation cannot run on this workstation. "
        "The graphics driver is not running. " + _UNCHANGED
    ),
    "custom_operator_unavailable": (
        "Tooth segmentation cannot run on this workstation. "
        "A required graphics component is not installed. " + _UNCHANGED
    ),
    "insufficient_memory": (
        "Tooth segmentation cannot run on this workstation. "
        "There is not enough graphics memory. " + _UNCHANGED
    ),
    "unsupported_scan": (
        "This scan could not be used for tooth segmentation. The original scan was not changed."
    ),
    "inference_failure": "The teeth could not be separated. " + _UNCHANGED,
    "label_reconstruction_failure": (
        "The teeth could not be separated into a review model. " + _UNCHANGED
    ),
}


def doctor_facing(
    state: PipelineState,
    truth: str | None,
    tooth_count: int,
    runtime_reason: str | None = None,
) -> tuple[str, str, bool]:
    """Clinical status for one arch. Engineering blockers stay in ``failures`` and logs.

    ``retry_available`` is false when repeating the request cannot segment the arch.
    ``recoverable`` on the runtime assessment remains the environment report and is
    not this flag.
    """
    specific = DOCTOR_RUNTIME_MESSAGES.get(runtime_reason or "")
    if state in {
        PipelineState.MODEL_UNAVAILABLE,
        PipelineState.BLOCKED_BY_ENVIRONMENT,
    } or truth in {
        "blocked_by_environment",
        "not_available",
    }:
        return (
            "unavailable",
            specific
            or (
                "Tooth segmentation cannot run on this workstation. "
                "The prepared scan was not changed."
            ),
            False,
        )
    if state is PipelineState.SEGMENTATION_FAILED or truth == "failed" or tooth_count <= 0:
        return (
            "failed",
            "The teeth could not be separated. The prepared scan was not changed.",
            True,
        )
    if truth == "requires_review" or state is PipelineState.IDENTIFICATION_INCOMPLETE:
        return (
            "requires_review",
            "Teeth were separated and need review before they are accepted.",
            False,
        )
    return ("completed", "Teeth were separated.", False)


def process_uploaded_case(
    mesh_path: str,
    arch: ArchType,
    *,
    case_id: str | None = None,
    job_id: str | None = None,
    input_hash: str | None = None,
    processing_mode: str | None = None,
) -> CasePipelineDiagnostic:
    """Route uploaded-case processing across the REAL / TEST_FIXTURE boundary.

    Production real-case calls must never silently load fixture geometry.
    """
    from app.processing_modes import (
        ProcessingMode,
        ProcessingModeError,
        resolve_processing_mode,
    )
    from app.real_case_pipeline import process_real_uploaded_arch

    started = perf_counter()
    try:
        mode = ProcessingMode(processing_mode) if processing_mode else resolve_processing_mode()
    except ProcessingModeError as error:
        return _diagnostic(
            PipelineState.MODEL_UNAVAILABLE,
            started,
            failures=(str(error),),
            source_kind="uploaded_real_case",
            fixture=False,
            notes=("Fixture backend blocked for real-case processing.",),
            processing_mode=ProcessingMode.REAL_CASE.value,
            case_id=case_id,
            job_id=job_id,
            input_hash=input_hash,
            source_mesh_path=mesh_path,
        )
    except ValueError:
        mode = resolve_processing_mode()

    if mode is ProcessingMode.REAL_CASE:
        return process_real_uploaded_arch(
            mesh_path,
            arch,
            case_id=case_id,
            job_id=job_id,
            input_hash=input_hash,
        )

    # Explicit test-fixture path only.
    backend = selected_backend()
    binding = _fixture_upload_binding(mesh_path, arch)
    if backend != "toothinstancenet_fixture":
        return _diagnostic(
            PipelineState.MODEL_UNAVAILABLE,
            started,
            failures=(f"Unsupported test fixture backend: {backend}",),
            fixture=False,
            processing_mode=ProcessingMode.TEST_FIXTURE.value,
            case_id=case_id,
            job_id=job_id,
            input_hash=input_hash,
            **binding,
            backend=backend,
        )
    try:
        result = load_validated_fixture_result(arch, mesh_path)
    except ToothInstanceNetConfigurationError as error:
        return _diagnostic(
            PipelineState.MODEL_UNAVAILABLE,
            started,
            failures=(str(error),),
            processing_mode=ProcessingMode.TEST_FIXTURE.value,
            case_id=case_id,
            job_id=job_id,
            input_hash=input_hash,
            **binding,
            backend=backend,
            segmentation_truth_state="not_available",
        )
    except Exception as error:
        # Hash-binding refusal and other fixture failures: record upload identity honestly.
        # Never invent a prepared mesh, instances, or successful provenance.
        expected_sha: str | None = None
        fixture_dir = os.environ.get("ALIGNERSTUDIO_TOOTHINSTANCENET_VALIDATED_FIXTURE_DIR")
        if fixture_dir:
            member = Path(fixture_dir) / f"{arch.value}.stl"
            if member.is_file():
                expected_sha = hashlib.sha256(member.read_bytes()).hexdigest()
        preprocessing = {
            **(binding.get("preprocessing") or {}),
            "expected_artifact_member_sha256": expected_sha,
            "correspondence_method": "binary_stl_triangle_vertices_f32_ordered_exact",
            "correspondence_version": "v1",
            "correspondence_status": "failed",
        }
        return _diagnostic(
            PipelineState.SEGMENTATION_FAILED,
            started,
            failures=(str(error),),
            processing_mode=ProcessingMode.TEST_FIXTURE.value,
            case_id=case_id,
            job_id=job_id,
            input_hash=input_hash,
            source_mesh_path=binding.get("source_mesh_path"),
            source_mesh_sha256=binding.get("source_mesh_sha256"),
            arch=binding.get("arch"),
            backend=backend,
            segmentation_truth_state="failed",
            recoverable=True,
            preprocessing=preprocessing,
            notes=(
                "Engineering measurements only; no clinical accuracy claim.",
                "Verified ToothInstanceNet binding requires byte-identical artifact "
                "member STLs or proven ordered float32 triangle-vertex correspondence "
                "(binary_stl_triangle_vertices_f32_ordered_exact v1). "
                "Unrelated or merely similar meshes fail closed.",
            ),
        )
    diagnostic = _diagnostic_from_result(result, started, source_kind="validated_real_case")
    notes = result.diagnostics.notes
    correspondence_status = "byte_identical"
    expected_sha = binding.get("source_mesh_sha256")
    if notes and any("byte_identical=false" in note for note in notes):
        correspondence_status = "triangle_vertices_f32_ordered_exact"
    if notes:
        for note in notes:
            if "artifact_member_sha256=" in note:
                # Prefer recorded artifact member SHA from correspondence note.
                for part in note.split(";"):
                    part = part.strip()
                    if part.startswith("artifact_member_sha256="):
                        expected_sha = part.split("=", 1)[1]
    preprocessing = {
        **(binding.get("preprocessing") or {}),
        "expected_artifact_member_sha256": expected_sha,
        "correspondence_method": "binary_stl_triangle_vertices_f32_ordered_exact",
        "correspondence_version": "v1",
        "correspondence_status": correspondence_status,
    }
    return CasePipelineDiagnostic(
        **{
            **diagnostic.__dict__,
            "processing_mode": ProcessingMode.TEST_FIXTURE.value,
            "case_id": case_id,
            "job_id": job_id,
            "input_hash": input_hash,
            "source_mesh_path": mesh_path,
            "source_mesh_sha256": binding.get("source_mesh_sha256"),
            "arch": arch.value,
            "backend": backend,
            "fixture": True,
            "model_name": result.segmentation.metadata.model_name,
            "model_version": result.segmentation.metadata.model_version,
            "preprocessing": preprocessing,
            "notes": notes,
        }
    )


def _fixture_upload_binding(mesh_path: str, arch: ArchType) -> dict:
    """Honest upload identity for TEST_FIXTURE Analyze responses (success or failure)."""
    path = Path(mesh_path)
    source_sha: str | None = None
    if path.is_file():
        source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "source_mesh_path": mesh_path,
        "source_mesh_sha256": source_sha,
        "arch": arch.value,
        "preprocessing": {
            "source_mesh_path": mesh_path,
            "source_mesh_sha256": source_sha,
            "uses_prepared_mesh": False,
            "prepared_mesh_sha256": None,
        },
    }


def _diagnostic(state: PipelineState, started: float, **values) -> CasePipelineDiagnostic:
    return CasePipelineDiagnostic(
        state=state,
        source_kind=values.get("source_kind", "uploaded_real_case"),
        segmentation_runtime_ms=values.get("segmentation_runtime_ms"),
        total_runtime_ms=(perf_counter() - started) * 1000,
        tooth_instance_count=values.get("tooth_instance_count", 0),
        identification_confidence=values.get("identification_confidence"),
        identified_teeth=values.get("identified_teeth", 0),
        uncertain_teeth=values.get("uncertain_teeth", 0),
        unidentified_teeth=values.get("unidentified_teeth", 0),
        validation_findings=values.get("validation_findings", ()),
        failures=values.get("failures", ()),
        arch_analysis_available=values.get("arch_analysis_available", False),
        notes=values.get("notes", ("Engineering measurements only; no clinical accuracy claim.",)),
        provenance=values.get("provenance", "experimental"),
        fixture=values.get("fixture", False),
        experimental=values.get("experimental", True),
        fdi_assignments=values.get("fdi_assignments", ()),
        duplicate_fdi_numbers=values.get("duplicate_fdi_numbers", ()),
        missing_fdi_numbers=values.get("missing_fdi_numbers", ()),
        excluded_fragment_count=values.get("excluded_fragment_count", 0),
        tooth_instances=values.get("tooth_instances", ()),
        arch_measurements=values.get("arch_measurements"),
        anatomical_intelligence=values.get("anatomical_intelligence"),
        processing_mode=values.get("processing_mode"),
        case_id=values.get("case_id"),
        job_id=values.get("job_id"),
        input_hash=values.get("input_hash"),
        source_mesh_path=values.get("source_mesh_path"),
        source_mesh_sha256=values.get("source_mesh_sha256"),
        model_name=values.get("model_name"),
        model_version=values.get("model_version"),
        arch=values.get("arch"),
        backend=values.get("backend"),
        segmentation_truth_state=values.get("segmentation_truth_state"),
        runtime_blocker=values.get("runtime_blocker"),
        recoverable=values.get("recoverable"),
        preprocessing=values.get("preprocessing"),
        runtime=values.get("runtime"),
        limitations=values.get("limitations", ()),
        segmentation_contract=values.get("segmentation_contract"),
        timings_ms=values.get("timings_ms"),
        crown_representation=values.get("crown_representation"),
        import_origin=values.get("import_origin"),
    )


def _diagnostic_from_result(result, started: float, *, source_kind: str):
    identification = result.identification
    scores = [item.confidence.score for item in identification.teeth]
    tooth_instances = tuple(
        {
            **serialize_identified_tooth(tooth),
            "arch": identification.arch.value,
            "experimental": True,
        }
        for tooth in identification.teeth
    )
    arch_measurements = None
    fully_identified = (
        identification.identified
        and not identification.uncertain
        and not identification.unidentified
    )
    if fully_identified:
        try:
            arch_measurements = ArchAnalysisEngine().analyze(identification)
        except ArchAnalysisError:
            arch_measurements = None
    # Semantic-only fixtures typically lack landmarks; arch analysis stays unavailable.
    summary = build_anatomical_intelligence_summary(
        identification=identification,
        arch_measurements=arch_measurements,
    )
    base = {
        "segmentation_runtime_ms": (perf_counter() - started) * 1000,
        "tooth_instance_count": len(result.segmentation.instances),
        "identification_confidence": sum(scores) / len(scores) if scores else None,
        "identified_teeth": len(identification.identified),
        "uncertain_teeth": len(identification.uncertain),
        "unidentified_teeth": len(identification.unidentified),
        "provenance": result.segmentation.metadata.provenance.value,
        "fixture": result.segmentation.metadata.fixture,
        "experimental": True,
        "fdi_assignments": result.diagnostics.fdi_by_instance,
        "duplicate_fdi_numbers": result.diagnostics.duplicate_fdi_numbers,
        "missing_fdi_numbers": result.diagnostics.missing_fdi_numbers,
        "excluded_fragment_count": len(result.diagnostics.empty_instance_ids),
        "tooth_instances": tooth_instances,
        "notes": result.diagnostics.notes,
        "arch_analysis_available": arch_measurements is not None,
        "arch_measurements": serialize_arch_measurements(arch_measurements),
        "anatomical_intelligence": summary.payload(),
        "timings_ms": getattr(result, "timings_ms", None),
        "crown_representation": getattr(result, "crown_representation", None),
    }
    state = PipelineState(result.status)
    return _diagnostic(state, started, source_kind=source_kind, **base)
