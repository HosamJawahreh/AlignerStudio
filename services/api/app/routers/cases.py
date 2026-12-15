"""Case endpoints: create case, upload STL, validate mesh, and plan gating."""

from __future__ import annotations

import json
import hashlib
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)

from domain.case.foundation import (
    FoundationError,
    foundation_payload,
    prepare_case_foundation,
    record_review_action,
    set_view_mode,
    transition_lifecycle,
    update_prescription,
)
from domain.case.intake import (
    case_arch_summary,
    mark_source_superseded,
    quality_report,
    segmentation_input_binding,
    upload_replacement_decision,
)
from domain.case.models import Case, MeshAsset
from domain.tooth.identification import ArchType, ToothIdentificationResult
from domain.treatment_plan.input import TreatmentPlanningInput, TreatmentPlanningMode
from domain.treatment_plan.setup import ToothMovement, TreatmentObjective, TreatmentObjectiveType
from engines.geometry.intake_inspection import derive_cleaned_mesh, inspect_source_file
from engines.geometry.mesh_validation import validate_mesh_file
from engines.geometry.preparation_jobs import PreparationJobConflict
from engines.geometry.scan_preparation import (
    PreparationError,
    accept_preparation,
    apply_operation,
    preview_operation,
    reset_preparation,
    undo_preparation,
)
from fastapi import APIRouter, Body, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from adapters.toothinstancenet.fixture import ARTIFACT_ID
from app.config import UPLOAD_DIR
from app.pipeline_diagnostics import process_uploaded_case
from app.processing import cancel_processing, live_processing_status, start_processing
from app.schemas.cases import (
    CaseResponse,
    CreateCaseRequest,
    MeshAssetResponse,
    MeshValidationResponse,
    TreatmentPlanResponse,
)
from app.store import case_store
from app.toothinstancenet_configuration import (
    ToothInstanceNetConfigurationError,
    load_validated_fixture_result,
)
from app.treatment_sessions import (
    TreatmentSessionError,
    manifest_header,
    review_bundle,
    treatment_sessions,
)

router = APIRouter(prefix="/cases", tags=["cases"])

ALLOWED_ARCHES = {"upper", "lower"}
ALLOWED_SCAN_SUFFIXES = {".stl", ".ply", ".obj"}


def _combined_fixture_identification() -> tuple[ToothIdentificationResult, tuple[str, ...]]:
    """Load upper and lower validated fixtures into one semantic-only identification.

    TEST_FIXTURE boundary only. Per-tooth arch/tooth_ref remain authoritative.
    """
    from app.processing_modes import ProcessingModeError, resolve_processing_mode

    try:
        resolve_processing_mode()
    except ProcessingModeError as error:
        raise ToothInstanceNetConfigurationError(str(error)) from error
    upper = load_validated_fixture_result(ArchType.UPPER)
    lower = load_validated_fixture_result(ArchType.LOWER)
    diagnostics: list[str] = []
    if upper.status != "planning_ready":
        diagnostics.extend(upper.diagnostics.notes)
    if lower.status != "planning_ready":
        diagnostics.extend(lower.diagnostics.notes)
    combined = replace(
        upper.identification,
        teeth=upper.identification.teeth + lower.identification.teeth,
        notes=(
            f"{upper.identification.notes} | {lower.identification.notes} | "
            "presentation_arches=upper+lower"
        ),
    )
    return combined, tuple(diagnostics)


class MovementEditRequest(BaseModel):
    tooth_number: int | None = None
    tooth_ref: str | None = None
    translation_x: float = 0.0
    translation_y: float = 0.0
    translation_z: float = 0.0
    rotation: float = 0.0
    tip: float = 0.0
    torque: float = 0.0
    angulation: float = 0.0
    intrusion: float = 0.0
    extrusion: float = 0.0
    locked: bool = False
    excluded: bool = False
    # WP-04 provenance — gizmo_edit / numeric_edit / doctor_edit / doctor_reset / system_restore
    reason: str | None = None
    # WP-06: when false, mark staging stale instead of coupled restage
    restage: bool = True
    max_abs_translation: float | None = None
    max_abs_rotation_degrees: float | None = None
    constraint_override: bool = False


class ToothResetRequest(BaseModel):
    tooth_number: int | None = None
    tooth_ref: str | None = None


class BatchMovementEditRequest(BaseModel):
    """WP-05 multi-tooth target edit — one commit, per-tooth provenance."""

    edits: list[MovementEditRequest]
    reason: str | None = None
    max_abs_translation: float | None = None
    max_abs_rotation_degrees: float | None = None
    constraint_override: bool = False


def _geometric_bounds(request: MovementEditRequest | BatchMovementEditRequest):
    """Engineering preference. Absent limits stay unconfigured."""
    from domain.movement.geometric_constraints import GeometricBounds

    if request.max_abs_translation is None and request.max_abs_rotation_degrees is None:
        return None
    return GeometricBounds(
        max_abs_translation=request.max_abs_translation,
        max_abs_rotation_degrees=request.max_abs_rotation_degrees,
        clinical=False,
    )


class SetupVersionSaveRequest(BaseModel):
    description: str = ""
    author_source: str = "doctor"


class SetupVersionRestoreRequest(BaseModel):
    version_id: str


class SetupVersionCompareRequest(BaseModel):
    left_version_id: str
    right_version_id: str


class StagingRegenerateRequest(BaseModel):
    description: str = ""
    author_source: str = "doctor"


class StagingVersionSaveRequest(BaseModel):
    description: str = ""
    author_source: str = "doctor"


class StagingVersionRestoreRequest(BaseModel):
    staging_version_id: str


class PreparationOperationRequest(BaseModel):
    operation: str
    parameters: dict = {}


class PreparationJobRequest(BaseModel):
    operation: str
    parameters: dict = {}
    mode: str = "apply"


def _to_case_response(case: Case) -> CaseResponse:
    if prepare_case_foundation(case) and case_store.get(case.id) is not None:
        case_store.update(case)
    artifacts = [_present_intake_artifact(item) for item in case.intake_artifacts]
    return CaseResponse(
        id=case.id,
        patient_reference=case.patient_reference,
        status=case.status,
        meshes=[
            MeshAssetResponse(
                arch=mesh.arch,
                file_path=mesh.file_path,
                original_filename=mesh.original_filename,
                uploaded_at=mesh.uploaded_at,
            )
            for mesh in case.meshes
        ],
        created_at=case.created_at,
        intake_artifacts=artifacts,
        intake_summary=case_arch_summary(artifacts),
        superseded_intake_artifacts=list(getattr(case, "superseded_intake_artifacts", []) or []),
        foundation=foundation_payload(case),
        treatment_setups=dict(getattr(case, "treatment_setups", None) or {}),
        staging_documents=dict(getattr(case, "staging_documents", None) or {}),
        occlusion_document=getattr(case, "occlusion_document", None),
        validation_document=getattr(case, "validation_document", None),
        refinement_document=getattr(case, "refinement_document", None),
        manufacturing_document=getattr(case, "manufacturing_document", None),
        final_review_document=getattr(case, "final_review_document", None),
    )


def _present_intake_artifact(artifact: dict) -> dict:
    """Attach derived reports without writing them back onto the stored case."""
    if not isinstance(artifact, dict):
        return artifact
    presented = artifact
    if not artifact.get("quality_report"):
        presented = dict(artifact)
        presented["quality_report"] = quality_report(artifact)
        presented["clinically_ready"] = False
    session = presented.get("segmentation")
    review = session.get("review") if isinstance(session, dict) else None
    if not isinstance(review, dict) or review.get("anatomy") or not review.get("instances"):
        return presented
    from domain.tooth.v1_tooth_intelligence import build_tooth_intelligence

    presented = dict(presented)
    session_copy = dict(session)
    review_copy = dict(review)
    session_copy["review"] = review_copy
    presented["segmentation"] = session_copy
    review_copy["anatomy"] = build_tooth_intelligence(presented)
    return presented


class DoctorPrescriptionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    treatment_goals: str | None = None
    movement_preferences: str | None = None
    staging_preferences: str | None = None
    ipr_preferences: str | None = None
    attachment_preferences: str | None = None
    notes: str | None = None
    constraints: list[str] | None = None
    locks: list[str] | None = None
    exclusions: list[str] | None = None
    actor_role: str = "doctor"


class DoctorLifecycleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to: str
    actor_role: str = "doctor"
    comment: str = ""


class DoctorReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    actor_role: str = "doctor"
    target: str = "case"
    comment: str = ""
    model_snapshot: dict | None = None


class DoctorViewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str
    actor_role: str = "doctor"


def _foundation_case(case_id: str) -> Case:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return case


def _save_foundation(case: Case, writer) -> CaseResponse:
    try:
        writer()
    except FoundationError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    case_store.update(case)
    return _to_case_response(case)


@router.post("", response_model=CaseResponse)
def create_case(request: CreateCaseRequest) -> CaseResponse:
    case = Case(patient_reference=request.patient_reference)
    case_store.add(case)
    return _to_case_response(case)


@router.get("", response_model=list[CaseResponse])
def list_cases() -> list[CaseResponse]:
    return [_to_case_response(case) for case in case_store.list()]


@router.get("/{case_id}", response_model=CaseResponse)
def get_case(case_id: str) -> CaseResponse:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return _to_case_response(case)


@router.get("/{case_id}/foundation")
def get_foundation(case_id: str) -> dict:
    case = _foundation_case(case_id)
    if prepare_case_foundation(case):
        case_store.update(case)
    return foundation_payload(case)


@router.put("/{case_id}/foundation/prescription", response_model=CaseResponse)
def put_doctor_prescription(case_id: str, request: DoctorPrescriptionRequest) -> CaseResponse:
    case = _foundation_case(case_id)
    changes = request.model_dump(exclude={"actor_role"}, exclude_none=True)
    return _save_foundation(
        case,
        lambda: update_prescription(case, changes, actor_role=request.actor_role),
    )


@router.post("/{case_id}/foundation/lifecycle", response_model=CaseResponse)
def post_doctor_lifecycle(case_id: str, request: DoctorLifecycleRequest) -> CaseResponse:
    case = _foundation_case(case_id)
    return _save_foundation(
        case,
        lambda: transition_lifecycle(
            case,
            request.to,
            actor_role=request.actor_role,
            comment=request.comment,
        ),
    )


@router.post("/{case_id}/foundation/review", response_model=CaseResponse)
def post_doctor_review(case_id: str, request: DoctorReviewRequest) -> CaseResponse:
    case = _foundation_case(case_id)
    return _save_foundation(
        case,
        lambda: record_review_action(
            case,
            request.action,
            actor_role=request.actor_role,
            target=request.target,
            comment=request.comment,
            model_snapshot=request.model_snapshot,
        ),
    )


@router.post("/{case_id}/foundation/view", response_model=CaseResponse)
def post_doctor_view(case_id: str, request: DoctorViewRequest) -> CaseResponse:
    case = _foundation_case(case_id)
    return _save_foundation(
        case,
        lambda: set_view_mode(case, request.mode, actor_role=request.actor_role),
    )


@router.post("/{case_id}/uploads", response_model=CaseResponse)
async def upload_mesh(case_id: str, arch: str, file: UploadFile) -> CaseResponse:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SCAN_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Only .stl, .ply, and .obj files are accepted",
        )

    dest_path = UPLOAD_DIR / f"{case_id}-{arch}-{uuid4().hex}{suffix}"
    contents = await file.read()
    dest_path.write_bytes(contents)
    record = inspect_source_file(
        dest_path,
        case_id=case.id,
        explicit_arch=arch,
        original_filename=file.filename,
    )
    previous = next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )
    decision = upload_replacement_decision(previous, record)
    if decision == "duplicate_refused":
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=409,
            detail="Duplicate upload was refused. The active source was not replaced.",
        )
    if decision == "invalid_refused":
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=409,
            detail="Invalid upload was refused. The stored source was not replaced.",
        )
    if previous is not None:
        case.superseded_intake_artifacts = [
            *list(getattr(case, "superseded_intake_artifacts", []) or []),
            mark_source_superseded(previous),
        ]
        record["replaced_source_sha256"] = previous.get("sha256")
    record["lifecycle"] = "active"
    case.add_mesh(
        MeshAsset(
            arch=arch,
            file_path=str(dest_path),
            original_filename=file.filename or dest_path.name,
        )
    )
    artifacts = [
        item
        for item in case.intake_artifacts
        if item.get("arch", {}).get("arch") != arch
    ]
    artifacts.append(record)
    case.intake_artifacts = artifacts
    case_store.update(case)
    from app.failure_injection import maybe_fail

    maybe_fail("after_upload_persist")
    return _to_case_response(case)


@router.delete("/{case_id}/uploads/{arch}", response_model=CaseResponse)
def remove_mesh(case_id: str, arch: str) -> CaseResponse:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = case.remove_mesh(arch)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No uploaded mesh for arch '{arch}'")
    Path(mesh.file_path).unlink(missing_ok=True)
    case.intake_artifacts = [
        item for item in case.intake_artifacts if item.get("arch", {}).get("arch") != arch
    ]
    case_store.update(case)
    return _to_case_response(case)


@router.post("/{case_id}/uploads/{arch}/derive-clean")
def derive_clean_mesh(case_id: str, arch: str) -> dict:
    """Write an optional derived cleanup. The stored source file is not replaced."""
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    artifacts = list(case.intake_artifacts)
    source = next((item for item in artifacts if item.get("arch", {}).get("arch") == arch), None)
    if source is None:
        raise HTTPException(status_code=404, detail=f"No intake artifact for arch '{arch}'")
    if source.get("readiness") == "BLOCKED_INVALID_INPUT":
        raise HTTPException(
            status_code=400,
            detail="Invalid source is not repaired in place or replaced.",
        )
    source_path = Path(str(source.get("source_path") or ""))
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="Source file is missing")
    destination = source_path.with_name(f"{source_path.stem}-derived-{uuid4().hex}.stl")
    derived = derive_cleaned_mesh(source_path, destination)
    source.setdefault("derived_artifacts", []).append(derived)
    source["segmentation_input"] = segmentation_input_binding(
        str(source.get("sha256") or ""),
        derived["output_sha256"],
        uses_prepared_mesh=False,
    )
    case.intake_artifacts = artifacts
    case_store.update(case)
    return {"source_sha256": source.get("sha256"), "derived": derived}


def _intake_artifact(case: Case, arch: str) -> dict:
    source = next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )
    if source is None:
        raise HTTPException(status_code=404, detail=f"No intake artifact for arch '{arch}'")
    return source


def _prepare(case_id: str, arch: str, action):
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    artifact = _intake_artifact(case, arch)
    _refuse_during_auto_preparation(case_id)
    try:
        action(artifact)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_store.update(case)
    return _to_case_response(case)


def _refuse_during_auto_preparation(case_id: str) -> None:
    from app.auto_scan_preparation import AutoPreparationActive, guard_manual_preparation

    try:
        guard_manual_preparation(case_id)
    except AutoPreparationActive as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class AutoScanPreparationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retry: bool = False


@router.get("/{case_id}/scan-preparation/auto")
def get_auto_scan_preparation(case_id: str) -> dict:
    """Stage of the automatic Edit Scans preparation, derived from persisted case data."""
    from app.auto_scan_preparation import auto_preparation_status

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return auto_preparation_status(case)


@router.post("/{case_id}/scan-preparation/auto")
def start_auto_scan_preparation(
    case_id: str, request: AutoScanPreparationRequest | None = None
) -> dict:
    """Start (or retry) Upper Extrude → Clean, then Lower Extrude → Clean."""
    from app.auto_scan_preparation import start_auto_preparation

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    try:
        return start_auto_preparation(case, retry=bool(request and request.retry))
    except PreparationJobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PreparationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{case_id}/uploads/{arch}/preparation/preview")
def preview_scan_preparation(
    case_id: str, arch: str, request: PreparationOperationRequest
) -> dict:
    """Preview one preparation step. The source file and the case record stay unchanged."""
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    artifact = _intake_artifact(case, arch)
    _refuse_during_auto_preparation(case_id)
    try:
        return preview_operation(artifact, request.operation, request.parameters)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{case_id}/uploads/{arch}/preparation/apply", response_model=CaseResponse)
def apply_scan_preparation(
    case_id: str, arch: str, request: PreparationOperationRequest
) -> CaseResponse:
    return _prepare(
        case_id,
        arch,
        lambda artifact: apply_operation(artifact, request.operation, request.parameters),
    )


@router.post("/{case_id}/uploads/{arch}/preparation/undo", response_model=CaseResponse)
def undo_scan_preparation(case_id: str, arch: str) -> CaseResponse:
    return _prepare(case_id, arch, undo_preparation)


@router.post("/{case_id}/uploads/{arch}/preparation/reset", response_model=CaseResponse)
def reset_scan_preparation(case_id: str, arch: str) -> CaseResponse:
    return _prepare(case_id, arch, reset_preparation)


@router.post("/{case_id}/uploads/{arch}/preparation/accept", response_model=CaseResponse)
def accept_scan_preparation(case_id: str, arch: str) -> CaseResponse:
    return _prepare(case_id, arch, accept_preparation)


@router.post("/{case_id}/uploads/{arch}/preparation/jobs")
def submit_preparation_job_route(
    case_id: str, arch: str, request: PreparationJobRequest
) -> dict:
    """Queue orientation, trim, or cleanup. The mesh work does not run on this thread."""
    from app.preparation_jobs import submit_case_preparation_job

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    _refuse_during_auto_preparation(case_id)
    try:
        return submit_case_preparation_job(
            case, arch, request.operation, request.parameters, request.mode
        )
    except PreparationJobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{case_id}/uploads/{arch}/preparation/jobs/{job_id}")
def get_preparation_job_route(case_id: str, arch: str, job_id: str) -> dict:
    from app.preparation_jobs import preparation_job_for_case

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        job = preparation_job_for_case(case, arch, job_id)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Preparation job not found")
    return job


@router.post("/{case_id}/uploads/{arch}/preparation/jobs/{job_id}/cancel")
def cancel_preparation_job_route(case_id: str, arch: str, job_id: str) -> dict:
    from app.preparation_jobs import cancel_case_preparation_job

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        job = cancel_case_preparation_job(case, arch, job_id)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Preparation job not found")
    return job


@router.get("/{case_id}/uploads/{arch}/cervical-presentation", response_model=None)
def get_cervical_presentation(case_id: str, arch: str):
    """Smooth cervical-margin presentation teeth for Verify (PRESENTATION_ONLY, derived).

    The real segmented teeth stay the clinical geometry; this payload is derived from them and
    the immutable source upload. 404 means "show the clinical teeth unchanged".
    """
    from app.cervical_presentation import load_presentation

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No uploaded mesh for arch '{arch}'")
    payload = load_presentation(case_id, arch, mesh.file_path)
    if payload is None:
        raise HTTPException(status_code=404, detail="Cervical presentation is not available.")
    return payload


@router.get("/{case_id}/uploads/{arch}/gingiva-presentation", response_model=None)
def get_gingiva_presentation(case_id: str, arch: str):
    """Global gingiva presentation positions for Verify (PRESENTATION_ONLY, MeshLib M7).

    Bound to the R14.3 base served by ``preparation/active-mesh?frame=source``; the base itself is
    never modified. 404 means "show the raw accepted base".
    """
    from app.gingiva_presentation import load_presentation

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No uploaded mesh for arch '{arch}'")
    payload = load_presentation(case_id, arch, mesh.file_path, _intake_artifact(case, arch))
    if payload is None:
        raise HTTPException(status_code=404, detail="Gingiva presentation is not available.")
    return payload


@router.post("/{case_id}/uploads/{arch}/gingiva-design-preview", response_model=None)
def create_gingiva_design_preview(case_id: str, arch: str, parameters: dict | None = Body(default=None)):
    """Create a source-bound, presentation-only gingiva design proposal for Screen 2."""
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    from app.gingiva_design_service import GingivaDesignServiceError, build_case_gingiva_design

    try:
        return build_case_gingiva_design(case_id, arch, parameters)
    except GingivaDesignServiceError as error:
        message = str(error)
        status = 404 if "not found" in message or "unavailable" in message else 409
        raise HTTPException(status_code=status, detail=message) from error


@router.post("/{case_id}/uploads/{arch}/scan-base-design-preview", response_model=None)
def create_scan_base_design_preview(case_id: str, arch: str, parameters: dict | None = Body(default=None)):
    """Create an isolated base preview from the exact uploaded arch, without changing it."""
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    from app.gingiva_design_service import GingivaDesignServiceError, build_case_scan_base_preview

    try:
        return build_case_scan_base_preview(case_id, arch, parameters)
    except GingivaDesignServiceError as error:
        message = str(error)
        status = 404 if "not found" in message or "unavailable" in message else 409
        raise HTTPException(status_code=status, detail=message) from error


@router.post("/{case_id}/uploads/{arch}/s7-4-arch-preview", response_model=None)
def create_s74_arch_preview(case_id: str, arch: str, parameters: dict | None = Body(default=None)):
    """Backward-compatible route for the versioned Screen 2 geometry preview."""
    from app.s74_arch_preview_service import S74PreviewError, build_s74_screen2_preview

    try:
        return build_s74_screen2_preview(case_id, arch, parameters)
    except S74PreviewError as error:
        message = str(error)
        status = 404 if "not found" in message or "unavailable" in message else 409
        raise HTTPException(status_code=status, detail=message) from error


@router.post("/{case_id}/uploads/{arch}/screen2-reconstruction-preview", response_model=None)
def create_screen2_reconstruction_preview(
    case_id: str,
    arch: str,
    parameters: dict | None = Body(default=None),  # noqa: B008 - FastAPI request body default
):
    """Run Screen 2's isolated, versioned geometry-engine preview without case mutation."""
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(
            status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}"
        )
    from app.s74_arch_preview_service import (
        S74PreviewError,
        build_screen2_reconstruction_preview,
    )

    try:
        return build_screen2_reconstruction_preview(case_id, arch, parameters)
    except S74PreviewError as error:
        message = str(error)
        status = 404 if "not found" in message or "unavailable" in message else 409
        raise HTTPException(status_code=status, detail=message) from error


@router.get("/{case_id}/uploads/{arch}/preparation/active-mesh", response_model=None)
def download_active_prepared_mesh(case_id: str, arch: str, frame: str = "prepared"):
    """Download the active prepared mesh for viewport display.

    Source upload bytes remain immutable on disk. This returns the current
    DERIVED prepared artifact when present, otherwise the uploaded source STL.

    ``frame=source`` re-expresses the prepared mesh in SOURCE_COORDINATES (the frame of
    the segmented tooth instances) using the recorded orientation inverse. It is only
    served when a derived prepared mesh exists; it never substitutes the source upload.
    """
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    if frame not in {"prepared", "source"}:
        raise HTTPException(status_code=400, detail="frame must be 'prepared' or 'source'")
    artifact = _intake_artifact(case, arch)
    if frame == "source":
        from engines.geometry.scan_preparation import (
            PreparationError as _PrepError,
            active_prepared_in_source_frame,
        )

        try:
            mesh, info = active_prepared_in_source_frame(artifact)
        except _PrepError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        payload = mesh.export(file_type="stl")
        return Response(
            content=payload if isinstance(payload, bytes) else payload.encode("utf-8"),
            media_type="model/stl",
            headers={
                "X-AlignerStudio-Geometry-Class": "DERIVED_PREPARED",
                "X-AlignerStudio-Source-Immutable": "true",
                "X-AlignerStudio-Frame": info["frame"],
                "X-AlignerStudio-Base-Algorithm": str(info["base_algorithm"] or ""),
                "X-AlignerStudio-R14-Product-Base": "true" if info["r14_product_base"] else "false",
            },
        )
    prep = artifact.get("preparation") if isinstance(artifact.get("preparation"), dict) else {}
    active = prep.get("active") if isinstance(prep.get("active"), dict) else {}
    output_path = active.get("output_path") if isinstance(active, dict) else None
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    source_path = mesh.file_path if mesh is not None else None
    path = Path(str(output_path or source_path or ""))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Prepared mesh is not available.")
    return FileResponse(
        path,
        media_type="model/stl",
        filename=f"{arch}-active.stl",
        headers={
            "X-AlignerStudio-Geometry-Class": (
                "DERIVED_PREPARED" if output_path else "SOURCE_UPLOAD"
            ),
            "X-AlignerStudio-Source-Immutable": "true",
        },
    )


@router.get("/{case_id}/uploads/{arch}/source-mesh", response_model=None)
def download_original_source_mesh(case_id: str, arch: str):
    """Download only the immutable uploaded source mesh for explicit case reopening."""
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No original {arch} scan is available.")
    path = Path(mesh.file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Original {arch} scan file is missing.")
    with path.open("rb") as stream:
        actual_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    expected_sha256 = _intake_artifact(case, arch).get("sha256")
    if expected_sha256 and expected_sha256.lower() != actual_sha256:
        raise HTTPException(
            status_code=409,
            detail=f"Stored original {arch} scan no longer matches its intake SHA-256.",
        )
    return FileResponse(
        path,
        media_type="model/stl",
        filename=mesh.original_filename or f"{arch}.stl",
        headers={
            "X-AlignerStudio-Geometry-Class": "SOURCE_UPLOAD",
            "X-AlignerStudio-Source-Sha256": actual_sha256,
            "X-AlignerStudio-Source-Immutable": "true",
        },
    )


class SegmentationReviewRequest(BaseModel):
    action: str
    instance_id: str | None = None
    other_instance_id: str | None = None
    face_indices: list[int] = []
    comment: str = ""
    label: str | None = None
    fdi: int | None = None
    actor_role: str = "doctor"
    direction: list[float] | None = None


class TreatmentSetupActionRequest(BaseModel):
    action: str
    setup_id: str | None = None
    instance_id: str | None = None
    translation: list[float] | None = None
    rotation: list[float] | None = None
    control_points: list[list[float]] | None = None
    comment: str = ""
    actor_role: str = "doctor"
    status: str | None = None
    label: str | None = None
    expected_version: int | None = None
    coordinate_frame: str | None = None
    operation: str | None = None
    override: bool = False
    version: int | None = None


class StagingActionRequest(BaseModel):
    action: str
    staging_id: str | None = None
    setup_id: str | None = None
    stage_count: int | None = None
    stage_index: int | None = None
    status: str | None = None
    comment: str = ""
    actor_role: str = "doctor"
    label: str | None = None
    affected_instances: list[str] | None = None
    amount: float | None = None
    placement_stage: int | None = None
    removal_stage: int | None = None
    instance_id: str | None = None
    attachment_reference: str | None = None
    record_id: str | None = None
    definition_id: str | None = None
    translation: list[float] | None = None
    rotation: list[float] | None = None
    width: float | None = None
    height: float | None = None
    depth: float | None = None
    auxiliary_type: str | None = None
    expected_staging_version: int | None = None


class OcclusionActionRequest(BaseModel):
    action: str
    actor_role: str = "doctor"
    comment: str = ""
    finding: str = ""
    review_state: str | None = None
    bite_source_id: str | None = None
    source_hash: str | None = None
    method: str | None = None
    method_version: str | None = None
    transform_4x4: list[list[float]] | None = None
    evaluate_against: str | None = None
    stage_index: int | None = None
    upper_vertices: list[list[float]] | None = None
    upper_faces: list[list[int]] | None = None
    lower_vertices: list[list[float]] | None = None
    lower_faces: list[list[int]] | None = None


class CadInteractionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    instance_id: str | None = None
    selected_instance_ids: list[str] | None = None
    visible: bool | None = None


@router.post("/{case_id}/uploads/{arch}/segmentation/jobs")
def submit_segmentation_job_route(case_id: str, arch: str) -> dict:
    """Queue segmentation of an accepted prepared artifact. Inference stays off this thread."""
    from app.segmentation_jobs import (
        SegmentationInputError,
        SegmentationJobConflict,
        submit_case_segmentation_job,
    )

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        return submit_case_segmentation_job(case, arch)
    except SegmentationJobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SegmentationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class IdentityPreviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preview_id: str
    decision: str


def _identity_preview_binding(case_id: str, arch: str):
    from app.tgnet_identity_preview import bind_case
    from adapters.toothgroupnet.phase3_identity import IdentityPreviewError

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    try:
        return bind_case(case, arch)
    except IdentityPreviewError as exc:
        raise _identity_preview_error(exc) from exc


def _identity_preview_error(error: Exception) -> HTTPException:
    return HTTPException(
        status_code=409, detail={"code": "phase3_preview_unavailable", "message": str(error)}
    )


@router.get("/{case_id}/uploads/{arch}/segmentation/phase3-preview")
def phase3_preview_status(case_id: str, arch: str) -> dict:
    from app.tgnet_identity_preview import status

    return status(_identity_preview_binding(case_id, arch))


@router.post("/{case_id}/uploads/{arch}/segmentation/phase3-preview")
def start_phase3_preview(case_id: str, arch: str) -> dict:
    from app.tgnet_identity_preview import start
    from adapters.toothgroupnet.phase3_identity import IdentityPreviewError

    try:
        return start(_identity_preview_binding(case_id, arch))
    except IdentityPreviewError as exc:
        raise _identity_preview_error(exc) from exc


@router.post("/{case_id}/uploads/{arch}/segmentation/phase3-preview/decision")
def decide_phase3_preview(case_id: str, arch: str, request: IdentityPreviewDecision) -> dict:
    from app.tgnet_identity_preview import decide
    from adapters.toothgroupnet.phase3_identity import IdentityPreviewError

    try:
        return decide(_identity_preview_binding(case_id, arch), request.preview_id, request.decision)
    except IdentityPreviewError as exc:
        raise _identity_preview_error(exc) from exc


@router.get("/{case_id}/uploads/{arch}/segmentation/phase3-preview/{preview_id}/surface")
def phase3_preview_surface(case_id: str, arch: str, preview_id: str) -> Response:
    from app.tgnet_identity_preview import comparison_surface
    from adapters.toothgroupnet.phase3_identity import IdentityPreviewError

    try:
        surface = comparison_surface(_identity_preview_binding(case_id, arch), preview_id)
    except IdentityPreviewError as exc:
        raise _identity_preview_error(exc) from exc
    return Response(surface, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@router.get("/{case_id}/uploads/{arch}/segmentation/jobs/{job_id}")
def get_segmentation_job_route(case_id: str, arch: str, job_id: str) -> dict:
    from engines.geometry.scan_preparation import PreparationError

    from app.segmentation_jobs import segmentation_job_for_case

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        job = segmentation_job_for_case(case, arch, job_id)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Segmentation job not found")
    return job


@router.post("/{case_id}/uploads/{arch}/segmentation/jobs/{job_id}/cancel")
def cancel_segmentation_job_route(case_id: str, arch: str, job_id: str) -> dict:
    from engines.geometry.scan_preparation import PreparationError

    from app.segmentation_jobs import cancel_case_segmentation_job

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        job = cancel_case_segmentation_job(case, arch, job_id)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Segmentation job not found")
    return job


@router.post("/{case_id}/uploads/{arch}/segmentation/review", response_model=CaseResponse)
def review_segmentation_route(
    case_id: str, arch: str, request: SegmentationReviewRequest
) -> CaseResponse:
    from domain.tooth.segmentation_review import SegmentationReviewError

    from app.segmentation_jobs import review_case_segmentation

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        updated = review_case_segmentation(
            case,
            arch,
            request.action,
            {
                "instance_id": request.instance_id,
                "other_instance_id": request.other_instance_id,
                "face_indices": request.face_indices,
                "comment": request.comment,
                "label": request.label,
                "fdi": request.fdi,
                "actor_role": request.actor_role,
                "direction": request.direction,
            },
        )
    except SegmentationReviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _note_case_validation(updated)
    return _to_case_response(updated)


def _intake_for_arch(case: Case, arch: str) -> dict:
    matches = []
    for item in case.intake_artifacts:
        if not isinstance(item, dict):
            continue
        recorded = item.get("arch")
        name = recorded.get("arch") if isinstance(recorded, dict) else recorded
        if name == arch:
            matches.append(item)
    if not matches:
        raise HTTPException(status_code=404, detail="No intake artifact for that arch")
    return matches[-1]


@router.post("/{case_id}/uploads/{arch}/treatment-setup", response_model=CaseResponse)
def treatment_setup_route(
    case_id: str, arch: str, request: TreatmentSetupActionRequest
) -> CaseResponse:
    from domain.treatment_plan.v1_setup_foundation import SetupFoundationError, apply_setup_action
    from domain.treatment_plan.v1_staging import note_setup_version

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    artifact = _intake_for_arch(case, arch)
    foundation = case.foundation if isinstance(case.foundation, dict) else {}
    recorded_prescription = foundation.get("prescription")
    prescription = recorded_prescription if isinstance(recorded_prescription, dict) else None
    stored = getattr(case, "treatment_setups", None)
    by_arch = dict(stored) if isinstance(stored, dict) else {}
    try:
        by_arch[arch] = apply_setup_action(
            by_arch.get(arch),
            artifact,
            request.model_dump(),
            case_id=case.id,
            prescription=prescription,
            prescription_state_hash=foundation.get("state_hash"),
        )
    except SetupFoundationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.action in {"preview", "cancel"}:
        return _to_case_response(case)
    case.treatment_setups = by_arch
    stored_staging = getattr(case, "staging_documents", None)
    if isinstance(stored_staging, dict) and isinstance(stored_staging.get(arch), dict):
        note_setup_version(stored_staging[arch], by_arch[arch])
        case.staging_documents = stored_staging
    _note_occlusion_plan(case)
    _note_case_validation(case)
    _note_manufacturing(case)
    case_store.update(case)
    return _to_case_response(case)


@router.post("/{case_id}/uploads/{arch}/staging", response_model=CaseResponse)
def staging_route(case_id: str, arch: str, request: StagingActionRequest) -> CaseResponse:
    from domain.treatment_plan.v1_setup_foundation import SetupFoundationError
    from domain.treatment_plan.v1_staging import apply_staging_action

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    setups = getattr(case, "treatment_setups", None)
    setup_document = setups.get(arch) if isinstance(setups, dict) else None
    if not isinstance(setup_document, dict):
        raise HTTPException(status_code=400, detail="A treatment setup is required.")
    artifact = _intake_for_arch(case, arch)
    foundation = case.foundation if isinstance(case.foundation, dict) else {}
    recorded_prescription = foundation.get("prescription")
    prescription = recorded_prescription if isinstance(recorded_prescription, dict) else None
    stored = getattr(case, "staging_documents", None)
    by_arch = dict(stored) if isinstance(stored, dict) else {}
    try:
        by_arch[arch] = apply_staging_action(
            by_arch.get(arch),
            setup_document,
            request.model_dump(),
            case_id=case.id,
            prescription=prescription,
            prescription_state_hash=foundation.get("state_hash"),
            artifact=artifact,
        )
    except SetupFoundationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case.staging_documents = by_arch
    _note_occlusion_plan(case)
    _note_case_validation(case)
    _note_manufacturing(case)
    case_store.update(case)
    return _to_case_response(case)


def _latest_arch_artifact(case: Case, arch: str) -> dict | None:
    matches = []
    for item in case.intake_artifacts:
        if not isinstance(item, dict) or item.get("role") == "BITE_REGISTRATION":
            continue
        recorded = item.get("arch")
        name = recorded.get("arch") if isinstance(recorded, dict) else recorded
        if name == arch:
            matches.append(item)
    return matches[-1] if matches else None


def _bite_artifact(case: Case) -> dict | None:
    found = None
    for item in case.intake_artifacts:
        if isinstance(item, dict) and item.get("role") == "BITE_REGISTRATION":
            found = item
    return found


def _note_occlusion_plan(case: Case) -> None:
    document = getattr(case, "occlusion_document", None)
    if not isinstance(document, dict):
        return
    from domain.treatment_plan.v1_occlusion import note_plan_version

    note_plan_version(
        document,
        setups=getattr(case, "treatment_setups", None),
        stagings=getattr(case, "staging_documents", None),
        upper=_latest_arch_artifact(case, "upper"),
        lower=_latest_arch_artifact(case, "lower"),
    )


def _case_treatment_session(case_id: str):
    try:
        return treatment_sessions.get(case_id)
    except TreatmentSessionError:
        return None


def _validation_context(case: Case) -> dict:
    from domain.treatment_plan.v1_session_case_bridge import build_case_planning_context

    return build_case_planning_context(
        case_id=case.id,
        artifacts=list(case.intake_artifacts or []),
        setups=getattr(case, "treatment_setups", None) or {},
        stagings=getattr(case, "staging_documents", None) or {},
        occlusion=getattr(case, "occlusion_document", None),
        validation=getattr(case, "validation_document", None),
        session=_case_treatment_session(case.id),
    )


def _note_case_validation(case: Case) -> None:
    document = getattr(case, "validation_document", None)
    if not isinstance(document, dict):
        return
    from domain.treatment_plan.v1_validation import note_validation_stale

    note_validation_stale(document, _validation_context(case))


def _note_manufacturing(case: Case) -> None:
    document = getattr(case, "manufacturing_document", None)
    if not isinstance(document, dict):
        return
    from domain.treatment_plan.v1_manufacturing_prep import note_manufacturing_stale

    note_manufacturing_stale(
        document,
        {
            "case_id": case.id,
            "artifacts": list(case.intake_artifacts or []),
            "setups": getattr(case, "treatment_setups", None) or {},
            "stagings": getattr(case, "staging_documents", None) or {},
        },
    )


def _occlusion_context(case: Case, request: OcclusionActionRequest) -> dict:
    import numpy as np

    def as_array(values: list | None, dtype: type):
        if values is None:
            return None
        return np.asarray(values, dtype=dtype)

    setups = getattr(case, "treatment_setups", None) or {}
    stagings = getattr(case, "staging_documents", None) or {}
    return {
        "case_id": case.id,
        "upper": _latest_arch_artifact(case, "upper"),
        "lower": _latest_arch_artifact(case, "lower"),
        "bite": _bite_artifact(case),
        "upper_setup": setups.get("upper") if isinstance(setups, dict) else None,
        "lower_setup": setups.get("lower") if isinstance(setups, dict) else None,
        "upper_staging": stagings.get("upper") if isinstance(stagings, dict) else None,
        "lower_staging": stagings.get("lower") if isinstance(stagings, dict) else None,
        "upper_vertices": as_array(request.upper_vertices, np.float64),
        "upper_faces": as_array(request.upper_faces, np.int64),
        "lower_vertices": as_array(request.lower_vertices, np.float64),
        "lower_faces": as_array(request.lower_faces, np.int64),
    }


@router.post("/{case_id}/occlusion", response_model=CaseResponse)
def occlusion_route(case_id: str, request: OcclusionActionRequest) -> CaseResponse:
    from domain.treatment_plan.v1_occlusion import OcclusionError, apply_occlusion_action

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    try:
        case.occlusion_document = apply_occlusion_action(
            getattr(case, "occlusion_document", None),
            _occlusion_context(case, request),
            request.model_dump(),
        )
    except OcclusionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _note_case_validation(case)
    _note_manufacturing(case)
    case_store.update(case)
    return _to_case_response(case)


class ValidationActionRequest(BaseModel):
    action: str
    actor_role: str = "doctor"
    finding_id: str | None = None
    review_state: str | None = None
    comment: str = ""


@router.post("/{case_id}/validation", response_model=CaseResponse)
def validation_route(case_id: str, request: ValidationActionRequest) -> CaseResponse:
    from domain.treatment_plan.v1_validation import ValidationError, apply_validation_action

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    try:
        case.validation_document = apply_validation_action(
            getattr(case, "validation_document", None),
            _validation_context(case),
            request.model_dump(),
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_store.update(case)
    return _to_case_response(case)


class RefinementActionRequest(BaseModel):
    action: str
    actor_role: str = "doctor"
    arch: str = "upper"
    finding_id: str | None = None
    review_state: str | None = None
    comment: str = ""
    instance_id: str | None = None
    translation: list[float] | None = None
    rotation: list[float] | None = None
    stage_index: int | None = None
    record_id: str | None = None
    amount: float | None = None
    label: str | None = None
    transform_4x4: list[list[float]] | None = None
    method: str | None = None
    method_version: str | None = None
    placement_stage: int | None = None
    removal_stage: int | None = None
    affected_instances: list[str] | None = None


class ManufacturingPrepRequest(BaseModel):
    action: str = "prepare"
    actor_role: str = "doctor"
    arch: str = "upper"
    stage_index: int | None = None
    offset_distance: float | None = None
    insertion_direction: list[float] | None = None
    vertices: list | None = None
    faces: list | None = None
    geometry_role: str | None = None
    gingival: dict | None = None
    trimline: list | None = None
    expected_setup_version: int | None = None
    expected_staging_version: int | None = None
    expected_source_sha256: str | None = None
    preparation_id: str | None = None
    artifact_id: str | None = None
    artifact_ids: list[str] | None = None
    export_id: str | None = None
    package_id: str | None = None


@router.post("/{case_id}/refinement", response_model=CaseResponse)
def refinement_route(case_id: str, request: RefinementActionRequest) -> CaseResponse:
    from domain.treatment_plan.v1_refinement import RefinementError, apply_refinement_action
    from domain.treatment_plan.v1_session_case_bridge import ensure_case_bound_to_session

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    session = _case_treatment_session(case_id)
    ensure_case_bound_to_session(case, session)
    try:
        apply_refinement_action(case, request.model_dump(), session_store=treatment_sessions)
    except RefinementError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_store.update(case)
    return _to_case_response(case)


@router.post("/{case_id}/manufacturing-preparation", response_model=CaseResponse)
def manufacturing_preparation_route(
    case_id: str, request: ManufacturingPrepRequest
) -> CaseResponse:
    from domain.treatment_plan.v1_manufacturing_prep import (
        ManufacturingPrepError,
        apply_manufacturing_action,
    )
    from domain.treatment_plan.v1_manufacturing_session_bridge import (
        build_manufacturing_context,
        enrich_payload_from_session,
    )

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    session = _case_treatment_session(case_id)
    context = build_manufacturing_context(
        case_id=case.id,
        artifacts=list(case.intake_artifacts or []),
        setups=getattr(case, "treatment_setups", None) or {},
        stagings=getattr(case, "staging_documents", None) or {},
        validation=getattr(case, "validation_document", None),
        session=session,
    )
    payload = enrich_payload_from_session(request.model_dump(), session)
    try:
        case.manufacturing_document = apply_manufacturing_action(
            getattr(case, "manufacturing_document", None),
            context,
            payload,
        )
    except ManufacturingPrepError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_store.update(case)
    return _to_case_response(case)


class FinalReviewRequest(BaseModel):
    action: str = "open_review"
    actor_role: str = "doctor"
    finding_id: str | None = None
    comment: str | None = None


@router.post("/{case_id}/final-review", response_model=CaseResponse)
def final_review_route(case_id: str, request: FinalReviewRequest) -> CaseResponse:
    from domain.treatment_plan.v1_final_review import FinalReviewError, apply_final_review_action

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    context = {
        "case_id": case.id,
        "status": case.status.value,
        "foundation": getattr(case, "foundation", None),
        "artifacts": list(case.intake_artifacts or []),
        "setups": getattr(case, "treatment_setups", None) or {},
        "stagings": getattr(case, "staging_documents", None) or {},
        "occlusion": getattr(case, "occlusion_document", None),
        "validation": getattr(case, "validation_document", None),
        "refinement": getattr(case, "refinement_document", None),
        "manufacturing": getattr(case, "manufacturing_document", None),
    }
    try:
        case.final_review_document = apply_final_review_action(
            getattr(case, "final_review_document", None),
            context,
            request.model_dump(),
        )
    except FinalReviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_store.update(case)
    return _to_case_response(case)


@router.get("/{case_id}/uploads/{arch}/cad-interaction")
def get_cad_interaction_route(case_id: str, arch: str) -> dict:
    """Presentation view of a sealed run. It does not assign FDI or edit the seal."""
    from domain.tooth.cad_interaction import CadInteractionError
    from engines.geometry.scan_preparation import PreparationError

    from app.segmentation_jobs import cad_interaction_for_case

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        return cad_interaction_for_case(case, arch)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CadInteractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{case_id}/uploads/{arch}/cad-interaction")
def update_cad_interaction_route(case_id: str, arch: str, request: CadInteractionRequest) -> dict:
    """Selection and visibility only. Clinical identity claims are rejected."""
    from domain.tooth.cad_interaction import CadInteractionError
    from engines.geometry.scan_preparation import PreparationError

    from app.segmentation_jobs import update_case_cad_interaction

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    try:
        return update_case_cad_interaction(
            case,
            arch,
            request.action,
            {
                "instance_id": request.instance_id,
                "selected_instance_ids": request.selected_instance_ids,
                "visible": request.visible,
            },
        )
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CadInteractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{case_id}/uploads/{arch}/segmentation/external-evidence")
async def import_external_segmentation_evidence_route(
    case_id: str, arch: str, request: Request
) -> dict:
    """Import external CUDA evidence. Verification is computed here, not taken from the client."""
    from engines.geometry.scan_preparation import PreparationError

    from app.segmentation_jobs import import_case_external_segmentation_evidence

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    content_type = request.headers.get("content-type", "")
    bundle: bytes | None = None
    payload: dict = {}
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("bundle")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="bundle file is required")
        bundle = await upload.read()
        if not bundle:
            raise HTTPException(status_code=400, detail="bundle file is empty")
    else:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail="Expected a JSON payload or a bundle upload"
            ) from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON object required")
        payload = body
    try:
        return import_case_external_segmentation_evidence(case, arch, payload, bundle=bundle)
    except PreparationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{case_id}/uploads/{arch}/validate", response_model=MeshValidationResponse)
def validate_case_mesh(case_id: str, arch: str) -> MeshValidationResponse:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No uploaded mesh for arch '{arch}'")

    result = validate_mesh_file(mesh.file_path)
    if result.is_valid:
        case.mark_validated()
    else:
        case.mark_rejected()
    case_store.update(case)
    return MeshValidationResponse(
        is_valid=result.is_valid,
        triangle_count=result.triangle_count,
        is_watertight=result.is_watertight,
        errors=list(result.errors),
    )


@router.post("/{case_id}/plan", response_model=TreatmentPlanResponse)
def generate_plan(case_id: str) -> TreatmentPlanResponse:
    """Block planning until real segmentation and tooth identification exist."""
    return generate_plan_with_progress(case_id)


def generate_plan_with_progress(
    case_id: str, progress_callback: Callable[[int, str], None] | None = None
) -> TreatmentPlanResponse:
    """Same behavior as generate_plan, plus optional real-milestone progress reporting.

    WP-01: prefer persisted uploaded-case pipeline results. Fixture-backed planning
    remains available only behind the explicit TEST_FIXTURE allow flag.
    """
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    present_arches = {mesh.arch for mesh in case.meshes}
    missing_arches = sorted(ALLOWED_ARCHES - present_arches)
    if missing_arches:
        raise HTTPException(
            status_code=400,
            detail=(
                "Both upper and lower STL files are required; "
                f"missing: {', '.join(missing_arches)}."
            ),
        )

    from app.plan_from_pipeline import generate_plan_from_persisted_segmentation
    from app.processing_modes import ProcessingMode, ProcessingModeError, resolve_processing_mode
    from app.segmentation_store import get_segmentation_record

    record = get_segmentation_record(case_id)
    if record and record.get("status") == "completed":
        return generate_plan_from_persisted_segmentation(case_id, progress_callback)

    try:
        mode = resolve_processing_mode()
    except ProcessingModeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    if mode is ProcessingMode.TEST_FIXTURE:
        # Explicit test/regression path only — still requires hash-bound fixture loads
        # when source meshes are provided to the fixture loader.
        try:
            identification, fixture_diagnostics = _combined_fixture_identification()
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        treatment_input = TreatmentPlanningInput.from_identification(
            identification,
            diagnostics=fixture_diagnostics,
            planning_mode=TreatmentPlanningMode.SEMANTIC_ONLY_EXPERIMENTAL,
        )
        refs = [tooth.tooth_ref for tooth in identification.teeth]
        if not refs or any(ref is None for ref in refs):
            raise HTTPException(
                status_code=409, detail="Semantic-only artifact is missing tooth_ref"
            )
        upper_count = sum(1 for tooth in identification.teeth if tooth.instance.arch == "upper")
        lower_count = sum(1 for tooth in identification.teeth if tooth.instance.arch == "lower")
        if upper_count != 14 or lower_count != 14:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Validated real-case fixture must provide 14 upper and 14 lower "
                    f"semantic tooth instances; got upper={upper_count}, lower={lower_count}."
                ),
            )
        objectives = (
            TreatmentObjective(
                "semantic-only-experimental-review",
                TreatmentObjectiveType.ALIGNMENT,
                "Non-clinical experimental demonstration objective; explicit review required.",
                ((refs[0], ToothMovement(translation_x=0.2)),),
                assumptions=(
                    "This movement is a deterministic engineering demonstration, "
                    "not a clinical recommendation.",
                ),
            ),
        )
        try:
            session = treatment_sessions.create_from_treatment_input(
                case_id, treatment_input, objectives, progress_callback=progress_callback
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "planning_unavailable",
                    "message": (
                        "Planning could not be completed for the current semantic-only data."
                    ),
                    "reason": str(error),
                    "case_id": case_id,
                },
            ) from error
        if session.proposal.limitations:
            raise HTTPException(status_code=409, detail=list(session.proposal.limitations))
        return TreatmentPlanResponse(
            id=session.proposal.plan_id,
            case_id=case_id,
            stages=[],
            provenance=session.proposal.provenance,
            fixture=session.proposal.fixture,
            notes=(
                "TEST_FIXTURE semantic-only treatment proposal. Not a silent substitute for "
                "uploaded-case ToothInstanceNet processing."
            ),
            created_at=case.created_at,
        )

    raise HTTPException(
        status_code=503,
        detail=(
            "Treatment-plan generation requires completed real-case segmentation bound to this "
            "case. Run analysis on the uploaded STLs first. Fixture substitution is not used."
        ),
    )


class PipelineMarkerSeed(BaseModel):
    id: str | None = None
    point: list[float]


class PipelineProcessRequest(BaseModel):
    """Optional doctor marker seeds — not FDI identity."""

    markers: list[PipelineMarkerSeed] | None = None


@router.post("/{case_id}/pipeline/{arch}")
def process_case_pipeline(
    case_id: str,
    arch: str,
    payload: PipelineProcessRequest | None = Body(default=None),
) -> dict:
    """Run the configured real model pipeline and return engineering diagnostics.

    Optional body ``markers`` records doctor surface annotations (not FDI).
    The configured real model does **not** consume marker XYZ — markers are annotation /
    provenance only (``markers_consumed_by_segmentation=false``). Failures stay
    fail-closed — no fixture geometry.
    """
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise HTTPException(status_code=404, detail=f"No uploaded mesh for arch '{arch}'")
    result = process_uploaded_case(mesh.file_path, ArchType(arch), case_id=case_id).payload()
    if result.get("state") in {"model_unavailable", "blocked_by_environment", "segmentation_failed"}:
        import logging

        logging.getLogger(__name__).warning(
            "segmentation case=%s arch=%s state=%s truth=%s retry_available=%s blocker=%s",
            case_id,
            arch,
            result.get("state"),
            result.get("segmentation_truth_state"),
            result.get("retry_available"),
            result.get("runtime_blocker"),
        )
    # Persist per-vertex labels for case-sourced reconstruction whenever the
    # upload SHA matches the verified artifact member (labels only — never
    # substitute fixture STL bytes into reconstruction input).
    if result.get("backend") != "toothgroupnet":
        try:
            from engines.reconstruction.case_source import (
                labels_from_artifact_member_if_sha_matches,
                sha256_file,
            )
            from app.reconstruction_jobs import persist_arch_vertex_labels
            from app.reconstruction_store import fixture_root

            source_sha = sha256_file(Path(mesh.file_path))
            labels = labels_from_artifact_member_if_sha_matches(
                artifact_root=fixture_root(),
                arch=arch,
                source_sha=source_sha,
            )
            if labels is not None:
                persist_arch_vertex_labels(
                    case_id,
                    arch,
                    labels.tolist(),
                    source_mesh_sha256=source_sha,
                    label_source=f"artifact_labels_bound_by_sha:{ARTIFACT_ID}",
                )
        except Exception:
            # Label persistence is best-effort; reconstruction will fail closed later.
            pass
    recorded: list[dict] = []
    for item in list(payload.markers or []) if payload else []:
        point = item.point
        if len(point) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point):
            continue
        recorded.append(
            {
                "id": str(item.id or f"marker-{len(recorded) + 1}"),
                "arch": arch,
                "point": [float(point[0]), float(point[1]), float(point[2])],
                "role": "preparation_annotation",
                "fdi": None,
                "identity_established": False,
            }
        )
    # Persist the real segmented tooth meshes (input evidence for Verify presentation only).
    try:
        from app.cervical_presentation import (
            persist_clinical_teeth,
            sha256_file as _sha,
        )

        instances = result.get("tooth_instances") or []
        if instances:
            # Keep source instances for Verify; defer the CPU-heavy presentation derivation.
            persist_clinical_teeth(case_id, arch, _sha(Path(mesh.file_path)), list(instances))
    except Exception:
        pass  # best effort; Verify falls back to the clinical teeth unchanged
    # Honest provenance: markers are never consumed by ToothInstanceNet V1, and the Doctor
    # workflow no longer collects them (``markers_required=false``).
    result = {
        **result,
        "doctor_markers": recorded,
        "doctor_marker_count": len(recorded),
        "doctor_markers_seed_role": "annotation_only_not_consumed",
        "markers_required": False,
        "markers_consumed_by_segmentation": False,
    }
    from app.cervical_presentation import sha256_file as _run_sha
    from app.segmentation_runs import record_keep_all_run, record_run

    source_sha = _run_sha(Path(mesh.file_path))
    representation = result.get("crown_representation")
    if representation is not None:
        # A new ToothInstanceNet run names its representation explicitly.
        # A failure here must not fall back to the historical crown schema.
        record_keep_all_run(case_id, arch, source_sha, result, representation)
    else:
        try:
            record_run(case_id, arch, source_sha, result)
        except Exception:
            pass  # best effort; a missing record only means refresh re-runs segmentation
    return result


@router.get("/{case_id}/pipeline/{arch}/latest")
def latest_case_pipeline(case_id: str, arch: str) -> dict:
    """Persisted segmentation run for the current upload (``none`` / ``stale`` / ``ready`` / ``failed``)."""
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    from app.cervical_presentation import sha256_file as _run_sha
    from app.segmentation_runs import load_run

    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    current_sha = None
    if mesh is not None and Path(mesh.file_path).is_file():
        current_sha = _run_sha(Path(mesh.file_path))
    return load_run(case_id, arch, current_sha)


@router.get("/{case_id}/pipeline/{arch}/identity")
def case_pipeline_identity(case_id: str, arch: str) -> dict:
    """Derived FDI identity for the current segmentation run (never written into the run itself)."""
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    from app.cervical_presentation import sha256_file as _run_sha
    from app.tooth_identity import derive_identity, identity_artifact_sha256

    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    mesh_path = None
    if mesh is not None and Path(mesh.file_path).is_file():
        mesh_path = Path(mesh.file_path)
    current_sha = _run_sha(mesh_path) if mesh_path is not None else None
    payload = derive_identity(case_id, arch, mesh_path, current_sha)
    return {**payload, "artifact_sha256": identity_artifact_sha256(case_id, arch)}


@router.post("/{case_id}/processing")
def begin_processing(case_id: str) -> dict:
    try:
        return start_processing(case_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/processing/cancel")
def cancel_case_processing(case_id: str) -> dict:
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    try:
        return cancel_processing(case_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{case_id}/processing-status")
def get_processing_status(case_id: str) -> dict:
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    status = live_processing_status(case_id)
    if status is None:
        raise HTTPException(status_code=404, detail="No processing job exists for this case")
    return status


@router.post("/demo")
def create_engineering_demo() -> dict:
    """Create a visibly fixture-labeled complete pipeline demo."""
    case = Case(patient_reference="engineering-fixture-demo")
    case.mark_plan_generated()
    case_store.add(case)
    return {
        "case": _to_case_response(case),
        "review_bundle": review_bundle(treatment_sessions.create_engineering_fixture(case.id)),
    }


@router.get("/demo/v1x")
def open_v1x_doctor_demo() -> dict:
    """Open the frozen V1-X doctor-demo case and its TreatmentSession.

    Resolves ``ALIGNERSTUDIO_V1X_DEMO_CASE_ID`` / registry freeze. Does not create
    a new case, does not duplicate session state, and does not fabricate setup.
    """
    from domain.demo.v1x_demo_case import resolve_v1x_demo_case_id
    from domain.treatment_plan.v1_session_case_bridge import ensure_case_bound_to_session

    case_id = resolve_v1x_demo_case_id()
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"V1-X demo case {case_id} is not present in the configured case store. "
                "Start the API with scripts/dev_api_verified_segmentation.sh."
            ),
        )
    try:
        session = treatment_sessions.get(case_id)
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    ensure_case_bound_to_session(case, session)
    case_store.update(case)
    return {
        "case": _to_case_response(case),
        "review_bundle": review_bundle(session),
        "demo_case_id": case_id,
        "source": "v1x_doctor_demo",
    }


@router.get("/{case_id}/treatment")
def get_treatment(case_id: str) -> dict:
    try:
        return review_bundle(treatment_sessions.get(case_id))
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/edits")
def apply_treatment_edit(case_id: str, request: MovementEditRequest) -> dict:
    try:
        tooth_key = request.tooth_ref if request.tooth_ref is not None else request.tooth_number
        if tooth_key is None:
            raise ValueError("Either tooth_number or tooth_ref is required")
        payload = request.model_dump(
            exclude={
                "tooth_number",
                "tooth_ref",
                "reason",
                "restage",
                "max_abs_translation",
                "max_abs_rotation_degrees",
                "constraint_override",
            }
        )
        return review_bundle(
            treatment_sessions.apply_edit(
                case_id,
                tooth_key,
                payload,
                reason=request.reason,
                restage=request.restage,
                geometric_bounds=_geometric_bounds(request),
                constraint_override=request.constraint_override,
            )
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/reset")
def reset_treatment_tooth(case_id: str, request: ToothResetRequest) -> dict:
    try:
        tooth_key = request.tooth_ref if request.tooth_ref is not None else request.tooth_number
        if tooth_key is None:
            raise ValueError("Either tooth_number or tooth_ref is required")
        return review_bundle(treatment_sessions.reset_tooth(case_id, tooth_key))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/reset-all")
def reset_all_treatment_edits(case_id: str) -> dict:
    try:
        return review_bundle(treatment_sessions.reset_all(case_id))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/recalculate")
def recalculate_treatment(case_id: str) -> dict:
    try:
        return review_bundle(treatment_sessions.recalculate(case_id))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/edits/batch")
def apply_treatment_edits_batch(case_id: str, request: BatchMovementEditRequest) -> dict:
    """WP-05 multi-tooth target edit with a single restage/validate pass."""
    try:
        edits: list[tuple[int | str, dict]] = []
        for item in request.edits:
            tooth_key = item.tooth_ref if item.tooth_ref is not None else item.tooth_number
            if tooth_key is None:
                raise ValueError("Each edit requires tooth_number or tooth_ref")
            payload = item.model_dump(
                exclude={
                    "tooth_number",
                    "tooth_ref",
                    "reason",
                    "restage",
                    "max_abs_translation",
                    "max_abs_rotation_degrees",
                    "constraint_override",
                }
            )
            edits.append((tooth_key, payload))
        return review_bundle(
            treatment_sessions.apply_edits(
                case_id,
                edits,
                reason=request.reason,
                geometric_bounds=_geometric_bounds(request),
                constraint_override=request.constraint_override,
            )
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/{case_id}/treatment/versions")
def list_treatment_versions(case_id: str) -> dict:
    try:
        return {"versions": treatment_sessions.list_versions(case_id)}
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/versions")
def save_treatment_version(case_id: str, request: SetupVersionSaveRequest) -> dict:
    try:
        return review_bundle(
            treatment_sessions.save_version(
                case_id,
                description=request.description,
                author_source=request.author_source or "doctor",
            )
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/versions/restore")
def restore_treatment_version(case_id: str, request: SetupVersionRestoreRequest) -> dict:
    try:
        return review_bundle(
            treatment_sessions.restore_version(case_id, request.version_id)
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/versions/compare")
def compare_treatment_versions(case_id: str, request: SetupVersionCompareRequest) -> dict:
    try:
        return treatment_sessions.compare_versions(
            case_id, request.left_version_id, request.right_version_id
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/staging/regenerate")
def regenerate_treatment_staging(case_id: str, request: StagingRegenerateRequest) -> dict:
    """WP-06 explicit staging regenerate — does not silently rebase a stale plan."""
    try:
        return review_bundle(
            treatment_sessions.regenerate_staging(
                case_id,
                description=request.description,
                author_source=request.author_source or "doctor",
            )
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{case_id}/treatment/staging/versions")
def list_staging_versions(case_id: str) -> dict:
    try:
        return {"versions": treatment_sessions.list_staging_versions(case_id)}
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/treatment/staging/versions")
def save_staging_version(case_id: str, request: StagingVersionSaveRequest) -> dict:
    try:
        return review_bundle(
            treatment_sessions.save_staging_version(
                case_id,
                description=request.description,
                author_source=request.author_source or "doctor",
            )
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/staging/versions/restore")
def restore_staging_version(case_id: str, request: StagingVersionRestoreRequest) -> dict:
    try:
        return review_bundle(
            treatment_sessions.restore_staging_version(case_id, request.staging_version_id)
        )
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{case_id}/treatment/proposals")
def get_treatment_proposals(case_id: str) -> dict:
    try:
        bundle = review_bundle(treatment_sessions.get(case_id))
        return {"iprSites": bundle["iprSites"], "attachmentSites": bundle["attachmentSites"]}
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


class IPRStatusRequest(BaseModel):
    status: str


class IPRAmountRequest(BaseModel):
    amount: float


class AttachmentStatusRequest(BaseModel):
    status: str


@router.patch("/{case_id}/treatment/proposals/ipr/{site_id}/status")
def patch_ipr_status(case_id: str, site_id: str, body: IPRStatusRequest) -> dict:
    try:
        return review_bundle(treatment_sessions.set_ipr_status(case_id, site_id, body.status))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/{case_id}/treatment/proposals/ipr/{site_id}/amount")
def patch_ipr_amount(case_id: str, site_id: str, body: IPRAmountRequest) -> dict:
    try:
        return review_bundle(treatment_sessions.modify_ipr_amount(case_id, site_id, body.amount))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.patch("/{case_id}/treatment/proposals/attachments/{site_id}/status")
def patch_attachment_status(case_id: str, site_id: str, body: AttachmentStatusRequest) -> dict:
    try:
        return review_bundle(
            treatment_sessions.set_attachment_status(case_id, site_id, body.status)
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/treatment/proposals/reset")
def reset_treatment_proposals(case_id: str) -> dict:
    try:
        return review_bundle(treatment_sessions.reset_proposals(case_id))
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


class SetupAlternativeRequest(BaseModel):
    alternative_id: str


class ProductionSourceSelectRequest(BaseModel):
    stage_index: int | None = None
    source_kind: str = "selected_stage"


@router.post("/{case_id}/treatment/setup-alternatives/select")
def select_setup_alternative(case_id: str, body: SetupAlternativeRequest) -> dict:
    """Doctor accepts a validated assisted setup alternative."""
    try:
        return review_bundle(
            treatment_sessions.select_setup_alternative(case_id, body.alternative_id)
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/{case_id}/treatment/planning-intelligence")
def get_planning_intelligence(case_id: str) -> dict:
    try:
        session = treatment_sessions.ensure_planning_intelligence(case_id)
        bundle = review_bundle(session)
        payload = bundle.get("planningIntelligence")
        if payload is None:
            raise TreatmentSessionError("Planning intelligence unavailable for this case")
        return payload
    except TreatmentSessionError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/reconstruction/jobs")
def submit_reconstruction_rebuild(case_id: str) -> dict:
    """UX-2R: start PRESENTATION_ONLY dental surface reconstruction (does not mutate TreatmentSession)."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.reconstruction_jobs import (
        ReconstructionInputError,
        ReconstructionJobConflict,
        submit_case_reconstruction_job,
    )

    from app.boundary_review_service import BoundaryReviewError, accepted_boundary_snapshot

    try:
        snapshot = accepted_boundary_snapshot(case_id)
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error
    if not snapshot["gate"]["ready"]:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "BOUNDARY_REVIEW_INCOMPLETE",
                "message": "Every tooth boundary must be accepted by the doctor before reconstruction.",
                "gate": snapshot["gate"],
            },
        )
    try:
        return submit_case_reconstruction_job(case_id, boundary_snapshot=snapshot)
    except ReconstructionJobConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ReconstructionInputError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


class BoundaryComputeRequest(BaseModel):
    arch: str
    variant: str = "D_harmonic_igl_isoline"
    markers: list[list[float]] | None = None


class BoundaryEditRequest(BaseModel):
    arch: str
    tooth_instance_id: int
    operation: str  # sculpt | smooth
    center: list[float]
    radius: float = 1.5
    strength: float = 0.25


class BoundaryJobRequest(BaseModel):
    variant: str = "D_harmonic_igl_isoline"
    markers_by_arch: dict[str, list[list[float]] | None] | None = None
    force: bool = False


class BoundaryAcceptItem(BaseModel):
    arch: str
    tooth_instance_id: int
    fingerprint: str


class BoundaryAcceptRequest(BaseModel):
    scope: str  # valid | items
    items: list[BoundaryAcceptItem] = Field(default_factory=list)
    via: str | None = None  # accept_valid | accept_tooth | done_reviewing


def _boundary_http_error(error: Exception) -> HTTPException:
    status = int(getattr(error, "status_code", 400))
    return HTTPException(status_code=status, detail=str(error))


@router.post("/{case_id}/boundaries/jobs")
def submit_boundary_compute_job(case_id: str, body: BoundaryJobRequest | None = Body(default=None)) -> dict:
    """Start (or join) the case boundary compute job; poll GET .../boundaries/jobs/{job_id}."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.boundary_jobs import submit_boundary_job
    from app.boundary_review_service import BoundaryReviewError

    request = body or BoundaryJobRequest()
    try:
        return submit_boundary_job(
            case_id,
            variant=request.variant,
            markers_by_arch=request.markers_by_arch,
            force=request.force,
        )
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error


@router.get("/{case_id}/boundaries/jobs/{job_id}")
def get_boundary_compute_job(case_id: str, job_id: str) -> dict:
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.boundary_jobs import get_active_boundary_job, get_boundary_job

    job = get_active_boundary_job(case_id) if job_id == "active" else get_boundary_job(job_id)
    if job is None or job.get("case_id") != case_id:
        raise HTTPException(status_code=404, detail="Boundary job not found")
    return job


@router.get("/{case_id}/boundaries/review")
def get_boundary_review(case_id: str) -> dict:
    """Authoritative per-tooth boundary status + Next gate (one acceptance rule)."""
    from app.boundary_review_service import BoundaryReviewError, case_review

    try:
        return case_review(case_id)
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error


@router.post("/{case_id}/boundaries/review/accept")
def accept_boundary_review(case_id: str, body: BoundaryAcceptRequest) -> dict:
    """Record doctor acceptance without changing geometry; INVALID/STALE are refused."""
    from app.boundary_review_service import BoundaryReviewError, accept_boundaries

    try:
        return accept_boundaries(
            case_id,
            scope=body.scope,
            items=[item.model_dump() for item in body.items],
            via=body.via,
        )
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error


@router.post("/{case_id}/boundaries/compute")
def compute_presentation_boundaries(case_id: str, body: BoundaryComputeRequest) -> dict:
    """Synchronous single-arch compute (scripts/tests). The UI uses /boundaries/jobs."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if body.arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail="arch must be upper or lower")
    from app.boundary_review_service import BoundaryReviewError, compute_arch_boundaries

    try:
        package = compute_arch_boundaries(
            case_id, body.arch, variant=body.variant, markers=body.markers
        )
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error
    return {
        "case_id": case_id,
        "arch": body.arch,
        "truth_class": "PRESENTATION_ONLY",
        "clinical_truth_unchanged": True,
        "package": package,
    }


@router.post("/{case_id}/boundaries/edit")
def edit_presentation_boundary(case_id: str, body: BoundaryEditRequest) -> dict:
    """Doctor Sculpt/Smooth on the current boundary polyline; persisted and re-reviewed at once."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.boundary_review_service import BoundaryReviewError, edit_boundary

    try:
        return edit_boundary(
            case_id,
            arch=body.arch,
            tooth_instance_id=body.tooth_instance_id,
            operation=body.operation,
            center=body.center,
            radius=body.radius,
            strength=body.strength,
        )
    except BoundaryReviewError as error:
        raise _boundary_http_error(error) from error


@router.get("/{case_id}/boundaries/{arch}")
def get_presentation_boundaries(case_id: str, arch: str) -> dict:
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail="arch must be upper or lower")
    from app.boundary_store import load_boundary_package_json, load_doctor_boundary_overrides

    package = load_boundary_package_json(case_id, arch)
    return {
        "case_id": case_id,
        "arch": arch,
        "package": package,
        "doctor_overrides": {
            str(k): v for k, v in load_doctor_boundary_overrides(case_id, arch).items()
        },
        "truth_class": "PRESENTATION_ONLY",
    }

def _automatic_reconstruction_inputs(case_id: str, arch: str):
    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    if arch not in ALLOWED_ARCHES:
        raise HTTPException(status_code=400, detail=f"arch must be one of {sorted(ALLOWED_ARCHES)}")
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    upload = Path(mesh.file_path) if mesh is not None and Path(mesh.file_path).is_file() else None
    artifact = next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )
    return upload, artifact


@router.post("/{case_id}/reconstruction/automatic/{arch}")
def start_automatic_reconstruction(case_id: str, arch: str, force: bool = False) -> dict:
    """Start (or join) Automatic Reconstruction for one arch of the current case."""
    from app.automatic_reconstruction import start, status

    upload, artifact = _automatic_reconstruction_inputs(case_id, arch)
    if upload is None or artifact is None:
        return {**status(case_id, arch, None, None), "state": "failed", "failure_code": "source_missing"}
    return start(case_id, arch, upload, artifact, force=force)


@router.get("/{case_id}/reconstruction/automatic/{arch}")
def get_automatic_reconstruction(case_id: str, arch: str) -> dict:
    """Per-arch state: none / preparing / reconstructing / ready / failed / stale."""
    from app.automatic_reconstruction import status

    upload, artifact = _automatic_reconstruction_inputs(case_id, arch)
    return status(case_id, arch, upload, artifact)


@router.get("/{case_id}/reconstruction/automatic/{arch}/mesh")
def get_automatic_reconstruction_mesh(case_id: str, arch: str):
    """Rebuilt presentation base (binary STL, source frame) of a current READY arch only."""
    from fastapi.responses import FileResponse

    from app.automatic_reconstruction import rebuilt_mesh

    upload, artifact = _automatic_reconstruction_inputs(case_id, arch)
    found = rebuilt_mesh(case_id, arch, upload, artifact)
    if found is None:
        raise HTTPException(status_code=409, detail="No current rebuilt model for this arch")
    path, sha = found
    return FileResponse(
        path,
        media_type="model/stl",
        headers={"X-Reconstruction-Artifact-Sha256": sha, "Cache-Control": "no-store"},
    )


class VerifyToothDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str
    fdi: int | None = None


class VerifyMissingFdiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arch: str
    fdi: int
    action: str
    confirm_tooth_instance_ids: list[str] | None = None


class VerifyArchDentitionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arch: str
    present_fdi: list[int]
    excluded_tooth_ref: str


class VerifyAcceptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_sha256: str | None = None


_VERIFY_CONTEXT_CACHE: dict[str, tuple[tuple, dict[str, dict]]] = {}
_AUTOMATIC_DRAFT_CONTEXT_CACHE: dict[str, tuple[tuple, dict[str, dict]]] = {}
_AUTOMATIC_DRAFT_CONTEXT_CACHE_LOCK = threading.Lock()


def _verify_review_stamp(case_id: str, arches: list[str]) -> tuple:
    """File stats of every input the Verify contexts read; any change recomputes them."""
    from app import automatic_reconstruction as ar
    from app import cervical_presentation, gingiva_presentation, segmentation_runs, tooth_identity
    from app.config import CASE_STORE_PATH

    def stat(path: Path) -> tuple:
        try:
            info = path.stat()
        except OSError:
            return (str(path), None)
        return (str(path), info.st_mtime_ns, info.st_size)

    parts: list[tuple] = [
        stat(Path(CASE_STORE_PATH)),
        stat(cervical_presentation.store_dir(case_id)),
        stat(gingiva_presentation.store_dir(case_id)),
    ]
    for arch in arches:
        parts += [
            stat(segmentation_runs._record_path(case_id, arch)),
            stat(tooth_identity._cache_path(case_id, arch)),
            stat(ar._record_path(case_id, arch)),
            ("job", arch, (case_id, arch) in ar._JOBS),
        ]
    return tuple(parts)


def _attach_tooth_isolation(case_id: str, arch: str, ctx: dict) -> None:
    """Read-only quality of the stored tooth meshes. Does not write the review or the run."""
    if ctx.get("problems"):
        return
    binding = ctx.get("binding") or {}
    source = binding.get("source_scan_sha256")
    segmentation = binding.get("segmentation_artifact_sha256")
    if not source or not segmentation:
        return
    from app import segmentation_runs
    from engines.segmentation.tooth_isolation import validate_stored_instances

    run = segmentation_runs.load_run(case_id, arch, source)
    if run.get("state") != "ready":
        return
    result = run.get("result") or {}
    instances = result.get("tooth_instances") or []
    if not instances:
        return
    expected = [tooth["tooth_instance_id"] for tooth in ctx.get("teeth") or [] if tooth.get("tooth_instance_id")]
    excluded = result.get("excluded_fragment_count")
    ctx["tooth_isolation"] = validate_stored_instances(
        instances,
        arch=arch,
        source_upload_sha256=source,
        segmentation_artifact_sha256=segmentation,
        expected_tooth_refs=expected,
        excluded_fragment_count=excluded if isinstance(excluded, int) else None,
    )
    if run.get("schema") != segmentation_runs.RUN_SCHEMA_V2:
        return
    from engines.segmentation.keep_all_crowns import REPRESENTATION_SCHEMA, crown_binding
    from engines.segmentation.tooth_isolation import membership_sha256

    representation = run.get("crown_representation")
    report = ctx["tooth_isolation"]
    failures = list(report.get("hard_failures") or [])
    if not isinstance(representation, dict) or representation.get("schema") != REPRESENTATION_SCHEMA:
        failures.append(
            {
                "code": "corrupt_crown_representation",
                "classification": "technical",
                "detail": "A new run is missing the keep-all crown representation.",
            }
        )
    else:
        by_ref = {tooth["tooth_ref"]: tooth for tooth in report.get("teeth") or []}
        for declared in representation.get("teeth") or []:
            if not isinstance(declared, dict):
                continue
            ref = declared.get("tooth_ref")
            got = by_ref.get(ref)
            if got is None or got.get("derived_mesh_sha256") != declared.get("derived_mesh_sha256"):
                failures.append(
                    {
                        "code": "corrupt_crown_mesh",
                        "classification": "technical",
                        "tooth_ref": ref,
                        "detail": "The stored crown does not match the keep-all mesh hash.",
                    }
                )
            indices = declared.get("source_face_indices") or []
            if membership_sha256(indices) != declared.get("source_face_membership_sha256"):
                failures.append(
                    {
                        "code": "corrupt_crown_membership",
                        "classification": "technical",
                        "tooth_ref": ref,
                        "detail": "The stored source-face membership does not match its hash.",
                    }
                )
        for finding in (representation.get("quality") or {}).get("hard_failures") or []:
            if isinstance(finding, dict):
                failures.append(finding)
        ctx["crown_binding"] = crown_binding(representation, segmentation)
    if failures != list(report.get("hard_failures") or []):
        report["hard_failures"] = failures
        report["status"] = "invalid"


def _verify_review_contexts(case_id: str) -> dict[str, dict]:
    """Current rebuild + identity of every scanned arch, as the Verify review binds to them."""
    from app.automatic_reconstruction import status
    from app.verify_review import arch_context

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    arches = [arch for arch in ("upper", "lower") if any(a.arch == arch for a in case.meshes)]
    stamp = _verify_review_stamp(case_id, arches)
    cached = _VERIFY_CONTEXT_CACHE.get(case_id)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    contexts: dict[str, dict] = {}
    for arch in arches:
        upload, artifact = _automatic_reconstruction_inputs(case_id, arch)
        rebuild = status(case_id, arch, upload, artifact)
        identity = case_pipeline_identity(case_id, arch)
        contexts[arch] = arch_context(arch, rebuild, identity)
        _attach_tooth_isolation(case_id, arch, contexts[arch])
    if stamp == _verify_review_stamp(case_id, arches):
        _VERIFY_CONTEXT_CACHE[case_id] = (stamp, contexts)
    return contexts


def _automatic_draft_review_contexts(case_id: str) -> dict[str, dict]:
    """Current segmentation + identity for planning, without requiring a rebuild."""
    from app import segmentation_runs
    from app import tooth_identity
    from app.cervical_presentation import sha256_file
    from app.verify_review import segmentation_arch_context

    case = case_store.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    arches = [arch for arch in ("upper", "lower") if any(a.arch == arch for a in case.meshes)]
    source_by_arch: dict[str, tuple[Path | None, str | None]] = {}
    stamp_parts: list[tuple[str, str, str | None, str | None, str | None]] = []
    for arch in arches:
        upload, _ = _automatic_reconstruction_inputs(case_id, arch)
        source_sha = sha256_file(upload) if upload is not None else None
        run_path = segmentation_runs._record_path(case_id, arch)
        identity_path = tooth_identity._cache_path(case_id, arch)
        run_sha = sha256_file(run_path) if run_path.is_file() else None
        identity_sha = sha256_file(identity_path) if identity_path.is_file() else None
        source_by_arch[arch] = (upload, source_sha)
        stamp_parts.append(
            (arch, str(upload) if upload else "", source_sha, run_sha, identity_sha)
        )
    stamp = tuple(stamp_parts)
    with _AUTOMATIC_DRAFT_CONTEXT_CACHE_LOCK:
        cached = _AUTOMATIC_DRAFT_CONTEXT_CACHE.get(case_id)
        if cached is not None and cached[0] == stamp:
            return cached[1]

    contexts: dict[str, dict] = {}
    for arch in arches:
        upload, source_sha = source_by_arch[arch]
        run = segmentation_runs.load_run(case_id, arch, source_sha)
        identity = tooth_identity.derive_identity(
            case_id, arch, upload, source_sha, run=run
        )
        identity = {
            **identity,
            "artifact_sha256": tooth_identity.identity_artifact_sha256(case_id, arch),
        }
        stamp_parts[arches.index(arch)] = (
            stamp_parts[arches.index(arch)][0],
            stamp_parts[arches.index(arch)][1],
            stamp_parts[arches.index(arch)][2],
            stamp_parts[arches.index(arch)][3],
            identity["artifact_sha256"],
        )
        contexts[arch] = segmentation_arch_context(
            arch, run, identity, source_sha or ""
        )
    stamp = tuple(stamp_parts)
    with _AUTOMATIC_DRAFT_CONTEXT_CACHE_LOCK:
        _AUTOMATIC_DRAFT_CONTEXT_CACHE[case_id] = (stamp, contexts)
        while len(_AUTOMATIC_DRAFT_CONTEXT_CACHE) > 8:
            _AUTOMATIC_DRAFT_CONTEXT_CACHE.pop(next(iter(_AUTOMATIC_DRAFT_CONTEXT_CACHE)))
    return contexts


def _verify_review_call(fn: Callable[[], dict]) -> dict:
    from app.verify_review import ReviewError

    try:
        return fn()
    except ReviewError as error:
        raise HTTPException(
            status_code=error.status, detail={"code": error.code, "message": error.detail}
        ) from error


@router.get("/{case_id}/verify-review")
def get_verify_review(case_id: str) -> dict:
    """Verify Teeth review: model proposals, doctor decisions, deterministic checks, acceptance."""
    from app.confirmed_absence import current as current_confirmed_absence
    from app.verify_review import get_review

    view = get_review(case_id, _verify_review_contexts(case_id))
    if view["state"] == "unavailable":
        # Show saved scan-bound observations even while a rebuild is pending.
        view["absent_fdi"] = current_confirmed_absence(
            case_id, _automatic_draft_review_contexts(case_id)
        )
    return view


@router.get("/{case_id}/verify-review/automatic-draft")
def get_automatic_verify_review_draft(case_id: str) -> dict:
    """Source-bound planning draft for Automatic mode; never a doctor acceptance."""
    from app.verify_review import automatic_draft_state

    contexts = _automatic_draft_review_contexts(case_id)
    return _verify_review_call(lambda: automatic_draft_state(case_id, contexts))


@router.put("/{case_id}/verify-review/teeth/{tooth_instance_id}")
def put_verify_tooth_decision(
    case_id: str, tooth_instance_id: str, request: VerifyToothDecisionRequest
) -> dict:
    """Doctor decision for one tooth: override / confirm / missing / clear."""
    from app.verify_review import set_decision

    contexts = _verify_review_contexts(case_id)
    return _verify_review_call(
        lambda: set_decision(case_id, contexts, tooth_instance_id, request.decision, request.fdi)
    )


@router.put("/{case_id}/verify-review/missing-fdi")
def put_verify_missing_fdi(case_id: str, request: VerifyMissingFdiRequest) -> dict:
    """Record an absent FDI position and optional, explicitly requested proposal confirmations."""
    from app.confirmed_absence import set_position
    from app.verify_review import ReviewError, get_review, set_absent_fdi

    segmentation_contexts = _automatic_draft_review_contexts(case_id)
    review_contexts = _verify_review_contexts(case_id)

    def save() -> dict:
        # An empty chart position can be recorded as soon as segmentation is current.
        # Instance confirmations still require the exact reconstructed review binding.
        review_current = bool(review_contexts) and all(
            not context["problems"] for context in review_contexts.values()
        )
        if request.confirm_tooth_instance_ids and not review_current:
            raise ReviewError(
                "rebuild_not_current", 409,
                "Tooth instance confirmations require a current reconstruction.",
            )
        if review_current:
            set_absent_fdi(
                case_id, review_contexts, request.arch, request.fdi,
                request.action, request.confirm_tooth_instance_ids,
            )
        absent_fdi = set_position(
            case_id, segmentation_contexts, request.arch, request.fdi, request.action
        )
        view = get_review(case_id, review_contexts)
        if view["state"] == "unavailable":
            view["absent_fdi"] = absent_fdi
        return view

    return _verify_review_call(save)


@router.put("/{case_id}/verify-review/arch-dentition")
def put_verify_arch_dentition(case_id: str, request: VerifyArchDentitionRequest) -> dict:
    """Record the doctor's complete arch list and a reviewed excess source segment."""
    from app.confirmed_dentition import set_arch
    from app.verify_review import automatic_draft_state

    contexts = _automatic_draft_review_contexts(case_id)

    def save() -> dict:
        set_arch(case_id, contexts, request.arch, request.present_fdi, request.excluded_tooth_ref)
        return automatic_draft_state(case_id, contexts)

    return _verify_review_call(save)


@router.post("/{case_id}/verify-review/accept")
def post_verify_accept(case_id: str, request: VerifyAcceptRequest) -> dict:
    """Doctor acceptance of the reviewed case state (blocked while any check fails)."""
    from app.verify_review import accept

    contexts = _verify_review_contexts(case_id)
    return _verify_review_call(lambda: accept(case_id, contexts, request.review_sha256))


@router.get("/{case_id}/verify-review/accepted")
def get_verify_accepted(case_id: str) -> dict:
    """Accepted Screen 2 state handed to Screen 3; 409 unless accepted and current."""
    from app.verify_review import accepted_state

    contexts = _verify_review_contexts(case_id)
    return _verify_review_call(lambda: accepted_state(case_id, contexts))


@router.get("/{case_id}/reconstruction/jobs/{job_id}")
def get_reconstruction_rebuild_job(case_id: str, job_id: str) -> dict:
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.reconstruction_jobs import reconstruction_job_for_case

    job = reconstruction_job_for_case(case_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Reconstruction job not found")
    return job


@router.get("/{case_id}/reconstruction")
def get_reconstruction_presentation(case_id: str) -> dict:
    """Latest validated PRESENTATION_ONLY reconstruction meshes for StageViewer merge."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.reconstruction_jobs import active_reconstruction_job_for_case
    from app.reconstruction_store import load_latest, presentation_payload

    latest = load_latest(case_id)
    prefer_rebuild = bool(
        isinstance(latest, dict)
        and latest.get("validation_ok")
        and latest.get("algorithm")
        in {
            "source_face_plus_g3_cervical_stitch",
            "source_constrained_meshlib_remesh",
            "boundary_loop_plus_meshlib_remesh",
        }
        and (latest.get("meshes") or [])
    )
    payload = presentation_payload(case_id, prefer_rebuild=prefer_rebuild)
    # Older completed TGNet runs may predate the source-bound viewer package. Rebuild that
    # presentation lazily from the persisted run and exact S4 face artifact; never rerun inference.
    if payload is None and not prefer_rebuild:
        try:
            from app.cervical_presentation import sha256_file
            from app.reconstruction_store import save_labeled_source_package
            from app.segmentation_presentation import build_package_from_real_runs
            from app.segmentation_runs import load_run

            case = case_store.get(case_id)
            run_results: dict[str, dict] = {}
            if case is not None:
                for arch in ("upper", "lower"):
                    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
                    if mesh is None or not Path(mesh.file_path).is_file():
                        run_results = {}
                        break
                    source_sha = sha256_file(Path(mesh.file_path))
                    stored = load_run(case_id, arch, source_sha)
                    if stored.get("state") != "ready" or not isinstance(stored.get("result"), dict):
                        run_results = {}
                        break
                    run_results[arch] = stored["result"]
            if set(run_results) == {"upper", "lower"}:
                generated = build_package_from_real_runs(
                    case_id,
                    run_results["upper"],
                    run_results["lower"],
                )
                if generated is not None:
                    save_labeled_source_package(case_id, generated)
                    payload = presentation_payload(case_id, prefer_rebuild=False)
        except Exception as error:  # noqa: BLE001 - viewer data remains unavailable on failure
            logger.warning("SEGMENTATION_PRESENTATION_HYDRATE_FAILED case_id=%s error=%s", case_id, error)
    # The S7.7 cervical design is an explicitly unaccepted presentation layer. Load only
    # source-bound persisted sidecars; never substitute it for the validated printable STL.
    if isinstance(payload, dict):
        import hashlib

        import numpy as np

        from app.automatic_reconstruction import _load_record, store_dir
        from app.segmentation_runs import load_run

        design_layers = []
        patient_notes = []
        patient_failed = False
        for arch in ("upper", "lower"):
            record = _load_record(case_id, arch)
            if not isinstance(record, dict):
                continue
            patient = ((record.get("artifacts") or {}).get("patient_gingiva") or {})
            if patient.get("state") == "failed":
                patient_failed = True
                patient_notes.append(f"{arch}: reconstruction failed")
                continue
            filename = patient.get("file")
            if not isinstance(filename, str) or not filename.endswith(".patient-gingiva.npz"):
                continue
            path = store_dir(case_id) / filename
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != patient.get("sha256"):
                patient_failed = True
                patient_notes.append(f"{arch}: artifact hash mismatch")
                continue
            source_sha = (record.get("provenance") or {}).get("source_scan_sha256")
            run = load_run(case_id, arch, source_sha)
            labels_sha = (((run.get("result") or {}).get("segmentation_artifact") or {}).get("sha256"))
            with np.load(path, allow_pickle=False) as design:
                if str(design["source_scan_sha256"].item()) != source_sha:
                    continue
                if str(design["source_label_sha256"].item()) != labels_sha:
                    continue
                design_layers.append({
                    "arch": arch,
                    "toothRef": f"patient-gingiva:{arch}",
                    "instanceId": -1,
                    "role": "gingiva",
                    "vertices": design["vertices"].tolist(),
                    "faces": design["faces"].tolist(),
                    "geometryClassification": "PRESENTATION_ONLY",
                    "presentationOnly": True,
                    "toothDeviationMm": float(design["tooth_deviation_mm"]),
                    "cervicalBandDeviationMm": float(design["cervical_band_deviation_mm"]),
                })
                patient_notes.append(
                    f"{arch}: presentation gingiva for review. Tooth deviation "
                    f"{float(design['tooth_deviation_mm'])} mm. "
                    f"0.85 mm neck band deviation {float(design['cervical_band_deviation_mm'])} mm. "
                    "Open at the tooth sockets. Not manufacturing-ready."
                )
        if design_layers or patient_failed:
            payload = {
                **payload,
                "gingiva": design_layers,
                "designed_gingiva_preview": bool(design_layers),
                "patient_gingiva_status": "failed" if patient_failed and not design_layers else "review",
                "patient_gingiva_note": " ".join(patient_notes),
            }
        elif isinstance(payload, dict):
            pass
        for arch in ("upper", "lower"):
            if any(layer.get("arch") == arch for layer in design_layers):
                continue
            record = _load_record(case_id, arch)
            if not isinstance(record, dict):
                continue
            if ((record.get("artifacts") or {}).get("patient_gingiva") or {}).get("state") == "failed":
                continue
            artifact = ((record.get("artifacts") or {}).get("designed_gingiva") or {})
            filename = artifact.get("file")
            if not isinstance(filename, str) or not filename.endswith(".designed-gingiva.npz"):
                continue
            path = store_dir(case_id) / filename
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != artifact.get("sha256"):
                continue
            source_sha = (record.get("provenance") or {}).get("source_scan_sha256")
            run = load_run(case_id, arch, source_sha)
            labels_sha = (((run.get("result") or {}).get("segmentation_artifact") or {}).get("original_artifact_sha256"))
            with np.load(path, allow_pickle=False) as design:
                if str(design["source_scan_sha256"].item()) != source_sha:
                    continue
                if str(design["source_label_sha256"].item()) != labels_sha:
                    continue
                design_layers.append({
                    "arch": arch,
                    "toothRef": f"s7.7:{arch}:designed-gingiva-preview",
                    "instanceId": -1,
                    "role": "gingiva",
                    "vertices": design["vertices"].tolist(),
                    "faces": design["faces"].tolist(),
                    "geometryClassification": "PRESENTATION_ONLY_UNACCEPTED_PREVIEW",
                    "presentationOnly": True,
                })
        if design_layers:
            payload = {
                **(payload or {}),
                "gingiva": design_layers,
                "designed_gingiva_preview": True,
                **(
                    {"patient_gingiva_status": "review", "patient_gingiva_note": " ".join(patient_notes)}
                    if patient_notes
                    else {}
                ),
            }
    active = active_reconstruction_job_for_case(case_id)
    if payload is None and active is None:
        raise HTTPException(status_code=404, detail="No reconstruction artifact for case")
    truth = (
        str(payload.get("truth_state"))
        if isinstance(payload, dict) and payload.get("truth_state")
        else "PRESENTATION_ONLY"
    )
    return {
        "case_id": case_id,
        "active_job": active,
        "presentation": payload,
        "truth_state": truth,
        "clinical_segmentation_unchanged": True,
    }


@router.get("/{case_id}/dental-intelligence")
def get_dental_intelligence(case_id: str) -> dict:
    """Dental Intelligence 2.0 — truth-preserving clinical intelligence document (WP-02)."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.intelligence_store import (
        build_and_store_dental_intelligence,
        get_dental_intelligence_record,
    )

    record = get_dental_intelligence_record(case_id)
    if record is not None:
        return record
    try:
        return build_and_store_dental_intelligence(case_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{case_id}/dental-intelligence/rebuild")
def rebuild_dental_intelligence(case_id: str) -> dict:
    """Rebuild Dental Intelligence 2.0 from the persisted completed segmentation record."""
    if case_store.get(case_id) is None:
        raise HTTPException(status_code=404, detail="Case not found")
    from app.intelligence_store import build_and_store_dental_intelligence

    try:
        return build_and_store_dental_intelligence(case_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/{case_id}/export")
def export_treatment(case_id: str) -> FileResponse:
    try:
        package = treatment_sessions.export(case_id, Path(UPLOAD_DIR) / f"{case_id}-export")
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return FileResponse(
        package.zip_path,
        media_type="application/zip",
        filename=f"alignerstudio-{case_id}-export.zip",
        headers={"X-AlignerStudio-Manifest": manifest_header(package)},
    )


@router.post("/{case_id}/production/source")
def select_production_source(case_id: str, body: ProductionSourceSelectRequest) -> dict:
    """WP-10: explicitly select the production source stage/target (never silent)."""
    try:
        session = treatment_sessions.select_production_source(
            case_id,
            stage_index=body.stage_index,
            source_kind=body.source_kind,
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return review_bundle(session)


@router.post("/{case_id}/production/source/clear")
def clear_production_source(case_id: str) -> dict:
    """WP-10: clear production source selection."""
    try:
        session = treatment_sessions.clear_production_source(case_id)
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return review_bundle(session)


@router.post("/{case_id}/export/verify")
def verify_treatment_export(case_id: str) -> dict:
    """Export then re-open the package and verify manifest/file hashes."""
    try:
        return treatment_sessions.verify_export(
            case_id, Path(UPLOAD_DIR) / f"{case_id}-export-verify"
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/{case_id}/demo-workspace")
def get_demo_workspace(case_id: str) -> dict:
    """Read-only presentation of one imported Keep-All case. Writes nothing."""
    from app.demo_workspace import DemoWorkspaceError, load_demo_workspace

    try:
        return load_demo_workspace(case_id)["document"]
    except DemoWorkspaceError as error:
        raise HTTPException(status_code=error.status, detail={"code": error.code, "message": error.code}) from error


@router.get("/{case_id}/demo-workspace/scan/{arch}")
def get_demo_original_scan(case_id: str, arch: str) -> Response:
    """Original scan bytes for the scan-only demo. The file is not rewritten."""
    from app.demo_workspace import DemoWorkspaceError, original_scan_bytes

    try:
        data, digest = original_scan_bytes(case_id, arch)
    except DemoWorkspaceError as error:
        raise HTTPException(
            status_code=error.status, detail={"code": error.code, "message": error.code}
        ) from error
    return Response(
        content=data,
        media_type="model/stl",
        headers={
            "X-Scan-Sha256": digest,
            "X-AlignerStudio-Demo-Workspace": "true",
            "Cache-Control": "no-store",
        },
    )


@router.get("/{case_id}/demo-workspace/geometry")
def get_demo_workspace_geometry(case_id: str, blob_sha256: str) -> Response:
    from app.demo_workspace import DemoWorkspaceError, load_demo_workspace

    try:
        packed = load_demo_workspace(case_id)
    except DemoWorkspaceError as error:
        raise HTTPException(status_code=error.status, detail={"code": error.code, "message": error.code}) from error
    if blob_sha256 != packed["document"]["blob_sha256"]:
        raise HTTPException(status_code=409, detail={"code": "geometry_blob_changed", "message": "geometry_blob_changed"})
    return Response(
        content=packed["blob"],
        media_type="application/octet-stream",
        headers={
            "X-Blob-Sha256": blob_sha256,
            "X-AlignerStudio-Demo-Workspace": "true",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.get("/{case_id}/demo-workspace/context/{arch}")
def get_demo_workspace_context(case_id: str, arch: str) -> Response:
    from app.demo_workspace import DemoWorkspaceError, ensure_demo_context

    if arch not in {"upper", "lower"}:
        raise HTTPException(status_code=400, detail={"code": "arch_invalid", "message": "arch_invalid"})
    try:
        data = ensure_demo_context(case_id, arch)
    except DemoWorkspaceError as error:
        raise HTTPException(status_code=error.status, detail={"code": error.code, "message": error.code}) from error
    if not data:
        raise HTTPException(status_code=404, detail={"code": "context_unavailable", "message": "context_unavailable"})
    from app.demo_workspace import load_demo_workspace

    report = (load_demo_workspace(case_id).get("shell") or {}).get(arch) or {}
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "X-Geometry-Class": "PRESENTATION_ONLY_CONTEXT",
            "X-AlignerStudio-Demo-Workspace": "true",
            "X-Demo-Shell-Status": str(report.get("status") or "FAIL"),
            "X-Demo-Shell-Source": str(report.get("shell_source") or "raw_scan"),
            "X-Demo-Base-Face-Start": str(int(report.get("base_face_start") or 0)),
            "X-Demo-Repaired": "false",
        },
    )


@router.post("/{case_id}/export/reopen")
def reopen_treatment_export(case_id: str) -> dict:
    """Export then reopen for audit. Does not restore an editable treatment session."""
    try:
        return treatment_sessions.reopen_export_for_audit(
            case_id, Path(UPLOAD_DIR) / f"{case_id}-export-reopen"
        )
    except (TreatmentSessionError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
