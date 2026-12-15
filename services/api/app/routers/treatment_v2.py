"""Screen 3 treatment API v2: ``/cases/{case_id}/treatment/v2`` (format-2 sessions only).

The format-2 ``PoseTreatmentSession`` (``PoseSessionStore``) is the only authority. Every
mutation carries ``base_version_id`` (409 ``version_conflict`` with ``head_version_id`` on
mismatch) and answers with the authoritative version, pose and staging state. Poses are
quaternion + translation about a fixed pivot; clinical DOFs are derived on every read and
are only accepted as a full six-DOF numeric entry. No request field carries Euler angles,
yaw or display-space values, no route approves anything clinically, and no legacy
(pickle) session is ever opened: a legacy file is reported and refused.

Geometry transport: the immutable crown snapshots are served once as one binary blob
(float32 LE vertices + uint32 LE faces per crown, ``tooth_sort_key`` order) described by
a manifest of canonical crown hashes; every segment re-hashes to its
``crown_binding_sha256``. Plans, stages and edits are pose-only JSON. The arch context
(``/geometry/context/{arch}``) is presentation only: the bound source scan without the
crown triangles, never moved, staged or validated.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import numpy as np
from domain.scan_base import scan_base_editing_context
from domain.tooth import ToothStatus
from domain.tooth.extraction_space import extraction_space_context_document
from domain.tooth_pose import history
from domain.tooth_pose.canonical import CROWN_BINDING_DOMAIN, tooth_sort_key
from domain.tooth_pose.clinical_dofs import pose_to_dofs
from domain.tooth_pose.conventions import ConventionConfig
from domain.tooth_pose.history import Author, PlanVersion
from domain.tooth_pose.model import ClinicalDofs, DomainModelError, OutOfRange, PlanTooth
from engines.export.screen3_export import (
    Screen3ExportError,
    Screen3ToothGeometry,
    Screen3TreatmentExportEngine,
)
from engines.planning.rigid_stage_materializer import ENGINEERING_THRESHOLDS
from engines.planning.rigid_staging import StagingError, StagingRecord, staging_id_for
from engines.reports.clinical_report import (
    build_clinical_report,
    render_clinical_report_html,
)
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.clinical_review import clinical_review_view
from app.pose_treatment_session import (
    ACTIVE,
    NONE,
    CommitResult,
    CurrentSource,
    PoseSessionStore,
    PoseTreatmentSession,
    SessionError,
    SessionRead,
    VersionConflict,
    screen2_currency,
    stage_version,
)
from app.screen3_context import (
    ContextUnavailable,
    VerifyBase,
    VerifyBaseSource,
    arch_context,
    load_prepared_context,
    store_prepared_context,
)
from app.screen3_crowns import CrownError
from app.screen3_export_gate import EXPORT_MESSAGES, export_decision
from app.screen3_handoff import HandoffError, HandoffResult, UnitsDeclaration, handoff_for_case
from app.screen3_validation_jobs import ValidationJobs
from app.license_center import verify_installed_license

PREFIX = "/cases/{case_id}/treatment/v2"
API_VERSION = "screen3-treatment-api/2"
GEOMETRY_SCHEMA = "screen3-geometry-manifest/1"
IMMUTABLE_CACHE = "private, max-age=31536000, immutable"
REVALIDATE_CACHE = "private, no-cache"
POSE_ENCODING = ("w", "x", "y", "z", "tx", "ty", "tz")
NOT_FOUND_CODES = frozenset(
    {
        "session_not_found",
        "version_not_found",
        "tooth_not_in_version",
        "stage_not_found",
        "crown_not_in_session",
        "case_not_found",
    }
)
DOCTOR = Author("doctor")

router = APIRouter(prefix=PREFIX, tags=["treatment-v2"])

HandoffBuilder = Callable[[str, UnitsDeclaration, str | None], HandoffResult]
Clock = Callable[[], str]

# ---------------------------------------------------------------------------------------
# Dependencies (overridable in tests through ``app.dependency_overrides``)
# ---------------------------------------------------------------------------------------

_singletons: dict[str, Any] = {}
_singleton_lock = threading.Lock()


def get_store() -> PoseSessionStore:
    with _singleton_lock:
        store = _singletons.get("store")
        if store is None:
            store = _singletons["store"] = PoseSessionStore()
        return store


def get_jobs(store: Annotated[PoseSessionStore, Depends(get_store)]) -> ValidationJobs:
    with _singleton_lock:
        jobs = _singletons.get("jobs")
        if jobs is None or jobs.store is not store:
            jobs = _singletons["jobs"] = ValidationJobs(store)
        return jobs


def get_current_source() -> CurrentSource:
    return screen2_currency


def request_current_source(
    source: Annotated[CurrentSource, Depends(get_current_source)],
) -> CurrentSource:
    """Screen 2 currency computed at most once per request and case."""
    memo: dict[str, Mapping[str, Any] | None] = {}

    def current(case_id: str) -> Mapping[str, Any] | None:
        if case_id not in memo:
            memo[case_id] = source(case_id)
        return memo[case_id]

    return current


def get_handoff_builder() -> HandoffBuilder:
    def build(case_id: str, units: UnitsDeclaration, expected: str | None) -> HandoffResult:
        from app.store import case_store

        if case_store.get(case_id) is None:
            raise HandoffError("case_not_found", 404)
        planning_only = units.units_declared_by == "system"
        manifest = None
        if planning_only:
            handoff = handoff_for_case(
                case_id,
                units,
                expected_review_sha256=expected,
                planning_only=True,
            )
        else:
            from app.screen2_final_case import (
                FinalCaseManifestError,
                require_ready_final_case,
            )

            try:
                manifest = require_ready_final_case(case_id)
                handoff = handoff_for_case(
                    case_id, units, expected_review_sha256=expected
                )
            except HTTPException as error:
                if error.status_code == 404:
                    raise HandoffError("case_not_found", 404) from error
                raise
            except FinalCaseManifestError as error:
                current = None
                try:
                    from app.screen2_final_case import build_final_case_manifest

                    current = build_final_case_manifest(case_id)
                except FinalCaseManifestError:
                    pass
                raise HandoffError(
                    error.code,
                    error.status_code,
                    error.message,
                    state=current.state if current is not None else None,
                    failed_stage=current.failed_stage if current is not None else None,
                    blockers=current.blockers if current is not None else [],
                ) from error
        source_binding = (
            {"screen2_automatic_draft_sha256": handoff.source["review_sha256"]}
            if planning_only
            else {
                "screen2_final_case_manifest_sha256": manifest.manifest_sha256
                if manifest is not None
                else None
            }
        )
        return replace(
            handoff,
            source={
                **handoff.source,
                **source_binding,
            },
        )

    return build


def get_clock() -> Clock:
    return lambda: datetime.now(UTC).isoformat()


ContextSource = Callable[[str, str], Path]


def get_context_source() -> ContextSource:
    """Path of the bound Screen 2 source scan of one arch (read only)."""
    from app.screen3_handoff import case_sources

    return lambda case_id, arch: Path(case_sources(case_id, [arch])[arch].upload_path)


def _verify_base(case_id: str, arch: str) -> VerifyBase | None:
    """The base Verify Teeth draws for one arch: served R14.3 base + gingiva presentation."""
    from engines.reconstruction import gingiva_presentation as gp

    from app import gingiva_presentation
    from app.routers.cases import _intake_artifact
    from app.store import case_store

    case = case_store.get(case_id)
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None) if case else None
    if case is None or mesh is None:
        return None
    artifact = _intake_artifact(case, arch)
    served = gingiva_presentation.served_base(artifact)
    if served is None:
        return None
    corners, info = served
    vertices, faces = gp.weld_corners(corners)
    payload = gingiva_presentation.presentation_for_base(
        case_id, arch, mesh.file_path, corners, info
    )
    moved_indices = np.empty(0, dtype=np.int64)
    moved_positions = np.empty((0, 3), dtype=np.float64)
    presentation_sha = "none"
    if payload is not None:
        indices, positions = gingiva_presentation.decode_positions(payload)
        moved_indices = indices.astype(np.int64)
        moved_positions = positions.astype(np.float64)
        presentation_sha = hashlib.sha256(
            f"{payload['moved_indices_b64']}|{payload['positions_b64']}".encode("ascii")
        ).hexdigest()
    return VerifyBase(
        vertices=vertices,
        faces=faces,
        source_scan_sha256=str(info.get("source_sha256") or ""),
        base_sha256=gp.base_fingerprint(corners),
        moved_indices=moved_indices,
        moved_positions=moved_positions,
        presentation_sha256=presentation_sha,
    )


def get_verify_base_source() -> VerifyBaseSource | None:
    """The Verify Teeth base provider for the arch context (``None`` disables it)."""
    return _verify_base


StoreDep = Annotated[PoseSessionStore, Depends(get_store)]
JobsDep = Annotated[ValidationJobs, Depends(get_jobs)]
SourceDep = Annotated[CurrentSource, Depends(request_current_source)]
ClockDep = Annotated[Clock, Depends(get_clock)]

# ---------------------------------------------------------------------------------------
# Request models (extra fields forbidden; no Euler / yaw / display-space field exists)
# ---------------------------------------------------------------------------------------

Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveFinite = Annotated[Finite, Field(gt=0)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ToothRef = Annotated[str, Field(min_length=1, max_length=64)]
SHA256_PATTERN = r"^[0-9a-f]{64}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateSessionRequest(StrictModel):
    expected_review_sha256: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    declared_units: Annotated[str, Field(max_length=16)] | None = None
    units_declared_by: Annotated[str, Field(max_length=32)] | None = None
    handoff_mode: Annotated[str, Field(max_length=32)] | None = None
    replace_existing: bool = False


class DofsModel(StrictModel):
    mesial_mm: Finite
    facial_mm: Finite
    extrusion_mm: Finite
    tip_deg: Finite
    torque_deg: Finite
    rotation_deg: Finite


Quaternion = Annotated[list[Finite], Field(min_length=4, max_length=4)]
Vector3 = Annotated[list[Finite], Field(min_length=3, max_length=3)]
ResetTargets = Literal["ALL"] | Annotated[list[ToothRef], Field(min_length=1, max_length=64)]
AssignableRole = Literal["ACTIVE", "PASSIVE", "LOCKED"]


class NumericEditRequest(StrictModel):
    base_version_id: Sha256
    tooth_ref: ToothRef
    dofs: DofsModel
    convention_config_id: Sha256


class IncrementEditRequest(StrictModel):
    base_version_id: Sha256
    tooth_ref: ToothRef
    frame: Literal["CURRENT_TOOTH_FRAME"]
    rotation_wxyz: Quaternion
    translation_mm: Vector3
    source: Literal["gizmo", "nudge"]


class RoleEditRequest(StrictModel):
    base_version_id: Sha256
    tooth_ref: ToothRef
    role: AssignableRole


StagingStageIndex = Annotated[int, Field(strict=True, ge=1, le=256)]


class TimingWindowItem(StrictModel):
    tooth_ref: ToothRef
    timing_window: tuple[StagingStageIndex, StagingStageIndex] | None


class TimingWindowsEditRequest(StrictModel):
    base_version_id: Sha256
    windows: Annotated[list[TimingWindowItem], Field(min_length=1, max_length=256)]


class StagingLimitsEditRequest(StrictModel):
    base_version_id: Sha256
    translation_mm: PositiveFinite
    rotation_deg: PositiveFinite
    vertex_mm: PositiveFinite | None


class ToothStatusEditRequest(StrictModel):
    base_version_id: Sha256
    fdi_number: Annotated[int, Field(strict=True)]
    status: Literal["EXISTING", "PLANNED_EXTRACTION"]


class AbsentToothConfirmationRequest(StrictModel):
    base_version_id: Sha256
    fdi_number: Annotated[int, Field(strict=True)]
    doctor_confirmed: Literal[True]


class ResetRequest(StrictModel):
    base_version_id: Sha256
    tooth_refs: ResetTargets


class NumericItem(StrictModel):
    kind: Literal["numeric"]
    tooth_ref: ToothRef
    dofs: DofsModel
    convention_config_id: Sha256


class IncrementItem(StrictModel):
    kind: Literal["increment"]
    tooth_ref: ToothRef
    frame: Literal["CURRENT_TOOTH_FRAME"]
    rotation_wxyz: Quaternion
    translation_mm: Vector3
    source: Literal["gizmo", "nudge"]


class RoleItem(StrictModel):
    kind: Literal["role"]
    tooth_ref: ToothRef
    role: AssignableRole


class ResetItem(StrictModel):
    kind: Literal["reset"]
    tooth_refs: ResetTargets


BatchItem = Annotated[
    NumericItem | IncrementItem | RoleItem | ResetItem, Field(discriminator="kind")
]


class BatchEditRequest(StrictModel):
    base_version_id: Sha256
    items: Annotated[list[BatchItem], Field(min_length=1, max_length=256)]
    description: Annotated[str, Field(min_length=1, max_length=200)] = "Batch edit"


class BaseVersionRequest(StrictModel):
    base_version_id: Sha256


class RestoreRequest(StrictModel):
    base_version_id: Sha256
    target_version_id: Sha256


class ValidationRequest(StrictModel):
    staging_id: Sha256
    retry_failed: bool = False


class ExportPackageRequest(StrictModel):
    expected_version_id: Sha256
    stage_indexes: Annotated[list[Annotated[int, Field(strict=True, ge=0)]], Field(min_length=1)]


class ClinicalReviewRevisionRequest(StrictModel):
    expected_version_id: Sha256


class ClinicalReviewFindingsRequest(ClinicalReviewRevisionRequest):
    finding_ids: Annotated[list[Sha256], Field(max_length=5000)]


# ---------------------------------------------------------------------------------------
# Errors: {"detail": {"code", "message", ...}}
# ---------------------------------------------------------------------------------------


def _error(status: int, code: str, message: str = "", **extra: Any) -> HTTPException:
    status = 404 if code in NOT_FOUND_CODES else status
    return HTTPException(
        status_code=status, detail={"code": code, "message": message or code, **extra}
    )


@contextlib.contextmanager
def _translate() -> Iterator[None]:
    try:
        yield
    except VersionConflict as error:
        raise _error(
            409,
            "version_conflict",
            "base_version_id is not the head version",
            head_version_id=error.head_version_id,
        ) from error
    except (SessionError, HandoffError) as error:
        raise _error(error.status, error.code, error.detail, **error.extra) from error
    except CrownError as error:
        raise _error(409, error.code, error.detail, **error.extra) from error
    except Screen3ExportError as error:
        raise _error(409, error.code, **error.details) from error
    except StagingError as error:
        raise _error(409, error.code, **error.extra) from error
    except DomainModelError as error:
        raise _error(409, error.code) from error


def _guard_legacy(store: PoseSessionStore, case_id: str) -> None:
    with _translate():
        present = store.legacy_session_present(case_id)
    if present:
        raise _error(
            409,
            "legacy_session_present",
            "a legacy session exists; create a format-2 session with replace_existing",
        )


def _read(store: PoseSessionStore, case_id: str, current: CurrentSource) -> SessionRead:
    """A loaded format-2 session (any status); refuses legacy, missing or unreadable."""
    _guard_legacy(store, case_id)
    with _translate():
        read = store.read(case_id, current_source=current)
    if read.state == NONE:
        raise _error(404, "session_not_found")
    if read.session is None:
        raise _error(409, read.state.lower(), reasons=list(read.reasons))
    _require_session_final_case(read)
    return read


def _require_session_final_case(read: SessionRead) -> None:
    session = read.session
    if session is None:
        return
    if session.acceptance_kind == "SCREEN2_AUTOMATIC_DRAFT":
        from app.routers.cases import _automatic_draft_review_contexts
        from app.verify_review import ReviewError, automatic_draft_state

        try:
            current = automatic_draft_state(
                session.case_id, _automatic_draft_review_contexts(session.case_id)
            )
        except ReviewError as error:
            raise _error(error.status, error.code, error.detail) from error
        expected = session.source.get("screen2_automatic_draft_sha256")
        if expected != current.get("review_sha256"):
            raise _error(
                409,
                "screen2_review_changed",
                "The segmentation or identity changed after the planning draft was created.",
                expected_review_sha256=expected,
                current_review_sha256=current.get("review_sha256"),
            )
        return
    from app.screen2_final_case import (
        FinalCaseManifestError,
        build_final_case_manifest,
    )
    from app.store import case_store

    expected = session.source.get("screen2_final_case_manifest_sha256")
    try:
        manifest = build_final_case_manifest(session.case_id)
    except FinalCaseManifestError as error:
        raise _error(error.status_code, error.code, error.message) from error
    if manifest.state != "READY_FOR_TREATMENT_REVIEW":
        raise _error(
            409,
            "screen2_final_case_not_ready",
            "Screen 2 has not produced a fully validated, current final case.",
            state=manifest.state,
            failed_stage=manifest.failed_stage,
            blockers=manifest.blockers,
        )
    if expected != manifest.manifest_sha256:
        raise _error(
            409,
            "screen2_final_case_changed",
            "The Screen 2 final-case manifest changed after this treatment session was created.",
            expected_manifest_sha256=expected,
            current_manifest_sha256=manifest.manifest_sha256,
        )


def _version(session: PoseTreatmentSession, version_id: str | None) -> PlanVersion:
    if version_id is None:
        return session.head
    found = session.versions.get(version_id)
    if found is None:
        raise _error(404, "version_not_found", version_id=version_id)
    return found


# ---------------------------------------------------------------------------------------
# Cache-friendly responses
# ---------------------------------------------------------------------------------------


def _etag_matches(request: Request, etag: str) -> bool:
    header = request.headers.get("if-none-match")
    if not header:
        return False
    tags = [item.strip() for item in header.split(",")]
    return any(tag == "*" or tag.removeprefix("W/") == etag for tag in tags)


def _json_response(
    request: Request, body: Mapping[str, Any], *, cache_control: str = REVALIDATE_CACHE
) -> Response:
    """Exact-float JSON with a content ETag; ``If-None-Match`` on a match answers 304."""
    content = json.dumps(body, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    data = content.encode("utf-8")
    etag = f'"{hashlib.sha256(data).hexdigest()}"'
    headers = {"ETag": etag, "Cache-Control": cache_control}
    if _etag_matches(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type="application/json", headers=headers)


# ---------------------------------------------------------------------------------------
# Views (authoritative pose; DOFs derived; no geometry)
# ---------------------------------------------------------------------------------------


def _labels() -> dict[str, Any]:
    return {"clinically_verified": False, "clinical_validation": "NOT_ESTABLISHED"}


def _config_view(config: ConventionConfig) -> dict[str, Any]:
    return config.to_document()


def _tooth_view(
    session: PoseTreatmentSession,
    tooth: PlanTooth,
    config: ConventionConfig,
    *,
    version_id: str | None = None,
    statuses_by_fdi: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    ref = tooth.tooth_ref
    frame = session.tooth_frames.get(ref)
    crown = session.crowns[ref]
    dofs: dict[str, Any] | None = None
    out_of_range: dict[str, Any] | None = None
    if frame is None:
        dofs_state = "NOT_AVAILABLE"
    else:
        view = pose_to_dofs(frame, tooth.pose, config)
        if isinstance(view, OutOfRange):
            dofs_state, out_of_range = "OUT_OF_RANGE", view.to_document()
        else:
            dofs_state, dofs = "DERIVED", view.to_document()
    pose = tooth.pose
    requires_review = frame is not None and frame.status == "REQUIRES_REVIEW"
    fdi_number = crown.get("accepted_fdi")
    statuses = statuses_by_fdi or session.tooth_statuses(version_id or session.head_version_id)
    return {
        "tooth_ref": ref,
        "arch": crown["arch"],
        "accepted_fdi": fdi_number,
        "status": statuses.get(fdi_number) if fdi_number is not None else None,
        "role": tooth.role,
        "role_source": tooth.role_source,
        "pose_editable": tooth.role in ("ACTIVE", "PASSIVE")
        and frame is not None
        and not requires_review,
        "frame_id": pose.frame_id,
        "frame_status": frame.status if frame is not None else None,
        "requires_review": requires_review,
        "crown_binding_sha256": pose.crown_binding_sha256,
        "pose": {
            "pivot_mm": list(pose.pivot_mm),
            "rotation_wxyz": list(pose.rotation_wxyz),
            "translation_mm": list(pose.translation_mm),
            "convention": pose.convention,
        },
        "dofs": dofs,
        "dofs_state": dofs_state,
        "dofs_are_derived": True,
        "out_of_range": out_of_range,
        "authored": None if tooth.authored is None else tooth.authored.to_document(),
        "timing_window": None if tooth.timing_window is None else list(tooth.timing_window),
    }


def _version_view(version: PlanVersion, head_version_id: str) -> dict[str, Any]:
    return {
        "version_id": version.version_id,
        "parent_version_id": version.parent_version_id,
        "created_at": version.created_at,
        "author": version.author.to_document(),
        "operation": version.operation,
        "description": version.description,
        "pose_set_hash": version.pose_set_hash,
        "convention_config_id": version.convention_config_id,
        "is_head": version.version_id == head_version_id,
        "truth_label": "COMPUTED" if version.operation == "create" else "PROPOSED",
    }


def _plan_view(read: SessionRead, version: PlanVersion) -> dict[str, Any]:
    session = read.session
    assert session is not None
    config = session.conventions[version.convention_config_id]
    statuses_by_fdi = session.tooth_statuses(version.version_id)
    absent_teeth = session.absent_teeth(version.version_id)
    return {
        "case_id": session.case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "acceptance_kind": session.acceptance_kind,
        "head_version_id": session.head_version_id,
        **_version_view(version, session.head_version_id),
        "payload": dict(version.payload),
        "convention_config": _config_view(config),
        "dofs_are_derived": True,
        "teeth": [
            _tooth_view(session, tooth, config, statuses_by_fdi=statuses_by_fdi)
            for tooth in version.teeth
        ],
        "tooth_statuses": [
            {"fdi_number": fdi_number, **record}
            for fdi_number, record in sorted(statuses_by_fdi.items())
        ],
        "absent_teeth": absent_teeth,
        "extraction_space_context": extraction_space_context_document(
            version.version_id,
            statuses_by_fdi,
            absent_teeth,
        ),
        "scan_base_editing": scan_base_editing_context(
            session.session_id,
            version.version_id,
        ),
        **_labels(),
    }


def _strip_result(status: Mapping[str, Any]) -> dict[str, Any]:
    out = {key: value for key, value in status.items() if key != "result"}
    out["has_result"] = status.get("result") is not None
    return out


def _validation_state(
    jobs: ValidationJobs, case_id: str, staging_id: str | None, current: CurrentSource
) -> dict[str, Any]:
    try:
        return _strip_result(jobs.status(case_id, staging_id, current_source=current))
    except SessionError as error:
        return {
            "state": "NONE",
            "staging_id": staging_id,
            "reason": error.code,
            "clinical_limit": False,
        }


def _staging_view(summary: Mapping[str, Any] | None, head_version_id: str) -> dict[str, Any]:
    if summary is None:
        return {"state": "MISSING", "version_id": None, "staging_id": None}
    state = "CURRENT" if summary["version_id"] == head_version_id else "NOT_CURRENT"
    return {"state": state, **summary}


def _session_summary(
    store: PoseSessionStore,
    jobs: ValidationJobs,
    read: SessionRead,
    case_id: str,
    current: CurrentSource,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "api_version": API_VERSION,
        "case_id": case_id,
        "state": read.state,
        "status": read.status,
        "status_reasons": list(read.reasons),
        "legacy_session_present": read.legacy_session_present,
        **_labels(),
    }
    session = read.session
    if session is None:
        return {**base, "session_id": None, "head_version_id": None, "mutations_allowed": False}
    head = session.head
    config = session.conventions[head.convention_config_id]
    roles: dict[str, list[str]] = {}
    for tooth in head.teeth:
        roles.setdefault(tooth.role, []).append(tooth.tooth_ref)
    staging = session.head_staging
    return {
        **base,
        "format_version": session.format_version,
        "session_id": session.session_id,
        "created_at": session.created_at,
        "acceptance_kind": session.acceptance_kind,
        "source": session.source,
        "head_version_id": session.head_version_id,
        "head_version": _version_view(head, session.head_version_id),
        "version_count": len(session.versions),
        "undo_available": bool(session.undo_log),
        "redo_available": bool(session.redo_log),
        "conventions": {
            "current": _config_view(config),
            "known_config_ids": sorted(session.conventions),
        },
        "crown_count": len(session.crowns),
        "teeth_requiring_review": list(session.teeth_requiring_review),
        "teeth_by_role": {
            role: roles.get(role, []) for role in ("ACTIVE", "PASSIVE", "LOCKED", "EXCLUDED")
        },
        "staging_state": _staging_view(staging, session.head_version_id),
        "validation_state": _validation_state(
            jobs, case_id, staging["staging_id"] if staging else None, current
        ),
        "mutations_allowed": read.status == ACTIVE and not read.legacy_session_present,
    }


def _changed_refs(session: PoseTreatmentSession, version: PlanVersion) -> list[str]:
    parent = session.versions.get(version.parent_version_id or "")
    if parent is None:
        return []
    before = {tooth.tooth_ref: tooth for tooth in parent.teeth}
    return [tooth.tooth_ref for tooth in version.teeth if before.get(tooth.tooth_ref) != tooth]


def _edit_result(
    jobs: ValidationJobs, case_id: str, result: CommitResult, current: CurrentSource
) -> dict[str, Any]:
    session, version = result.session, result.version
    config = session.conventions[version.convention_config_id]
    changed = set(_changed_refs(session, version))
    return {
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": ACTIVE,
        "head_version_id": session.head_version_id,
        "idempotent": result.idempotent,
        "version": _version_view(version, session.head_version_id),
        "changed_teeth": [
            _tooth_view(session, tooth, config)
            for tooth in version.teeth
            if tooth.tooth_ref in changed
        ],
        "undo_available": bool(session.undo_log),
        "redo_available": bool(session.redo_log),
        "convention_config": _config_view(config),
        "staging": {"state": "CURRENT", **result.staging.summary()},
        "validation_state": _validation_state(jobs, case_id, result.staging.staging_id, current),
        **_labels(),
    }


def _staging_document(
    read: SessionRead, record: StagingRecord, config: ConventionConfig
) -> dict[str, Any]:
    session = read.session
    assert session is not None
    return {
        "case_id": session.case_id,
        "session_status": read.status,
        "head_version_id": session.head_version_id,
        "is_head_version": record.version_id == session.head_version_id,
        "coordinate_space": "S",
        "units": "mm",
        "pose_encoding": list(POSE_ENCODING),
        "geometry_included": False,
        "convention_config": _config_view(config),
        **record.to_document(),
    }


def _staging_id_of(session: PoseTreatmentSession, version: PlanVersion) -> str:
    windows = {
        tooth.tooth_ref: list(tooth.timing_window)
        for tooth in version.teeth
        if tooth.role == "ACTIVE" and tooth.timing_window is not None
    }
    return staging_id_for(session.session_id, version, windows, version.convention_config_id)


# ---------------------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------------------


@router.post("/session", status_code=201)
def create_session(
    case_id: str,
    body: CreateSessionRequest,
    response: Response,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
    build: Annotated[HandoffBuilder, Depends(get_handoff_builder)],
    context_source: Annotated[ContextSource, Depends(get_context_source)],
    verify_base: Annotated[VerifyBaseSource | None, Depends(get_verify_base_source)],
) -> dict[str, Any]:
    """Screen 2 accepted state -> format-2 session (handoff, frames, Stage 0, persisted)."""
    if body.declared_units != "mm":
        raise _error(409, "units_not_declared", "declared_units must be 'mm'")
    if body.handoff_mode not in (None, "automatic_review"):
        raise _error(409, "handoff_mode_invalid", "Unsupported handoff mode.")
    if body.handoff_mode == "automatic_review":
        if body.units_declared_by not in (None, "system"):
            raise _error(409, "units_not_declared", "Automatic planning uses system-declared units.")
        units_declared_by = "system"
    else:
        if body.units_declared_by not in (None, "doctor"):
            raise _error(409, "units_not_declared", "Doctor acceptance requires doctor-declared units.")
        units_declared_by = "doctor"
    if body.handoff_mode != "automatic_review" and not body.expected_review_sha256:
        raise _error(409, "screen2_review_changed", "Expected review hash is required.")
    if units_declared_by not in ("doctor", "system"):
        raise _error(409, "units_not_declared", "units_declared_by must be doctor or system")
    now = clock()
    with _translate():
        previous = store.read(case_id, current_source=lambda _case: None).session
        handoff = build(
            case_id,
            UnitsDeclaration("mm", units_declared_by, now),
            body.expected_review_sha256,
        )
        session = store.create(handoff, created_at=now, replace_existing=body.replace_existing)
        read = store.read(case_id, current_source=current)
    reopened = (
        not body.replace_existing
        and previous is not None
        and previous.session_id == session.session_id
    )
    if reopened:
        response.status_code = 200
    summary = _session_summary(store, jobs, read, case_id, current)
    # Complete the presentation handoff while Screen 2 still owns preparation. Screen 3
    # only reads these revision-bound artifacts and never reconstructs either arch.
    context_preparation: dict[str, str] = {}
    for arch in ("upper", "lower"):
        if not any(record.get("arch") == arch for record in session.crowns.values()):
            continue
        try:
            if load_prepared_context(session, arch) is None:
                context = arch_context(
                    session, arch, store.crowns, context_source, verify_base,
                    strict_prepared=True,
                )
                store_prepared_context(session, context)
            context_preparation[arch] = "ready"
        except ContextUnavailable as error:
            context_preparation[arch] = error.reason
    return {**summary, "created": not reopened, "context_preparation": context_preparation}


@router.get("/session")
def get_session(case_id: str, store: StoreDep, jobs: JobsDep, current: SourceDep) -> dict[str, Any]:
    """Status and currency; reports legacy, missing and unreadable sessions (never 500)."""
    with _translate():
        read = store.read(case_id, current_source=current)
    _require_session_final_case(read)
    return _session_summary(store, jobs, read, case_id, current)


# ---------------------------------------------------------------------------------------
# Geometry transport (C-T15): immutable crowns, sent once
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometryBlob:
    data: bytes
    sha256: str
    entries: tuple[dict[str, Any], ...]

    def segment(self, entry: Mapping[str, Any]) -> bytes:
        start = entry["byte_offset"]
        return self.data[start : start + entry["byte_length"]]


_BLOB_CACHE: OrderedDict[tuple[tuple[str, str], ...], GeometryBlob] = OrderedDict()
_BLOB_CACHE_SIZE = 4
_blob_lock = threading.Lock()


def crown_segment(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    """float32 LE vertices then uint32 LE faces: exactly the bytes the crown hash covers."""
    return (
        np.ascontiguousarray(np.asarray(vertices).astype("<f4")).tobytes()
        + np.ascontiguousarray(np.asarray(faces).astype("<u4")).tobytes()
    )


def segment_crown_sha256(tooth_ref: str, segment: bytes) -> str:
    return hashlib.sha256(
        CROWN_BINDING_DOMAIN + tooth_ref.encode("utf-8") + b"\x00" + segment
    ).hexdigest()


def geometry_blob(store: PoseSessionStore, session: PoseTreatmentSession) -> GeometryBlob:
    """All session crowns from the verified snapshot store, concatenated once (cached)."""
    crowns = sorted(session.crowns.items(), key=lambda pair: tooth_sort_key(pair[0]))
    key = tuple((ref, record["crown_binding_sha256"]) for ref, record in crowns)
    with _blob_lock:
        cached = _BLOB_CACHE.get(key)
        if cached is not None:
            _BLOB_CACHE.move_to_end(key)
            return cached
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    offset = 0
    for ref, record in crowns:
        snapshot = store.crowns.load(record["crown_binding_sha256"])
        if (
            snapshot.tooth_ref != ref
            or snapshot.vertex_count != record["vertex_count"]
            or snapshot.face_count != record["face_count"]
        ):
            raise CrownError(
                "crown_snapshot_invalid",
                "record",
                crown_binding_sha256=snapshot.crown_binding_sha256,
            )
        segment = crown_segment(snapshot.vertices, snapshot.faces)
        vertex_bytes = 12 * snapshot.vertex_count
        entries.append(
            {
                "tooth_ref": ref,
                "crown_binding_sha256": record["crown_binding_sha256"],
                "vertex_count": snapshot.vertex_count,
                "face_count": snapshot.face_count,
                "byte_offset": offset,
                "byte_length": len(segment),
                "vertices_byte_offset": offset,
                "vertices_byte_length": vertex_bytes,
                "faces_byte_offset": offset + vertex_bytes,
                "faces_byte_length": len(segment) - vertex_bytes,
            }
        )
        parts.append(segment)
        offset += len(segment)
    data = b"".join(parts)
    blob = GeometryBlob(data, hashlib.sha256(data).hexdigest(), tuple(entries))
    with _blob_lock:
        _BLOB_CACHE[key] = blob
        while len(_BLOB_CACHE) > _BLOB_CACHE_SIZE:
            _BLOB_CACHE.popitem(last=False)
    return blob


def _geometry_base(case_id: str) -> str:
    return f"/cases/{quote(case_id, safe='')}/treatment/v2/geometry"


def geometry_manifest(read: SessionRead, blob: GeometryBlob) -> dict[str, Any]:
    session = read.session
    assert session is not None
    base = _geometry_base(session.case_id)
    return {
        "schema": GEOMETRY_SCHEMA,
        "case_id": session.case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "coordinate_space": "S",
        "units": "mm",
        "byte_order": "little",
        "vertex_dtype": "float32",
        "face_dtype": "uint32",
        "vertex_components": 3,
        "face_components": 3,
        "order": "tooth_sort_key",
        "crown_hash": {
            "algorithm": "sha256",
            "input": "'aligner-crown/1\\0' + utf8(tooth_ref) + '\\0' + segment bytes",
        },
        "immutable": True,
        "stage_transport": "pose_only",
        "screen2_final_case_manifest_sha256": session.source.get(
            "screen2_final_case_manifest_sha256"
        ),
        "screen2_automatic_draft_sha256": session.source.get(
            "screen2_automatic_draft_sha256"
        ),
        "blob_sha256": blob.sha256,
        "blob_byte_length": len(blob.data),
        "blob_url": f"{base}/blob?blob_sha256={blob.sha256}",
        "crowns": [
            {
                **entry,
                "arch": session.crowns[entry["tooth_ref"]]["arch"],
                "role_at_stage0": session.crowns[entry["tooth_ref"]]["role_at_stage0"],
                "accepted_fdi": session.crowns[entry["tooth_ref"]].get("accepted_fdi"),
                "url": f"{base}/crowns/{entry['crown_binding_sha256']}",
            }
            for entry in blob.entries
        ],
    }


def _binary(
    request: Request,
    data: bytes,
    etag_value: str,
    cache_control: str,
    headers: Mapping[str, str] | None = None,
) -> Response:
    etag = f'"{etag_value}"'
    out = {"ETag": etag, "Cache-Control": cache_control, **(headers or {})}
    if _etag_matches(request, etag):
        return Response(status_code=304, headers=out)
    return Response(content=data, media_type="application/octet-stream", headers=out)


def _session_blob(
    store: PoseSessionStore, case_id: str, current: CurrentSource
) -> tuple[SessionRead, GeometryBlob]:
    read = _read(store, case_id, current)
    assert read.session is not None
    with _translate():
        return read, geometry_blob(store, read.session)


@router.get("/geometry/manifest")
def get_geometry_manifest(
    case_id: str, request: Request, store: StoreDep, current: SourceDep
) -> Response:
    """Canonical crown hashes, counts and byte ranges of the immutable geometry blob."""
    read, blob = _session_blob(store, case_id, current)
    return _json_response(request, geometry_manifest(read, blob))


@router.get("/geometry/blob")
def get_geometry_blob(
    case_id: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    blob_sha256: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """All crowns in one binary body; immutable when addressed by ``blob_sha256``."""
    _read_, blob = _session_blob(store, case_id, current)
    if blob_sha256 is not None and blob_sha256 != blob.sha256:
        raise _error(409, "geometry_blob_changed", current_blob_sha256=blob.sha256)
    cache = IMMUTABLE_CACHE if blob_sha256 is not None else REVALIDATE_CACHE
    return _binary(request, blob.data, blob.sha256, cache, {"X-Blob-Sha256": blob.sha256})


def _crown_response(
    request: Request, blob: GeometryBlob, entry: Mapping[str, Any], cache_control: str
) -> Response:
    headers = {
        "X-Tooth-Ref": entry["tooth_ref"],
        "X-Crown-Binding-Sha256": entry["crown_binding_sha256"],
        "X-Vertex-Count": str(entry["vertex_count"]),
        "X-Face-Count": str(entry["face_count"]),
    }
    return _binary(
        request, blob.segment(entry), entry["crown_binding_sha256"], cache_control, headers
    )


@router.get("/geometry/crowns/{crown_binding_sha256}")
def get_crown_by_hash(
    case_id: str,
    crown_binding_sha256: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
) -> Response:
    """One crown by its content hash (content-addressed, immutable)."""
    _read_, blob = _session_blob(store, case_id, current)
    for entry in blob.entries:
        if entry["crown_binding_sha256"] == crown_binding_sha256:
            return _crown_response(request, blob, entry, IMMUTABLE_CACHE)
    raise _error(404, "crown_not_in_session", crown_binding_sha256=crown_binding_sha256)


@router.get("/geometry/teeth/{tooth_ref}")
def get_crown_by_tooth(
    case_id: str, tooth_ref: str, request: Request, store: StoreDep, current: SourceDep
) -> Response:
    """One crown by ``tooth_ref`` (revalidated: the ref -> hash binding is per session)."""
    _read_, blob = _session_blob(store, case_id, current)
    for entry in blob.entries:
        if entry["tooth_ref"] == tooth_ref:
            return _crown_response(request, blob, entry, REVALIDATE_CACHE)
    raise _error(404, "crown_not_in_session", tooth_ref=tooth_ref)


@router.get("/geometry/context/{arch}")
def get_arch_context(
    case_id: str,
    arch: Literal["upper", "lower"],
    request: Request,
    store: StoreDep,
    current: SourceDep,
    source: Annotated[ContextSource, Depends(get_context_source)],
    verify_base: Annotated[VerifyBaseSource | None, Depends(get_verify_base_source)],
    prepare: bool = False,
) -> Response:
    """Serve a prepared context; explicit Screen 2 handoff may build and persist it."""
    read = _read(store, case_id, current)
    assert read.session is not None
    try:
        with _translate():
            context = load_prepared_context(read.session, arch)
            if context is None:
                if not prepare:
                    raise ContextUnavailable("screen2_context_not_prepared")
                context = arch_context(
                    read.session, arch, store.crowns, source, verify_base,
                    strict_prepared=True,
                )
                store_prepared_context(read.session, context)
    except ContextUnavailable as error:
        raise _error(404, "context_unavailable", arch=arch, reason=error.reason) from error
    return _binary(request, context.data, context.sha256, REVALIDATE_CACHE, context.headers())


# ---------------------------------------------------------------------------------------
# Frames and plan
# ---------------------------------------------------------------------------------------


@router.get("/frames")
def get_frames(case_id: str, request: Request, store: StoreDep, current: SourceDep) -> Response:
    """Frozen Stage-0 arch and tooth frames (axes, pivot, mesial sign, level, status, gates)."""
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    excluded = [
        {
            "tooth_ref": tooth.tooth_ref,
            "frame_id": tooth.pose.frame_id,
            "pivot_mm": list(tooth.pose.pivot_mm),
            "role": tooth.role,
            "role_source": tooth.role_source,
        }
        for tooth in session.head.teeth
        if tooth.tooth_ref not in session.tooth_frames
    ]
    body = {
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "coordinate_space": "S",
        "units": "mm",
        "arch_frames": {arch: f.to_document() for arch, f in sorted(session.arch_frames.items())},
        "tooth_frames": {ref: f.to_document() for ref, f in session.tooth_frames.items()},
        "excluded_context": excluded,
        "teeth_requiring_review": list(session.teeth_requiring_review),
        "truth_label": "COMPUTED",
        **_labels(),
    }
    return _json_response(request, body)


@router.get("/plan")
def get_plan(
    case_id: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """Authoritative poses of one version (head by default) with derived DOF views."""
    read = _read(store, case_id, current)
    assert read.session is not None
    with _translate():
        body = _plan_view(read, _version(read.session, version_id))
    return _json_response(request, body)


@router.get("/teeth/{tooth_ref}/pose")
def get_tooth_pose(
    case_id: str,
    tooth_ref: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    version = _version(session, version_id)
    with _translate():
        tooth = version.tooth(tooth_ref)
        config = session.conventions[version.convention_config_id]
        body = {
            "case_id": case_id,
            "session_id": session.session_id,
            "session_status": read.status,
            "head_version_id": session.head_version_id,
            "version_id": version.version_id,
            "convention_config": _config_view(config),
            "tooth": _tooth_view(session, tooth, config, version_id=version.version_id),
            **_labels(),
        }
    return _json_response(request, body)


# ---------------------------------------------------------------------------------------
# Edits (one immutable version each; staging regenerated synchronously)
# ---------------------------------------------------------------------------------------


def _review_refusal(
    store: PoseSessionStore, case_id: str, tooth_refs: list[str], error: HTTPException
) -> None:
    """A REQUIRES_REVIEW tooth is forced LOCKED; its edits report the frame review state."""
    detail = error.detail if isinstance(error.detail, dict) else {}
    if not tooth_refs or detail.get("code") != "tooth_locked":
        return
    session = store.read(case_id, current_source=lambda _case: None).session
    if session is None:
        return
    frames = session.tooth_frames
    review = [
        ref for ref in tooth_refs if ref in frames and frames[ref].status == "REQUIRES_REVIEW"
    ]
    if review:
        raise _error(
            409,
            "tooth_frame_requires_review",
            "the tooth frame requires review; the tooth stays LOCKED",
            tooth_refs=review,
            domain_code="tooth_locked",
        ) from error


def _commit(
    store: PoseSessionStore,
    jobs: ValidationJobs,
    case_id: str,
    current: CurrentSource,
    action: Callable[[], CommitResult],
    tooth_refs: list[str] | None = None,
) -> dict[str, Any]:
    _guard_legacy(store, case_id)
    try:
        with _translate():
            result = action()
    except HTTPException as error:
        _review_refusal(store, case_id, tooth_refs or [], error)
        raise
    with _translate():
        return _edit_result(jobs, case_id, result, current)


def _targets(tooth_refs: Any) -> list[str]:
    return [] if tooth_refs == "ALL" else list(tooth_refs)


def _dofs(model: DofsModel, convention_config_id: str) -> ClinicalDofs:
    with _translate():
        return ClinicalDofs(**model.model_dump(), convention_config_id=convention_config_id)


@router.post("/edits/numeric")
def numeric_edit(
    case_id: str,
    body: NumericEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Absolute six-DOF entry (all six required) rebuilt into the tooth's pose."""
    dofs = _dofs(body.dofs, body.convention_config_id)
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.numeric_edit(
            case_id,
            base_version_id=body.base_version_id,
            tooth_ref=body.tooth_ref,
            dofs=dofs,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
        [body.tooth_ref],
    )


@router.post("/edits/increment")
def increment_edit(
    case_id: str,
    body: IncrementEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Unit-quaternion + translation increment in the CURRENT tooth frame."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.increment_edit(
            case_id,
            base_version_id=body.base_version_id,
            tooth_ref=body.tooth_ref,
            rotation_wxyz=body.rotation_wxyz,
            translation_mm=body.translation_mm,
            source=body.source,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
        [body.tooth_ref],
    )


@router.post("/edits/role")
def role_edit(
    case_id: str,
    body: RoleEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """ACTIVE / PASSIVE / LOCKED; never unlocks a REQUIRES_REVIEW or EXCLUDED tooth."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.role_change(
            case_id,
            base_version_id=body.base_version_id,
            tooth_ref=body.tooth_ref,
            role=body.role,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.post("/edits/timing-windows")
def timing_windows_edit(
    case_id: str,
    body: TimingWindowsEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Apply doctor-authored per-tooth stage windows as one version and restage."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.timing_windows_edit(
            case_id,
            base_version_id=body.base_version_id,
            windows=[item.model_dump() for item in body.windows],
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
        [item.tooth_ref for item in body.windows],
    )


@router.post("/edits/staging-limits")
def staging_limits_edit(
    case_id: str,
    body: StagingLimitsEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Change engineering-only per-stage limits as a plan revision and regenerate stages."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.update_staging_limits(
            case_id,
            base_version_id=body.base_version_id,
            translation_mm=body.translation_mm,
            rotation_deg=body.rotation_deg,
            vertex_mm=body.vertex_mm,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.post("/edits/tooth-status")
def tooth_status_edit(
    case_id: str,
    body: ToothStatusEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Record an accepted-FDI status change as its own undoable plan revision."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.change_tooth_status(
            case_id,
            base_version_id=body.base_version_id,
            fdi_number=body.fdi_number,
            status=ToothStatus(body.status),
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.post("/edits/absent-tooth")
def absent_tooth_confirmation(
    case_id: str,
    body: AbsentToothConfirmationRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Confirm an absent FDI position as a separate doctor-authored record."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.confirm_absent_tooth(
            case_id,
            base_version_id=body.base_version_id,
            fdi_number=body.fdi_number,
            doctor_confirmed=body.doctor_confirmed,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


def _batch_item(item: NumericItem | IncrementItem | RoleItem | ResetItem) -> dict[str, Any]:
    if isinstance(item, NumericItem):
        return {
            "kind": "numeric",
            "tooth_ref": item.tooth_ref,
            "dofs": _dofs(item.dofs, item.convention_config_id),
        }
    return item.model_dump()


@router.post("/edits/batch")
def batch_edit(
    case_id: str,
    body: BatchEditRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Numeric / increment / role / reset items applied in order as ONE version."""
    items = [_batch_item(item) for item in body.items]
    targets = [
        ref
        for item in body.items
        if not isinstance(item, RoleItem)
        for ref in (_targets(item.tooth_refs) if isinstance(item, ResetItem) else [item.tooth_ref])
    ]
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.batch_edit(
            case_id,
            base_version_id=body.base_version_id,
            items=items,
            author=DOCTOR,
            created_at=clock(),
            description=body.description,
            current_source=current,
        ),
        targets,
    )


@router.post("/edits/reset")
def reset_edit(
    case_id: str,
    body: ResetRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """Teeth back to the Stage-0 (identity) pose in one version."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.reset(
            case_id,
            base_version_id=body.base_version_id,
            tooth_refs=body.tooth_refs,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
        _targets(body.tooth_refs),
    )


# ---------------------------------------------------------------------------------------
# Staging (pose-only)
# ---------------------------------------------------------------------------------------


@router.post("/staging")
def regenerate_staging(
    case_id: str, body: BaseVersionRequest, store: StoreDep, jobs: JobsDep, current: SourceDep
) -> dict[str, Any]:
    """Explicit deterministic regeneration of the head staging (normally automatic)."""
    _guard_legacy(store, case_id)
    with _translate(), store._locked(case_id):
        read = store._loaded(case_id, current)
        session = read.session
        assert session is not None
        if read.status != ACTIVE:
            raise SessionError("screen2_acceptance_changed", reasons=list(read.reasons))
        if body.base_version_id != session.head_version_id:
            raise VersionConflict(session.head_version_id)
        record = stage_version(
            session, session.head, store._crown_vertices(session), stage_cap=store.stage_cap
        )
        persisted = session.head_staging == record.summary()
        if not persisted:
            store._write(session.with_staging(record))
    return {
        "case_id": case_id,
        "session_id": session.session_id,
        "head_version_id": session.head_version_id,
        "regenerated": True,
        "summary_updated": not persisted,
        "staging": {"state": "CURRENT", **record.summary()},
        "validation_state": _validation_state(jobs, case_id, record.staging_id, current),
        **_labels(),
    }


@router.get("/staging")
def get_staging(
    case_id: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """Every stage of a version as ``[w,x,y,z,tx,ty,tz]`` per tooth; never vertices."""
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    version = _version(session, version_id)
    with _translate():
        record = stage_version(
            session, version, store._crown_vertices(session), stage_cap=store.stage_cap
        )
        body = _staging_document(read, record, session.conventions[version.convention_config_id])
    return _json_response(request, body)


@router.get("/stages/{stage_id}")
def get_stage(
    case_id: str,
    stage_id: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """One stage (``<staging_id>:<index>``) of any version, pose-only."""
    staging_id, _, index = stage_id.rpartition(":")
    if len(staging_id) != 64 or len(index) != 4 or not index.isdigit():
        raise _error(404, "stage_not_found", stage_id=stage_id)
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    candidates = (
        [_version(session, version_id)]
        if version_id
        else [session.head, *reversed(session.lineage())]
    )
    version = next((v for v in candidates if _staging_id_of(session, v) == staging_id), None)
    if version is None:
        raise _error(404, "stage_not_found", stage_id=stage_id)
    with _translate():
        record = stage_version(
            session, version, store._crown_vertices(session), stage_cap=store.stage_cap
        )
        stage = record.stage(stage_id)
    body = {
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "head_version_id": session.head_version_id,
        "staging_id": record.staging_id,
        "version_id": record.version_id,
        "is_head_version": record.version_id == session.head_version_id,
        "stage_count": record.stage_count,
        "stage_id": stage.stage_id,
        "index": stage.index,
        "parent_stage_id": stage.parent_stage_id,
        "tooth_order": list(record.tooth_order),
        "pivots_mm": [list(pose.pivot_mm) for pose in record.stages[0].poses],
        "pose_encoding": list(POSE_ENCODING),
        "poses": stage.pose_vectors(),
        "factors": list(stage.factors),
        "geometry_included": False,
        "truth_label": "PROPOSED",
        **_labels(),
    }
    return _json_response(request, body)


# ---------------------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------------------


@router.get("/history")
def get_history(case_id: str, request: Request, store: StoreDep, current: SourceDep) -> Response:
    """Audit trail root -> head; every version links to the session source bindings."""
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    body = {
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "head_version_id": session.head_version_id,
        "undo_available": bool(session.undo_log),
        "redo_available": bool(session.redo_log),
        "source_review_sha256": session.source.get("review_sha256"),
        "versions": [_version_view(v, session.head_version_id) for v in session.lineage()],
    }
    return _json_response(request, body)


@router.post("/history/restore")
def restore_version(
    case_id: str,
    body: RestoreRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    """A new version equal to any earlier version (lock rules apply; no bypass)."""
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.restore(
            case_id,
            base_version_id=body.base_version_id,
            target_version_id=body.target_version_id,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.post("/history/undo")
def undo(
    case_id: str,
    body: BaseVersionRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.undo(
            case_id,
            base_version_id=body.base_version_id,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.post("/history/redo")
def redo(
    case_id: str,
    body: BaseVersionRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    return _commit(
        store,
        jobs,
        case_id,
        current,
        lambda: store.redo(
            case_id,
            base_version_id=body.base_version_id,
            author=DOCTOR,
            created_at=clock(),
            current_source=current,
        ),
    )


@router.get("/history/compare")
def compare_versions(
    case_id: str,
    request: Request,
    store: StoreDep,
    current: SourceDep,
    a: Annotated[str, Query(pattern=SHA256_PATTERN)],
    b: Annotated[str, Query(pattern=SHA256_PATTERN)],
) -> Response:
    """Per-tooth pose delta (authoritative) and DOF delta (derived) from ``a`` to ``b``."""
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    left, right = _version(session, a), _version(session, b)
    with _translate():
        config = session.conventions[right.convention_config_id]
        comparison = history.compare_versions(left, right, session.tooth_frames, config)
    body = {
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        **comparison,
        **_labels(),
    }
    return _json_response(request, body)


# ---------------------------------------------------------------------------------------
# Validation (background jobs; never on the edit path)
# ---------------------------------------------------------------------------------------


def _validation_view(status: Mapping[str, Any]) -> dict[str, Any]:
    config = ENGINEERING_THRESHOLDS
    result = status.get("result") or {}
    return {
        **status,
        "findings_by_stage": result.get("findings_by_stage"),
        "thresholds_mm": {
            "proximity": config.proximity_threshold,
            "contact": config.contact_tolerance,
            "collision": config.collision_tolerance,
        },
        "thresholds_label": "ENGINEERING",
        "scope": "intra_arch",
        "clinical_limit": False,
        "clinically_verified": False,
    }


def _clinical_review_data(
    case_id: str,
    store: PoseSessionStore,
    jobs: ValidationJobs,
    current: CurrentSource,
) -> dict[str, Any]:
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    try:
        validation = _validation_view(jobs.status(case_id, None, current_source=current))
    except SessionError as error:
        validation = {"state": error.code.upper(), "current": False}
    return {
        **clinical_review_view(
            session, session_status=read.status, validation=validation
        ),
        "case_id": case_id,
        "session_id": session.session_id,
        "session_status": read.status,
        "validation_state": validation.get("state", "NONE"),
        "clinical_acceptance": False,
        "clinical_validation": "NOT_ESTABLISHED",
    }


def _clinical_review_action(
    case_id: str,
    body: ClinicalReviewRevisionRequest,
    action: str,
    store: PoseSessionStore,
    jobs: ValidationJobs,
    current: CurrentSource,
    clock: Clock,
    finding_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    snapshot = _clinical_review_data(case_id, store, jobs, current)
    if body.expected_version_id != snapshot["current_version_id"]:
        raise _error(
            409,
            "version_conflict",
            "The treatment revision changed. Refresh Review before continuing.",
            head_version_id=snapshot["current_version_id"],
        )
    if action == "start":
        if not snapshot["can_start"] and snapshot["state"] not in {
            "REVIEW_IN_PROGRESS",
            "REVIEW_COMPLETED",
        }:
            raise _error(409, "review_blocked", blockers=snapshot["blockers"])
    elif action == "findings_reviewed":
        available = tuple(
            item["finding_id"] for item in snapshot["automated_findings"]
        )
        if not snapshot["can_mark_findings_reviewed"]:
            raise _error(409, "review_blocked", blockers=snapshot["blockers"])
        if set(finding_ids) != set(available) or len(finding_ids) != len(available):
            raise _error(409, "review_findings_changed")
    else:
        available = tuple(
            item["finding_id"] for item in snapshot["automated_findings"]
        )
        if not snapshot["can_complete"]:
            raise _error(
                409,
                "review_blocked",
                blockers=snapshot["blockers"],
                state=snapshot["state"],
            )
    available = tuple(item["finding_id"] for item in snapshot["automated_findings"])
    with _translate():
        store.clinical_review_action(
            case_id,
            action=action,
            expected_version_id=body.expected_version_id,
            now=clock(),
            finding_ids=finding_ids,
            available_finding_ids=available,
            current_source=current,
        )
    return _clinical_review_data(case_id, store, jobs, current)


@router.get("/review")
def get_clinical_review(
    case_id: str,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
) -> dict[str, Any]:
    """Revision-aware review status; reading it never records doctor acceptance."""
    return _clinical_review_data(case_id, store, jobs, current)


@router.post("/review/start")
def start_clinical_review(
    case_id: str,
    body: ClinicalReviewRevisionRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    return _clinical_review_action(case_id, body, "start", store, jobs, current, clock)


@router.post("/review/findings")
def mark_clinical_findings_reviewed(
    case_id: str,
    body: ClinicalReviewFindingsRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    return _clinical_review_action(
        case_id,
        body,
        "findings_reviewed",
        store,
        jobs,
        current,
        clock,
        tuple(body.finding_ids),
    )


@router.post("/review/complete")
def complete_clinical_review(
    case_id: str,
    body: ClinicalReviewRevisionRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
) -> dict[str, Any]:
    return _clinical_review_action(case_id, body, "complete", store, jobs, current, clock)


@router.post("/validation", status_code=202)
def submit_validation(
    case_id: str, body: ValidationRequest, store: StoreDep, jobs: JobsDep, current: SourceDep
) -> dict[str, Any]:
    """Start (or join) the background validation job of the head staging."""
    _guard_legacy(store, case_id)
    with _translate():
        status = jobs.submit(
            case_id, body.staging_id, retry_failed=body.retry_failed, current_source=current
        )
    return _validation_view(status)


@router.get("/validation")
def get_validation(
    case_id: str,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    staging_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> dict[str, Any]:
    """Job state and findings; a non-head staging reads as STALE."""
    _guard_legacy(store, case_id)
    with _translate():
        status = jobs.status(case_id, staging_id, current_source=current)
    return _validation_view(status)


def _clinical_report_document(
    case_id: str,
    store: PoseSessionStore,
    jobs: ValidationJobs,
    current: CurrentSource,
    clock: Clock,
    expected_version_id: str | None,
) -> dict[str, Any]:
    read = _read(store, case_id, current)
    session = read.session
    assert session is not None
    requested_id = expected_version_id or session.head_version_id
    if requested_id != session.head_version_id:
        raise VersionConflict(session.head_version_id)
    version = session.versions.get(requested_id)
    if version is None:
        raise SessionError("version_not_found", 404, version_id=requested_id)
    if read.status != ACTIVE:
        raise SessionError("report_source_stale", 409, session_status=read.status)

    statuses = session.tooth_statuses(requested_id)
    absent = session.absent_teeth(requested_id)
    config = session.conventions[version.convention_config_id]
    teeth = [
        _tooth_view(session, tooth, config, statuses_by_fdi=statuses)
        for tooth in version.teeth
    ]
    record = store.staging(case_id, requested_id, current_source=current)
    review = _clinical_review_data(case_id, store, jobs, current)
    try:
        validation = _validation_view(jobs.status(case_id, None, current_source=current))
    except SessionError:
        validation = {"state": "NONE", "current": False}

    staging = record.to_document()
    extraction = extraction_space_context_document(requested_id, statuses, absent)
    _, license_status = verify_installed_license()
    export = export_decision(
        validation,
        teeth_requiring_review=list(session.teeth_requiring_review),
        clinical_review_completed=review["state"] == "REVIEW_COMPLETED",
        license_authorized=bool(license_status["authorized"]),
    )
    export_status = {
        **export,
        "message": (
            EXPORT_MESSAGES.get(str(export["reason"]), str(export["reason"]))
            if not export["allowed"]
            else "Backend export prerequisites are satisfied; no package has been generated or downloaded."
        ),
    }
    return build_clinical_report(
        case_id=case_id,
        session_id=session.session_id,
        expected_version_id=requested_id,
        head_version_id=session.head_version_id,
        session_status=read.status,
        generated_at=clock(),
        source=session.source,
        staging=staging,
        head_staging=session.head_staging,
        tooth_statuses=[{"fdi_number": fdi, **record} for fdi, record in sorted(statuses.items())],
        absent_teeth=absent,
        extraction_context=extraction,
        clinical_review={**review, "validation_state": validation.get("state")},
        teeth=teeth,
        export_decision=export_status,
    )


@router.get("/report")
def get_clinical_report(
    case_id: str,
    request: Request,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
    expected_version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """Return a read-only report contract for the exact current treatment revision."""
    with _translate():
        report = _clinical_report_document(
            case_id, store, jobs, current, clock, expected_version_id
        )
    return _json_response(request, report)


@router.get("/report.html")
def get_clinical_report_html(
    case_id: str,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
    clock: ClockDep,
    expected_version_id: Annotated[str | None, Query(pattern=SHA256_PATTERN)] = None,
) -> Response:
    """Render a printable HTML report; PDF is not generated locally."""
    with _translate():
        report = _clinical_report_document(
            case_id, store, jobs, current, clock, expected_version_id
        )
    return Response(
        content=render_clinical_report_html(report),
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": 'inline; filename="alignerstudio-clinical-report.html"',
            "X-Treatment-Revision": report["source_revision_id"],
            "X-Report-State": report["report_status"],
        },
    )


@router.post("/export")
def export_revision(
    case_id: str, store: StoreDep, jobs: JobsDep, current: SourceDep
) -> dict[str, Any]:
    """Preflight one package download for the current, reviewed head revision.

    Stale, unreviewed, unlicensed, missing, failed, warning, or blocking revisions are
    rejected. Clinical acceptance is never recorded by this route.
    """
    _guard_legacy(store, case_id)
    with _translate():
        read = store.read(case_id, current_source=current)
        session = read.session
        assert session is not None
        view = _validation_view(jobs.status(case_id, None, current_source=current))
        review = clinical_review_view(session, session_status=read.status, validation=view)
        _, license_status = verify_installed_license()
        decision = export_decision(
            view,
            teeth_requiring_review=list(session.teeth_requiring_review),
            clinical_review_completed=review["state"] == "REVIEW_COMPLETED",
            license_authorized=bool(license_status["authorized"]),
        )
    if not read.status == ACTIVE:
        raise _error(409, "export_blocked", "The accepted source is no longer current.", reason="stale")
    staging_id = view.get("head_staging_id")
    stage_count = view.get("stage_count")
    return {
        "allowed": bool(decision["allowed"]),
        "reason": decision["reason"],
        "message": (
            EXPORT_MESSAGES.get(str(decision["reason"]), str(decision["reason"]))
            if not decision["allowed"]
            else "Backend export prerequisites are satisfied; no package has been generated or downloaded."
        ),
        "case_id": case_id,
        "session_id": session.session_id,
        "version_id": session.head_version_id,
        "staging_id": staging_id,
        "stage_indexes": (
            list(range(stage_count))
            if isinstance(stage_count, int) and not isinstance(stage_count, bool) and stage_count >= 0
            else []
        ),
        "clinical_acceptance": False,
        "package_generated": False,
    }


@router.post("/export/package")
def export_package(
    case_id: str,
    body: ExportPackageRequest,
    store: StoreDep,
    jobs: JobsDep,
    current: SourceDep,
) -> Response:
    """Build a revision-specific ZIP only after every export authorization gate passes."""
    _guard_legacy(store, case_id)
    with _translate():
        read = store.read(case_id, current_source=current)
        session = read.session
        assert session is not None
        if body.expected_version_id != session.head_version_id:
            raise VersionConflict(session.head_version_id)
        if read.status != ACTIVE:
            raise _error(
                409,
                "export_blocked",
                "The accepted source is no longer current.",
                reason="stale",
            )

        staging_summary = session.head_staging
        stage_count = staging_summary.get("stage_count") if staging_summary else None
        if (
            staging_summary is None
            or staging_summary.get("version_id") != session.head_version_id
            or staging_summary.get("staging_id") is None
            or not isinstance(stage_count, int)
            or isinstance(stage_count, bool)
            or stage_count < 1
        ):
            raise _error(
                409,
                "export_blocked",
                "The head revision has no current staging.",
                reason="stale",
            )
        if len(body.stage_indexes) != len(set(body.stage_indexes)):
            raise _error(
                422,
                "export_stage_selection_invalid",
                "Stage indexes must be unique.",
            )
        if any(index >= stage_count for index in body.stage_indexes):
            raise _error(409, "stage_not_found", "A requested stage does not exist.")

        validation = _validation_view(jobs.status(case_id, None, current_source=current))
        review = clinical_review_view(session, session_status=read.status, validation=validation)
        _, license_status = verify_installed_license()
        decision = export_decision(
            validation,
            teeth_requiring_review=list(session.teeth_requiring_review),
            clinical_review_completed=review["state"] == "REVIEW_COMPLETED",
            license_authorized=bool(license_status["authorized"]),
        )
        if not decision["allowed"]:
            reason = str(decision["reason"])
            raise _error(409, "export_blocked", EXPORT_MESSAGES.get(reason, reason), reason=reason)

        source_bindings = session.source.get("bindings")
        if not isinstance(source_bindings, Mapping):
            raise _error(409, "export_source_binding_invalid")
        invalid_source_binding = any(
            not isinstance(arch, str)
            or not isinstance(binding, Mapping)
            or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in binding.items()
            )
            for arch, binding in source_bindings.items()
        )
        if invalid_source_binding:
            raise _error(409, "export_source_binding_invalid")

        record = stage_version(
            session,
            session.head,
            store._crown_vertices(session),
            stage_cap=store.stage_cap,
        )
        if record.summary() != staging_summary:
            raise _error(409, "export_blocked", "The head staging is inconsistent.", reason="stale")

        statuses_by_fdi = session.tooth_statuses(session.head_version_id)
        all_statuses = [*statuses_by_fdi.values(), *session.absent_teeth(session.head_version_id)]
        status_by_fdi = {item["fdi_number"]: item for item in all_statuses}
        plan_teeth = {tooth.tooth_ref: tooth for tooth in session.head.teeth}
        geometries: dict[str, Screen3ToothGeometry] = {}
        for tooth_ref, crown_record in session.crowns.items():
            snapshot = store.crowns.load(crown_record["crown_binding_sha256"])
            fdi_number = crown_record.get("accepted_fdi")
            tooth_status = status_by_fdi.get(fdi_number)
            plan_tooth = plan_teeth.get(tooth_ref)
            binding = source_bindings.get(snapshot.arch)
            if not isinstance(binding, Mapping):
                raise _error(409, "export_source_binding_invalid", arch=snapshot.arch)
            if plan_tooth is None:
                raise _error(409, "export_tooth_revision_mismatch", tooth_ref=tooth_ref)
            geometries[tooth_ref] = Screen3ToothGeometry(
                tooth_ref=tooth_ref,
                arch=snapshot.arch,
                accepted_fdi=fdi_number,
                role=plan_tooth.role,
                status=str((tooth_status or {}).get("status") or "UNKNOWN"),
                status_revision_id=str(
                    (tooth_status or {}).get("revision_id") or session.head_version_id
                ),
                crown_binding_sha256=snapshot.crown_binding_sha256,
                source_scan_sha256=str(binding.get("source_scan_sha256") or ""),
                segmentation_artifact_sha256=str(
                    binding.get("segmentation_artifact_sha256") or ""
                ),
                vertices=snapshot.vertices,
                faces=snapshot.faces,
            )

        package = Screen3TreatmentExportEngine().export(
            session_id=session.session_id,
            version_id=session.head_version_id,
            staging=record,
            requested_stage_indexes=body.stage_indexes,
            teeth=geometries,
            source_bindings=source_bindings,
            tooth_statuses=all_statuses,
        )

    return Response(
        content=package.archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="alignerstudio-treatment-plan.zip"',
            "X-Treatment-Revision": session.head_version_id,
            "X-Treatment-Staging": record.staging_id,
            "X-Export-State": str(package.manifest["export_state"]),
        },
    )
