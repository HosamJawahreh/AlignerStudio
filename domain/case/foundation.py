"""Doctor-facing case foundation for V1-Final-Plan-0.

CaseStatus remains the technical intake record. DoctorLifecycle is the only
doctor-facing status, and it is a projection of that record plus an explicit
review marker and the processing job. The two are not competing UI statuses.

Doctor prescription fields are author inputs. Empty fields stay empty.
Accepting a model prediction records the action and does not rewrite the model
or mark it clinically verified.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from domain.case.models import Case, CaseStatus


class FoundationError(ValueError):
    """A foundation write violated the product-truth contract."""


class ActorRole(str, Enum):
    DOCTOR = "doctor"
    TECHNICIAN = "technician"
    REVIEWER = "reviewer"


class DoctorLifecycle(str, Enum):
    NEW = "new"
    IMPORTED = "imported"
    PROCESSING = "processing"
    PLANNING = "planning"
    NEEDS_REVIEW = "needs_review"
    DOCTOR_REVIEW = "doctor_review"
    APPROVED = "approved"
    PRODUCTION = "production"
    EXPORTED = "exported"
    ARCHIVED = "archived"


class ReviewActionKind(str, Enum):
    NEEDS_REVIEW = "needs_review"
    REQUESTED_CHANGES = "requested_changes"
    COMMENT = "comment"
    ACCEPT = "accept"
    REJECT = "reject"
    SEND_BACK = "send_back"


class WorkspaceViewMode(str, Enum):
    DOCTOR_CAD = "doctor_cad"
    PATIENT_PRESENTATION = "patient_presentation"


_EXPLICIT_MARKERS = {
    DoctorLifecycle.NEEDS_REVIEW,
    DoctorLifecycle.DOCTOR_REVIEW,
    DoctorLifecycle.APPROVED,
    DoctorLifecycle.PRODUCTION,
    DoctorLifecycle.EXPORTED,
    DoctorLifecycle.ARCHIVED,
}

_TRANSITIONS: dict[DoctorLifecycle, set[DoctorLifecycle]] = {
    DoctorLifecycle.NEW: {DoctorLifecycle.NEEDS_REVIEW},
    DoctorLifecycle.IMPORTED: {DoctorLifecycle.NEEDS_REVIEW, DoctorLifecycle.DOCTOR_REVIEW},
    DoctorLifecycle.PROCESSING: set(),
    DoctorLifecycle.PLANNING: {DoctorLifecycle.NEEDS_REVIEW, DoctorLifecycle.DOCTOR_REVIEW},
    DoctorLifecycle.NEEDS_REVIEW: {DoctorLifecycle.DOCTOR_REVIEW},
    DoctorLifecycle.DOCTOR_REVIEW: {DoctorLifecycle.APPROVED, DoctorLifecycle.NEEDS_REVIEW},
    DoctorLifecycle.APPROVED: {DoctorLifecycle.PRODUCTION, DoctorLifecycle.NEEDS_REVIEW},
    DoctorLifecycle.PRODUCTION: {DoctorLifecycle.EXPORTED, DoctorLifecycle.NEEDS_REVIEW},
    DoctorLifecycle.EXPORTED: {DoctorLifecycle.ARCHIVED, DoctorLifecycle.NEEDS_REVIEW},
    DoctorLifecycle.ARCHIVED: set(),
}

_LABELS = {
    DoctorLifecycle.NEW: "New",
    DoctorLifecycle.IMPORTED: "Imported",
    DoctorLifecycle.PROCESSING: "Processing",
    DoctorLifecycle.PLANNING: "Planning",
    DoctorLifecycle.NEEDS_REVIEW: "Needs Review",
    DoctorLifecycle.DOCTOR_REVIEW: "Doctor Review",
    DoctorLifecycle.APPROVED: "Approved",
    DoctorLifecycle.PRODUCTION: "Production",
    DoctorLifecycle.EXPORTED: "Exported",
    DoctorLifecycle.ARCHIVED: "Archived",
}

_EXPLANATIONS = {
    DoctorLifecycle.NEW: "This case has no imported scan yet.",
    DoctorLifecycle.IMPORTED: "Scan files are stored. Preparation and segmentation come next.",
    DoctorLifecycle.PROCESSING: "A processing job is running for this case.",
    DoctorLifecycle.PLANNING: "A plan exists for this case and can be reviewed.",
    DoctorLifecycle.NEEDS_REVIEW: "This case is waiting for review.",
    DoctorLifecycle.DOCTOR_REVIEW: "The doctor is reviewing this case.",
    DoctorLifecycle.APPROVED: (
        "The doctor accepted this review. This is not clinical verification of a model."
    ),
    DoctorLifecycle.PRODUCTION: "This case is in production preparation.",
    DoctorLifecycle.EXPORTED: "An export has been recorded for this case.",
    DoctorLifecycle.ARCHIVED: "This case is archived.",
}

_PRIMARY_ACTIONS = {
    DoctorLifecycle.IMPORTED: ("needs_review", "Mark needs review"),
    DoctorLifecycle.PLANNING: ("doctor_review", "Open doctor review"),
    DoctorLifecycle.NEEDS_REVIEW: ("doctor_review", "Open doctor review"),
    DoctorLifecycle.DOCTOR_REVIEW: ("approved", "Accept review"),
    DoctorLifecycle.APPROVED: ("production", "Move to production"),
    DoctorLifecycle.PRODUCTION: ("exported", "Mark exported"),
    DoctorLifecycle.EXPORTED: ("archived", "Archive case"),
}

_PRESCRIPTION_FIELDS = (
    "treatment_goals",
    "movement_preferences",
    "staging_preferences",
    "ipr_preferences",
    "attachment_preferences",
    "notes",
    "constraints",
    "locks",
    "exclusions",
)
_LIST_FIELDS = {"constraints", "locks", "exclusions"}


def empty_prescription() -> dict[str, Any]:
    """Doctor-authored inputs. Every field starts empty. Nothing is invented."""
    return {
        "treatment_goals": "",
        "movement_preferences": "",
        "staging_preferences": "",
        "ipr_preferences": "",
        "attachment_preferences": "",
        "notes": "",
        "constraints": [],
        "locks": [],
        "exclusions": [],
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _parse_role(actor_role: ActorRole | str) -> ActorRole:
    try:
        return actor_role if isinstance(actor_role, ActorRole) else ActorRole(actor_role)
    except ValueError as error:
        raise FoundationError(
            "Actor role must be doctor, technician, or reviewer."
        ) from error


def _parse_lifecycle(value: DoctorLifecycle | str) -> DoctorLifecycle:
    try:
        return value if isinstance(value, DoctorLifecycle) else DoctorLifecycle(value)
    except ValueError as error:
        raise FoundationError(f"Unknown doctor lifecycle '{value}'.") from error


def processing_active(case: Case) -> bool:
    status = getattr(case, "processing_status", None) or {}
    return isinstance(status, dict) and status.get("stage_status") == "PROCESSING"


def project_doctor_lifecycle(case: Case) -> DoctorLifecycle:
    """Single doctor-facing status. CaseStatus is not a second lifecycle."""
    foundation = _record(case)
    marker = foundation.get("phase_marker")
    parsed = DoctorLifecycle(marker) if marker else None
    if parsed == DoctorLifecycle.ARCHIVED:
        return DoctorLifecycle.ARCHIVED
    if processing_active(case):
        return DoctorLifecycle.PROCESSING
    if parsed in _EXPLICIT_MARKERS:
        return parsed
    if case.status == CaseStatus.PLAN_GENERATED:
        return DoctorLifecycle.PLANNING
    if case.meshes or case.status in {
        CaseStatus.MESH_UPLOADED,
        CaseStatus.MESH_VALIDATED,
        CaseStatus.MESH_REJECTED,
    }:
        return DoctorLifecycle.IMPORTED
    return DoctorLifecycle.NEW


def _state_document(foundation: dict[str, Any]) -> dict[str, Any]:
    return {
        "clinical_verification": False,
        "last_projected": foundation.get("last_projected"),
        "phase_marker": foundation.get("phase_marker"),
        "prescription": foundation["prescription"],
        "review_actions": [
            {
                "action": item["action"],
                "clinical_verification": False,
                "comment": item["comment"],
                "id": item["id"],
                "model_snapshot_hash": item.get("model_snapshot_hash"),
                "rewrites_model": False,
                "target": item["target"],
            }
            for item in foundation["review_actions"]
        ],
        "view_mode": foundation["view_mode"],
    }


def _rehash(foundation: dict[str, Any]) -> str:
    foundation["clinical_verification"] = False
    digest = _digest(_state_document(foundation))
    foundation["state_hash"] = digest
    return digest


def _blank_record() -> dict[str, Any]:
    record = {
        "phase_marker": None,
        "last_projected": None,
        "view_mode": WorkspaceViewMode.DOCTOR_CAD.value,
        "prescription": empty_prescription(),
        "review_actions": [],
        "audit": [],
        "clinical_verification": False,
        "state_hash": "",
    }
    _rehash(record)
    return record


def _record(case: Case) -> dict[str, Any]:
    foundation = getattr(case, "foundation", None)
    if not isinstance(foundation, dict):
        foundation = _blank_record()
        case.foundation = foundation
    foundation["clinical_verification"] = False
    prescription = foundation.setdefault("prescription", empty_prescription())
    for field in _PRESCRIPTION_FIELDS:
        prescription.setdefault(field, [] if field in _LIST_FIELDS else "")
    foundation.setdefault("review_actions", [])
    foundation.setdefault("audit", [])
    foundation.setdefault("view_mode", WorkspaceViewMode.DOCTOR_CAD.value)
    foundation.setdefault("phase_marker", None)
    foundation.setdefault("last_projected", None)
    if not foundation.get("state_hash"):
        _rehash(foundation)
    return foundation


def ensure_foundation(case: Case) -> dict[str, Any]:
    return _record(case)


def _audit(
    foundation: dict[str, Any],
    *,
    actor_role: ActorRole,
    previous_state: str | None,
    new_state: str | None,
    previous_hash: str | None,
    kind: str,
    detail: str,
) -> None:
    resulting = _rehash(foundation)
    foundation["audit"].append(
        {
            "id": str(uuid4()),
            "actor_role": actor_role.value,
            "timestamp": _now(),
            "previous_state": previous_state,
            "new_state": new_state,
            "previous_hash": previous_hash,
            "resulting_hash": resulting,
            "kind": kind,
            "detail": detail,
        }
    )


def prepare_case_foundation(case: Case, *, actor_role: ActorRole | str = ActorRole.DOCTOR) -> bool:
    """Record a derived lifecycle change. Explicit markers are left intact."""
    role = _parse_role(actor_role)
    foundation = _record(case)
    projected = project_doctor_lifecycle(case)
    if foundation.get("last_projected") == projected.value:
        return False
    previous_state = foundation.get("last_projected")
    previous_hash = foundation.get("state_hash")
    foundation["last_projected"] = projected.value
    _audit(
        foundation,
        actor_role=role,
        previous_state=previous_state,
        new_state=projected.value,
        previous_hash=previous_hash,
        kind="lifecycle",
        detail="Projected from intake status and processing. Not a second status.",
    )
    return True


def _current(case: Case) -> DoctorLifecycle:
    return project_doctor_lifecycle(case)


def transition_lifecycle(
    case: Case,
    target: DoctorLifecycle | str,
    *,
    actor_role: ActorRole | str = ActorRole.DOCTOR,
    comment: str = "",
) -> dict[str, Any]:
    role = _parse_role(actor_role)
    destination = _parse_lifecycle(target)
    if destination not in _EXPLICIT_MARKERS:
        raise FoundationError(
            "New, Imported, Processing, and Planning are projected, not stored as a second status."
        )
    foundation = _record(case)
    current = _current(case)
    if destination not in _TRANSITIONS[current]:
        raise FoundationError(
            f"Cannot move from {_LABELS[current]} to {_LABELS[destination]}."
        )
    previous_hash = foundation.get("state_hash")
    foundation["phase_marker"] = destination.value
    if destination == DoctorLifecycle.APPROVED:
        foundation["review_actions"].append(
            _review_entry(
                action=ReviewActionKind.ACCEPT,
                actor_role=role,
                target="case-review",
                comment=comment,
                model_snapshot_hash=None,
            )
        )
    foundation["last_projected"] = destination.value
    _audit(
        foundation,
        actor_role=role,
        previous_state=current.value,
        new_state=destination.value,
        previous_hash=previous_hash,
        kind="lifecycle",
        detail=comment or f"Doctor lifecycle {_LABELS[destination]}.",
    )
    return foundation_payload(case)


def _clean_text_list(values: list[str], field: str) -> list[str]:
    if not isinstance(values, list):
        raise FoundationError(f"{field} must be a list of doctor-authored text.")
    cleaned: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise FoundationError(f"{field} entries must be text. No clinical number is assumed.")
        token = item.strip()
        if token:
            cleaned.append(token)
    return cleaned


def update_prescription(
    case: Case,
    changes: dict[str, Any],
    *,
    actor_role: ActorRole | str = ActorRole.DOCTOR,
) -> dict[str, Any]:
    """Apply doctor-authored fields. Omitted fields stay as stored. Empty stays empty."""
    role = _parse_role(actor_role)
    unknown = set(changes) - set(_PRESCRIPTION_FIELDS)
    if unknown:
        raise FoundationError(
            "Prescription fields are doctor-authored text. Clinical thresholds are not accepted."
        )
    foundation = _record(case)
    prescription = foundation["prescription"]
    previous_hash = foundation.get("state_hash")
    current = _current(case).value
    for field, value in changes.items():
        if field in _LIST_FIELDS:
            if value is None:
                continue
            prescription[field] = _clean_text_list(value, field)
        else:
            if value is None:
                continue
            if not isinstance(value, str):
                raise FoundationError(f"{field} must be text. Empty means unset.")
            prescription[field] = value
    _audit(
        foundation,
        actor_role=role,
        previous_state=current,
        new_state=current,
        previous_hash=previous_hash,
        kind="prescription",
        detail="Doctor-authored planning inputs.",
    )
    return foundation_payload(case)


def _review_entry(
    *,
    action: ReviewActionKind,
    actor_role: ActorRole,
    target: str,
    comment: str,
    model_snapshot_hash: str | None,
) -> dict[str, Any]:
    return {
        "id": str(uuid4()),
        "action": action.value,
        "actor_role": actor_role.value,
        "timestamp": _now(),
        "target": target,
        "comment": comment,
        "clinical_verification": False,
        "rewrites_model": False,
        "model_snapshot_hash": model_snapshot_hash,
    }


def accept_model_prediction(
    case: Case,
    model_snapshot: dict[str, Any],
    *,
    actor_role: ActorRole | str = ActorRole.DOCTOR,
    comment: str = "",
    target: str = "model-snapshot",
) -> dict[str, Any]:
    """Record acceptance. The snapshot object is not rewritten or marked verified."""
    if not isinstance(model_snapshot, dict):
        raise FoundationError("A model snapshot must be an object.")
    role = _parse_role(actor_role)
    before = json.loads(_canonical(model_snapshot))
    digest = _digest(model_snapshot)
    foundation = _record(case)
    previous_hash = foundation.get("state_hash")
    current = _current(case).value
    foundation["review_actions"].append(
        _review_entry(
            action=ReviewActionKind.ACCEPT,
            actor_role=role,
            target=target,
            comment=comment,
            model_snapshot_hash=digest,
        )
    )
    foundation["clinical_verification"] = False
    _audit(
        foundation,
        actor_role=role,
        previous_state=current,
        new_state=current,
        previous_hash=previous_hash,
        kind="review",
        detail="Accepted model prediction without rewriting it or verifying it clinically.",
    )
    if model_snapshot != before:
        raise FoundationError("Model acceptance must not mutate the model snapshot.")
    return foundation_payload(case)


def record_review_action(
    case: Case,
    action: ReviewActionKind | str,
    *,
    actor_role: ActorRole | str = ActorRole.DOCTOR,
    target: str = "case",
    comment: str = "",
    model_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    role = _parse_role(actor_role)
    try:
        kind = action if isinstance(action, ReviewActionKind) else ReviewActionKind(action)
    except ValueError as error:
        raise FoundationError(f"Unknown review action '{action}'.") from error
    if not isinstance(target, str) or not target.strip():
        raise FoundationError("A review action needs a target.")
    if kind == ReviewActionKind.ACCEPT and model_snapshot is not None:
        return accept_model_prediction(
            case,
            model_snapshot,
            actor_role=role,
            comment=comment,
            target=target.strip(),
        )
    needs_text = kind in {ReviewActionKind.COMMENT, ReviewActionKind.REQUESTED_CHANGES}
    if needs_text and not comment.strip():
        raise FoundationError("A comment or requested change needs text. Nothing is invented.")
    if kind == ReviewActionKind.COMMENT:
        foundation = _record(case)
        previous_hash = foundation.get("state_hash")
        current = _current(case).value
        foundation["review_actions"].append(
            _review_entry(
                action=kind,
                actor_role=role,
                target=target.strip(),
                comment=comment,
                model_snapshot_hash=None,
            )
        )
        _audit(
            foundation,
            actor_role=role,
            previous_state=current,
            new_state=current,
            previous_hash=previous_hash,
            kind="review",
            detail=comment,
        )
        return foundation_payload(case)
    if kind == ReviewActionKind.ACCEPT:
        foundation = _record(case)
        previous_hash = foundation.get("state_hash")
        current = _current(case).value
        foundation["review_actions"].append(
            _review_entry(
                action=kind,
                actor_role=role,
                target=target.strip(),
                comment=comment,
                model_snapshot_hash=None,
            )
        )
        _audit(
            foundation,
            actor_role=role,
            previous_state=current,
            new_state=current,
            previous_hash=previous_hash,
            kind="review",
            detail="Acceptance recorded. Clinical verification stays false.",
        )
        return foundation_payload(case)
    if kind in {
        ReviewActionKind.NEEDS_REVIEW,
        ReviewActionKind.REQUESTED_CHANGES,
        ReviewActionKind.REJECT,
        ReviewActionKind.SEND_BACK,
    }:
        current = _current(case)
        allowed = _TRANSITIONS[current]
        already_review = current == DoctorLifecycle.NEEDS_REVIEW
        if DoctorLifecycle.NEEDS_REVIEW not in allowed and not already_review:
            raise FoundationError(f"Cannot send {_LABELS[current]} back for review.")
        foundation = _record(case)
        previous_hash = foundation.get("state_hash")
        foundation["review_actions"].append(
            _review_entry(
                action=kind,
                actor_role=role,
                target=target.strip(),
                comment=comment,
                model_snapshot_hash=None,
            )
        )
        if current != DoctorLifecycle.NEEDS_REVIEW:
            foundation["phase_marker"] = DoctorLifecycle.NEEDS_REVIEW.value
            foundation["last_projected"] = DoctorLifecycle.NEEDS_REVIEW.value
            new_state = DoctorLifecycle.NEEDS_REVIEW.value
        else:
            new_state = current.value
        _audit(
            foundation,
            actor_role=role,
            previous_state=current.value,
            new_state=new_state,
            previous_hash=previous_hash,
            kind="review",
            detail=comment or kind.value,
        )
        return foundation_payload(case)
    raise FoundationError(f"Unsupported review action '{kind.value}'.")


def set_view_mode(
    case: Case,
    mode: WorkspaceViewMode | str,
    *,
    actor_role: ActorRole | str = ActorRole.DOCTOR,
) -> dict[str, Any]:
    role = _parse_role(actor_role)
    try:
        parsed = mode if isinstance(mode, WorkspaceViewMode) else WorkspaceViewMode(mode)
    except ValueError as error:
        raise FoundationError("View mode must be doctor_cad or patient_presentation.") from error
    foundation = _record(case)
    if foundation["view_mode"] == parsed.value:
        return foundation_payload(case)
    previous_hash = foundation.get("state_hash")
    current = _current(case).value
    foundation["view_mode"] = parsed.value
    _audit(
        foundation,
        actor_role=role,
        previous_state=current,
        new_state=current,
        previous_hash=previous_hash,
        kind="view",
        detail=(
            "Doctor CAD view."
            if parsed == WorkspaceViewMode.DOCTOR_CAD
            else "Patient presentation view. Presentation geometry stays presentation-only."
        ),
    )
    return foundation_payload(case)


def foundation_payload(case: Case) -> dict[str, Any]:
    """UI contract. doctor_lifecycle is the only lifecycle field."""
    foundation = _record(case)
    lifecycle = project_doctor_lifecycle(case)
    action = _PRIMARY_ACTIONS.get(lifecycle)
    prescription = foundation["prescription"]
    return {
        "doctor_lifecycle": lifecycle.value,
        "lifecycle_label": _LABELS[lifecycle],
        "technical_intake_status": case.status.value,
        "view_mode": foundation["view_mode"],
        "prescription": {
            field: list(prescription[field]) if field in _LIST_FIELDS else prescription[field]
            for field in _PRESCRIPTION_FIELDS
        },
        "review_actions": list(foundation["review_actions"]),
        "audit": list(foundation["audit"]),
        "hierarchy": {
            "primary_state": _LABELS[lifecycle],
            "primary_explanation": _EXPLANATIONS[lifecycle],
            "primary_action": (
                {"id": action[0], "label": action[1]} if action is not None else None
            ),
        },
        "state_hash": foundation["state_hash"],
        "clinical_verification": False,
    }
