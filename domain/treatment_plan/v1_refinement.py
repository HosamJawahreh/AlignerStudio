"""Doctor refinement session for the current plan.

A refinement action records who changed what. It does not edit a stored
validation report, source scan, or anatomy evidence. Review states are a
projection onto the existing doctor lifecycle, not a second lifecycle and
not clinical approval.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any

from domain.case.foundation import (
    FoundationError,
    ReviewActionKind,
    project_doctor_lifecycle,
    record_review_action,
    transition_lifecycle,
)
from domain.case.models import Case
from domain.treatment_plan.v1_appliances import ApplianceError, edit_ipr_record
from domain.treatment_plan.v1_occlusion import set_registration_transform
from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    apply_setup_action,
)
from domain.treatment_plan.v1_staging import _remember, note_setup_version
from domain.treatment_plan.v1_validation import acknowledge_finding

CONTRACT_VERSION = "v1-refinement-1"
REVIEW_STATES = frozenset(
    {
        "OPEN",
        "IN_REVIEW",
        "NEEDS_CORRECTION",
        "READY_FOR_DOCTOR_REVIEW",
        "APPROVED_FOR_PRODUCTION_REVIEW",
    }
)
_FINDING_STATES = {
    "acknowledge": "acknowledged",
    "resolve": "resolved",
    "reopen": "reopened",
    "comment": "comment",
}
_LIFECYCLE_TARGET = {
    "NEEDS_CORRECTION": "needs_review",
    "IN_REVIEW": "doctor_review",
    "READY_FOR_DOCTOR_REVIEW": "doctor_review",
    "APPROVED_FOR_PRODUCTION_REVIEW": "approved",
}
_LIFECYCLE_NOTE = (
    "This review state uses the existing doctor lifecycle. "
    "It is not clinical approval."
)


class RefinementError(SetupFoundationError):
    """A refinement action cannot be applied."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _digest(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def empty_refinement_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "session_id": uuid.uuid4().hex,
        "review_state": "OPEN",
        "clinical_approval": False,
        "clinically_approved": False,
        "actions": [],
        "corrections": [],
        "stale_dependents": [],
        "lifecycle": {
            "system": "doctor_lifecycle",
            "applied": False,
            "projected_marker": None,
            "clinical_approval": False,
            "note": _LIFECYCLE_NOTE,
        },
    }


def _document(case: Case) -> dict[str, Any]:
    current = getattr(case, "refinement_document", None)
    if not isinstance(current, dict):
        current = empty_refinement_document(case.id)
        case.refinement_document = current
    current["clinical_approval"] = False
    current["clinically_approved"] = False
    return current


def _source_fingerprint(case: Case) -> list[tuple[str | None, str | None]]:
    rows: list[tuple[str | None, str | None]] = []
    for item in case.intake_artifacts or []:
        if isinstance(item, dict):
            rows.append((item.get("sha256"), item.get("prepared_sha256")))
    return rows


def _active_validation(case: Case) -> dict[str, Any] | None:
    document = getattr(case, "validation_document", None)
    if not isinstance(document, dict):
        return None
    active_id = document.get("active_report_id")
    return next(
        (
            item
            for item in document.get("reports") or []
            if item.get("validation_id") == active_id
        ),
        None,
    )


def _previous_finding_state(case: Case, finding_id: str) -> str:
    document = getattr(case, "validation_document", None)
    if not isinstance(document, dict):
        return "unreviewed"
    prior = [
        item
        for item in document.get("acknowledgements") or []
        if item.get("finding_id") == finding_id and item.get("state") != "comment"
    ]
    if not prior:
        return "unreviewed"
    return str(prior[-1].get("state") or "unreviewed")


def _record_action(
    document: dict[str, Any],
    *,
    kind: str,
    role: str,
    finding_id: str | None,
    previous_state: str | None,
    new_state: str | None,
    comment: str,
    validation: dict[str, Any] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    action = {
        "action_id": _digest(kind, finding_id, len(document["actions"]), _now()),
        "kind": kind,
        "actor_role": role,
        "timestamp": _now(),
        "finding_id": finding_id,
        "previous_state": previous_state,
        "new_state": new_state,
        "comment": comment,
        "parent_validation_id": None if validation is None else validation.get("validation_id"),
        "parent_validation_version": None if validation is None else validation.get("version"),
        "provenance": {
            "method": "doctor_refinement",
            "method_version": CONTRACT_VERSION,
            "author_role": role,
            "timestamp": _now(),
        },
        "clinical_verification": False,
        "changes_validation_findings": False,
    }
    if extra:
        action.update(extra)
    document["actions"].append(action)
    document["clinical_approval"] = False
    return action


def _finding_action(case: Case, payload: dict[str, Any], kind: str) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    finding_id = str(payload.get("finding_id") or "")
    if not finding_id:
        raise RefinementError("A finding action needs a finding id.")
    validation = _active_validation(case)
    if validation is None:
        raise RefinementError("There is no validation report to review.")
    before = copy.deepcopy(validation.get("findings"))
    previous = _previous_finding_state(case, finding_id)
    new_state = previous if kind == "comment" else _FINDING_STATES[kind]
    stored = getattr(case, "validation_document", None)
    acknowledge_finding(
        stored,
        {
            "actor_role": role,
            "finding_id": finding_id,
            "review_state": _FINDING_STATES[kind],
            "comment": str(payload.get("comment") or ""),
            "previous_state": previous,
        },
    )
    if validation.get("findings") != before:
        raise RefinementError("A finding review changed the validation snapshot.")
    _record_action(
        document,
        kind=kind,
        role=role,
        finding_id=finding_id,
        previous_state=previous,
        new_state=new_state,
        comment=str(payload.get("comment") or ""),
        validation=validation,
    )
    if kind == "comment" and str(payload.get("comment") or "").strip():
        record_review_action(
            case,
            ReviewActionKind.COMMENT,
            actor_role=role,
            target=f"validation:{finding_id}",
            comment=str(payload["comment"]),
        )
    return document


def _arch(payload: dict[str, Any]) -> str:
    arch = str(payload.get("arch") or "upper")
    if arch not in {"upper", "lower"}:
        raise RefinementError("Arch must be upper or lower.")
    return arch


def _artifact(case: Case, arch: str) -> dict[str, Any]:
    matches = []
    for item in case.intake_artifacts or []:
        if not isinstance(item, dict):
            continue
        recorded = item.get("arch")
        name = recorded.get("arch") if isinstance(recorded, dict) else recorded
        if name == arch:
            matches.append(item)
    if not matches:
        raise RefinementError("No source artifact is stored for that arch.")
    return matches[-1]


def _setup_document(case: Case, arch: str) -> dict[str, Any]:
    stored = getattr(case, "treatment_setups", None)
    document = stored.get(arch) if isinstance(stored, dict) else None
    if not isinstance(document, dict):
        raise RefinementError("No setup is stored for that arch.")
    return document


def _staging_document(case: Case, arch: str) -> dict[str, Any]:
    stored = getattr(case, "staging_documents", None)
    document = stored.get(arch) if isinstance(stored, dict) else None
    if not isinstance(document, dict):
        raise RefinementError("No staging is stored for that arch.")
    return document


def _active_staging(document: dict[str, Any]) -> dict[str, Any]:
    active = document.get("active_staging_id")
    found = next(
        (item for item in document.get("stagings") or [] if item.get("staging_id") == active),
        None,
    )
    if not isinstance(found, dict):
        raise RefinementError("The staging plan was not found.")
    return found


def _derive_staging(staging: dict[str, Any], role: str, operation: str) -> int:
    parent = int(staging.get("version") or 1)
    _remember(staging)
    staging["version"] = parent + 1
    staging["status"] = "DOCTOR_REFINED"
    staging["updated_at"] = _now()
    staging["author_role"] = role
    staging["last_operation"] = operation
    staging["clinically_verified"] = False
    return parent


def _propagate(case: Case, arch: str, dependents: list[str]) -> None:
    from domain.treatment_plan.v1_manufacturing_prep import note_manufacturing_stale
    from domain.treatment_plan.v1_occlusion import note_plan_version
    from domain.treatment_plan.v1_validation import note_validation_stale

    if "staging" in dependents:
        setups = getattr(case, "treatment_setups", None) or {}
        stagings = getattr(case, "staging_documents", None) or {}
        if isinstance(stagings, dict) and isinstance(stagings.get(arch), dict):
            if isinstance(setups, dict) and isinstance(setups.get(arch), dict):
                note_setup_version(stagings[arch], setups[arch])
    occlusion = getattr(case, "occlusion_document", None)
    if isinstance(occlusion, dict) and "occlusion" in dependents:
        note_plan_version(
            occlusion,
            setups=getattr(case, "treatment_setups", None),
            stagings=getattr(case, "staging_documents", None),
        )
        occlusion["freshness"] = "stale"
        occlusion["stale_reason"] = "A refinement changed an upstream plan record."
    validation = getattr(case, "validation_document", None)
    if isinstance(validation, dict) and "validation" in dependents:
        note_validation_stale(
            validation,
            {
                "case_id": case.id,
                "artifacts": list(case.intake_artifacts or []),
                "setups": getattr(case, "treatment_setups", None) or {},
                "stagings": getattr(case, "staging_documents", None) or {},
                "occlusion": occlusion,
            },
        )
    manufacturing = getattr(case, "manufacturing_document", None)
    if isinstance(manufacturing, dict) and "manufacturing" in dependents:
        note_manufacturing_stale(
            manufacturing,
            {
                "case_id": case.id,
                "artifacts": list(case.intake_artifacts or []),
                "setups": getattr(case, "treatment_setups", None) or {},
                "stagings": getattr(case, "staging_documents", None) or {},
            },
        )
    document = _document(case)
    document["stale_dependents"] = list(dict.fromkeys(dependents))


def _correction(
    document: dict[str, Any],
    *,
    kind: str,
    role: str,
    comment: str,
    parent: dict[str, Any],
    derived: dict[str, Any],
    finding_id: str | None,
    validation: dict[str, Any] | None,
) -> None:
    document["corrections"].append(
        {
            "correction_id": _digest(kind, len(document["corrections"])),
            "kind": kind,
            "actor_role": role,
            "timestamp": _now(),
            "finding_id": finding_id,
            "comment": comment,
            "parent": parent,
            "derived": derived,
            "source_evidence_unchanged": True,
            "clinical_verification": False,
            "provenance": {
                "method": "doctor_refinement_correction",
                "method_version": CONTRACT_VERSION,
                "author_role": role,
            },
        }
    )
    _record_action(
        document,
        kind=kind,
        role=role,
        finding_id=finding_id,
        previous_state=None,
        new_state="derived",
        comment=comment,
        validation=validation,
        extra={"parent": parent, "derived": derived},
    )


def _guard_sources(case: Case, before: list[tuple[str | None, str | None]]) -> None:
    if _source_fingerprint(case) != before:
        raise RefinementError("Refinement changed source evidence.")


def _setup_is_session_projection(document: dict[str, Any]) -> bool:
    if document.get("projected_from_treatment_session") is True:
        return True
    active = next(
        (
            item
            for item in document.get("setups") or []
            if item.get("setup_id") == document.get("active_setup_id")
        ),
        None,
    )
    if not isinstance(active, dict):
        return False
    if active.get("projected_from_treatment_session") is True:
        return True
    provenance = active.get("provenance") if isinstance(active.get("provenance"), dict) else {}
    return provenance.get("method") == "projected_from_treatment_session"


def _correct_setup_via_session(
    case: Case,
    payload: dict[str, Any],
    *,
    session_store: Any,
) -> dict[str, Any]:
    from domain.treatment_plan.v1_session_case_bridge import (
        reproject_setup_version_after_session_edit,
        sync_session_edit_from_refinement,
    )

    document = _document(case)
    role = _actor(payload.get("actor_role"))
    arch = _arch(payload)
    instance_id = str(payload.get("instance_id") or "")
    if not instance_id:
        raise RefinementError("A setup correction needs an instance id.")
    before_sources = _source_fingerprint(case)
    parent_session = session_store.get(case.id)
    parent_plan_version = getattr(getattr(parent_session, "proposal", None), "version_id", None)
    try:
        updated_session = sync_session_edit_from_refinement(
            session_store,
            case.id,
            arch=arch,
            instance_id=instance_id,
            translation=payload.get("translation"),
            reason="doctor_edit",
        )
    except (TypeError, ValueError) as exc:
        # TreatmentSessionError is a ValueError subclass.
        raise RefinementError(str(exc)) from exc
    _guard_sources(case, before_sources)
    parent_version, derived_version, setup_id = reproject_setup_version_after_session_edit(
        case,
        updated_session,
        arch=arch,
        instance_id=instance_id,
        comment=str(payload.get("comment") or ""),
        actor_role=role,
    )
    derived_plan_version = getattr(getattr(updated_session, "proposal", None), "version_id", None)
    _correction(
        document,
        kind="correct_setup_transform",
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={
            "arch": arch,
            "setup_version": parent_version,
            "plan_version_id": parent_plan_version,
            "source": "treatment_session",
        },
        derived={
            "arch": arch,
            "setup_version": derived_version,
            "setup_id": setup_id,
            "plan_version_id": derived_plan_version,
            "source": "treatment_session",
        },
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, arch, ["staging", "occlusion", "validation", "manufacturing"])
    return document


def _correct_setup(
    case: Case,
    payload: dict[str, Any],
    *,
    session_store: Any | None = None,
) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    arch = _arch(payload)
    # Prefer the authoritative TreatmentSession when Case setups are session projections
    # (or were just materialized from the session by the route binder).
    if session_store is not None:
        try:
            setup_document = _setup_document(case, arch)
        except RefinementError:
            setup_document = None
        else:
            if _setup_is_session_projection(setup_document):
                return _correct_setup_via_session(case, payload, session_store=session_store)
            # Empty projection shell without teeth still belongs to the session path.
            active = next(
                (
                    item
                    for item in setup_document.get("setups") or []
                    if item.get("setup_id") == setup_document.get("active_setup_id")
                ),
                None,
            )
            if isinstance(active, dict) and not (active.get("teeth") or []):
                return _correct_setup_via_session(case, payload, session_store=session_store)

    artifact = _artifact(case, arch)
    before_sources = _source_fingerprint(case)
    before_review = copy.deepcopy((artifact.get("segmentation") or {}).get("review"))
    setup_document = _setup_document(case, arch)
    active = next(
        (
            item
            for item in setup_document.get("setups") or []
            if item.get("setup_id") == setup_document.get("active_setup_id")
        ),
        None,
    )
    parent_version = None if active is None else active.get("version")
    try:
        apply_setup_action(
            setup_document,
            artifact,
            {
                "action": "refine",
                "instance_id": payload.get("instance_id"),
                "translation": payload.get("translation"),
                "rotation": payload.get("rotation"),
                "actor_role": role,
                "comment": payload.get("comment") or "",
            },
            case_id=case.id,
        )
    except SetupFoundationError as exc:
        raise RefinementError(str(exc)) from exc
    _guard_sources(case, before_sources)
    if (artifact.get("segmentation") or {}).get("review") != before_review:
        raise RefinementError("Refinement changed segmentation review.")
    derived = next(
        (
            item
            for item in setup_document.get("setups") or []
            if item.get("setup_id") == setup_document.get("active_setup_id")
        ),
        {},
    )
    _correction(
        document,
        kind="correct_setup_transform",
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={"arch": arch, "setup_version": parent_version},
        derived={
            "arch": arch,
            "setup_version": derived.get("version"),
            "setup_id": derived.get("setup_id"),
        },
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, arch, ["staging", "occlusion", "validation", "manufacturing"])
    return document


def _correct_stage(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    arch = _arch(payload)
    before_sources = _source_fingerprint(case)
    staging = _active_staging(_staging_document(case, arch))
    index = payload.get("stage_index")
    stages = staging.get("stages") or []
    if not isinstance(index, int) or not 0 <= index < len(stages):
        raise RefinementError("That stage is not in the plan.")
    parent_version = _derive_staging(staging, role, "stage_metadata")
    stage = stages[index]
    stage["doctor_label"] = str(payload.get("label") or stage.get("doctor_label") or "")
    stage["doctor_comment"] = str(payload.get("comment") or "")
    stage["metadata_truth_state"] = "DOCTOR_AUTHORED"
    stage["metadata_provenance"] = {
        "method": "doctor_stage_metadata",
        "author_role": role,
        "parent_staging_version": parent_version,
        "staging_version": staging["version"],
    }
    _guard_sources(case, before_sources)
    _correction(
        document,
        kind="correct_stage_metadata",
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={"arch": arch, "staging_version": parent_version, "stage_index": index},
        derived={"arch": arch, "staging_version": staging["version"], "stage_index": index},
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, arch, ["occlusion", "validation", "manufacturing"])
    return document


def _correct_ipr(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    arch = _arch(payload)
    before_sources = _source_fingerprint(case)
    staging = _active_staging(_staging_document(case, arch))
    parent_version = int(staging.get("version") or 1)
    edit = {
        "record_id": payload.get("record_id"),
        "actor_role": role,
        "comment": payload.get("comment") or "",
    }
    if payload.get("amount") is not None:
        edit["amount"] = payload.get("amount")
    if payload.get("stage_index") is not None:
        edit["stage_index"] = payload.get("stage_index")
    if payload.get("affected_instances") is not None:
        edit["affected_instances"] = payload.get("affected_instances")
    try:
        record = edit_ipr_record(staging, edit)
    except ApplianceError as exc:
        raise RefinementError(str(exc)) from exc
    derived_parent = _derive_staging(staging, role, "ipr")
    record["source_staging_version"] = staging["version"]
    _guard_sources(case, before_sources)
    _correction(
        document,
        kind="correct_ipr",
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={
            "arch": arch,
            "staging_version": parent_version,
            "ipr_version": record.get("parent_version"),
        },
        derived={
            "arch": arch,
            "staging_version": staging["version"],
            "ipr_version": record.get("version"),
            "record_id": record.get("record_id"),
            "parent_staging_version": derived_parent,
        },
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, arch, ["occlusion", "validation", "manufacturing"])
    return document


def _version_metadata(
    staging: dict[str, Any],
    collection: str,
    payload: dict[str, Any],
    role: str,
) -> dict[str, Any]:
    record_id = str(payload.get("record_id") or "")
    found = next(
        (
            item
            for item in staging.get(collection) or []
            if item.get("record_id") == record_id
        ),
        None,
    )
    if not isinstance(found, dict):
        raise RefinementError("That record was not found.")
    if found.get("stale") is True:
        raise RefinementError("A stale record cannot be refined until it is current.")
    found.setdefault("history", []).append(
        {
            "version": found.get("version"),
            "comment": found.get("comment"),
            "placement_stage": found.get("placement_stage"),
            "removal_stage": found.get("removal_stage"),
            "timestamp": found.get("timestamp"),
        }
    )
    parent = int(found.get("version") or 1)
    if payload.get("comment") is not None:
        found["comment"] = str(payload.get("comment") or "")
    if isinstance(payload.get("placement_stage"), int):
        found["placement_stage"] = payload["placement_stage"]
    if isinstance(payload.get("removal_stage"), int):
        found["removal_stage"] = payload["removal_stage"]
    found["version"] = parent + 1
    found["parent_version"] = parent
    found["actor_role"] = role
    found["timestamp"] = _now()
    found["provenance"] = {
        "method": "doctor_refinement_metadata",
        "author_role": role,
        "timestamp": found["timestamp"],
        "parent_version": parent,
        "staging_version": staging.get("version"),
    }
    geometry = found.get("derived_geometry")
    if isinstance(geometry, dict):
        geometry["baked_into_anatomy"] = False
    return found


def _correct_attachment(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("translation") is not None or payload.get("rotation") is not None:
        raise RefinementError(
            "Attachment transform correction needs crown geometry and was not applied."
        )
    return _correct_record(case, payload, "attachment_records", "correct_attachment")


def _correct_auxiliary(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    return _correct_record(case, payload, "auxiliary_records", "correct_auxiliary")


def _correct_record(
    case: Case,
    payload: dict[str, Any],
    collection: str,
    kind: str,
) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    arch = _arch(payload)
    before_sources = _source_fingerprint(case)
    staging = _active_staging(_staging_document(case, arch))
    parent_version = int(staging.get("version") or 1)
    record = _version_metadata(staging, collection, payload, role)
    _derive_staging(staging, role, kind)
    record["source_staging_version"] = staging["version"]
    _guard_sources(case, before_sources)
    _correction(
        document,
        kind=kind,
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={
            "arch": arch,
            "staging_version": parent_version,
            "record_version": record.get("parent_version"),
        },
        derived={
            "arch": arch,
            "staging_version": staging["version"],
            "record_version": record.get("version"),
            "record_id": record.get("record_id"),
            "baked_into_anatomy": False,
        },
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, arch, ["occlusion", "validation", "manufacturing"])
    return document


def _correct_occlusion(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    before_sources = _source_fingerprint(case)
    occlusion = getattr(case, "occlusion_document", None)
    if not isinstance(occlusion, dict):
        raise RefinementError("No occlusion record is stored.")
    upper = _latest(case, "upper")
    lower = _latest(case, "lower")
    before_attempts = len(occlusion.get("registration_attempts") or [])
    set_registration_transform(
        occlusion,
        {"case_id": case.id, "upper": upper, "lower": lower},
        {
            "actor_role": role,
            "method": payload.get("method") or "doctor_rigid_transform",
            "method_version": payload.get("method_version") or "",
            "transform_4x4": payload.get("transform_4x4"),
            "comment": payload.get("comment") or "",
        },
    )
    _guard_sources(case, before_sources)
    if len(occlusion.get("registration_attempts") or []) <= before_attempts:
        raise RefinementError("Occlusion registration was not updated.")
    if (occlusion.get("record") or {}).get("validation_state") == "INVALID":
        raise RefinementError("The registration transform was rejected.")
    registration = occlusion.get("registration") or {}
    _correction(
        document,
        kind="correct_occlusion_registration",
        role=role,
        comment=str(payload.get("comment") or ""),
        parent={"registration_attempts": before_attempts},
        derived={
            "registration_id": registration.get("registration_id"),
            "attempts": len(occlusion.get("registration_attempts") or []),
        },
        finding_id=payload.get("finding_id"),
        validation=_active_validation(case),
    )
    _propagate(case, "upper", ["validation", "manufacturing"])
    return document


def _latest(case: Case, arch: str) -> dict[str, Any] | None:
    found = None
    for item in case.intake_artifacts or []:
        if not isinstance(item, dict):
            continue
        recorded = item.get("arch")
        name = recorded.get("arch") if isinstance(recorded, dict) else recorded
        if name == arch and item.get("role") != "BITE_REGISTRATION":
            found = item
    return found


def _set_review(case: Case, payload: dict[str, Any]) -> dict[str, Any]:
    document = _document(case)
    role = _actor(payload.get("actor_role"))
    state = str(payload.get("review_state") or "")
    if state not in REVIEW_STATES:
        raise RefinementError("That review state is not recognized.")
    previous = document.get("review_state")
    document["review_state"] = state
    document["clinical_approval"] = False
    target = _LIFECYCLE_TARGET.get(state)
    applied = False
    marker = project_doctor_lifecycle(case).value
    detail = _LIFECYCLE_NOTE
    if target is not None:
        try:
            transition_lifecycle(
                case,
                target,
                actor_role=role,
                comment=str(payload.get("comment") or ""),
            )
            applied = True
            marker = target
        except FoundationError as exc:
            detail = str(exc)
    document["lifecycle"] = {
        "system": "doctor_lifecycle",
        "applied": applied,
        "projected_marker": marker,
        "clinical_approval": False,
        "note": detail,
    }
    _record_action(
        document,
        kind="set_review_state",
        role=role,
        finding_id=None,
        previous_state=str(previous),
        new_state=state,
        comment=str(payload.get("comment") or ""),
        validation=_active_validation(case),
    )
    return document


def apply_refinement_action(
    case: Case,
    payload: dict[str, Any],
    *,
    session_store: Any | None = None,
) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    if action in _FINDING_STATES:
        return _finding_action(case, payload, action)
    if action == "correct_setup_transform":
        return _correct_setup(case, payload, session_store=session_store)
    if action == "correct_stage_metadata":
        return _correct_stage(case, payload)
    if action == "correct_ipr":
        return _correct_ipr(case, payload)
    if action == "correct_attachment":
        return _correct_attachment(case, payload)
    if action == "correct_auxiliary":
        return _correct_auxiliary(case, payload)
    if action == "correct_occlusion_registration":
        return _correct_occlusion(case, payload)
    if action == "set_review_state":
        return _set_review(case, payload)
    raise RefinementError("Unknown refinement action.")


def note_refinement_context(case: Case) -> None:
    """Keep the session attached without rewriting its action history."""
    if isinstance(getattr(case, "refinement_document", None), dict):
        case.refinement_document["clinical_approval"] = False
