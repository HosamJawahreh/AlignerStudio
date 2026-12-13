"""Final doctor review and integrity gate.

The review reads stored case records and appends a new snapshot. It does not
rewrite exports, packages, validation findings, or segmentation evidence.
Doctor approval is a review decision, not clinical verification.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from domain.treatment_plan.v1_setup_foundation import SetupFoundationError, _actor

CONTRACT_VERSION = "v1-final-review-1"
_BLOCKING = frozenset({"INVALID", "STALE", "NOT_AVAILABLE", "REQUIRES_REVIEW"})
_ACTIONS = frozenset(
    {
        "open_review",
        "verify_integrity",
        "acknowledge_finding",
        "resolve_finding",
        "reopen_finding",
        "comment",
        "mark_ready_for_doctor_review",
        "accept_review",
        "request_changes",
        "approve_for_production_review",
        "grant_clinical_approval",
    }
)
_ACK = {
    "acknowledge_finding": "acknowledged",
    "resolve_finding": "resolved",
    "reopen_finding": "reopened",
    "comment": "comment",
}
_DECISIONS = {
    "mark_ready_for_doctor_review": "READY_FOR_DOCTOR_REVIEW",
    "accept_review": "READY_FOR_DOCTOR_REVIEW",
    "request_changes": "NEEDS_CHANGES",
    "approve_for_production_review": "APPROVED_FOR_PRODUCTION_REVIEW",
    "grant_clinical_approval": "APPROVED_FOR_PRODUCTION_REVIEW",
}
_BLOCKING_FOR_CLINICAL = frozenset({"INVALID", "STALE", "NOT_AVAILABLE", "REQUIRES_REVIEW"})


class FinalReviewError(SetupFoundationError):
    """A final review action cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _digest(*parts: object) -> str:
    return hashlib.sha256(_canonical(parts).encode("utf-8")).hexdigest()[:16]


def empty_final_review_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "reviews": [],
        "active_review_id": None,
        "clinical_approval": False,
        "clinically_verified": False,
        "clinically_safe": None,
        "manufacturable": False,
        "printable": False,
        "claims_clinical_readiness": False,
    }


def apply_final_review_action(
    document: dict[str, Any] | None,
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    action = str(payload.get("action") or "open_review")
    if action not in _ACTIONS:
        raise FinalReviewError("Unknown final review action.")
    holder = document if isinstance(document, dict) else empty_final_review_document(
        str(context.get("case_id") or "")
    )
    previous = _active(holder)
    if action != "open_review" and action != "verify_integrity" and previous is None:
        raise FinalReviewError("Open a final review before recording a doctor action.")
    frozen = _freeze(context)
    started = datetime.now(UTC)
    sections = _sections(context)
    _apply_dependency_overrides(sections, context)
    findings = _findings(sections)
    findings = _with_acknowledgements(findings, previous, payload, action)
    final_state = _final_state(sections)
    if action == "grant_clinical_approval":
        if final_state in _BLOCKING_FOR_CLINICAL:
            raise FinalReviewError(
                "Clinical approval is blocked while required review prerequisites are stale, "
                "unavailable, invalid, or still need review."
            )
        if _actor(payload.get("actor_role")) != "doctor":
            raise FinalReviewError("Clinical approval requires an explicit doctor actor.")
    decision = _decision(previous, action)
    clinical_approval = action == "grant_clinical_approval"
    review = _review(
        holder,
        context,
        sections,
        findings,
        final_state,
        decision,
        previous,
        payload,
        action,
        started,
        clinical_approval=clinical_approval,
    )
    if _freeze(context) != frozen:
        raise FinalReviewError("Final review changed a stored case record.")
    before = copy.deepcopy(holder.get("reviews") or [])
    holder.setdefault("reviews", []).append(review)
    if holder.get("reviews", [])[:-1] != before:
        raise FinalReviewError("Final review edited a previous review snapshot.")
    holder["active_review_id"] = review["review_id"]
    # Clinical approval is never automatic. Only grant_clinical_approval may set it true.
    # Requesting changes clears a prior approval; other actions must not silently wipe it.
    if action == "grant_clinical_approval":
        holder["clinical_approval"] = True
    elif action == "request_changes":
        holder["clinical_approval"] = False
    holder["clinically_verified"] = False
    holder["clinically_safe"] = None
    holder["manufacturable"] = False
    holder["printable"] = False
    holder["claims_clinical_readiness"] = False
    return holder


def _manufacturing(context: dict[str, Any]) -> dict[str, Any]:
    value = context.get("manufacturing")
    return value if isinstance(value, dict) else {}


def _freeze(context: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "artifacts",
        "setups",
        "stagings",
        "occlusion",
        "validation",
        "refinement",
        "manufacturing",
    )
    return {key: copy.deepcopy(context.get(key)) for key in keys}


def _active(document: dict[str, Any]) -> dict[str, Any] | None:
    wanted = document.get("active_review_id")
    rows = document.get("reviews") or []
    found = next((item for item in rows if item.get("review_id") == wanted), None)
    if isinstance(found, dict):
        return found
    return rows[-1] if rows and isinstance(rows[-1], dict) else None


def _decision(previous: dict[str, Any] | None, action: str) -> str | None:
    if action in _DECISIONS:
        return _DECISIONS[action]
    if previous is None:
        return None
    return previous.get("doctor_decision")


def _version_binding(context: dict[str, Any], review_version: int) -> dict[str, Any]:
    setup = _active_arch_row(context.get("setups"), "active_setup_id", "setups", "setup_id")
    staging = _active_arch_row(
        context.get("stagings"), "active_staging_id", "stagings", "staging_id"
    )
    validation = context.get("validation") if isinstance(context.get("validation"), dict) else {}
    report = _row(validation, "active_report_id", "reports", "validation_id")
    manufacturing = _manufacturing(context)
    preparation = _row(manufacturing, "active_preparation_id", "preparations", "preparation_id")
    return {
        "reviewed_version": review_version,
        "setup_version": None if setup is None else setup.get("version"),
        "setup_id": None if setup is None else setup.get("setup_id"),
        "staging_version": None if staging is None else staging.get("version"),
        "staging_id": None if staging is None else staging.get("staging_id"),
        "validation_version": None if report is None else report.get("version"),
        "validation_id": None if report is None else report.get("validation_id"),
        "manufacturing_prep_version": None if preparation is None else preparation.get("version"),
        "manufacturing_prep_id": None if preparation is None else preparation.get("preparation_id"),
    }


def _review(
    document: dict[str, Any],
    context: dict[str, Any],
    sections: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    final_state: str,
    decision: str | None,
    previous: dict[str, Any] | None,
    payload: dict[str, Any],
    action: str,
    started: datetime,
    *,
    clinical_approval: bool = False,
) -> dict[str, Any]:
    version = len(document.get("reviews") or []) + 1
    actions = [] if previous is None else copy.deepcopy(previous.get("actions") or [])
    binding = _version_binding(context, version)
    actions.append(
        _action(payload, action, decision, final_state, clinical_approval=clinical_approval, binding=binding)
    )
    manufacturing = _manufacturing(context)
    package = _row(manufacturing, "active_package_id", "packages", "package_id")
    verification = _row(manufacturing, "active_verification_id", "verifications", "verification_id")
    package_verification = _row(
        manufacturing,
        "active_package_verification_id",
        "package_verifications",
        "package_verification_id",
    )
    return {
        "review_id": _digest(context.get("case_id"), version, final_state, decision, clinical_approval),
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "final_state": final_state,
        "doctor_decision": decision,
        "decision_clears_blockers": False,
        "claims_clinical_readiness": False,
        "clinical_approval": clinical_approval,
        "clinically_verified": False,
        "clinically_safe": None,
        "manufacturable": False,
        "printable": False,
        "summary": _summary(final_state, sections, findings, decision, clinical_approval),
        "sections": sections,
        "findings": findings,
        "version_binding": binding,
        "reopen": {
            "verification_state": None
            if verification is None
            else verification.get("verification_state"),
            "export_hash": None if verification is None else verification.get("export_hash"),
            "reopened_hash": None if verification is None else verification.get("reopened_hash"),
            "package_state": None
            if package_verification is None
            else package_verification.get("verification_state"),
            "package_hash": None if package is None else package.get("package_hash"),
            "changes_exports": False,
        },
        "actions": actions,
        "provenance": {
            "method": "v1_final_review",
            "method_version": "1",
            "author_role": _actor(payload.get("actor_role")),
            "timestamp": _now(),
            "action": action,
            "version_binding": binding,
            "affected_domain": payload.get("affected_domain"),
            "affected_instance": payload.get("affected_instance"),
            "affected_stage_index": payload.get("affected_stage_index"),
            "comment": payload.get("comment"),
        },
        "timings_ms": {"review": (datetime.now(UTC) - started).total_seconds() * 1000},
    }


def _action(
    payload: dict[str, Any],
    action: str,
    decision: str | None,
    final_state: str,
    *,
    clinical_approval: bool = False,
    binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "action_id": _digest(action, payload.get("finding_id"), payload.get("comment"), _now()),
        "kind": action,
        "author_role": _actor(payload.get("actor_role")),
        "timestamp": _now(),
        "finding_id": payload.get("finding_id"),
        "comment": payload.get("comment"),
        "affected_domain": payload.get("affected_domain"),
        "affected_instance": payload.get("affected_instance"),
        "affected_stage_index": payload.get("affected_stage_index"),
        "doctor_decision": decision,
        "final_state": final_state,
        "clinical_approval": clinical_approval,
        "clinically_verified": False,
        "changes_artifacts": False,
        "changes_exports": False,
        "version_binding": binding or {},
    }


def _summary(
    final_state: str,
    sections: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    decision: str | None,
    clinical_approval: bool = False,
) -> str:
    unavailable = sum(item["state"] == "NOT_AVAILABLE" for item in sections)
    review = sum(item["state"] == "REQUIRES_REVIEW" for item in sections)
    stale = sum(item["state"] == "STALE" for item in sections)
    current = sum(item["state"] not in _BLOCKING for item in sections)
    decision_label = decision or "none"
    approval_label = (
        "Clinical approval was granted by an explicit doctor action."
        if clinical_approval
        else "This is not clinical approval, manufacturability, or printability."
    )
    return (
        f"Final state: {final_state}. {current} current, {review} require review, "
        f"{unavailable} unavailable, {stale} stale. {len(findings)} blocking findings. "
        f"Doctor decision: {decision_label}. {approval_label}"
    )


def _final_state(sections: list[dict[str, Any]]) -> str:
    states = {item["state"] for item in sections}
    for state in ("INVALID", "STALE", "NOT_AVAILABLE", "REQUIRES_REVIEW"):
        if state in states:
            return state
    return "READY_FOR_DOCTOR_REVIEW"


def _findings(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for section in sections:
        if section["state"] not in _BLOCKING:
            continue
        rule_id = str(section["domain"])
        if rule_id in seen:
            continue
        seen.add(rule_id)
        rows.append(
            {
                "finding_id": _digest(rule_id),
                "rule_id": rule_id,
                "domain": section["domain"],
                "state": section["state"],
                "title": section["detail"],
                "blocks": True,
                "acknowledgement": None,
                "clinically_approved": False,
            }
        )
    return rows


def _with_acknowledgements(
    findings: list[dict[str, Any]],
    previous: dict[str, Any] | None,
    payload: dict[str, Any],
    action: str,
) -> list[dict[str, Any]]:
    prior = {}
    if previous is not None:
        for item in previous.get("findings") or []:
            if isinstance(item, dict) and item.get("acknowledgement"):
                prior[item.get("finding_id")] = copy.deepcopy(item["acknowledgement"])
    for item in findings:
        item["acknowledgement"] = prior.get(item["finding_id"])
    if action not in _ACK:
        return findings
    wanted = payload.get("finding_id")
    if action == "comment" and not wanted:
        return findings
    target = next((item for item in findings if item["finding_id"] == wanted), None)
    if target is None:
        raise FinalReviewError("That finding is not in the current final review.")
    target["acknowledgement"] = {
        "state": _ACK[action],
        "author_role": _actor(payload.get("actor_role")),
        "timestamp": _now(),
        "comment": payload.get("comment"),
        "changes_computed_state": False,
    }
    target["blocks"] = True
    return findings


def _sections(context: dict[str, Any]) -> list[dict[str, Any]]:
    manufacturing = _manufacturing(context)
    return [
        _case_intake(context),
        _scan_preparation(context),
        _segmentation(context),
        _anatomy(context),
        _setup(context),
        _refinement(context),
        _staging(context),
        _appliances(context),
        _occlusion(context),
        _validation(context),
        _preparation(manufacturing),
        _artifact_export(manufacturing),
        _package(manufacturing),
        _reverification(manufacturing),
    ]


def _section(
    domain: str, state: str, detail: str, *, source_state: str | None = None
) -> dict[str, Any]:
    return {
        "domain": domain,
        "state": state,
        "source_state": source_state or state,
        "truth_state": state,
        "detail": detail,
        "blocks": state in _BLOCKING,
        "clinically_approved": False,
        "clinically_verified": False,
        "manufacturable": False,
        "printable": False,
    }


def _artifacts(context: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in context.get("artifacts") or [] if isinstance(item, dict)]


def _case_intake(context: dict[str, Any]) -> dict[str, Any]:
    artifacts = _artifacts(context)
    foundation = context.get("foundation") if isinstance(context.get("foundation"), dict) else {}
    if not artifacts and not foundation and not context.get("status"):
        return _section("case_intake", "NOT_AVAILABLE", "No case intake record is stored.")
    if not artifacts:
        return _section("case_intake", "NOT_AVAILABLE", "No intake scan is stored.")
    lifecycle = foundation.get("doctor_lifecycle") or context.get("status")
    return _section("case_intake", "OBSERVED", f"Intake scans are stored. Lifecycle: {lifecycle}.")


def _scan_preparation(context: dict[str, Any]) -> dict[str, Any]:
    artifacts = _artifacts(context)
    if not artifacts:
        return _section("scan_preparation", "NOT_AVAILABLE", "No scan is available to prepare.")
    if any(item.get("prepared_sha256") for item in artifacts):
        return _section("scan_preparation", "COMPUTED", "A preparation hash is stored.")
    return _section("scan_preparation", "NOT_AVAILABLE", "Preparation hash is not stored.")


def _reviews(context: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for artifact in _artifacts(context):
        session = artifact.get("segmentation")
        review = session.get("review") if isinstance(session, dict) else None
        if isinstance(review, dict):
            rows.append(review)
    return rows


def _segmentation(context: dict[str, Any]) -> dict[str, Any]:
    reviews = _reviews(context)
    if not reviews:
        return _section(
            "segmentation_review", "NOT_AVAILABLE", "No segmentation review is stored."
        )
    instances = []
    for review in reviews:
        instances.extend(item for item in review.get("instances") or [] if isinstance(item, dict))
    if not instances:
        return _section(
            "segmentation_review", "REQUIRES_REVIEW", "Segmentation review has no instances."
        )
    pending = [item for item in instances if item.get("review_state") != "DOCTOR_ACCEPTED"]
    if pending:
        return _section(
            "segmentation_review",
            "REQUIRES_REVIEW",
            "Segmentation review is not accepted. Acceptance is not clinical verification.",
        )
    return _section(
        "segmentation_review",
        "COMPUTED",
        "Doctor-accepted segmentation review is stored. Tooth identity was not assigned here.",
    )


def _anatomy(context: dict[str, Any]) -> dict[str, Any]:
    anatomy = None
    for review in _reviews(context):
        if isinstance(review.get("anatomy"), dict):
            anatomy = review["anatomy"]
    if anatomy is None:
        return _section("anatomy", "NOT_AVAILABLE", "No tooth-intelligence record is stored.")
    state = str(anatomy.get("validation_state") or "REQUIRES_REVIEW")
    if state not in {"COMPUTED", "REQUIRES_REVIEW", "NOT_AVAILABLE", "INVALID", "STALE"}:
        state = "REQUIRES_REVIEW"
    return _section("anatomy", state, "Tooth intelligence is stored. Roots were not fabricated.")


def _active_arch_row(
    documents: Any, id_key: str, rows_key: str, row_key: str
) -> dict[str, Any] | None:
    if not isinstance(documents, dict):
        return None
    for arch in ("upper", "lower"):
        document = documents.get(arch)
        if not isinstance(document, dict):
            continue
        active = document.get(id_key)
        rows = [item for item in document.get(rows_key) or [] if isinstance(item, dict)]
        found = next((item for item in rows if item.get(row_key) == active), None)
        if found is not None:
            return found
        if rows:
            return rows[-1]
    return None


def _fresh(documents: Any, arch: str = "upper") -> str | None:
    if not isinstance(documents, dict):
        return None
    document = documents.get(arch)
    if isinstance(document, dict):
        return document.get("freshness")
    return None


def _setup(context: dict[str, Any]) -> dict[str, Any]:
    if _fresh(context.get("setups")) == "stale":
        return _section("treatment_setup", "STALE", "The treatment setup is stale.")
    setup = _active_arch_row(context.get("setups"), "active_setup_id", "setups", "setup_id")
    if setup is None:
        return _section("treatment_setup", "NOT_AVAILABLE", "No treatment setup is stored.")
    return _section(
        "treatment_setup",
        "COMPUTED",
        f"Setup {setup.get('setup_id')} version {setup.get('version')} is stored.",
        source_state=str(setup.get("version")),
    )


def _refinement(context: dict[str, Any]) -> dict[str, Any]:
    document = context.get("refinement") if isinstance(context.get("refinement"), dict) else None
    if document is None:
        return _section("movement_refinement", "NOT_AVAILABLE", "No refinement session is stored.")
    marker = str(document.get("review_state") or "OPEN")
    if marker in {"READY_FOR_DOCTOR_REVIEW", "APPROVED_FOR_PRODUCTION_REVIEW"}:
        return _section(
            "movement_refinement",
            "COMPUTED",
            f"Refinement marker is {marker}. This is not clinical verification.",
            source_state=marker,
        )
    return _section(
        "movement_refinement",
        "REQUIRES_REVIEW",
        f"Refinement marker is {marker}. This is not clinical verification.",
        source_state=marker,
    )


def _staging(context: dict[str, Any]) -> dict[str, Any]:
    if _fresh(context.get("stagings")) == "stale":
        return _section("staging", "STALE", "Staging is stale.")
    staging = _active_arch_row(
        context.get("stagings"), "active_staging_id", "stagings", "staging_id"
    )
    if staging is None:
        return _section("staging", "NOT_AVAILABLE", "No staging record is stored.")
    return _section(
        "staging",
        "COMPUTED",
        f"Staging {staging.get('staging_id')} version {staging.get('version')} is stored.",
        source_state=str(staging.get("version")),
    )


def _appliances(context: dict[str, Any]) -> dict[str, Any]:
    staging = _active_arch_row(
        context.get("stagings"), "active_staging_id", "stagings", "staging_id"
    )
    if staging is None:
        return _section(
            "ipr_attachments_auxiliaries", "NOT_AVAILABLE", "No staging record is stored."
        )
    groups = ("ipr_records", "attachment_records", "auxiliary_records")
    rows = [item for key in groups for item in staging.get(key) or [] if isinstance(item, dict)]
    if any(item.get("stale") for item in rows):
        return _section("ipr_attachments_auxiliaries", "STALE", "An appliance record is stale.")
    if not rows:
        return _section(
            "ipr_attachments_auxiliaries",
            "NOT_AVAILABLE",
            "No IPR, attachment, or auxiliary record is stored.",
        )
    return _section(
        "ipr_attachments_auxiliaries",
        "DERIVED_GEOMETRY",
        "Appliance records are stored and are not baked into anatomy.",
    )


def _occlusion(context: dict[str, Any]) -> dict[str, Any]:
    document = context.get("occlusion") if isinstance(context.get("occlusion"), dict) else None
    if document is None:
        return _section("occlusion", "NOT_AVAILABLE", "No occlusion record is stored.")
    if document.get("freshness") == "stale" or document.get("stale") is True:
        return _section("occlusion", "STALE", "Occlusion is stale.")
    registration = document.get("registration")
    registration = registration if isinstance(registration, dict) else {}
    availability = str(
        registration.get("availability") or document.get("freshness") or "NOT_AVAILABLE"
    )
    if availability in {"NOT_AVAILABLE", "unavailable"}:
        return _section("occlusion", "NOT_AVAILABLE", "Bite registration is not available.")
    if availability in {"REQUIRES_REVIEW", "requires_review"}:
        return _section("occlusion", "REQUIRES_REVIEW", "Bite registration requires review.")
    if availability in {"INVALID", "invalid"}:
        return _section("occlusion", "INVALID", "Bite registration is invalid.")
    return _section(
        "occlusion",
        "COMPUTED",
        "Geometric bite data is stored. It is not a clinical occlusal contact.",
    )


def _validation(context: dict[str, Any]) -> dict[str, Any]:
    document = context.get("validation") if isinstance(context.get("validation"), dict) else None
    if document is None:
        return _section("validation", "NOT_AVAILABLE", "No validation report is stored.")
    if document.get("freshness") == "stale":
        return _section("validation", "STALE", "Validation is stale.")
    report = _row(document, "active_report_id", "reports", "validation_id")
    if report is None:
        return _section("validation", "NOT_AVAILABLE", "No validation report is stored.")
    findings = [item for item in report.get("findings") or [] if isinstance(item, dict)]
    if any(item.get("state") == "invalid" for item in findings):
        return _section("validation", "INVALID", "Validation contains an invalid finding.")
    if any(item.get("state") in {"requires_review", "REQUIRES_REVIEW"} for item in findings):
        return _section("validation", "REQUIRES_REVIEW", "Validation contains a review finding.")
    return _section(
        "validation",
        "COMPUTED",
        "A validation report is stored. It is not clinical safety.",
    )


def _preparation(document: dict[str, Any]) -> dict[str, Any]:
    if document.get("freshness") == "stale":
        return _section("manufacturing_preparation", "STALE", "Manufacturing preparation is stale.")
    row = _row(document, "active_preparation_id", "preparations", "preparation_id")
    if row is None:
        return _section(
            "manufacturing_preparation",
            "NOT_AVAILABLE",
            "No manufacturing preparation is stored.",
        )
    readiness = str(row.get("readiness") or "NOT_AVAILABLE")
    mapped = {
        "BLOCKED": "INVALID",
        "NOT_AVAILABLE": "NOT_AVAILABLE",
        "REQUIRES_REVIEW": "REQUIRES_REVIEW",
        "PREREQUISITES_RECORDED": "REQUIRES_REVIEW",
        "READY_FOR_MANUFACTURING_REVIEW": "COMPUTED",
    }.get(readiness, "REQUIRES_REVIEW")
    return _section(
        "manufacturing_preparation",
        mapped,
        f"Preparation readiness is {readiness}. This is not manufacturable.",
        source_state=readiness,
    )


def _artifact_export(document: dict[str, Any]) -> dict[str, Any]:
    artifact = _row(document, "active_artifact_id", "artifacts", "artifact_id")
    export = _row(document, "active_export_id", "exports", "export_id")
    if artifact is None:
        return _section(
            "manufacturing_artifact_export",
            "NOT_AVAILABLE",
            "No manufacturing artifact is stored.",
        )
    if artifact.get("readiness") == "BLOCKED" or not artifact.get("geometry_hash"):
        return _section(
            "manufacturing_artifact_export", "INVALID", "Manufacturing geometry is invalid."
        )
    if export is None or not export.get("exported_sha256"):
        return _section(
            "manufacturing_artifact_export",
            "NOT_AVAILABLE",
            "No manufacturing export is stored.",
        )
    return _section(
        "manufacturing_artifact_export",
        "DERIVED_GEOMETRY",
        "Derived manufacturing geometry and its export hash are stored.",
    )


def _package(document: dict[str, Any]) -> dict[str, Any]:
    if document.get("package_freshness") == "stale":
        return _section("production_package", "STALE", "The production package is stale.")
    package = _row(document, "active_package_id", "packages", "package_id")
    if package is None:
        return _section("production_package", "NOT_AVAILABLE", "No production package is stored.")
    checked = _row(
        document,
        "active_package_verification_id",
        "package_verifications",
        "package_verification_id",
    )
    if checked is None:
        return _section(
            "production_package", "NOT_AVAILABLE", "Package integrity has not been verified."
        )
    if checked.get("verification_state") == "MISMATCH":
        return _section("production_package", "INVALID", "Package integrity does not match.")
    if checked.get("verification_state") == "STALE":
        return _section("production_package", "STALE", "Package verification is stale.")
    if checked.get("verification_state") != "MATCH":
        return _section(
            "production_package", "REQUIRES_REVIEW", "Package integrity is not a match."
        )
    readiness = str(package.get("readiness") or "NOT_AVAILABLE")
    if readiness == "EXPORTABLE":
        return _section(
            "production_package",
            "EXPORTABLE",
            "The package manifest matches. This is not printer compatibility.",
            source_state=readiness,
        )
    if readiness == "BLOCKED":
        return _section(
            "production_package",
            "INVALID",
            "The production package is blocked.",
            source_state=readiness,
        )
    if readiness == "NOT_AVAILABLE":
        return _section(
            "production_package", "NOT_AVAILABLE", "The production package is not available."
        )
    return _section(
        "production_package",
        "REQUIRES_REVIEW",
        f"Package readiness is {readiness}.",
        source_state=readiness,
    )


def _reverification(document: dict[str, Any]) -> dict[str, Any]:
    row = _row(document, "active_verification_id", "verifications", "verification_id")
    if row is None:
        return _section("reverification", "NOT_AVAILABLE", "No export re-verification is stored.")
    state = str(row.get("verification_state") or "NOT_AVAILABLE")
    mapped = {
        "MATCH": "MATCH",
        "MISMATCH": "INVALID",
        "STALE": "STALE",
        "INVALID": "INVALID",
        "NOT_AVAILABLE": "NOT_AVAILABLE",
        "REQUIRES_REVIEW": "REQUIRES_REVIEW",
    }.get(state, "REQUIRES_REVIEW")
    return _section(
        "reverification",
        mapped,
        f"Re-verification is {state}. The stored export was not rewritten.",
        source_state=state,
    )


def _apply_dependency_overrides(sections: list[dict[str, Any]], context: dict[str, Any]) -> None:
    manufacturing = _manufacturing(context)
    package = _row(manufacturing, "active_package_id", "packages", "package_id")
    manifest = {} if package is None else package.get("manifest") or {}
    setup = _active_arch_row(context.get("setups"), "active_setup_id", "setups", "setup_id")
    staging = _active_arch_row(
        context.get("stagings"), "active_staging_id", "stagings", "staging_id"
    )
    by_domain = {item["domain"]: item for item in sections}
    recorded_setup = (manifest.get("setup") or {}).get("setup_version")
    if package is not None and setup is not None and recorded_setup != setup.get("version"):
        by_domain["treatment_setup"] = _section(
            "treatment_setup",
            "STALE",
            "Active setup version does not match the production package.",
        )
    recorded_staging = (manifest.get("staging") or {}).get("staging_version")
    if package is not None and staging is not None and recorded_staging != staging.get("version"):
        by_domain["staging"] = _section(
            "staging",
            "STALE",
            "Active staging version does not match the production package.",
        )
    if manufacturing.get("freshness") == "stale":
        by_domain["manufacturing_preparation"] = _section(
            "manufacturing_preparation",
            "STALE",
            "Manufacturing preparation is stale.",
        )
    sections[:] = [by_domain[item["domain"]] for item in sections]


def _row(
    document: dict[str, Any] | None,
    active_key: str,
    rows_key: str,
    row_key: str,
) -> dict[str, Any] | None:
    if not isinstance(document, dict):
        return None
    rows = [item for item in document.get(rows_key) or [] if isinstance(item, dict)]
    active = document.get(active_key)
    found = next((item for item in rows if item.get(row_key) == active), None)
    if found is not None:
        return found
    return rows[-1] if rows else None
