"""Revision-bound doctor review state for the Screen 3 treatment session."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from domain.tooth_pose.canonical import sha256_hex

from app.pose_treatment_session import ACTIVE, PoseTreatmentSession

FINDING_KINDS = {
    "collisions": "collision",
    "contacts": "contact",
    "proximity_warnings": "proximity",
}


def automated_findings(validation: Mapping[str, Any], version_id: str) -> list[dict[str, Any]]:
    """Flatten only the completed current revision's automated pair findings."""
    if (
        validation.get("state") != "COMPLETE"
        or validation.get("current") is not True
        or validation.get("version_id") != version_id
        or not isinstance(validation.get("findings_by_stage"), list)
    ):
        return []
    findings: list[dict[str, Any]] = []
    for stage in validation["findings_by_stage"]:
        if not isinstance(stage, Mapping):
            continue
        stage_id = stage.get("stage_id")
        if not isinstance(stage_id, str):
            continue
        for collection, kind in FINDING_KINDS.items():
            pairs = stage.get(collection) or []
            if not isinstance(pairs, list):
                continue
            for pair in pairs:
                if not isinstance(pair, Mapping):
                    continue
                tooth_a, tooth_b = pair.get("tooth_a"), pair.get("tooth_b")
                if not isinstance(tooth_a, str) or not isinstance(tooth_b, str):
                    continue
                first, second = sorted((tooth_a, tooth_b))
                finding_id = sha256_hex(
                    {
                        "version_id": version_id,
                        "stage_id": stage_id,
                        "kind": kind,
                        "tooth_a": first,
                        "tooth_b": second,
                    }
                )
                measurement = pair.get("measured_depth")
                if measurement is None:
                    measurement = pair.get("measured_distance")
                findings.append(
                    {
                        "finding_id": finding_id,
                        "version_id": version_id,
                        "stage_id": stage_id,
                        "stage_index": stage.get("stage_index"),
                        "kind": kind,
                        "tooth_a": first,
                        "tooth_b": second,
                        "measurement_mm": measurement,
                        "source": "automated_validation",
                    }
                )
    return sorted(findings, key=lambda item: item["finding_id"])


def clinical_review_view(
    session: PoseTreatmentSession | None,
    *,
    session_status: str | None,
    validation: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Present review state without mutating treatment or clinical acceptance."""
    if session is None:
        return {
            "state": "BLOCKED",
            "current_version_id": None,
            "current_staging_id": None,
            "automated_findings": [],
            "doctor_reviewed_findings": [],
            "history": [],
            "blockers": ["A treatment plan session is not available."],
            "warnings": [],
            "can_start": False,
            "can_mark_findings_reviewed": False,
            "can_complete": False,
            "clinical_acceptance": False,
        }

    version_id = session.head_version_id
    staging = session.head_staging
    is_current_validation = bool(
        validation
        and validation.get("state") == "COMPLETE"
        and validation.get("current") is True
        and validation.get("session_id") == session.session_id
        and validation.get("version_id") == version_id
        and staging
        and validation.get("staging_id") == staging.get("staging_id")
    )
    findings = automated_findings(validation or {}, version_id) if is_current_validation else []
    blockers: list[str] = []
    if session_status != ACTIVE:
        blockers.append(
            "The accepted scan or tooth review changed. Reopen Verify Teeth and "
            "review the current case."
        )
    if staging is None or staging.get("version_id") != version_id:
        blockers.append("The current treatment revision does not have a matching stage plan.")
    if not is_current_validation:
        validation_state = (validation or {}).get("state", "NONE")
        if validation_state in {"PENDING", "RUNNING"}:
            blockers.append("Automated checks are still running for this revision.")
        elif validation_state == "FAILED":
            blockers.append(
                "Automated checks failed for this revision. Resolve the check failure "
                "before completing review."
            )
        else:
            blockers.append(
                "Run the automated checks for this exact revision before completing review."
            )
    validation_stages = (validation or {}).get("findings_by_stage") or []
    if any(
        isinstance(stage, Mapping) and bool(stage.get("errors"))
        for stage in validation_stages
    ):
        blockers.append(
            "Automated checks could not evaluate every stage pair. "
            "Resolve the incomplete check before completing review."
        )
    if session.teeth_requiring_review:
        blockers.append(
            f"{len(session.teeth_requiring_review)} tooth frame(s) still require review."
        )

    current_reviews = [r for r in session.clinical_reviews if r["version_id"] == version_id]
    completed_current = next(
        (r for r in reversed(current_reviews) if r["state"] == "COMPLETED"), None
    )
    in_progress = next(
        (r for r in reversed(current_reviews) if r["state"] == "IN_PROGRESS"), None
    )
    previous_completed = next(
        (r for r in reversed(session.clinical_reviews) if r["state"] == "COMPLETED"), None
    )
    if session_status != ACTIVE:
        state = "BLOCKED"
    elif completed_current is not None:
        state = "REVIEW_COMPLETED"
    elif previous_completed is not None:
        state = "REVIEW_OUTDATED"
    elif in_progress is not None:
        state = "REVIEW_IN_PROGRESS"
    elif blockers:
        state = "BLOCKED"
    elif findings:
        state = "REVIEW_REQUIRED"
    else:
        state = "NOT_REVIEWED"

    reviewed_ids = set((in_progress or completed_current or {}).get("reviewed_finding_ids") or [])
    finding_by_id = {item["finding_id"]: item for item in findings}
    doctor_reviewed = [
        finding_by_id[item] for item in sorted(reviewed_ids) if item in finding_by_id
    ]
    warnings = [
        {
            **item,
            "explanation": "Automated geometric finding. It is not a clinical conclusion.",
        }
        for item in findings
    ]
    history = [dict(item) for item in session.clinical_reviews]
    return {
        "state": state,
        "current_version_id": version_id,
        "current_staging_id": staging.get("staging_id") if staging else None,
        "automated_findings": findings,
        "doctor_reviewed_findings": doctor_reviewed,
        "history": history,
        "current_review": (
            dict(completed_current or in_progress)
            if completed_current or in_progress
            else None
        ),
        "blockers": blockers,
        "warnings": warnings,
        "can_start": (
            state in {"NOT_REVIEWED", "REVIEW_REQUIRED", "REVIEW_OUTDATED"}
            and not blockers
        ),
        "can_mark_findings_reviewed": state == "REVIEW_IN_PROGRESS" and is_current_validation,
        "can_complete": (
            state == "REVIEW_IN_PROGRESS"
            and is_current_validation
            and not blockers
            and bool((in_progress or {}).get("reviewed_at"))
            and reviewed_ids == set(finding_by_id)
        ),
        "clinical_acceptance": False,
    }
