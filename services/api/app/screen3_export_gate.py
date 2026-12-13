"""Revision gate for Screen 3 export.

The treatment v2 export route is the authority. A download is allowed only when the
head revision's validation job is current and every stage is a pass: no blocking
error, no warning, and no tooth that still requires review. A warning or
REQUIRES_REVIEW does not authorize export. This does not record clinical acceptance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

EXPORT_MESSAGES = {
    "not_checked": "Check this revision before export.",
    "pending": "Check is still running.",
    "running": "Check is still running.",
    "loading": "Check is still running.",
    "failed": "The check failed. Export stays closed.",
    "stale": "This revision is not the checked plan.",
    "mismatch": "This revision is not the checked plan.",
    "blocking_error": "The check found a blocking error.",
    "warning": "The check has a warning. Export stays closed.",
    "requires_review": "A tooth still needs review. Export stays closed.",
    "clinical_review_required": "Complete doctor review of this exact revision before export.",
    "license_authorization_unavailable": (
        "Export is blocked because no export-license authorization service is configured."
    ),
}

_BLOCKING = {"error", "invalid"}
LICENSE_AUTHORIZATION_AVAILABLE = False


def _deny(reason: str) -> dict[str, Any]:
    return {"allowed": False, "reason": reason}


def _stage_reason(stage: Mapping[str, Any]) -> str | None:
    status = str(stage.get("status") or "").lower()
    errors = stage.get("errors") or []
    collisions = stage.get("collisions") or []
    contacts = stage.get("contacts") or []
    proximity = stage.get("proximity_warnings") or []
    if errors or status in _BLOCKING or collisions:
        return "blocking_error"
    if status == "requires_review":
        return "requires_review"
    if status == "warning" or contacts or proximity:
        return "warning"
    if status and status != "pass":
        return "blocking_error"
    return None


def _overall_reason(status: str) -> str | None:
    if not status or status == "pass":
        return None
    if status in _BLOCKING:
        return "blocking_error"
    if status == "requires_review":
        return "requires_review"
    if status == "warning":
        return "warning"
    return "blocking_error"


def export_decision(
    status: Mapping[str, Any],
    *,
    teeth_requiring_review: Sequence[str] = (),
    clinical_review_completed: bool = False,
    license_authorized: bool = False,
) -> dict[str, Any]:
    """Decide export for one validation view of the head revision."""
    state = str(status.get("state") or "NONE").upper()
    current = status.get("current")
    if state == "NONE":
        return _deny("not_checked")
    if state == "PENDING":
        return _deny("pending")
    if state == "RUNNING":
        return _deny("running")
    if state == "FAILED":
        return _deny("failed")
    if state == "STALE" or current is False:
        return _deny("stale")
    if state != "COMPLETE":
        return _deny("not_checked")
    findings = status.get("findings_by_stage")
    if not isinstance(findings, list) or not findings:
        return _deny("loading")
    stage_count = status.get("stage_count")
    if isinstance(stage_count, int) and len(findings) != stage_count:
        return _deny("stale")
    version_id = status.get("version_id")
    head_version_id = status.get("head_version_id")
    if version_id and head_version_id and version_id != head_version_id:
        return _deny("stale")
    staging_id = status.get("staging_id")
    head_staging_id = status.get("head_staging_id")
    if staging_id and head_staging_id and staging_id != head_staging_id:
        return _deny("stale")
    for stage in findings:
        if not isinstance(stage, Mapping):
            return _deny("blocking_error")
        reason = _stage_reason(stage)
        if reason:
            return _deny(reason)
    if teeth_requiring_review:
        return _deny("requires_review")
    result = status.get("result") or {}
    overall = _overall_reason(str(result.get("status") or "").lower())
    if overall:
        return _deny(overall)
    if not clinical_review_completed:
        return _deny("clinical_review_required")
    if not license_authorized:
        return _deny("license_authorization_unavailable")
    return {"allowed": True, "reason": None}
