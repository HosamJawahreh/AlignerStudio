"""Revision-bound capability context for safe scan-base editing."""

from __future__ import annotations

import re
from typing import Any

_REVISION_ID = re.compile(r"[0-9a-f]{64}")
_BLOCKER_CODE = "editable_base_geometry_not_available"
_BLOCKER_MESSAGE = (
    "This Treatment Plan revision contains immutable tooth geometry and presentation-only "
    "gingiva context, but no source-bound region map that identifies base separately from "
    "tooth and clinically relevant gingiva. The reconstructed presentation base is not an "
    "editable scan surface. Whole-scan preparation could alter tooth or gingival anatomy, "
    "so base geometry operations are blocked."
)
_OPERATIONS = (
    ("crop", "Base cropping"),
    ("boundary", "Boundary editing"),
    ("height", "Base height"),
    ("offset", "Base offset"),
    ("hollow", "Hollowing"),
    ("refine", "Base refinement or sculpting"),
)


def _require_revision(value: Any, code: str) -> str:
    if not isinstance(value, str) or _REVISION_ID.fullmatch(value) is None:
        raise ValueError(code)
    return value


def scan_base_editing_context(session_id: str, revision_id: str) -> dict[str, Any]:
    """Report unsupported operations without altering or implying derived geometry."""
    session_id = _require_revision(session_id, "scan_base_session_id_invalid")
    revision_id = _require_revision(revision_id, "scan_base_revision_id_invalid")
    return {
        "session_id": session_id,
        "revision_id": revision_id,
        "geometry_state": "UNAVAILABLE",
        "capability_reporting_state": "IMPLEMENTED",
        "base_region_state": "BLOCKED",
        "geometry_operations_state": "NOT_IMPLEMENTED",
        "available_operations": [],
        "preview_available": False,
        "commit_available": False,
        "validation_state": "NOT_RUN",
        "original_scan_modified": False,
        "tooth_geometry_modified": False,
        "configured_parameters": [],
        "generated_geometry": None,
        "blocker_code": _BLOCKER_CODE,
        "blocker_message": _BLOCKER_MESSAGE,
        "operations": [
            {
                "id": operation_id,
                "label": label,
                "state": "BLOCKED",
                "implementation_state": "NOT_IMPLEMENTED",
                "parameter_state": "NOT_CONFIGURABLE",
                "parameters": [],
                "reason_code": _BLOCKER_CODE,
            }
            for operation_id, label in _OPERATIONS
        ],
    }
