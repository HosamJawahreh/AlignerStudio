"""Revision-bound, read-only extraction-space context derived from tooth-status history."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from domain.case.provenance import DataProvenance
from domain.tooth.models import is_valid_fdi_number
from domain.tooth.status import ToothStatus

_REVISION_ID = re.compile(r"[0-9a-f]{64}")
_MEASUREMENT_UNAVAILABLE = {
    "state": "UNAVAILABLE",
    "value_mm": None,
    "reason_code": "validated_extraction_space_measurement_unavailable",
}


def _revision_id(value: Any) -> str:
    if not isinstance(value, str) or _REVISION_ID.fullmatch(value) is None:
        raise ValueError("extraction_space_revision_invalid")
    return value


def _item(
    *,
    fdi_number: Any,
    tooth_status: ToothStatus,
    space_state: str,
    provenance: Any,
    author: Any,
    source_revision_id: Any,
    revision_id: str,
    identity_source: str,
    geometry_present: bool,
    doctor_confirmed: bool,
) -> dict[str, Any]:
    if (
        isinstance(fdi_number, bool)
        or not isinstance(fdi_number, int)
        or not is_valid_fdi_number(fdi_number)
    ):
        raise ValueError("extraction_space_fdi_invalid")
    try:
        parsed_provenance = DataProvenance(provenance)
    except (TypeError, ValueError) as exc:
        raise ValueError("extraction_space_provenance_invalid") from exc
    if parsed_provenance is not DataProvenance.CLINICALLY_REVIEWED:
        raise ValueError("extraction_space_provenance_invalid")
    if not isinstance(author, Mapping) or author.get("kind") != "doctor":
        raise ValueError("extraction_space_author_invalid")

    return {
        "fdi_number": fdi_number,
        "tooth_status": tooth_status.value,
        "space_state": space_state,
        "provenance": parsed_provenance.value,
        "doctor_confirmed": doctor_confirmed,
        "author": dict(author),
        "identity_source": identity_source,
        "geometry_present": geometry_present,
        "source_revision_id": _revision_id(source_revision_id),
        "revision_id": revision_id,
        "measurement": dict(_MEASUREMENT_UNAVAILABLE),
    }


def extraction_space_context_document(
    revision_id: str,
    tooth_statuses: Mapping[int, Mapping[str, Any]],
    absent_teeth: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Derive context for one plan revision; never infer or estimate physical space."""
    revision_id = _revision_id(revision_id)
    items: dict[int, dict[str, Any]] = {}

    for fdi_number, record in tooth_statuses.items():
        if record.get("fdi_number") != fdi_number:
            raise ValueError("extraction_space_identity_mismatch")
        try:
            status = ToothStatus(record["status"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("extraction_space_status_invalid") from exc
        if status is ToothStatus.EXISTING:
            continue
        if (
            status is not ToothStatus.PLANNED_EXTRACTION
            or record.get("identity_source") != "accepted_verify_teeth"
            or record.get("geometry_present") is not True
        ):
            raise ValueError("extraction_space_scan_status_invalid")
        items[fdi_number] = _item(
            fdi_number=fdi_number,
            tooth_status=status,
            space_state="PLANNED",
            provenance=record.get("provenance"),
            author=record.get("author"),
            source_revision_id=record.get("revision_id"),
            revision_id=revision_id,
            identity_source="accepted_verify_teeth",
            geometry_present=True,
            doctor_confirmed=True,
        )

    for record in absent_teeth:
        if (
            record.get("status") != ToothStatus.MISSING.value
            or record.get("doctor_confirmed") is not True
            or record.get("identity_source") != "doctor_confirmed_absent"
            or record.get("geometry_present") is not False
        ):
            raise ValueError("extraction_space_absence_invalid")
        fdi_number = record.get("fdi_number")
        if (
            isinstance(fdi_number, bool)
            or not isinstance(fdi_number, int)
            or not is_valid_fdi_number(fdi_number)
        ):
            raise ValueError("extraction_space_fdi_invalid")
        if fdi_number in items:
            raise ValueError("extraction_space_identity_conflict")
        items[fdi_number] = _item(
            fdi_number=fdi_number,
            tooth_status=ToothStatus.MISSING,
            space_state="EXISTING_ABSENT",
            provenance=record.get("provenance"),
            author=record.get("author"),
            source_revision_id=record.get("revision_id"),
            revision_id=revision_id,
            identity_source="doctor_confirmed_absent",
            geometry_present=False,
            doctor_confirmed=True,
        )

    return {
        "revision_id": revision_id,
        "movement_effect": "CONTEXT_ONLY",
        "movement_changes_applied": False,
        "items": [items[fdi] for fdi in sorted(items)],
    }
