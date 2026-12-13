"""Doctor-authored tooth status, independent of immutable scan geometry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from domain.case.provenance import DataProvenance
from domain.tooth.models import is_valid_fdi_number


class ToothStatus(StrEnum):
    EXISTING = "EXISTING"
    MISSING = "MISSING"
    PLANNED_EXTRACTION = "PLANNED_EXTRACTION"


@dataclass(frozen=True)
class ToothStatusChange:
    fdi_number: int
    from_status: ToothStatus
    to_status: ToothStatus
    provenance: DataProvenance

    def __post_init__(self) -> None:
        if (
            isinstance(self.fdi_number, bool)
            or not isinstance(self.fdi_number, int)
            or not is_valid_fdi_number(self.fdi_number)
        ):
            raise ValueError("fdi_number_invalid")
        if not isinstance(self.from_status, ToothStatus) or not isinstance(
            self.to_status, ToothStatus
        ):
            raise ValueError("tooth_status_invalid")
        allowed = {ToothStatus.EXISTING, ToothStatus.PLANNED_EXTRACTION}
        if self.from_status not in allowed or self.to_status not in allowed:
            raise ValueError("tooth_status_requires_accepted_identity")
        if self.from_status is self.to_status:
            raise ValueError("tooth_status_unchanged")
        if self.provenance is not DataProvenance.CLINICALLY_REVIEWED:
            raise ValueError("tooth_status_provenance_invalid")

    def to_document(self) -> dict[str, Any]:
        return {
            "fdi_number": self.fdi_number,
            "from_status": self.from_status.value,
            "to_status": self.to_status.value,
            "provenance": self.provenance.value,
        }

    @classmethod
    def from_document(cls, document: Any) -> ToothStatusChange:
        expected = {"fdi_number", "from_status", "to_status", "provenance"}
        if not isinstance(document, Mapping) or set(document) != expected:
            raise ValueError("tooth_status_change_invalid")
        try:
            return cls(
                fdi_number=document["fdi_number"],
                from_status=ToothStatus(document["from_status"]),
                to_status=ToothStatus(document["to_status"]),
                provenance=DataProvenance(document["provenance"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("tooth_status_change_invalid") from exc


@dataclass(frozen=True)
class AbsentToothConfirmation:
    fdi_number: int
    provenance: DataProvenance
    doctor_confirmed: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.fdi_number, bool)
            or not isinstance(self.fdi_number, int)
            or not is_valid_fdi_number(self.fdi_number)
        ):
            raise ValueError("fdi_number_invalid")
        if self.provenance is not DataProvenance.CLINICALLY_REVIEWED:
            raise ValueError("absent_tooth_provenance_invalid")
        if self.doctor_confirmed is not True:
            raise ValueError("absent_tooth_confirmation_required")

    def to_document(self) -> dict[str, Any]:
        return {
            "fdi_number": self.fdi_number,
            "provenance": self.provenance.value,
            "doctor_confirmed": self.doctor_confirmed,
        }

    @classmethod
    def from_document(cls, document: Any) -> AbsentToothConfirmation:
        expected = {"fdi_number", "provenance", "doctor_confirmed"}
        if not isinstance(document, Mapping) or set(document) != expected:
            raise ValueError("absent_tooth_confirmation_invalid")
        try:
            return cls(
                fdi_number=document["fdi_number"],
                provenance=DataProvenance(document["provenance"]),
                doctor_confirmed=document["doctor_confirmed"],
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("absent_tooth_confirmation_invalid") from exc


def require_accepted_fdi_identity(fdi_number: int, accepted_fdi: Iterable[int | None]) -> None:
    """Refuse invalid or unaccepted identities; segmentation uncertainty is never evidence."""
    if (
        isinstance(fdi_number, bool)
        or not isinstance(fdi_number, int)
        or not is_valid_fdi_number(fdi_number)
    ):
        raise ValueError("fdi_number_invalid")
    if fdi_number not in set(accepted_fdi):
        raise ValueError("fdi_identity_not_accepted")
