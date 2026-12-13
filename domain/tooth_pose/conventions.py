"""Versioned convention configuration for Screen 3 clinical views and staging.

Every clinical choice here is open (blockers D1-D4). The only accepted status is
``requires_review`` and per-stage limits are never clinical limits; a document that
claims clinical approval is refused rather than loaded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Literal

from domain.tooth_pose.canonical import sha256_hex

CONVENTION_CONFIG_SCHEMA = "convention-config/1"
CLINICAL_DOF_CONVENTION = "clinical-dof/1"
REVIEW_STATUS = "requires_review"

ReviewStatus = Literal["requires_review"]
TimingMode = Literal["SYNCHRONOUS"]

_STATUS_FIELDS = ("rotation_sign_status", "l0_delta_semantics_status", "timing_status")


class ConventionError(ValueError):
    """A convention configuration is invalid or claims an approval that does not exist."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _positive(value: Any, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConventionError(code)
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ConventionError(code)
    return number


@dataclass(frozen=True)
class ConventionConfig:
    """``config_id`` is the SHA-256 of every other field and is always recomputed."""

    config_id: str = ""
    rotation_sign: Literal[1, -1] = 1
    rotation_sign_status: ReviewStatus = REVIEW_STATUS
    l0_delta_semantics_status: ReviewStatus = REVIEW_STATUS
    stage_limit_translation_mm: float = 0.25
    stage_limit_rotation_deg: float = 2.0
    stage_limit_vertex_mm: float | None = None
    stage_limits_clinical_limit: Literal[False] = False
    timing_mode: TimingMode = "SYNCHRONOUS"
    timing_status: ReviewStatus = REVIEW_STATUS
    source: str = "engineering_default_v1"

    def __post_init__(self) -> None:
        sign = self.rotation_sign
        if isinstance(sign, bool) or not isinstance(sign, int) or sign not in (1, -1):
            raise ConventionError("rotation_sign_invalid")
        for name in _STATUS_FIELDS:
            if getattr(self, name) != REVIEW_STATUS:
                raise ConventionError("clinical_approval_not_supported")
        if self.stage_limits_clinical_limit is not False:
            raise ConventionError("clinical_limit_not_supported")
        if self.timing_mode != "SYNCHRONOUS":
            raise ConventionError("timing_mode_invalid")
        if not isinstance(self.source, str) or not self.source:
            raise ConventionError("source_invalid")
        translation = _positive(self.stage_limit_translation_mm, "stage_limit_invalid")
        rotation = _positive(self.stage_limit_rotation_deg, "stage_limit_invalid")
        vertex = (
            None
            if self.stage_limit_vertex_mm is None
            else _positive(self.stage_limit_vertex_mm, "stage_limit_invalid")
        )
        object.__setattr__(self, "stage_limit_translation_mm", translation)
        object.__setattr__(self, "stage_limit_rotation_deg", rotation)
        object.__setattr__(self, "stage_limit_vertex_mm", vertex)
        expected = sha256_hex(self._hashed_fields())
        if self.config_id and self.config_id != expected:
            raise ConventionError("config_id_mismatch")
        object.__setattr__(self, "config_id", expected)

    def _hashed_fields(self) -> dict[str, Any]:
        document = {
            item.name: getattr(self, item.name) for item in fields(self) if item.name != "config_id"
        }
        document["schema"] = CONVENTION_CONFIG_SCHEMA
        document["clinical_dof_convention"] = CLINICAL_DOF_CONVENTION
        return document

    def to_document(self) -> dict[str, Any]:
        return {"config_id": self.config_id, **self._hashed_fields()}

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> ConventionConfig:
        expected = {item.name for item in fields(cls)} | {"schema", "clinical_dof_convention"}
        if not isinstance(document, dict) or set(document) != expected:
            raise ConventionError("document_keys")
        if document["schema"] != CONVENTION_CONFIG_SCHEMA:
            raise ConventionError("schema_unsupported")
        if document["clinical_dof_convention"] != CLINICAL_DOF_CONVENTION:
            raise ConventionError("clinical_dof_convention_unsupported")
        values = {item.name: document[item.name] for item in fields(cls)}
        return cls(**values)


DEFAULT_CONVENTION = ConventionConfig()
