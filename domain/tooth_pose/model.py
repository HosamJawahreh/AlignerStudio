"""Screen 3 domain value objects: frames, the authoritative ToothPose and plan teeth.

``ToothPose`` (pivot, rotation, translation) is the single source of truth for a
tooth's movement. ``ClinicalDofs`` is a derived view (or the audit record of the
last numeric entry); it never drives geometry on its own.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import numpy as np

from domain.tooth_pose.canonical import (
    CanonicalError,
    QuaternionValue,
    canonical_json,
    tooth_sort_key,
)
from domain.tooth_pose.conventions import CLINICAL_DOF_CONVENTION
from domain.tooth_pose.rigid_pose import Quat, RigidPoseError, Vec3, canonical_quaternion

ARCH_FRAME_METHOD = "arch-frame/1"
TOOTH_FRAME_METHOD = "tooth-frame-l0/1"
TOOTH_POSE_CONVENTION = "tooth-pose/1"
FRAME_TOLERANCE = 1e-9
PIVOT_TOLERANCE_MM = 1e-9

Arch = Literal["upper", "lower"]
FrameLevel = Literal["L0_ARCH_CURVE"]
FrameStatus = Literal["ESTABLISHED", "REQUIRES_REVIEW"]
GateEffect = Literal["refuse", "requires_review", "diagnostic_only"]
MovementRole = Literal["ACTIVE", "PASSIVE", "LOCKED", "EXCLUDED"]
RoleSource = Literal["default", "doctor", "screen2_missing", "frame_requires_review"]

ARCHES: tuple[str, ...] = ("upper", "lower")
FRAME_LEVELS: tuple[str, ...] = ("L0_ARCH_CURVE",)
FRAME_STATUSES: tuple[str, ...] = ("ESTABLISHED", "REQUIRES_REVIEW")
GATE_EFFECTS: tuple[str, ...] = ("refuse", "requires_review", "diagnostic_only")
MOVEMENT_ROLES: tuple[str, ...] = ("ACTIVE", "PASSIVE", "LOCKED", "EXCLUDED")
EDITABLE_ROLES: tuple[str, ...] = ("ACTIVE", "PASSIVE")
ROLE_SOURCES: tuple[str, ...] = ("default", "doctor", "screen2_missing", "frame_requires_review")

IDENTITY_ROTATION: Quat = (1.0, 0.0, 0.0, 0.0)
ZERO_VECTOR: Vec3 = (0.0, 0.0, 0.0)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_QUADRANTS_BY_ARCH = {"upper": (1, 2), "lower": (3, 4)}


class DomainModelError(ValueError):
    """A Screen 3 domain value is malformed or violates a model invariant."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _sha(value: Any, code: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise DomainModelError(code)
    return value


def _tooth_ref(value: Any) -> str:
    try:
        tooth_sort_key(value)
    except CanonicalError as exc:
        raise DomainModelError("invalid_tooth_ref") from exc
    return value


def _number(value: Any, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise DomainModelError(code)
    number = float(value)
    if not math.isfinite(number):
        raise DomainModelError(code)
    return number


def _vec3(value: Any, code: str) -> Vec3:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray):
        raise DomainModelError(code)
    items = list(value)
    if len(items) != 3:
        raise DomainModelError(code)
    x, y, z = (_number(item, code) + 0.0 for item in items)
    return (x, y, z)


def _unit(value: Any, code: str) -> Vec3:
    vector = _vec3(value, code)
    if abs(math.hypot(*vector) - 1.0) > FRAME_TOLERANCE:
        raise DomainModelError(code)
    return vector


def _rotation(value: Any) -> Quat:
    try:
        return canonical_quaternion(value)
    except RigidPoseError as exc:
        raise DomainModelError(exc.code) from exc


def _choice(value: Any, choices: tuple[str, ...], code: str) -> Any:
    if not isinstance(value, str) or value not in choices:
        raise DomainModelError(code)
    return value


def _sign(value: Any, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (1, -1):
        raise DomainModelError(code)
    return value


def _arch_of(tooth_ref: str) -> str:
    return ARCHES[tooth_sort_key(tooth_ref)[0]]


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _evidence(value: Any, code: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DomainModelError(code)
    try:
        canonical_json(value)
        return _json_copy(dict(value))
    except (CanonicalError, TypeError, ValueError) as exc:
        raise DomainModelError(code) from exc


def _check_keys(document: Any, cls: type) -> dict[str, Any]:
    if not isinstance(document, dict) or set(document) != {item.name for item in fields(cls)}:
        raise DomainModelError("document_keys")
    return document


def _close(a: Sequence[float], b: Sequence[float], tolerance: float) -> bool:
    return max(abs(left - right) for left, right in zip(a, b, strict=True)) <= tolerance


@dataclass(frozen=True)
class Gate:
    name: str
    value: float | bool | None
    threshold: float | bool | None
    passed: bool
    effect: GateEffect

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise DomainModelError("gate_name_invalid")
        for label in ("value", "threshold"):
            item = getattr(self, label)
            if item is not None and not isinstance(item, bool):
                object.__setattr__(self, label, _number(item, "gate_value_invalid"))
        if not isinstance(self.passed, bool):
            raise DomainModelError("gate_passed_invalid")
        _choice(self.effect, GATE_EFFECTS, "gate_effect_invalid")

    def to_document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "threshold": self.threshold,
            "passed": self.passed,
            "effect": self.effect,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Gate:
        return cls(**_check_keys(document, cls))


def _gates(value: Any) -> tuple[Gate, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise DomainModelError("gates_invalid")
    gates = tuple(value)
    if not all(isinstance(item, Gate) for item in gates):
        raise DomainModelError("gates_invalid")
    if len({item.name for item in gates}) != len(gates):
        raise DomainModelError("gates_duplicate")
    return gates


@dataclass(frozen=True)
class CubicCurve:
    """Arch curve ``(u(s), v(s))`` along ``(right, anterior)``; coefficients ascend in ``s``."""

    u_coefficients: tuple[float, float, float, float]
    v_coefficients: tuple[float, float, float, float]
    parameter_range: tuple[float, float]
    parameterisation: Literal["chord_length"] = "chord_length"

    def __post_init__(self) -> None:
        for label in ("u_coefficients", "v_coefficients"):
            items = list(getattr(self, label))
            if len(items) != 4:
                raise DomainModelError("curve_coefficients_invalid")
            object.__setattr__(
                self, label, tuple(_number(item, "curve_coefficients_invalid") for item in items)
            )
        bounds = list(self.parameter_range)
        if len(bounds) != 2:
            raise DomainModelError("curve_range_invalid")
        start, end = (_number(item, "curve_range_invalid") for item in bounds)
        if not start < end:
            raise DomainModelError("curve_range_invalid")
        object.__setattr__(self, "parameter_range", (start, end))
        _choice(self.parameterisation, ("chord_length",), "curve_parameterisation_invalid")

    def point(self, s: float) -> tuple[float, float]:
        u0, u1, u2, u3 = self.u_coefficients
        v0, v1, v2, v3 = self.v_coefficients
        return (u0 + s * (u1 + s * (u2 + s * u3)), v0 + s * (v1 + s * (v2 + s * v3)))

    def derivative(self, s: float) -> tuple[float, float]:
        _, u1, u2, u3 = self.u_coefficients
        _, v1, v2, v3 = self.v_coefficients
        return (u1 + s * (2.0 * u2 + s * 3.0 * u3), v1 + s * (2.0 * v2 + s * 3.0 * v3))

    def to_document(self) -> dict[str, Any]:
        return {
            "u_coefficients": list(self.u_coefficients),
            "v_coefficients": list(self.v_coefficients),
            "parameter_range": list(self.parameter_range),
            "parameterisation": self.parameterisation,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> CubicCurve:
        return cls(**_check_keys(document, cls))


@dataclass(frozen=True)
class ArchFrame:
    arch_frame_id: str
    arch: Arch
    occlusal: Vec3
    superior: Vec3
    anterior: Vec3
    right: Vec3
    midline_offset_mm: float
    sequence: tuple[str, ...]
    curve: CubicCurve
    gates: tuple[Gate, ...]
    evidence: Mapping[str, Any]
    method: str = ARCH_FRAME_METHOD

    def __post_init__(self) -> None:
        _sha(self.arch_frame_id, "arch_frame_id_invalid")
        _choice(self.arch, ARCHES, "arch_invalid")
        occlusal = _unit(self.occlusal, "arch_axes_invalid")
        superior = _unit(self.superior, "arch_axes_invalid")
        anterior = _unit(self.anterior, "arch_axes_invalid")
        right = _unit(self.right, "arch_axes_invalid")
        sign = -1.0 if self.arch == "upper" else 1.0
        if not _close(superior, [sign * item for item in occlusal], FRAME_TOLERANCE):
            raise DomainModelError("arch_superior_occlusal_mismatch")
        if abs(float(np.dot(anterior, superior))) > FRAME_TOLERANCE:
            raise DomainModelError("arch_axes_invalid")
        if not _close(right, np.cross(anterior, superior).tolist(), FRAME_TOLERANCE):
            raise DomainModelError("arch_axes_invalid")
        for label, vector in (
            ("occlusal", occlusal),
            ("superior", superior),
            ("anterior", anterior),
            ("right", right),
        ):
            object.__setattr__(self, label, vector)
        object.__setattr__(
            self, "midline_offset_mm", _number(self.midline_offset_mm, "midline_offset_invalid")
        )
        if isinstance(self.sequence, str) or not isinstance(self.sequence, Sequence):
            raise DomainModelError("sequence_invalid")
        sequence = tuple(_tooth_ref(item) for item in self.sequence)
        if not sequence or len(set(sequence)) != len(sequence):
            raise DomainModelError("sequence_invalid")
        if any(_arch_of(item) != self.arch for item in sequence):
            raise DomainModelError("sequence_arch_mismatch")
        object.__setattr__(self, "sequence", sequence)
        if not isinstance(self.curve, CubicCurve):
            raise DomainModelError("curve_invalid")
        object.__setattr__(self, "gates", _gates(self.gates))
        object.__setattr__(self, "evidence", _evidence(self.evidence, "evidence_invalid"))
        _choice(self.method, (ARCH_FRAME_METHOD,), "arch_frame_method_unsupported")

    def to_document(self) -> dict[str, Any]:
        return {
            "arch_frame_id": self.arch_frame_id,
            "arch": self.arch,
            "occlusal": list(self.occlusal),
            "superior": list(self.superior),
            "anterior": list(self.anterior),
            "right": list(self.right),
            "midline_offset_mm": self.midline_offset_mm,
            "sequence": list(self.sequence),
            "curve": self.curve.to_document(),
            "gates": [gate.to_document() for gate in self.gates],
            "evidence": _json_copy(self.evidence),
            "method": self.method,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> ArchFrame:
        values = dict(_check_keys(document, cls))
        values["curve"] = CubicCurve.from_document(values["curve"])
        values["gates"] = tuple(Gate.from_document(item) for item in values["gates"])
        return cls(**values)


@dataclass(frozen=True)
class ToothFrame:
    """Stage-0 tooth frame; ``axes`` are the right-handed columns ``(x, y, z)`` in S."""

    frame_id: str
    tooth_ref: str
    arch_frame_id: str
    level: FrameLevel
    origin_mm: Vec3
    axes: tuple[Vec3, Vec3, Vec3]
    mesial_sign: Literal[1, -1]
    quadrant: int | None
    status: FrameStatus
    gates: tuple[Gate, ...]
    crown_binding_sha256: str
    method: str = TOOTH_FRAME_METHOD

    def __post_init__(self) -> None:
        _sha(self.frame_id, "frame_id_invalid")
        _tooth_ref(self.tooth_ref)
        _sha(self.arch_frame_id, "arch_frame_id_invalid")
        _choice(self.level, FRAME_LEVELS, "frame_level_unsupported")
        object.__setattr__(self, "origin_mm", _vec3(self.origin_mm, "origin_invalid"))
        if isinstance(self.axes, str) or not isinstance(self.axes, Sequence) or len(self.axes) != 3:
            raise DomainModelError("axes_invalid")
        x, y, z = (_vec3(column, "axes_invalid") for column in self.axes)
        matrix = np.column_stack((x, y, z))
        if float(np.max(np.abs(matrix.T @ matrix - np.eye(3)))) > FRAME_TOLERANCE:
            raise DomainModelError("axes_not_orthonormal")
        if abs(float(np.linalg.det(matrix)) - 1.0) > FRAME_TOLERANCE:
            raise DomainModelError("axes_not_right_handed")
        object.__setattr__(self, "axes", (x, y, z))
        _sign(self.mesial_sign, "mesial_sign_invalid")
        if self.quadrant is not None:
            arch = _arch_of(self.tooth_ref)
            if isinstance(self.quadrant, bool) or self.quadrant not in _QUADRANTS_BY_ARCH[arch]:
                raise DomainModelError("quadrant_invalid")
            expected = 1 if self.quadrant in (1, 3) else -1
            if self.mesial_sign != expected:
                raise DomainModelError("tooth_frame_identity_conflict")
        _choice(self.status, FRAME_STATUSES, "frame_status_invalid")
        object.__setattr__(self, "gates", _gates(self.gates))
        _sha(self.crown_binding_sha256, "crown_binding_invalid")
        _choice(self.method, (TOOTH_FRAME_METHOD,), "tooth_frame_method_unsupported")

    @property
    def arch(self) -> str:
        return _arch_of(self.tooth_ref)

    def matrix(self) -> np.ndarray:
        return np.column_stack(self.axes)

    def to_document(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "tooth_ref": self.tooth_ref,
            "arch_frame_id": self.arch_frame_id,
            "level": self.level,
            "origin_mm": list(self.origin_mm),
            "axes": [list(column) for column in self.axes],
            "mesial_sign": self.mesial_sign,
            "quadrant": self.quadrant,
            "status": self.status,
            "gates": [gate.to_document() for gate in self.gates],
            "crown_binding_sha256": self.crown_binding_sha256,
            "method": self.method,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> ToothFrame:
        values = dict(_check_keys(document, cls))
        values["axes"] = tuple(values["axes"]) if isinstance(values["axes"], list) else None
        values["gates"] = tuple(Gate.from_document(item) for item in values["gates"])
        return cls(**values)


@dataclass(frozen=True)
class ToothPose:
    """Authoritative rigid pose relative to Stage 0: ``p' = R(q)(p - c) + c + t``."""

    tooth_ref: str
    crown_binding_sha256: str
    frame_id: str
    pivot_mm: Vec3
    rotation_wxyz: Quat
    translation_mm: Vec3
    convention: str = TOOTH_POSE_CONVENTION

    def __post_init__(self) -> None:
        _tooth_ref(self.tooth_ref)
        _sha(self.crown_binding_sha256, "crown_binding_invalid")
        _sha(self.frame_id, "frame_id_invalid")
        object.__setattr__(self, "pivot_mm", _vec3(self.pivot_mm, "pivot_invalid"))
        object.__setattr__(self, "rotation_wxyz", _rotation(self.rotation_wxyz))
        object.__setattr__(
            self, "translation_mm", _vec3(self.translation_mm, "translation_invalid")
        )
        _choice(self.convention, (TOOTH_POSE_CONVENTION,), "pose_convention_unsupported")

    @classmethod
    def identity(cls, frame: ToothFrame) -> ToothPose:
        return cls(
            tooth_ref=frame.tooth_ref,
            crown_binding_sha256=frame.crown_binding_sha256,
            frame_id=frame.frame_id,
            pivot_mm=frame.origin_mm,
            rotation_wxyz=IDENTITY_ROTATION,
            translation_mm=ZERO_VECTOR,
        )

    def is_identity(self) -> bool:
        return self.rotation_wxyz == IDENTITY_ROTATION and self.translation_mm == ZERO_VECTOR

    def as_rigid(self) -> tuple[Vec3, Quat, Vec3]:
        return self.pivot_mm, self.rotation_wxyz, self.translation_mm

    def to_document(self) -> dict[str, Any]:
        return {
            "tooth_ref": self.tooth_ref,
            "crown_binding_sha256": self.crown_binding_sha256,
            "frame_id": self.frame_id,
            "pivot_mm": list(self.pivot_mm),
            "rotation_wxyz": QuaternionValue(self.rotation_wxyz),
            "translation_mm": list(self.translation_mm),
            "convention": self.convention,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> ToothPose:
        return cls(**_check_keys(document, cls))


@dataclass(frozen=True)
class ClinicalDofs:
    """Deltas relative to Stage 0 in the Stage-0 tooth frame; a view, never authority."""

    mesial_mm: float
    facial_mm: float
    extrusion_mm: float
    tip_deg: float
    torque_deg: float
    rotation_deg: float
    convention_config_id: str
    convention: str = CLINICAL_DOF_CONVENTION

    def __post_init__(self) -> None:
        for label in (
            "mesial_mm",
            "facial_mm",
            "extrusion_mm",
            "tip_deg",
            "torque_deg",
            "rotation_deg",
        ):
            object.__setattr__(self, label, _number(getattr(self, label), "dof_invalid"))
        _sha(self.convention_config_id, "convention_config_id_invalid")
        _choice(self.convention, (CLINICAL_DOF_CONVENTION,), "dof_convention_unsupported")

    @classmethod
    def zero(cls, convention_config_id: str) -> ClinicalDofs:
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, convention_config_id)

    def to_document(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> ClinicalDofs:
        return cls(**_check_keys(document, cls))


@dataclass(frozen=True)
class OutOfRange:
    """The pose is valid but its rotation is outside the ZYX decomposition range."""

    tip_deg: float
    mesial_mm: float
    facial_mm: float
    extrusion_mm: float
    convention_config_id: str
    reason: Literal["outside_decomposition_range"] = "outside_decomposition_range"

    def to_document(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True)
class PlanTooth:
    pose: ToothPose
    role: MovementRole
    role_source: RoleSource
    authored: ClinicalDofs | None = None
    timing_window: tuple[int, int] | None = field(default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.pose, ToothPose):
            raise DomainModelError("pose_invalid")
        _choice(self.role, MOVEMENT_ROLES, "role_invalid")
        _choice(self.role_source, ROLE_SOURCES, "role_source_invalid")
        if self.role_source == "screen2_missing" and self.role != "EXCLUDED":
            raise DomainModelError("role_source_conflict")
        if self.role_source == "frame_requires_review" and self.role != "LOCKED":
            raise DomainModelError("role_source_conflict")
        if self.role != "ACTIVE" and not self.pose.is_identity():
            raise DomainModelError("non_active_tooth_must_be_identity")
        if self.authored is not None and not isinstance(self.authored, ClinicalDofs):
            raise DomainModelError("authored_invalid")
        if self.timing_window is not None:
            window = list(self.timing_window)
            if (
                len(window) != 2
                or any(isinstance(item, bool) or not isinstance(item, int) for item in window)
                or not 1 <= window[0] <= window[1]
            ):
                raise DomainModelError("timing_window_invalid")
            if self.role != "ACTIVE":
                raise DomainModelError("timing_window_requires_active")
            object.__setattr__(self, "timing_window", (window[0], window[1]))

    @property
    def tooth_ref(self) -> str:
        return self.pose.tooth_ref

    @property
    def editable(self) -> bool:
        return self.role in EDITABLE_ROLES

    def to_document(self) -> dict[str, Any]:
        return {
            "pose": self.pose.to_document(),
            "role": self.role,
            "role_source": self.role_source,
            "authored": None if self.authored is None else self.authored.to_document(),
            "timing_window": None if self.timing_window is None else list(self.timing_window),
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> PlanTooth:
        values = dict(_check_keys(document, cls))
        values["pose"] = ToothPose.from_document(values["pose"])
        if values["authored"] is not None:
            values["authored"] = ClinicalDofs.from_document(values["authored"])
        if values["timing_window"] is not None:
            values["timing_window"] = tuple(values["timing_window"])
        return cls(**values)


def check_pose_frame(pose: ToothPose, frame: ToothFrame) -> None:
    """The pose must be bound to this frame, its crown and its pivot."""
    if pose.tooth_ref != frame.tooth_ref or pose.frame_id != frame.frame_id:
        raise DomainModelError("pose_frame_mismatch")
    if pose.crown_binding_sha256 != frame.crown_binding_sha256:
        raise DomainModelError("pose_crown_mismatch")
    if not _close(pose.pivot_mm, frame.origin_mm, PIVOT_TOLERANCE_MM):
        raise DomainModelError("pose_pivot_mismatch")


def check_plan_tooth_frame(plan_tooth: PlanTooth, frame: ToothFrame) -> None:
    """A REQUIRES_REVIEW frame forces the tooth LOCKED (or keeps it EXCLUDED)."""
    check_pose_frame(plan_tooth.pose, frame)
    if frame.status == "REQUIRES_REVIEW" and plan_tooth.role not in ("LOCKED", "EXCLUDED"):
        raise DomainModelError("tooth_frame_requires_review")
