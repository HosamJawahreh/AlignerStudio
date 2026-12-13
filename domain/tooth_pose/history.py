"""Immutable plan versions and their edit, undo, redo and restore semantics (pure).

A ``PlanVersion`` is a full pose set (one ``PlanTooth`` per crown, ``tooth_sort_key``
order). ``version_id`` hashes the parent, operation, payload, pose set and convention
config, never ``created_at``, so the same operation from the same parent always yields
the same id.

Every edit builds exactly one new version from a base version and the frozen Stage-0
frames; only ``ToothPose`` and roles are written, DOFs are inputs or derived views.
Role rules: LOCKED and EXCLUDED teeth never change pose (``tooth_locked`` /
``tooth_excluded``), a ``REQUIRES_REVIEW`` frame keeps its tooth LOCKED, and a PASSIVE
tooth given a non-identity pose becomes ACTIVE. Undo, redo and restore create new
versions and obey the same lock rules; there is no bypass.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from domain.tooth.status import AbsentToothConfirmation, ToothStatusChange
from domain.tooth_pose.canonical import (
    CanonicalError,
    canonical_json,
    sha256_hex,
    tooth_sort_key,
)
from domain.tooth_pose.clinical_dofs import apply_frame_increment, pose_to_dofs, pose_with_dofs
from domain.tooth_pose.conventions import ConventionConfig
from domain.tooth_pose.model import (
    IDENTITY_ROTATION,
    ZERO_VECTOR,
    ClinicalDofs,
    DomainModelError,
    PlanTooth,
    ToothFrame,
    ToothPose,
)
from domain.tooth_pose.rigid_pose import (
    RigidPoseError,
    canonical_quaternion,
    quaternion_angle_deg,
    quaternion_multiply,
)

AuthorKind = Literal["doctor", "engine", "system"]
Operation = Literal[
    "create",
    "numeric_edit",
    "increment_edit",
    "batch_edit",
    "reset",
    "role_change",
    "restore",
    "undo",
    "redo",
    "convention_change",
    "frame_change",
    "tooth_status_change",
    "absent_tooth_confirmation",
    "timing_window_change",
]

AUTHOR_KINDS: tuple[str, ...] = ("doctor", "engine", "system")
OPERATIONS: tuple[str, ...] = (
    "create",
    "numeric_edit",
    "increment_edit",
    "batch_edit",
    "reset",
    "role_change",
    "restore",
    "undo",
    "redo",
    "convention_change",
    "frame_change",
    "tooth_status_change",
    "absent_tooth_confirmation",
    "timing_window_change",
)


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _optional_text(value: Any, code: str) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise DomainModelError(code)


@dataclass(frozen=True)
class Author:
    kind: AuthorKind
    actor_id: str | None = None
    engine: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in AUTHOR_KINDS:
            raise DomainModelError("author_kind_invalid")
        _optional_text(self.actor_id, "author_actor_invalid")
        _optional_text(self.engine, "author_engine_invalid")

    def to_document(self) -> dict[str, Any]:
        return {"kind": self.kind, "actor_id": self.actor_id, "engine": self.engine}

    @classmethod
    def from_document(cls, document: Any) -> Author:
        if not isinstance(document, dict) or set(document) != {"kind", "actor_id", "engine"}:
            raise DomainModelError("document_keys")
        return cls(**document)


SYSTEM_AUTHOR = Author("system")


def pose_set_hash(teeth: Sequence[PlanTooth]) -> str:
    """Hash of every plan tooth (pose, role, role source, authored record, window)."""
    return sha256_hex({"teeth": [tooth.to_document() for tooth in teeth]})


def plan_version_id(
    parent_version_id: str | None,
    operation: str,
    payload: Mapping[str, Any],
    pose_set: str,
    convention_config_id: str,
) -> str:
    return sha256_hex(
        {
            "parent_version_id": parent_version_id,
            "operation": operation,
            "payload": dict(payload),
            "pose_set_hash": pose_set,
            "config_id": convention_config_id,
        }
    )


@dataclass(frozen=True)
class PlanVersion:
    """``version_id`` and ``pose_set_hash`` are recomputed; a stored mismatch is refused."""

    parent_version_id: str | None
    created_at: str
    author: Author
    operation: Operation
    payload: Mapping[str, Any]
    teeth: tuple[PlanTooth, ...]
    convention_config_id: str
    description: str
    version_id: str = ""
    pose_set_hash: str = field(default="")

    def __post_init__(self) -> None:
        if self.operation not in OPERATIONS:
            raise DomainModelError("operation_invalid")
        if (self.operation == "create") != (self.parent_version_id is None):
            raise DomainModelError("parent_version_invalid")
        if self.parent_version_id is not None and not _is_sha(self.parent_version_id):
            raise DomainModelError("parent_version_invalid")
        if not isinstance(self.created_at, str) or not self.created_at:
            raise DomainModelError("created_at_invalid")
        if not isinstance(self.author, Author):
            raise DomainModelError("author_invalid")
        if not isinstance(self.description, str):
            raise DomainModelError("description_invalid")
        if not _is_sha(self.convention_config_id):
            raise DomainModelError("convention_config_id_invalid")
        if not isinstance(self.payload, Mapping):
            raise DomainModelError("payload_invalid")
        try:
            canonical_json(self.payload)
        except (CanonicalError, TypeError, ValueError) as exc:
            raise DomainModelError("payload_invalid") from exc
        if isinstance(self.teeth, str) or not isinstance(self.teeth, Sequence):
            raise DomainModelError("teeth_invalid")
        teeth = tuple(self.teeth)
        if not teeth or not all(isinstance(tooth, PlanTooth) for tooth in teeth):
            raise DomainModelError("teeth_invalid")
        teeth = tuple(sorted(teeth, key=lambda tooth: tooth_sort_key(tooth.tooth_ref)))
        if len({tooth.tooth_ref for tooth in teeth}) != len(teeth):
            raise DomainModelError("teeth_duplicate")
        object.__setattr__(self, "teeth", teeth)
        object.__setattr__(self, "payload", dict(self.payload))
        pose_set = pose_set_hash(teeth)
        if self.pose_set_hash and self.pose_set_hash != pose_set:
            raise DomainModelError("pose_set_hash_mismatch")
        object.__setattr__(self, "pose_set_hash", pose_set)
        expected = plan_version_id(
            self.parent_version_id,
            self.operation,
            self.payload,
            pose_set,
            self.convention_config_id,
        )
        if self.version_id and self.version_id != expected:
            raise DomainModelError("version_id_mismatch")
        object.__setattr__(self, "version_id", expected)

    def tooth(self, tooth_ref: str) -> PlanTooth:
        for item in self.teeth:
            if item.tooth_ref == tooth_ref:
                return item
        raise DomainModelError("tooth_not_in_version")

    def to_document(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "parent_version_id": self.parent_version_id,
            "created_at": self.created_at,
            "author": self.author.to_document(),
            "operation": self.operation,
            "payload": dict(self.payload),
            "teeth": [tooth.to_document() for tooth in self.teeth],
            "pose_set_hash": self.pose_set_hash,
            "convention_config_id": self.convention_config_id,
            "description": self.description,
        }

    @classmethod
    def from_document(cls, document: Any) -> PlanVersion:
        if not isinstance(document, dict) or set(document) != {f.name for f in fields(cls)}:
            raise DomainModelError("document_keys")
        values = dict(document)
        values["author"] = Author.from_document(values["author"])
        values["teeth"] = tuple(PlanTooth.from_document(item) for item in values["teeth"])
        return cls(**values)


def create_version(
    teeth: Sequence[PlanTooth],
    *,
    convention_config_id: str,
    payload: Mapping[str, Any],
    created_at: str,
    description: str = "Stage 0 from the accepted Screen 2 state",
) -> PlanVersion:
    """The root version of a session: every pose is identity."""
    if not all(tooth.pose.is_identity() for tooth in teeth):
        raise DomainModelError("create_requires_identity_poses")
    return PlanVersion(
        parent_version_id=None,
        created_at=created_at,
        author=SYSTEM_AUTHOR,
        operation="create",
        payload=payload,
        teeth=tuple(teeth),
        convention_config_id=convention_config_id,
        description=description,
    )


ASSIGNABLE_ROLES: tuple[str, ...] = ("ACTIVE", "PASSIVE", "LOCKED")
INCREMENT_FRAME = "CURRENT_TOOTH_FRAME"
INCREMENT_SOURCES: tuple[str, ...] = ("gizmo", "nudge")
HISTORY_OPERATIONS: tuple[str, ...] = ("undo", "redo")
_DOF_FIELDS = ("mesial_mm", "facial_mm", "extrusion_mm", "tip_deg", "torque_deg", "rotation_deg")

Teeth = dict[str, PlanTooth]


def _teeth(version: PlanVersion) -> Teeth:
    return {tooth.tooth_ref: tooth for tooth in version.teeth}


def _tooth(teeth: Teeth, tooth_ref: Any) -> PlanTooth:
    if not isinstance(tooth_ref, str) or tooth_ref not in teeth:
        raise DomainModelError("tooth_not_in_version")
    return teeth[tooth_ref]


def _movable_frame(tooth: PlanTooth, frames: Mapping[str, ToothFrame]) -> ToothFrame:
    if tooth.role == "EXCLUDED":
        raise DomainModelError("tooth_excluded")
    if tooth.role == "LOCKED":
        raise DomainModelError("tooth_locked")
    frame = frames.get(tooth.tooth_ref)
    if frame is None:
        raise DomainModelError("tooth_frame_missing")
    if frame.status == "REQUIRES_REVIEW":
        raise DomainModelError("tooth_frame_requires_review")
    return frame


def _moved(tooth: PlanTooth, pose: ToothPose, authored: ClinicalDofs | None) -> PlanTooth:
    """A pose change; a PASSIVE tooth given a non-identity pose becomes ACTIVE (doctor)."""
    role, source = tooth.role, tooth.role_source
    if role == "PASSIVE" and not pose.is_identity():
        role, source = "ACTIVE", "doctor"
    return PlanTooth(pose, role, source, authored, tooth.timing_window)


def _identity(pose: ToothPose) -> ToothPose:
    return dataclasses.replace(pose, rotation_wxyz=IDENTITY_ROTATION, translation_mm=ZERO_VECTOR)


def _dofs(value: Any, config: ConventionConfig) -> ClinicalDofs:
    """A full six-DOF entry in the given convention; partial payloads are refused."""
    if isinstance(value, ClinicalDofs):
        dofs = value
    elif isinstance(value, Mapping):
        if set(value) != set(_DOF_FIELDS):
            raise DomainModelError("dofs_incomplete")
        dofs = ClinicalDofs(
            **{name: value[name] for name in _DOF_FIELDS}, convention_config_id=config.config_id
        )
    else:
        raise DomainModelError("dofs_incomplete")
    if dofs.convention_config_id != config.config_id:
        raise DomainModelError("convention_config_mismatch")
    return dofs


def _vector(value: Any, code: str) -> tuple[float, float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
        raise DomainModelError(code)
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise DomainModelError(code)
        number = float(item)
        if not math.isfinite(number):
            raise DomainModelError(code)
        out.append(number + 0.0)
    return (out[0], out[1], out[2])


def _quaternion(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 4:
        raise DomainModelError("increment_rotation_invalid")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in value):
        raise DomainModelError("increment_rotation_invalid")
    try:
        return canonical_quaternion([float(item) for item in value])
    except RigidPoseError as exc:
        raise DomainModelError("increment_rotation_invalid") from exc


def apply_numeric(
    teeth: Teeth, frames: Mapping[str, ToothFrame], config: ConventionConfig, item: Mapping
) -> dict[str, Any]:
    """Absolute six-DOF entry rebuilt into a pose; returns the canonical request."""
    tooth = _tooth(teeth, item.get("tooth_ref"))
    frame = _movable_frame(tooth, frames)
    dofs = _dofs(item.get("dofs"), config)
    pose = pose_with_dofs(frame, tooth.pose, dofs, config)
    teeth[tooth.tooth_ref] = _moved(tooth, pose, dofs)
    return {
        "kind": "numeric",
        "tooth_ref": tooth.tooth_ref,
        "dofs": {name: getattr(dofs, name) for name in _DOF_FIELDS},
    }


def apply_increment(teeth: Teeth, frames: Mapping[str, ToothFrame], item: Mapping) -> dict:
    """Increment in the CURRENT tooth frame about the current pivot."""
    tooth = _tooth(teeth, item.get("tooth_ref"))
    if item.get("frame", INCREMENT_FRAME) != INCREMENT_FRAME:
        raise DomainModelError("increment_frame_invalid")
    source = item.get("source")
    if source not in INCREMENT_SOURCES:
        raise DomainModelError("increment_source_invalid")
    frame = _movable_frame(tooth, frames)
    rotation = _quaternion(item.get("rotation_wxyz"))
    translation = _vector(item.get("translation_mm"), "increment_translation_invalid")
    pose = apply_frame_increment(frame, tooth.pose, rotation, translation)
    teeth[tooth.tooth_ref] = _moved(tooth, pose, None)
    return {
        "kind": "increment",
        "tooth_ref": tooth.tooth_ref,
        "frame": INCREMENT_FRAME,
        "rotation_wxyz": list(rotation),
        "translation_mm": list(translation),
        "source": source,
    }


def apply_role(teeth: Teeth, frames: Mapping[str, ToothFrame], item: Mapping) -> dict:
    """Role edit; LOCKED/PASSIVE require the Stage-0 pose (reset first), never a bypass."""
    tooth = _tooth(teeth, item.get("tooth_ref"))
    role = item.get("role")
    if role not in ASSIGNABLE_ROLES:
        raise DomainModelError("role_not_assignable")
    if tooth.role == "EXCLUDED":
        raise DomainModelError("tooth_excluded")
    frame = frames.get(tooth.tooth_ref)
    if tooth.role_source == "frame_requires_review" or (
        frame is not None and frame.status == "REQUIRES_REVIEW"
    ):
        raise DomainModelError("tooth_frame_requires_review")
    if role != "ACTIVE" and not tooth.pose.is_identity():
        raise DomainModelError("role_requires_identity_pose")
    window = tooth.timing_window if role == "ACTIVE" else None
    teeth[tooth.tooth_ref] = PlanTooth(tooth.pose, role, "doctor", tooth.authored, window)
    return {"kind": "role", "tooth_ref": tooth.tooth_ref, "role": role}


def apply_reset(teeth: Teeth, frames: Mapping[str, ToothFrame], item: Mapping) -> dict:
    """Return teeth to their Stage-0 (identity) pose; roles are kept."""
    requested = item.get("tooth_refs")
    if requested == "ALL":
        refs = [
            ref
            for ref, tooth in teeth.items()
            if tooth.role in ("ACTIVE", "PASSIVE") and not tooth.pose.is_identity()
        ]
    elif isinstance(requested, Sequence) and not isinstance(requested, str) and requested:
        refs = sorted({str(ref) for ref in requested}, key=tooth_sort_key)
        for ref in refs:
            _movable_frame(_tooth(teeth, ref), frames)
    else:
        raise DomainModelError("reset_teeth_invalid")
    for ref in refs:
        tooth = teeth[ref]
        teeth[ref] = PlanTooth(
            _identity(tooth.pose), tooth.role, tooth.role_source, None, tooth.timing_window
        )
    return {"kind": "reset", "tooth_refs": "ALL" if requested == "ALL" else refs}


def _edit(
    base: PlanVersion,
    operation: str,
    payload: Mapping[str, Any],
    teeth: Teeth,
    *,
    author: Author,
    created_at: str,
    description: str,
) -> PlanVersion:
    def state(tooth: PlanTooth) -> tuple:
        return tooth.pose, tooth.role, tooth.timing_window

    if all(state(teeth[t.tooth_ref]) == state(t) for t in base.teeth):
        raise DomainModelError("edit_no_change")
    return PlanVersion(
        parent_version_id=base.version_id,
        created_at=created_at,
        author=author,
        operation=operation,
        payload=payload,
        teeth=tuple(teeth.values()),
        convention_config_id=base.convention_config_id,
        description=description,
    )


def _require_base_config(base: PlanVersion, config: ConventionConfig) -> None:
    if config.config_id != base.convention_config_id:
        raise DomainModelError("convention_config_mismatch")


def numeric_edit(
    base: PlanVersion,
    frames: Mapping[str, ToothFrame],
    config: ConventionConfig,
    *,
    tooth_ref: str,
    dofs: ClinicalDofs | Mapping[str, float],
    author: Author,
    created_at: str,
    description: str = "Numeric edit",
) -> PlanVersion:
    _require_base_config(base, config)
    teeth = _teeth(base)
    payload = apply_numeric(teeth, frames, config, {"tooth_ref": tooth_ref, "dofs": dofs})
    return _edit(
        base,
        "numeric_edit",
        payload,
        teeth,
        author=author,
        created_at=created_at,
        description=description,
    )


def increment_edit(
    base: PlanVersion,
    frames: Mapping[str, ToothFrame],
    *,
    tooth_ref: str,
    rotation_wxyz: Sequence[float],
    translation_mm: Sequence[float],
    source: str,
    author: Author,
    created_at: str,
    description: str = "Increment edit",
) -> PlanVersion:
    teeth = _teeth(base)
    item = {
        "tooth_ref": tooth_ref,
        "rotation_wxyz": rotation_wxyz,
        "translation_mm": translation_mm,
        "source": source,
    }
    payload = apply_increment(teeth, frames, item)
    return _edit(
        base,
        "increment_edit",
        payload,
        teeth,
        author=author,
        created_at=created_at,
        description=description,
    )


def role_edit(
    base: PlanVersion,
    frames: Mapping[str, ToothFrame],
    *,
    tooth_ref: str,
    role: str,
    author: Author,
    created_at: str,
    description: str = "Role change",
) -> PlanVersion:
    teeth = _teeth(base)
    payload = apply_role(teeth, frames, {"tooth_ref": tooth_ref, "role": role})
    return _edit(
        base,
        "role_change",
        payload,
        teeth,
        author=author,
        created_at=created_at,
        description=description,
    )


def timing_windows_edit(
    base: PlanVersion,
    windows: Sequence[Mapping[str, Any]],
    *,
    author: Author,
    created_at: str,
    description: str = "Per-tooth staging schedule",
) -> PlanVersion:
    """Set or clear per-tooth movement windows as one auditable plan version."""
    teeth = _teeth(base)
    applied: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in windows:
        tooth_ref = item.get("tooth_ref")
        tooth = _tooth(teeth, tooth_ref)
        if tooth_ref in seen:
            raise DomainModelError("timing_window_duplicate_tooth")
        seen.add(tooth_ref)
        if tooth.role != "ACTIVE" or tooth.pose.is_identity():
            raise DomainModelError("timing_window_requires_moving_active_tooth")
        window = item.get("timing_window")
        if window is not None:
            if (
                not isinstance(window, Sequence)
                or isinstance(window, str | bytes)
                or len(window) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in window)
            ):
                raise DomainModelError("timing_window_invalid")
            window = (window[0], window[1])
        updated = PlanTooth(tooth.pose, tooth.role, tooth.role_source, tooth.authored, window)
        teeth[tooth_ref] = updated
        applied.append({"tooth_ref": tooth_ref, "timing_window": None if window is None else list(window)})
    if not applied:
        raise DomainModelError("timing_window_empty")
    return _edit(
        base,
        "timing_window_change",
        {"windows": applied},
        teeth,
        author=author,
        created_at=created_at,
        description=description,
    )


def reset_edit(
    base: PlanVersion,
    frames: Mapping[str, ToothFrame],
    *,
    tooth_refs: Sequence[str] | Literal["ALL"],
    author: Author,
    created_at: str,
    description: str = "Reset to Stage 0",
) -> PlanVersion:
    teeth = _teeth(base)
    payload = apply_reset(teeth, frames, {"tooth_refs": tooth_refs})
    return _edit(
        base, "reset", payload, teeth, author=author, created_at=created_at, description=description
    )


def batch_edit(
    base: PlanVersion,
    frames: Mapping[str, ToothFrame],
    config: ConventionConfig,
    *,
    items: Sequence[Mapping[str, Any]],
    author: Author,
    created_at: str,
    description: str = "Batch edit",
) -> PlanVersion:
    """Several numeric/increment/role/reset items applied in order as ONE version."""
    _require_base_config(base, config)
    if isinstance(items, str | bytes) or not isinstance(items, Sequence) or not items:
        raise DomainModelError("batch_items_invalid")
    teeth = _teeth(base)
    applied = []
    for item in items:
        if not isinstance(item, Mapping):
            raise DomainModelError("batch_items_invalid")
        kind = item.get("kind")
        if kind == "numeric":
            applied.append(apply_numeric(teeth, frames, config, item))
        elif kind == "increment":
            applied.append(apply_increment(teeth, frames, item))
        elif kind == "role":
            applied.append(apply_role(teeth, frames, item))
        elif kind == "reset":
            applied.append(apply_reset(teeth, frames, item))
        else:
            raise DomainModelError("batch_item_kind_invalid")
    return _edit(
        base,
        "batch_edit",
        {"items": applied},
        teeth,
        author=author,
        created_at=created_at,
        description=description,
    )


def _guard_locked(head: PlanVersion, target_teeth: Sequence[PlanTooth]) -> None:
    """No version (edit, undo, redo, restore) moves a tooth LOCKED or EXCLUDED in the head."""
    target = {tooth.tooth_ref: tooth for tooth in target_teeth}
    for tooth in head.teeth:
        other = target.get(tooth.tooth_ref)
        if other is None:
            raise DomainModelError("version_teeth_mismatch")
        if tooth.role in ("LOCKED", "EXCLUDED") and other.pose != tooth.pose:
            raise DomainModelError("tooth_locked" if tooth.role == "LOCKED" else "tooth_excluded")


def _history_version(
    head: PlanVersion,
    target: PlanVersion,
    operation: str,
    *,
    author: Author,
    created_at: str,
    description: str,
) -> PlanVersion:
    _guard_locked(head, target.teeth)
    return PlanVersion(
        parent_version_id=head.version_id,
        created_at=created_at,
        author=author,
        operation=operation,
        payload={"target_version_id": target.version_id},
        teeth=target.teeth,
        convention_config_id=target.convention_config_id,
        description=description,
    )


def restore_version(
    head: PlanVersion,
    target: PlanVersion,
    *,
    author: Author,
    created_at: str,
    description: str = "Restore",
) -> PlanVersion:
    """A new version whose teeth equal ``target``; a doctor edit (clears redo)."""
    if target.teeth == head.teeth and target.convention_config_id == head.convention_config_id:
        raise DomainModelError("edit_no_change")
    return _history_version(
        head, target, "restore", author=author, created_at=created_at, description=description
    )


def undo_version(
    head: PlanVersion,
    undo_log: Sequence[str],
    versions: Mapping[str, PlanVersion],
    *,
    author: Author,
    created_at: str,
) -> PlanVersion:
    """A new version equal to the state before the last doctor edit (top of ``undo_log``)."""
    if not undo_log:
        raise DomainModelError("undo_unavailable")
    return _history_version(
        head,
        versions[undo_log[-1]],
        "undo",
        author=author,
        created_at=created_at,
        description="Undo",
    )


def redo_version(
    head: PlanVersion,
    redo_log: Sequence[str],
    versions: Mapping[str, PlanVersion],
    *,
    author: Author,
    created_at: str,
) -> PlanVersion:
    """Re-apply the state undone last (top of ``redo_log``); only while nothing changed."""
    if not redo_log:
        raise DomainModelError("redo_unavailable")
    return _history_version(
        head,
        versions[redo_log[-1]],
        "redo",
        author=author,
        created_at=created_at,
        description="Redo",
    )


def check_transition(
    head: PlanVersion, version: PlanVersion, versions: Mapping[str, PlanVersion]
) -> None:
    """Server-side checks for any version appended on ``head``, however it was built."""
    _guard_locked(head, version.teeth)
    if version.operation == "tooth_status_change":
        if version.author.kind != "doctor":
            raise DomainModelError("tooth_status_author_invalid")
        if version.teeth != head.teeth:
            raise DomainModelError("tooth_status_pose_changed")
        try:
            ToothStatusChange.from_document(version.payload)
        except ValueError as exc:
            raise DomainModelError("tooth_status_change_invalid") from exc
    if version.operation == "absent_tooth_confirmation":
        if version.author.kind != "doctor":
            raise DomainModelError("absent_tooth_author_invalid")
        if version.teeth != head.teeth:
            raise DomainModelError("absent_tooth_pose_changed")
        try:
            AbsentToothConfirmation.from_document(version.payload)
        except ValueError as exc:
            raise DomainModelError("absent_tooth_confirmation_invalid") from exc
    if version.operation == "convention_change":
        if version.author.kind != "doctor":
            raise DomainModelError("convention_change_author_invalid")
        if version.teeth != head.teeth:
            raise DomainModelError("convention_change_pose_changed")
        if version.convention_config_id == head.convention_config_id:
            raise DomainModelError("convention_change_no_change")
        if version.payload.get("config_id") != version.convention_config_id:
            raise DomainModelError("convention_change_config_invalid")
    if version.operation in ("undo", "redo", "restore"):
        target = versions.get(version.payload.get("target_version_id"))
        if (
            target is None
            or target.teeth != version.teeth
            or target.convention_config_id != version.convention_config_id
        ):
            raise DomainModelError("history_target_mismatch")


def next_logs(
    undo_log: Sequence[str], redo_log: Sequence[str], head_version_id: str, version: PlanVersion
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Undo/redo stacks after appending ``version`` on top of ``head_version_id``."""
    undo, redo = tuple(undo_log), tuple(redo_log)
    if version.operation == "create":
        raise DomainModelError("parent_version_invalid")
    target = version.payload.get("target_version_id")
    if version.operation == "undo":
        if not undo or undo[-1] != target:
            raise DomainModelError("undo_unavailable")
        return undo[:-1], (*redo, head_version_id)
    if version.operation == "redo":
        if not redo or redo[-1] != target:
            raise DomainModelError("redo_unavailable")
        return (*undo, head_version_id), redo[:-1]
    return (*undo, head_version_id), ()


def _conjugate(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w, x, y, z = q
    return (w, -x, -y, -z)


def _dof_view(frame: ToothFrame | None, pose: ToothPose, config: ConventionConfig) -> Any:
    if frame is None:
        return None
    view = pose_to_dofs(frame, pose, config)
    return view.to_document()


def compare_versions(
    a: PlanVersion,
    b: PlanVersion,
    frames: Mapping[str, ToothFrame],
    config: ConventionConfig,
) -> dict[str, Any]:
    """Per-tooth pose delta (authoritative) and DOF delta (derived view) from ``a`` to ``b``."""
    if {t.tooth_ref for t in a.teeth} != {t.tooth_ref for t in b.teeth}:
        raise DomainModelError("version_teeth_mismatch")
    left = _teeth(a)
    rows = []
    for tooth in b.teeth:
        before = left[tooth.tooth_ref]
        rotation = quaternion_multiply(
            tooth.pose.rotation_wxyz, _conjugate(before.pose.rotation_wxyz)
        )
        translation = [
            after - prior
            for after, prior in zip(
                tooth.pose.translation_mm, before.pose.translation_mm, strict=True
            )
        ]
        frame = frames.get(tooth.tooth_ref)
        dofs_a = _dof_view(frame, before.pose, config)
        dofs_b = _dof_view(frame, tooth.pose, config)
        delta = None
        if dofs_a and dofs_b and "reason" not in dofs_a and "reason" not in dofs_b:
            delta = {name: dofs_b[name] - dofs_a[name] for name in _DOF_FIELDS}
        rows.append(
            {
                "tooth_ref": tooth.tooth_ref,
                "role_a": before.role,
                "role_b": tooth.role,
                "changed": before != tooth,
                "rotation_delta_deg": quaternion_angle_deg(rotation),
                "translation_delta_mm": translation,
                "translation_delta_norm_mm": math.sqrt(sum(v * v for v in translation)),
                "dofs_a": dofs_a,
                "dofs_b": dofs_b,
                "dofs_delta": delta,
            }
        )
    return {
        "version_a": a.version_id,
        "version_b": b.version_id,
        "convention_config_id": config.config_id,
        "dofs_are_derived": True,
        "changed_teeth": [row["tooth_ref"] for row in rows if row["changed"]],
        "teeth": rows,
    }
