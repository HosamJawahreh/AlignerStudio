"""FV-05 virtual setup foundation.

SOURCE vertex locks stay immutable. TARGET stores the editable geometric pose.
Clinical axes are not invented here. This module does not run validation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from domain.treatment_plan.setup import ToothMovement, TreatmentPlanProposal


@dataclass(frozen=True)
class SourceToothLock:
    tooth_key: str
    vertex_sha256: str
    clinical_axes: bool = False

    def __post_init__(self) -> None:
        if self.clinical_axes:
            raise ValueError("SOURCE does not invent a clinical axis")
        if not self.tooth_key.strip() or not self.vertex_sha256:
            raise ValueError("surface_geometry_absent")


@dataclass(frozen=True)
class TargetToothPose:
    """Editable 6DOF target. Names are geometric, not a clinical frame."""

    tooth_key: str
    translation_x: float
    translation_y: float
    translation_z: float
    rotation: float
    tip: float
    torque: float
    angulation: float
    intrusion: float
    extrusion: float
    locked: bool
    excluded: bool
    clinical_axes: bool = False

    def __post_init__(self) -> None:
        if self.clinical_axes:
            raise ValueError("TARGET does not invent a clinical axis")


def source_locks(proposal: TreatmentPlanProposal) -> tuple[SourceToothLock, ...]:
    setup = proposal.setup
    if setup is None or not setup.source_states:
        raise ValueError("surface_geometry_absent")
    locks: list[SourceToothLock] = []
    for state in setup.source_states:
        if not state.source_vertices:
            raise ValueError("surface_geometry_absent")
        key = state.tooth_ref or (str(state.tooth_number) if state.tooth_number is not None else "")
        if not key:
            raise ValueError("surface_geometry_absent")
        digest = hashlib.sha256(
            json.dumps(state.source_vertices, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        locks.append(SourceToothLock(tooth_key=key, vertex_sha256=digest, clinical_axes=False))
    return tuple(locks)


def target_pose(movement: ToothMovement, tooth_key: str) -> TargetToothPose:
    return TargetToothPose(
        tooth_key=tooth_key,
        translation_x=movement.translation_x,
        translation_y=movement.translation_y,
        translation_z=movement.translation_z,
        rotation=movement.rotation,
        tip=movement.tip,
        torque=movement.torque,
        angulation=movement.angulation,
        intrusion=movement.intrusion,
        extrusion=movement.extrusion,
        locked=movement.locked,
        excluded=movement.excluded,
        clinical_axes=False,
    )


def target_poses(proposal: TreatmentPlanProposal) -> tuple[TargetToothPose, ...]:
    setup = proposal.setup
    if setup is None:
        raise ValueError("surface_geometry_absent")
    poses: list[TargetToothPose] = []
    for state in setup.target_states:
        key = state.tooth_ref or (str(state.tooth_number) if state.tooth_number is not None else "")
        if not key:
            raise ValueError("surface_geometry_absent")
        poses.append(target_pose(state.movement, key))
    return tuple(poses)


def source_unchanged(before: TreatmentPlanProposal, after: TreatmentPlanProposal) -> bool:
    return source_locks(before) == source_locks(after)
