"""Clinical DOF view of the authoritative ToothPose (convention ``clinical-dof/1``).

All DOFs are deltas relative to Stage 0 in the tooth's Stage-0 frame ``F = [x y z]``
with mesial sign ``m``:

    t       = F · [m·mesial, facial, extrusion]
    R_local = Rz(s_rot·m·rotation) · Ry(m·tip) · Rx(−torque)
    R_world = F · R_local · Fᵀ

``s_rot`` is ``ConventionConfig.rotation_sign`` (open decision D1). The pose stays
authoritative: ``pose_to_dofs`` derives the view on every read.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from domain.tooth_pose.conventions import ConventionConfig
from domain.tooth_pose.model import (
    IDENTITY_ROTATION,
    ClinicalDofs,
    DomainModelError,
    OutOfRange,
    ToothFrame,
    ToothPose,
    check_pose_frame,
)
from domain.tooth_pose.rigid_pose import (
    Quat,
    Vec3,
    compose_increment,
    frame_increment_to_world,
    quaternion_multiply,
    quaternion_to_matrix,
)

TIP_DECOMPOSITION_LIMIT_DEG = 60.0
PRINCIPAL_ANGLE_LIMIT_DEG = 180.0


def _axis_quaternion(axis: int, degrees: float) -> Quat:
    half = math.radians(degrees) / 2.0
    components = [math.cos(half), 0.0, 0.0, 0.0]
    components[axis + 1] = math.sin(half)
    w, x, y, z = components
    return (w, x, y, z)


def _require_editable_frame(frame: ToothFrame) -> None:
    if frame.status == "REQUIRES_REVIEW":
        raise DomainModelError("tooth_frame_requires_review")


def _require_config(dofs: ClinicalDofs, config: ConventionConfig) -> None:
    if dofs.convention_config_id != config.config_id:
        raise DomainModelError("convention_config_mismatch")


def local_rotation(dofs: ClinicalDofs, mesial_sign: int, config: ConventionConfig) -> Quat:
    """``Rz(s_rot·m·rotation) · Ry(m·tip) · Rx(−torque)`` as a canonical quaternion."""
    if abs(dofs.tip_deg) > TIP_DECOMPOSITION_LIMIT_DEG:
        raise DomainModelError("tip_outside_decomposition_range")
    if (
        abs(dofs.torque_deg) >= PRINCIPAL_ANGLE_LIMIT_DEG
        or abs(dofs.rotation_deg) >= PRINCIPAL_ANGLE_LIMIT_DEG
    ):
        raise DomainModelError("angle_outside_principal_range")
    rz = _axis_quaternion(2, config.rotation_sign * mesial_sign * dofs.rotation_deg)
    ry = _axis_quaternion(1, mesial_sign * dofs.tip_deg)
    rx = _axis_quaternion(0, -dofs.torque_deg)
    return quaternion_multiply(rz, quaternion_multiply(ry, rx))


def dofs_to_pose(
    frame: ToothFrame, dofs: ClinicalDofs, config: ConventionConfig
) -> tuple[Quat, Vec3]:
    _require_editable_frame(frame)
    _require_config(dofs, config)
    m = frame.mesial_sign
    local_translation = (m * dofs.mesial_mm, dofs.facial_mm, dofs.extrusion_mm)
    q_local = local_rotation(dofs, m, config)
    rotation, translation = frame_increment_to_world(frame.matrix(), q_local, local_translation)
    if q_local == IDENTITY_ROTATION:
        rotation = IDENTITY_ROTATION
    x, y, z = (item + 0.0 for item in translation)
    return rotation, (x, y, z)


def pose_to_dofs(
    frame: ToothFrame, pose: ToothPose, config: ConventionConfig
) -> ClinicalDofs | OutOfRange:
    check_pose_frame(pose, frame)
    basis = frame.matrix()
    m = frame.mesial_sign
    if pose.rotation_wxyz == IDENTITY_ROTATION:
        local = np.eye(3)
    else:
        local = basis.T @ quaternion_to_matrix(pose.rotation_wxyz) @ basis
    along = basis.T @ np.asarray(pose.translation_mm, dtype=np.float64)
    mesial = float(m * along[0]) + 0.0
    facial = float(along[1]) + 0.0
    extrusion = float(along[2]) + 0.0
    tip = m * -math.degrees(math.asin(max(-1.0, min(1.0, float(local[2, 0])))))
    if abs(tip) > TIP_DECOMPOSITION_LIMIT_DEG:
        return OutOfRange(tip + 0.0, mesial, facial, extrusion, config.config_id)
    torque = -math.degrees(math.atan2(float(local[2, 1]), float(local[2, 2])))
    rotation = config.rotation_sign * m * math.degrees(math.atan2(local[1, 0], local[0, 0]))
    return ClinicalDofs(
        mesial_mm=mesial,
        facial_mm=facial,
        extrusion_mm=extrusion,
        tip_deg=tip + 0.0,
        torque_deg=torque + 0.0,
        rotation_deg=rotation + 0.0,
        convention_config_id=config.config_id,
    )


def pose_with_dofs(
    frame: ToothFrame, pose: ToothPose, dofs: ClinicalDofs, config: ConventionConfig
) -> ToothPose:
    """Numeric edit: rebuild the absolute pose from the full six-DOF entry."""
    check_pose_frame(pose, frame)
    rotation, translation = dofs_to_pose(frame, dofs, config)
    return dataclasses.replace(pose, rotation_wxyz=rotation, translation_mm=translation)


def apply_frame_increment(
    frame: ToothFrame, pose: ToothPose, q_inc_local: Quat, t_inc_local: Vec3
) -> ToothPose:
    """Increment edit expressed in the CURRENT tooth frame ``R_old · F``.

    The rotation acts about the current pivot ``c + t_old``; the result is an absolute pose.
    """
    _require_editable_frame(frame)
    check_pose_frame(pose, frame)
    current = quaternion_to_matrix(pose.rotation_wxyz) @ frame.matrix()
    q_world, t_world = frame_increment_to_world(current, q_inc_local, t_inc_local)
    rotation, translation = compose_increment(
        pose.rotation_wxyz, pose.translation_mm, q_world, t_world
    )
    return dataclasses.replace(pose, rotation_wxyz=rotation, translation_mm=translation)
