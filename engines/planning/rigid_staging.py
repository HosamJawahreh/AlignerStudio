"""Rigid pose-only staging for format-2 Screen 3 plans (``rigid-staging/1``).

For every ACTIVE tooth with target pose ``(q_T, t_T)`` about its fixed Stage-0 pivot:

    n_i = max(ceil(|t_T| / v_t), ceil(angle(q_T) / v_r), ceil(maxdisp_i / v_p) if v_p)
    N   = 1 + max_i n_i                         (N = 1 when nothing moves)
    s(k) = k / (N - 1)                          (SYNCHRONOUS, timing_status requires_review)
    t(s) = s * t_T,  q(s) = slerp(identity, q_T, s)

Each limit is compared as ``limit + 1e-9``. ``s`` is computed from integers at every
stage (never accumulated), Stage 0 is the identity pose object and the last stage copies
the target pose exactly. PASSIVE and LOCKED teeth hold the same identity pose object at
every stage; EXCLUDED teeth are absent. Only poses are produced; vertices are never
interpolated. Limits are engineering defaults (``clinical_limit: false``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from domain.tooth_pose.canonical import sha256_hex
from domain.tooth_pose.conventions import ConventionConfig
from domain.tooth_pose.history import PlanVersion
from domain.tooth_pose.model import (
    IDENTITY_ROTATION,
    DomainModelError,
    PlanTooth,
    ToothFrame,
    ToothPose,
    check_plan_tooth_frame,
)
from domain.tooth_pose.rigid_pose import apply_pose, canonical_quaternion

ALGORITHM = "rigid-staging/1"
LIMIT_EPSILON = 1e-9
TRUTH_LABEL = "PROPOSED"


class StagingError(ValueError):
    """The plan cannot be staged within its limits; never partially staged."""

    def __init__(self, code: str, **extra: Any) -> None:
        super().__init__(code)
        self.code = code
        self.extra = extra


@dataclass(frozen=True)
class Stage:
    stage_id: str
    index: int
    parent_stage_id: str | None
    poses: tuple[ToothPose, ...]
    factors: tuple[float, ...]

    def pose_vectors(self) -> list[list[float]]:
        """``[w, x, y, z, tx, ty, tz]`` per tooth, in the record's tooth order."""
        return [[*pose.rotation_wxyz, *pose.translation_mm] for pose in self.poses]


@dataclass(frozen=True)
class StagingRecord:
    staging_id: str
    session_id: str
    version_id: str
    pose_set_hash: str
    convention_config_id: str
    tooth_order: tuple[str, ...]
    roles: tuple[str, ...]
    excluded: tuple[str, ...]
    required_stages: Mapping[str, int]
    limits: Mapping[str, Any]
    timing: Mapping[str, Any]
    stages: tuple[Stage, ...] = field(repr=False)
    algorithm: str = ALGORITHM

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    @property
    def stage_ids(self) -> tuple[str, ...]:
        return tuple(stage.stage_id for stage in self.stages)

    def stage(self, stage_id: str) -> Stage:
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        raise StagingError("stage_not_found", stage_id=stage_id)

    def summary(self) -> dict[str, Any]:
        """Small derived record kept in the session; poses are regenerated on demand."""
        return {
            "staging_id": self.staging_id,
            "session_id": self.session_id,
            "version_id": self.version_id,
            "pose_set_hash": self.pose_set_hash,
            "convention_config_id": self.convention_config_id,
            "algorithm": self.algorithm,
            "stage_count": self.stage_count,
            "first_stage_id": self.stages[0].stage_id,
            "last_stage_id": self.stages[-1].stage_id,
            "tooth_order": list(self.tooth_order),
            "excluded": list(self.excluded),
            "required_stages": dict(self.required_stages),
            "limits": dict(self.limits),
            "timing": dict(self.timing),
            "truth_label": TRUTH_LABEL,
            "clinically_verified": False,
        }

    def to_document(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "roles": list(self.roles),
            "pivots_mm": [list(pose.pivot_mm) for pose in self.stages[0].poses],
            "stages": [
                {
                    "stage_id": stage.stage_id,
                    "index": stage.index,
                    "parent_stage_id": stage.parent_stage_id,
                    "factors": list(stage.factors),
                    "poses": stage.pose_vectors(),
                }
                for stage in self.stages
            ],
        }


def _required(count: float, limit: float) -> int:
    if count <= 0.0:
        return 0
    return int(math.ceil(count / (limit + LIMIT_EPSILON)))


def rotation_angle_deg(q: Sequence[float]) -> float:
    """Rotation angle of a unit quaternion, stable near 0° and 180°."""
    w, x, y, z = canonical_quaternion(q)
    return math.degrees(2.0 * math.atan2(math.sqrt(x * x + y * y + z * z), abs(w)))


def slerp_from_identity(q_target: Sequence[float], s: float) -> tuple[float, float, float, float]:
    """``slerp(identity, q_T, s)`` in closed form: constant angular speed for every angle.

    ``q_T`` is canonical (``w >= 0``), so this is the shortest path; at exactly 180° both
    paths are equally short and the canonical hemisphere fixes the direction.
    """
    w, x, y, z = canonical_quaternion(q_target)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0.0:
        return IDENTITY_ROTATION
    half = math.atan2(norm, w)
    sine = math.sin(s * half) / norm
    return canonical_quaternion((math.cos(s * half), x * sine, y * sine, z * sine))


def _max_displacement(vertices: Any, pose: ToothPose) -> float:
    points = np.asarray(vertices, dtype=np.float64)
    moved = apply_pose(points, pose.pivot_mm, pose.rotation_wxyz, pose.translation_mm)
    return float(np.linalg.norm(moved - points, axis=1).max())


def required_stage_count(
    tooth: PlanTooth, config: ConventionConfig, vertices: Any | None = None
) -> int:
    """Moving stages needed by one tooth under the version's per-stage limits."""
    if tooth.role != "ACTIVE" or tooth.pose.is_identity():
        return 0
    translation = math.sqrt(sum(v * v for v in tooth.pose.translation_mm))
    counts = [
        _required(translation, config.stage_limit_translation_mm),
        _required(rotation_angle_deg(tooth.pose.rotation_wxyz), config.stage_limit_rotation_deg),
    ]
    if config.stage_limit_vertex_mm is not None:
        if vertices is None:
            raise StagingError("crowns_required_for_vertex_limit", tooth_ref=tooth.tooth_ref)
        counts.append(
            _required(_max_displacement(vertices, tooth.pose), config.stage_limit_vertex_mm)
        )
    return max(counts)


def _factor(k: int, last: int, window: tuple[int, int] | None) -> float:
    if k == 0:
        return 0.0
    if window is None:
        return k / last
    start, end = window
    return min(1.0, max(0.0, (k - start + 1) / (end - start + 1)))


def _stage_pose(identity: ToothPose, target: ToothPose, s: float) -> ToothPose:
    if s == 0.0:
        return identity
    if s == 1.0:
        return target
    t = target.translation_mm
    return ToothPose(
        tooth_ref=target.tooth_ref,
        crown_binding_sha256=target.crown_binding_sha256,
        frame_id=target.frame_id,
        pivot_mm=target.pivot_mm,
        rotation_wxyz=slerp_from_identity(target.rotation_wxyz, s),
        translation_mm=(s * t[0] + 0.0, s * t[1] + 0.0, s * t[2] + 0.0),
    )


def staging_id_for(
    session_id: str, version: PlanVersion, windows: Mapping[str, list[int]], config_id: str
) -> str:
    return sha256_hex(
        {
            "session_id": session_id,
            "version_id": version.version_id,
            "pose_set_hash": version.pose_set_hash,
            "config_id": config_id,
            "timing": "SYNCHRONOUS",
            "windows": dict(windows),
            "algorithm": ALGORITHM,
        }
    )


def generate_rigid_staging(
    version: PlanVersion,
    frames: Mapping[str, ToothFrame],
    crowns: Mapping[str, Any] | None,
    config: ConventionConfig,
    *,
    session_id: str,
    stage_cap: int | None = None,
) -> StagingRecord:
    """Pose-only stages for ``version``; ``crowns`` (tooth_ref -> vertices) only for ``v_p``."""
    if config.config_id != version.convention_config_id:
        raise StagingError("convention_config_mismatch")
    staged: list[PlanTooth] = []
    excluded: list[str] = []
    for tooth in version.teeth:
        if tooth.role == "EXCLUDED":
            excluded.append(tooth.tooth_ref)
            continue
        frame = frames.get(tooth.tooth_ref)
        if frame is None:
            raise StagingError("tooth_frame_missing", tooth_ref=tooth.tooth_ref)
        try:
            check_plan_tooth_frame(tooth, frame)
        except DomainModelError as exc:
            raise StagingError(exc.code, tooth_ref=tooth.tooth_ref) from exc
        staged.append(tooth)

    required: dict[str, int] = {}
    windows: dict[str, list[int]] = {}
    for tooth in staged:
        vertices = None
        if config.stage_limit_vertex_mm is not None and crowns is not None:
            vertices = crowns.get(tooth.tooth_ref)
        required[tooth.tooth_ref] = required_stage_count(tooth, config, vertices)
        if tooth.role == "ACTIVE" and tooth.timing_window is not None:
            start, end = tooth.timing_window
            if end - start + 1 < required[tooth.tooth_ref]:
                raise StagingError(
                    "timing_window_too_short",
                    tooth_ref=tooth.tooth_ref,
                    required=required[tooth.tooth_ref],
                )
            windows[tooth.tooth_ref] = [start, end]
    moving = max(required.values(), default=0)
    if windows:
        moving = max(moving, *(end for _, end in windows.values()))
    count = 1 + moving
    if stage_cap is not None and count > stage_cap:
        raise StagingError("stage_cap_exceeded", stage_count=count, stage_cap=stage_cap)

    staging_id = staging_id_for(session_id, version, windows, config.config_id)
    identities = [
        tooth.pose
        if tooth.pose.is_identity()
        else ToothPose(
            tooth_ref=tooth.tooth_ref,
            crown_binding_sha256=tooth.pose.crown_binding_sha256,
            frame_id=tooth.pose.frame_id,
            pivot_mm=tooth.pose.pivot_mm,
            rotation_wxyz=IDENTITY_ROTATION,
            translation_mm=(0.0, 0.0, 0.0),
        )
        for tooth in staged
    ]
    moves = [required[tooth.tooth_ref] > 0 for tooth in staged]
    stages: list[Stage] = []
    for k in range(count):
        poses: list[ToothPose] = []
        factors: list[float] = []
        for tooth, identity, move in zip(staged, identities, moves, strict=True):
            if not move:
                poses.append(identity)
                factors.append(0.0)
                continue
            s = 1.0 if k == count - 1 else _factor(k, count - 1, tooth.timing_window)
            poses.append(_stage_pose(identity, tooth.pose, s))
            factors.append(s)
        stage_id = f"{staging_id}:{k:04d}"
        stages.append(
            Stage(
                stage_id=stage_id,
                index=k,
                parent_stage_id=stages[-1].stage_id if stages else None,
                poses=tuple(poses),
                factors=tuple(factors),
            )
        )
    return StagingRecord(
        staging_id=staging_id,
        session_id=session_id,
        version_id=version.version_id,
        pose_set_hash=version.pose_set_hash,
        convention_config_id=config.config_id,
        tooth_order=tuple(tooth.tooth_ref for tooth in staged),
        roles=tuple(tooth.role for tooth in staged),
        excluded=tuple(excluded),
        required_stages=required,
        limits={
            "translation_mm": config.stage_limit_translation_mm,
            "rotation_deg": config.stage_limit_rotation_deg,
            "vertex_mm": config.stage_limit_vertex_mm,
            "comparison_epsilon": LIMIT_EPSILON,
            "stage_cap": stage_cap,
            "clinical_limit": False,
            "label": "ENGINEERING",
        },
        timing={
            "mode": "PER_TOOTH_WINDOWS" if windows else config.timing_mode,
            "status": config.timing_status,
            "windows": windows,
        },
        stages=tuple(stages),
    )
