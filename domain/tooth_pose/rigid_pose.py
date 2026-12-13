"""Rigid tooth-pose math for Screen 3.

Convention (tooth-pose/1):
- Hamilton quaternions, scalar first ``(w, x, y, z)``, active rotation of points,
  right-handed space.
- Millimetres and degrees at the API boundary, radians internally.
- A pose ``(pivot c, rotation q, translation t)`` maps a Stage-0 point ``p`` to
  ``p' = R(q)(p - c) + c + t``.

The matrix formula, the Shepperd branches, SLERP and LERP reproduce the proven
Stack B setup/staging arithmetic operation for operation. This module has no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

QUATERNION_UNIT_TOLERANCE = 1e-6
HEMISPHERE_EPSILON = 1e-12
NLERP_DOT_THRESHOLD = 0.9995
ROTATION_MATRIX_TOLERANCE = 1e-6


class RigidPoseError(ValueError):
    """A rigid-pose input is malformed, non-finite, or not a rotation."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _unit_components(q: Sequence[float]) -> list[float]:
    try:
        vector = np.asarray(q, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RigidPoseError("quaternion_not_finite") from exc
    if vector.shape != (4,):
        raise RigidPoseError("quaternion_shape")
    if not bool(np.isfinite(vector).all()):
        raise RigidPoseError("quaternion_not_finite")
    length = float(np.linalg.norm(vector))
    if length == 0.0 or abs(length - 1.0) > QUATERNION_UNIT_TOLERANCE:
        raise RigidPoseError("quaternion_not_unit")
    return [float(item) for item in vector]


def _vec3(value: Sequence[float], label: str) -> list[float]:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RigidPoseError(f"{label}_not_finite") from exc
    if vector.shape != (3,):
        raise RigidPoseError(f"{label}_shape")
    if not bool(np.isfinite(vector).all()):
        raise RigidPoseError(f"{label}_not_finite")
    return [float(item) for item in vector]


def _points(vertices: np.ndarray) -> np.ndarray:
    try:
        points = np.asarray(vertices, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RigidPoseError("vertices_not_finite") from exc
    if points.ndim != 2 or points.shape[1] != 3:
        raise RigidPoseError("vertices_shape")
    if not bool(np.isfinite(points).all()):
        raise RigidPoseError("vertices_not_finite")
    return points


def _rotation_matrix(value: np.ndarray, code: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RigidPoseError(code) from exc
    if matrix.shape != (3, 3) or not bool(np.isfinite(matrix).all()):
        raise RigidPoseError(code)
    if float(np.max(np.abs(matrix.T @ matrix - np.eye(3)))) > ROTATION_MATRIX_TOLERANCE:
        raise RigidPoseError(code)
    if float(np.linalg.det(matrix)) <= 0.0:
        raise RigidPoseError(code)
    return matrix


def canonical_quaternion(q: Sequence[float]) -> Quat:
    """Normalise and choose the canonical hemisphere; ``q`` and ``-q`` map to one value.

    Inside the ``|w| <= 1e-12`` band the sign is fixed by the first non-zero of
    ``(x, y, z)``, so ``w`` may end up negative by at most 1e-12 (same rotation).
    """
    components = _unit_components(q)
    length = math.hypot(*components)
    components = [item / length for item in components]
    if components[0] < 0.0:
        components = [-item for item in components]
    if abs(components[0]) <= HEMISPHERE_EPSILON:
        for item in components[1:]:
            if item != 0.0:
                if item < 0.0:
                    components = [-value for value in components]
                break
    w, x, y, z = (item + 0.0 for item in components)
    return (w, x, y, z)


def quaternion_to_matrix(q: Quat) -> np.ndarray:
    w, x, y, z = _unit_components(q)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _shepperd(matrix: np.ndarray) -> tuple[str, list[float]]:
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return "trace", [
            float(0.25 * scale),
            float((matrix[2, 1] - matrix[1, 2]) / scale),
            float((matrix[0, 2] - matrix[2, 0]) / scale),
            float((matrix[1, 0] - matrix[0, 1]) / scale),
        ]
    if matrix[0, 0] >= matrix[1, 1] and matrix[0, 0] >= matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        return "x", [
            float((matrix[2, 1] - matrix[1, 2]) / scale),
            float(0.25 * scale),
            float((matrix[0, 1] + matrix[1, 0]) / scale),
            float((matrix[0, 2] + matrix[2, 0]) / scale),
        ]
    if matrix[1, 1] >= matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        return "y", [
            float((matrix[0, 2] - matrix[2, 0]) / scale),
            float((matrix[0, 1] + matrix[1, 0]) / scale),
            float(0.25 * scale),
            float((matrix[1, 2] + matrix[2, 1]) / scale),
        ]
    scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
    return "z", [
        float((matrix[1, 0] - matrix[0, 1]) / scale),
        float((matrix[0, 2] + matrix[2, 0]) / scale),
        float((matrix[1, 2] + matrix[2, 1]) / scale),
        float(0.25 * scale),
    ]


def matrix_to_quaternion(m: np.ndarray) -> Quat:
    matrix = _rotation_matrix(m, "matrix_not_rotation")
    _, raw = _shepperd(matrix)
    return canonical_quaternion(raw)


def quaternion_multiply(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a ⊗ b`` (apply ``b`` first, then ``a``), canonical."""
    aw, ax, ay, az = _unit_components(a)
    bw, bx, by, bz = _unit_components(b)
    return canonical_quaternion(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )
    )


def quaternion_angle_deg(q: Quat) -> float:
    w = canonical_quaternion(q)[0]
    return math.degrees(2.0 * math.acos(min(1.0, abs(w))))


def apply_pose(vertices: np.ndarray, pivot: Vec3, q: Quat, t: Vec3) -> np.ndarray:
    points = _points(vertices)
    c = _vec3(pivot, "pivot")
    d = _vec3(t, "translation")
    r = quaternion_to_matrix(q)
    dx = points[:, 0] - c[0]
    dy = points[:, 1] - c[1]
    dz = points[:, 2] - c[2]
    out = np.empty_like(points)
    for i in range(3):
        out[:, i] = r[i, 0] * dx + r[i, 1] * dy + r[i, 2] * dz + c[i] + d[i]
    return out


def pose_matrix(pivot: Vec3, q: Quat, t: Vec3) -> np.ndarray:
    c = _vec3(pivot, "pivot")
    d = _vec3(t, "translation")
    r = quaternion_to_matrix(q)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = r
    for i in range(3):
        matrix[i, 3] = c[i] + d[i] - (r[i, 0] * c[0] + r[i, 1] * c[1] + r[i, 2] * c[2])
    return matrix


def compose_increment(q_old: Quat, t_old: Vec3, q_inc: Quat, t_inc: Vec3) -> tuple[Quat, Vec3]:
    """Apply an increment about the current pivot ``c + t_old``.

    ``R_new = R_inc · R_old`` and ``t_new = t_old + t_inc``; the pivot ``c`` is unchanged.
    """
    rotation = quaternion_multiply(q_inc, q_old)
    old = _vec3(t_old, "translation")
    inc = _vec3(t_inc, "translation")
    return rotation, (old[0] + inc[0], old[1] + inc[1], old[2] + inc[2])


def frame_increment_to_world(
    frame_world: np.ndarray, q_inc_local: Quat, t_inc_local: Vec3
) -> tuple[Quat, Vec3]:
    """Express a tooth-frame increment in world axes.

    ``frame_world`` holds the columns ``(x, y, z)`` of the current tooth frame ``R_old · F``.
    """
    basis = _rotation_matrix(frame_world, "frame_not_rotation")
    local = quaternion_to_matrix(q_inc_local)
    translation = basis @ np.asarray(_vec3(t_inc_local, "translation"), dtype=np.float64)
    world = basis @ local @ basis.T
    x, y, z = (float(item) for item in translation)
    return matrix_to_quaternion(world), (x, y, z)


def slerp(q0: Quat, q1: Quat, s: float) -> Quat:
    """Shortest-path SLERP with normalised-lerp above dot 0.9995.

    The result is not re-canonicalised; callers that persist it canonicalise it.
    """
    factor = _factor(s)
    left = np.asarray(_unit_components(q0), dtype=np.float64)
    right = np.asarray(_unit_components(q1), dtype=np.float64)
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right = -right
        dot = -dot
    if dot > NLERP_DOT_THRESHOLD:
        blended = left + factor * (right - left)
        length = float(np.linalg.norm(blended))
        if length == 0.0:
            raise RigidPoseError("slerp_collapsed")
        blended = blended / length
        w, x, y, z = (float(item) for item in blended)
        return (w, x, y, z)
    dot = min(1.0, dot)
    theta = math.acos(dot)
    sine = math.sin(theta)
    if sine == 0.0:
        raise RigidPoseError("slerp_collapsed")
    weight_start = math.sin((1.0 - factor) * theta) / sine
    weight_end = math.sin(factor * theta) / sine
    blended = weight_start * left + weight_end * right
    w, x, y, z = _unit_components([float(item) for item in blended])
    return (w, x, y, z)


def lerp(t0: Vec3, t1: Vec3, s: float) -> Vec3:
    factor = _factor(s)
    left = np.asarray(_vec3(t0, "translation"), dtype=np.float64)
    right = np.asarray(_vec3(t1, "translation"), dtype=np.float64)
    blended = (1.0 - factor) * left + factor * right
    if not bool(np.isfinite(blended).all()):
        raise RigidPoseError("translation_not_finite")
    x, y, z = (float(item) for item in blended)
    return (x, y, z)


def _factor(s: float) -> float:
    factor = float(s)
    if not math.isfinite(factor) or factor < 0.0 or factor > 1.0:
        raise RigidPoseError("interpolation_factor_out_of_range")
    return factor


def pose_equal(
    a: tuple[Vec3, Quat, Vec3],
    b: tuple[Vec3, Quat, Vec3],
    *,
    tol_mm: float = 1e-9,
    tol_quat: float = 1e-12,
) -> bool:
    """Compare two ``(pivot, rotation, translation)`` poses; ``q`` and ``-q`` are equal."""
    pivot_a, rotation_a, translation_a = a
    pivot_b, rotation_b, translation_b = b
    lengths = [
        abs(left - right)
        for left, right in zip(
            _vec3(pivot_a, "pivot") + _vec3(translation_a, "translation"),
            _vec3(pivot_b, "pivot") + _vec3(translation_b, "translation"),
            strict=True,
        )
    ]
    qa = canonical_quaternion(rotation_a)
    qb = canonical_quaternion(rotation_b)
    same = max(abs(left - right) for left, right in zip(qa, qb, strict=True))
    opposite = max(abs(left + right) for left, right in zip(qa, qb, strict=True))
    return max(lengths) <= tol_mm and min(same, opposite) <= tol_quat
