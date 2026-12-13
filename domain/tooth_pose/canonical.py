"""Canonical JSON, content hashes and deterministic tooth order for Screen 3.

Every float is rounded to ``MM_DECIMALS`` (1e-9 mm) unless it sits inside a
``QuaternionValue``, whose components are rounded to ``QUATERNION_DECIMALS`` (1e-12).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

MM_DECIMALS = 9
QUATERNION_DECIMALS = 12
CROWN_BINDING_DOMAIN = b"aligner-crown/1\x00"

_ARCH_RANK = {"upper": 0, "lower": 1}
_TOOTH_REF = re.compile(r"(upper|lower):instance:(0|[1-9][0-9]*)")


class CanonicalError(ValueError):
    """A value cannot be serialised, hashed or ordered canonically."""


class QuaternionValue(tuple):
    """Four quaternion components, serialised at ``QUATERNION_DECIMALS``."""

    __slots__ = ()

    def __new__(cls, components: Sequence[float]) -> QuaternionValue:
        values = tuple(float(item) for item in components)
        if len(values) != 4:
            raise CanonicalError("quaternion_shape")
        return super().__new__(cls, values)


def _number(value: float, decimals: int) -> float:
    if not math.isfinite(value):
        raise CanonicalError("non_finite_number")
    return round(value, decimals) + 0.0


def _normalise(value: Any) -> Any:
    if isinstance(value, QuaternionValue):
        return [_number(item, QUATERNION_DECIMALS) for item in value]
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return _number(float(value), MM_DECIMALS)
    if isinstance(value, Mapping):
        normalised: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalError("non_string_key")
            normalised[key] = _normalise(item)
        return normalised
    if isinstance(value, np.ndarray):
        return [_normalise(item) for item in value.tolist()]
    if isinstance(value, list | tuple):
        return [_normalise(item) for item in value]
    raise CanonicalError(f"unsupported_type:{type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        _normalise(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def tooth_sort_key(tooth_ref: str) -> tuple[int, int]:
    """``(arch rank, k)`` for ``"<arch>:instance:<k>"``; upper sorts before lower."""
    match = _TOOTH_REF.fullmatch(tooth_ref) if isinstance(tooth_ref, str) else None
    if match is None:
        raise CanonicalError("invalid_tooth_ref")
    return _ARCH_RANK[match.group(1)], int(match.group(2))


def crown_binding_sha256(tooth_ref: str, vertices: Any, faces: Any) -> str:
    """SHA-256 of the domain tag, tooth ref, float32 LE vertices and uint32 LE faces.

    Vertices must be exactly representable in float32 so the cast cannot merge crowns.
    """
    tooth_sort_key(tooth_ref)
    try:
        points = np.asarray(vertices, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CanonicalError("crown_vertices_invalid") from exc
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise CanonicalError("crown_vertices_shape")
    if not bool(np.isfinite(points).all()):
        raise CanonicalError("crown_vertices_not_finite")
    single = points.astype("<f4")
    if not np.array_equal(single.astype(np.float64), points):
        raise CanonicalError("crown_vertices_not_float32_exact")
    triangles = np.asarray(faces)
    if triangles.dtype.kind not in "iu":
        raise CanonicalError("crown_faces_not_integer")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] == 0:
        raise CanonicalError("crown_faces_shape")
    if int(triangles.min()) < 0 or int(triangles.max()) >= points.shape[0]:
        raise CanonicalError("crown_faces_out_of_range")
    digest = hashlib.sha256()
    digest.update(CROWN_BINDING_DOMAIN)
    digest.update(tooth_ref.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(np.ascontiguousarray(single).tobytes())
    digest.update(np.ascontiguousarray(triangles.astype("<u4")).tobytes())
    return digest.hexdigest()
