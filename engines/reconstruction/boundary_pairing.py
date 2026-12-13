"""
Boundary pairing helpers for tooth ↔ observed-gingiva stitching (UX-2R).

Pairing itself is executed in the geometry3Sharp worker; this module encodes
fail-closed correspondence rules for tests and Python-side validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoopCandidate:
    loop_id: int
    vertices: np.ndarray  # (N,3)
    mean_distance: float
    centroid_distance: float
    orientation: float


@dataclass(frozen=True)
class PairDecision:
    ok: bool
    reason: str
    gingiva_loop_id: int | None
    mean_distance: float | None
    ambiguity: float | None


def loop_centroid(vertices: np.ndarray) -> np.ndarray:
    arr = np.asarray(vertices, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(3, dtype=np.float64)
    return arr.mean(axis=0)


def loop_normal(vertices: np.ndarray) -> np.ndarray:
    arr = np.asarray(vertices, dtype=np.float64)
    c = loop_centroid(arr)
    normal = np.zeros(3, dtype=np.float64)
    for index in range(len(arr)):
        a = arr[index] - c
        b = arr[(index + 1) % len(arr)] - c
        normal += np.cross(a, b)
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return normal / length


def mean_nearest_loop_distance(loop_a: np.ndarray, loop_b: np.ndarray) -> float:
    a = np.asarray(loop_a, dtype=np.float64)
    b = np.asarray(loop_b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    # For each a, distance to nearest b.
    dists = []
    for point in a:
        dists.append(float(np.linalg.norm(b - point, axis=1).min()))
    return float(np.mean(dists))


def score_gingiva_loop(
    *,
    tooth_loop: np.ndarray,
    gingiva_loop: np.ndarray,
    loop_id: int,
    max_pair_distance: float = 2.5,
) -> LoopCandidate | None:
    tooth = np.asarray(tooth_loop, dtype=np.float64)
    gingiva = np.asarray(gingiva_loop, dtype=np.float64)
    if len(tooth) < 6 or len(gingiva) < 6:
        return None
    if len(gingiva) > len(tooth) * 8:
        return None
    centroid_distance = float(np.linalg.norm(loop_centroid(tooth) - loop_centroid(gingiva)))
    if centroid_distance > max_pair_distance * 3.0:
        return None
    mean_distance = mean_nearest_loop_distance(tooth, gingiva)
    if mean_distance > max_pair_distance:
        return None
    orientation = abs(float(np.dot(loop_normal(tooth), loop_normal(gingiva))))
    if orientation < 0.15:
        return None
    return LoopCandidate(
        loop_id=loop_id,
        vertices=gingiva,
        mean_distance=mean_distance,
        centroid_distance=centroid_distance,
        orientation=orientation,
    )


def select_gingiva_pair(
    *,
    tooth_loop: np.ndarray,
    gingiva_loops: list[np.ndarray],
    max_pair_distance: float = 2.5,
    ambiguity_ratio: float = 0.85,
) -> PairDecision:
    """
    Fail closed when no pair exists or the best two candidates are ambiguous.

    ambiguity_ratio mirrors the worker: reject when second/best < 1/ambiguity_ratio.
    """
    scored: list[LoopCandidate] = []
    for loop_id, loop in enumerate(gingiva_loops):
        candidate = score_gingiva_loop(
            tooth_loop=tooth_loop,
            gingiva_loop=loop,
            loop_id=loop_id,
            max_pair_distance=max_pair_distance,
        )
        if candidate is not None:
            scored.append(candidate)
    if not scored:
        return PairDecision(False, "no gingiva loop within pairing thresholds", None, None, None)
    scored.sort(key=lambda item: (item.mean_distance, item.centroid_distance, -item.orientation))
    best = scored[0]
    ambiguity = 1.0
    if len(scored) > 1 and best.mean_distance > 1e-6:
        ambiguity = scored[1].mean_distance / best.mean_distance
        min_separation = 1.0 / max(ambiguity_ratio, 0.05)
        if ambiguity < min_separation:
            return PairDecision(
                False,
                f"ambiguous gingiva loop pairing (best={best.mean_distance:.3f}, second={scored[1].mean_distance:.3f})",
                None,
                best.mean_distance,
                ambiguity,
            )
    return PairDecision(True, "ok", best.loop_id, best.mean_distance, ambiguity)


def reject_cross_tooth_pair(
    *,
    tooth_centroid: np.ndarray,
    other_tooth_centroids: list[np.ndarray],
    gingiva_loop: np.ndarray,
    margin: float = 0.75,
) -> bool:
    """
    Return True when the gingiva loop is closer to another tooth than this one
    (cross-tooth stitch rejection).
    """
    g = loop_centroid(gingiva_loop)
    own = float(np.linalg.norm(np.asarray(tooth_centroid, dtype=np.float64) - g))
    for other in other_tooth_centroids:
        dist = float(np.linalg.norm(np.asarray(other, dtype=np.float64) - g))
        if dist + margin < own:
            return True
    return False
