"""Interproximal bridge / papilla handling before gingival cage construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from engines.reconstruction.true_reconstruction.cervical_loops import NormalizedCervicalLoop

METHOD = "r12_interproximal_bridge"
METHOD_VERSION = "1.0.0"


@dataclass(frozen=True)
class NeighborPair:
    left_id: int
    right_id: int
    spacing_mm: float
    mid_point: np.ndarray
    left_proximal: np.ndarray
    right_proximal: np.ndarray
    corridor_half_width_mm: float


def _closest_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    from scipy.spatial import cKDTree

    tree = cKDTree(b)
    dists, idxs = tree.query(a, k=1)
    i = int(np.argmin(dists))
    return a[i], b[int(idxs[i])], float(dists[i])


def detect_neighbor_pairs(
    loops: Sequence[NormalizedCervicalLoop],
) -> list[NeighborPair]:
    """Adjacent loops in arch order form neighbor pairs (no fabricated teeth)."""
    ordered = [L for L in loops if L.accepted and len(L.points) >= 8]
    pairs: list[NeighborPair] = []
    for i in range(len(ordered) - 1):
        left, right = ordered[i], ordered[i + 1]
        lp, rp, spacing = _closest_pair(left.points, right.points)
        # Corridor width scales with spacing and local cervical size.
        half = float(np.clip(0.35 * spacing + 0.15, 0.25, 1.8))
        mid = 0.5 * (lp + rp)
        pairs.append(
            NeighborPair(
                left_id=left.instance_id,
                right_id=right.instance_id,
                spacing_mm=spacing,
                mid_point=mid,
                left_proximal=lp,
                right_proximal=rp,
                corridor_half_width_mm=half,
            )
        )
    return pairs


def build_interdental_transition(
    pair: NeighborPair,
    left_loop: NormalizedCervicalLoop,
    right_loop: NormalizedCervicalLoop,
    *,
    samples: int = 16,
) -> np.ndarray:
    """
    Construct an inter-tooth transition curve from neighboring loops themselves.
    Does not copy raw IOS papilla geometry.
    """
    # Local cervical height from proximal points.
    z = 0.5 * (float(pair.left_proximal[2]) + float(pair.right_proximal[2]))
    # Drop slightly apical for papilla tip (presentation).
    drop = float(np.clip(0.15 * pair.spacing_mm + 0.35, 0.25, 1.4))
    tip = pair.mid_point.copy()
    tip[2] = z - drop

    # Curvature-aware cubic Bezier: left proximal → tip → right proximal with handles.
    p0 = pair.left_proximal.copy()
    p3 = pair.right_proximal.copy()
    tangent = p3 - p0
    # Handles pull toward tip for smooth scallop.
    p1 = p0 + 0.35 * tangent
    p1[2] = 0.65 * p0[2] + 0.35 * tip[2]
    p2 = p3 - 0.35 * tangent
    p2[2] = 0.65 * p3[2] + 0.35 * tip[2]
    # Insert tip influence by averaging mid handles toward tip.
    p1 = 0.55 * p1 + 0.45 * tip
    p2 = 0.55 * p2 + 0.45 * tip

    ts = np.linspace(0.0, 1.0, int(samples))
    curve = []
    for t in ts:
        u = 1.0 - t
        pt = (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3
        curve.append(pt)
    return np.asarray(curve, dtype=np.float64)


def mask_raw_papilla_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    pairs: Sequence[NeighborPair],
    *,
    background_label: int = -1,
) -> np.ndarray:
    """
    Boolean face mask: True = keep as optional constraint source.
    False = raw scan papilla/bridge that must NOT survive into the reconstructed cage.
    Geometry depends on neighbor spacing / corridor, not a fixed mm everywhere.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(face_labels, dtype=np.int64)
    keep = np.ones(len(tris), dtype=bool)
    if len(tris) == 0 or not pairs:
        return keep

    cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    for pair in pairs:
        axis = pair.right_proximal - pair.left_proximal
        axis_len = float(np.linalg.norm(axis))
        if axis_len < 1e-6:
            continue
        axis_u = axis / axis_len
        # Local frame: along pair + perpendicular in XY.
        mid = pair.mid_point
        rel = cents - mid
        along = rel @ axis_u
        perp = rel - np.outer(along, axis_u)
        perp_d = np.linalg.norm(perp, axis=1)
        in_corridor = (
            (np.abs(along) <= 0.55 * axis_len)
            & (perp_d <= pair.corridor_half_width_mm)
            & (labs == int(background_label))
        )
        keep[in_corridor] = False
    return keep


def interproximal_report(
    pairs: Sequence[NeighborPair],
    transitions: Sequence[np.ndarray],
) -> dict[str, Any]:
    return {
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "pair_count": len(pairs),
        "mean_spacing_mm": float(np.mean([p.spacing_mm for p in pairs])) if pairs else None,
        "transitions": len(transitions),
        "presentation_only": True,
    }
