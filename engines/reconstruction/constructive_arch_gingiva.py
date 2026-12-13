"""S7.11 candidate: arch loft body followed by protected-tooth socket subtraction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline


def build_arch_gingiva_body(
    teeth: list[dict[str, Any]],
    *,
    samples: int = 160,
    buccolingual_radius_mm: float = 5.0,
    basal_radius_mm: float = 4.0,
    cervical_apical_offset_mm: float = 1.0,
) -> dict[str, Any]:
    """Loft one arch-following rounded body from actual cervical boundaries.

    The first returned mesh is an intermediate closed body. Teeth are not changed.
    ``sockets`` are subtracted in a separate Boolean stage by the caller.
    """
    import trimesh

    if len(teeth) < 4 or samples < 32:
        raise ValueError("at least four teeth and 32 loft samples are required")
    margins = []
    for tooth in teeth:
        v = np.asarray(tooth["vertices"], dtype=np.float64)
        loop = np.asarray(tooth["cervical_boundary_vertex_ids"], dtype=np.int64)
        if loop.ndim != 1 or len(loop) < 8 or loop.min() < 0 or loop.max() >= len(v):
            raise ValueError(f"invalid cervical boundary: {tooth.get('tooth_ref')}")
        margins.append(v[loop])
    anchors = np.asarray([m.mean(axis=0) for m in margins])
    center = anchors.mean(axis=0)
    _, _, axes = np.linalg.svd(anchors - center, full_matrices=False)
    normal = axes[-1]
    # Order around the arch frame; this traces the U-shaped arch, unlike sorting only
    # left-to-right which crosses the anterior region.
    uv = (anchors - center) @ axes[:2].T
    angle = np.arctan2(uv[:, 1] - np.median(uv[:, 1]), uv[:, 0] - np.median(uv[:, 0]))
    order = np.argsort(angle, kind="stable")
    ordered = anchors[order]
    # Orient the open sequence along its shortest end-to-end arc and fit a cubic loft spine.
    if np.linalg.norm(ordered[0] - ordered[-1]) < np.linalg.norm(
        ordered[0] - ordered[len(ordered) // 2]
    ):
        ordered = ordered[::-1]
    segment = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    t = np.r_[0.0, np.cumsum(segment)]
    keep = np.r_[True, np.diff(t) > 1e-7]
    t, ordered = t[keep], ordered[keep]
    if len(t) < 4:
        raise ValueError("cervical anchors do not define a stable arch spine")
    t /= t[-1]
    spine = CubicSpline(t, ordered, axis=0)(np.linspace(0.0, 1.0, samples))
    tangent = CubicSpline(t, ordered, axis=0, bc_type="natural")(np.linspace(0.0, 1.0, samples), 1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    lateral = np.cross(normal, tangent)
    lateral /= np.maximum(np.linalg.norm(lateral, axis=1)[:, None], 1e-12)
    vertical = np.cross(tangent, lateral)
    if np.dot(vertical.mean(axis=0), normal) < 0:
        vertical *= -1
        lateral *= -1
    # Elevate the body center apically below each measured cervical loop.
    apical = np.mean([np.mean(m, axis=0) for m in margins], axis=0) - spine.mean(axis=0)
    apical /= max(np.linalg.norm(apical), 1e-12)
    spine = spine + cervical_apical_offset_mm * apical
    ring_n = 32
    theta = np.arange(ring_n) * (2 * np.pi / ring_n)
    vertices = np.empty((samples * ring_n, 3), dtype=np.float64)
    for i in range(samples):
        vertices[i * ring_n : (i + 1) * ring_n] = (
            spine[i]
            + buccolingual_radius_mm * np.cos(theta)[:, None] * lateral[i]
            + basal_radius_mm * np.sin(theta)[:, None] * vertical[i]
        )
    faces = []
    for i in range(samples - 1):
        a = i * ring_n + np.arange(ring_n)
        b = (i + 1) * ring_n + np.arange(ring_n)
        faces.extend(np.column_stack((a, np.roll(a, -1), np.roll(b, -1))))
        faces.extend(np.column_stack((a, np.roll(b, -1), b)))
    start = len(vertices)
    end = start + 1
    vertices = np.vstack((vertices, spine[0], spine[-1]))
    faces.extend(
        np.column_stack((np.full(ring_n, start), np.arange(ring_n), np.roll(np.arange(ring_n), -1)))
    )
    last = (samples - 1) * ring_n + np.arange(ring_n)
    faces.extend(np.column_stack((np.full(ring_n, end), np.roll(last, -1), last)))
    body = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=True)
    return {
        "vertices": np.asarray(body.vertices),
        "faces": np.asarray(body.faces),
        "ordered_tooth_refs": [str(teeth[i].get("tooth_ref", i)) for i in order],
        "loft_samples": samples,
        "cross_section_radii_mm": [buccolingual_radius_mm, basal_radius_mm],
        "cervical_apical_offset_mm": cervical_apical_offset_mm,
        "body_watertight": bool(body.is_watertight),
        "body_components": len(body.split(only_watertight=False)),
        "body_volume_mm3": float(body.volume),
        "body_area_mm2": float(body.area),
    }
