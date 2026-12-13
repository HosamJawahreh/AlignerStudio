"""Gingival arch scaffold: central curve, inner/outer, tweens, ordered cage."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from engines.reconstruction.true_reconstruction.cervical_loops import NormalizedCervicalLoop
from engines.reconstruction.true_reconstruction.interproximal import (
    NeighborPair,
    build_interdental_transition,
)

METHOD = "r12_gingival_cage"
METHOD_VERSION = "1.0.0"


@dataclass
class GingivalCageResult:
    vertices: np.ndarray
    faces: np.ndarray
    central_curve: np.ndarray
    inner_curve: np.ndarray
    outer_curve: np.ndarray
    tween_curves: list[np.ndarray] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


def _catmull_rom_sample(points: np.ndarray, samples: int) -> np.ndarray:
    """Closed or open Catmull-Rom through control points."""
    ctrl = np.asarray(points, dtype=np.float64)
    n = len(ctrl)
    if n < 2:
        return ctrl
    if n == 2:
        t = np.linspace(0.0, 1.0, samples)
        return np.outer(1 - t, ctrl[0]) + np.outer(t, ctrl[1])

    # Open curve with endpoint duplication for tangents.
    extended = np.vstack([ctrl[0], ctrl, ctrl[-1]])
    out = []
    segs = n - 1
    per = max(1, samples // segs)
    for i in range(segs):
        p0, p1, p2, p3 = extended[i], extended[i + 1], extended[i + 2], extended[i + 3]
        ts = np.linspace(0.0, 1.0, per, endpoint=(i == segs - 1))
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append(pt)
    arr = np.asarray(out, dtype=np.float64)
    if len(arr) > samples:
        idx = np.linspace(0, len(arr) - 1, samples).astype(int)
        arr = arr[idx]
    return arr


def _smooth_polyline(points: np.ndarray, passes: int = 4) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).copy()
    if len(pts) < 3:
        return pts
    for _ in range(max(0, passes)):
        nxt = pts.copy()
        nxt[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        pts = nxt
    return pts


def derive_central_arch_curve(
    loops: Sequence[NormalizedCervicalLoop],
    *,
    samples: int = 96,
) -> np.ndarray:
    """
    Primary central arch curve through representative points from neighboring
    cervical loops. Supports missing regions only from neighboring known geometry.
    Never fabricates tooth identity.
    """
    accepted = [L for L in loops if L.accepted and len(L.points) >= 8]
    if len(accepted) < 2:
        if not accepted:
            return np.zeros((0, 3), dtype=np.float64)
        c = accepted[0].points.mean(axis=0)
        return np.tile(c, (samples, 1))

    # Representative point per tooth: centroid of cervical loop, slightly apical.
    controls = []
    for loop in accepted:
        c = loop.points.mean(axis=0).copy()
        # Apical offset from loop height variance (gingival direction ≈ −Z for oriented scans).
        z_span = float(loop.points[:, 2].max() - loop.points[:, 2].min())
        c[2] -= max(0.6, 0.35 * z_span + 0.4)
        controls.append(c)
    controls = np.asarray(controls, dtype=np.float64)
    curve = _catmull_rom_sample(controls, samples)
    return _smooth_polyline(curve, passes=3)


def _arch_frame(central: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample tangent, outward horizontal normal, up."""
    pts = np.asarray(central, dtype=np.float64)
    n = len(pts)
    tangents = np.zeros_like(pts)
    if n < 2:
        return tangents, tangents, tangents
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-9)

    # Horizontal outward: rotate tangent XY by +90°, facing away from arch centroid.
    arch_c = pts.mean(axis=0)
    outward = np.zeros_like(pts)
    outward[:, 0] = -tangents[:, 1]
    outward[:, 1] = tangents[:, 0]
    outward[:, 2] = 0.0
    # Flip so outward points away from centroid in XY.
    to_pt = pts - arch_c
    flip = (outward[:, 0] * to_pt[:, 0] + outward[:, 1] * to_pt[:, 1]) < 0
    outward[flip] *= -1.0
    on = np.linalg.norm(outward, axis=1, keepdims=True)
    outward = outward / np.maximum(on, 1e-9)

    up = np.cross(tangents, outward)
    un = np.linalg.norm(up, axis=1, keepdims=True)
    up = up / np.maximum(un, 1e-9)
    return tangents, outward, up


def derive_inner_outer_curves(
    central: np.ndarray,
    loops: Sequence[NormalizedCervicalLoop],
    *,
    outer_scale: float = 1.0,
    inner_scale: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parameterized cross-arch profile — not a generic tube.
    Radii adapted from local cervical loop distribution.
    """
    pts = np.asarray(central, dtype=np.float64)
    if len(pts) == 0:
        return pts, pts
    _, outward, up = _arch_frame(pts)
    accepted = [L for L in loops if L.accepted and len(L.points) >= 8]
    if not accepted:
        outer = pts + outward * (2.5 * outer_scale) - up * 0.8
        inner = pts - outward * (1.4 * inner_scale) - up * 0.5
        return outer, inner

    loop_centroids = np.asarray([L.points.mean(axis=0) for L in accepted], dtype=np.float64)
    from scipy.spatial import cKDTree

    tree = cKDTree(loop_centroids)
    # Local buccal/lingual extents from nearest loop.
    outer_r = np.zeros(len(pts))
    inner_r = np.zeros(len(pts))
    height = np.zeros(len(pts))
    for i, p in enumerate(pts):
        _, j = tree.query(p, k=1)
        loop = accepted[int(j)]
        c = loop_centroids[int(j)]
        buccal = float(np.max(np.linalg.norm(loop.points[:, :2] - c[:2], axis=1)))
        outer_r[i] = max(1.2, 0.85 * buccal * outer_scale + 0.8)
        inner_r[i] = max(0.6, 0.45 * buccal * inner_scale + 0.4)
        height[i] = float(loop.points[:, 2].mean()) - 1.2

    outer = pts + outward * outer_r.reshape(-1, 1)
    outer[:, 2] = 0.35 * outer[:, 2] + 0.65 * height
    inner = pts - outward * inner_r.reshape(-1, 1)
    inner[:, 2] = 0.45 * inner[:, 2] + 0.55 * (height + 0.3)
    return _smooth_polyline(outer, 4), _smooth_polyline(inner, 4)


def build_tween_curves(
    loops: Sequence[NormalizedCervicalLoop],
    central: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    pairs: Sequence[NeighborPair],
    *,
    radial_samples: int = 8,
) -> list[np.ndarray]:
    """
    Tooth cervical → interdental transition → central scaffold → outer/inner.
    """
    tweens: list[np.ndarray] = []
    if len(central) == 0:
        return tweens
    from scipy.spatial import cKDTree

    c_tree = cKDTree(central)
    o_tree = cKDTree(outer)
    i_tree = cKDTree(inner)
    loop_by_id = {L.instance_id: L for L in loops if L.accepted}

    for loop in loops:
        if not loop.accepted:
            continue
        # Buccal (index 0 after orientation) and lingual (opposite) samples.
        n = len(loop.points)
        buccal = loop.points[0]
        lingual = loop.points[n // 2]
        for start, band_tree, band in (
            (buccal, o_tree, outer),
            (lingual, i_tree, inner),
        ):
            _, ci = c_tree.query(start, k=1)
            _, bi = band_tree.query(start, k=1)
            c_pt = central[int(ci)]
            b_pt = band[int(bi)]
            # Quadratic via central for smooth continuity.
            ts = np.linspace(0.0, 1.0, radial_samples)
            curve = []
            for t in ts:
                # start → central → band
                if t <= 0.5:
                    u = t / 0.5
                    pt = (1 - u) * start + u * c_pt
                else:
                    u = (t - 0.5) / 0.5
                    pt = (1 - u) * c_pt + u * b_pt
                curve.append(pt)
            tweens.append(np.asarray(curve, dtype=np.float64))

    for pair in pairs:
        left = loop_by_id.get(pair.left_id)
        right = loop_by_id.get(pair.right_id)
        if left is None or right is None:
            continue
        transition = build_interdental_transition(pair, left, right)
        mid = transition[len(transition) // 2]
        _, ci = c_tree.query(mid, k=1)
        c_pt = central[int(ci)]
        ts = np.linspace(0.0, 1.0, radial_samples)
        curve = np.asarray([(1 - t) * mid + t * c_pt for t in ts], dtype=np.float64)
        tweens.append(curve)
        tweens.append(transition)
    return tweens


def _quad_to_tris(v00: int, v10: int, v11: int, v01: int) -> list[list[int]]:
    return [[v00, v10, v11], [v00, v11, v01]]


def _cull_long_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_edge_mm: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop faces with any edge longer than max — prevents palate-spanning triangles."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        return verts, tris, 0
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e01 = np.linalg.norm(a - b, axis=1)
    e12 = np.linalg.norm(b - c, axis=1)
    e20 = np.linalg.norm(c - a, axis=1)
    keep = (e01 <= max_edge_mm) & (e12 <= max_edge_mm) & (e20 <= max_edge_mm)
    dropped = int(np.count_nonzero(~keep))
    if not np.any(keep):
        return verts, tris[:0], dropped
    sel = tris[keep]
    used = np.unique(sel.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(x)], lookup[int(y)], lookup[int(z)]] for x, y, z in sel.tolist()],
        dtype=np.int64,
    )
    return verts[used], local_f, dropped


def build_ordered_gingival_cage(
    loops: Sequence[NormalizedCervicalLoop],
    central: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    pairs: Sequence[NeighborPair],
    *,
    ring_samples: int = 36,
    radial_rings: int = 5,
    skirt_depth_mm: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ordered strip / patch topology from cervical loops → gingival bands.

    Strategy (deterministic, no IOS topology):
      0. Continuous arch band (outer↔inner parametric grid) — primary envelope
      1. Per-tooth apical skirt from cervical loop (local only)
      2. Buccal/lingual ribbons from cervical arcs toward arch bands
      3. Interdental saddle from neighboring loops (not raw papilla)
    """
    accepted = [L for L in loops if L.accepted and len(L.points) >= 8]
    if len(central) < 2 or len(outer) < 2 or len(inner) < 2:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    from scipy.spatial import cKDTree

    c_tree = cKDTree(central)
    o_tree = cKDTree(outer)
    i_tree = cKDTree(inner)
    arch_c = central.mean(axis=0)

    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []

    def add_open_strip(row0: np.ndarray, row1: np.ndarray) -> None:
        n = min(len(row0), len(row1))
        if n < 2:
            return
        base = len(vertices)
        for p in row0[:n]:
            vertices.append(np.asarray(p, dtype=np.float64))
        for p in row1[:n]:
            vertices.append(np.asarray(p, dtype=np.float64))
        for i in range(n - 1):
            faces.extend(
                _quad_to_tris(base + i, base + i + 1, base + n + i + 1, base + n + i)
            )

    def add_closed_strip(ring0: np.ndarray, ring1: np.ndarray) -> None:
        n = min(len(ring0), len(ring1))
        if n < 3:
            return
        base = len(vertices)
        for p in ring0[:n]:
            vertices.append(np.asarray(p, dtype=np.float64))
        for p in ring1[:n]:
            vertices.append(np.asarray(p, dtype=np.float64))
        for i in range(n):
            j = (i + 1) % n
            faces.extend(_quad_to_tris(base + i, base + j, base + n + j, base + n + i))

    # 0) Separate buccal + lingual walls (NOT a sheet through the palate).
    n_arch = min(len(outer), len(inner), len(central), 96)

    def _take(curve: np.ndarray, count: int) -> np.ndarray:
        if len(curve) == count:
            return curve
        idx = np.linspace(0, len(curve) - 1, count).astype(int)
        return curve[idx]

    o_row = _take(outer, n_arch)
    i_row = _take(inner, n_arch)
    # Buccal wall: outer crest → apical outer shelf (local offset only).
    o_apical = o_row.copy()
    o_apical[:, 2] -= 2.8
    outward = o_row[:, :2] - arch_c[:2]
    on = np.linalg.norm(outward, axis=1, keepdims=True)
    outward = outward / np.maximum(on, 1e-9)
    o_apical[:, 0] += outward[:, 0] * 0.8
    o_apical[:, 1] += outward[:, 1] * 0.8
    o_mid = 0.5 * o_row + 0.5 * o_apical
    add_open_strip(o_row, o_mid)
    add_open_strip(o_mid, o_apical)

    # Lingual wall: inner crest → apical inner shelf (local, does not cross palate).
    i_apical = i_row.copy()
    i_apical[:, 2] -= 2.2
    inward = arch_c[:2] - i_row[:, :2]
    inn = np.linalg.norm(inward, axis=1, keepdims=True)
    inward_u = inward / np.maximum(inn, 1e-9)
    i_apical[:, 0] += inward_u[:, 0] * 0.35
    i_apical[:, 1] += inward_u[:, 1] * 0.35
    i_mid = 0.5 * i_row + 0.5 * i_apical
    add_open_strip(i_row, i_mid)
    add_open_strip(i_mid, i_apical)

    if not accepted:
        V = np.asarray(vertices, dtype=np.float64) if vertices else np.zeros((0, 3))
        F = np.asarray(faces, dtype=np.int64) if faces else np.zeros((0, 3), dtype=np.int64)
        if len(F):
            V, F, _ = _cull_long_edges(V, F, max_edge_mm=9.0)
        return V, F

    # 1) Per-tooth apical skirt (closed rings, local offsets only).
    for loop in accepted:
        n = len(loop.points)
        idx = np.linspace(0, n, ring_samples, endpoint=False).astype(int) % n
        cerv = loop.points[idx]
        c_local = cerv.mean(axis=0)
        outward_xy = cerv[:, :2] - c_local[:2]
        on = np.linalg.norm(outward_xy, axis=1, keepdims=True)
        outward_xy = outward_xy / np.maximum(on, 1e-9)
        rings = [cerv]
        for r in range(1, radial_rings + 1):
            t = r / float(radial_rings)
            ring = cerv.copy()
            ring[:, 0] += outward_xy[:, 0] * (0.45 * t)
            ring[:, 1] += outward_xy[:, 1] * (0.45 * t)
            ring[:, 2] -= skirt_depth_mm * t
            rings.append(ring)
        for a, b in zip(rings[:-1], rings[1:]):
            add_closed_strip(a, b)

        # Connect cervical to nearest arch-band samples (local, non-degenerate).
        attach_cerv = []
        attach_band = []
        for p in cerv[:: max(1, len(cerv) // 12)]:
            _, oi = o_tree.query(p, k=1)
            _, ii = i_tree.query(p, k=1)
            o_pt, i_pt = outer[int(oi)], inner[int(ii)]
            band = o_pt if np.linalg.norm(o_pt - p) <= np.linalg.norm(i_pt - p) else i_pt
            if np.linalg.norm(band - p) > 10.0:
                continue
            attach_cerv.append(p)
            attach_band.append(band)
        if len(attach_cerv) >= 2:
            mid = 0.5 * np.asarray(attach_cerv) + 0.5 * np.asarray(attach_band)
            mid[:, 2] = 0.4 * np.asarray(attach_cerv)[:, 2] + 0.6 * np.asarray(attach_band)[:, 2]
            add_open_strip(np.asarray(attach_cerv), mid)
            add_open_strip(mid, np.asarray(attach_band))

        d_arch = np.linalg.norm(cerv[:, :2] - arch_c[:2], axis=1)
        buccal_order = np.argsort(-d_arch)[: max(8, ring_samples // 3)]
        lingual_order = np.argsort(d_arch)[: max(8, ring_samples // 3)]

        def sort_arc(sel: np.ndarray) -> np.ndarray:
            pts = cerv[sel]
            ang = np.arctan2(pts[:, 1] - c_local[1], pts[:, 0] - c_local[0])
            return pts[np.argsort(ang)]

        for arc, band_tree, band in (
            (sort_arc(buccal_order), o_tree, outer),
            (sort_arc(lingual_order), i_tree, inner),
        ):
            mid_row = []
            band_row = []
            for p in arc:
                _, bi = band_tree.query(p, k=1)
                _, ci = c_tree.query(p, k=1)
                b_pt = band[int(bi)]
                c_pt = central[int(ci)]
                if np.linalg.norm(b_pt - p) > 9.0:
                    b_pt = p + 0.5 * (c_pt - p)
                    b_pt[2] = min(float(b_pt[2]), float(p[2]) - 1.2)
                mid_row.append(0.55 * p + 0.25 * c_pt + 0.20 * b_pt)
                band_row.append(0.15 * p + 0.25 * c_pt + 0.60 * b_pt)
            add_open_strip(arc, np.asarray(mid_row, dtype=np.float64))
            add_open_strip(
                np.asarray(mid_row, dtype=np.float64),
                np.asarray(band_row, dtype=np.float64),
            )

    # 3) Interdental saddles — local only.
    loop_by_id = {L.instance_id: L for L in accepted}
    for pair in pairs:
        left = loop_by_id.get(pair.left_id)
        right = loop_by_id.get(pair.right_id)
        if left is None or right is None or pair.spacing_mm > 8.0:
            continue

        def proximal_arc(loop: NormalizedCervicalLoop, target: np.ndarray, count: int) -> np.ndarray:
            d = np.linalg.norm(loop.points - target, axis=1)
            center_i = int(np.argmin(d))
            n = len(loop.points)
            half = count // 2
            idxs = [(center_i + k) % n for k in range(-half, half + 1)]
            return loop.points[np.asarray(idxs, dtype=np.int64)]

        left_arc = proximal_arc(left, pair.left_proximal, 10)
        right_arc = proximal_arc(right, pair.right_proximal, 10)
        tip = pair.mid_point.copy()
        tip[2] = 0.5 * (pair.left_proximal[2] + pair.right_proximal[2]) - min(
            1.2, 0.25 * pair.spacing_mm + 0.4
        )
        m = min(len(left_arc), len(right_arc))
        ring_b = 0.55 * left_arc[:m] + 0.45 * tip
        ring_c = 0.55 * right_arc[:m] + 0.45 * tip
        add_open_strip(left_arc[:m], ring_b)
        add_open_strip(ring_b, ring_c)
        add_open_strip(ring_c, right_arc[:m])

    if not vertices:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    V, F, _ = _cull_long_edges(V, F, max_edge_mm=6.0)
    return V, F


def subdivide_cage(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_edge_len: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Controlled fairing AFTER cage exists — never fill large holes (creates spans)."""
    if len(faces) < 12:
        return vertices, faces, {"ok": False, "skipped": True, "reason": "too_few_faces"}
    try:
        from engines.reconstruction.meshlib_presentation import (
            meshlib_available,
            remesh_source_constrained,
        )

        if not meshlib_available():
            return vertices, faces, {"ok": False, "skipped": True, "reason": "meshlib_unavailable"}
        # No hole fill — large cervical/arch openings must not be bridged.
        out_v, out_f, stats = remesh_source_constrained(
            vertices,
            faces,
            target_edge_len=float(target_edge_len),
            relax_iters=4,
            project=True,
            fill_small_holes=False,
            max_hole_edges=12,
        )
        out_v, out_f, dropped = _cull_long_edges(out_v, out_f, max_edge_mm=6.0)
        stats = {
            **stats,
            "subdivision_strategy": "meshlib_remesh_on_cage_no_holefill",
            "cage_input": True,
            "long_edge_faces_dropped": dropped,
        }
        return out_v, out_f, stats
    except Exception as error:
        return vertices, faces, {"ok": False, "error": str(error)}


def _cull_far_from_teeth(
    vertices: np.ndarray,
    faces: np.ndarray,
    tooth_points: np.ndarray,
    *,
    max_distance_mm: float = 7.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep only gingiva faces whose centroid stays near reconstructed crowns."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    cloud = np.asarray(tooth_points, dtype=np.float64)
    if len(tris) == 0 or len(cloud) == 0:
        return verts, tris, 0
    from scipy.spatial import cKDTree

    cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    d, _ = cKDTree(cloud).query(cents, k=1)
    keep = np.asarray(d, dtype=np.float64) <= float(max_distance_mm)
    dropped = int(np.count_nonzero(~keep))
    if not np.any(keep):
        return verts, tris[:0], dropped
    sel = tris[keep]
    used = np.unique(sel.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(x)], lookup[int(y)], lookup[int(z)]] for x, y, z in sel.tolist()],
        dtype=np.int64,
    )
    return verts[used], local_f, dropped


def reconstruct_gingival_cage(
    loops: Sequence[NormalizedCervicalLoop],
    pairs: Sequence[NeighborPair],
    *,
    case_id: str = "",
    source_scan_sha256: str = "",
    arch: str = "",
    subdivide: bool = True,
    tooth_vertices: np.ndarray | None = None,
) -> GingivalCageResult:
    t0 = time.perf_counter()
    central = derive_central_arch_curve(loops, samples=96)
    outer, inner = derive_inner_outer_curves(central, loops)
    tweens = build_tween_curves(loops, central, outer, inner, pairs)
    cage_v, cage_f = build_ordered_gingival_cage(loops, central, outer, inner, pairs)
    proximity_dropped = 0
    if tooth_vertices is not None and len(tooth_vertices) and len(cage_f):
        cage_v, cage_f, proximity_dropped = _cull_far_from_teeth(
            cage_v, cage_f, tooth_vertices, max_distance_mm=6.5
        )
    subdiv_stats: dict[str, Any] = {"ok": False, "skipped": True}
    if subdivide and len(cage_f) >= 12:
        cage_v, cage_f, subdiv_stats = subdivide_cage(cage_v, cage_f)
        if tooth_vertices is not None and len(tooth_vertices) and len(cage_f):
            cage_v, cage_f, dropped2 = _cull_far_from_teeth(
                cage_v, cage_f, tooth_vertices, max_distance_mm=6.5
            )
            proximity_dropped += dropped2

    provenance = {
        "source_case_id": case_id,
        "source_scan_hash": source_scan_sha256,
        "arch": arch,
        "reconstruction_method": METHOD,
        "method_version": METHOD_VERSION,
        "presentation_only": True,
        "observed_anatomy": False,
        "clinical_surface": False,
        "parameters": {
            "central_samples": int(len(central)),
            "loop_count": sum(1 for L in loops if L.accepted),
            "pair_count": len(pairs),
            "subdivide": bool(subdivide),
        },
        "geometry_delta": {
            "cage_vertices": int(len(cage_v)),
            "cage_faces": int(len(cage_f)),
            "tween_count": len(tweens),
            "proximity_faces_dropped": int(proximity_dropped),
        },
        "validation_status": "GINGIVAL_CAGE_PRESENTATION",
        "subdivision": subdiv_stats,
    }
    stats = {
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
        "central_len": float(np.linalg.norm(np.diff(central, axis=0), axis=1).sum())
        if len(central) > 1
        else 0.0,
        "vertices": int(len(cage_v)),
        "faces": int(len(cage_f)),
        "proximity_faces_dropped": int(proximity_dropped),
        "subdivision": subdiv_stats,
    }
    return GingivalCageResult(
        vertices=cage_v,
        faces=cage_f,
        central_curve=central,
        inner_curve=inner,
        outer_curve=outer,
        tween_curves=tweens,
        stats=stats,
        provenance=provenance,
    )
