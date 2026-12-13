"""Patient-specific presentation gingiva.

PRESENTATION_ONLY. Not manufacturing-ready and not a clinical measurement.
Teeth and the 0.85 mm neck band stay on the segmented scan. The gingival body
and the horseshoe base are derived. FDI 35 and 45 are never invented.

Method: patient_gingiva_neck_0_85_v3
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely import concave_hull, contains_xy
from shapely.geometry import MultiPoint, Point, Polygon

from engines.reconstruction.arch_assembly import _arch_axes

METHOD = "patient_gingiva_neck_0_85_v3"
PROTECTION_MM = 0.85
# Pathological free borders (torn distal tears) are capped so the base stays gingival.
_BASE_HEIGHT_MIN_MM = 3.5
_BASE_HEIGHT_MAX_MM = 12.0


@dataclass(frozen=True)
class PatientGingiva:
    vertices: np.ndarray
    faces: np.ndarray
    tooth_faces: np.ndarray
    apical: np.ndarray
    anterior: np.ndarray
    report: dict


def _keep_gingiva(faces, pins):
    count = int(faces.max()) + 1
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    matrix = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    _, labels = connected_components(matrix, directed=False)
    kept = []
    for label in np.unique(labels[np.unique(faces)]):
        component = faces[np.all(labels[faces] == label, axis=1)]
        if len(component) < 80:
            continue
        if np.any(pins[np.unique(component)]):
            kept.append(component)
    return np.vstack(kept)


def _fair(vertices, faces, tooth_points, pins):
    """Smooth the gum, leaving the cervical margin fixed."""
    edges = np.vstack(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]]]
    )
    matrix = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices), len(vertices)))
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    distance, _ = cKDTree(tooth_points).query(vertices, k=1)
    # Papilla tips stay on the scan. The gum outside them can fair into the base.
    weight = np.clip((distance - 0.85) / 2.4, 0.0, 1.0)
    weight[pins] = 0.0
    updated = vertices.copy()
    for _ in range(36):
        average = matrix @ updated
        average /= np.maximum(degree, 1.0)[:, None]
        updated = updated + (0.45 * weight)[:, None] * (average - updated)
        updated[pins] = vertices[pins]
    return updated


def _loops(faces):
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    adjacency = {}
    for a, b in boundary:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    unused = {tuple(int(v) for v in row) for row in boundary}
    loops = []
    while unused:
        start, current = next(iter(unused))
        unused.remove((start, current))
        loop = [start]
        previous, cursor = start, current
        guard = 0
        while cursor != start and guard < len(boundary) + 2:
            loop.append(cursor)
            options = []
            for neighbour in adjacency[cursor]:
                key = (min(cursor, neighbour), max(cursor, neighbour))
                if neighbour != previous and (key in unused or neighbour == start):
                    options.append(neighbour)
            if not options:
                break
            nxt = options[0]
            unused.discard((min(cursor, nxt), max(cursor, nxt)))
            previous, cursor = cursor, nxt
            guard += 1
        if cursor == start and len(loop) > 12:
            loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _resample_ring(uv, count):
    closed = np.vstack([uv, uv[:1]])
    segment = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    length = np.concatenate([[0.0], np.cumsum(segment)])
    targets = np.linspace(0.0, length[-1], count, endpoint=False)
    out = np.empty((count, uv.shape[1]))
    for index, target in enumerate(targets):
        slot = int(np.searchsorted(length, target, side="right") - 1)
        slot = min(max(slot, 0), len(segment) - 1)
        span = segment[slot]
        local = 0.0 if span < 1e-9 else (target - length[slot]) / span
        out[index] = closed[slot] * (1.0 - local) + closed[slot + 1] * local
    return out


def _anterior_axis(tooth_uv):
    """Point toward the incisors. The anterior end is the one with the narrower spread."""
    centered = tooth_uv - tooth_uv.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    forward = axes[1]
    side = axes[0]
    projection = centered @ forward
    high = projection > np.percentile(projection, 85)
    low = projection < np.percentile(projection, 15)
    if float(np.std(centered[high] @ side)) > float(np.std(centered[low] @ side)):
        forward = -forward
    return forward / np.linalg.norm(forward)


def _fill_gingiva_holes(vertices, faces, tooth_points):
    """Close holes in the gum. Tooth sockets and the tongue opening stay open."""
    distance, _ = cKDTree(tooth_points).query(vertices, k=1)
    loops = _loops(faces)
    if len(loops) < 2:
        return vertices, faces
    longest = max(len(loop) for loop in loops)
    centers = []
    extra = []
    for loop in loops:
        if len(loop) == longest or len(loop) < 15 or len(loop) > 500:
            continue
        if float(np.median(distance[loop])) < 2.2:
            continue
        centers.append(vertices[loop].mean(axis=0))
        center_index = len(vertices) + len(centers) - 1
        for index in range(len(loop)):
            extra.append((int(loop[index]), int(loop[(index + 1) % len(loop)]), center_index))
    if not extra:
        return vertices, faces
    vertices = np.vstack([vertices, np.asarray(centers, dtype=np.float64)])
    faces = np.vstack([faces, np.asarray(extra, dtype=np.int64)])
    return vertices, faces


def _horseshoe_base(vertices, faces, tooth_points, apical, plane, origin):
    """Trim the torn border to the gingiva's own horseshoe and hang a flat base from it.

    The outline is the concave hull of the scanned gingiva, so the tongue opening
    stays open. The wall and the underside come from that smooth outline only.
    """
    vertices = vertices.copy()
    used = np.unique(faces)
    uv = (vertices[used] - origin) @ plane
    step = max(1, len(uv) // 6000)
    hull = concave_hull(MultiPoint(uv[::step]), ratio=0.4, allow_holes=False)
    if hull.geom_type != "Polygon":
        hull = max(hull.geoms, key=lambda item: item.area)
    hull = hull.buffer(1.5).buffer(-0.9)
    if hull.is_empty:
        return vertices, faces
    if hull.geom_type != "Polygon":
        hull = max(hull.geoms, key=lambda item: item.area)
    ring = _resample_ring(np.asarray(hull.exterior.coords[:-1], dtype=np.float64), 360)
    # Sit the outline on the real gum so the sides follow the molars instead of a smooth collar.
    ring = 0.3 * ring + 0.7 * uv[cKDTree(uv).query(ring, k=1)[1]]
    ring[:, 0] = gaussian_filter1d(ring[:, 0], sigma=2.4, mode="wrap")
    ring[:, 1] = gaussian_filter1d(ring[:, 1], sigma=2.4, mode="wrap")
    hull = Polygon(ring)
    if not hull.is_valid:
        hull = hull.buffer(0)
        if hull.geom_type != "Polygon":
            hull = max(hull.geoms, key=lambda item: item.area)
        ring = _resample_ring(np.asarray(hull.exterior.coords[:-1], dtype=np.float64), 360)
    centroids = ((vertices[faces[:, 0]] + vertices[faces[:, 1]] + vertices[faces[:, 2]]) / 3.0 - origin) @ plane
    faces = faces[contains_xy(hull, centroids[:, 0], centroids[:, 1])]
    height = (vertices - origin) @ apical
    inside = contains_xy(hull, uv[:, 0], uv[:, 1])
    tree = cKDTree(uv[inside])
    known_height = height[used][inside]
    top_h = np.full(len(ring), np.nan)
    for index, group in enumerate(tree.query_ball_point(ring, r=3.0)):
        if len(group) >= 4:
            top_h[index] = np.percentile(known_height[group], 50)
    known = np.flatnonzero(np.isfinite(top_h))
    if len(known) < 30:
        return vertices, faces
    extended = np.r_[known, known[:1] + len(ring)]
    top_h = np.interp(np.arange(len(ring)), extended, np.r_[top_h[known], top_h[known[0]]])
    top_h = gaussian_filter1d(top_h, sigma=12, mode="wrap")
    # The front band starts just past the real scallop and rises to one smooth border.
    point_uv = (vertices - origin) @ plane
    dist_tooth, _ = cKDTree(tooth_points).query(vertices, k=1)
    cervical = np.full(len(ring), np.nan)
    margin = (dist_tooth < 1.35) & np.isfinite(height)
    margin_uv = point_uv[margin]
    margin_h = height[margin]
    if len(margin_uv) > 30:
        margin_tree = cKDTree(margin_uv)
        for index, group in enumerate(margin_tree.query_ball_point(ring, r=6.0)):
            if len(group) >= 6:
                cervical[index] = np.percentile(margin_h[group], 75)
    known_c = np.flatnonzero(np.isfinite(cervical))
    if len(known_c) < 30:
        cervical = top_h - 2.0
    else:
        extended_c = np.r_[known_c, known_c[:1] + len(ring)]
        cervical = np.interp(np.arange(len(ring)), extended_c, np.r_[cervical[known_c], cervical[known_c[0]]])
    cervical = gaussian_filter1d(cervical, sigma=10, mode="wrap")
    # Skirt begins at the top of the crowns, so the band meets the teeth.
    tooth_uv = (tooth_points - origin) @ plane
    tooth_h = (tooth_points - origin) @ apical
    tooth_tree = cKDTree(tooth_uv)
    start_h = np.full(len(ring), np.nan)
    for index, group in enumerate(tooth_tree.query_ball_point(ring, r=9.0)):
        if len(group) >= 8:
            start_h[index] = np.percentile(tooth_h[group], 90)
    known_s = np.flatnonzero(np.isfinite(start_h))
    if len(known_s) < 30:
        start_h = cervical
    else:
        extended_s = np.r_[known_s, known_s[:1] + len(ring)]
        start_h = np.interp(np.arange(len(ring)), extended_s, np.r_[start_h[known_s], start_h[known_s[0]]])
    start_h = gaussian_filter1d(start_h, sigma=4, mode="wrap") - 0.8
    end_h = gaussian_filter1d(np.maximum(cervical + 5.2, top_h + 2.0), sigma=18, mode="wrap")
    tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-8)
    outward = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    if float(np.mean(np.sum(outward * (ring - ring.mean(0)), axis=1))) < 0:
        outward *= -1
    mouth = ring.mean(axis=0)
    facial = np.clip(np.sum(outward * (ring - mouth), axis=1), 0.0, None)
    facial /= max(float(np.percentile(facial, 90)), 1e-6)
    facial = np.clip(facial, 0.0, 1.0)
    facial = gaussian_filter1d(facial, sigma=6, mode="wrap")
    forward = _anterior_axis(tooth_uv)
    along = (ring - mouth) @ forward
    along = (along - along.min()) / max(float(along.max() - along.min()), 1e-6)
    along = gaussian_filter1d(along, sigma=8, mode="wrap")
    # The side wall follows each tooth, then rises. A straight collar is what reads as fake.
    bottom_uv = ring.copy()
    bottom_h = start_h.copy()
    for index, group in enumerate(tooth_tree.query_ball_point(ring, r=6.5)):
        if len(group) < 6:
            continue
        local_h = tooth_h[group]
        keep = local_h >= np.percentile(local_h, 55)
        bottom_uv[index] = tooth_uv[group][keep].mean(axis=0) + outward[index] * 0.45
        bottom_h[index] = float(np.percentile(local_h, 65) - 0.3)
    bottom_uv[:, 0] = gaussian_filter1d(bottom_uv[:, 0], sigma=1.8, mode="wrap")
    bottom_uv[:, 1] = gaussian_filter1d(bottom_uv[:, 1], sigma=1.8, mode="wrap")
    bottom_h = gaussian_filter1d(bottom_h, sigma=2.0, mode="wrap")
    border_h = gaussian_filter1d(bottom_h + 7.0, sigma=6, mode="wrap")
    rows = 16
    skirt_rows = []
    for row in range(rows):
        blend = row / (rows - 1)
        rise = blend * blend * (3.0 - 2.0 * blend)
        roll = np.clip((blend - 0.72) / 0.28, 0.0, 1.0) ** 2
        uv_row = (1.0 - rise) * bottom_uv + rise * ring
        uv_row = uv_row - outward * (facial * 0.3 * roll)[:, None]
        height_row = (1.0 - rise) * bottom_h + rise * border_h
        skirt_rows.append(origin + uv_row @ plane.T + height_row[:, None] * apical)
    skirt = np.vstack(skirt_rows)
    # Hide only the spikes that would stick above the new border.
    centroids = ((vertices[faces[:, 0]] + vertices[faces[:, 1]] + vertices[faces[:, 2]]) / 3.0 - origin) @ plane
    face_h = height[faces].mean(axis=1)
    face_dist, face_near = cKDTree(ring).query(centroids, k=1)
    faces = faces[~((face_dist < 3.2) & (facial[face_near] > 0.4) & (face_h > border_h[face_near] - 0.15))]
    polygon = Polygon(ring)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    count = len(ring)
    base = len(vertices)
    vertices = np.vstack([vertices, skirt])
    wall = []
    for row in range(rows - 1):
        for index in range(count):
            nxt = (index + 1) % count
            a = base + row * count + index
            b = base + row * count + nxt
            c = base + (row + 1) * count + nxt
            d = base + (row + 1) * count + index
            wall.append((a, b, c))
            wall.append((a, c, d))
    wall = np.asarray(wall, dtype=np.int64)
    sample = vertices[wall[0]]
    if float(np.dot(np.cross(sample[1] - sample[0], sample[2] - sample[0]), outward[0] @ plane.T)) < 0:
        wall = wall[:, ::-1]
    cap, extra = _flat_cap(polygon, ring)
    parts = [faces, wall]
    if len(cap):
        cap_h = border_h
        cap_uv = ring + outward * (facial * -0.5)[:, None]
        cap_ring = origin + cap_uv @ plane.T + cap_h[:, None] * apical
        extra_base = len(vertices) + count
        extra_xyz = np.empty((0, 3))
        if len(extra):
            extra_h = cap_h[cKDTree(ring).query(extra, k=1)[1]]
            extra_xyz = origin + extra @ plane.T + extra_h[:, None] * apical
        vertices = np.vstack([vertices, cap_ring, extra_xyz]) if len(extra_xyz) else np.vstack([vertices, cap_ring])
        mapped = cap.copy()
        on_ring = cap < count
        mapped[on_ring] = len(vertices) - count - len(extra_xyz) + cap[on_ring]
        mapped[~on_ring] = extra_base + (cap[~on_ring] - count)
        probe = vertices[mapped[0]]
        if float(np.dot(np.cross(probe[1] - probe[0], probe[2] - probe[0]), apical)) < 0:
            mapped = mapped[:, ::-1]
        parts.append(mapped)
    return vertices, np.vstack(parts)


def _cap_grid(polygon, spacing=1.1):
    minx, miny, maxx, maxy = polygon.bounds
    xs = np.arange(minx + spacing * 0.5, maxx, spacing)
    ys = np.arange(miny + spacing * 0.5, maxy, spacing)
    if len(xs) == 0 or len(ys) == 0:
        return np.empty((0, 2))
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    inset = polygon.buffer(-1.6)
    if inset.is_empty:
        return np.empty((0, 2))
    return grid[contains_xy(inset, grid[:, 0], grid[:, 1])]


def _flat_cap(polygon, ring):
    """Triangulate the underside with interior points so it shades as one flat surface."""
    from scipy.spatial import Delaunay

    extra = _cap_grid(polygon)
    if len(extra) < 3:
        return np.empty((0, 3), dtype=np.int64), extra
    points = np.vstack([ring, extra])
    simplices = Delaunay(points).simplices
    centers = points[simplices].mean(axis=1)
    keep = contains_xy(polygon, centers[:, 0], centers[:, 1])
    return simplices[keep].astype(np.int64), extra


def _scanned_gingiva(vertices, faces, tooth_points, pins, apical, plane, origin):
    """The pink surface is the patient's gingiva. Teeth stay on the segmentation.

    The outer lip is brought to one height, then a short rounded wall and a
    flat horseshoe floor continue from that lip. The center stays open.
    """
    vertices, faces = _fill_gingiva_holes(vertices, faces, tooth_points)
    vertices = _fair(vertices, faces, tooth_points, np.zeros(len(vertices), dtype=bool))
    ids = np.unique(faces)
    uv = (vertices[ids] - origin) @ plane
    step = max(1, len(uv) // 6000)
    hull = concave_hull(MultiPoint(uv[::step]), ratio=0.35, allow_holes=False)
    if hull.geom_type != "Polygon":
        hull = max(hull.geoms, key=lambda item: item.area)
    hull = hull.buffer(0.8).buffer(-0.4)
    if hull.geom_type != "Polygon":
        hull = max(hull.geoms, key=lambda item: item.area)
    ring = _resample_ring(np.asarray(hull.exterior.coords[:-1], dtype=np.float64), 360)
    ring = 0.35 * ring + 0.65 * uv[cKDTree(uv).query(ring, k=1)[1]]
    ring[:, 0] = gaussian_filter1d(ring[:, 0], sigma=3.0, mode="wrap")
    ring[:, 1] = gaussian_filter1d(ring[:, 1], sigma=3.0, mode="wrap")
    # Cover scan that the smoothed outline rounded off, without kinking the ring.
    gum_uv = (vertices[np.unique(faces)] - origin) @ plane
    cover = Polygon(ring)
    if not cover.is_valid:
        cover = cover.buffer(0)
        if cover.geom_type != "Polygon":
            cover = max(cover.geoms, key=lambda item: item.area)
    tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    outward = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
    outside = ~contains_xy(cover, gum_uv[:, 0], gum_uv[:, 1])
    if cover.covers(Point(ring[0] + outward[0] * 0.4)):
        outward = -outward
    if int(outside.sum()) >= 8:
        _gap, slot = cKDTree(ring).query(gum_uv[outside], k=1)
        amount = np.clip(np.einsum("ij,ij->i", gum_uv[outside] - ring[slot], outward[slot]), 0.0, 2.2)
        extra = np.zeros(len(ring))
        np.maximum.at(extra, slot, amount + 0.3)
        extra = gaussian_filter1d(extra, sigma=5.0, mode="wrap")
        ring = ring + outward * extra[:, None]
    # Carry the rounded ends past the last molars. The facial outline stays put.
    tooth_uv_now = (tooth_points - origin) @ plane
    forward = _anterior_axis(tooth_uv_now)
    ring_proj = ring @ forward
    distal = ring_proj < np.percentile(ring_proj, 42)
    back = np.vstack([gum_uv, tooth_uv_now])
    back = back[back @ forward < np.percentile(ring_proj, 18) + 1.0]
    if len(back) >= 8:
        _gap, slot = cKDTree(ring).query(back, k=1)
        amount = np.clip(np.einsum("ij,ij->i", back - ring[slot], outward[slot]), 0.0, 3.2)
        extra = np.zeros(len(ring))
        np.maximum.at(extra, slot, amount + 0.45)
        extra = np.where(distal, extra, 0.0)
        extra = gaussian_filter1d(extra, sigma=4.0, mode="wrap")
        ring = ring + outward * extra[:, None]
    cloud = np.vstack([gum_uv, tooth_uv_now])
    stick = float(np.min(ring @ forward) - np.min(cloud @ forward))
    if stick > 0.4:
        span = np.percentile(ring @ forward, 28) - ring @ forward
        move = np.clip(span / max(float(span.max()), 1e-6), 0.0, 1.0) * (stick + 0.7)
        ring = ring - forward * move[:, None]
    height = (vertices - origin) @ apical
    point_uv = (vertices - origin) @ plane
    dist_tooth, _ = cKDTree(tooth_points).query(vertices, k=1)
    dist_ring, nearest = cKDTree(ring).query(point_uv, k=1)
    near_h = np.full(len(ring), np.nan)
    tree = cKDTree(point_uv)
    for index, group in enumerate(tree.query_ball_point(ring, r=3.5)):
        if len(group) >= 8:
            near_h[index] = np.percentile(height[group], 65)
    known = np.flatnonzero(np.isfinite(near_h))
    tooth_uv = (tooth_points - origin) @ plane
    tooth_h = (tooth_points - origin) @ apical
    tooth_tree = cKDTree(tooth_uv)
    local = np.full(len(ring), np.nan)
    for index, group in enumerate(tooth_tree.query_ball_point(ring, r=14.0)):
        if len(group) >= 12:
            local[index] = np.percentile(tooth_h[group], 88)
    known_local = np.flatnonzero(np.isfinite(local))
    if len(known_local) >= 30:
        extended = np.r_[known_local, known_local[:1] + len(ring)]
        local = np.interp(np.arange(len(ring)), extended, np.r_[local[known_local], local[known_local[0]]])
    else:
        local = np.full(len(ring), float(np.percentile(tooth_h, 90)))
    local = gaussian_filter1d(local, sigma=18, mode="wrap")
    if len(known) >= 30:
        extended = np.r_[known, known[:1] + len(ring)]
        surface = np.interp(np.arange(len(ring)), extended, np.r_[near_h[known], near_h[known[0]]])
    else:
        surface = local + 3.2
    surface = gaussian_filter1d(surface, sigma=12, mode="wrap")
    # Keep the scanned top. Only lift torn dips that sit clearly below the local gum.
    # A hard raise to one rim height is what made the old base look like a cylinder.
    natural_rim = gaussian_filter1d(surface, sigma=8, mode="wrap")
    shortfall = np.maximum(natural_rim[nearest] - height, 0.0)
    weight = (
        np.clip((dist_tooth - 1.8) / 2.6, 0.0, 1.0)
        * np.clip((3.6 - dist_ring) / 3.6, 0.0, 1.0)
        * np.clip((shortfall - 0.6) / 2.0, 0.0, 1.0)
    )
    weight[pins] = 0.0
    vertices = vertices + (0.55 * weight * shortfall)[:, None] * apical
    held = vertices.copy()
    edges = np.vstack(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]]]
    )
    matrix = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices), len(vertices)))
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    for _ in range(12):
        average = matrix @ vertices
        average /= np.maximum(degree, 1.0)[:, None]
        vertices = vertices + (0.28 * weight)[:, None] * (average - vertices)
        vertices[weight < 0.05] = held[weight < 0.05]
        vertices[pins] = held[pins]
    base_ring = ring.copy()
    base_ring[:, 0] = gaussian_filter1d(base_ring[:, 0], sigma=2.4, mode="wrap")
    base_ring[:, 1] = gaussian_filter1d(base_ring[:, 1], sigma=2.4, mode="wrap")
    vertices, faces, base_report = _scan_height_base(
        vertices, faces, tooth_points, pins, apical, plane, origin, base_ring
    )
    return vertices, faces, base_report


def _scan_height_base(vertices, faces, tooth_points, pins, apical, plane, origin, base_ring):
    """Solid base sized from the scan's own top-height range.

    The outer silhouette of the gingiva is sampled. Its lowest top and highest top
    set the base height. The wall starts on those top points and ends at a floor
    that high above the lowest, so the base is an extension of the scan — not an
    invented cylinder. The first strip reuses the snapped gingiva vertices so the
    join does not invent a second lip.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    count = len(base_ring)
    height = (vertices - origin) @ apical
    point_uv = (vertices - origin) @ plane
    dist_tooth, _ = cKDTree(tooth_points).query(vertices, k=1)
    gum_ids = np.unique(faces)
    outer = gum_ids[dist_tooth[gum_ids] > 1.8]
    if len(outer) < 80:
        outer = gum_ids[dist_tooth[gum_ids] > 1.0]
    if len(outer) < 40:
        outer = gum_ids
    outer_uv = point_uv[outer]
    _, nearest = cKDTree(outer_uv).query(base_ring, k=1)
    top_ids = outer[nearest].astype(np.int64)
    # Keep a unique cyclic ring: collapse consecutive duplicates from the snap.
    ordered = [int(top_ids[0])]
    for index in top_ids[1:]:
        if int(index) != ordered[-1]:
            ordered.append(int(index))
    if len(ordered) > 2 and ordered[-1] == ordered[0]:
        ordered.pop()
    # Resample back to `count` samples along the snapped polyline so the wall stays even.
    top_poly = vertices[np.asarray(ordered, dtype=np.int64)]
    top_uv = (top_poly - origin) @ plane
    top_uv = _resample_ring(top_uv, count)
    top_uv[:, 0] = gaussian_filter1d(top_uv[:, 0], sigma=2.0, mode="wrap")
    top_uv[:, 1] = gaussian_filter1d(top_uv[:, 1], sigma=2.0, mode="wrap")
    _, snap = cKDTree(point_uv[outer]).query(top_uv, k=1)
    top_ids = outer[snap].astype(np.int64)
    top_h = height[top_ids].astype(np.float64)
    top_h = gaussian_filter1d(top_h, sigma=10.0, mode="wrap")
    lowest = float(np.min(top_h))
    highest = float(np.max(top_h))
    raw_height = highest - lowest
    base_height = float(np.clip(raw_height, _BASE_HEIGHT_MIN_MM, _BASE_HEIGHT_MAX_MM))
    # Constant thickness that follows the scan top — not a flat cylinder cut.
    floor_h = top_h + base_height
    floor_h = gaussian_filter1d(floor_h, sigma=6.0, mode="wrap")
    # Soft outward roll — more gingiva than a hard corner.
    polygon = Polygon(top_uv)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
        if polygon.geom_type != "Polygon":
            polygon = max(polygon.geoms, key=lambda item: item.area)
    tangent = np.roll(top_uv, -1, axis=0) - np.roll(top_uv, 1, axis=0)
    outward = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
    outward[:, 0] = gaussian_filter1d(outward[:, 0], sigma=10, mode="wrap")
    outward[:, 1] = gaussian_filter1d(outward[:, 1], sigma=10, mode="wrap")
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
    probe = top_uv[len(top_uv) // 3] + outward[len(top_uv) // 3] * 0.5
    if polygon.covers(Point(probe)):
        outward = -outward
    rows = 18
    stations = np.linspace(0.0, 1.0, rows)
    # Quarter-round drop plus a gentle belly so the wall reads as soft tissue.
    drop = 1.0 - np.cos(stations * np.pi / 2.0)
    roll = 1.55 * np.sin(stations * np.pi / 2.0) ** 1.1
    belly = 0.45 * np.sin(stations * np.pi) ** 1.35
    strips = []
    # Row 0: exact scanned top vertices — shared indices, zero motion.
    strips.append(top_ids.copy())
    new_points = []
    for station, fall, offset, puff in zip(stations[1:], drop[1:], roll[1:], belly[1:]):
        column = top_h + (floor_h - top_h) * fall
        column = gaussian_filter1d(column, sigma=2.5, mode="wrap")
        uv = top_uv + outward * (offset + puff)
        new_points.append(origin + uv @ plane.T + column[:, None] * apical)
    new_points = np.vstack(new_points) if new_points else np.zeros((0, 3))
    base = len(vertices)
    if len(new_points):
        vertices = np.vstack([vertices, new_points])
    # Index map: row 0 uses shared top_ids; later rows use the appended block.
    def row_index(row: int, index: int) -> int:
        if row == 0:
            return int(top_ids[index])
        return base + (row - 1) * count + index

    wall = []
    for row in range(rows - 1):
        for index in range(count):
            nxt = (index + 1) % count
            a, b = row_index(row, index), row_index(row, nxt)
            c, d = row_index(row + 1, nxt), row_index(row + 1, index)
            wall.append((a, d, c))
            wall.append((a, c, b))
    bottom_uv = top_uv + outward * float(roll[-1] + belly[-1])
    bottom_h = floor_h.copy()
    bottom_polygon = Polygon(bottom_uv)
    if not bottom_polygon.is_valid:
        bottom_polygon = bottom_polygon.buffer(0)
        if bottom_polygon.geom_type != "Polygon":
            bottom_polygon = max(bottom_polygon.geoms, key=lambda item: item.area)
    cap, extra = _flat_cap(bottom_polygon, bottom_uv)
    parts = [faces, np.asarray(wall, dtype=np.int64)]
    if len(cap):
        extra_base = len(vertices)
        if len(extra):
            slot = cKDTree(bottom_uv).query(extra, k=1)[1]
            vertices = np.vstack(
                [vertices, origin + extra @ plane.T + bottom_h[slot][:, None] * apical]
            )
        mapped = np.empty_like(cap)
        for face_i in range(len(cap)):
            for corner in range(3):
                value = int(cap[face_i, corner])
                if value < count:
                    mapped[face_i, corner] = row_index(rows - 1, value)
                else:
                    mapped[face_i, corner] = extra_base + (value - count)
        probe_tri = vertices[mapped[0]]
        if float(np.dot(np.cross(probe_tri[1] - probe_tri[0], probe_tri[2] - probe_tri[0]), apical)) < 0:
            mapped = mapped[:, ::-1]
        parts.append(mapped)
    report = {
        "lowest_top_mm": round(lowest, 3),
        "highest_top_mm": round(highest, 3),
        "raw_height_mm": round(raw_height, 3),
        "base_height_mm": round(base_height, 3),
        "floor_follow_scan": True,
        "clamped": bool(raw_height > _BASE_HEIGHT_MAX_MM or raw_height < _BASE_HEIGHT_MIN_MM),
        "wall_rows": rows,
        "shared_top_vertices": int(len(np.unique(top_ids))),
    }
    return vertices, np.vstack(parts), report



def build_patient_gingiva(vertices, faces, instances, semantic) -> PatientGingiva:
    """Build one arch. Tooth vertices and the 0.85 mm neck band are copied back exactly."""
    original = np.asarray(vertices, dtype=np.float64).copy()
    faces = np.asarray(faces, dtype=np.int64)
    instances = np.asarray(instances)
    semantic = np.asarray(semantic)
    tooth = (semantic > 0) & (instances > 0)
    if not tooth.any():
        raise ValueError("No segmented tooth faces")
    tooth_faces = faces[tooth]
    tooth_ids = np.unique(tooth_faces)
    pins = np.zeros(len(original), dtype=bool)
    pins[tooth_ids] = True
    gum_faces = _keep_gingiva(faces[~tooth], pins)
    smoothed = _fair(original, gum_faces, original[tooth_ids], pins)
    smoothed[pins] = original[pins]
    apical, plane = _arch_axes(smoothed, faces, np.where(tooth, instances, 0), ~tooth)
    origin = smoothed[np.unique(gum_faces)].mean(0)
    closed, closed_faces, base_report = _scanned_gingiva(
        smoothed, gum_faces, original[tooth_ids], pins, apical, plane, origin
    )
    distance, _ = cKDTree(original[tooth_ids]).query(original, k=1)
    protected = np.flatnonzero((distance < PROTECTION_MM) | pins)
    closed[protected] = original[protected]
    tooth_deviation = float(np.max(np.abs(closed[tooth_ids] - original[tooth_ids])))
    band_deviation = float(np.max(np.abs(closed[protected] - original[protected])))
    forward = _anterior_axis((original[tooth_ids] - origin) @ plane)
    anterior = plane @ forward
    anterior = anterior - apical * float(np.dot(anterior, apical))
    anterior = anterior / np.linalg.norm(anterior)
    report = {
        "method": METHOD,
        "protection_mm": PROTECTION_MM,
        "tooth_deviation_mm": tooth_deviation,
        "cervical_band_deviation_mm": band_deviation,
        "tooth_face_count": int(len(tooth_faces)),
        "gingiva_face_count": int(len(closed_faces)),
        "base": base_report,
        "presentation_only": True,
        "manufacturing_ready": False,
        "clinical_validation": "NOT_ESTABLISHED",
    }
    if tooth_deviation != 0.0 or band_deviation != 0.0:
        raise RuntimeError(f"Protection band moved: {report}")
    report["audit"] = audit_gingiva(closed, closed_faces, original, tooth_faces, protected)
    return PatientGingiva(
        vertices=closed,
        faces=closed_faces,
        tooth_faces=tooth_faces,
        apical=np.asarray(apical, dtype=np.float64),
        anterior=np.asarray(anterior, dtype=np.float64),
        report=report,
    )


def _relieve_nonmanifold(vertices, faces):
    """Clone the extra side of a crowded edge. The third corner stays attached."""
    vertices = [row.copy() for row in np.asarray(vertices, dtype=np.float64)]
    faces = np.asarray(faces, dtype=np.int64).copy()
    for _ in range(6):
        edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=2)
        flat = edges.reshape(-1, 2)
        owner = np.repeat(np.arange(len(faces)), 3)
        _, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
        if int(counts.max()) <= 2:
            break
        groups: dict[int, list[int]] = {}
        for slot, edge_id in enumerate(inverse):
            if counts[edge_id] > 2:
                groups.setdefault(int(edge_id), []).append(int(owner[slot]))
        changed = False
        for edge_id, face_ids in groups.items():
            edge = flat[int(np.flatnonzero(inverse == edge_id)[0])]
            for face_id in face_ids[2:]:
                for corner in range(3):
                    if faces[face_id, corner] in edge:
                        vertices.append(vertices[int(faces[face_id, corner])].copy())
                        faces[face_id, corner] = len(vertices) - 1
                        changed = True
        if not changed:
            break
    return np.asarray(vertices, dtype=np.float64), faces


def audit_gingiva(vertices, faces, source_vertices, tooth_faces, protected_ids) -> dict:
    """Report topology honestly. Open cervical sockets are expected and are not watertight."""
    from collections import Counter

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    count_hist = Counter(int(c) for c in counts)
    boundary = int(count_hist.get(1, 0))
    nonmanifold = int(sum(n for c, n in count_hist.items() if c > 2))
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    degenerate = int(np.count_nonzero(areas <= 1e-12))
    order = np.sort(faces, axis=1)
    _, dup = np.unique(order, axis=0, return_counts=True)
    duplicate = int(np.count_nonzero(dup > 1))
    used = np.unique(faces)
    adjacency = csr_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(len(vertices), len(vertices)),
    )
    components, labels = connected_components(adjacency, directed=False)
    present = len(np.unique(labels[used]))
    self_hits = None
    try:
        from engines.reconstruction.gingiva_presentation import to_mesh
        import meshlib.mrmeshpy as mr

        self_hits = int(len(mr.findSelfCollidingTriangles(to_mesh(vertices, faces), touchIsIntersection=False)))
    except Exception as error:  # noqa: BLE001
        self_hits = f"unavailable:{type(error).__name__}"
    protected = np.asarray(protected_ids, dtype=np.int64)
    protected = protected[protected < len(source_vertices)]
    band = float(np.max(np.abs(vertices[protected] - source_vertices[protected]))) if len(protected) else 0.0
    return {
        "connected_components": int(present),
        "boundary_edges": boundary,
        "watertight": boundary == 0 and nonmanifold == 0 and present == 1,
        "nonmanifold_edges": nonmanifold,
        "degenerate_faces": degenerate,
        "duplicate_faces": duplicate,
        "self_intersection_pairs": self_hits,
        "protected_band_deviation_mm": band,
        "tooth_faces_separate": int(len(tooth_faces)),
        "manufacturing_ready": False,
        "clinical_validation": "NOT_ESTABLISHED",
    }


def close_cervical_cracks(vertices: np.ndarray, gingiva_faces: np.ndarray, tooth_faces: np.ndarray):
    """Fill combined-mesh cracks of at most 80 edges.

    Tooth faces and every existing vertex stay put. The wall lip and the scan
    border are not stitched: a straight join between those two loops cuts the
    scalloped gingiva and the cervical tooth surface. Fills that create a new
    self-intersection are discarded.
    """
    from engines.reconstruction.gingiva_presentation import to_mesh
    import meshlib.mrmeshnumpy as mn
    import meshlib.mrmeshpy as mr

    vertices = np.asarray(vertices, dtype=np.float64)
    gingiva_faces = np.asarray(gingiva_faces, dtype=np.int64)
    tooth_faces = np.asarray(tooth_faces, dtype=np.int64)
    combined = np.vstack([gingiva_faces, tooth_faces])
    mesh = to_mesh(vertices, combined)
    before_vertices = mn.getNumpyVerts(mesh).copy()
    before_faces = int(mesh.topology.numValidFaces())
    before_hits = {(int(pair.aFace.get()), int(pair.bFace.get())) for pair in mr.findSelfCollidingTriangles(mesh, touchIsIntersection=False)}
    filled_holes = []
    skipped = []
    for hole in mr.findRightBoundary(mesh.topology):
        size = int(hole.size())
        if size > 80:
            skipped.append(size)
            continue
        params = mr.FillHoleParams()
        params.metric = mr.getMinTriAngleMetric(mesh)
        params.smoothBd = False
        mr.fillHole(mesh, hole[0], params)
        filled_holes.append(size)
    after_vertices = mn.getNumpyVerts(mesh)
    if len(after_vertices) != len(before_vertices) or float(np.max(np.abs(after_vertices - before_vertices))) != 0.0:
        raise RuntimeError("Crack fill moved or added vertices")
    faces = mn.getNumpyFaces(mesh.topology).astype(np.int64)
    hits = mr.findSelfCollidingTriangles(mesh, touchIsIntersection=False)
    offending = set()
    for pair in hits:
        for face_id in (int(pair.aFace.get()), int(pair.bFace.get())):
            if face_id >= before_faces:
                offending.add(face_id)
    kept = np.asarray([faces[index] for index in range(before_faces, len(faces)) if index not in offending], dtype=np.int64)
    if len(kept) == 0:
        kept = np.zeros((0, 3), dtype=np.int64)
    gingiva_out = np.vstack([gingiva_faces, kept]) if len(kept) else gingiva_faces
    combined_out = np.vstack([gingiva_out, tooth_faces])
    return vertices, gingiva_out, combined_out, {
        "filled_hole_edges": filled_holes,
        "left_open_hole_edges": skipped,
        "crack_faces_kept": int(len(kept)),
        "crack_faces_rejected": int(len(offending)),
        "self_intersections_before": int(len(before_hits)),
        "wall_border_unstitched": True,
        "reason": "A ruled join from the wall lip to the scan border intersects the scalloped gingiva and cervical tooth surface.",
    }

