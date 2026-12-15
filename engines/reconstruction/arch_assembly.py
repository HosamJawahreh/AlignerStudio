"""Crown-preserving Screen 2 assembly on the original scan connectivity."""

from __future__ import annotations

from dataclasses import dataclass

import igl
import meshlib.mrmeshnumpy as mn
import meshlib.mrmeshpy as mr
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely import LineString, Point, Polygon, constrained_delaunay_triangles, make_valid
from shapely.validation import explain_validity

from engines.reconstruction.gingiva_presentation import to_mesh
from engines.reconstruction.mesh_integrity import audit_mesh


class GingivaBaseAssembler:
    """Boolean-union two already closed, indexed design solids; fail closed otherwise."""

    @staticmethod
    def assemble(
        gingiva_vertices,
        gingiva_faces,
        base_vertices,
        base_faces,
        *,
        tooth_vertices,
        tooth_faces,
    ):
        gv, gf = np.asarray(gingiva_vertices, float), np.asarray(gingiva_faces, np.int64)
        bv, bf = np.asarray(base_vertices, float), np.asarray(base_faces, np.int64)
        for name, vertices, faces in (("gingiva", gv, gf), ("base", bv, bf)):
            audit = audit_mesh(vertices, faces)
            if not audit["watertight_topology"] or audit["connected_component_count"] != 1:
                raise ValueError(f"{name} Boolean operand must be one closed component: {audit}")
        a, b = to_mesh(gv, gf), to_mesh(bv, bf)
        result = mr.boolean(a, b, mr.BooleanOperation.Union, mr.AffineXf3f())
        mesh = result.mesh
        out_v = mn.getNumpyVerts(mesh).astype(float)
        out_f = mn.getNumpyFaces(mesh.topology).astype(np.int64)
        report = audit_mesh(out_v, out_f)
        if not report["watertight_topology"] or report["connected_component_count"] != 1:
            raise ValueError(f"gingiva/base union failed closed-shell gates: {report}")
        tooth = to_mesh(np.asarray(tooth_vertices, float), np.asarray(tooth_faces, np.int64))
        if mr.findCollidingTriangles(mesh, tooth, touchIsIntersection=False).size():
            raise ValueError("gingiva/base union intersects protected tooth geometry")
        return out_v, out_f, report


@dataclass
class Assembly:
    vertices: np.ndarray
    faces: np.ndarray
    source_faces: np.ndarray
    regions: np.ndarray
    report: dict
    gingiva_design: dict | None = None


TOOTH, OBSERVED, UNCERTAIN, TRANSITION, BASE_WALL, BASE_FLOOR = range(6)


def _clip(vertices, faces, field):
    """Clip against a vertex scalar. Adjacent triangles reuse the very same edge vertex."""
    keep = field[faces] <= 0
    whole = np.all(keep, axis=1)
    parents = list(np.flatnonzero(whole))
    triangles = list(faces[whole])
    points = list(vertices)
    cuts = {}
    for parent in np.flatnonzero(np.any(keep, axis=1) & ~whole):
        polygon = []
        face = faces[parent]
        for a, b in zip(face, np.roll(face, -1), strict=True):
            if field[a] <= 0:
                polygon.append(a)
            if (field[a] <= 0) == (field[b] <= 0):
                continue
            key = (min(a, b), max(a, b))
            if key not in cuts:
                t = field[a] / (field[a] - field[b])
                if t <= 1e-6 or t >= 1 - 1e-6:
                    cuts[key] = a if t < 0.5 else b
                else:
                    cuts[key] = len(points)
                    points.append(vertices[a] + t * (vertices[b] - vertices[a]))
            polygon.append(cuts[key])
        polygon = list(dict.fromkeys(polygon))
        for j in range(1, len(polygon) - 1):
            triangles.append([polygon[0], polygon[j], polygon[j + 1]])
            parents.append(parent)
    ids, indexed = np.unique(triangles, return_inverse=True)
    return np.asarray(points)[ids], indexed.reshape(-1, 3), np.array(parents), ids


def _arch_axes(v, f, tooth, gum):
    centers = np.array([v[np.unique(f[tooth == i])].mean(0) for i in np.unique(tooth[tooth > 0])])
    if len(centers) < 3:
        raise ValueError("At least three non-collinear crowns must define the arch frame")
    _, scale, axes = np.linalg.svd(centers - centers.mean(0), full_matrices=False)
    if scale[1] < 1e-5:
        raise ValueError("Ambiguous arch frame")
    n = axes[-1]
    direction = (v[np.unique(f[gum])].mean(0) - centers.mean(0)) @ n
    if abs(direction) < 1e-6:
        raise ValueError("Ambiguous basal direction")
    n = n * np.sign(direction)
    return n, np.column_stack([axes[0], np.cross(n, axes[0])])


def _floor(uv):
    polygon = Polygon(uv)
    if not polygon.is_valid or polygon.area < 1:
        raise ValueError(f"Projected basal perimeter is invalid: {explain_validity(polygon)}")
    keys = {tuple(p): i for i, p in enumerate(uv)}
    triangles = []
    for tri in constrained_delaunay_triangles(polygon).geoms:
        ids = [keys[tuple(p)] for p in list(tri.exterior.coords)[:3]]
        a, b, c = uv[ids]
        if (b[0] - a[0]) * (c[1] - a[1]) < (b[1] - a[1]) * (c[0] - a[0]):
            ids.reverse()
        triangles.append(ids)
    return np.array(triangles)


def _isotonic_increasing(values):
    """Pool adjacent violators, retaining one value for every input sample."""
    blocks = []
    for index, value in enumerate(np.asarray(values, dtype=np.float64)):
        blocks.append([index, index + 1, 1, float(value)])
        while len(blocks) > 1 and blocks[-2][3] > blocks[-1][3]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left[2] + right[2]
            mean = (left[2] * left[3] + right[2] * right[3]) / weight
            blocks.append([left[0], right[1], weight, mean])
    result = np.empty(len(values), dtype=np.float64)
    for start, stop, _weight, mean in blocks:
        result[start:stop] = mean
    return result


def _simple_perimeter(points):
    """Return a simple, equally sized perimeter for lofting and its repair evidence."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Projected basal perimeter must contain at least three 2D points")
    if not np.isfinite(points).all():
        raise ValueError("Projected basal perimeter contains non-finite coordinates")

    polygon = Polygon(points)
    duplicate_count = len(points) - len(np.unique(points, axis=0))
    report = {
        "input_point_count": int(len(points)),
        "input_duplicate_point_count": int(duplicate_count),
        "input_valid": bool(polygon.is_valid),
        "input_validity_reason": explain_validity(polygon),
        "repair_method": "none",
        "discarded_component_count": 0,
        "discarded_component_area": 0.0,
    }
    if polygon.is_valid and duplicate_count == 0:
        return points, report

    repaired = make_valid(polygon)
    parts = [
        item
        for item in getattr(repaired, "geoms", (repaired,))
        if item.geom_type == "Polygon" and not item.is_empty and item.area > 0
    ]
    if not parts:
        raise ValueError(
            f"Projected basal perimeter could not be polygonized: {explain_validity(polygon)}"
        )
    selected = max(parts, key=lambda item: item.area)
    hole_count = len(selected.interiors)
    selected_area = float(selected.area)
    filled_interior_area = 0.0
    if hole_count:
        exterior_polygon = Polygon(selected.exterior)
        filled_interior_area = float(exterior_polygon.area - selected.area)
        selected = exterior_polygon
    if not selected.is_valid:
        raise ValueError("Projected basal perimeter repair did not produce a valid polygon")
    if selected.area < 1:
        raise ValueError("Repaired projected basal perimeter area is too small")

    exterior = np.asarray(selected.exterior.coords[:-1], dtype=np.float64)
    boundary = LineString(np.vstack([exterior, exterior[0]]))
    if boundary.length <= 1e-9:
        raise ValueError("Repaired projected basal perimeter has zero length")

    projected = np.asarray(
        [boundary.project(Point(point)) for point in points], dtype=np.float64
    )
    unwrapped = np.unwrap(projected * (2 * np.pi / boundary.length))
    progress = unwrapped * (boundary.length / (2 * np.pi))
    direction = 1.0 if progress[-1] >= progress[0] else -1.0
    progress = direction * (progress - progress[0])
    float32_step = (
        np.finfo(np.float32).eps
        * max(float(np.max(np.abs(points))), 1.0)
        * 4
    )
    minimum_step = max(boundary.length * 1e-7, float32_step)
    index = np.arange(len(points), dtype=np.float64)
    progress = _isotonic_increasing(progress - index * minimum_step) + index * minimum_step
    distances = np.mod(projected[0] + direction * progress, boundary.length)
    target = np.asarray(
        [boundary.interpolate(float(distance)).coords[0] for distance in distances],
        dtype=np.float64,
    )
    sampling_method = "ordered_projection"
    if len(np.unique(target, axis=0)) != len(target) or not Polygon(target).is_valid:
        start = boundary.project(Point(points[0]))
        offsets = np.arange(len(points), dtype=np.float64) * (
            boundary.length / len(points)
        )
        candidates = []
        for fallback_direction in (1.0, -1.0):
            fallback_distances = np.mod(
                start + fallback_direction * offsets, boundary.length
            )
            candidate = np.asarray(
                [
                    boundary.interpolate(float(distance)).coords[0]
                    for distance in fallback_distances
                ],
                dtype=np.float64,
            )
            compared = min(len(points), 33)
            score = float(
                np.sum((candidate[1:compared] - points[1:compared]) ** 2)
            )
            candidates.append((score, candidate))
        target = min(candidates, key=lambda item: item[0])[1]
        sampling_method = "uniform_boundary_fallback"
    if len(np.unique(target, axis=0)) != len(target) or not Polygon(target).is_valid:
        raise ValueError("Repaired projected basal perimeter sampling is not simple")

    report.update(
        repair_method="shapely_make_valid_largest_polygon_resampled",
        sampling_method=sampling_method,
        discarded_component_count=len(parts) - 1,
        discarded_component_area=float(sum(item.area for item in parts) - selected_area),
        filled_interior_ring_count=hole_count,
        filled_interior_area=filled_interior_area,
        repaired_area=float(selected.area),
    )
    return target, report


def _loft(v, ring, normal, plane, depth):
    """Continue the source rim to an arclength-smoothed perimeter, with a planar floor."""
    p = v[ring]
    uv = p @ plane
    lengths = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
    arc = np.r_[0.0, lengths.cumsum()]
    steps = max(32, int(np.ceil(arc[-1] / 0.3)))
    uniform = np.linspace(0.0, arc[-1], steps, endpoint=False)
    path = np.vstack([uv, uv[0]])
    samples = np.column_stack([np.interp(uniform, arc, col) for col in path.T])
    smooth = gaussian_filter1d(samples, 1.7 / (arc[-1] / steps), axis=0, mode="wrap")
    target = np.column_stack(
        [np.interp(arc[:-1], uniform, col, period=arc[-1]) for col in smooth.T]
    )
    target, perimeter_report = _simple_perimeter(target)
    top = (v @ normal).max() + 0.8
    next_ids = ring
    vertices, faces, regions = [v], [], []
    total = len(v)
    for t, z, region in [
        (0.4, 0.28, TRANSITION),
        (0.8, 0.63, TRANSITION),
        (1.0, 1.0, TRANSITION),
        (1.0, 1.0, BASE_WALL),
    ]:
        heights = (1 - z) * (p @ normal) + z * top
        if region == BASE_WALL:
            heights += depth
        coords = ((1 - t) * uv + t * target) @ plane.T + heights[:, None] * normal
        current = np.arange(total, total + len(ring))
        total += len(current)
        a, b = next_ids, np.roll(next_ids, -1)
        c, d = current, np.roll(current, -1)
        faces.extend([np.c_[b, a, c], np.c_[b, c, d]])
        regions.extend([np.full(len(ring) * 2, region)])
        vertices.append(coords)
        next_ids = current
    cap = next_ids[_floor(target)]
    faces.append(cap)
    regions.append(np.full(len(cap), BASE_FLOOR))
    return (
        np.vstack(vertices),
        np.vstack(faces),
        np.concatenate(regions),
        top,
        perimeter_report,
    )


def _collisions(v, f):
    mesh = to_mesh(v, f)
    if mesh.topology.numValidFaces() != len(f):
        raise ValueError("MeshLib did not preserve every assembly face")
    return np.array(
        [
            (int(p.aFace), int(p.bFace))
            for p in mr.findSelfCollidingTriangles(mesh, touchIsIntersection=False)
        ],
        dtype=np.int64,
    ).reshape(-1, 2)


def _repair(v, f, parents, regions, normal, top, depth):
    """Only accept local surgery if all protected triangles survive it verbatim."""
    hits = _collisions(v, f)
    initial = len(hits)
    history = []
    crown = regions == TOOTH
    crossings = hits[np.any(crown[hits], axis=1)]
    if len(crossings):
        # Give crossing skirt faces room at a distal undercut. Choose the side
        # from measured intersections and reject a shift unless collisions decrease.
        hard = np.unique(crossings[crown[crossings]])
        soft = np.unique(crossings[~crown[crossings]])
        tri = v[f[hard]]
        directions = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.any(np.linalg.norm(directions, axis=1) <= 1e-12):
            raise ValueError("Intersecting protected tooth face is degenerate")
        base_regions = np.isin(regions, [BASE_WALL, BASE_FLOOR])
        free = np.setdiff1d(
            np.unique(f[(parents < 0) & (regions == TRANSITION)]),
            np.unique(f[(parents >= 0) | base_regions]),
        )
        impacted = np.intersect1d(np.unique(f[soft]), free)
        if len(impacted):
            distances = cKDTree(v[impacted]).query(v[free])[0]
            nearest = cKDTree(tri.mean(1)).query(v[free])[1]
            direction = directions[nearest]
            direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-12)
            weights = np.exp(-0.5 * (distances / 1.5) ** 2)
            weights[distances > 4.5] = 0
            best = (int(np.any(crown[crossings], axis=1).sum()), len(hits))
            original = v
            for sign in (-1.0, 1.0):
                candidate = original.copy()
                candidate[free] += sign * weights[:, None] * direction
                trial = _collisions(candidate, f)
                score = (int(np.any(crown[trial], axis=1).sum()), len(trial))
                if score[0] <= best[0] and score[1] <= best[1] and score != best:
                    v, hits, best = candidate, trial, score
            history.append(dict(stage="skirt_clearance", remaining=len(hits),
                                crown_pairs=int(np.any(crown[hits], axis=1).sum())))
    if len(hits):
        protected_vertices = np.unique(f[crown])
        floor_vertices = np.unique(f[regions == BASE_FLOOR])
        fixed = np.zeros(len(v), dtype=bool)
        fixed[protected_vertices] = True
        fixed[floor_vertices] = True
        start = v.copy()
        for attempt in range(4):
            movable = np.zeros(len(v), dtype=bool)
            movable[np.unique(f[hits].reshape(-1))] = True
            movable[fixed] = False
            if not movable.any():
                break
            old_crown = int(np.any(crown[hits], axis=1).sum())
            mesh = to_mesh(v, f)
            settings = mr.MeshRelaxParams()
            settings.region = mn.vertBitSetFromBools(movable)
            settings.iterations = 8
            settings.force = 0.45
            settings.limitNearInitial = True
            settings.maxInitialDist = 0.35
            mr.relax(mesh, settings)
            candidate = mn.getNumpyVerts(mesh).astype(float)
            delta = candidate - start
            length = np.linalg.norm(delta, axis=1)
            over = length > 0.5
            candidate[over] = start[over] + delta[over] * (0.5 / length[over])[:, None]
            candidate[fixed] = start[fixed]
            trial = _collisions(candidate, f)
            new_crown = int(np.any(crown[trial], axis=1).sum())
            if new_crown > old_crown or len(trial) > len(hits) or (
                new_crown == old_crown and len(trial) == len(hits)
            ):
                history.append(dict(stage="soft_tissue_relax_rejected", attempt=attempt + 1,
                                    remaining=len(trial), crown_pairs=new_crown))
                break
            v, hits = candidate, trial
            history.append(dict(stage="soft_tissue_relax", attempt=attempt + 1,
                                remaining=len(hits), crown_pairs=new_crown))
            if not len(hits):
                break
    if len(hits):
        mesh = to_mesh(v, f)
        settings = mr.SelfIntersections.Settings()
        settings.method = mr.FixSelfIntersectionMethod.CutAndFill
        settings.subdivideEdgeLen = np.finfo(np.float32).max
        settings.touchIsIntersection = False
        for _ in range(3):
            mr.localFixSelfIntersections(mesh, settings)
            remaining = len(mr.findSelfCollidingTriangles(mesh, touchIsIntersection=False))
            history.append(dict(stage="local_cut_and_fill", remaining=remaining))
            if remaining == 0:
                break
        slots = mn.getNumpyFaces(mesh.topology)
        valid = np.fromiter((int(i) for i in mesh.topology.getValidFaces()), dtype=np.int64)
        repaired = slots[valid].astype(np.int64)
        points = mn.getNumpyVerts(mesh).astype(float)

        # Reuse a source face ID only on exact (orientation-preserving) index equality.
        def oriented(face):
            a, b, c = map(int, face)
            return min((a, b, c), (b, c, a), (c, a, b))

        original = {oriented(face): i for i, face in enumerate(f)}
        mapped = np.array([original.get(oriented(face), -1) for face in repaired])
        protected = np.unique(f[crown])
        protected_faces_kept = bool(np.all(np.isin(np.flatnonzero(crown), mapped)))
        protected_points_exact = bool(np.array_equal(points[protected], v[protected]))
        unique_mapping = bool(len(np.unique(mapped[mapped >= 0])) == np.sum(mapped >= 0))
        if protected_faces_kept and protected_points_exact and len(repaired) and unique_mapping:
            on_floor = np.min(points[repaired] @ normal, axis=1) >= top + depth - 1e-4
            regions = np.where(
                mapped >= 0,
                regions[mapped],
                np.where(on_floor, BASE_FLOOR, TRANSITION),
            )
            parents = np.where(mapped >= 0, parents[mapped], -1)
            v, f = points, repaired
        else:
            history.append(dict(
                stage="local_repair_rejected_protected_geometry",
                protected_faces_kept=protected_faces_kept,
                protected_points_exact=protected_points_exact,
                unique_mapping=unique_mapping,
                missing_protected_faces=int(np.count_nonzero(~np.isin(np.flatnonzero(crown), mapped))),
                changed_protected_vertices=int(np.count_nonzero(np.any(points[protected] != v[protected], axis=1))),
            ))
    return v, f, parents, regions, dict(initial_pairs=initial, steps=history)


def build_arch(
    vertices,
    faces,
    instances,
    semantic,
    *,
    arch,
    depth=8.0,
    tissue_band=3.4,
    source_sha256="bound-to-current-screen2-source",
):
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    instances = np.asarray(instances)
    semantic = np.asarray(semantic)
    if arch not in {"upper", "lower"}:
        raise ValueError("Arch must be upper or lower")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f):
        raise ValueError("Source scan must contain indexed triangles")
    if instances.shape != (len(f),) or semantic.shape != (len(f),):
        raise ValueError("Frozen labels must map one-to-one to the source face order")
    if not np.isfinite(v).all() or np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("Source mesh has non-finite vertices or invalid face indices")
    tooth = np.where((semantic > 0) & (instances > 0), instances, 0)
    gum = (semantic == 0) & (instances == 0)
    if not gum.any() or not tooth.any() or not np.isfinite(depth) or depth <= 0:
        raise ValueError("Missing tooth or gingiva support or invalid base depth")
    # Run the existing cervical/papilla generator on each arch. Keep its open patch
    # as a separately provenance-bound layer; the closed S7.6 shell remains unchanged
    # until the patch/base interface passes the assembler's topology gates.
    gingiva_design = None
    design_failures = []
    try:
        from engines.reconstruction.gingiva_design import (
            GingivaDesignError,
            extract_cervical_margin,
            generate_gingiva_design,
        )
        from engines.reconstruction.tooth_constrained_gingiva import (
            extract_source_bound_tooth_meshes,
        )

        source_teeth, _ = extract_source_bound_tooth_meshes(v, f, semantic, instances, arch=arch)
        valid_teeth = []
        for item in source_teeth:
            try:
                loop = extract_cervical_margin(item["vertices"], item["faces"])
                valid_teeth.append({**item, "cervical_boundary_vertex_ids": loop})
            except GingivaDesignError as exc:
                design_failures.append({"tooth_ref": item["tooth_ref"], "reason": str(exc)})
        if len(valid_teeth) >= 2:
            gum_face_ids = np.flatnonzero(gum)
            gum_vertex_ids = np.unique(f[gum_face_ids])
            local = np.full(len(v), -1, dtype=np.int64)
            local[gum_vertex_ids] = np.arange(len(gum_vertex_ids))
            gingiva_design = generate_gingiva_design(
                valid_teeth, v[gum_vertex_ids], protected_teeth=source_teeth,
                observed_faces=local[f[gum_face_ids]],
                observed_source_vertex_ids=gum_vertex_ids, source_face_ids=gum_face_ids,
                arch=arch, source_sha256=source_sha256,
            )
    except (ValueError, RuntimeError) as exc:
        design_failures.append({"tooth_ref": None, "reason": str(exc)})
    protected = np.unique(f[tooth > 0])
    normal, plane = _arch_axes(v, f, tooth, gum)
    field = cKDTree(v[protected]).query(v)[0] - tissue_band
    points, top_faces, parents, source_ids = _clip(v, f, field)
    clipped_source_faces = np.unique(parents)
    detached_source_faces = np.empty(0, dtype=np.int64)
    count, labels = connected_components(igl.facet_adjacency_matrix(top_faces))
    attached = np.isin(labels, np.unique(labels[tooth[parents] > 0]))
    if not np.all(attached):
        if not np.all(gum[parents[~attached]]):
            raise ValueError("Detached segment has ambiguous or protected source faces")
        detached_source_faces = np.setdiff1d(clipped_source_faces, np.unique(parents[attached]))
        parents = parents[attached]
        ids, top_faces = np.unique(top_faces[attached], return_inverse=True)
        top_faces = top_faces.reshape(-1, 3)
        points, source_ids = points[ids], source_ids[ids]
    loops = sorted(igl.boundary_loop_all(top_faces), key=len, reverse=True)
    if not loops:
        raise ValueError("Scan has no supported trim perimeter")
    ring = np.array(loops[0])
    out, extension, generated, top, perimeter_report = _loft(
        points, ring, normal, plane, depth
    )
    categories = np.where(tooth[parents] > 0, TOOTH, np.where(gum[parents], OBSERVED, UNCERTAIN))
    regions = np.r_[categories, generated]
    out_faces = np.vstack([top_faces, extension])
    source_faces = np.r_[parents, np.full(len(extension), -1)]
    # Fair the new skirt together with its soft-tissue seam. Freeze crown vertices,
    # enamel-adjacent anatomy and the planar base. Retain every source parent ID.
    adj = igl.adjacency_matrix(out_faces).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    allowed = np.ones(len(out), dtype=bool)
    distance = cKDTree(v[protected]).query(points)[0]
    allowed[: len(points)] = distance > 1.0
    allowed[np.unique(out_faces[np.isin(regions, [BASE_WALL, BASE_FLOOR])])] = False
    origin = out.copy()
    for _ in range(45):
        displacement = (adj @ out) / degree[:, None] - out
        out[allowed] += 0.45 * displacement[allowed]
    moved = np.any(np.linalg.norm(out[top_faces] - origin[top_faces], axis=2) > 1e-7, axis=1)
    regions[np.flatnonzero(moved & (categories == OBSERVED))] = TRANSITION
    out = out.astype(np.float32).astype(float)
    out, out_faces, source_faces, regions, repair = _repair(
        out, out_faces, source_faces, regions, normal, top, depth
    )
    hits = _collisions(out, out_faces)
    classes = np.where(
        regions == TOOTH, 0, np.where(np.isin(regions, [BASE_WALL, BASE_FLOOR]), 2, 1)
    )
    collision_types = np.sort(classes[hits], axis=1)
    topology = audit_mesh(out, out_faces)
    original_protected = np.searchsorted(source_ids, protected)
    delta = np.linalg.norm(out[original_protected] - v[protected], axis=1)
    floor_ids = np.unique(out_faces[regions == BASE_FLOOR])
    floor_error = float(np.max(abs(out[floor_ids] @ normal - (top + depth))))
    report = dict(
        arch=arch,
        repair=repair,
        topology=topology,
        intersections=len(hits),
        collision_pairs=hits.tolist(),
        basal_axis=normal.tolist(),
        boundary_lengths=[len(loop) for loop in loops],
        tooth_max_mm=float(delta.max()),
        tooth_rms_mm=float(np.mean(delta**2) ** 0.5),
        source_faces_used=len(np.unique(parents)),
        source_faces_total=len(f),
        clipped_source_face_count=int(len(np.setdiff1d(np.arange(len(f)), clipped_source_faces))),
        detached_soft_tissue_source_face_count=int(len(detached_source_faces)),
        excluded_source_face_reason="outside_support_band_or_detached_soft_tissue",
        source_face_lineage=source_faces,
        region_labels=regions,
        basal_axis_vector=normal.tolist(),
        measured_depth_mm=float(depth),
        base_top_plane_mm=float(top),
        base_floor_plane_mm=float(top + depth),
        floor_error_mm=floor_error,
        tissue_band_mm=tissue_band,
        basal_perimeter=perimeter_report,
    )
    report["cervical_design"] = {
        "available": gingiva_design is not None,
        "collar_count": int(gingiva_design["collar_count"]) if gingiva_design else 0,
        "papilla_count": int(gingiva_design["papilla_count"]) if gingiva_design else 0,
        "failed_loops": design_failures,
        "geometry_gates": gingiva_design["geometry_gates"] if gingiva_design else None,
    }
    for name, pair in [
        ("gingiva_self", (1, 1)),
        ("gingiva_tooth", (0, 1)),
        ("base_tooth", (0, 2)),
        ("base_gingiva", (1, 2)),
        ("base_self", (2, 2)),
        ("tooth_self", (0, 0)),
    ]:
        report[name] = int(np.count_nonzero(np.all(collision_types == pair, axis=1)))
    return Assembly(out, out_faces, source_faces, regions, report, gingiva_design)
