"""Tooth-constrained gingiva fairing on the original scan surface.

Unlike the former collar/papilla patch construction, this engine uses one indexed arch
surface made from the observed gingiva faces.  It applies a bounded, deterministic fairing
pass while pinning every gingiva boundary vertex and the cervical constraints.  It never
closes or overlaps independent shells and never changes the tooth meshes.

The result is a designed presentation copy of observed scan geometry, not a clinical model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from engines.reconstruction.gingiva_design import (
    GingivaDesignError,
    _faces_quality,
    _surface_topology,
    extract_cervical_margin,
)


def extract_source_bound_tooth_meshes(
    source_vertices: Any,
    source_faces: Any,
    face_semantic_labels: Any,
    face_instance_labels: Any,
    *,
    arch: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact per-instance tooth submeshes from frozen source-face labels.

    This deliberately avoids the separate cervical presentation remesh: the latter may move
    the margin into source faces still labeled as gingiva.  Every returned triangle and vertex
    retains its original source ID; unsupported instances are reported and never synthesized.
    """
    vertices = np.asarray(source_vertices, dtype=np.float64)
    faces = np.asarray(source_faces, dtype=np.int64)
    semantic = np.asarray(face_semantic_labels, dtype=np.int32)
    instance = np.asarray(face_instance_labels, dtype=np.int32)
    if (
        arch not in {"upper", "lower"}
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or semantic.shape != (len(faces),)
        or instance.shape != (len(faces),)
        or not np.isfinite(vertices).all()
        or (len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)))
    ):
        raise GingivaDesignError("source tooth labels or geometry are malformed")
    if np.any((instance > 0) & (semantic <= 0)):
        raise GingivaDesignError("positive tooth instances contain uncertain semantic faces")
    teeth: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    for tooth_instance in np.unique(instance[instance > 0]):
        source_face_ids = np.flatnonzero(
            (instance == tooth_instance) & (semantic > 0)
        ).astype(np.int64)
        if not len(source_face_ids):
            raise GingivaDesignError(f"tooth instance {int(tooth_instance)} has no source faces")
        source_vertex_ids = np.unique(faces[source_face_ids]).astype(np.int64)
        local_map = np.full(len(vertices), -1, dtype=np.int64)
        local_map[source_vertex_ids] = np.arange(len(source_vertex_ids), dtype=np.int64)
        local_faces = local_map[faces[source_face_ids]]
        if np.any(local_faces < 0):
            raise GingivaDesignError("source tooth vertex mapping is incomplete")
        tooth = {
            "tooth_ref": f"tgnet:{arch}:instance:{int(tooth_instance)}",
            "vertices": vertices[source_vertex_ids].copy(),
            "faces": local_faces,
            "source_vertex_ids": source_vertex_ids,
            "source_face_ids": source_face_ids,
        }
        teeth.append(tooth)
        inventory.append(
            {
                "tooth_ref": tooth["tooth_ref"],
                "source_vertex_count": int(len(source_vertex_ids)),
                "source_face_count": int(len(source_face_ids)),
                "source_vertex_mapping_exact": True,
            }
        )
    if not teeth:
        raise GingivaDesignError("no source-bound tooth instances are available")
    return teeth, {
        "method": "exact_source_face_instance_submesh",
        "source_face_identity_preserved": True,
        "tooth_count": len(teeth),
        "instances": inventory,
    }


def _recover_cervical_cycles(vertices: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """Recover closed boundary cycles around one even-degree branch vertex.

    The recovery uses existing mesh edges only. It refuses odd-degree/open chains, multiple
    branch vertices, or components that cannot be partitioned into closed edge-disjoint loops.
    """
    edges = _edges(faces)
    undirected, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = undirected[counts == 1]
    adjacency: dict[int, set[int]] = {}
    for left, right in boundary:
        adjacency.setdefault(int(left), set()).add(int(right))
        adjacency.setdefault(int(right), set()).add(int(left))
    if not adjacency or any(len(neighbours) % 2 for neighbours in adjacency.values()):
        return []
    branches = [vertex for vertex, neighbours in adjacency.items() if len(neighbours) != 2]
    if len(branches) != 1 or len(adjacency[branches[0]]) != 4:
        return []
    branch = branches[0]
    remaining_vertices = set(adjacency) - {branch}
    loops: list[np.ndarray] = []
    while remaining_vertices:
        seed = min(remaining_vertices)
        component = {seed}
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current]:
                if neighbour != branch and neighbour not in component:
                    component.add(neighbour)
                    stack.append(neighbour)
        remaining_vertices -= component
        branch_neighbours = sorted(adjacency[branch] & component)
        if len(branch_neighbours) != 2:
            return []
        degree_in_component = {
            vertex: len(adjacency[vertex] & component) for vertex in component
        }
        endpoints = set(branch_neighbours)
        if any(
            degree != (1 if vertex in endpoints else 2)
            for vertex, degree in degree_in_component.items()
        ):
            return []
        start, target = branch_neighbours
        path = [start]
        previous = branch
        current = start
        while current != target:
            options = sorted(
                neighbour
                for neighbour in adjacency[current]
                if neighbour != previous and neighbour != branch
            )
            if len(options) != 1 or options[0] in path:
                return []
            previous, current = current, options[0]
            path.append(current)
        loops.append(np.asarray([branch, *path], dtype=np.int64))
    # Ensure every boundary edge was represented by exactly one recovered loop.
    recovered = [
        tuple(sorted((int(loop[index]), int(loop[(index + 1) % len(loop)]))))
        for loop in loops
        for index in range(len(loop))
    ]
    expected = [tuple(map(int, edge)) for edge in boundary]
    if sorted(recovered) != sorted(expected):
        return []
    return loops


@dataclass(frozen=True)
class ToothConstrainedGingivaParams:
    fairing_iterations: int = 4
    fairing_strength: float = 0.35
    max_displacement_mm: float = 0.25
    cervical_pin_distance_mm: float = 0.35
    adjacency_limit_mm: float = 6.0
    papilla_height_mm: float = 0.1
    papilla_width_mm: float = 1.5
    interdental_concavity_mm: float = 0.0

    def validate(self) -> None:
        if not 0 <= self.fairing_iterations <= 12:
            raise GingivaDesignError("fairing_iterations must be within [0, 12]")
        if not 0.0 <= self.fairing_strength <= 0.5:
            raise GingivaDesignError("fairing_strength must be within [0, 0.5]")
        if not 0.0 <= self.max_displacement_mm <= 0.5:
            raise GingivaDesignError("max_displacement_mm must be within [0, 0.5]")
        if not 0.0 <= self.cervical_pin_distance_mm <= 2.0:
            raise GingivaDesignError("cervical_pin_distance_mm must be within [0, 2]")
        if not 1.0 <= self.adjacency_limit_mm <= 12.0:
            raise GingivaDesignError("adjacency_limit_mm must be within [1, 12]")
        if not 0.0 <= self.papilla_height_mm <= 0.5:
            raise GingivaDesignError("papilla_height_mm must be within [0, 0.5]")
        if not 0.5 <= self.papilla_width_mm <= 5.0:
            raise GingivaDesignError("papilla_width_mm must be within [0.5, 5]")
        if not 0.0 <= self.interdental_concavity_mm <= 0.25:
            raise GingivaDesignError("interdental_concavity_mm must be within [0, 0.25]")


def _edges(faces: np.ndarray) -> np.ndarray:
    return np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))


def _collision_delta(baseline_pairs: Any, candidate_pairs: Any) -> dict[str, Any]:
    """Compare face-pair identities without hiding inherited source collisions."""
    baseline = {tuple(sorted(map(int, pair))) for pair in baseline_pairs}
    candidate = {tuple(sorted(map(int, pair))) for pair in candidate_pairs}
    return {
        "baseline_pair_count": len(baseline),
        "candidate_pair_count": len(candidate),
        "introduced_pair_count": len(candidate - baseline),
        "resolved_pair_count": len(baseline - candidate),
        "unchanged_pair_count": len(baseline & candidate),
        "baseline_pairs": sorted(baseline),
        "candidate_pairs": sorted(candidate),
    }


def _restore_face_displacements(
    source_vertices: np.ndarray, candidate_vertices: np.ndarray, faces: np.ndarray, face_ids: Any
) -> tuple[np.ndarray, int]:
    """Revert motion on collision-involved faces to exact observed coordinates."""
    restored = np.asarray(candidate_vertices, dtype=np.float64).copy()
    selected = np.asarray(sorted({int(i) for i in face_ids}), dtype=np.int64)
    if not len(selected):
        return restored, 0
    vertices = np.unique(np.asarray(faces, dtype=np.int64)[selected].reshape(-1))
    moved = np.linalg.norm(restored[vertices] - source_vertices[vertices], axis=1) > 1e-12
    restored[vertices] = source_vertices[vertices]
    return restored, int(np.count_nonzero(moved))


def _collision_constrained_vertices(
    source_vertices: np.ndarray,
    candidate_vertices: np.ndarray,
    faces: np.ndarray,
    teeth: list[dict[str, Any]],
    *,
    max_iterations: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locally restore source positions until fairing adds no collision pair.

    Inherited collision pairs are retained and reported. Only vertices participating in a
    newly created pair are returned to their exact scan positions; the correction is bounded,
    deterministic, and does not modify the source or tooth meshes.
    """
    import meshlib.mrmeshpy as mr

    from engines.reconstruction.gingiva_presentation import to_mesh

    original = np.asarray(source_vertices, dtype=np.float64)
    output = np.asarray(candidate_vertices, dtype=np.float64).copy()
    source_mesh = to_mesh(original, faces)
    tooth_meshes = [to_mesh(t["vertices"], t["faces"]) for t in teeth]
    baseline_self_hits = mr.findSelfCollidingTriangles(
        mr.MeshPart(source_mesh), touchIsIntersection=False
    )
    baseline_self = {
        tuple(sorted((int(h.aFace.get()), int(h.bFace.get())))) for h in baseline_self_hits
    }
    baseline_tooth: set[tuple[int, int, int]] = set()
    for tooth_index, tooth_mesh in enumerate(tooth_meshes):
        for hit in mr.findCollidingTriangles(mr.MeshPart(source_mesh), mr.MeshPart(tooth_mesh)):
            baseline_tooth.add((tooth_index, int(hit.aFace.get()), int(hit.bFace.get())))
    reverted_total = 0
    history: list[dict[str, int]] = []
    for iteration in range(max_iterations + 1):
        design_mesh = to_mesh(output, faces)
        self_hits = mr.findSelfCollidingTriangles(
            mr.MeshPart(design_mesh), touchIsIntersection=False
        )
        new_self = {
            tuple(sorted((int(h.aFace.get()), int(h.bFace.get())))) for h in self_hits
        } - baseline_self
        new_tooth: set[tuple[int, int, int]] = set()
        for tooth_index, tooth_mesh in enumerate(tooth_meshes):
            for hit in mr.findCollidingTriangles(mr.MeshPart(design_mesh), mr.MeshPart(tooth_mesh)):
                pair = (tooth_index, int(hit.aFace.get()), int(hit.bFace.get()))
                if pair not in baseline_tooth:
                    new_tooth.add(pair)
        history.append(
            {
                "iteration": iteration,
                "new_self_pairs": len(new_self),
                "new_tooth_pairs": len(new_tooth),
            }
        )
        if not new_self and not new_tooth:
            return output, {
                "state": "NO_NEW_COLLISIONS",
                "iterations": iteration,
                "reverted_vertex_count": reverted_total,
                "remaining_new_self_pair_count": 0,
                "remaining_new_tooth_pair_count": 0,
                "history": history,
            }
        if iteration == max_iterations:
            break
        face_ids = {face_id for pair in new_self for face_id in pair}
        face_ids.update(pair[1] for pair in new_tooth)
        output, reverted = _restore_face_displacements(original, output, faces, face_ids)
        reverted_total += reverted
        if reverted == 0:
            break
    return output, {
        "state": "NEW_COLLISIONS_REMAIN",
        "iterations": len(history) - 1,
        "reverted_vertex_count": reverted_total,
        "remaining_new_self_pair_count": history[-1]["new_self_pairs"],
        "remaining_new_tooth_pair_count": history[-1]["new_tooth_pairs"],
        "history": history,
    }


def _ordered_boundary_loops(boundary_edges: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    invalid = sorted(v for v, neighbours in adjacency.items() if len(neighbours) != 2)
    remaining = {tuple(sorted(map(int, edge))) for edge in boundary_edges}
    loops: list[np.ndarray] = []
    while remaining:
        first = min(remaining)
        start, current = first
        remaining.remove(first)
        ordered = [start, current]
        previous = start
        while current != start:
            options = sorted(
                n
                for n in adjacency.get(current, ())
                if n != previous and tuple(sorted((current, n))) in remaining
            )
            if not options:
                break
            nxt = options[0]
            remaining.remove(tuple(sorted((current, nxt))))
            previous, current = current, nxt
            if current != start:
                ordered.append(current)
        if current == start and len(ordered) >= 3:
            loops.append(np.asarray(ordered, dtype=np.int64))
    return loops, invalid


def _laplacian_fair(
    vertices: np.ndarray,
    faces: np.ndarray,
    pinned: np.ndarray,
    params: ToothConstrainedGingivaParams,
) -> np.ndarray:
    neighbours = [set() for _ in range(len(vertices))]
    for a, b in np.sort(_edges(faces), axis=1):
        neighbours[int(a)].add(int(b))
        neighbours[int(b)].add(int(a))
    free = ~pinned
    result = vertices.copy()
    original = vertices.copy()
    for _ in range(params.fairing_iterations):
        updated = result.copy()
        for index in np.flatnonzero(free):
            adjacent = neighbours[index]
            if adjacent:
                ids = np.fromiter(adjacent, dtype=np.int64)
                updated[index] += params.fairing_strength * (
                    result[ids].mean(axis=0) - result[index]
                )
        delta = updated - original
        distance = np.linalg.norm(delta, axis=1)
        over = distance > params.max_displacement_mm
        if over.any():
            limit = max(0.0, params.max_displacement_mm - 1e-9)
            updated[over] = original[over] + delta[over] * (limit / distance[over])[:, None]
        updated[pinned] = original[pinned]
        result = updated
    return result


def _papilla_regions(
    boundaries: list[dict[str, Any]],
    loops: list[np.ndarray],
    gum_vertices: np.ndarray,
    gum_faces: np.ndarray,
    pinned: np.ndarray,
    params: ToothConstrainedGingivaParams,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Build restrained papilla relief only for mutually nearest cervical loops.

    This geometry-derived relation is intentionally conservative. Non-mutual close loop pairs
    remain explicit ambiguity evidence and do not receive a fabricated papilla.
    """
    count = len(loops)
    distances = np.full((count, count), np.inf, dtype=np.float64)
    nearest_points: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for left in range(count):
        for right in range(left + 1, count):
            distance, right_ids = cKDTree(loops[right]).query(loops[left])
            left_id = int(np.argmin(distance))
            right_id = int(right_ids[left_id])
            gap = float(distance[left_id])
            distances[left, right] = distances[right, left] = gap
            nearest_points[(left, right)] = (loops[left][left_id], loops[right][right_id])

    nearest = np.argmin(distances, axis=1)
    eligible: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    for left in range(count):
        for right in range(left + 1, count):
            gap = float(distances[left, right])
            if gap > params.adjacency_limit_mm:
                continue
            is_mutual = int(nearest[left]) == right and int(nearest[right]) == left
            pair = {
                "tooth_refs": [boundaries[left]["tooth_ref"], boundaries[right]["tooth_ref"]],
                "cervical_gap_mm": gap,
                "mutually_nearest": is_mutual,
            }
            (eligible if is_mutual else ambiguous).append(pair)

    height_field = np.zeros(len(gum_vertices), dtype=np.float64)
    face_regions = np.full(len(gum_faces), -1, dtype=np.int64)
    papilla_regions: list[dict[str, Any]] = []
    if not eligible or (params.papilla_height_mm == 0 and params.interdental_concavity_mm == 0):
        return height_field, face_regions, eligible, ambiguous

    directed = _edges(gum_faces)
    edge_lengths = np.linalg.norm(
        gum_vertices[directed[:, 0]] - gum_vertices[directed[:, 1]], axis=1
    )
    adjacency = coo_matrix(
        (edge_lengths, (directed[:, 0], directed[:, 1])),
        shape=(len(gum_vertices), len(gum_vertices)),
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    vertex_tree = cKDTree(gum_vertices)
    boundary_index = {row["tooth_ref"]: i for i, row in enumerate(boundaries)}
    for region_id, pair in enumerate(eligible):
        left = boundary_index[pair["tooth_refs"][0]]
        right = boundary_index[pair["tooth_refs"][1]]
        loop_a, loop_b = nearest_points[(left, right)]
        midpoint = (loop_a + loop_b) * 0.5
        seed_vertex = int(vertex_tree.query(midpoint)[1])
        geodesic = dijkstra(adjacency, indices=seed_vertex, limit=4.0)
        normalized = geodesic / params.papilla_width_mm
        bump = params.papilla_height_mm * np.exp(-0.5 * normalized**2)
        # A shallow annular saddle shapes the transition around the papilla without adding
        # an overlapping shell or changing any source/cervical boundary vertex.
        if params.interdental_concavity_mm > 0:
            annulus = np.exp(-0.5 * ((normalized - 1.8) / 0.55) ** 2)
            bump -= params.interdental_concavity_mm * annulus
        bump[~np.isfinite(geodesic)] = 0.0
        bump[pinned] = 0.0
        height_field += bump
        members = geodesic <= params.papilla_width_mm * 1.6
        selected = np.all(members[gum_faces], axis=1) & (face_regions < 0)
        face_regions[selected] = region_id
        pair.update(
            {
                "papilla_region_id": region_id,
                "seed_vertex_id": seed_vertex,
                "seed_xyz": midpoint.tolist(),
                "geodesic_reach_mm": 4.0,
                "affected_vertex_count": int(np.count_nonzero(np.abs(bump) > 1e-4)),
                "source_boundary_sha256": [
                    boundaries[left]["boundary_sha256"],
                    boundaries[right]["boundary_sha256"],
                ],
            }
        )
        papilla_regions.append(pair)
    return height_field, face_regions, papilla_regions, ambiguous


def generate_tooth_constrained_gingiva(
    source_vertices: Any,
    source_faces: Any,
    face_semantic_labels: Any,
    face_instance_labels: Any,
    teeth: list[dict[str, Any]],
    *,
    arch: str,
    source_sha256: str,
    params: ToothConstrainedGingivaParams | None = None,
) -> dict[str, Any]:
    """Create a fair, tooth-protected presentation copy from exact source gingiva faces."""
    v = np.asarray(source_vertices, dtype=np.float64)
    f = np.asarray(source_faces, dtype=np.int64)
    sem = np.asarray(face_semantic_labels, dtype=np.int32)
    inst = np.asarray(face_instance_labels, dtype=np.int32)
    if arch not in {"upper", "lower"} or not source_sha256:
        raise GingivaDesignError("arch and source hash are required")
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(v)
        or not len(f)
        or not np.isfinite(v).all()
        or f.min() < 0
        or f.max() >= len(v)
        or sem.shape != (len(f),)
        or inst.shape != (len(f),)
    ):
        raise GingivaDesignError("source geometry or per-face labels are malformed")
    p = params or ToothConstrainedGingivaParams()
    p.validate()
    gum_ids = np.flatnonzero((sem == 0) & (inst == 0)).astype(np.int64)
    if not len(gum_ids):
        raise GingivaDesignError("no source-bound observed gingiva faces are available")
    source_gum_faces = f[gum_ids]
    used, inverse = np.unique(source_gum_faces, return_inverse=True)
    gum_vertices = v[used].copy()
    gum_faces = inverse.reshape(-1, 3).astype(np.int64)

    # Cervical curves are extracted and retained as evidence.  A spatial tooth-neighborhood
    # graph is derived from measured loop gaps, never FDI order or expected tooth counts.
    boundaries: list[dict[str, Any]] = []
    loops_3d: list[np.ndarray] = []
    tooth_refs: list[str] = []
    tooth_trees = []
    tooth_source_face_sets: list[set[int]] = []
    for index, tooth in enumerate(teeth):
        tv = np.asarray(tooth.get("vertices"), dtype=np.float64)
        tf = np.asarray(tooth.get("faces"), dtype=np.int64)
        boundary_recovery = "unique_closed_loop"
        try:
            loop_ids = extract_cervical_margin(tv, tf)
            boundary_loops = [loop_ids]
        except GingivaDesignError as extraction_error:
            boundary_loops = _recover_cervical_cycles(tv, tf)
            if not boundary_loops:
                raise
            boundary_recovery = "even_degree_branch_cycle_decomposition"
            perimeters = [
                float(
                    np.linalg.norm(
                        np.roll(tv[loop], -1, axis=0) - tv[loop], axis=1
                    ).sum()
                )
                for loop in boundary_loops
            ]
            order = np.argsort(perimeters)[::-1]
            if len(order) > 1 and perimeters[order[1]] >= 0.9 * perimeters[order[0]]:
                raise GingivaDesignError(
                    f"tooth {index} has multiple similarly sized recovered cervical loops"
                ) from extraction_error
            loop_ids = boundary_loops[int(order[0])]
        loop_points = tv[loop_ids]
        if len(np.unique(loop_ids)) != len(loop_ids):
            raise GingivaDesignError(f"tooth {index} cervical boundary contains duplicate indices")
        segment_lengths = np.linalg.norm(np.roll(loop_points, -1, axis=0) - loop_points, axis=1)
        if not np.isfinite(segment_lengths).all() or np.any(segment_lengths <= 1e-8):
            raise GingivaDesignError(
                f"tooth {index} cervical boundary contains a gap or duplicate point"
            )
        # PCA axes provide a stable, tooth-local frame for auditing and downstream controls.
        centered = loop_points - loop_points.mean(axis=0)
        _, singular, axes = np.linalg.svd(centered, full_matrices=False)
        if len(singular) < 2 or singular[1] <= 1e-8:
            raise GingivaDesignError(f"tooth {index} cervical boundary has no stable local frame")
        normal = np.cross(axes[0], axes[1])
        normal /= np.linalg.norm(normal) + 1e-12
        ref = str(tooth.get("tooth_ref", index))
        tooth_refs.append(ref)
        local_to_source = np.asarray(tooth.get("source_vertex_ids", []), dtype=np.int64)
        mapped_boundary_ids = (
            local_to_source[loop_ids].copy()
            if local_to_source.shape == (len(tv),)
            else np.full(len(loop_ids), -1, dtype=np.int64)
        )
        # Cervical interface outputs append exact source-edge cuts after the original scan
        # vertex range.  Those points have local IDs but no original source-vertex ID.
        source_vertex_count = len(v)
        mapped_boundary_ids[mapped_boundary_ids >= source_vertex_count] = -1
        source_faces_for_tooth = np.asarray(tooth.get("source_face_ids", []), dtype=np.int64)
        if source_faces_for_tooth.size and source_faces_for_tooth.shape != (len(tf),):
            raise GingivaDesignError(
                f"tooth {index} source face mapping does not match its face count"
            )
        if source_faces_for_tooth.size:
            tooth_source_face_sets.append(
                set(source_faces_for_tooth[source_faces_for_tooth >= 0].tolist())
            )
            mapped_boundary_faces = []
            for vertex_id in loop_ids:
                incident = np.flatnonzero(np.any(tf == int(vertex_id), axis=1))
                mapped_boundary_faces.append(
                    sorted(
                        int(face_id)
                        for face_id in np.unique(source_faces_for_tooth[incident])
                        if face_id >= 0
                    )
                )
        else:
            tooth_source_face_sets.append(set())
            mapped_boundary_faces = [[] for _ in loop_ids]
        loops_3d.append(loop_points)
        tooth_trees.append(cKDTree(tv))
        boundaries.append(
            {
                "tooth_ref": ref,
                "tooth_mesh_boundary_vertex_ids": loop_ids.tolist(),
                "source_boundary_vertex_ids": mapped_boundary_ids.tolist(),
                "source_boundary_face_ids": mapped_boundary_faces,
                "boundary_vertex_count": int(len(loop_ids)),
                "boundary_perimeter_mm": float(segment_lengths.sum()),
                "ordered": True,
                "boundary_recovery_method": boundary_recovery,
                "secondary_boundary_loop_count": max(0, len(boundary_loops) - 1),
                "secondary_boundary_loop_vertex_counts": [
                    int(len(loop)) for loop in boundary_loops if not np.array_equal(loop, loop_ids)
                ],
                "local_frame_axes": axes[:2].tolist(),
                "local_frame_normal": normal.tolist(),
                "source_vertex_positions_preserved": True,
                "boundary_sha256": __import__("hashlib")
                .sha256(
                    np.ascontiguousarray(loop_ids, dtype="<i8").tobytes()
                    + np.ascontiguousarray(loop_points, dtype="<f8").tobytes()
                )
                .hexdigest(),
            }
        )
    if len(boundaries) < 2:
        raise GingivaDesignError("at least two tooth cervical boundaries are required")

    adjacency = []
    cervical_distance = np.full((len(loops_3d), len(loops_3d)), np.inf)
    for i in range(len(loops_3d)):
        for j in range(i + 1, len(loops_3d)):
            gap = float(cKDTree(loops_3d[j]).query(loops_3d[i])[0].min())
            cervical_distance[i, j] = cervical_distance[j, i] = gap

    gum_edges = _edges(gum_faces)
    undirected, counts = np.unique(np.sort(gum_edges, axis=1), axis=0, return_counts=True)
    boundary_edges = undirected[counts == 1]
    gum_loops, irregular_vertices = _ordered_boundary_loops(boundary_edges)
    pinned = np.zeros(len(gum_vertices), dtype=bool)
    if len(boundary_edges):
        pinned[np.unique(boundary_edges)] = True
    if loops_3d:
        # Explicit cervical protection uses local tooth surface distance; all boundary vertices
        # remain pinned regardless of this distance field.
        tooth_distance = np.min(
            np.column_stack([tree.query(gum_vertices)[0] for tree in tooth_trees]), axis=1
        )
        pinned |= tooth_distance <= p.cervical_pin_distance_mm
    else:
        tooth_distance = np.full(len(gum_vertices), np.inf)

    fair_vertices = _laplacian_fair(gum_vertices, gum_faces, pinned, p)
    # Use the actual ordered cervical loops to create geometric papilla relief. The input
    # source remains unchanged and all observed/cervical boundary vertices remain pinned.
    face_normals = np.cross(
        fair_vertices[gum_faces[:, 1]] - fair_vertices[gum_faces[:, 0]],
        fair_vertices[gum_faces[:, 2]] - fair_vertices[gum_faces[:, 0]],
    )
    vertex_normals = np.zeros_like(fair_vertices)
    for corner in range(3):
        np.add.at(vertex_normals, gum_faces[:, corner], face_normals)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1), 1e-12)[:, None]
    papilla_height_field, papilla_face_region, adjacency, ambiguous_adjacency = _papilla_regions(
        boundaries, loops_3d, gum_vertices, gum_faces, pinned, p
    )
    papilla_vertices = fair_vertices + vertex_normals * papilla_height_field[:, None]
    papilla_delta = papilla_vertices - gum_vertices
    papilla_distance = np.linalg.norm(papilla_delta, axis=1)
    max_distance = max(0.0, p.max_displacement_mm - 1e-9)
    over_limit = papilla_distance > max_distance
    if over_limit.any():
        papilla_vertices[over_limit] = gum_vertices[over_limit] + papilla_delta[over_limit] * (
            max_distance / papilla_distance[over_limit]
        )[:, None]
    papilla_vertices[pinned] = gum_vertices[pinned]
    try:
        fair_vertices, collision_constraint = _collision_constrained_vertices(
            gum_vertices, papilla_vertices, gum_faces, teeth
        )
    except Exception as error:
        fair_vertices = papilla_vertices
        collision_constraint = {"state": f"UNAVAILABLE:{type(error).__name__}"}
    quality = _faces_quality(fair_vertices, gum_faces)
    topology = _surface_topology(fair_vertices, gum_faces)
    source_tri = gum_vertices[gum_faces]
    designed_tri = fair_vertices[gum_faces]
    source_normals = np.cross(
        source_tri[:, 1] - source_tri[:, 0], source_tri[:, 2] - source_tri[:, 0]
    )
    designed_normals = np.cross(
        designed_tri[:, 1] - designed_tri[:, 0], designed_tri[:, 2] - designed_tri[:, 0]
    )
    orientation_flips = int(
        np.count_nonzero(np.einsum("ij,ij->i", source_normals, designed_normals) <= 0.0)
    )
    try:
        import meshlib.mrmeshpy as mr

        from engines.reconstruction.gingiva_presentation import to_mesh

        designed_mesh = to_mesh(fair_vertices, gum_faces)
        source_mesh = to_mesh(gum_vertices, gum_faces)
        source_self_hits = mr.findSelfCollidingTriangles(
            mr.MeshPart(source_mesh), touchIsIntersection=False
        )
        self_hits = mr.findSelfCollidingTriangles(
            mr.MeshPart(designed_mesh), touchIsIntersection=False
        )
        self_count = int(self_hits.size())
        source_self_pairs = [
            (int(hit.aFace.get()), int(hit.bFace.get())) for hit in source_self_hits
        ]
        designed_self_pairs = [
            (int(hit.aFace.get()), int(hit.bFace.get())) for hit in self_hits
        ]
        self_collision_delta = _collision_delta(source_self_pairs, designed_self_pairs)
        self_examples: list[dict[str, Any]] = []
        for hit in list(self_hits)[:100]:
            face_a, face_b = int(hit.aFace.get()), int(hit.bFace.get())
            self_examples.append(
                {
                    "designed_face_ids": [face_a, face_b],
                    "source_face_ids": [int(gum_ids[face_a]), int(gum_ids[face_b])],
                    "centroid_xyz": fair_vertices[gum_faces[[face_a, face_b]]]
                    .mean(axis=(0, 1))
                    .tolist(),
                }
            )
        tooth_count = 0
        tooth_examples: list[dict[str, Any]] = []
        source_tooth_pairs: list[tuple[int, int]] = []
        designed_tooth_pairs: list[tuple[int, int]] = []
        for tooth_index, tooth in enumerate(teeth):
            tooth_mesh = to_mesh(
                np.asarray(tooth["vertices"], dtype=np.float64),
                np.asarray(tooth["faces"], dtype=np.int64),
            )
            source_hits = mr.findCollidingTriangles(
                mr.MeshPart(source_mesh), mr.MeshPart(tooth_mesh)
            )
            hits = mr.findCollidingTriangles(mr.MeshPart(designed_mesh), mr.MeshPart(tooth_mesh))
            source_tooth_pairs.extend(
                (tooth_index, int(hit.aFace.get()), int(hit.bFace.get())) for hit in source_hits
            )
            designed_tooth_pairs.extend(
                (tooth_index, int(hit.aFace.get()), int(hit.bFace.get())) for hit in hits
            )
            tooth_count += int(hits.size())
            for hit in list(hits)[: max(0, 100 - len(tooth_examples))]:
                face_id = int(hit.aFace.get())
                tooth_examples.append(
                    {
                        "designed_face_id": face_id,
                        "source_face_id": int(gum_ids[face_id]),
                        "tooth_ref": str(tooth["tooth_ref"]),
                        "centroid_xyz": fair_vertices[gum_faces[face_id]].mean(axis=0).tolist(),
                    }
                )
        tooth_collision_delta = _collision_delta(source_tooth_pairs, designed_tooth_pairs)
        checks = "COMPLETED"
    except Exception as error:  # a missing collision backend can never imply acceptance
        self_count = tooth_count = None
        self_examples = []
        tooth_examples = []
        self_collision_delta = None
        tooth_collision_delta = None
        checks = f"UNAVAILABLE:{type(error).__name__}"
    displacement = np.linalg.norm(fair_vertices - gum_vertices, axis=1)
    provenance = [
        {
            "kind": "designed_surface",
            "classification": "DESIGNED",
            "source_face_id": int(source_id),
            "source_vertex_ids": used[face].tolist(),
            "tooth_refs": [],
            "generation_stage": "tooth_constrained_bounded_surface_fairing",
        }
        for face, source_id in zip(gum_faces, gum_ids, strict=True)
    ]
    gum_source_face_set = set(gum_ids.tolist())
    shared_source_face_lineage = [
        {
            "tooth_ref": tooth_refs[index],
            "source_face_ids": sorted(gum_source_face_set & source_faces),
        }
        for index, source_faces in enumerate(tooth_source_face_sets)
        if gum_source_face_set & source_faces
    ]
    expected_boundary_loops = len(gum_loops)
    topology_passed = bool(
        topology["connected_component_count"] == 1
        and topology["nonmanifold_edge_count"] == 0
        and topology["inconsistent_winding_edge_count"] == 0
        and topology["degenerate_face_count"] == 0
        and topology["boundary_loop_count"] == expected_boundary_loops
    )
    gates = {
        "available": checks == "COMPLETED",
        "checks": checks,
        "self_collision_pair_count": self_count,
        "tooth_collision_pair_count": tooth_count,
        "self_collision_delta_from_observed_gingiva": self_collision_delta,
        "tooth_collision_delta_from_observed_gingiva": tooth_collision_delta,
        "zero_self_intersections": self_count == 0,
        "zero_tooth_intersections": tooth_count == 0,
        "degenerate_face_count": quality["degenerate_face_count"],
        "duplicate_face_count": quality["duplicate_face_count"],
        "orientation_flip_face_count": orientation_flips,
        "connected_component_count": topology["connected_component_count"],
        "unexpected_open_boundary_count": max(
            0, topology["boundary_loop_count"] - expected_boundary_loops
        ),
        "irregular_boundary_vertex_count": len(irregular_vertices),
        "exact_pinned_vertex_positions": bool(
            np.array_equal(fair_vertices[pinned], gum_vertices[pinned])
        ),
        "max_displacement_mm": float(displacement.max(initial=0.0)),
        "complete_face_provenance": len(provenance) == len(gum_faces),
        "collision_constraint": collision_constraint,
        "topology_passed": topology_passed,
    }
    passed = bool(
        gates["available"]
        and gates["zero_self_intersections"]
        and gates["zero_tooth_intersections"]
        and gates["degenerate_face_count"] == 0
        and gates["duplicate_face_count"] == 0
        and gates["orientation_flip_face_count"] == 0
        and gates["complete_face_provenance"]
        and collision_constraint.get("state") == "NO_NEW_COLLISIONS"
        and topology_passed
        and gates["irregular_boundary_vertex_count"] == 0
    )
    # Faces inherit papilla provenance only when their full triangle lies in one geodesic
    # region; neighboring collars retain their own source-bound classification.
    for face_index, region_id in enumerate(papilla_face_region):
        if region_id >= 0:
            region = adjacency[int(region_id)]
            provenance[face_index]["kind"] = "designed_papilla"
            provenance[face_index]["generation_stage"] = "cervical_boundary_geodesic_papilla_relief"
            provenance[face_index]["tooth_refs"] = list(region["tooth_refs"])
            provenance[face_index]["papilla_region_id"] = int(region_id)
        else:
            provenance[face_index]["kind"] = "designed_collar"
            provenance[face_index]["generation_stage"] = "tooth_constrained_bounded_surface_fairing"
            provenance[face_index]["tooth_refs"] = []
    return {
        "schema": "gingiva_design_proposal/v2",
        "arch": arch,
        "source_sha256": source_sha256,
        "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
        "clinical_geometry": False,
        "requires_review": True,
        "acceptance_state": "GEOMETRY_GATES_PASSED_REQUIRES_REVIEW"
        if passed
        else "REJECTED_BY_GEOMETRY_GATES",
        "tooth_geometry_immutable": True,
        "observed_faces_unchanged": True,
        "vertices": fair_vertices,
        "faces": gum_faces,
        "face_source_ids": gum_ids,
        "face_provenance": provenance,
        "source_vertex_ids": used,
        "boundary_vertex_ids": np.unique(boundary_edges).astype(np.int64),
        "tooth_boundaries": boundaries,
        "shared_source_face_lineage": shared_source_face_lineage,
        "shared_source_face_lineage_count": sum(
            len(item["source_face_ids"]) for item in shared_source_face_lineage
        ),
        "tooth_adjacency": adjacency,
        "ambiguous_tooth_adjacency": ambiguous_adjacency,
        "cervical_boundary_distance_matrix_mm": cervical_distance,
        "quality": quality,
        "orientation_flip_face_count": orientation_flips,
        "surface_topology": topology,
        "expected_boundary_loop_count": expected_boundary_loops,
        "geometry_gates": gates,
        "collar_count": len(boundaries),
        "papilla_count": len(adjacency),
        "papilla_regions": adjacency,
        "papilla_geometry_vertex_count": int(np.count_nonzero(np.abs(papilla_height_field) > 1e-4)),
        "parameters": p.__dict__.copy(),
        "source_face_ids": gum_ids,
        "mapping_status": "exact_source_face_and_vertex_indices",
        "boundary_invalid_vertex_ids": np.asarray(irregular_vertices, dtype=np.int64),
        "self_intersection_examples": self_examples,
        "tooth_intersection_examples": tooth_examples,
        "displacement_mm": {
            "mean": float(displacement.mean()),
            "p95": float(np.quantile(displacement, 0.95)),
            "max": float(displacement.max(initial=0.0)),
            "pinned_vertex_count": int(pinned.sum()),
        },
        "self_intersection_check": "CLEAR"
        if self_count == 0
        else "INTERSECTIONS_FOUND"
        if self_count is not None
        else checks,
        "tooth_collision_check": "CLEAR"
        if tooth_count == 0
        else "INTERSECTIONS_FOUND"
        if tooth_count is not None
        else checks,
        "surface_continuity_check": "SOURCE_TOPOLOGY_WITH_PINNED_BOUNDARIES"
        if topology_passed
        else "FAILED_TOPOLOGY_GATE",
        "observed_geometry_immutable": True,
    }
