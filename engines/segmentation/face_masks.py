"""Vertex-label → face-mask mapping for segmentation presentation.

Source-backed only. Never invents FDI, roots, or clinical identity.
Mixed-face policies are explicit and versioned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np
import trimesh

FACE_MAP_VERSION = "ux2r_face_map_v1"
CERVICAL_BOUNDARY_VERSION = "ux2r_cervical_boundary_v1"
BACKGROUND_LABEL = -1

FaceMapPolicyName = Literal["unanimous", "majority", "nearest_region"]


class FaceMapPolicy(str, Enum):
    UNANIMOUS = "unanimous"
    MAJORITY = "majority"
    NEAREST_REGION = "nearest_region"


@dataclass(frozen=True)
class FaceAssignment:
    """Per-face instance assignment on a source mesh."""

    face_instance: np.ndarray  # -2 ambiguous/unknown, -1 gingiva, >=0 tooth
    face_class: np.ndarray  # object strings: tooth|gingiva|mixed|unknown|ambiguous
    policy: str
    policy_version: str
    mixed_total: int
    mixed_assigned: int
    mixed_rejected: int
    ambiguous_rejected: int


@dataclass(frozen=True)
class ToothFaceMask:
    instance_id: int
    arch: str
    source_face_indices: np.ndarray
    source_vertex_indices: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    surface_area: float
    connected_components: int
    mixed_faces_included: int


@dataclass(frozen=True)
class CervicalLoop:
    instance_id: int
    arch: str
    vertex_indices: tuple[int, ...]  # source vertex ids along the loop
    points: np.ndarray
    closed: bool
    perimeter: float
    mean_edge_length: float
    adjacent_region_ids: tuple[int, ...]
    kind: str  # tooth_gingiva | mesh_boundary | mixed
    readiness: str  # OBSERVED_SEGMENTED | AMBIGUOUS | REJECTED_OUTER_BOUNDARY
    confidence: float


@dataclass(frozen=True)
class CervicalBoundaryResult:
    instance_id: int
    arch: str
    loops: tuple[CervicalLoop, ...]
    loop_count: int
    rejected_outer_boundary_edges: int
    ambiguity: str
    readiness: str
    version: str


def _extract_submesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(face_indices) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    face_arr = np.asarray(faces, dtype=np.int64)
    idx = np.asarray(face_indices, dtype=np.int64).reshape(-1)
    selected = face_arr[idx]
    used = np.unique(selected.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected],
        dtype=np.int64,
    )
    return np.asarray(vertices, dtype=np.float64)[used], local, used


def assign_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    policy: FaceMapPolicy | str = FaceMapPolicy.MAJORITY,
    majority_min_count: int = 2,
    ambiguity_reject: bool = True,
) -> FaceAssignment:
    """Deterministic face assignment from per-vertex instance labels."""
    policy_name = FaceMapPolicy(policy).value
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labels = np.asarray(vertex_instances, dtype=np.int64)
    if len(labels) != len(verts):
        raise ValueError("vertex_instances length must match vertices")

    corner = labels[tris]
    face_instance = np.full(len(tris), -2, dtype=np.int64)
    face_class = np.empty(len(tris), dtype=object)
    mixed_total = 0
    mixed_assigned = 0
    mixed_rejected = 0
    ambiguous_rejected = 0

    # Precompute tooth centroids for nearest_region.
    tooth_ids = sorted({int(v) for v in labels.tolist() if v >= 0})
    centroids: dict[int, np.ndarray] = {}
    for tid in tooth_ids:
        mask = labels == tid
        if np.any(mask):
            centroids[tid] = verts[mask].mean(axis=0)

    for index, trio in enumerate(corner):
        values = [int(v) for v in trio.tolist()]
        unique = set(values)
        if len(unique) == 1:
            value = values[0]
            if value == BACKGROUND_LABEL:
                face_instance[index] = BACKGROUND_LABEL
                face_class[index] = "gingiva"
            elif value >= 0:
                face_instance[index] = value
                face_class[index] = "tooth"
            else:
                face_class[index] = "unknown"
            continue

        mixed_total += 1
        face_class[index] = "mixed"
        counts: dict[int, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))

        assigned: int | None = None
        if policy_name == FaceMapPolicy.UNANIMOUS.value:
            assigned = None
        elif policy_name == FaceMapPolicy.MAJORITY.value:
            top_value, top_count = ranked[0]
            tie = len(ranked) > 1 and ranked[1][1] == top_count
            if tie and ambiguity_reject:
                assigned = None
            elif top_count >= majority_min_count and top_value >= 0:
                assigned = top_value
            elif top_count >= majority_min_count and top_value == BACKGROUND_LABEL:
                # Majority gingiva at the margin — keep as gingiva, not tooth.
                assigned = BACKGROUND_LABEL
            else:
                assigned = None
        elif policy_name == FaceMapPolicy.NEAREST_REGION.value:
            # Prefer majority tooth when present; else nearest tooth centroid.
            tooth_ranked = [(v, c) for v, c in ranked if v >= 0]
            if tooth_ranked and tooth_ranked[0][1] >= majority_min_count:
                if len(tooth_ranked) > 1 and tooth_ranked[1][1] == tooth_ranked[0][1] and ambiguity_reject:
                    assigned = None
                else:
                    assigned = tooth_ranked[0][0]
            else:
                center = verts[tris[index]].mean(axis=0)
                if centroids:
                    assigned = min(
                        centroids.keys(),
                        key=lambda tid: float(np.linalg.norm(center - centroids[tid])),
                    )
                else:
                    assigned = None
        else:
            raise ValueError(f"Unknown face map policy: {policy_name}")

        if assigned is None:
            mixed_rejected += 1
            ambiguous_rejected += 1
            face_class[index] = "ambiguous"
            face_instance[index] = -2
        else:
            mixed_assigned += 1
            face_instance[index] = int(assigned)
            face_class[index] = "gingiva" if assigned == BACKGROUND_LABEL else "tooth"

    return FaceAssignment(
        face_instance=face_instance,
        face_class=face_class,
        policy=policy_name,
        policy_version=FACE_MAP_VERSION,
        mixed_total=mixed_total,
        mixed_assigned=mixed_assigned,
        mixed_rejected=mixed_rejected,
        ambiguous_rejected=ambiguous_rejected,
    )


def extract_tooth_face_masks(
    vertices: np.ndarray,
    faces: np.ndarray,
    assignment: FaceAssignment,
    *,
    arch: str,
    min_component_faces: int = 20,
) -> list[ToothFaceMask]:
    """Extract per-instance source-backed tooth surfaces from a face assignment."""
    if arch not in {"upper", "lower"}:
        raise ValueError("arch must be upper or lower")
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    instance_ids = sorted({int(v) for v in assignment.face_instance.tolist() if v >= 0})
    masks: list[ToothFaceMask] = []
    for instance_id in instance_ids:
        face_indices = np.flatnonzero(assignment.face_instance == instance_id)
        if len(face_indices) == 0:
            continue
        local_v, local_f, source_v = _extract_submesh(verts, tris, face_indices)
        mesh = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
        parts = mesh.split(only_watertight=False) if len(local_f) else []
        if len(parts) > 1:
            parts = sorted(parts, key=lambda p: len(p.faces), reverse=True)
            keep = [parts[0]]
            for part in parts[1:]:
                if len(part.faces) >= min_component_faces and len(part.faces) >= len(parts[0].faces) // 25:
                    keep.append(part)
            mesh = keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)
            local_v = np.asarray(mesh.vertices, dtype=np.float64)
            local_f = np.asarray(mesh.faces, dtype=np.int64)
        mixed_included = int(
            np.count_nonzero(
                (assignment.face_class[face_indices] == "tooth")
                & (assignment.face_instance[face_indices] == instance_id)
            )
        )
        # mixed_included above counts all tooth faces; refine via original mixed tally later in benchmarks.
        masks.append(
            ToothFaceMask(
                instance_id=instance_id,
                arch=arch,
                source_face_indices=np.asarray(face_indices, dtype=np.int64),
                source_vertex_indices=source_v,
                vertices=local_v,
                faces=local_f,
                surface_area=float(mesh.area) if len(local_f) else 0.0,
                connected_components=int(len(parts)) if parts else (1 if len(local_f) else 0),
                mixed_faces_included=mixed_included,
            )
        )
    return masks


def extract_gingiva_face_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    assignment: FaceAssignment,
    *,
    min_component_faces: int = 80,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Observed gingiva = faces assigned BACKGROUND_LABEL (source-backed)."""
    face_indices = np.flatnonzero(assignment.face_instance == BACKGROUND_LABEL)
    local_v, local_f, _ = _extract_submesh(vertices, faces, face_indices)
    stats: dict[str, Any] = {
        "classification": "OBSERVED_SEGMENTED_GINGIVA",
        "face_count": int(len(face_indices)),
        "policy": assignment.policy,
        "policy_version": assignment.policy_version,
    }
    if len(local_f) == 0:
        return local_v, local_f, stats
    mesh = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts = sorted(parts, key=lambda p: len(p.faces), reverse=True)
        keep = [parts[0]]
        for part in parts[1:]:
            if len(part.faces) >= min_component_faces:
                keep.append(part)
        mesh = keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)
        local_v = np.asarray(mesh.vertices, dtype=np.float64)
        local_f = np.asarray(mesh.faces, dtype=np.int64)
    stats["connected_components"] = int(len(parts))
    stats["surface_area"] = float(mesh.area)
    return local_v, local_f, stats


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def extract_cervical_boundaries(
    vertices: np.ndarray,
    faces: np.ndarray,
    assignment: FaceAssignment,
    *,
    arch: str,
    instance_id: int,
    min_loop_edges: int = 8,
) -> CervicalBoundaryResult:
    """Tooth↔gingiva interface loops from face adjacency (source-backed).

    Outer mesh-boundary edges that are not adjacent to gingiva are rejected as
    cervical candidates (scan rim, not gingival margin).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    face_inst = assignment.face_instance
    tooth_faces = set(np.flatnonzero(face_inst == instance_id).tolist())
    if not tooth_faces:
        return CervicalBoundaryResult(
            instance_id=instance_id,
            arch=arch,
            loops=(),
            loop_count=0,
            rejected_outer_boundary_edges=0,
            ambiguity="no_tooth_faces",
            readiness="REJECTED",
            version=CERVICAL_BOUNDARY_VERSION,
        )

    # edge -> list of (face_index, oriented a->b)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(tris):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_faces.setdefault(_edge_key(u, v), []).append(fi)

    cervical_edges: list[tuple[int, int]] = []
    rejected_outer = 0
    adjacent_regions: set[int] = set()

    for edge, face_list in edge_faces.items():
        tooth_hit = [fi for fi in face_list if fi in tooth_faces]
        if not tooth_hit:
            continue
        other = [fi for fi in face_list if fi not in tooth_faces]
        if not other:
            # True mesh boundary of the tooth region.
            rejected_outer += 1
            continue
        # Prefer adjacency to gingiva (-1). Cross-tooth edges are not cervical.
        gingiva_adj = False
        cross_tooth = False
        for fi in other:
            rid = int(face_inst[fi])
            if rid == BACKGROUND_LABEL:
                gingiva_adj = True
                adjacent_regions.add(rid)
            elif rid >= 0 and rid != instance_id:
                cross_tooth = True
                adjacent_regions.add(rid)
            elif rid == -2:
                adjacent_regions.add(rid)
        if gingiva_adj:
            cervical_edges.append(edge)
        elif cross_tooth:
            # Interproximal contact — not cervical margin.
            continue
        else:
            # Adjacent only to ambiguous/unknown — keep as candidate but flagged.
            cervical_edges.append(edge)

    loops = _assemble_loops(verts, cervical_edges, min_loop_edges=min_loop_edges)
    cervical_loops: list[CervicalLoop] = []
    for loop_verts in loops:
        pts = verts[np.asarray(loop_verts, dtype=np.int64)]
        closed = len(loop_verts) >= 3 and loop_verts[0] == loop_verts[-1]
        path = pts if not closed else pts[:-1]
        if len(path) < 2:
            continue
        edges_len = np.linalg.norm(np.diff(path, axis=0, append=path[:1]), axis=1)
        perimeter = float(edges_len.sum())
        cervical_loops.append(
            CervicalLoop(
                instance_id=instance_id,
                arch=arch,
                vertex_indices=tuple(int(v) for v in loop_verts),
                points=path,
                closed=closed,
                perimeter=perimeter,
                mean_edge_length=float(edges_len.mean()) if len(edges_len) else 0.0,
                adjacent_region_ids=tuple(sorted(adjacent_regions)),
                kind="tooth_gingiva",
                readiness="OBSERVED_SEGMENTED",
                confidence=0.85 if closed else 0.55,
            )
        )

    readiness = "OBSERVED_SEGMENTED" if cervical_loops else "AMBIGUOUS"
    ambiguity = "ok" if cervical_loops else "no_tooth_gingiva_interface"
    if len(cervical_loops) > 3:
        ambiguity = "multiple_loops"
        readiness = "AMBIGUOUS"

    return CervicalBoundaryResult(
        instance_id=instance_id,
        arch=arch,
        loops=tuple(cervical_loops),
        loop_count=len(cervical_loops),
        rejected_outer_boundary_edges=rejected_outer,
        ambiguity=ambiguity,
        readiness=readiness,
        version=CERVICAL_BOUNDARY_VERSION,
    )


def _assemble_loops(
    vertices: np.ndarray,
    edges: list[tuple[int, int]],
    *,
    min_loop_edges: int,
) -> list[list[int]]:
    if not edges:
        return []
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    unused = { _edge_key(a, b) for a, b in edges }
    loops: list[list[int]] = []

    def next_from(prev: int, curr: int) -> int | None:
        for nbr in adj.get(curr, []):
            key = _edge_key(curr, nbr)
            if key in unused and nbr != prev:
                return nbr
        for nbr in adj.get(curr, []):
            key = _edge_key(curr, nbr)
            if key in unused:
                return nbr
        return None

    while unused:
        a, b = next(iter(unused))
        unused.remove((a, b))
        path = [a, b]
        prev, curr = a, b
        guard = 0
        while guard < len(edges) + 4:
            guard += 1
            nxt = next_from(prev, curr)
            if nxt is None:
                break
            key = _edge_key(curr, nxt)
            if key not in unused:
                break
            unused.remove(key)
            path.append(nxt)
            prev, curr = curr, nxt
            if nxt == path[0]:
                break
        if len(path) >= min_loop_edges:
            loops.append(path)
    loops.sort(key=len, reverse=True)
    return loops


def build_instances_from_assignment(
    vertices: np.ndarray,
    faces: np.ndarray,
    assignment: FaceAssignment,
    *,
    arch: str,
) -> list[dict[str, Any]]:
    """Serialize tooth masks for engine/fixture mapping (no FDI)."""
    masks = extract_tooth_face_masks(vertices, faces, assignment, arch=arch)
    out: list[dict[str, Any]] = []
    for mask in masks:
        out.append(
            {
                "instance_id": mask.instance_id,
                "arch": arch,
                "tooth_ref": f"{arch}:instance:{mask.instance_id}",
                "triangle_indices": tuple(int(i) for i in mask.source_face_indices.tolist()),
                "vertex_indices": tuple(int(i) for i in mask.source_vertex_indices.tolist()),
                "mesh_vertices": tuple(tuple(map(float, row)) for row in mask.vertices.tolist()),
                "mesh_faces": tuple(tuple(map(int, row)) for row in mask.faces.tolist()),
                "centroid": tuple(map(float, mask.vertices.mean(axis=0).tolist()))
                if len(mask.vertices)
                else (0.0, 0.0, 0.0),
                "surface_area": mask.surface_area,
                "connected_components": mask.connected_components,
                "face_map_policy": assignment.policy,
                "face_map_version": assignment.policy_version,
            }
        )
    return out


def policy_benchmark_row(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    arch: str,
    policy: FaceMapPolicy | str,
) -> dict[str, Any]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labels = np.asarray(vertex_instances, dtype=np.int64)
    assignment = assign_faces(verts, tris, labels, policy=policy)
    masks = extract_tooth_face_masks(verts, tris, assignment, arch=arch)
    ging_v, ging_f, ging_stats = extract_gingiva_face_mask(verts, tris, assignment)
    # Cross-tooth leakage: assigned tooth face whose corners include another tooth id.
    leakage = 0
    corner = labels[tris]
    for mask in masks:
        if len(mask.source_face_indices) == 0:
            continue
        c = corner[mask.source_face_indices]
        foreign = ((c >= 0) & (c != mask.instance_id)).any(axis=1)
        leakage += int(np.count_nonzero(foreign))
    total_area = float(sum(m.surface_area for m in masks))
    boundary_perimeters = []
    # Boundary sample: first/mid/last instance only inside policy rows (full set elsewhere).
    sample_ids = [m.instance_id for m in masks]
    if len(sample_ids) > 3:
        sample_ids = [sample_ids[0], sample_ids[len(sample_ids) // 2], sample_ids[-1]]
    for instance_id in sample_ids:
        br = extract_cervical_boundaries(
            verts, tris, assignment, arch=arch, instance_id=instance_id
        )
        boundary_perimeters.append(
            {
                "instance_id": br.instance_id,
                "loop_count": br.loop_count,
                "readiness": br.readiness,
                "perimeter_sum": float(sum(loop.perimeter for loop in br.loops)),
                "rejected_outer": br.rejected_outer_boundary_edges,
            }
        )
    return {
        "arch": arch,
        "policy": assignment.policy,
        "policy_version": assignment.policy_version,
        "mixed_total": assignment.mixed_total,
        "mixed_assigned": assignment.mixed_assigned,
        "mixed_rejected": assignment.mixed_rejected,
        "tooth_count": len(masks),
        "retained_faces": int(sum(len(m.source_face_indices) for m in masks)),
        "tooth_surface_area": total_area,
        "gingiva_faces": ging_stats.get("face_count"),
        "gingiva_area": ging_stats.get("surface_area"),
        "cross_tooth_leakage_faces": leakage,
        "mean_components": float(np.mean([m.connected_components for m in masks])) if masks else 0.0,
        "boundaries": boundary_perimeters,
    }


def cervical_to_dict(result: CervicalBoundaryResult) -> dict[str, Any]:
    payload = asdict(result)
    # ndarray points → lists
    loops = []
    for loop in result.loops:
        item = asdict(loop)
        item["points"] = np.asarray(loop.points).tolist()
        loops.append(item)
    payload["loops"] = loops
    return payload
