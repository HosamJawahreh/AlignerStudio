"""
Source-constrained presentation remesh via MeshLib.

PRESENTATION_ONLY / DERIVED_GEOMETRY:
- remesh / relax / hole cleanup on regions derived from source labels
- never invents teeth, roots, FDI, or clinical landmarks
- source scan bytes remain immutable (caller copies only)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

METHOD = "boundary_loop_plus_meshlib_remesh"
METHOD_VERSION = "2.0.0"
LIBRARY = "MeshLib"
LIBRARY_VERSION = "meshlib.mrmeshpy"


class MeshLibPresentationError(RuntimeError):
    """MeshLib presentation reconstruction failures."""


@dataclass(frozen=True)
class RemeshedPart:
    instance_id: int
    role: str  # tooth | gingiva
    vertices: np.ndarray
    faces: np.ndarray
    source_vertex_count: int
    source_face_count: int
    boundary_edges_before: int
    boundary_edges_after: int
    runtime_ms: float
    stats: dict[str, Any]


def meshlib_available() -> bool:
    try:
        import meshlib.mrmeshpy as mr  # noqa: F401

        return True
    except Exception:
        return False


def _require_mr():
    try:
        import meshlib.mrmeshpy as mr

        return mr
    except Exception as error:  # pragma: no cover
        raise MeshLibPresentationError(f"MeshLib unavailable: {error}") from error


def _numpy_to_mesh(mr: Any, vertices: np.ndarray, faces: np.ndarray) -> Any:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        raise MeshLibPresentationError("Cannot build MeshLib mesh from empty faces")
    Arr = mr.std_array_Vector3f_3
    vec = mr.std_vector_std_array_Vector3f_3()
    vec.resize(len(tris))
    for index, face in enumerate(tris):
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        vec[index] = Arr(
            [
                mr.Vector3f(float(verts[a, 0]), float(verts[a, 1]), float(verts[a, 2])),
                mr.Vector3f(float(verts[b, 0]), float(verts[b, 1]), float(verts[b, 2])),
                mr.Vector3f(float(verts[c, 0]), float(verts[c, 1]), float(verts[c, 2])),
            ]
        )
    return mr.MeshBuilder.fromPointTriples(vec)


def _mesh_to_numpy(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    points = mesh.points.vec
    vertices = np.asarray([[p.x, p.y, p.z] for p in points], dtype=np.float64)
    tri = mesh.topology.getAllTriVerts()
    faces = np.asarray([[int(t[0]), int(t[1]), int(t[2])] for t in tri], dtype=np.int64)
    return vertices, faces


def _boundary_edge_count(faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    return sum(1 for count in edges.values() if count == 1)


def _extract_labeled_submesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    *,
    instance_id: int | None,
    include_mixed: bool,
    dilate_rings: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract faces for one tooth (or gingiva when instance_id is None)."""
    labels = np.asarray(vertex_instances, dtype=np.int64)
    tris = np.asarray(faces, dtype=np.int64)
    corner = labels[tris]
    keep = np.zeros(len(tris), dtype=bool)
    for index, trio in enumerate(corner):
        values = {int(v) for v in trio.tolist()}
        if instance_id is None:
            # Gingiva: unanimous non-tooth.
            keep[index] = values == {-1}
            continue
        if values == {instance_id}:
            keep[index] = True
        elif include_mixed and instance_id in values:
            others = values - {instance_id}
            # Keep tooth↔gingiva mixed only — exclude tooth↔tooth bridges (interproximal webbing).
            if others and others.issubset({-1}):
                keep[index] = True

    face_mask = keep
    if dilate_rings > 0 and np.any(face_mask) and instance_id is not None:
        # Grow selection only into gingiva-labeled faces for cervical support.
        from collections import defaultdict

        edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, (a, b, c) in enumerate(tris.tolist()):
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_to_faces[key].append(fi)
        selected = set(np.nonzero(face_mask)[0].tolist())
        for _ in range(dilate_rings):
            frontier = set()
            for fi in selected:
                a, b, c = tris[fi].tolist()
                for u, v in ((a, b), (b, c), (c, a)):
                    key = (u, v) if u < v else (v, u)
                    for neighbor in edge_to_faces[key]:
                        if neighbor in selected:
                            continue
                        vals = {int(x) for x in labels[tris[neighbor]].tolist()}
                        if vals == {-1} or (instance_id in vals and vals.issubset({instance_id, -1})):
                            frontier.add(neighbor)
            selected |= frontier
        face_mask = np.zeros(len(tris), dtype=bool)
        face_mask[list(selected)] = True

    face_indices = np.nonzero(face_mask)[0]
    if len(face_indices) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            face_indices,
        )
    selected = tris[face_indices]
    used = np.unique(selected.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_faces = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected.tolist()],
        dtype=np.int64,
    )
    local_verts = np.asarray(vertices, dtype=np.float64)[used]
    return local_verts, local_faces, face_indices


def _reindex_submesh(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
        )
    used = np.unique(faces.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_faces = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in faces.tolist()],
        dtype=np.int64,
    )
    return np.asarray(vertices, dtype=np.float64)[used], local_faces


def _trim_gingiva_to_tooth_band(
    vertices: np.ndarray,
    faces: np.ndarray,
    tooth_vertices: np.ndarray,
    *,
    max_distance: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep gingiva faces whose vertices stay near reconstructed teeth (drop distant fringe)."""
    if len(faces) == 0 or len(tooth_vertices) == 0:
        return vertices, faces
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(tooth_vertices, dtype=np.float64))
    verts = np.asarray(vertices, dtype=np.float64)
    dists, _ = tree.query(verts, k=1)
    near = dists <= float(max_distance)
    keep_faces = np.all(near[faces], axis=1)
    if not np.any(keep_faces):
        return vertices, faces
    return _reindex_submesh(verts, faces[keep_faces])


def _drop_tiny_components(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_faces: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    if len(faces) == 0:
        return vertices, faces, 0
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    components = mesh.split(only_watertight=False)
    if not components:
        return vertices, faces, 0
    kept = [c for c in components if len(c.faces) >= min_faces]
    if not kept:
        kept = [max(components, key=lambda c: len(c.faces))]
    merged = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    removed = int(len(faces) - len(merged.faces))
    return (
        np.asarray(merged.vertices, dtype=np.float64),
        np.asarray(merged.faces, dtype=np.int64),
        removed,
    )


def remesh_source_constrained(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_edge_len: float = 0.28,
    relax_iters: int = 4,
    project: bool = True,
    fill_small_holes: bool = True,
    # Prefer filling larger cervical openings so the fair boundary is a real loop.
    max_hole_edges: int = 400,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Remesh a source-supported region with MeshLib; project back onto original."""
    mr = _require_mr()
    started = time.perf_counter()
    src_v = np.asarray(vertices, dtype=np.float64)
    src_f = np.asarray(faces, dtype=np.int64)
    if len(src_f) < 12:
        return src_v, src_f, {"ok": False, "error": "too_few_faces", "skipped": True}

    mesh = _numpy_to_mesh(mr, src_v, src_f)
    before_faces = int(mesh.topology.numValidFaces())
    before_verts = int(mesh.points.size())

    if fill_small_holes:
        try:
            # Close tiny boundary loops that create jagged cervical silhouettes.
            holes = mr.findRightBoundary(mesh.topology)
            edge_ids = []
            for hole in holes:
                size = int(hole.size()) if hasattr(hole, "size") else len(hole)
                if 3 <= size <= int(max_hole_edges):
                    edge_ids.append(hole[0])
            if edge_ids:
                edges = mr.std_vector_EdgeId() if hasattr(mr, "std_vector_EdgeId") else None
                if edges is not None:
                    edges.resize(len(edge_ids))
                    for i, e in enumerate(edge_ids):
                        edges[i] = e
                    mr.fillHoles(mesh, edges)
                else:
                    for e in edge_ids:
                        try:
                            mr.fillHole(mesh, e)
                        except Exception:
                            pass
        except Exception:
            pass

    settings = mr.RemeshSettings()
    settings.targetEdgeLen = float(target_edge_len)
    settings.maxEdgeSplits = max(50_000, before_faces * 4)
    settings.finalRelaxIters = int(max(0, relax_iters))
    settings.projectOnOriginalMesh = bool(project)
    settings.finalRelaxNoShrinkage = True
    remesh_ok = bool(mr.remesh(mesh, settings))

    # Smooth region boundary contour (cervical) without inventing anatomy.
    try:
        region = mesh.topology.getValidFaces()
        mr.smoothRegionBoundary(mesh, region, 12)
    except Exception:
        pass

    # Additional mild relax for cervical fringe without strong detail erasure.
    try:
        rp = mr.MeshRelaxParams()
        rp.iterations = 3
        rp.force = 0.2
        mr.relax(mesh, rp)
    except Exception:
        pass

    out_v, out_f = _mesh_to_numpy(mesh)
    out_v, out_f, dropped = _drop_tiny_components(out_v, out_f, min_faces=40)
    stats = {
        "ok": remesh_ok,
        "before_vertices": before_verts,
        "before_faces": before_faces,
        "after_vertices": int(len(out_v)),
        "after_faces": int(len(out_f)),
        "dropped_component_faces": dropped,
        "target_edge_len": float(target_edge_len),
        "relax_iters": int(relax_iters),
        "project_on_original": bool(project),
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "library": LIBRARY,
        "method": METHOD,
        "method_version": METHOD_VERSION,
    }
    return out_v, out_f, stats


def reconstruct_arch_presentation(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    tooth_target_edge_len: float = 0.26,
    gingiva_target_edge_len: float = 0.35,
    case_id: str = "",
    boundary_variant: str = "D_harmonic_igl_isoline",
    markers: list[list[float]] | None = None,
    doctor_boundary_overrides: dict[int, list[list[float]]] | None = None,
    source_scan_sha256: str = "",
    segmentation_artifact_id: str | None = None,
    precomputed_boundary_package: Any | None = None,
) -> tuple[list[RemeshedPart], dict[str, Any]]:
    """
    R11: boundary reconstruction → loop-constrained cut → MeshLib remesh.

    Source vertices/faces are not mutated; outputs are presentation derivatives.
    """
    if not meshlib_available():
        raise MeshLibPresentationError("MeshLib is not importable in this environment")

    from engines.reconstruction.presentation_boundary import (
        BoundaryVariant,
        cut_gingiva_exterior_to_loops,
        cut_tooth_region_by_labels,
        cut_tooth_region_by_loop,
        extract_presentation_boundaries,
    )

    labels = np.asarray(vertex_instances, dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)

    if precomputed_boundary_package is not None:
        boundary_pkg = precomputed_boundary_package
    else:
        boundary_pkg = extract_presentation_boundaries(
            case_id=case_id or "unknown",
            arch=arch,
            vertices=verts,
            faces=tris,
            vertex_instances=labels,
            variant=BoundaryVariant(boundary_variant),
            source_scan_sha256=source_scan_sha256,
            segmentation_artifact_id=segmentation_artifact_id,
            markers=markers,
            doctor_boundary_overrides=doctor_boundary_overrides,
        )

    # Prefer refined face labels for the cut; fall back to vertex labels.
    face_labels = boundary_pkg.refined_face_labels
    if face_labels is None:
        # Majority face assignment from original vertex labels
        from engines.segmentation.face_masks import FaceMapPolicy, assign_faces

        face_labels = assign_faces(
            verts, tris, labels, policy=FaceMapPolicy.MAJORITY
        ).face_instance
        face_labels = face_labels.copy()
        face_labels[face_labels == -2] = -1

    work_vertex_labels = (
        boundary_pkg.refined_vertex_labels
        if boundary_pkg.refined_vertex_labels is not None
        else labels
    )

    tooth_ids = sorted({int(v) for v in face_labels.tolist() if v >= 0})
    parts: list[RemeshedPart] = []
    warnings: list[str] = list(boundary_pkg.warnings)
    boundary_stats: dict[str, Any] = {
        "variant": boundary_pkg.variant,
        "accepted": sum(1 for a in boundary_pkg.artifacts if a.accepted),
        "rejected": sum(1 for a in boundary_pkg.artifacts if not a.accepted),
        "artifacts": [a.to_dict() for a in boundary_pkg.artifacts],
        "boundary_runtime_ms": boundary_pkg.runtime_ms,
    }

    for instance_id in tooth_ids:
        t0 = time.perf_counter()
        art = next(
            (a for a in boundary_pkg.artifacts if a.tooth_instance_id == instance_id),
            None,
        )
        if art is not None and art.accepted and art.boundary_source_vertex_indices:
            # FRC-03: prefer unanimous tooth faces only (no gingiva dilation in tooth remesh).
            local_v, local_f, face_idx = cut_tooth_region_by_labels(
                verts, tris, face_labels, instance_id=instance_id
            )
            # Drop any accidental BACKGROUND faces that loop-cut previously pulled in.
            # (cut_tooth_region_by_labels already unanimous for instance_id.)
            cut_method = "unanimous_tooth_faces"
            # Still use loop as barrier metadata for gingiva; tooth region is label-unanimous.
        else:
            local_v, local_f, face_idx = cut_tooth_region_by_labels(
                verts, tris, face_labels, instance_id=instance_id
            )
            cut_method = "label_faces"
        be_before = _boundary_edge_count(local_f)
        if len(local_f) < 20:
            warnings.append(f"{arch}:{instance_id}: too few faces ({len(local_f)}); skipped remesh")
            continue
        out_v, out_f, stats = remesh_source_constrained(
            local_v,
            local_f,
            target_edge_len=tooth_target_edge_len,
            relax_iters=2,
            project=True,
            fill_small_holes=True,
        )
        from scipy.spatial import cKDTree

        tree = cKDTree(local_v)
        dists, _ = tree.query(out_v, k=1)
        mean_dist = float(np.mean(dists)) if len(dists) else 0.0
        if mean_dist > 0.45:
            warnings.append(
                f"{arch}:{instance_id}: remesh drift {mean_dist:.3f}; reverting to source faces"
            )
            out_v, out_f = local_v, local_f
            stats = {**stats, "reverted_to_source_faces": True, "mean_dist": mean_dist}
        parts.append(
            RemeshedPart(
                instance_id=instance_id,
                role="tooth",
                vertices=out_v,
                faces=out_f,
                source_vertex_count=int(len(local_v)),
                source_face_count=int(len(local_f)),
                boundary_edges_before=be_before,
                boundary_edges_after=_boundary_edge_count(out_f),
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                stats={
                    **stats,
                    "source_face_count": int(len(face_idx)),
                    "mean_dist": mean_dist,
                    "boundary_accepted": bool(art.accepted) if art else False,
                    "boundary_perimeter": float(art.perimeter) if art else None,
                    "boundary_projection_rmse": float(art.source_projection_rmse)
                    if art
                    else None,
                    "cut_method": cut_method,
                },
            )
        )

    loops = [
        a.boundary_source_vertex_indices
        for a in boundary_pkg.artifacts
        if a.accepted and a.boundary_source_vertex_indices
    ]
    g_v, g_f, g_idx = cut_gingiva_exterior_to_loops(
        verts,
        tris,
        face_labels,
        loops=loops,
        max_distance_to_tooth=3.2,
    )
    g_v, g_f, dropped = _drop_tiny_components(g_v, g_f, min_faces=80)
    gingiva_stats: dict[str, Any] = {
        "source_faces": int(len(g_idx)),
        "dropped": dropped,
        "cut_method": "exterior_to_loops",
        "loop_count": len(loops),
    }
    if len(g_f) >= 80:
        t0 = time.perf_counter()
        be_before = _boundary_edge_count(g_f)
        out_v, out_f, stats = remesh_source_constrained(
            g_v,
            g_f,
            target_edge_len=gingiva_target_edge_len,
            relax_iters=5,
            project=True,
            fill_small_holes=True,
            max_hole_edges=200,
        )
        parts.append(
            RemeshedPart(
                instance_id=-1,
                role="gingiva",
                vertices=out_v,
                faces=out_f,
                source_vertex_count=int(len(g_v)),
                source_face_count=int(len(g_f)),
                boundary_edges_before=be_before,
                boundary_edges_after=_boundary_edge_count(out_f),
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                stats={**stats, **gingiva_stats},
            )
        )
    else:
        warnings.append(f"{arch}: gingiva faces too few for remesh ({len(g_f)})")

    summary = {
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "library": LIBRARY,
        "library_version": LIBRARY_VERSION,
        "tooth_count": sum(1 for p in parts if p.role == "tooth"),
        "has_gingiva": any(p.role == "gingiva" for p in parts),
        "warnings": warnings,
        "truth_class": "PRESENTATION_ONLY",
        "clinical_truth_unchanged": True,
        "boundary": boundary_stats,
    }
    return parts, summary, boundary_pkg
