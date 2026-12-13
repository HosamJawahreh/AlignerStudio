"""Topology and measured-surface analysis for S13 source meshes."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from engines.reconstruction.s13_models import S13Mesh


def extract_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    source_face_ids: np.ndarray,
) -> S13Mesh:
    if len(faces) == 0:
        return S13Mesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            source_face_ids=np.empty(0, dtype=np.int64),
        )
    used_vertices, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return S13Mesh(
        vertices=np.asarray(vertices[used_vertices], dtype=np.float64),
        faces=inverse.reshape(-1, 3).astype(np.int64, copy=False),
        source_face_ids=np.asarray(source_face_ids, dtype=np.int64),
    )


def mesh_topology(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    if len(faces) == 0:
        return {
            "triangle_count": 0,
            "vertex_count": 0,
            "connected_components": 0,
            "component_triangle_counts": [],
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "watertight": False,
            "self_intersections": {"status": "not_evaluated"},
            "mean_adjacent_normal_angle_deg": None,
            "p95_adjacent_normal_angle_deg": None,
        }
    edge_rows = np.sort(
        np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
        axis=1,
    )
    _unique_edges, edge_counts = np.unique(edge_rows, axis=0, return_counts=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    components = mesh.split(only_watertight=False)
    normal_angles: np.ndarray = np.empty(0, dtype=np.float64)
    try:
        adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
        if len(adjacency):
            normals = np.asarray(mesh.face_normals, dtype=np.float64)
            dots = np.einsum("ij,ij->i", normals[adjacency[:, 0]], normals[adjacency[:, 1]])
            normal_angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    except (ValueError, IndexError):
        normal_angles = np.empty(0, dtype=np.float64)
    return {
        "triangle_count": int(len(faces)),
        "vertex_count": int(len(vertices)),
        "connected_components": int(len(components)),
        "component_triangle_counts": sorted(
            (int(len(component.faces)) for component in components),
            reverse=True,
        ),
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(edge_counts > 2)),
        "watertight": bool(mesh.is_watertight),
        "self_intersections": {
            "status": "not_evaluated",
            "reason": "No installed robust triangle-intersection backend was available.",
        },
        "mean_adjacent_normal_angle_deg": (
            float(np.mean(normal_angles)) if len(normal_angles) else None
        ),
        "p95_adjacent_normal_angle_deg": (
            float(np.percentile(normal_angles, 95)) if len(normal_angles) else None
        ),
    }


def surface_descriptors(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    curvature_sum = np.zeros(len(vertices), dtype=np.float64)
    curvature_count = np.zeros(len(vertices), dtype=np.int64)
    adjacency_edges = np.asarray(mesh.face_adjacency_edges, dtype=np.int64)
    adjacency_angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    if len(adjacency_edges):
        edge_lengths = np.linalg.norm(
            vertices[adjacency_edges[:, 0]] - vertices[adjacency_edges[:, 1]],
            axis=1,
        )
        valid = edge_lengths > np.finfo(np.float64).eps
        edge_values = adjacency_angles[valid] / edge_lengths[valid]
        edge_vertices = adjacency_edges[valid]
        np.add.at(curvature_sum, edge_vertices[:, 0], edge_values)
        np.add.at(curvature_sum, edge_vertices[:, 1], edge_values)
        np.add.at(curvature_count, edge_vertices[:, 0], 1)
        np.add.at(curvature_count, edge_vertices[:, 1], 1)
    curvature = np.divide(
        curvature_sum,
        curvature_count,
        out=np.zeros_like(curvature_sum),
        where=curvature_count > 0,
    )
    return face_normals, vertex_normals, curvature


def descriptive_landmarks(vertices: np.ndarray) -> dict[str, Any]:
    if len(vertices) == 0:
        return {"state": "no_measured_tooth_vertices"}
    minimum_ids = np.argmin(vertices, axis=0)
    maximum_ids = np.argmax(vertices, axis=0)
    return {
        "state": "measured_geometric_descriptors_not_clinical_landmarks",
        "centroid_mm": np.mean(vertices, axis=0).tolist(),
        "bounds_mm": np.stack((vertices.min(axis=0), vertices.max(axis=0))).tolist(),
        "axis_extrema_mm": {
            axis: {
                "minimum": vertices[int(minimum_ids[index])].tolist(),
                "maximum": vertices[int(maximum_ids[index])].tolist(),
            }
            for index, axis in enumerate(("x", "y", "z"))
        },
    }


def region_boundary_edges(
    faces: np.ndarray,
    face_regions: np.ndarray,
) -> tuple[np.ndarray, int]:
    edge_rows = np.sort(
        np.stack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=1)
        .reshape(-1, 2),
        axis=1,
    )
    unique_edges, inverse, counts = np.unique(
        edge_rows, axis=0, return_inverse=True, return_counts=True
    )
    owners = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    edge_has_gingiva = np.zeros(len(unique_edges), dtype=bool)
    edge_has_tooth = np.zeros(len(unique_edges), dtype=bool)
    np.logical_or.at(edge_has_gingiva, inverse, np.isin(face_regions[owners], (1, 3)))
    np.logical_or.at(edge_has_tooth, inverse, face_regions[owners] == 2)
    cervical = unique_edges[(counts == 2) & edge_has_gingiva & edge_has_tooth]
    return cervical.astype(np.int64, copy=False), int(np.count_nonzero(counts > 2))


def infer_boundary_gingiva_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    instances: np.ndarray,
    semantics: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Infer tissue attribution only for uncertain measured patches bridging tooth and gum."""
    known_tooth = instances > 0
    measured_gingiva = (instances == 0) & (semantics == 0)
    uncertain = ~(known_tooth | measured_gingiva)
    uncertain_ids = np.flatnonzero(uncertain)
    inferred = np.zeros(len(faces), dtype=bool)
    if not len(uncertain_ids):
        return inferred, {
            "candidate_component_count": 0,
            "accepted_component_count": 0,
            "accepted_source_triangle_count": 0,
        }

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    face_pairs = np.asarray(mesh.face_adjacency, dtype=np.int64)
    row_by_face = np.full(len(faces), -1, dtype=np.int64)
    row_by_face[uncertain_ids] = np.arange(len(uncertain_ids), dtype=np.int64)
    pair_is_uncertain = uncertain[face_pairs[:, 0]] & uncertain[face_pairs[:, 1]]
    uncertain_pairs = face_pairs[pair_is_uncertain]
    if len(uncertain_pairs):
        left = row_by_face[uncertain_pairs[:, 0]]
        right = row_by_face[uncertain_pairs[:, 1]]
        graph = coo_matrix(
            (np.ones(2 * len(left), dtype=np.int8), (np.r_[left, right], np.r_[right, left])),
            shape=(len(uncertain_ids), len(uncertain_ids)),
        ).tocsr()
    else:
        graph = coo_matrix(
            (len(uncertain_ids), len(uncertain_ids)), dtype=np.int8
        ).tocsr()
    component_count, component_by_row = connected_components(graph, directed=False)
    component_touches_gum = np.zeros(component_count, dtype=bool)
    component_touches_tooth = np.zeros(component_count, dtype=bool)

    for unknown_column, known_column in ((0, 1), (1, 0)):
        unknown_side = face_pairs[:, unknown_column]
        known_side = face_pairs[:, known_column]
        contact = uncertain[unknown_side] & ~uncertain[known_side]
        if not np.any(contact):
            continue
        component_ids = component_by_row[row_by_face[unknown_side[contact]]]
        np.logical_or.at(
            component_touches_gum,
            component_ids,
            measured_gingiva[known_side[contact]],
        )
        np.logical_or.at(
            component_touches_tooth,
            component_ids,
            known_tooth[known_side[contact]],
        )

    accepted_components = component_touches_gum & component_touches_tooth
    inferred[uncertain_ids] = accepted_components[component_by_row]
    sizes = np.bincount(component_by_row, minlength=component_count)
    return inferred, {
        "candidate_component_count": int(component_count),
        "accepted_component_count": int(np.count_nonzero(accepted_components)),
        "accepted_source_triangle_count": int(sizes[accepted_components].sum()),
    }


def largest_face_component(mesh: S13Mesh) -> tuple[S13Mesh, S13Mesh]:
    if len(mesh.faces) == 0:
        empty = S13Mesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            source_face_ids=np.empty(0, dtype=np.int64),
        )
        return empty, empty
    trimesh_mesh = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        process=False,
    )
    adjacency = np.asarray(trimesh_mesh.face_adjacency, dtype=np.int64)
    if len(adjacency):
        graph = coo_matrix(
            (
                np.ones(2 * len(adjacency), dtype=np.int8),
                (
                    np.r_[adjacency[:, 0], adjacency[:, 1]],
                    np.r_[adjacency[:, 1], adjacency[:, 0]],
                ),
            ),
            shape=(len(mesh.faces), len(mesh.faces)),
        ).tocsr()
        component_count, component_ids = connected_components(graph, directed=False)
        sizes = np.bincount(component_ids, minlength=component_count)
        primary_mask = component_ids == int(np.argmax(sizes))
    else:
        primary_mask = np.ones(len(mesh.faces), dtype=bool)
    primary = extract_mesh(
        mesh.vertices,
        mesh.faces[primary_mask],
        mesh.source_face_ids[primary_mask],
    )
    detached = extract_mesh(
        mesh.vertices,
        mesh.faces[~primary_mask],
        mesh.source_face_ids[~primary_mask],
    )
    return primary, detached
