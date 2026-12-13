"""Build a reviewable gingiva partition from TGNet's preserved face labels."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

GINGIVA_LABEL = 0
GINGIVA_SEGMENTATION_SCHEMA = "s4_gingiva_segmentation/v1"


def build_gingiva_segmentation(
    *,
    arch: str,
    source_mesh_sha256: str,
    corners: np.ndarray,
    source_face_ids: np.ndarray,
    face_instance_labels: np.ndarray,
    face_semantic_labels: np.ndarray,
) -> dict[str, object]:
    """Derive a gingiva mask and geometry diagnostics without changing model labels.

    A face is gingiva only when both TGNet's semantic and instance labels are zero.
    Conflicting labels remain reviewable and are never reassigned by geometry.
    """
    triangles = np.asarray(corners)
    source_ids = np.asarray(source_face_ids, dtype=np.int64)
    instance_labels = np.asarray(face_instance_labels, dtype=np.int32)
    semantic_labels = np.asarray(face_semantic_labels, dtype=np.int32)

    if arch not in {"upper", "lower"}:
        raise ValueError("Gingiva segmentation requires an upper or lower arch.")
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("Source geometry must contain finite triangular faces.")
    face_count = len(triangles)
    if not np.isfinite(triangles).all():
        raise ValueError("Source geometry contains non-finite coordinates.")
    arrays = (source_ids, instance_labels, semantic_labels)
    if any(array.shape != (face_count,) for array in arrays):
        raise ValueError(
            "TGNet labels and source-face mapping must align one-to-one with source faces."
        )
    if np.any(source_ids < 0) or not np.array_equal(
        np.sort(source_ids), np.arange(face_count, dtype=np.int64)
    ):
        raise ValueError("Source-face mapping must be a complete, one-to-one source-face mapping.")

    gingiva = (instance_labels == GINGIVA_LABEL) & (semantic_labels == GINGIVA_LABEL)
    tooth = (instance_labels > 0) & (semantic_labels > 0)
    unassigned = (instance_labels == -1) | (semantic_labels == -1)
    label_conflict = (instance_labels >= 0) & (semantic_labels >= 0) & ~gingiva & ~tooth
    uncertain = ((instance_labels == -2) | (semantic_labels == -2) | label_conflict) & ~unassigned

    vertex_ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)[1]
    face_vertices = vertex_ids.reshape(face_count, 3)
    edges = np.concatenate(
        (
            face_vertices[:, [0, 1]],
            face_vertices[:, [1, 2]],
            face_vertices[:, [2, 0]],
        )
    )
    edges.sort(axis=1)
    edge_faces = np.tile(np.arange(face_count, dtype=np.int64), 3)
    unique_edges, edge_group, edge_counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    grouped_order = np.argsort(edge_group, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(edge_counts)))

    manifold_groups = np.flatnonzero(edge_counts == 2)
    ordered_faces = edge_faces[grouped_order]
    left = ordered_faces[offsets[manifold_groups]]
    right = ordered_faces[offsets[manifold_groups] + 1]

    gingiva_faces = np.flatnonzero(gingiva)
    component_sizes = _connected_face_component_sizes(face_count, gingiva, left, right)
    interface = (gingiva[left] & tooth[right]) | (tooth[left] & gingiva[right])
    interface_groups = manifold_groups[interface]
    boundary_edges = unique_edges[interface_groups]
    boundary = _boundary_diagnostics(boundary_edges)

    neighbor_degree = np.bincount(np.r_[left, right], minlength=face_count)
    gingiva_neighbor_faces = np.concatenate(
        (left[gingiva[left] & tooth[right]], right[tooth[left] & gingiva[right]])
    )
    tooth_neighbor_faces = np.concatenate(
        (right[gingiva[left] & tooth[right]], left[tooth[left] & gingiva[right]])
    )
    tooth_neighbor_counts = np.bincount(gingiva_neighbor_faces, minlength=face_count)
    unique_neighbor_pairs = np.unique(
        np.column_stack((gingiva_neighbor_faces, instance_labels[tooth_neighbor_faces])),
        axis=0,
    )
    unique_tooth_count = np.bincount(
        unique_neighbor_pairs[:, 0] if len(unique_neighbor_pairs) else np.array([], dtype=np.int64),
        minlength=face_count,
    )
    enclosed_by_one_tooth = (
        gingiva & (neighbor_degree == 3) & (tooth_neighbor_counts == 3) & (unique_tooth_count == 1)
    )

    nonmanifold_groups = np.flatnonzero(edge_counts > 2)
    open_groups = np.flatnonzero(edge_counts == 1)
    nonmanifold_gingiva_edges = sum(
        bool(np.any(gingiva[ordered_faces[offsets[group] : offsets[group + 1]]]))
        for group in nonmanifold_groups
    )
    open_gingiva_edges = sum(
        bool(np.any(gingiva[ordered_faces[offsets[group] : offsets[group + 1]]]))
        for group in open_groups
    )

    return {
        "schema": GINGIVA_SEGMENTATION_SCHEMA,
        "arch": arch,
        "status": (
            "computed_requires_review" if len(gingiva_faces) else "not_detected_requires_review"
        ),
        "label": GINGIVA_LABEL,
        "label_source": "TGNet face_semantic_labels and face_instance_labels",
        "mask_rule": "semantic label 0 and instance label 0; conflicting faces are not reassigned",
        "source_mesh_sha256": source_mesh_sha256,
        "source_face_count": face_count,
        "mapped_face_count": face_count,
        "source_corner_count": face_count * 3,
        "source_face_mapping": {
            "status": "verified_identity"
            if np.array_equal(source_ids, np.arange(face_count, dtype=np.int64))
            else "verified_bijective",
            "method": "source_face_ids array preserved from TGNet output",
            "corner_mapping": (
                "model face row i maps to source_face_ids[i]; corner order is unchanged"
            ),
            "source_corner_count": face_count * 3,
            "topology_modified": False,
        },
        "source_face_indices": source_ids[gingiva_faces].tolist(),
        "provenance": "experimental",
        "fixture": False,
        "requires_review": True,
        "clinically_reviewed": False,
        "quality": {
            "gingiva_face_count": int(len(gingiva_faces)),
            "gingiva_coverage_fraction": float(len(gingiva_faces) / face_count),
            "gingiva_connected_component_count": len(component_sizes),
            "gingiva_component_face_counts": component_sizes,
            "tooth_face_count": int(np.count_nonzero(tooth)),
            "uncertain_face_count": int(np.count_nonzero(uncertain)),
            "unassigned_face_count": int(np.count_nonzero(unassigned)),
            "unmapped_face_count": 0,
            "conflicting_label_face_count": int(np.count_nonzero(label_conflict)),
            "tooth_gingiva_boundary_edge_count": int(len(boundary_edges)),
            "tooth_gingiva_boundary_component_count": boundary["component_count"],
            "tooth_gingiva_boundary_endpoint_count": boundary["endpoint_count"],
            "tooth_gingiva_boundary_branch_vertex_count": boundary["branch_vertex_count"],
            "gingiva_enclosed_by_single_tooth_candidate_count": int(
                np.count_nonzero(enclosed_by_one_tooth)
            ),
            "manifold_source_edge_count": int(len(manifold_groups)),
            "open_source_edge_count": int(len(open_groups)),
            "open_gingiva_edge_count": int(open_gingiva_edges),
            "nonmanifold_source_edge_count": int(len(nonmanifold_groups)),
            "nonmanifold_gingiva_edge_count": int(nonmanifold_gingiva_edges),
            "source_face_mapping_exact": True,
            "source_corner_mapping_exact": True,
            "source_topology_preserved": True,
            "geometry_evidence": "exact coordinate equality and shared source triangle edges",
            "clinical_accuracy_claim": False,
        },
    }


def _connected_face_component_sizes(
    face_count: int,
    selected_faces: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> list[int]:
    face_ids = np.flatnonzero(selected_faces)
    if not len(face_ids):
        return []
    local_id = np.full(face_count, -1, dtype=np.int64)
    local_id[face_ids] = np.arange(len(face_ids), dtype=np.int64)
    connected = selected_faces[left] & selected_faces[right]
    rows = np.r_[local_id[left[connected]], local_id[right[connected]]]
    cols = np.r_[local_id[right[connected]], local_id[left[connected]]]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(face_ids), len(face_ids)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False, return_labels=True)
    return sorted(
        (int(value) for value in np.bincount(labels)),
        reverse=True,
    )


def _boundary_diagnostics(boundary_edges: np.ndarray) -> dict[str, int]:
    if not len(boundary_edges):
        return {"component_count": 0, "endpoint_count": 0, "branch_vertex_count": 0}
    vertices = np.unique(boundary_edges)
    local_edges = np.searchsorted(vertices, boundary_edges)
    rows = np.r_[local_edges[:, 0], local_edges[:, 1]]
    cols = np.r_[local_edges[:, 1], local_edges[:, 0]]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    component_count, _ = connected_components(graph, directed=False, return_labels=True)
    degree = np.bincount(local_edges.reshape(-1), minlength=len(vertices))
    return {
        "component_count": int(component_count),
        "endpoint_count": int(np.count_nonzero(degree == 1)),
        "branch_vertex_count": int(np.count_nonzero(degree > 2)),
    }
