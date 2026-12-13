"""Topology-supported decoding of TGNet's per-corner semantic and instance labels."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

POSTPROCESSING_STAGE = "tgnet_topology_supported_corner_vote"
POSTPROCESSING_VERSION = "2.1.0"
POSTPROCESSING_CONFIG = {
    "mode": "one_pass_topology_supported_corner_pair_vote",
    "corner_vote": "at least two of three corners agree on the same semantic and instance pair",
    "topology_support": "at least one original confident edge-neighbor has that pair",
    "conflict_guard": (
        "reject if any original confident neighbor or adjacent uncertain 2-of-3 prediction has another pair"
    ),
    "propagation": "none; newly corrected faces do not support other corrections",
    "uncalibrated_confidence_created": False,
    "deletes_faces": False,
    "merges_instance_ids": False,
    "changes_original_confident_labels": False,
}

REGION_RECOVERY_STAGE = "tgnet_boundary_geodesic_region_recovery"
REGION_RECOVERY_VERSION = "3.1.0"
REGION_RECOVERY_CONFIG = {
    "parent_stage": POSTPROCESSING_STAGE,
    "mode": "frozen_snapshot_bounded_geodesic_patch_recovery",
    "maximum_patch_faces": 128,
    "maximum_patch_extent_local_edge_multiples": 12.0,
    "maximum_geodesic_depth_local_edge_multiples": 6.0,
    "minimum_strong_joint_pair_vote_fraction": 1.0,
    "minimum_same_pair_corner_presence_fraction": 1.0,
    "competing_strong_corner_pair_votes_allowed": 0,
    "boundary_requirement": "all source-edge neighbors share one positive tooth semantic-instance pair",
    "source_topology_requirement": "closed two-face manifold edges and valid shared-edge geometry",
    "normal_compatibility": "minimum winding-adjusted adjacent-face normal dot >= 0.25 and median >= 0.65",
    "propagation": "none; all region decisions use one frozen v2 label snapshot",
    "source_face_identity_preserved": True,
    "uncalibrated_confidence_created": False,
    "changes_original_confident_labels": False,
    "merges_instance_ids": False,
    "disconnected_identity_review": "report every source-connected component without choosing a largest-component identity anchor",
}


@dataclass(frozen=True)
class GeometryCorrectionResult:
    face_instance_labels: np.ndarray
    face_semantic_labels: np.ndarray
    changed_face_ids: np.ndarray
    changed_face_records: tuple[dict, ...]
    review_regions: tuple[dict, ...]
    summary: dict


@dataclass(frozen=True)
class ProductionGeometryCorrectionResult:
    """Production v3 labels with the v2 snapshot and correction lineage retained."""

    face_instance_labels: np.ndarray
    face_semantic_labels: np.ndarray
    changed_face_ids: np.ndarray
    changed_face_records: tuple[dict, ...]
    recovered_face_ids: np.ndarray
    review_regions: tuple[dict, ...]
    v2_result: GeometryCorrectionResult
    summary: dict


def _face_edge_adjacency(corners: np.ndarray, *, unsafe_faces: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build sparse edge-sharing source-face pairs without an all-pairs matrix."""
    corners = np.asarray(corners)
    if corners.ndim != 3 or corners.shape[1:] != (3, 3):
        raise ValueError("Source geometry must have shape (face_count, 3, 3).")
    face_count = len(corners)
    if face_count == 0 or not np.isfinite(corners).all():
        raise ValueError("Source geometry is empty or contains non-finite coordinates.")

    _, vertex_ids = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    faces = vertex_ids.reshape(-1, 3)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges.sort(axis=1)
    edge_face = np.tile(np.arange(face_count, dtype=np.int64), 3)
    _, edge_group, edge_counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    grouped_order = np.argsort(edge_group, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(edge_counts)))
    two_face_edges = np.flatnonzero(edge_counts == 2)
    left = edge_face[grouped_order[offsets[two_face_edges]]]
    right = edge_face[grouped_order[offsets[two_face_edges] + 1]]

    nonmanifold_edges = np.flatnonzero(edge_counts > 2)
    if unsafe_faces is not None:
        unsafe_faces[edge_face[edge_counts[edge_group] != 2]] = True
    if len(nonmanifold_edges):
        extra_left: list[np.ndarray] = []
        extra_right: list[np.ndarray] = []
        for edge_id in nonmanifold_edges:
            incident = edge_face[grouped_order[offsets[edge_id] : offsets[edge_id + 1]]]
            extra_left.append(np.full(len(incident) - 1, incident[0], dtype=np.int64))
            extra_right.append(incident[1:])
        left = np.concatenate((left, *extra_left))
        right = np.concatenate((right, *extra_right))

    valid = left != right
    left, right = left[valid], right[valid]
    return (
        left,
        right,
        np.bincount(np.r_[left, right], minlength=face_count),
        int(len(nonmanifold_edges)),
    )


def _component_graph(labels: np.ndarray, left: np.ndarray, right: np.ndarray, *, uncertain: bool):
    if uncertain:
        selected = (labels[left] == -2) & (labels[right] == -2)
    else:
        selected = (labels[left] > 0) & (labels[left] == labels[right])
    a, b = left[selected], right[selected]
    rows, cols = np.r_[a, b], np.r_[b, a]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(labels), len(labels)),
    ).tocsr()
    _, component_id = connected_components(graph, directed=False, return_labels=True)
    return component_id


def _counts(values: np.ndarray) -> dict[str, int]:
    keys, counts = np.unique(values, return_counts=True)
    return {str(int(key)): int(count) for key, count in zip(keys, counts, strict=True)}


def _corner_pair_majority(
    corner_instances: np.ndarray, corner_semantics: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the most common joint (semantic, instance) corner pair per face."""
    best_instances = np.full(len(corner_instances), -1, dtype=np.int32)
    best_semantics = np.full(len(corner_semantics), -1, dtype=np.int32)
    best_votes = np.zeros(len(corner_instances), dtype=np.int8)
    for corner in range(3):
        matches = (corner_instances == corner_instances[:, corner, None]) & (
            corner_semantics == corner_semantics[:, corner, None]
        )
        vote_count = matches.sum(axis=1)
        better = vote_count > best_votes
        best_instances[better] = corner_instances[better, corner]
        best_semantics[better] = corner_semantics[better, corner]
        best_votes[better] = vote_count[better]
    return best_instances, best_semantics, best_votes


def _component_sizes_by_instance(
    labels: np.ndarray, component_ids: np.ndarray
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for instance_id in np.unique(labels[labels > 0]):
        ids, sizes = np.unique(component_ids[labels == instance_id], return_counts=True)
        del ids
        result[str(int(instance_id))] = [
            int(value) for value in np.sort(sizes)[::-1]
        ]
    return result


def correct_tgnet_geometry(
    *,
    corners: np.ndarray,
    source_face_ids: np.ndarray,
    face_instance_labels: np.ndarray,
    face_semantic_labels: np.ndarray,
    corner_instance_labels: np.ndarray,
    corner_semantic_labels: np.ndarray,
) -> GeometryCorrectionResult:
    """Correct anchored mixed-corner faces and retain unsupported regions uncertain.

    A face can change only when two of its three original TGNet corners predict the
    same semantic/instance pair, at least one source-edge neighbor was originally
    confident for that pair, all originally confident neighbors agree, and no
    edge-adjacent uncertain face has a different 2-of-3 pair. The decision is
    simultaneous and one-pass: corrected faces cannot propagate labels.
    """
    started = perf_counter()
    corners = np.asarray(corners, dtype=np.float32)
    source_face_ids = np.asarray(source_face_ids, dtype=np.int64)
    original_instances = np.asarray(face_instance_labels, dtype=np.int32)
    original_semantics = np.asarray(face_semantic_labels, dtype=np.int32)
    corner_instances = np.asarray(corner_instance_labels, dtype=np.int32)
    corner_semantics = np.asarray(corner_semantic_labels, dtype=np.int32)
    face_count = len(corners)
    if source_face_ids.shape != (face_count,) or not np.array_equal(
        source_face_ids, np.arange(face_count, dtype=np.int64)
    ):
        raise ValueError("Postprocessing requires the exact identity source-face map.")
    if original_instances.shape != (face_count,) or original_semantics.shape != (face_count,):
        raise ValueError("Face labels do not match source-face count.")
    if corner_instances.shape != (face_count * 3,) or corner_semantics.shape != (
        face_count * 3,
    ):
        raise ValueError("Corner labels do not match the source triangle stream.")

    left, right, face_degree, nonmanifold_edges = _face_edge_adjacency(corners)
    corner_instances_3 = corner_instances.reshape(face_count, 3)
    corner_semantics_3 = corner_semantics.reshape(face_count, 3)
    majority_instances, majority_semantics, majority_votes = _corner_pair_majority(
        corner_instances_3, corner_semantics_3
    )
    candidates = (
        (original_instances == -2)
        & (majority_votes >= 2)
        & (majority_instances >= 0)
        & (majority_semantics >= 0)
    )
    original_known = (original_instances >= 0) & (original_semantics >= 0)
    same_label_support = np.zeros(face_count, dtype=np.int16)
    conflicting_neighbor_count = np.zeros(face_count, dtype=np.int16)

    # Original confident neighbors anchor a correction. Any different confident
    # label blocks it, including gingiva and other tooth instances.
    for source, neighbor in ((left, right), (right, left)):
        edge_mask = candidates[source] & original_known[neighbor]
        candidate_faces = source[edge_mask]
        neighbor_faces = neighbor[edge_mask]
        same = (majority_instances[candidate_faces] == original_instances[neighbor_faces]) & (
            majority_semantics[candidate_faces] == original_semantics[neighbor_faces]
        )
        np.add.at(same_label_support, candidate_faces, same.astype(np.int16))
        np.add.at(conflicting_neighbor_count, candidate_faces, (~same).astype(np.int16))

    # Adjacent uncertain faces can carry a competing model majority even though
    # the strict face decoder left both uncertain. Keep both sides of that
    # predicted boundary unresolved.
    for source, neighbor in ((left, right), (right, left)):
        edge_mask = candidates[source] & candidates[neighbor]
        candidate_faces = source[edge_mask]
        neighbor_faces = neighbor[edge_mask]
        different_pair = (
            (majority_instances[candidate_faces] != majority_instances[neighbor_faces])
            | (majority_semantics[candidate_faces] != majority_semantics[neighbor_faces])
        )
        np.add.at(
            conflicting_neighbor_count,
            candidate_faces,
            different_pair.astype(np.int16),
        )

    changed_mask = candidates & (same_label_support > 0) & (conflicting_neighbor_count == 0)
    changed_face_ids = source_face_ids[changed_mask]
    instances = original_instances.copy()
    semantics = original_semantics.copy()
    instances[changed_mask] = majority_instances[changed_mask]
    semantics[changed_mask] = majority_semantics[changed_mask]

    # Correction provenance records every changed source face and its model vote
    # plus exact original confident source-face support.
    support_faces: dict[int, list[int]] = {int(face): [] for face in changed_face_ids}
    for source, neighbor in ((left, right), (right, left)):
        edge_mask = changed_mask[source] & original_known[neighbor]
        candidate_faces = source[edge_mask]
        neighbor_faces = neighbor[edge_mask]
        same = (instances[candidate_faces] == original_instances[neighbor_faces]) & (
            semantics[candidate_faces] == original_semantics[neighbor_faces]
        )
        for source_face, neighbor_face in zip(
            candidate_faces[same], neighbor_faces[same], strict=True
        ):
            support_faces[int(source_face)].append(int(source_face_ids[neighbor_face]))
    changed_records = tuple(
        {
            "source_face_id": int(face),
            "instance_before": int(original_instances[face]),
            "semantic_before": int(original_semantics[face]),
            "instance_after": int(instances[face]),
            "semantic_after": int(semantics[face]),
            "corner_pair_votes": [
                {"semantic_id": int(sem), "instance_id": int(ins)}
                for sem, ins in zip(
                    corner_semantics_3[face], corner_instances_3[face], strict=True
                )
            ],
            "winning_corner_pair_votes": int(majority_votes[face]),
            "same_label_support_source_face_ids": sorted(set(support_faces[int(face)])),
        }
        for face in changed_face_ids
    )

    before_component_ids = _component_graph(
        original_instances, left, right, uncertain=False
    )
    after_component_ids = _component_graph(instances, left, right, uncertain=False)
    component_sizes_before = _component_sizes_by_instance(
        original_instances, before_component_ids
    )
    component_sizes_after = _component_sizes_by_instance(instances, after_component_ids)
    component_sizes_by_instance: dict[str, dict[str, list[int]]] = {}
    for instance_id in sorted(
        set(component_sizes_before) | set(component_sizes_after), key=int
    ):
        component_sizes_by_instance[instance_id] = {
            "before": component_sizes_before.get(instance_id, []),
            "after": component_sizes_after.get(instance_id, []),
        }

    face_area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    ) * 0.5
    centroids = corners.mean(axis=1)
    regions: list[dict] = []
    unresolved_instance_component_count = 0
    unresolved_secondary_faces = 0
    identity_review_component_count = 0
    identity_review_face_count = 0

    # A disconnected identity has no topology-supported anchor. Report every
    # component, including the largest, and preserve every model label. Choosing
    # the largest component as the identity authority would be an unsupported
    # anatomical assumption.
    for instance_id in np.unique(instances[instances > 0]):
        assigned_faces = np.flatnonzero(instances == instance_id)
        ids, sizes = np.unique(after_component_ids[assigned_faces], return_counts=True)
        if len(ids) < 2:
            continue
        # Stable ordering by the component's first source face, never by size.
        components = [
            (
                int(component_id),
                int(size),
                assigned_faces[after_component_ids[assigned_faces] == component_id],
            )
            for component_id, size in zip(ids, sizes, strict=True)
        ]
        components.sort(key=lambda item: int(source_face_ids[item[2]].min()))
        unresolved_instance_component_count += len(components) - 1
        unresolved_secondary_faces += int(sum(size for _, size, _ in components[1:]))
        identity_review_component_count += len(components)
        identity_review_face_count += int(sum(size for _, size, _ in components))
        for component_index, (component_id, size, component_faces) in enumerate(
            components, start=1
        ):
            component_faces = assigned_faces[
                after_component_ids[assigned_faces] == component_id
            ]
            component_points = centroids[component_faces]
            component_membership = np.zeros(face_count, dtype=bool)
            component_membership[component_faces] = True
            crossing = component_membership[left] ^ component_membership[right]
            left_in = component_membership[left[crossing]]
            outside_faces = np.r_[right[crossing][left_in], left[crossing][~left_in]]
            detail = {
                "kind": "disconnected_tooth_instance_component",
                "decision": "retained_unresolved",
                "identity_status": "requires_review",
                "reason": (
                    "this instance has multiple disconnected source-mesh components; no component "
                    "is selected as the identity anchor and no safe bridge was established"
                ),
                "instance_id": int(instance_id),
                "semantic_ids": _counts(semantics[component_faces]),
                "component_index_by_source_order": int(component_index),
                "component_count_for_instance": int(len(components)),
                "face_count": int(size),
                "source_face_ids": source_face_ids[component_faces].tolist(),
                "centroid_source_units": [
                    float(value) for value in component_points.mean(axis=0)
                ],
                "bbox_extent_source_units": [
                    float(value)
                    for value in component_points.max(axis=0)
                    - component_points.min(axis=0)
                ],
                "surface_area_source_units2": float(face_area[component_faces].sum()),
                "adjacent_label_counts": _counts(instances[outside_faces]),
                "source_boundary_face_count": int(
                    np.count_nonzero(face_degree[component_faces] < 3)
                ),
            }
            regions.append(detail)

    uncertain_component_ids = _component_graph(instances, left, right, uncertain=True)
    uncertain_faces = instances == -2
    uncertain_face_ids = np.flatnonzero(uncertain_faces)
    uncertain_patch_labels = uncertain_component_ids[uncertain_face_ids]
    patch_order = np.argsort(uncertain_patch_labels, kind="stable")
    sorted_patch_labels = uncertain_patch_labels[patch_order]
    sorted_patch_faces = uncertain_face_ids[patch_order]
    patch_ids, patch_starts, patch_sizes = np.unique(
        sorted_patch_labels, return_index=True, return_counts=True
    )

    # Group patch boundaries once. This keeps review generation linearithmic in
    # mesh edges instead of scanning the full edge list for every tiny component.
    left_uncertain = uncertain_faces[left]
    right_uncertain = uncertain_faces[right]
    different_uncertain_components = (
        left_uncertain
        & right_uncertain
        & (uncertain_component_ids[left] != uncertain_component_ids[right])
    )
    boundary_edge_mask = (left_uncertain ^ right_uncertain) | different_uncertain_components
    boundary_uncertain_faces = np.where(left_uncertain, left, right)[boundary_edge_mask]
    boundary_outside_faces = np.where(left_uncertain, right, left)[boundary_edge_mask]
    boundary_patch_ids = uncertain_component_ids[boundary_uncertain_faces]
    boundary_order = np.argsort(boundary_patch_ids, kind="stable")
    sorted_boundary_patch_ids = boundary_patch_ids[boundary_order]
    sorted_boundary_outside_faces = boundary_outside_faces[boundary_order]
    boundary_patch_ids_unique, boundary_starts, boundary_sizes = np.unique(
        sorted_boundary_patch_ids, return_index=True, return_counts=True
    )
    boundary_start_by_patch = {
        int(component_id): (int(start), int(size))
        for component_id, start, size in zip(
            boundary_patch_ids_unique, boundary_starts, boundary_sizes, strict=True
        )
    }
    boundary_edge_count = np.bincount(boundary_patch_ids, minlength=face_count)
    open_face_mask = uncertain_faces & (face_degree != 3)
    open_face_count = np.bincount(
        uncertain_component_ids[open_face_mask], minlength=face_count
    )
    min_boundary_instance = np.full(face_count, np.iinfo(np.int32).max, dtype=np.int32)
    max_boundary_instance = np.full(face_count, np.iinfo(np.int32).min, dtype=np.int32)
    min_boundary_semantic = np.full(face_count, np.iinfo(np.int32).max, dtype=np.int32)
    max_boundary_semantic = np.full(face_count, np.iinfo(np.int32).min, dtype=np.int32)
    np.minimum.at(min_boundary_instance, boundary_patch_ids, instances[boundary_outside_faces])
    np.maximum.at(max_boundary_instance, boundary_patch_ids, instances[boundary_outside_faces])
    np.minimum.at(min_boundary_semantic, boundary_patch_ids, semantics[boundary_outside_faces])
    np.maximum.at(max_boundary_semantic, boundary_patch_ids, semantics[boundary_outside_faces])
    candidate_patch_mask = (
        (open_face_count[patch_ids] == 0)
        & (boundary_edge_count[patch_ids] > 0)
        & (min_boundary_instance[patch_ids] == max_boundary_instance[patch_ids])
        & (min_boundary_instance[patch_ids] > 0)
        & (min_boundary_semantic[patch_ids] == max_boundary_semantic[patch_ids])
        & (min_boundary_semantic[patch_ids] > 0)
    )
    candidate_patch_count = int(np.count_nonzero(candidate_patch_mask))
    candidate_patch_face_count = int(np.sum(patch_sizes[candidate_patch_mask]))
    detailed_patch_mask = (patch_sizes >= 20) | candidate_patch_mask
    small_patch_mask = ~detailed_patch_mask
    small_patch_face_mask = np.repeat(small_patch_mask, patch_sizes)
    if np.any(small_patch_mask):
        small_patch_faces = sorted_patch_faces[small_patch_face_mask]
        regions.append(
            {
                "kind": "small_uncertainty_patch_set",
                "decision": "retained_unresolved",
                "reason": "small mixed-corner patches remain uncertain; source IDs and component sizes are retained for review",
                "patch_count": int(np.count_nonzero(small_patch_mask)),
                "component_face_counts": [
                    int(value) for value in patch_sizes[small_patch_mask]
                ],
                "face_count": int(len(small_patch_faces)),
                "source_face_ids": source_face_ids[small_patch_faces].tolist(),
            }
        )

    for patch_index in np.flatnonzero(detailed_patch_mask):
        component_id = int(patch_ids[patch_index])
        start = int(patch_starts[patch_index])
        size = int(patch_sizes[patch_index])
        patch_faces = sorted_patch_faces[start : start + size]
        boundary_slice = boundary_start_by_patch.get(component_id)
        outside_faces = (
            sorted_boundary_outside_faces[boundary_slice[0] : boundary_slice[0] + boundary_slice[1]]
            if boundary_slice is not None
            else np.empty(0, dtype=np.int64)
        )
        outside_instances = instances[outside_faces]
        outside_semantics = semantics[outside_faces]
        closed_patch = bool(open_face_count[component_id] == 0)
        enclosed_by_one_tooth = bool(candidate_patch_mask[patch_index])
        target_instance = (
            int(min_boundary_instance[component_id]) if enclosed_by_one_tooth else None
        )
        target_semantic = (
            int(min_boundary_semantic[component_id]) if enclosed_by_one_tooth else None
        )
        corner_values = corner_instances_3[patch_faces].reshape(-1)
        corner_semantic_values = corner_semantics_3[patch_faces].reshape(-1)
        competing_corner_instances = (
            _counts(corner_values[corner_values != target_instance])
            if enclosed_by_one_tooth
            else _counts(corner_values)
        )
        competing_corner_semantics = (
            _counts(corner_semantic_values[corner_semantic_values != target_semantic])
            if enclosed_by_one_tooth
            else _counts(corner_semantic_values)
        )
        if enclosed_by_one_tooth:
            reason = "boundary is enclosed by one tooth ID, but corner/neighbor evidence did not satisfy the correction rule"
        elif not closed_patch:
            reason = "patch touches an open or nonmanifold source boundary"
        else:
            reason = "edge-neighbor labels include competing tooth, gingiva, or unresolved classes"
        points = centroids[patch_faces]
        regions.append(
            {
                "kind": "mixed_corner_uncertainty_patch",
                "decision": "retained_unresolved",
                "reason": reason,
                "candidate_boundary_instance_id": target_instance,
                "face_count": size,
                "source_face_ids": source_face_ids[patch_faces].tolist(),
                "centroid_source_units": [float(value) for value in points.mean(axis=0)],
                "bbox_min_source_units": [float(value) for value in points.min(axis=0)],
                "bbox_max_source_units": [float(value) for value in points.max(axis=0)],
                "edge_neighbor_instance_counts": _counts(outside_instances),
                "edge_neighbor_semantic_counts": _counts(outside_semantics),
                "competing_corner_instance_counts": competing_corner_instances,
                "competing_corner_semantic_counts": competing_corner_semantics,
                "closed_source_patch": closed_patch,
            }
        )

    before_counts = _counts(original_instances)
    after_counts = _counts(instances)
    edge_transition_changed = int(
        np.count_nonzero(
            (original_instances[left] != original_instances[right])
            != (instances[left] != instances[right])
        )
    )
    elapsed = perf_counter() - started
    summary = {
        "stage": POSTPROCESSING_STAGE,
        "version": POSTPROCESSING_VERSION,
        "config": POSTPROCESSING_CONFIG.copy(),
        "runtime_seconds": elapsed,
        "source_face_count": int(face_count),
        "source_edge_adjacency_pair_count": int(len(left)),
        "nonmanifold_edge_count": nonmanifold_edges,
        "instance_face_counts_before": before_counts,
        "instance_face_counts_after": after_counts,
        "tooth_instance_count_before": int(len(np.unique(original_instances[original_instances > 0]))),
        "tooth_instance_count_after": int(len(np.unique(instances[instances > 0]))),
        "tooth_connected_component_count_before": int(
            sum(len(v) for v in component_sizes_before.values())
        ),
        "tooth_connected_component_count_after": int(
            sum(len(v) for v in component_sizes_after.values())
        ),
        "component_face_counts_by_instance_before_after": component_sizes_by_instance,
        "disconnected_instance_component_count_before": int(
            sum(max(0, len(v) - 1) for v in component_sizes_before.values())
        ),
        "disconnected_instance_component_count_after": unresolved_instance_component_count,
        "disconnected_instance_component_count": unresolved_instance_component_count,
        "unresolved_secondary_tooth_faces_after": unresolved_secondary_faces,
        "identity_review_component_count": identity_review_component_count,
        "identity_review_face_count": identity_review_face_count,
        "uncertain_face_count_before": int(np.count_nonzero(original_instances == -2)),
        "uncertain_face_count_after": int(np.count_nonzero(instances == -2)),
        "corner_pair_vote_candidate_face_count": int(np.count_nonzero(candidates)),
        "corner_pair_vote_candidate_with_confident_support_count": int(
            np.count_nonzero(candidates & (same_label_support > 0))
        ),
        "corner_pair_vote_candidate_blocked_by_conflict_count": int(
            np.count_nonzero(candidates & (conflicting_neighbor_count > 0))
        ),
        "closed_single_tooth_boundary_candidate_patch_count": candidate_patch_count,
        "closed_single_tooth_boundary_candidate_face_count": candidate_patch_face_count,
        "faces_reassigned": int(len(changed_face_ids)),
        "faces_reassigned_by_instance": _counts(instances[changed_mask]),
        "faces_retained_with_original_label": int(face_count - len(changed_face_ids)),
        "faces_unresolved": int(np.count_nonzero(instances == -2)),
        "changed_source_face_ids": changed_face_ids.tolist(),
        "changed_edge_label_transition_count": edge_transition_changed,
        "positive_instance_ids_changed": False,
        "source_face_mapping_preserved": True,
        "source_geometry_modified": False,
    }
    return GeometryCorrectionResult(
        face_instance_labels=instances,
        face_semantic_labels=semantics,
        changed_face_ids=changed_face_ids,
        changed_face_records=changed_records,
        review_regions=tuple(regions),
        summary=summary,
    )


def _evaluate_region(corners, patch, edge_pairs, v2, corner_i, corner_s, raw_support):
    """Evaluate a complete v2 uncertain component against its fixed perimeter."""
    ids = np.asarray(patch, dtype=np.int64)
    patch_set = set(patch)
    target_faces = sorted({face for pair in edge_pairs for face in pair if face not in patch_set})
    if not target_faces:
        return {"reason": "no edge-connected perimeter"}
    pairs = set(zip(v2.face_instance_labels[target_faces], v2.face_semantic_labels[target_faces]))
    if len(pairs) != 1:
        return {"reason": "competing perimeter label pairs"}
    instance, semantic = map(int, pairs.pop())
    votes = ((corner_i[ids] == instance) & (corner_s[ids] == semantic)).sum(axis=1)
    if min(instance, semantic) <= 0 or np.any(votes < 2):
        return {
            "reason": "joint corner majority missing or conflicting",
            "target_corner_vote_histogram": _counts(votes),
        }

    # Exactly one neighbor on each of the three original edges. Counting distinct
    # edge slots also catches a missing edge paired with a nonmanifold edge.
    edge_slots = defaultdict(list)
    neighbors = defaultdict(list)
    distances = {face: float("inf") for face in patch}
    dots, lengths = [], []
    for a, b in edge_pairs:
        ta, tb = corners[a].astype(np.float64), corners[b].astype(np.float64)
        ia, ib = np.nonzero((ta[:, None] == tb[None, :]).all(axis=2))
        if len(ia) != 2 or len(set(ia)) != 2 or len(set(ib)) != 2:
            return {"reason": "invalid or duplicate shared triangle edge"}
        for face, indices in ((a, ia), (b, ib)):
            if face in patch_set:
                edge_slots[face].append(tuple(sorted(indices.tolist())))
        na = np.cross(ta[1] - ta[0], ta[2] - ta[0])
        nb = np.cross(tb[1] - tb[0], tb[2] - tb[0])
        scale = np.linalg.norm(na) * np.linalg.norm(nb)
        length = np.linalg.norm(ta[ia[1]] - ta[ia[0]])
        if not scale or not length:
            return {"reason": "degenerate local triangle geometry"}
        # Opposite edge traversal is consistent winding. Reverse one normal
        # for inconsistent STL winding before checking the actual fold angle.
        # The two rows identify the same endpoints in both triangles.
        # Follow each triangle's cyclic order to find its directed start.
        start_a = 0 if (ia[0] + 1) % 3 == ia[1] else 1
        start_b = 0 if (ib[0] + 1) % 3 == ib[1] else 1
        opposite = start_a != start_b
        dots.append(float(np.dot(na, nb) / scale) * (1 if opposite else -1))
        lengths.append(length)
        mid = ta[ia].mean(axis=0)
        da, db = np.linalg.norm(ta.mean(axis=0) - mid), np.linalg.norm(tb.mean(axis=0) - mid)
        if a in patch_set and b in patch_set:
            neighbors[a].append((b, da + db))
            neighbors[b].append((a, da + db))
        else:
            inside, depth = (a, da) if a in patch_set else (b, db)
            distances[inside] = min(distances[inside], depth)

    if any(len(edge_slots[f]) != 3 or len(set(edge_slots[f])) != 3 for f in patch):
        return {"reason": "open or nonmanifold patch edge"}
    metrics = {"minimum_normal_dot": min(dots), "median_normal_dot": float(np.median(dots))}
    if min(dots) < 0.25 or metrics["median_normal_dot"] < 0.65:
        return {**metrics, "reason": "sharp local surface fold"}
    local_scale = float(np.median(lengths))
    extent = np.linalg.norm(np.ptp(corners[ids].reshape(-1, 3), axis=0)) / local_scale
    metrics["extent_in_local_edges"] = float(extent)
    if extent > REGION_RECOVERY_CONFIG["maximum_patch_extent_local_edge_multiples"]:
        return {**metrics, "reason": "patch exceeds local extent limit"}
    queue = []
    for face, distance in distances.items():
        if np.isfinite(distance):
            heappush(queue, (distance, face))
    while queue:
        distance, face = heappop(queue)
        if distance != distances[face]:
            continue
        for adjacent, cost in neighbors[face]:
            d = distance + cost
            if d < distances[adjacent]:
                distances[adjacent] = d
                heappush(queue, (d, adjacent))
    depth = max(distances.values()) / local_scale
    if depth > REGION_RECOVERY_CONFIG["maximum_geodesic_depth_local_edge_multiples"]:
        return {**metrics, "reason": "surface path exceeds local depth limit"}
    seeds = sorted({seed for face in target_faces for seed in raw_support.get(face, [face])})
    return {
        **metrics,
        "decision": "recovered",
        "reason": "enclosed by one supported tooth pair on a continuous local surface",
        "maximum_depth_in_local_edges": float(depth),
        "target_instance_id": instance,
        "target_semantic_id": semantic,
        "v2_boundary_source_face_ids": target_faces,
        "original_seed_source_face_ids": seeds,
    }


def correct_tgnet_geometry_v3(
    *,
    corners,
    source_face_ids,
    face_instance_labels,
    face_semantic_labels,
    corner_instance_labels,
    corner_semantic_labels,
) -> ProductionGeometryCorrectionResult:
    """Recover complete enclosed regions simultaneously from a frozen v2 snapshot."""
    started = perf_counter()
    v2 = correct_tgnet_geometry(
        corners=corners,
        source_face_ids=source_face_ids,
        face_instance_labels=face_instance_labels,
        face_semantic_labels=face_semantic_labels,
        corner_instance_labels=corner_instance_labels,
        corner_semantic_labels=corner_semantic_labels,
    )
    corners = np.asarray(corners)
    raw_i, raw_s = np.asarray(face_instance_labels), np.asarray(face_semantic_labels)
    corner_i = np.asarray(corner_instance_labels).reshape(-1, 3)
    corner_s = np.asarray(corner_semantic_labels).reshape(-1, 3)
    instances, semantics = v2.face_instance_labels.copy(), v2.face_semantic_labels.copy()
    unsafe_faces = np.zeros(len(corners), dtype=bool)
    left, right, degree, _ = _face_edge_adjacency(corners, unsafe_faces=unsafe_faces)
    # V2 records every single-tooth enclosed candidate individually.
    owner = np.full(len(corners), -1, dtype=np.int32)
    for idx, region in enumerate(v2.review_regions):
        if (
            region.get("candidate_boundary_instance_id")
            and region["face_count"] <= REGION_RECOVERY_CONFIG["maximum_patch_faces"]
        ):
            owner[region["source_face_ids"]] = idx
    edges = defaultdict(list)
    for i in np.flatnonzero((owner[left] >= 0) | (owner[right] >= 0)):
        a, b = int(left[i]), int(right[i])
        edges[max(owner[a], owner[b])].append((a, b))
    raw_support = {
        r["source_face_id"]: r["same_label_support_source_face_ids"]
        for r in v2.changed_face_records
    }
    changes, regions = [], []
    for idx, region in enumerate(v2.review_regions):
        if region["kind"] == "disconnected_tooth_instance_component":
            continue  # Recompute membership after all region decisions.
        if not region.get("candidate_boundary_instance_id"):
            regions.append(region)
            continue
        patch = region["source_face_ids"]
        decision = {"reason": "uncertain component exceeds face budget"}
        if len(patch) <= REGION_RECOVERY_CONFIG["maximum_patch_faces"]:
            if np.any(unsafe_faces[patch]):
                decision = {"reason":"open or nonmanifold patch edge"}
            else:
                decision = _evaluate_region(
                    corners, patch, edges[idx], v2, corner_i, corner_s, raw_support
                )
        regions.append({**region, **decision})
        if decision.get("decision") != "recovered":
            continue
        target_i, target_s = decision["target_instance_id"], decision["target_semantic_id"]
        instances[patch], semantics[patch] = target_i, target_s
        for face in patch:
            changes.append(
                {
                    "source_face_id": face,
                    "instance_before": int(raw_i[face]),
                    "semantic_before": int(raw_s[face]),
                    "instance_after": target_i,
                    "semantic_after": target_s,
                    "stage": REGION_RECOVERY_STAGE,
                    "reason": decision["reason"],
                    "region_anchor_source_face_id": patch[0],
                    "corner_pair_votes": [
                        [int(i), int(s)] for i, s in zip(corner_i[face], corner_s[face])
                    ],
                }
            )

    comp = _component_graph(instances, left, right, uncertain=False)
    sizes = _component_sizes_by_instance(instances, comp)
    uncertain_regions = {}
    for region in regions:
        if region["decision"] == "retained_unresolved":
            for face in region["source_face_ids"]:
                uncertain_regions[face] = region["source_face_ids"][0]
    for instance in sorted(map(int, sizes)):
        if len(sizes[str(instance)]) == 1:
            continue
        assigned = np.flatnonzero(instances == instance)
        labels, counts = np.unique(comp[assigned], return_counts=True)
        for rank, idx in enumerate(np.argsort(-counts, kind="stable")[1:], 2):
            label = labels[idx]
            ids = assigned[comp[assigned] == label]
            outside = np.r_[
                right[(comp[left] == label) & (comp[right] != label)],
                left[(comp[right] == label) & (comp[left] != label)],
            ]
            uncertain = np.unique(outside[instances[outside] == -2])
            regions.append(
                {
                    "kind": "disconnected_tooth_instance_component",
                    "decision": "retained_unresolved",
                    "reason": "adjacent uncertainty lacks a supported enclosed bridge"
                    if len(uncertain)
                    else "no uncertain edge path to join this component",
                    "instance_id": instance,
                    "component_rank_by_size": rank,
                    "face_count": len(ids),
                    "source_face_ids": ids.tolist(),
                    "semantic_ids": _counts(semantics[ids]),
                    "adjacent_label_counts": _counts(instances[outside]),
                    "source_boundary_face_count": int(np.sum(degree[ids] != 3)),
                    "adjacent_uncertain_source_face_ids": uncertain.tolist(),
                    "adjacent_review_region_anchor_ids": sorted(
                        {uncertain_regions[f] for f in uncertain}
                    ),
                }
            )
    recovered = np.asarray(sorted(r["source_face_id"] for r in changes), dtype=np.int64)
    changed_ids = np.union1d(v2.changed_face_ids, recovered)
    compare = {
        k: {"v2": v2.summary["component_face_counts_by_instance_before_after"][k]["after"], "v3": v}
        for k, v in sizes.items()
    }
    summary = {
        "stage": REGION_RECOVERY_STAGE,
        "version": REGION_RECOVERY_VERSION,
        "runtime_seconds": perf_counter() - started,
        "v2_summary": v2.summary,
        "source_face_count": len(instances),
        "faces_reassigned": len(changed_ids),
        "faces_reassigned_v2": len(v2.changed_face_ids),
        "faces_reassigned_v3": len(recovered),
        "uncertain_face_count_v2": v2.summary["uncertain_face_count_after"],
        "uncertain_face_count_v3": int(np.sum(instances == -2)),
        "component_face_counts_by_instance_v2_v3": compare,
        "tooth_connected_component_count_v2": v2.summary["tooth_connected_component_count_after"],
        "tooth_connected_component_count_v3": sum(map(len, sizes.values())),
        "source_face_mapping_preserved": True,
        "source_geometry_modified": False,
    }
    records = tuple(
        {**r, "stage": POSTPROCESSING_STAGE, "reason": "anchored original two-corner vote"}
        for r in v2.changed_face_records
    )
    return ProductionGeometryCorrectionResult(
        instances,
        semantics,
        changed_ids,
        records + tuple(changes),
        recovered,
        tuple(regions),
        v2,
        summary,
    )
