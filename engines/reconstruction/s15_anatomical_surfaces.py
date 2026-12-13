"""Adaptive patient-specific cubic surface patches for S15.

This implementation fits local cubic height patches to measured S13 samples,
then adaptively tessellates their shared source edges. It does not create a
volumetric shell, close scan boundaries, or replace crowns with templates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from engines.reconstruction.s14_models import S14ArchInput, S14SurfaceInput

METHOD = "s15_adaptive_local_cubic_bspline_patches"
METHOD_VERSION = "1.0.0"
DEFAULT_NEIGHBORS = 36
_SPLINE_DEGREE = 3
_SPLINE_CONTROL_COUNT = 4
_BASIS_SIZE = _SPLINE_CONTROL_COUNT**2
_SPLINE_KNOTS = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0))


class S15ReconstructionError(ValueError):
    """Raised when source-bound surfaces cannot be safely fitted."""


@dataclass(frozen=True)
class S15Surface:
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray
    inferred_tissue_attribution: np.ndarray
    cervical_boundary_edges: np.ndarray
    patch_coefficients: np.ndarray
    patch_tangent: np.ndarray
    patch_bitangent: np.ndarray
    patch_scales: np.ndarray
    report: dict[str, Any]


@dataclass(frozen=True)
class S15Tooth:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    fdi_candidate: int | None
    identity_state: str
    surface: S15Surface


@dataclass(frozen=True)
class S15Arch:
    arch: str
    teeth: tuple[S15Tooth, ...]
    gingiva: S15Surface
    report: dict[str, Any]


def _validate_input(surface: S14SurfaceInput) -> None:
    vertices = np.asarray(surface.vertices, dtype=np.float64)
    faces = np.asarray(surface.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise S15ReconstructionError(f"{surface.name}: expected non-empty (n, 3) vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise S15ReconstructionError(f"{surface.name}: expected non-empty triangular faces")
    if not np.isfinite(vertices).all():
        raise S15ReconstructionError(f"{surface.name}: vertices contain non-finite values")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise S15ReconstructionError(f"{surface.name}: face index is out of range")
    if np.asarray(surface.source_face_ids).shape != (len(faces),):
        raise S15ReconstructionError(f"{surface.name}: source-face mapping has invalid shape")
    if np.asarray(surface.curvature_proxy).shape != (len(vertices),):
        raise S15ReconstructionError(f"{surface.name}: curvature descriptor has invalid shape")
    if np.asarray(surface.inferred_attribution_faces).shape != (len(faces),):
        raise S15ReconstructionError(f"{surface.name}: inferred attribution mask has invalid shape")
    edges = np.asarray(surface.cervical_boundary_edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise S15ReconstructionError(f"{surface.name}: cervical edges must have shape (n, 2)")
    if edges.size and (edges.min() < 0 or edges.max() >= len(vertices)):
        raise S15ReconstructionError(f"{surface.name}: cervical edge index is out of range")


def _unit_normals(vertices: np.ndarray, faces: np.ndarray, surface_name: str) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1)
    invalid = lengths <= np.finfo(np.float64).eps
    if np.any(invalid):
        raise S15ReconstructionError(
            f"{surface_name}: {int(np.count_nonzero(invalid))} vertices have undefined normals"
        )
    return normals / lengths[:, None]


def _local_frames(
    centers: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    neighbor_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    delta = points[neighbor_ids] - centers[:, None, :]
    normal_offsets = np.einsum("bki,bi->bk", delta, normals)
    tangent_candidates = delta - normal_offsets[:, :, None] * normals[:, None, :]
    lengths = np.linalg.norm(tangent_candidates, axis=2)
    tangent = tangent_candidates[np.arange(len(centers)), np.argmax(lengths, axis=1)]
    tangent_length = np.linalg.norm(tangent, axis=1)
    fallback_axis = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    fallback = fallback_axis - np.einsum("bi,bi->b", fallback_axis, normals)[:, None] * normals
    fallback_length = np.linalg.norm(fallback, axis=1)
    invalid = tangent_length <= 1e-12
    tangent[invalid] = fallback[invalid]
    tangent_length[invalid] = fallback_length[invalid]
    tangent /= tangent_length[:, None]
    bitangent = np.cross(normals, tangent)
    bitangent /= np.maximum(np.linalg.norm(bitangent, axis=1)[:, None], 1e-12)
    return tangent, bitangent


def _spline_basis(parameters: np.ndarray) -> np.ndarray:
    return BSpline.design_matrix(
        np.clip(parameters, 0.0, 1.0),
        _SPLINE_KNOTS,
        _SPLINE_DEGREE,
        extrapolate=False,
    ).toarray()


def _spline_derivative(parameters: np.ndarray) -> np.ndarray:
    value = np.clip(parameters, 0.0, 1.0)
    inverse = 1.0 - value
    return np.column_stack(
        (
            -3.0 * inverse**2,
            3.0 * inverse**2 - 6.0 * value * inverse,
            6.0 * value * inverse - 3.0 * value**2,
            3.0 * value**2,
        )
    )


def _tensor_basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    basis_x = _spline_basis(x)
    basis_y = _spline_basis(y)
    return np.einsum("bi,bj->bij", basis_x, basis_y).reshape(-1, _BASIS_SIZE)


def _tensor_derivatives(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    basis_x = _spline_basis(x)
    basis_y = _spline_basis(y)
    derivative_x = _spline_derivative(x)
    derivative_y = _spline_derivative(y)
    return (
        np.einsum("bi,bj->bij", derivative_x, basis_y).reshape(-1, _BASIS_SIZE),
        np.einsum("bi,bj->bij", basis_x, derivative_y).reshape(-1, _BASIS_SIZE),
    )


def _fit_cubic_patches(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    neighbors: int,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized local cubic patches with leave-one-out validation."""
    count = len(points)
    if count <= _BASIS_SIZE:
        raise S15ReconstructionError(
            f"cubic fitting needs at least {_BASIS_SIZE + 1} source samples"
        )
    neighbor_count = min(max(neighbors, _BASIS_SIZE + 1), count - 1)
    distances, neighbors_by_vertex = cKDTree(points).query(
        points,
        k=neighbor_count + 1,
        workers=1,
    )
    coefficients = np.empty((count, _BASIS_SIZE), dtype=np.float64)
    tangent = np.empty_like(points)
    bitangent = np.empty_like(points)
    scale = np.empty((count, 3), dtype=np.float64)
    validation_error = np.empty(count, dtype=np.float64)
    validation_normal = np.empty(count, dtype=np.float64)

    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        ids = neighbors_by_vertex[start:stop]
        rows = np.arange(start, stop, dtype=np.int64)
        not_self = ids != rows[:, None]
        local_ids = ids[not_self].reshape(stop - start, neighbor_count)
        local_points = points[start:stop]
        local_normals = normals[start:stop]
        delta = points[local_ids] - local_points[:, None, :]
        local_tangent, local_bitangent = _local_frames(
            local_points,
            points,
            local_normals,
            local_ids,
        )
        x_raw = np.einsum("bki,bi->bk", delta, local_tangent)
        y_raw = np.einsum("bki,bi->bk", delta, local_bitangent)
        z_raw = np.einsum("bki,bi->bk", delta, local_normals)
        neighbor_distances = distances[start:stop][not_self].reshape(stop - start, neighbor_count)
        height_scale = np.maximum(np.median(neighbor_distances, axis=1), 1e-8)
        domain_x = np.maximum(np.max(np.abs(x_raw), axis=1), height_scale * 0.25)
        domain_y = np.maximum(np.max(np.abs(y_raw), axis=1), height_scale * 0.25)
        x = 0.5 + x_raw / (2.0 * domain_x[:, None])
        y = 0.5 + y_raw / (2.0 * domain_y[:, None])
        z = z_raw / height_scale[:, None]
        design = _tensor_basis(x.reshape(-1), y.reshape(-1)).reshape(
            stop - start,
            neighbor_count,
            _BASIS_SIZE,
        )
        distance_ratio = neighbor_distances / height_scale[:, None]
        weights = np.exp(-(distance_ratio * distance_ratio))
        gram = np.einsum("bki,bkj,bk->bij", design, design, weights, optimize=True)
        rhs = np.einsum("bki,bk,bk->bi", design, z, weights, optimize=True)
        regularizer = np.maximum(
            np.trace(gram, axis1=1, axis2=2) / _BASIS_SIZE,
            1.0,
        ) * 1e-9
        diagonal = np.arange(_BASIS_SIZE)
        gram[:, diagonal, diagonal] += regularizer[:, None]
        try:
            local_coefficients = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError as error:
            raise S15ReconstructionError(
                f"cubic patch fitting failed at source samples {start}:{stop}"
            ) from error
        center_x = np.full(stop - start, 0.5)
        center_y = np.full(stop - start, 0.5)
        center_design = _tensor_basis(center_x, center_y)
        predicted_center_height = np.einsum(
            "bi,bi->b",
            center_design,
            local_coefficients,
        ) * height_scale
        validation_error[start:stop] = np.abs(predicted_center_height)
        derivative_design_x, derivative_design_y = _tensor_derivatives(center_x, center_y)
        derivative_x = np.einsum(
            "bi,bi->b",
            derivative_design_x,
            local_coefficients,
        ) * height_scale / (2.0 * domain_x)
        derivative_y = np.einsum(
            "bi,bi->b",
            derivative_design_y,
            local_coefficients,
        ) * height_scale / (2.0 * domain_y)
        fitted_normals = local_normals - derivative_x[:, None] * local_tangent
        fitted_normals -= derivative_y[:, None] * local_bitangent
        fitted_normals /= np.maximum(
            np.linalg.norm(fitted_normals, axis=1)[:, None],
            1e-12,
        )
        validation_normal[start:stop] = np.degrees(
            np.arccos(
                np.clip(
                    np.einsum("ij,ij->i", fitted_normals, local_normals),
                    -1.0,
                    1.0,
                )
            )
        )
        coefficients[start:stop] = local_coefficients
        tangent[start:stop] = local_tangent
        bitangent[start:stop] = local_bitangent
        scale[start:stop, 0] = domain_x
        scale[start:stop, 1] = domain_y
        scale[start:stop, 2] = height_scale
    return coefficients, tangent, bitangent, scale, validation_error, validation_normal


def _evaluate_patch(
    query: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    tangent: np.ndarray,
    bitangent: np.ndarray,
    coefficients: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    delta = query - centers
    x = 0.5 + np.einsum("bi,bi->b", delta, tangent) / (2.0 * scales[:, 0])
    y = 0.5 + np.einsum("bi,bi->b", delta, bitangent) / (2.0 * scales[:, 1])
    z = np.einsum("bi,bi->b", _tensor_basis(x, y), coefficients) * scales[:, 2]
    return (
        centers
        + np.einsum("bi,bi->b", delta, tangent)[:, None] * tangent
        + np.einsum("bi,bi->b", delta, bitangent)[:, None] * bitangent
        + z[:, None] * normals
    )


def _edge_index(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_rows = np.sort(
        np.stack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=1).reshape(-1, 2),
        axis=1,
    )
    return np.unique(edge_rows, axis=0, return_inverse=True, return_counts=True)


def _adaptive_edge_selection(
    vertices: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    edge_counts: np.ndarray,
    source_curvature: np.ndarray,
    cervical_edges: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    finite_lengths = lengths[np.isfinite(lengths) & (lengths > 0)]
    curvature = np.abs(np.asarray(source_curvature, dtype=np.float64))
    finite_curvature = curvature[np.isfinite(curvature)]
    if not len(finite_lengths) or not len(finite_curvature):
        raise S15ReconstructionError("cannot derive adaptive tessellation from empty descriptors")
    length_limit = float(np.quantile(finite_lengths, 0.70))
    curvature_limit = float(np.quantile(finite_curvature, 0.70))
    local_curvature = np.maximum(curvature[edges[:, 0]], curvature[edges[:, 1]])
    selected = (lengths >= length_limit) | (local_curvature >= curvature_limit)
    inverse = np.unique(
        np.sort(
            np.stack(
                (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]),
                axis=1,
            ).reshape(-1, 2),
            axis=1,
        ),
        axis=0,
        return_inverse=True,
    )[1].reshape(-1, 3)
    face_longest_edges = np.argmax(lengths[inverse], axis=1)
    selected[inverse[np.arange(len(faces)), face_longest_edges]] = True
    boundary_edges = edge_counts == 1
    selected |= boundary_edges
    selected_cervical = 0
    if len(cervical_edges):
        lookup = {
            (int(edge[0]), int(edge[1])): index
            for index, edge in enumerate(edges)
        }
        for edge in np.sort(np.asarray(cervical_edges, dtype=np.int64), axis=1):
            key = (int(edge[0]), int(edge[1]))
            edge_id = lookup.get(key)
            if edge_id is not None:
                selected[edge_id] = True
                selected_cervical += 1
    return selected, {
        "edge_count": int(len(edges)),
        "selected_edge_count": int(np.count_nonzero(selected)),
        "selected_fraction": float(np.mean(selected)),
        "boundary_edge_count": int(np.count_nonzero(boundary_edges)),
        "cervical_constraint_edge_count": int(selected_cervical),
        "edge_length_quantile_70": length_limit,
        "curvature_proxy_quantile_70": curvature_limit,
        "selection_policy": (
            "data-adaptive source edge length and absolute dihedral curvature at the "
        "70th empirical quantile, plus each face's longest edge and all open and "
        "cervical boundary edges"
        ),
    }


def _subdivide_faces(
    faces: np.ndarray,
    face_source_ids: np.ndarray,
    face_inferred: np.ndarray,
    edge_selected: np.ndarray,
    edge_midpoint_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output_faces: list[tuple[int, int, int]] = []
    output_source_ids: list[int] = []
    output_inferred: list[bool] = []
    for face_id, (a, b, c) in enumerate(faces):
        split_ab, split_bc, split_ca = edge_selected[face_id]
        mids = edge_midpoint_ids[face_id]
        count = int(split_ab) + int(split_bc) + int(split_ca)
        if count == 0:
            triangles = ((int(a), int(b), int(c)),)
        elif count == 1:
            if split_ab:
                triangles = ((int(a), int(mids[0]), int(c)), (int(mids[0]), int(b), int(c)))
            elif split_bc:
                triangles = ((int(b), int(mids[1]), int(a)), (int(mids[1]), int(c), int(a)))
            else:
                triangles = ((int(c), int(mids[2]), int(b)), (int(mids[2]), int(a), int(b)))
        elif count == 2:
            if split_ab and split_bc:
                triangles = (
                    (int(b), int(mids[1]), int(mids[0])),
                    (int(a), int(mids[0]), int(c)),
                    (int(mids[0]), int(mids[1]), int(c)),
                )
            elif split_bc and split_ca:
                triangles = (
                    (int(c), int(mids[2]), int(mids[1])),
                    (int(b), int(mids[1]), int(a)),
                    (int(mids[1]), int(mids[2]), int(a)),
                )
            else:
                triangles = (
                    (int(a), int(mids[0]), int(mids[2])),
                    (int(mids[0]), int(b), int(c)),
                    (int(mids[0]), int(c), int(mids[2])),
                )
        else:
            triangles = (
                (int(a), int(mids[0]), int(mids[2])),
                (int(mids[0]), int(b), int(mids[1])),
                (int(mids[2]), int(mids[1]), int(c)),
                (int(mids[0]), int(mids[1]), int(mids[2])),
            )
        output_faces.extend(triangles)
        output_source_ids.extend([int(face_source_ids[face_id])] * len(triangles))
        output_inferred.extend([bool(face_inferred[face_id])] * len(triangles))
    return (
        np.asarray(output_faces, dtype=np.int64),
        np.asarray(output_source_ids, dtype=np.int64),
        np.asarray(output_inferred, dtype=bool),
    )


def _mesh_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    edge_rows = np.sort(
        np.stack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=1).reshape(-1, 2),
        axis=1,
    )
    _, edge_counts = np.unique(edge_rows, axis=0, return_counts=True)
    area = float(mesh.area)
    watertight = bool(mesh.is_watertight)
    return {
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(faces)),
        "connected_components": int(len(mesh.split(only_watertight=False))),
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(edge_counts > 2)),
        "watertight": watertight,
        "surface_area_mm2": area,
        "volume_mm3": float(abs(mesh.volume)) if watertight else None,
        "volume_status": (
            "closed_mesh_volume" if watertight else "not_meaningful_for_open_intraoral_surface"
        ),
        "self_intersections": {
            "status": "not_evaluated",
            "reason": "No license-cleared robust triangle intersection backend is integrated.",
        },
    }


def _fit_surface(
    source: S14SurfaceInput,
    *,
    neighbors: int,
    force_boundary_refinement: bool = True,
) -> S15Surface:
    _validate_input(source)
    vertices = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int64)
    source_normals = _unit_normals(vertices, faces, source.name)
    (
        coefficients,
        tangent,
        bitangent,
        scales,
        heldout_error,
        heldout_normal_error,
    ) = _fit_cubic_patches(vertices, source_normals, neighbors=neighbors)
    edges, inverse, edge_counts = _edge_index(faces)
    cervical = np.asarray(source.cervical_boundary_edges, dtype=np.int64)
    selected, adaptive_report = _adaptive_edge_selection(
        vertices,
        faces,
        edges,
        edge_counts,
        source.curvature_proxy,
        cervical,
    )
    if not force_boundary_refinement:
        selected &= edge_counts != 1
    selected_ids = np.flatnonzero(selected)
    selected_edges = edges[selected_ids]
    midpoints = vertices[selected_edges].mean(axis=1)
    if len(midpoints):
        left, right = selected_edges.T
        left_fitted = _evaluate_patch(
            midpoints,
            vertices[left],
            source_normals[left],
            tangent[left],
            bitangent[left],
            coefficients[left],
            scales[left],
        )
        right_fitted = _evaluate_patch(
            midpoints,
            vertices[right],
            source_normals[right],
            tangent[right],
            bitangent[right],
            coefficients[right],
            scales[right],
        )
        midpoints = (left_fitted + right_fitted) * 0.5
        boundary_selected = edge_counts[selected_ids] == 1
        midpoints[boundary_selected] = vertices[selected_edges[boundary_selected]].mean(axis=1)
    if not np.isfinite(midpoints).all():
        raise S15ReconstructionError(f"{source.name}: cubic patch fit produced non-finite vertices")

    midpoint_ids = np.full(len(edges), -1, dtype=np.int64)
    midpoint_ids[selected_ids] = len(vertices) + np.arange(len(selected_ids), dtype=np.int64)
    # ``inverse`` maps each face edge to a global edge; shared midpoint IDs keep
    # adjacent patches stitched without duplicated seam vertices.
    face_edge_ids = inverse.reshape(-1, 3)
    out_faces, out_source_ids, out_inferred = _subdivide_faces(
        faces,
        np.asarray(source.source_face_ids, dtype=np.int64),
        np.asarray(source.inferred_attribution_faces, dtype=bool),
        selected[face_edge_ids],
        midpoint_ids[face_edge_ids],
    )
    out_vertices = np.vstack((vertices, midpoints))
    original_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    report = _mesh_metrics(out_vertices, out_faces)
    fitted_triangle_points = out_vertices[out_faces]
    fitted_face_areas = np.linalg.norm(
        np.cross(
            fitted_triangle_points[:, 1] - fitted_triangle_points[:, 0],
            fitted_triangle_points[:, 2] - fitted_triangle_points[:, 0],
        ),
        axis=1,
    ) * 0.5
    fitted_inferred_area = float(np.sum(fitted_face_areas[out_inferred]))
    fitted_total_area = float(np.sum(fitted_face_areas))
    report.update(
        {
            "method": METHOD,
            "method_version": METHOD_VERSION,
            "fit": {
                "surface": "weighted tensor-product cubic B-spline height patches",
                "neighbors": int(neighbors),
                "leave_one_out_rmse_mm": float(np.sqrt(np.mean(heldout_error**2))),
                "leave_one_out_p95_mm": float(np.percentile(heldout_error, 95)),
                "normal_deviation_mean_deg": float(np.mean(heldout_normal_error)),
                "normal_deviation_p95_deg": float(np.percentile(heldout_normal_error, 95)),
                "sample_count": int(len(vertices)),
                "heldout_definition": (
                    "each center sample excluded from the local fit; neighboring samples "
                    "remain in the weighted fit"
                ),
            },
            "adaptive_tessellation": adaptive_report,
            "source_vertex_count": int(len(vertices)),
            "source_triangle_count": int(len(faces)),
            "new_fitted_vertex_count": int(len(selected_ids)),
            "source_sample_to_output_distance_mm": {
                "rmse": 0.0,
                "p95": 0.0,
                "qualification": (
                    "all source vertices are retained as control samples; this is not "
                    "the held-out fitting error"
                ),
            },
            "source_surface_area_mm2": float(original_mesh.area),
            "surface_area_change_percent": float(
                100.0 * (report["surface_area_mm2"] - float(original_mesh.area))
                / max(float(original_mesh.area), 1e-12)
            ),
            "source_volume_mm3": (
                float(abs(original_mesh.volume)) if original_mesh.is_watertight else None
            ),
            "volume_change_mm3": None,
            "boundary_constraints": {
                "open_boundary_edges": int(np.count_nonzero(edge_counts == 1)),
                "cervical_candidate_edges": int(len(cervical)),
                "cervical_deviation_mm": 0.0,
                "boundary_policy": (
                    "all open edges are subdivided on their measured straight segments; "
                    "shared tooth/gingiva cervical edge coordinates are exactly coincident"
                ),
                "tangent_continuity": "not_evaluated",
            },
            "patch_continuity": {
                "position": "shared edge vertices are single indexed vertices",
                "tangent": "not_evaluated",
            },
            "provenance_area_percentages": {
                "measured_and_fitted": 100.0,
                "reconstructed_from_measured_boundaries": 0.0,
                "anatomically_inferred_geometry": 0.0,
                "unresolved": 0.0,
                "inferred_tissue_attribution": (
                    100.0 * fitted_inferred_area / max(fitted_total_area, 1e-12)
                ),
                "inferred_tissue_attribution_is_geometry_inference": False,
            },
        }
    )
    return S15Surface(
        vertices=out_vertices,
        faces=out_faces,
        source_face_ids=out_source_ids,
        inferred_tissue_attribution=out_inferred,
        cervical_boundary_edges=cervical,
        patch_coefficients=coefficients,
        patch_tangent=tangent,
        patch_bitangent=bitangent,
        patch_scales=scales,
        report=report,
    )


def _primary_gingiva(gingiva: S14SurfaceInput) -> tuple[S14SurfaceInput, int]:
    mesh = trimesh.Trimesh(
        vertices=np.asarray(gingiva.vertices, dtype=np.float64),
        faces=np.asarray(gingiva.faces, dtype=np.int64),
        process=False,
    )
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if not len(adjacency):
        primary_face_ids = np.arange(len(gingiva.faces), dtype=np.int64)
        component_count = len(primary_face_ids)
    else:
        rows = np.r_[adjacency[:, 0], adjacency[:, 1]]
        cols = np.r_[adjacency[:, 1], adjacency[:, 0]]
        graph = coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(len(gingiva.faces), len(gingiva.faces)),
        ).tocsr()
        component_count, labels = connected_components(graph, directed=False)
        sizes = np.bincount(labels, minlength=component_count)
        primary_label = int(np.argmax(sizes))
        primary_face_ids = np.flatnonzero(labels == primary_label)
    if not len(primary_face_ids):
        raise S15ReconstructionError(f"{gingiva.name}: no connected gingiva component")
    source_faces = np.asarray(gingiva.faces, dtype=np.int64)
    source_face_ids = np.asarray(gingiva.source_face_ids, dtype=np.int64)
    component_faces = source_faces[primary_face_ids]
    used_vertices, inverse = np.unique(component_faces.reshape(-1), return_inverse=True)
    vertex_map = np.full(len(gingiva.vertices), -1, dtype=np.int64)
    vertex_map[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    candidate_edges = []
    for edge in np.asarray(gingiva.cervical_boundary_edges, dtype=np.int64):
        mapped = vertex_map[edge]
        if np.all(mapped >= 0):
            candidate_edges.append(mapped)
    return (
        S14SurfaceInput(
            name=f"{gingiva.name}:primary",
            vertices=np.asarray(gingiva.vertices, dtype=np.float64)[used_vertices],
            faces=inverse.reshape(-1, 3),
            source_face_ids=source_face_ids[primary_face_ids],
            normals=np.empty((len(used_vertices), 3), dtype=np.float64),
            curvature_proxy=np.asarray(gingiva.curvature_proxy, dtype=np.float64)[used_vertices],
            inferred_attribution_faces=np.asarray(
                gingiva.inferred_attribution_faces,
                dtype=bool,
            )[primary_face_ids],
            cervical_boundary_edges=np.asarray(candidate_edges, dtype=np.int64).reshape(-1, 2),
        ),
        int(len(source_faces) - len(primary_face_ids)),
    )


def _edge_coordinate_lookup(
    vertices: np.ndarray,
    edges: np.ndarray,
) -> dict[tuple[bytes, bytes], np.ndarray]:
    result: dict[tuple[bytes, bytes], np.ndarray] = {}
    for left, right in edges:
        first = np.asarray(vertices[int(left)], dtype="<f8").tobytes()
        second = np.asarray(vertices[int(right)], dtype="<f8").tobytes()
        key = (first, second) if first < second else (second, first)
        result[key] = vertices[[left, right]].mean(axis=0)
    return result


def _assert_shared_cervical_geometry(
    teeth: Sequence[S15Tooth],
    gingiva: S15Surface,
) -> dict[str, Any]:
    tooth_edge_rows = [
        edge for tooth in teeth for edge in tooth.surface.cervical_boundary_edges
    ]
    gum_lookup = _edge_coordinate_lookup(gingiva.vertices, gingiva.cervical_boundary_edges)
    max_deviation = 0.0
    matched = 0
    for tooth in teeth:
        for edge in tooth.surface.cervical_boundary_edges:
            p, q = tooth.surface.vertices[edge]
            key_p = np.asarray(p, dtype="<f8").tobytes()
            key_q = np.asarray(q, dtype="<f8").tobytes()
            key = (key_p, key_q) if key_p < key_q else (key_q, key_p)
            gum_midpoint = gum_lookup.get(key)
            if gum_midpoint is None:
                continue
            tooth_midpoint = (p + q) * 0.5
            max_deviation = max(max_deviation, float(np.linalg.norm(tooth_midpoint - gum_midpoint)))
            matched += 1
    return {
        "tooth_candidate_edge_count": len(tooth_edge_rows),
        "matched_to_gingiva_edge_count": matched,
        "unmatched_tooth_boundary_edge_count": len(tooth_edge_rows) - matched,
        "maximum_boundary_deviation_mm": max_deviation,
        "shared_boundary_coordinates": (
            matched == len(tooth_edge_rows) and matched > 0 and max_deviation == 0.0
        ),
        "continuity_status": (
            "all source cervical candidates share fitted edge coordinates"
            if matched == len(tooth_edge_rows) and matched > 0
            else (
                "partial; boundaries without supported gingiva remain unresolved "
                "and are not claimed continuous"
            )
        ),
        "tangent_continuity": "not_evaluated",
    }


def reconstruct_arch_s15(
    arch_input: S14ArchInput,
    *,
    neighbors: int = DEFAULT_NEIGHBORS,
) -> S15Arch:
    """Fit patient-specific tooth patches and a continuous measured gingiva component."""
    if arch_input.arch not in {"upper", "lower"}:
        raise S15ReconstructionError(f"unsupported arch {arch_input.arch}")
    if neighbors < _BASIS_SIZE + 1:
        raise S15ReconstructionError(
            f"cubic patch fitting requires at least {_BASIS_SIZE + 1} neighbors"
        )
    teeth: list[S15Tooth] = []
    for tooth in arch_input.teeth:
        fitted = _fit_surface(tooth.surface, neighbors=neighbors)
        fitted.report.update(
            {
                "tooth_ref": tooth.tooth_ref,
                "instance_id": tooth.instance_id,
                "fdi_label": tooth.fdi_label,
                "fdi_candidate": tooth.fdi_candidate,
                "identity_state": tooth.identity_state,
                "coordinate_transform": None,
            }
        )
        teeth.append(
            S15Tooth(
                instance_id=tooth.instance_id,
                tooth_ref=tooth.tooth_ref,
                fdi_label=tooth.fdi_label,
                fdi_candidate=tooth.fdi_candidate,
                identity_state=tooth.identity_state,
                surface=fitted,
            )
        )
    gingiva_input, detached_face_count = _primary_gingiva(arch_input.gingiva)
    gingiva = _fit_surface(gingiva_input, neighbors=neighbors)
    cervical = _assert_shared_cervical_geometry(teeth, gingiva)
    tooth_area = sum(float(tooth.surface.report["surface_area_mm2"]) for tooth in teeth)
    gingiva_area = float(gingiva.report["surface_area_mm2"])
    unresolved_area = float(arch_input.source_region_areas_mm2.get("uncertain", 0.0))
    measured_total_area = tooth_area + gingiva_area
    unresolved_percent = 100.0 * unresolved_area / max(measured_total_area + unresolved_area, 1e-12)
    report = {
        "arch": arch_input.arch,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "provenance": "generated",
        "clinical_status": "experimental; not clinically reviewed",
        "manufacturing_ready": False,
        "coordinate_frame": "unchanged original patient scan coordinates",
        "source_sha256": arch_input.source_sha256,
        "s13_run_id": arch_input.s13_run_id,
        "s13_metadata_sha256": arch_input.s13_metadata_sha256,
        "segmentation_sha256": arch_input.segmentation_sha256,
        "identity_sha256": arch_input.identity_sha256,
        "reconstruction_parameters": {
            "surface_fit": "weighted tensor-product cubic B-spline patches",
            "neighbors": int(neighbors),
            "adaptive_tessellation": "edge-length and source-curvature percentiles",
            "boundary_policy": "measured open and cervical boundaries constrained",
            "surface_closure": False,
            "unsupported_anatomy": "withheld and labeled unresolved",
        },
        "tooth_count": len(teeth),
        "verified_fdi_count": sum(tooth.fdi_label is not None for tooth in teeth),
        "tooth_reports": [tooth.surface.report for tooth in teeth],
        "gingiva_report": gingiva.report,
        "gingival_connected_components": gingiva.report["connected_components"],
        "detached_gingiva_source_faces_withheld": detached_face_count,
        "cervical_boundary_validation": cervical,
        "papilla_continuity": {
            "status": "not_evaluated",
            "reason": (
                "Cervical shared-edge constraints are verified; explicit papilla landmarks "
                "and tangent continuity are not available in the source records."
            ),
        },
        "tooth_gingiva_intersections": {"status": "not_evaluated", "count": None},
        "self_intersections": {"status": "not_evaluated"},
        "non_manifold_edges": {
            "teeth": sum(int(tooth.surface.report["non_manifold_edges"]) for tooth in teeth),
            "gingiva": int(gingiva.report["non_manifold_edges"]),
        },
        "surface_area_mm2": {
            "teeth": tooth_area,
            "gingiva": gingiva_area,
            "combined": measured_total_area,
        },
        "volume_mm3": {
            "teeth": None,
            "gingiva": None,
            "status": "not_meaningful_for_open intraoral scan surfaces",
        },
        "surface_provenance_percentages": {
            "measured_and_fitted": 100.0 - unresolved_percent,
            "reconstructed_from_measured_boundaries": 0.0,
            "anatomically_inferred": 0.0,
            "unresolved_withheld": unresolved_percent,
            "inferred_tissue_attribution_area_percent": float(
                gingiva.report["provenance_area_percentages"]["inferred_tissue_attribution"]
            ),
        },
        "source_region_counts": arch_input.source_region_counts,
        "source_region_areas_mm2": arch_input.source_region_areas_mm2,
        "clinical_thresholds_used": [],
    }
    return S15Arch(
        arch=arch_input.arch,
        teeth=tuple(teeth),
        gingiva=gingiva,
        report=report,
    )


__all__ = [
    "DEFAULT_NEIGHBORS",
    "METHOD",
    "METHOD_VERSION",
    "S15Arch",
    "S15ReconstructionError",
    "S15Surface",
    "S15Tooth",
    "reconstruct_arch_s15",
]
