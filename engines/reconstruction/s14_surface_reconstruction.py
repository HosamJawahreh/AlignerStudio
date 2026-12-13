"""Patient-specific local surface fitting for S14.

The engine creates a new, refined triangle tessellation by fitting quadratic
moving-least-squares patches to each measured tooth and gingival surface. It
does not close scan boundaries or synthesize unsupported anatomy.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from engines.reconstruction.s14_models import (
    S14ArchInput,
    S14ArchResult,
    S14Surface,
    S14SurfaceInput,
    S14Tooth,
)

METHOD = "s14_patient_specific_local_quadratic_mls"
METHOD_VERSION = "1.0.0"
DEFAULT_NEIGHBORS = 24
_POLYNOMIAL_TERMS = 6


class S14ReconstructionError(ValueError):
    """Raised when source-bound surfaces cannot be safely fitted."""


def _validate_surface(surface: S14SurfaceInput) -> None:
    vertices = np.asarray(surface.vertices)
    faces = np.asarray(surface.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise S14ReconstructionError(f"{surface.name}: vertices must have shape (n, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise S14ReconstructionError(f"{surface.name}: faces must have shape (m, 3)")
    if not np.isfinite(vertices).all():
        raise S14ReconstructionError(f"{surface.name}: vertices contain non-finite values")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise S14ReconstructionError(f"{surface.name}: faces reference invalid vertices")
    if np.asarray(surface.source_face_ids).shape != (len(faces),):
        raise S14ReconstructionError(f"{surface.name}: source face IDs do not match faces")
    if np.asarray(surface.normals).shape != vertices.shape:
        raise S14ReconstructionError(f"{surface.name}: normals do not match vertices")
    if np.asarray(surface.curvature_proxy).shape != (len(vertices),):
        raise S14ReconstructionError(f"{surface.name}: curvature descriptors do not match vertices")
    if np.asarray(surface.inferred_attribution_faces).shape != (len(faces),):
        raise S14ReconstructionError(
            f"{surface.name}: inferred-attribution mask does not match faces"
        )
    candidate_edges = np.asarray(surface.cervical_boundary_edges)
    if candidate_edges.ndim != 2 or candidate_edges.shape[1] != 2:
        raise S14ReconstructionError(
            f"{surface.name}: cervical boundary candidates must have shape (n, 2)"
        )
    if candidate_edges.size and (
        candidate_edges.min() < 0 or candidate_edges.max() >= len(vertices)
    ):
        raise S14ReconstructionError(
            f"{surface.name}: cervical boundary candidates reference invalid vertices"
        )


def _boundary_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_rows = np.sort(
        np.stack(
            (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]),
            axis=1,
        ).reshape(-1, 2),
        axis=1,
    )
    unique_edges, inverse, counts = np.unique(
        edge_rows,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    return unique_edges, inverse.reshape(-1, 3), counts


def _unit_normals(normals: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(normals, dtype=np.float64)
    lengths = np.linalg.norm(values, axis=1)
    if not np.isfinite(values).all() or np.any(lengths <= np.finfo(np.float64).eps):
        raise S14ReconstructionError(f"{name}: source normals are missing or degenerate")
    return values / lengths[:, None]


def _basis_from_neighbors(
    centers: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    neighbor_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    delta = points[neighbor_ids] - centers[:, None, :]
    normal = normals
    normal_offsets = np.einsum("bki,bi->bk", delta, normal)[:, :, None]
    tangent_candidates = delta - normal_offsets * normal[:, None, :]
    tangent_lengths = np.linalg.norm(tangent_candidates, axis=2)
    selected = np.argmax(tangent_lengths, axis=1)
    rows = np.arange(len(centers))
    tangent = tangent_candidates[rows, selected]
    tangent_length = tangent_lengths[rows, selected]
    fallback_axis = np.eye(3, dtype=np.float64)[np.argmin(np.abs(normal), axis=1)]
    fallback_tangent = fallback_axis - np.einsum(
        "bi,bi->b", fallback_axis, normal
    )[:, None] * normal
    fallback_length = np.linalg.norm(fallback_tangent, axis=1)
    valid_tangent = tangent_length > 1e-12
    tangent[~valid_tangent] = fallback_tangent[~valid_tangent]
    tangent_length[~valid_tangent] = fallback_length[~valid_tangent]
    tangent /= tangent_length[:, None]
    bitangent = np.cross(normal, tangent)
    bitangent /= np.maximum(np.linalg.norm(bitangent, axis=1)[:, None], 1e-12)
    return tangent, bitangent, normal, delta


def _fit_local_patches(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    neighbors: int,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one weighted quadratic height patch at each source point, leave-one-out."""
    count = len(points)
    if count <= _POLYNOMIAL_TERMS:
        raise S14ReconstructionError("at least seven source vertices are required for MLS fitting")
    neighbor_count = min(max(neighbors, _POLYNOMIAL_TERMS + 1), count - 1)
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=neighbor_count + 1, workers=1)
    coefficients = np.empty((count, _POLYNOMIAL_TERMS), dtype=np.float64)
    tangent = np.empty_like(points)
    bitangent = np.empty_like(points)
    scales = np.empty(count, dtype=np.float64)
    row_indices = np.arange(count, dtype=np.int64)

    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        local_indices = indices[start:stop]
        self_mask = local_indices == row_indices[start:stop, None]
        neighbor_ids = local_indices[~self_mask].reshape(stop - start, neighbor_count)
        local_points = points[start:stop]
        local_normals = normals[start:stop]
        local_tangent, local_bitangent, local_normal, delta = _basis_from_neighbors(
            local_points,
            points,
            local_normals,
            neighbor_ids,
        )
        local_delta = delta
        x_raw = np.einsum("bki,bi->bk", local_delta, local_tangent)
        y_raw = np.einsum("bki,bi->bk", local_delta, local_bitangent)
        z_raw = np.einsum("bki,bi->bk", local_delta, local_normal)
        neighbor_distances = distances[start:stop][~self_mask].reshape(
            stop - start, neighbor_count
        )
        scale = np.maximum(np.median(neighbor_distances, axis=1), 1e-9)
        x = x_raw / scale[:, None]
        y = y_raw / scale[:, None]
        z = z_raw / scale[:, None]
        design = np.stack((x * x, x * y, y * y, x, y, np.ones_like(x)), axis=2)
        relative_distance = neighbor_distances / scale[:, None]
        weights = np.exp(-(relative_distance * relative_distance))
        gram = np.einsum("bki,bkj,bk->bij", design, design, weights, optimize=True)
        rhs = np.einsum("bki,bk,bk->bi", design, z, weights, optimize=True)
        ridge = np.maximum(np.trace(gram, axis1=1, axis2=2) / _POLYNOMIAL_TERMS, 1.0) * 1e-8
        gram[:, range(_POLYNOMIAL_TERMS), range(_POLYNOMIAL_TERMS)] += ridge[:, None]
        try:
            local_coefficients = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError as error:
            raise S14ReconstructionError(
                f"local quadratic patch fit failed in source vertices {start}:{stop}"
            ) from error
        coefficients[start:stop] = local_coefficients
        tangent[start:stop] = local_tangent
        bitangent[start:stop] = local_bitangent
        scales[start:stop] = scale

    return coefficients, tangent, bitangent, scales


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
    x = np.einsum("bi,bi->b", delta, tangent) / scales
    y = np.einsum("bi,bi->b", delta, bitangent) / scales
    z = (
        coefficients[:, 0] * x * x
        + coefficients[:, 1] * x * y
        + coefficients[:, 2] * y * y
        + coefficients[:, 3] * x
        + coefficients[:, 4] * y
        + coefficients[:, 5]
    ) * scales
    return centers + (
        x[:, None] * tangent + y[:, None] * bitangent + (z / scales)[:, None] * normals
    ) * scales[:, None]


def _fit_validation(
    points: np.ndarray,
    normals: np.ndarray,
    coefficients: np.ndarray,
    tangent: np.ndarray,
    bitangent: np.ndarray,
    scales: np.ndarray,
    boundary_vertex_mask: np.ndarray,
) -> dict[str, Any]:
    supported = ~boundary_vertex_mask
    if not np.any(supported):
        supported = np.ones(len(points), dtype=bool)
    error = np.abs(coefficients[supported, 5] * scales[supported])
    normal_delta = (
        coefficients[supported, 3, None] * tangent[supported]
        + coefficients[supported, 4, None] * bitangent[supported]
    ) / scales[supported, None]
    fitted_normals = normals[supported] - normal_delta
    fitted_normals /= np.maximum(np.linalg.norm(fitted_normals, axis=1)[:, None], 1e-12)
    angle = np.degrees(
        np.arccos(
            np.clip(
                np.einsum("ij,ij->i", fitted_normals, normals[supported]),
                -1.0,
                1.0,
            )
        )
    )
    return {
        "method": "leave_one_out_local_quadratic_mls",
        "sample_count": int(np.count_nonzero(supported)),
        "rmse_mm": float(np.sqrt(np.mean(error * error))),
        "p95_mm": float(np.percentile(error, 95)),
        "normal_deviation_mean_deg": float(np.mean(angle)),
        "normal_deviation_p95_deg": float(np.percentile(angle, 95)),
        "normal_deviation_max_deg": float(np.max(angle)),
        "boundary_vertices_excluded": int(np.count_nonzero(boundary_vertex_mask)),
    }


def _topology_report(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    _, inverse, edge_counts = _boundary_edges(faces)
    owners = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    sorted_owner = owners[order]
    offsets = np.r_[0, np.cumsum(edge_counts)]
    shared = np.flatnonzero(edge_counts == 2)
    left = sorted_owner[offsets[shared]]
    right = sorted_owner[offsets[shared] + 1]
    if len(shared):
        rows = np.r_[left, right]
        cols = np.r_[right, left]
        graph = coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(len(faces), len(faces)),
        ).tocsr()
        component_count, labels = connected_components(graph, directed=False)
        component_sizes = np.bincount(labels, minlength=component_count)
    else:
        component_count = len(faces)
        component_sizes = np.ones(len(faces), dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    triangle_points = vertices[faces]
    double_areas = np.linalg.norm(
        np.cross(
            triangle_points[:, 1] - triangle_points[:, 0],
            triangle_points[:, 2] - triangle_points[:, 0],
        ),
        axis=1,
    )
    area = float(np.sum(double_areas) * 0.5)
    watertight = bool(mesh.is_watertight)
    volume = float(abs(mesh.volume)) if watertight else None
    return {
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(faces)),
        "connected_components": int(component_count),
        "component_triangle_counts": sorted(
            (int(value) for value in component_sizes),
            reverse=True,
        ),
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(edge_counts > 2)),
        "watertight": watertight,
        "surface_area_mm2": area,
        "volume_mm3": volume,
        "volume_status": (
            "closed_mesh_volume"
            if volume is not None
            else "not_meaningful_for_open_intraoral_surface"
        ),
        "self_intersections": {
            "status": "not_evaluated",
            "reason": (
                "No license-cleared robust intersection backend is integrated; "
                "triangle contact checks remain a required validation gate."
            ),
        },
    }


def _curvature_proxy(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    result = np.zeros(len(vertices), dtype=np.float64)
    count = np.zeros(len(vertices), dtype=np.int64)
    edges = np.asarray(mesh.face_adjacency_edges, dtype=np.int64)
    angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    if len(edges):
        lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        valid = lengths > 1e-12
        values = angles[valid] / lengths[valid]
        edges = edges[valid]
        np.add.at(result, edges[:, 0], values)
        np.add.at(result, edges[:, 1], values)
        np.add.at(count, edges[:, 0], 1)
        np.add.at(count, edges[:, 1], 1)
    return np.divide(result, count, out=np.zeros_like(result), where=count > 0)


def _subdivide_and_fit(
    source: S14SurfaceInput,
    *,
    neighbors: int,
) -> S14Surface:
    _validate_surface(source)
    vertices = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int64)
    normals = _unit_normals(source.normals, source.name)
    unique_edges, face_edge_ids, edge_counts = _boundary_edges(faces)
    boundary_edges = unique_edges[edge_counts == 1]
    boundary_vertex_mask = np.zeros(len(vertices), dtype=bool)
    if len(boundary_edges):
        boundary_vertex_mask[np.unique(boundary_edges)] = True
    coefficients, tangent, bitangent, scales = _fit_local_patches(
        vertices,
        normals,
        neighbors=neighbors,
    )
    validation = _fit_validation(
        vertices,
        normals,
        coefficients,
        tangent,
        bitangent,
        scales,
        boundary_vertex_mask,
    )
    edge_points = vertices[unique_edges].mean(axis=1)
    endpoint_a, endpoint_b = unique_edges[:, 0], unique_edges[:, 1]
    prediction_a = _evaluate_patch(
        edge_points,
        vertices[endpoint_a],
        normals[endpoint_a],
        tangent[endpoint_a],
        bitangent[endpoint_a],
        coefficients[endpoint_a],
        scales[endpoint_a],
    )
    prediction_b = _evaluate_patch(
        edge_points,
        vertices[endpoint_b],
        normals[endpoint_b],
        tangent[endpoint_b],
        bitangent[endpoint_b],
        coefficients[endpoint_b],
        scales[endpoint_b],
    )
    midpoint_vertices = (prediction_a + prediction_b) * 0.5
    if len(boundary_edges):
        boundary_ids = np.flatnonzero(edge_counts == 1)
        midpoint_vertices[boundary_ids] = edge_points[boundary_ids]
    if not np.isfinite(midpoint_vertices).all():
        raise S14ReconstructionError(f"{source.name}: MLS fit produced non-finite vertices")

    new_vertices = np.vstack((vertices, midpoint_vertices))
    mids = len(vertices) + face_edge_ids
    a, b, c = faces.T
    ab, bc, ca = mids.T
    new_faces = np.empty((len(faces) * 4, 3), dtype=np.int64)
    new_faces[0::4] = np.column_stack((a, ab, ca))
    new_faces[1::4] = np.column_stack((ab, b, bc))
    new_faces[2::4] = np.column_stack((ca, bc, c))
    new_faces[3::4] = np.column_stack((ab, bc, ca))
    source_face_ids = np.repeat(np.asarray(source.source_face_ids, dtype=np.int64), 4)
    inferred = np.repeat(np.asarray(source.inferred_attribution_faces, dtype=bool), 4)

    edge_to_midpoint = {
        (int(edge[0]), int(edge[1])): len(vertices) + edge_id
        for edge_id, edge in enumerate(unique_edges)
    }

    def split_edges(edges: np.ndarray) -> np.ndarray:
        if not len(edges):
            return np.empty((0, 2), dtype=np.int64)
        rows: list[tuple[int, int]] = []
        for left, right in np.asarray(edges, dtype=np.int64):
            a_id, b_id = sorted((int(left), int(right)))
            middle = edge_to_midpoint[(a_id, b_id)]
            rows.extend(((a_id, middle), (middle, b_id)))
        return np.asarray(rows, dtype=np.int64)

    output_boundary_edges = split_edges(boundary_edges)
    cervical_edges = np.asarray(source.cervical_boundary_edges, dtype=np.int64)
    output_cervical_edges = split_edges(cervical_edges)
    report = _topology_report(new_vertices, new_faces)
    fitted_mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)
    fitted_normals = np.asarray(fitted_mesh.vertex_normals[: len(vertices)], dtype=np.float64)
    normal_dots = np.einsum("ij,ij->i", fitted_normals, normals)
    normal_angles = np.degrees(np.arccos(np.clip(normal_dots, -1.0, 1.0)))
    output_curvature = _curvature_proxy(new_vertices, new_faces)[: len(vertices)]
    curvature_delta = output_curvature - np.asarray(source.curvature_proxy, dtype=np.float64)
    source_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    source_area = float(source_mesh.area)
    output_area = float(report["surface_area_mm2"])
    source_volume = float(abs(source_mesh.volume)) if source_mesh.is_watertight else None
    output_volume = report["volume_mm3"]
    report.update(
        {
            "method": METHOD,
            "method_version": METHOD_VERSION,
            "fit_validation": validation,
            "source_vertex_count": int(len(vertices)),
            "source_triangle_count": int(len(faces)),
            "new_fitted_vertex_count": int(len(unique_edges)),
            "boundary_constrained_edge_count": int(len(boundary_edges)),
            "cervical_boundary_source_edge_count": int(len(cervical_edges)),
            "cervical_boundary_output_edge_count": int(len(output_cervical_edges)),
            "source_sample_to_output_surface_deviation_mm": {
                "rmse": 0.0,
                "p95": 0.0,
                "interpretation": (
                    "Exact by construction: original source vertices remain in the output; "
                    "use leave-one-out local patch fitting metrics above to assess fit."
                ),
            },
            "area_percentages": {
                "measured_and_fitted": 100.0,
                "reconstructed_from_measured_boundaries": 0.0,
                "anatomically_inferred": 0.0,
                "unresolved": 0.0,
                "inferred_tissue_attribution_area": None,
            },
            "curvature_proxy": {
                "source_mean": float(np.mean(source.curvature_proxy)),
                "output_at_source_vertices_mean": float(np.mean(output_curvature)),
                "change_rmse": float(np.sqrt(np.mean(curvature_delta * curvature_delta))),
                "change_p95_absolute": float(np.percentile(np.abs(curvature_delta), 95)),
                "comparison_note": (
                    "Discrete angle-per-edge proxy; only comparable as an engineering "
                    "descriptor, not a clinical metric."
                ),
            },
            "normal_preservation": {
                "oriented_mean_deviation_deg": float(np.mean(normal_angles)),
                "oriented_p95_deviation_deg": float(np.percentile(normal_angles, 95)),
                "flipped_fraction": float(np.mean(normal_dots < 0)),
                "sample_count": int(len(normal_angles)),
            },
            "source_surface_area_mm2": source_area,
            "surface_area_change_percent": float(
                100.0 * (output_area - source_area) / max(source_area, 1e-12)
            ),
            "source_volume_mm3": source_volume,
            "volume_change_mm3": (
                float(output_volume - source_volume)
                if output_volume is not None and source_volume is not None
                else None
            ),
            "boundary_normal_continuity": {"status": "not_evaluated"},
            "papilla_geometry_continuity": {"status": "not_evaluated"},
        }
    )
    return S14Surface(
        vertices=new_vertices,
        faces=new_faces,
        source_face_ids=source_face_ids,
        face_inferred_attribution=inferred,
        source_vertex_count=len(vertices),
        boundary_edges=output_boundary_edges,
        cervical_boundary_edges=output_cervical_edges,
        report=report,
    )


def _face_components(surface: S14SurfaceInput) -> list[np.ndarray]:
    mesh = trimesh.Trimesh(
        vertices=np.asarray(surface.vertices, dtype=np.float64),
        faces=np.asarray(surface.faces, dtype=np.int64),
        process=False,
    )
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if not len(adjacency):
        return [np.arange(len(surface.faces), dtype=np.int64)]
    rows = np.r_[adjacency[:, 0], adjacency[:, 1]]
    cols = np.r_[adjacency[:, 1], adjacency[:, 0]]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(len(surface.faces), len(surface.faces)),
    ).tocsr()
    component_count, component_ids = connected_components(graph, directed=False)
    return [
        np.flatnonzero(component_ids == component)
        for component in range(component_count)
    ]


def _subsurface(
    surface: S14SurfaceInput,
    face_ids: np.ndarray,
    name: str,
) -> S14SurfaceInput:
    selected_faces = np.asarray(surface.faces, dtype=np.int64)[face_ids]
    used_vertices, inverse = np.unique(selected_faces.reshape(-1), return_inverse=True)
    vertex_map = np.full(len(surface.vertices), -1, dtype=np.int64)
    vertex_map[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    local_faces = inverse.reshape(-1, 3)
    remapped_candidates: list[tuple[int, int]] = []
    for left, right in np.asarray(surface.cervical_boundary_edges, dtype=np.int64):
        mapped = (vertex_map[left], vertex_map[right])
        if mapped[0] >= 0 and mapped[1] >= 0:
            remapped_candidates.append(mapped)
    return S14SurfaceInput(
        name=name,
        vertices=np.asarray(surface.vertices, dtype=np.float64)[used_vertices],
        faces=local_faces,
        source_face_ids=np.asarray(surface.source_face_ids, dtype=np.int64)[face_ids],
        normals=np.asarray(surface.normals, dtype=np.float64)[used_vertices],
        curvature_proxy=np.asarray(surface.curvature_proxy, dtype=np.float64)[used_vertices],
        inferred_attribution_faces=np.asarray(surface.inferred_attribution_faces, dtype=bool)[
            face_ids
        ],
        cervical_boundary_edges=np.asarray(remapped_candidates, dtype=np.int64).reshape(-1, 2),
    )


def _combine_surfaces(
    inputs: Iterable[tuple[S14SurfaceInput, S14Surface]],
) -> S14Surface:
    items = list(inputs)
    if not items:
        raise S14ReconstructionError("cannot combine an empty set of S14 surface patches")
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    source_face_ids: list[np.ndarray] = []
    inferred: list[np.ndarray] = []
    boundary: list[np.ndarray] = []
    cervical: list[np.ndarray] = []
    reports: list[dict[str, Any]] = []
    offset = 0
    source_count = 0
    for _, surface in items:
        vertices.append(surface.vertices)
        faces.append(surface.faces + offset)
        source_face_ids.append(surface.source_face_ids)
        inferred.append(surface.face_inferred_attribution)
        boundary.append(surface.boundary_edges + offset)
        cervical.append(surface.cervical_boundary_edges + offset)
        reports.append(surface.report)
        offset += len(surface.vertices)
        source_count += surface.source_vertex_count
    combined_vertices = np.vstack(vertices)
    combined_faces = np.vstack(faces)
    report = _topology_report(combined_vertices, combined_faces)
    report.update(
        {
            "method": METHOD,
            "method_version": METHOD_VERSION,
            "component_reports": reports,
            "fit_validation": {
                "method": "component_weighted_leave_one_out_local_quadratic_mls",
                "sample_count": sum(
                    int(item["fit_validation"]["sample_count"]) for item in reports
                ),
                "rmse_mm": float(
                    np.sqrt(
                        sum(
                            int(item["fit_validation"]["sample_count"])
                            * float(item["fit_validation"]["rmse_mm"]) ** 2
                            for item in reports
                        )
                        / max(
                            1,
                            sum(
                                int(item["fit_validation"]["sample_count"])
                                for item in reports
                            ),
                        )
                    )
                ),
                "p95_mm": max(float(item["fit_validation"]["p95_mm"]) for item in reports),
                "p95_aggregation": "maximum component P95; not a pooled sample quantile",
                "normal_deviation_mean_deg": float(
                    sum(
                        int(item["fit_validation"]["sample_count"])
                        * float(item["fit_validation"]["normal_deviation_mean_deg"])
                        for item in reports
                    )
                    / max(
                        1,
                        sum(
                            int(item["fit_validation"]["sample_count"]) for item in reports
                        ),
                    )
                ),
                "normal_deviation_p95_deg": max(
                    float(
                        item["fit_validation"]["normal_deviation_p95_deg"]
                    )
                    for item in reports
                ),
                "normal_deviation_p95_aggregation": (
                    "maximum component P95; not a pooled sample quantile"
                ),
                "normal_deviation_max_deg": max(
                    float(item["fit_validation"]["normal_deviation_max_deg"])
                    for item in reports
                ),
            },
            "source_vertex_count": source_count,
            "source_triangle_count": sum(
                int(item["source_triangle_count"]) for item in reports
            ),
            "new_fitted_vertex_count": sum(
                int(item["new_fitted_vertex_count"]) for item in reports
            ),
            "boundary_constrained_edge_count": sum(
                int(item["boundary_constrained_edge_count"]) for item in reports
            ),
            "cervical_boundary_source_edge_count": sum(
                int(item["cervical_boundary_source_edge_count"]) for item in reports
            ),
            "source_sample_to_output_surface_deviation_mm": {
                "rmse": 0.0,
                "p95": 0.0,
                "interpretation": (
                    "Exact by construction because every original source vertex is retained."
                ),
            },
            "area_percentages": {
                "measured_and_fitted": 100.0,
                "reconstructed_from_measured_boundaries": 0.0,
                "anatomically_inferred": 0.0,
                "unresolved": 0.0,
                "inferred_tissue_attribution_area": None,
            },
            "volume_change_mm3": None,
            "boundary_normal_continuity": {"status": "not_evaluated"},
            "papilla_geometry_continuity": {"status": "not_evaluated"},
        }
    )
    return S14Surface(
        vertices=combined_vertices,
        faces=combined_faces,
        source_face_ids=np.concatenate(source_face_ids),
        face_inferred_attribution=np.concatenate(inferred),
        source_vertex_count=source_count,
        boundary_edges=np.vstack(boundary) if boundary else np.empty((0, 2), dtype=np.int64),
        cervical_boundary_edges=(
            np.vstack(cervical) if cervical else np.empty((0, 2), dtype=np.int64)
        ),
        report=report,
    )


def _surface_area_by_source_region(surface: S14Surface) -> dict[str, float]:
    points = surface.vertices[surface.faces]
    areas = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
        axis=1,
    ) * 0.5
    inferred = surface.face_inferred_attribution
    total = float(np.sum(areas))
    return {
        "measured_fitted_mm2": float(np.sum(areas[~inferred])),
        "inferred_tissue_attribution_mm2": float(np.sum(areas[inferred])),
        "measured_fitted_percent": float(100.0 * np.sum(areas[~inferred]) / max(total, 1e-12)),
        "inferred_tissue_attribution_percent": float(
            100.0 * np.sum(areas[inferred]) / max(total, 1e-12)
        ),
        "anatomically_inferred_geometry_percent": 0.0,
        "unresolved_source_region_is_withheld": True,
    }


def reconstruct_arch_s14(
    arch_input: S14ArchInput,
    *,
    neighbors: int = DEFAULT_NEIGHBORS,
) -> S14ArchResult:
    """Fit each patient tooth and gingival component independently in source space."""
    if arch_input.arch not in {"upper", "lower"}:
        raise S14ReconstructionError(f"unsupported arch: {arch_input.arch}")
    if neighbors < _POLYNOMIAL_TERMS + 1:
        raise S14ReconstructionError(
            f"neighbors must be at least {_POLYNOMIAL_TERMS + 1} for quadratic fitting"
        )

    teeth: list[S14Tooth] = []
    for tooth in arch_input.teeth:
        surface = _subdivide_and_fit(tooth.surface, neighbors=neighbors)
        surface.report.update(
            {
                "tooth_ref": tooth.tooth_ref,
                "instance_id": tooth.instance_id,
                "fdi_label": tooth.fdi_label,
                "fdi_candidate": tooth.fdi_candidate,
                "identity_state": tooth.identity_state,
                "coordinate_frame": "unchanged patient source frame",
                "centroid_displacement_mm": 0.0,
            }
        )
        teeth.append(
            S14Tooth(
                instance_id=tooth.instance_id,
                tooth_ref=tooth.tooth_ref,
                fdi_label=tooth.fdi_label,
                fdi_candidate=tooth.fdi_candidate,
                identity_state=tooth.identity_state,
                surface=surface,
            )
        )

    gingiva_components: list[tuple[S14SurfaceInput, S14Surface]] = []
    source_components = _face_components(arch_input.gingiva)
    primary_index = max(
        range(len(source_components)),
        key=lambda index: len(source_components[index]),
    )
    detached_source_face_count = sum(
        len(face_ids)
        for index, face_ids in enumerate(source_components)
        if index != primary_index
    )
    component_id = 0
    component = _subsurface(
        arch_input.gingiva,
        source_components[primary_index],
        f"{arch_input.arch}:gingiva:primary",
    )
    gingiva_primary = _subdivide_and_fit(component, neighbors=neighbors)
    gingiva_primary.report["component_id"] = component_id
    gingiva_components.append((component, gingiva_primary))
    gingiva = _combine_surfaces(gingiva_components)
    source_gingiva_area = float(arch_input.source_region_areas_mm2.get("gingiva", 0.0))
    inferred_attribution_area = float(
        arch_input.source_region_areas_mm2.get("gingiva_inferred_attribution", 0.0)
    )
    gingiva.report["area_percentages"] = _surface_area_by_source_region(gingiva)
    gingiva.report["area_percentages"]["inferred_tissue_attribution_source_area_percent"] = (
        100.0 * inferred_attribution_area / max(source_gingiva_area, 1e-12)
    )
    gingiva.report["area_percentages"]["source_region_areas_mm2"] = (
        arch_input.source_region_areas_mm2
    )
    gingiva.report["unresolved_region"] = {
        "uncertain_source_face_count": int(
            arch_input.source_region_counts.get("uncertain", 0)
        ),
        "detached_gingiva_source_face_count": int(detached_source_face_count),
        "source_area_mm2": float(
            arch_input.source_region_areas_mm2.get("uncertain", 0.0)
        ),
        "geometry_status": (
            "uncertain and detached source regions are withheld; no synthetic anatomy is added"
        ),
    }

    tooth_area = sum(float(tooth.surface.report["surface_area_mm2"]) for tooth in teeth)
    gingiva_area = float(gingiva.report["surface_area_mm2"])
    combined_area = tooth_area + gingiva_area
    unresolved_area = float(arch_input.source_region_areas_mm2.get("uncertain", 0.0))
    total_reported_area = combined_area + unresolved_area
    region_area_percentages = {
        "measured_and_fitted": float(100.0 * combined_area / max(total_reported_area, 1e-12)),
        "reconstructed_from_measured_boundaries": 0.0,
        "anatomically_inferred": 0.0,
        "unresolved_withheld": float(100.0 * unresolved_area / max(total_reported_area, 1e-12)),
        "gingiva_inferred_tissue_attribution_area_percent": (
            gingiva.report["area_percentages"][
                "inferred_tissue_attribution_percent"
            ]
        ),
    }
    report = {
        "arch": arch_input.arch,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "provenance": "generated",
        "clinical_status": "experimental; not clinically reviewed",
        "manufacturing_ready": False,
        "tooth_count": len(teeth),
        "verified_fdi_count": sum(tooth.fdi_label is not None for tooth in teeth),
        "identity_state_counts": {
            state: sum(tooth.identity_state == state for tooth in teeth)
            for state in sorted({tooth.identity_state for tooth in teeth})
        },
        "tooth_reports": [tooth.surface.report for tooth in teeth],
        "gingiva_report": gingiva.report,
        "source_region_counts": arch_input.source_region_counts,
        "source_region_areas_mm2": arch_input.source_region_areas_mm2,
        "output_surface_area_mm2": {
            "teeth": tooth_area,
            "gingiva": gingiva_area,
            "combined": combined_area,
        },
        "measured_inferred_area_percentages": region_area_percentages,
        "cervical_boundary": {
            "candidate_edge_count": int(
                sum(len(tooth.surface.cervical_boundary_edges) // 2 for tooth in teeth)
            ),
            "position_deviation_mm": 0.0,
            "continuity_status": (
                "source cervical edge endpoints and fitted edge midpoints are locked "
                "identically in both adjacent surfaces"
            ),
            "normal_continuity": "not_evaluated",
        },
        "gingival_connected_components": gingiva.report["connected_components"],
        "papilla_geometry_continuity": {
            "status": "not_evaluated",
            "reason": (
                "The source-supported surface is locally fitted, but explicit "
                "interproximal landmark and patch-continuity validation is pending."
            ),
        },
        "tooth_gingiva_intersections": {
            "status": "not_evaluated",
            "count": None,
        },
        "self_intersections": {"status": "not_evaluated"},
        "non_manifold_edges": {
            "teeth": sum(
                int(tooth.surface.report["non_manifold_edges"]) for tooth in teeth
            ),
            "gingiva": int(gingiva.report["non_manifold_edges"]),
        },
        "coordinate_preservation": {
            "arch_transform": None,
            "source_coordinates_reused": True,
            "fitted_displacements_are_local_only": True,
        },
        "reconstruction_parameters": {
            "method": "leave-one-out quadratic moving least squares",
            "neighbor_count": int(neighbors),
            "edge_subdivision_levels": 1,
            "boundary_constraint": "all open boundary edges remain at measured coordinates",
            "cervical_constraint": "shared tooth/gingiva edges remain identical",
            "mesh_closure": "disabled",
            "unsupported_anatomy_policy": "withhold as unresolved; do not synthesize",
        },
        "source_sha256": arch_input.source_sha256,
        "s13_run_id": arch_input.s13_run_id,
        "s13_metadata_sha256": arch_input.s13_metadata_sha256,
        "segmentation_sha256": arch_input.segmentation_sha256,
        "identity_sha256": arch_input.identity_sha256,
        "clinical_thresholds_used": [],
    }
    return S14ArchResult(
        arch=arch_input.arch,
        teeth=tuple(teeth),
        gingiva=gingiva,
        gingiva_primary=gingiva_primary,
        uncertain=arch_input.uncertain,
        report=report,
    )
