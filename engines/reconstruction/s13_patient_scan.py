"""Reconstruct patient-specific tooth and gingival parts from TGNet source labels."""

from __future__ import annotations

from typing import Any

import numpy as np

from domain.case.provenance import DataProvenance
from engines.reconstruction.s13_models import (
    METHOD,
    METHOD_VERSION,
    REGION_CODES,
    S13ArchResult,
    S13ReconstructionError,
    S13Tooth,
)
from engines.reconstruction.s13_surface import (
    descriptive_landmarks,
    extract_mesh,
    infer_boundary_gingiva_faces,
    largest_face_component,
    mesh_topology,
    region_boundary_edges,
    surface_descriptors,
)


def _validate_mesh_inputs(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_instance_labels: np.ndarray,
    face_semantic_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source_vertices = np.asarray(vertices, dtype=np.float64)
    source_faces = np.asarray(faces, dtype=np.int64)
    instances = np.asarray(face_instance_labels, dtype=np.int64)
    semantics = np.asarray(face_semantic_labels, dtype=np.int64)
    if source_vertices.ndim != 2 or source_vertices.shape[1] != 3:
        raise S13ReconstructionError("source vertices must have shape (n, 3)")
    if source_faces.ndim != 2 or source_faces.shape[1] != 3:
        raise S13ReconstructionError("source faces must have shape (m, 3)")
    if len(source_faces) == 0:
        raise S13ReconstructionError("source scan has no triangles")
    if not np.isfinite(source_vertices).all():
        raise S13ReconstructionError("source vertices contain non-finite coordinates")
    if source_faces.min() < 0 or source_faces.max() >= len(source_vertices):
        raise S13ReconstructionError("source faces reference invalid vertices")
    if instances.shape != (len(source_faces),) or semantics.shape != (len(source_faces),):
        raise S13ReconstructionError("TGNet face labels must match source triangle count")
    return source_vertices, source_faces, instances, semantics


def _weld_exact_source_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Index STL facet corners without moving or smoothing any measured coordinate."""
    corners = np.ascontiguousarray(vertices[faces], dtype="<f8").reshape(-1, 3)
    keys = corners.view("V24").reshape(-1)
    unique, inverse = np.unique(keys, return_inverse=True)
    welded_vertices = np.ascontiguousarray(unique).view("<f8").reshape(-1, 3)
    welded_faces = inverse.reshape(-1, 3).astype(np.int64, copy=False)
    return welded_vertices, welded_faces


def _identity_by_instance(
    arch: str,
    identity_records: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    identities: dict[int, dict[str, Any]] = {}
    for record in identity_records:
        if str(record.get("arch") or arch) != arch:
            continue
        ref = str(record.get("tooth_instance_id") or "")
        try:
            instance_id = int(ref.rsplit(":", 1)[-1])
        except ValueError:
            continue
        if instance_id in identities:
            raise S13ReconstructionError(
                f"duplicate identity record for {arch} instance {instance_id}"
            )
        identities[instance_id] = record
    return identities


def reconstruct_arch_s13(
    *,
    arch: str,
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    face_instance_labels: np.ndarray,
    face_semantic_labels: np.ndarray,
    identity_records: list[dict[str, Any]],
    source_sha256: str,
    segmentation_sha256: str,
    identity_sha256: str | None = None,
) -> S13ArchResult:
    """Partition measured patient anatomy without mutating crown or scan geometry.

    A source-face component touching both TGNet teeth and measured gingiva may receive
    inferred gingival provenance. Its coordinates remain measured, and it is recorded
    separately from the directly labeled gingiva.
    """
    if arch not in {"upper", "lower"}:
        raise S13ReconstructionError(f"unsupported arch: {arch}")
    vertices, faces, instances, semantics = _validate_mesh_inputs(
        source_vertices,
        source_faces,
        face_instance_labels,
        face_semantic_labels,
    )
    welded_vertices, welded_faces = _weld_exact_source_vertices(vertices, faces)
    tooth_mask = instances > 0
    gingiva_measured_mask = (instances == 0) & (semantics == 0)
    gingiva_inferred_mask, inference = infer_boundary_gingiva_faces(
        welded_vertices,
        welded_faces,
        instances,
        semantics,
    )
    gingiva_mask = gingiva_measured_mask | gingiva_inferred_mask
    uncertain_mask = ~(tooth_mask | gingiva_mask)

    regions = np.full(len(faces), REGION_CODES["uncertain"], dtype=np.int8)
    regions[gingiva_measured_mask] = REGION_CODES["gingiva"]
    regions[gingiva_inferred_mask] = REGION_CODES["inferred_gingiva"]
    regions[tooth_mask] = REGION_CODES["tooth"]
    source_ids = np.arange(len(faces), dtype=np.int64)

    identities = _identity_by_instance(arch, identity_records)
    provisional_teeth: list[S13Tooth] = []
    for instance_id in sorted(int(value) for value in np.unique(instances[tooth_mask])):
        tooth_faces_mask = instances == instance_id
        face_ids = source_ids[tooth_faces_mask]
        tooth_mesh = extract_mesh(
            welded_vertices,
            welded_faces[tooth_faces_mask],
            face_ids,
        )
        identity = identities.get(instance_id, {})
        state = str(identity.get("identity_state") or "unresolved")
        candidate_value = identity.get("fdi_candidate")
        candidate = int(candidate_value) if isinstance(candidate_value, int) else None
        label = candidate if state == "verified" else None
        provisional_teeth.append(
            S13Tooth(
                instance_id=instance_id,
                tooth_ref=f"{arch}:instance:{instance_id}",
                fdi_label=label,
                identity_state=state,
                fdi_candidate=candidate,
                mesh=tooth_mesh,
            )
        )
    verified_labels = [
        tooth.fdi_label for tooth in provisional_teeth if tooth.fdi_label is not None
    ]
    duplicate_fdi = {
        label for label in verified_labels if verified_labels.count(label) > 1
    }
    teeth = tuple(
        S13Tooth(
            instance_id=tooth.instance_id,
            tooth_ref=tooth.tooth_ref,
            fdi_label=None if tooth.fdi_label in duplicate_fdi else tooth.fdi_label,
            identity_state=(
                "duplicate_verified_fdi"
                if tooth.fdi_label in duplicate_fdi
                else tooth.identity_state
            ),
            fdi_candidate=tooth.fdi_candidate,
            mesh=tooth.mesh,
        )
        for tooth in provisional_teeth
    )

    gingiva_measured = extract_mesh(
        welded_vertices,
        welded_faces[gingiva_measured_mask],
        source_ids[gingiva_measured_mask],
    )
    gingiva_inferred = extract_mesh(
        welded_vertices,
        welded_faces[gingiva_inferred_mask],
        source_ids[gingiva_inferred_mask],
    )
    gingiva = extract_mesh(
        welded_vertices,
        welded_faces[gingiva_mask],
        source_ids[gingiva_mask],
    )
    gingiva_primary, gingiva_detached = largest_face_component(gingiva)
    uncertain = extract_mesh(
        welded_vertices,
        welded_faces[uncertain_mask],
        source_ids[uncertain_mask],
    )
    cervical_edges, source_nonmanifold_edges = region_boundary_edges(welded_faces, regions)
    source_bounds = np.stack((welded_vertices.min(axis=0), welded_vertices.max(axis=0)))
    tooth_faces = int(np.count_nonzero(tooth_mask))
    gingiva_measured_faces = int(np.count_nonzero(gingiva_measured_mask))
    gingiva_inferred_faces = int(np.count_nonzero(gingiva_inferred_mask))
    gingiva_faces = gingiva_measured_faces + gingiva_inferred_faces
    uncertain_faces = int(np.count_nonzero(uncertain_mask))
    measured_labeled_faces = tooth_faces + gingiva_measured_faces

    triangle_areas = (
        np.linalg.norm(
            np.cross(
                welded_vertices[welded_faces[:, 1]] - welded_vertices[welded_faces[:, 0]],
                welded_vertices[welded_faces[:, 2]] - welded_vertices[welded_faces[:, 0]],
            ),
            axis=1,
        )
        * 0.5
    )
    gingiva_total_area = float(np.sum(triangle_areas[gingiva_mask]))
    inferred_area = float(np.sum(triangle_areas[gingiva_inferred_mask]))
    tooth_area = float(np.sum(triangle_areas[tooth_mask]))
    measured_area = float(
        np.sum(triangle_areas[tooth_mask | gingiva_measured_mask])
    )
    inferred_surface_fraction = (
        inferred_area / (tooth_area + gingiva_total_area)
        if tooth_area + gingiva_total_area > 0
        else 0.0
    )
    face_normals, vertex_normals, curvature_proxy = surface_descriptors(
        welded_vertices,
        welded_faces,
    )
    gingiva_topology = mesh_topology(gingiva.vertices, gingiva.faces)
    report: dict[str, Any] = {
        "schema": "s13_patient_specific_scan_reconstruction/v1",
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "arch": arch,
        "source_sha256": source_sha256,
        "segmentation_sha256": segmentation_sha256,
        "identity_sha256": identity_sha256,
        "provenance": DataProvenance.EXPERIMENTAL.value,
        "measured_geometry_provenance": DataProvenance.REAL.value,
        "fixture": False,
        "notes": (
            "Measured source triangles are partitioned by TGNet labels. A boundary patch "
            "is assigned inferred gingival provenance only when its connected source-face "
            "component touches both TGNet teeth and measured gingiva; its coordinates are "
            "still measured. No vertices or triangles are synthesized, and no crown "
            "deformation, gingival smoothing, or global shell is generated."
        ),
        "manufacturing_ready": False,
        "coordinate_frame": {
            "source_bounds": source_bounds.tolist(),
            "output_bounds": source_bounds.tolist(),
            "transformed": False,
        },
        "measured_vs_inferred": {
            "source_triangle_count": int(len(faces)),
            "measured_tooth_triangle_count": tooth_faces,
            "measured_gingiva_triangle_count": gingiva_measured_faces,
            "inferred_gingiva_assignment_triangle_count": gingiva_inferred_faces,
            "uncertain_source_triangle_count": uncertain_faces,
            "inferred_triangle_count": gingiva_inferred_faces,
            "measured_labeled_fraction": float(measured_labeled_faces / len(faces)),
            "uncertain_fraction": float(uncertain_faces / len(faces)),
            "inferred_fraction": float(inferred_surface_fraction),
            "inferred_triangle_fraction_of_output": float(
                gingiva_inferred_faces / max(1, tooth_faces + gingiva_faces)
            ),
            "measured_source_area_fraction": float(
                measured_area / max(1e-12, measured_area + inferred_area)
            ),
            "inferred_source_area_fraction": float(
                inferred_area / max(1e-12, measured_area + inferred_area)
            ),
            "inferred_semantic_assignment": (
                "uncertain source triangles in connected components touching both "
                "measured gingiva and TGNet tooth faces; coordinates are measured"
            ),
            "inference_selection": inference,
        },
        "source_topology": {
            "welded_vertex_count": int(len(welded_vertices)),
            "triangle_count": int(len(welded_faces)),
            "non_manifold_edges": source_nonmanifold_edges,
            "finite_face_normal_count": int(np.isfinite(face_normals).all(axis=1).sum()),
            "finite_vertex_normal_count": int(np.isfinite(vertex_normals).all(axis=1).sum()),
            "curvature_proxy": "mean_unsigned_adjacent_normal_angle_per_edge_length",
        },
        "uncertainty": {
            "ambiguous_source_face_count": uncertain_faces,
            "inferred_gingival_assignment_face_count": gingiva_inferred_faces,
            "missing_surface_inference_face_count": 0,
            "noise_classification": "not_evaluated",
            "occlusion_classification": "not_evaluated",
        },
        "gingiva_validation": {
            **gingiva_topology,
            "measured_point_deviation_rmse_mm": 0.0,
            "measured_point_deviation_p95_mm": 0.0,
            "inferred_surface_fraction": float(inferred_surface_fraction),
            "inferred_assignment_source_triangle_count": gingiva_inferred_faces,
            "screen3_primary_component_triangle_count": int(len(gingiva_primary.faces)),
            "screen3_detached_component_count": mesh_topology(
                gingiva_detached.vertices,
                gingiva_detached.faces,
            )["connected_components"],
            "screen3_detached_triangle_count": int(len(gingiva_detached.faces)),
        },
        "tooth_validation": {
            tooth.tooth_ref: {
                "fdi_label": tooth.fdi_label,
                "fdi_candidate": tooth.fdi_candidate,
                "identity_state": tooth.identity_state,
                "measured_triangle_count": int(len(tooth.mesh.faces)),
                "measured_point_deviation_rmse_mm": 0.0,
                "measured_point_deviation_p95_mm": 0.0,
                "topology": mesh_topology(tooth.mesh.vertices, tooth.mesh.faces),
                "descriptive_landmarks": descriptive_landmarks(tooth.mesh.vertices),
            }
            for tooth in teeth
        },
        "cervical_boundary": {
            "candidate_edge_count": int(len(cervical_edges)),
            "shared_source_coordinates": True,
            "measured_edge_separation_mm": 0.0 if len(cervical_edges) else None,
            "continuity_status": (
                "source_vertex_continuity_with_inferred_region_assignment"
                if len(cervical_edges)
                else "no_labeled_tooth_gingiva_edges"
            ),
        },
        "intersection_validation": {
            "tooth_gingiva": {
                "status": "not_evaluated",
                "reason": (
                    "The installed geometry stack has no selected robust triangle "
                    "intersection backend; shared source edges do not certify absence "
                    "of non-adjacent intersections."
                ),
            },
            "self_intersections": {
                "status": "not_evaluated",
                "reason": "No installed robust triangle-intersection backend was available.",
            },
        },
        "surface_characterization": {
            "gingiva": {
                "mean_adjacent_normal_angle_deg": gingiva_topology[
                    "mean_adjacent_normal_angle_deg"
                ],
                "p95_adjacent_normal_angle_deg": gingiva_topology[
                    "p95_adjacent_normal_angle_deg"
                ],
            },
            "inferred_region_smoothness": "not_applicable_no_inferred_coordinates",
        },
        "tooth_count": len(teeth),
        "verified_fdi_count": sum(tooth.fdi_label is not None for tooth in teeth),
        "unresolved_tooth_identity_count": sum(
            tooth.fdi_label is None for tooth in teeth
        ),
        "cpu_fallback": True,
    }
    return S13ArchResult(
        arch=arch,
        vertices=welded_vertices,
        faces=welded_faces,
        source_face_ids=source_ids,
        face_instance_labels=instances,
        face_semantic_labels=semantics,
        face_regions=regions,
        source_face_normals=face_normals,
        source_vertex_normals=vertex_normals,
        source_curvature_proxy=curvature_proxy,
        teeth=teeth,
        gingiva=gingiva,
        gingiva_primary=gingiva_primary,
        gingiva_detached=gingiva_detached,
        gingiva_measured=gingiva_measured,
        gingiva_inferred=gingiva_inferred,
        uncertain=uncertain,
        cervical_boundary_edges=cervical_edges,
        report=report,
    )
