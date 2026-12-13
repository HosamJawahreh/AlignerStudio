"""Independent, fail-closed Screen 2 scan-base design wrapper.

Uses the repository's controlled contour-cut and loft generator on an immutable source mesh.
The result is always derived presentation geometry; it is never written back as the source scan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from engines.geometry.dental_base_contour import prepare_dental_model_base
from engines.reconstruction.mesh_integrity import audit_mesh


class ScanBaseDesignError(ValueError):
    """A bounded scan-base proposal could not be built or passed its integrity gates."""


def _orient_closed_faces(faces: np.ndarray) -> np.ndarray:
    """Orient a closed two-manifold consistently, rejecting contradictory constraints."""
    oriented = np.asarray(faces, dtype=np.int64).copy()
    directed_edges = np.concatenate((oriented[:, [0, 1]], oriented[:, [1, 2]], oriented[:, [2, 0]]))
    face_ids = np.tile(np.arange(len(oriented), dtype=np.int64), 3)
    edge_sign = np.where(directed_edges[:, 0] < directed_edges[:, 1], 1, -1)
    unique_edges, inverse, counts = np.unique(
        np.sort(directed_edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if not np.all(counts == 2):
        raise ScanBaseDesignError("base component is not a closed two-manifold")
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    adjacency: list[list[tuple[int, bool]]] = [[] for _ in range(len(oriented))]
    for edge_index in range(len(unique_edges)):
        rows = order[offsets[edge_index] : offsets[edge_index + 1]]
        face_a, face_b = int(face_ids[rows[0]]), int(face_ids[rows[1]])
        flip_xor = bool(edge_sign[rows[0]] == edge_sign[rows[1]])
        adjacency[face_a].append((face_b, flip_xor))
        adjacency[face_b].append((face_a, flip_xor))
    flips = np.full(len(oriented), -1, dtype=np.int8)
    for seed in range(len(oriented)):
        if flips[seed] >= 0:
            continue
        flips[seed] = 0
        stack = [seed]
        while stack:
            current = stack.pop()
            for other, xor in adjacency[current]:
                expected = int(flips[current]) ^ int(xor)
                if flips[other] < 0:
                    flips[other] = expected
                    stack.append(other)
                elif flips[other] != expected:
                    raise ScanBaseDesignError("base face winding constraints are contradictory")
    selected = flips.astype(bool)
    oriented[selected] = oriented[selected][:, [0, 2, 1]]
    return oriented


def _orient_outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Choose outward orientation after local manifold winding is consistent."""
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    signed_volume = float(
        np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    )
    if abs(signed_volume) <= 1e-9:
        raise ScanBaseDesignError("base has near-zero signed volume")
    return faces[:, [0, 2, 1]] if signed_volume < 0 else faces


def _exact_source_face_mapping(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    output_vertices: np.ndarray,
    output_faces: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Map only byte-exact source triangles; leave changed/ambiguous faces unmapped."""

    def key(vertices: np.ndarray, face: np.ndarray) -> bytes:
        triangle = np.asarray(vertices[face], dtype="<f8")
        order = np.lexsort((triangle[:, 2], triangle[:, 1], triangle[:, 0]))
        return np.ascontiguousarray(triangle[order]).tobytes()

    by_triangle: dict[bytes, list[int]] = {}
    for source_id, face in enumerate(source_faces):
        by_triangle.setdefault(key(source_vertices, face), []).append(source_id)
    mapped = np.full(len(output_faces), -1, dtype=np.int64)
    counts: dict[int, list[int]] = {}
    ambiguous = 0
    for output_id, face in enumerate(output_faces):
        candidates = by_triangle.get(key(output_vertices, face), [])
        if len(candidates) == 1:
            source_id = candidates[0]
            counts.setdefault(source_id, []).append(output_id)
        elif len(candidates) > 1:
            ambiguous += 1
    for source_id, output_ids in counts.items():
        if len(output_ids) == 1:
            mapped[output_ids[0]] = source_id
        else:
            ambiguous += len(output_ids)
    return mapped, ambiguous


@dataclass(frozen=True)
class ScanBaseDesignParams:
    base_height_mm: float = 8.0
    contour_offset_mm: float = 0.8
    minimum_base_thickness_mm: float = 2.0
    edge_profile_mm: float = 0.8
    transition_smoothness: float = 0.5
    integrate_with_scan: bool = False

    def validate(self) -> None:
        if not 4.0 <= self.base_height_mm <= 12.0:
            raise ScanBaseDesignError("base height must be within [4, 12] mm")
        if not 0.0 <= self.contour_offset_mm <= 3.0:
            raise ScanBaseDesignError("contour offset must be within [0, 3] mm")
        if not 1.0 <= self.minimum_base_thickness_mm <= 4.0:
            raise ScanBaseDesignError("minimum base thickness must be within [1, 4] mm")
        if not 0.0 <= self.edge_profile_mm <= 2.0:
            raise ScanBaseDesignError("edge profile must be within [0, 2] mm")
        if not 0.0 <= self.transition_smoothness <= 1.0:
            raise ScanBaseDesignError("transition smoothness must be within [0, 1]")
        if self.integrate_with_scan and self.contour_offset_mm != 0:
            raise ScanBaseDesignError(
                "integrated scan base requires contour_offset_mm=0 for the controlled cut"
            )


def generate_scan_base(
    vertices: Any,
    faces: Any,
    *,
    arch: str,
    case_id: str,
    source_sha256: str,
    params: ScanBaseDesignParams | None = None,
    protected_components: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate and fully gate an independent base proposal from one exact source arch."""
    if arch not in {"upper", "lower"} or not case_id or not source_sha256:
        raise ScanBaseDesignError("case, arch and source hash are required")
    p = params or ScanBaseDesignParams()
    p.validate()
    source_v = np.asarray(vertices, dtype=np.float64)
    source_f = np.asarray(faces, dtype=np.int64)
    if (
        source_v.ndim != 2
        or source_v.shape[1] != 3
        or source_f.ndim != 2
        or source_f.shape[1] != 3
        or not len(source_v)
        or not len(source_f)
        or not np.isfinite(source_v).all()
        or source_f.min() < 0
        or source_f.max() >= len(source_v)
    ):
        raise ScanBaseDesignError("source mesh is empty, malformed or non-finite")
    result = prepare_dental_model_base(
        source_v,
        source_f,
        arch=arch,
        case_id=case_id,
        source_scan_hash=source_sha256,
        base_height=p.base_height_mm,
        contour_offset_mm=p.contour_offset_mm,
        contour_smooth_passes=int(round(p.transition_smoothness * 12)),
        attach_to_scan=p.integrate_with_scan,
        loft_options={"edge_profile_mm": p.edge_profile_mm},
    )
    out_v = np.asarray(result.vertices, dtype=np.float64)
    out_f = np.asarray(result.faces, dtype=np.int64)
    if p.integrate_with_scan:
        # Preserve the engine's integrated result exactly; welding or reorientation here
        # could silently remap retained source geometry and hide boundary defects.
        source_face_ids, ambiguous_source_face_count = _exact_source_face_mapping(
            source_v, source_f, out_v, out_f
        )
    else:
        # The standalone contour loft emits coincident rim and plate vertices. Weld those
        # exact duplicates so the cap topology is connected, then orient the closed solid.
        unique_vertices, inverse = np.unique(out_v, axis=0, return_inverse=True)
        out_v = unique_vertices
        out_f = _orient_outward(out_v, _orient_closed_faces(inverse[out_f]))
        source_face_ids = np.full(len(out_f), -1, dtype=np.int64)
        ambiguous_source_face_count = 0
    integrity = audit_mesh(out_v, out_f)
    try:
        import meshlib.mrmeshpy as mr

        from engines.reconstruction.gingiva_presentation import to_mesh

        collision_pairs = int(
            mr.findSelfCollidingTriangles(to_mesh(out_v, out_f), touchIsIntersection=False).size()
        )
        collision_check = "completed"
    except Exception as exc:  # unavailable collision backend must never imply a pass
        collision_pairs = None
        collision_check = f"unavailable:{type(exc).__name__}"
    try:
        source_self_collision_pairs = int(
            mr.findSelfCollidingTriangles(
                mr.MeshPart(to_mesh(source_v, source_f)), touchIsIntersection=False
            ).size()
        )
        source_collision_check = "completed"
    except Exception as exc:  # baseline status is separately preserved from proposal status
        source_self_collision_pairs = None
        source_collision_check = f"unavailable:{type(exc).__name__}"
    try:
        import trimesh

        mesh = trimesh.Trimesh(out_v, out_f, process=False)
        floor = np.asarray(result.contour.plane_normal, dtype=np.float64)
        floor_coord = out_v @ floor
        floor_q = float(np.min(floor_coord))
        floor_vertices = out_v[np.abs(floor_coord - floor_q) <= 0.05]
        floor_residual = float(np.std(floor_vertices @ floor)) if len(floor_vertices) >= 3 else None
        export_bytes = mesh.export(file_type="stl")
        reloaded = trimesh.load(
            __import__("io").BytesIO(export_bytes), file_type="stl", force="mesh", process=False
        )
        reloaded.merge_vertices()
        export_reload = bool(
            len(reloaded.faces) == len(out_f)
            and np.isfinite(reloaded.vertices).all()
            and reloaded.is_watertight == mesh.is_watertight
        )
    except Exception as exc:
        floor_residual = None
        export_reload = False
        mesh = None
        export_error = type(exc).__name__
    else:
        export_error = None
    operation_parameters = result.provenance.get("operation_parameters") or {}
    loft_options = operation_parameters.get("loft_options") or {}
    edge_profile_applied = bool(
        p.integrate_with_scan
        and abs(float(loft_options.get("edge_profile_mm", 0.0)) - p.edge_profile_mm) <= 1e-9
        and int(operation_parameters.get("loft_ring_count", 0)) > 3
    )
    expected_depth = float(operation_parameters.get("base_height", 0.0))
    base_axis = np.asarray(result.contour.plane_normal, dtype=np.float64)
    if p.integrate_with_scan:
        contour_level = float(np.dot(result.contour.plane_origin, base_axis))
        source_median = float(np.median(source_v @ base_axis - contour_level))
        output_levels = out_v @ base_axis - contour_level
        floor_level = float(np.max(output_levels) if source_median < 0 else np.min(output_levels))
        measured_depth = abs(floor_level)
        floor_vertices = out_v[np.abs(out_v @ base_axis - (contour_level + floor_level)) <= 0.05]
        floor_residual = (
            float(np.std(floor_vertices @ base_axis)) if len(floor_vertices) >= 3 else None
        )
    else:
        base_levels = np.asarray(result.vertices, dtype=np.float64) @ base_axis
        measured_depth = float(np.ptp(base_levels)) if len(base_levels) else None
    thickness_passed = bool(
        measured_depth is not None
        and measured_depth + 1e-6 >= p.minimum_base_thickness_mm
        and abs(measured_depth - expected_depth) <= 0.05
    )
    passed = bool(
        integrity["watertight_topology"]
        and integrity["open_edge_count"] == 0
        and integrity["nonmanifold_edge_count"] == 0
        and integrity["degenerate_face_count"] == 0
        and collision_pairs == 0
        and export_reload
        and (floor_residual is not None and floor_residual <= 0.05)
        and thickness_passed
        and ambiguous_source_face_count == 0
        and not p.integrate_with_scan
    )
    integrated_gates = {
        "source_self_collision_pair_count": source_self_collision_pairs,
        "source_collision_check": source_collision_check,
        "proposal_self_collision_pair_count": collision_pairs,
        "proposal_collision_check": collision_check,
        "base_to_tooth_collision_pair_count": None,
        "base_to_gingiva_collision_pair_count": None,
        "lineage_ambiguous_face_count": ambiguous_source_face_count,
        "component_clearance_checks": "BLOCKED_REQUIRES_SOURCE_BOUND_TOOTH_AND_GINGIVA_COMPONENTS",
        "edge_profile_applied": edge_profile_applied,
        "transition_smoothness_scope": "ARCH_CONTOUR_SMOOTHING_ONLY",
    }
    component_collision_details: dict[str, dict[str, Any]] = {}
    if p.integrate_with_scan and protected_components is not None:
        generated_face_ids = np.flatnonzero(source_face_ids < 0)
        if not len(generated_face_ids):
            generated_mesh = None
        else:
            generated_faces = out_f[generated_face_ids]
            used_vertices = np.unique(generated_faces)
            local_index = np.full(len(out_v), -1, dtype=np.int64)
            local_index[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
            generated_mesh = to_mesh(out_v[used_vertices], local_index[generated_faces])
        tooth_pair_count = 0
        gingiva_pair_count = 0
        checked_kinds: set[str] = set()
        try:
            for component in protected_components:
                kind = str(component["kind"])
                component_ref = str(component.get("component_ref", kind))
                cv = np.asarray(component["vertices"], dtype=np.float64)
                cf = np.asarray(component["faces"], dtype=np.int64)
                component_mesh = to_mesh(cv, cf)
                hits = (
                    []
                    if generated_mesh is None
                    else mr.findCollidingTriangles(
                        mr.MeshPart(generated_mesh), mr.MeshPart(component_mesh)
                    )
                )
                count = int(hits.size()) if hasattr(hits, "size") else len(hits)
                examples = []
                for hit in list(hits)[:25]:
                    output_face_id = int(generated_face_ids[int(hit.aFace.get())])
                    examples.append(
                        {
                            "output_face_id": output_face_id,
                            "protected_component_face_id": int(hit.bFace.get()),
                            "centroid_xyz": out_v[out_f[output_face_id]].mean(axis=0).tolist(),
                        }
                    )
                component_collision_details[component_ref] = {
                    "kind": kind,
                    "collision_pair_count": count,
                    "checked_generated_face_count": int(len(generated_face_ids)),
                    "representative_pairs": examples,
                }
                if kind == "tooth":
                    tooth_pair_count += count
                elif kind == "observed_gingiva":
                    gingiva_pair_count += count
                checked_kinds.add(kind)
            if {"tooth", "observed_gingiva"}.issubset(checked_kinds):
                integrated_gates.update(
                    {
                        "base_to_tooth_collision_pair_count": tooth_pair_count,
                        "base_to_gingiva_collision_pair_count": gingiva_pair_count,
                        "component_clearance_checks": "COMPLETED",
                    }
                )
        except Exception as exc:
            integrated_gates["component_clearance_checks"] = f"FAILED:{type(exc).__name__}"
    integrated_ready = bool(
        p.integrate_with_scan
        and integrity["watertight_topology"]
        and integrity["open_edge_count"] == 0
        and integrity["nonmanifold_edge_count"] == 0
        and integrity["nonmanifold_vertex_count"] == 0
        and integrity["degenerate_face_count"] == 0
        and integrity["duplicate_face_count"] == 0
        and integrity["inconsistent_winding_edge_count"] == 0
        and collision_pairs == 0
        and export_reload
        and floor_residual is not None
        and floor_residual <= 0.05
        and thickness_passed
        and ambiguous_source_face_count == 0
        and integrated_gates["base_to_tooth_collision_pair_count"] == 0
        and integrated_gates["base_to_gingiva_collision_pair_count"] == 0
        and integrated_gates["component_clearance_checks"] == "COMPLETED"
        and integrated_gates["edge_profile_applied"]
    )
    return {
        "schema": "scan_base_design_proposal/v1",
        "case_id": case_id,
        "arch": arch,
        "source_sha256": source_sha256,
        "geometry_class": "PRESENTATION_ONLY_DERIVED_GEOMETRY",
        "clinical_geometry": False,
        "requires_review": True,
        "acceptance_state": (
            "READY_REVIEW_REQUIRED_SCAN_INTEGRATED_BASE"
            if integrated_ready
            else "REJECTED_SCAN_INTEGRATED_BASE"
            if p.integrate_with_scan
            else "READY_STANDALONE_BASE_COMPONENT"
            if passed and p.edge_profile_mm == 0
            else "PREVIEW_ONLY_EDGE_PROFILE_UNSUPPORTED"
            if passed
            else "REJECTED_BY_GEOMETRY_GATES"
        ),
        "parameters": asdict(p),
        "vertices": out_v,
        "faces": out_f,
        "integrity": integrity,
        "self_collision_pair_count": collision_pairs,
        "self_collision_check": collision_check,
        "flat_floor_plane_residual_mm": floor_residual,
        "measured_minimum_base_thickness_mm": measured_depth,
        "minimum_base_thickness_passed": thickness_passed,
        "scan_attachment": (
            "attached_by_controlled_surface_cut_and_contour_loft"
            if p.integrate_with_scan
            else "not_attached_standalone_support_component"
        ),
        "scan_integrated_ready": integrated_ready,
        "integrated_with_source_scan": p.integrate_with_scan,
        "source_face_ids": source_face_ids,
        "face_provenance_kind": [
            "retained_source_exact_triangle" if face_id >= 0 else "generated_or_unmatched"
            for face_id in source_face_ids
        ],
        "source_face_mapping_method": (
            "exact_unordered_triangle_coordinate_match"
            if p.integrate_with_scan
            else "not_applicable_standalone_base"
        ),
        "integrated_geometry_gates": integrated_gates,
        "protected_component_collisions": component_collision_details,
        "edge_profile_applied": edge_profile_applied,
        "unsupported_controls": [
            *([] if edge_profile_applied or p.edge_profile_mm == 0 else ["edge_profile_mm"]),
            "transition_smoothness_is_contour_smoothing_only",
        ],
        "export_reload_integrity": export_reload,
        "export_error": export_error,
        "source_geometry_unchanged": True,
        "provenance": result.provenance,
        "warnings": list(result.warnings),
        "metrics": dict(result.metrics),
        "gates_all_pass": passed or integrated_ready,
    }
