"""Isolated S7.4 arch gingiva and printable-base research builders.

Nothing in this module is used by Automated Prepare.  It builds deterministic preview
components from frozen source geometry and returns fail-closed validation evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import numpy as np
from scipy.spatial import Delaunay
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon
from shapely.ops import unary_union

from engines.reconstruction.gingiva_design import (
    GingivaDesignError,
    GingivaDesignParams,
    generate_gingiva_design,
)
from engines.reconstruction.mesh_integrity import audit_mesh
from engines.reconstruction.tooth_constrained_gingiva import (
    _recover_cervical_cycles,
    extract_source_bound_tooth_meshes,
)


class S74GeometryError(ValueError):
    """The source evidence cannot support an unambiguous S7.4 design component."""


@dataclass(frozen=True)
class StudyBaseParams:
    profile: str = "parallel"
    depth_mm: float = 8.0
    edge_radius_mm: float = 0.8
    alpha_radius_mm: float = 18.0
    perimeter_samples: int = 256

    def validate(self) -> None:
        if self.profile not in {"abo", "abo_2013", "ricketts", "parallel", "tweed"}:
            raise S74GeometryError("unsupported study-base profile")
        if not 4 <= self.depth_mm <= 12:
            raise S74GeometryError("base depth must be within [4, 12] mm")
        if not 0 <= self.edge_radius_mm <= 2:
            raise S74GeometryError("edge radius must be within [0, 2] mm")
        if not 5 <= self.alpha_radius_mm <= 40:
            raise S74GeometryError("arch-envelope alpha radius must be within [5, 40] mm")
        if not 64 <= self.perimeter_samples <= 1024:
            raise S74GeometryError("perimeter sample count must be within [64, 1024]")


_PROFILE_FACTORS = {
    # Shared normalized CAD profile families; these are not validated replicas of vendor presets.
    "abo": {"floor_inset": 0.72, "shoulder_fraction": 0.12},
    "abo_2013": {"floor_inset": 0.82, "shoulder_fraction": 0.14},
    "ricketts": {"floor_inset": 0.58, "shoulder_fraction": 0.10},
    "parallel": {"floor_inset": 0.50, "shoulder_fraction": 0.08},
    "tweed": {"floor_inset": 0.66, "shoulder_fraction": 0.11},
}


def _alpha_perimeter(points: np.ndarray, alpha_radius: float) -> Polygon:
    """Return a single measured concave support envelope; refuse ambiguous fragments."""
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 20:
        raise S74GeometryError("arch envelope has insufficient distinct support points")
    if len(points) > 5000:
        # Deterministic spatial thinning bounds Delaunay memory while retaining the outline.
        cell = max(float(np.ptp(points, axis=0).max()) / 500.0, 0.15)
        keys = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        points = points[np.sort(keep)]
    tri = Delaunay(points)
    accepted = []
    for simplex in tri.simplices:
        p = points[simplex]
        lengths = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
        a, b = p[1] - p[0], p[2] - p[0]
        area2 = abs(float(a[0] * b[1] - a[1] * b[0]))
        if area2 <= 1e-10:
            continue
        radius = float(np.prod(lengths) / (2.0 * area2))
        if radius <= alpha_radius:
            accepted.append(Polygon(p))
    if not accepted:
        raise S74GeometryError("arch support points do not define an alpha envelope")
    result = unary_union(accepted)
    if result.geom_type == "MultiPolygon":
        polygons = sorted(result.geoms, key=lambda item: item.area, reverse=True)
        if len(polygons) != 1 or polygons[0].area < result.area * 0.98:
            raise S74GeometryError("arch envelope is disconnected; refusing arbitrary hull closure")
        result = polygons[0]
    if not isinstance(result, Polygon) or not result.is_valid or result.interiors:
        raise S74GeometryError("arch envelope is invalid or contains unsupported holes")
    if result.area <= 1e-6:
        raise S74GeometryError("arch envelope has negligible area")
    return result


def _resample_ring(coords: np.ndarray, count: int) -> np.ndarray:
    ring = np.asarray(coords, dtype=np.float64)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    closed = np.vstack((ring, ring[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 1e-8:
        raise S74GeometryError("arch perimeter has zero length")
    t = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    result = np.column_stack([np.interp(t, cumulative, closed[:, axis]) for axis in range(2)])
    area2 = float(
        np.sum(result[:, 0] * np.roll(result[:, 1], -1) - result[:, 1] * np.roll(result[:, 0], -1))
    )
    return result if area2 > 0 else result[::-1].copy()


def _cap_faces(ring: np.ndarray, offset: int, *, reverse: bool) -> list[tuple[int, int, int]]:
    polygon = Polygon(ring)
    mapping = {
        (round(float(point[0]), 8), round(float(point[1]), 8)): offset + index
        for index, point in enumerate(ring)
    }
    result = []
    triangles = constrained_delaunay_triangles(polygon)
    for triangle in triangles.geoms:
        if not polygon.covers(triangle.representative_point()):
            continue
        points = np.asarray(triangle.exterior.coords[:-1], dtype=np.float64)
        ids = []
        for point in points:
            key = (round(float(point[0]), 8), round(float(point[1]), 8))
            if key not in mapping:
                raise S74GeometryError("cap triangulation introduced an unmapped boundary vertex")
            ids.append(mapping[key])
        face = tuple(ids)
        result.append(face[::-1] if reverse else face)
    if not result:
        raise S74GeometryError("perimeter cap triangulation is empty")
    return result


class ArchGingivaBuilder:
    """Build a source-bound cervical patch network with explicit synthetic provenance."""

    def build(
        self,
        vertices: Any,
        faces: Any,
        semantic_labels: Any,
        instance_labels: Any,
        *,
        arch: str,
        source_sha256: str,
        params: GingivaDesignParams | None = None,
    ) -> dict[str, Any]:
        source_v = np.asarray(vertices, dtype=np.float64)
        source_f = np.asarray(faces, dtype=np.int64)
        semantic = np.asarray(semantic_labels, dtype=np.int32)
        instance = np.asarray(instance_labels, dtype=np.int32)
        teeth, mapping = extract_source_bound_tooth_meshes(
            source_v, source_f, semantic, instance, arch=arch
        )
        loop_methods: dict[str, str] = {}
        for tooth in teeth:
            tv, tf = tooth["vertices"], tooth["faces"]
            try:
                from engines.reconstruction.gingiva_design import extract_cervical_margin

                loop = extract_cervical_margin(tv, tf)
                loop_methods[tooth["tooth_ref"]] = "unique_closed_source_boundary"
            except GingivaDesignError as original:
                loops = _recover_cervical_cycles(tv, tf)
                if not loops:
                    raise S74GeometryError(
                        f"{tooth['tooth_ref']} has no recoverable closed source-edge boundary"
                    ) from original
                lengths = [
                    float(np.linalg.norm(np.roll(tv[loop], -1, axis=0) - tv[loop], axis=1).sum())
                    for loop in loops
                ]
                order = np.argsort(lengths)[::-1]
                if len(order) > 1 and lengths[order[1]] >= 0.9 * lengths[order[0]]:
                    raise S74GeometryError(
                        f"{tooth['tooth_ref']} has ambiguous cervical boundary cycles"
                    ) from original
                loop = loops[int(order[0])]
                loop_methods[tooth["tooth_ref"]] = "largest_recovered_even_degree_source_cycle"
            if len(loop) < 8 or len(np.unique(loop)) != len(loop):
                raise S74GeometryError(f"{tooth['tooth_ref']} cervical loop is malformed")
            tooth["cervical_boundary_vertex_ids"] = loop

        gum_ids = np.flatnonzero((semantic == 0) & (instance == 0)).astype(np.int64)
        gum_vertices = np.unique(source_f[gum_ids])
        local_map = np.full(len(source_v), -1, dtype=np.int64)
        local_map[gum_vertices] = np.arange(len(gum_vertices))
        proposal = generate_gingiva_design(
            teeth,
            source_v[gum_vertices],
            observed_faces=local_map[source_f[gum_ids]],
            observed_source_vertex_ids=gum_vertices,
            source_face_ids=gum_ids,
            arch=arch,
            source_sha256=source_sha256,
            params=params,
        )
        proposal["schema"] = "s7_4_arch_gingiva/v1"
        proposal["builder"] = "ArchGingivaBuilder"
        proposal["boundary_methods"] = loop_methods
        proposal["tooth_mesh_mapping"] = mapping
        proposal["observed_layer"] = {
            "source_face_ids": gum_ids,
            "source_vertex_ids": gum_vertices,
            "source_geometry_immutable": True,
        }
        proposal["design_layer"] = {
            "face_provenance": proposal["face_provenance"],
            "synthetic_face_count": int(
                sum(bool(item["synthetic"]) for item in proposal["face_provenance"])
            ),
        }
        proposal["production_eligible"] = False
        return proposal


class PrintableStudyBaseBuilder:
    """Build an isolated solid base from a fitted concave arch envelope.

    The closed base is a preview component.  It is not fused to the raw scan; assembly
    validation must establish a verified join before any printable-model claim is made.
    """

    def build(
        self,
        support_points: Any,
        *,
        arch: str,
        case_id: str,
        source_sha256: str,
        floor_origin: Any,
        floor_normal: Any,
        params: StudyBaseParams | None = None,
    ) -> dict[str, Any]:
        p = params or StudyBaseParams()
        p.validate()
        points = np.asarray(support_points, dtype=np.float64)
        origin = np.asarray(floor_origin, dtype=np.float64)
        normal = np.asarray(floor_normal, dtype=np.float64)
        if (
            arch not in {"upper", "lower"}
            or not case_id
            or len(source_sha256) != 64
            or points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or origin.shape != (3,)
            or normal.shape != (3,)
            or not np.isfinite(normal).all()
            or np.linalg.norm(normal) < 1e-8
        ):
            raise S74GeometryError("base inputs or source identity are malformed")
        normal = normal / np.linalg.norm(normal)
        centered = points - origin
        _, singular, axes = np.linalg.svd(centered, full_matrices=False)
        if len(singular) < 2 or singular[1] < 1e-5:
            raise S74GeometryError("base support does not define an arch plane")
        u = axes[0] - np.dot(axes[0], normal) * normal
        if np.linalg.norm(u) < 1e-8:
            u = axes[1] - np.dot(axes[1], normal) * normal
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        frame = np.column_stack((u, v))
        uv = centered @ frame
        envelope = _alpha_perimeter(uv, p.alpha_radius_mm)
        profile = _PROFILE_FACTORS[p.profile]
        if p.edge_radius_mm > 0:
            # Use a rounded lower shoulder while preserving a constant measured floor.
            inner = envelope.buffer(-p.edge_radius_mm * profile["floor_inset"], join_style="round")
            if not isinstance(inner, Polygon) or inner.is_empty or not inner.is_valid:
                raise S74GeometryError("edge profile collapses the fitted perimeter")
        else:
            inner = envelope
        outer_ring = _resample_ring(np.asarray(envelope.exterior.coords), p.perimeter_samples)
        floor_ring = _resample_ring(np.asarray(inner.exterior.coords), p.perimeter_samples)
        top_height = float(np.max(centered @ normal))
        floor_height = top_height - p.depth_mm
        shoulder_height = min(
            p.depth_mm * profile["shoulder_fraction"], max(p.edge_radius_mm, 0.05)
        )
        top_shoulder = envelope.buffer(-min(p.edge_radius_mm * 0.15, 0.3), join_style="round")
        if not isinstance(top_shoulder, Polygon) or top_shoulder.is_empty:
            raise S74GeometryError("top perimeter shoulder collapses the fitted arch outline")
        top_shoulder_ring = _resample_ring(
            np.asarray(top_shoulder.exterior.coords), p.perimeter_samples
        )
        ring_specs = [
            (outer_ring, top_height),
            (top_shoulder_ring, top_height - shoulder_height),
            (floor_ring, floor_height + min(p.edge_radius_mm, p.depth_mm * 0.1)),
            (floor_ring, floor_height),
        ]
        out_vertices: list[np.ndarray] = []
        for ring, height in ring_specs:
            out_vertices.extend(origin + ring @ frame.T + normal * height)
        n = p.perimeter_samples
        out_faces: list[tuple[int, int, int]] = []
        for layer in range(len(ring_specs) - 1):
            a, b = layer * n, (layer + 1) * n
            for i in range(n):
                j = (i + 1) % n
                out_faces.extend(((a + i, a + j, b + j), (a + i, b + j, b + i)))
        # Roof and floor caps reuse their exact perimeter vertex IDs, so the output is
        # topologically closed instead of a visually capped overlay.
        out_faces.extend(_cap_faces(outer_ring, 0, reverse=False))
        out_faces.extend(_cap_faces(floor_ring, 3 * n, reverse=True))
        vertices = np.asarray(out_vertices, dtype=np.float64)
        faces = np.asarray(out_faces, dtype=np.int64)
        from engines.reconstruction.scan_base_design import _orient_closed_faces, _orient_outward

        faces = _orient_outward(vertices, _orient_closed_faces(faces))
        try:
            # MeshLib's doubleOffsetVdb converts this bounded, newly designed base to a
            # localized OpenVDB level set and polygonizes it back. The immutable scan and
            # tooth meshes are never passed to this operation.
            import meshlib.mrmeshnumpy as mn
            import meshlib.mrmeshpy as mr

            from engines.reconstruction.gingiva_presentation import to_mesh

            settings = mr.DoubleOffsetSettings()
            # A 0.35 mm working voxel preserves the designed edge profile without
            # exploding a ~2k-face CAD base into million-face output meshes.
            settings.voxelSize = max(0.25, min(0.35, p.edge_radius_mm * 0.4375))
            settings.offsetA = p.edge_radius_mm * 0.25
            settings.offsetB = -p.edge_radius_mm * 0.25
            settings.adaptivity = 0.2
            vdb_mesh = mr.doubleOffsetVdb(mr.MeshPart(to_mesh(vertices, faces)), settings)
            vdb_vertices = mn.getNumpyVerts(vdb_mesh).astype(np.float64)
            vdb_faces = mn.getNumpyFaces(vdb_mesh.topology).astype(np.int64)
            if (
                vdb_vertices.ndim != 2
                or vdb_vertices.shape[1] != 3
                or not len(vdb_faces)
                or not np.isfinite(vdb_vertices).all()
                or vdb_faces.min() < 0
                or vdb_faces.max() >= len(vdb_vertices)
            ):
                raise S74GeometryError("OpenVDB remesh returned invalid indexed geometry")
            vertices = vdb_vertices
            faces = _orient_outward(vertices, _orient_closed_faces(vdb_faces))
            level_projection = vertices @ normal
            remeshed_depth = float(np.ptp(level_projection))
            if remeshed_depth <= 1e-8:
                raise S74GeometryError("OpenVDB remesh collapsed the base depth axis")
            depth_scale = float(p.depth_mm / remeshed_depth)
            depth_correction = (
                (level_projection - float(level_projection.min())) * (depth_scale - 1.0)
            )
            vertices += (
                normal[None, :]
                * depth_correction[:, None]
            )
            vdb_stage = {
                "engine": "MeshLib doubleOffsetVdb / OpenVDB",
                "status": "completed",
                "voxel_size_mm": float(settings.voxelSize),
                "offset_a_mm": float(settings.offsetA),
                "offset_b_mm": float(settings.offsetB),
                "adaptivity": float(settings.adaptivity),
                "input_vertex_count": int(len(out_vertices)),
                "input_face_count": int(len(out_faces)),
                "output_vertex_count": int(len(vertices)),
                "output_face_count": int(len(faces)),
                "remeshed_depth_mm": remeshed_depth,
                "depth_normalization_scale": depth_scale,
                "depth_target_mm": p.depth_mm,
                "depth_tolerance_mm": 0.1,
            }
        except Exception as error:
            raise S74GeometryError(
                "localized OpenVDB base remesh failed; refusing to substitute an unprocessed base: "
                f"{type(error).__name__}: {error}"
            ) from error
        integrity = audit_mesh(vertices, faces)
        try:
            import meshlib.mrmeshpy as mr

            from engines.reconstruction.gingiva_presentation import to_mesh

            self_collision_count = int(
                mr.findSelfCollidingTriangles(
                    mr.MeshPart(to_mesh(vertices, faces)), touchIsIntersection=False
                ).size()
            )
            self_collision_check = "completed"
        except Exception as error:
            self_collision_count = None
            self_collision_check = f"unavailable:{type(error).__name__}"
        measured_depth = float(np.ptp(vertices @ normal))
        projection = vertices @ normal
        bottom_band_mm = min(0.1, 0.25 * vdb_stage["voxel_size_mm"])
        bottom = vertices[projection <= float(projection.min()) + bottom_band_mm]
        floor_flatness = (
            float(np.quantile(np.abs(bottom @ normal - projection.min()), 0.95))
            if len(bottom)
            else float("inf")
        )
        report = {
            "schema": "s7_4_study_base/v1",
            "builder": "PrintableStudyBaseBuilder",
            "arch": arch,
            "case_id": case_id,
            "source_sha256": source_sha256,
            "geometry_class": "ISOLATED_DESIGNED_BASE_COMPONENT",
            "geometry_engines": {
                "perimeter": "Shapely constrained alpha envelope",
                "implicit_remesh": vdb_stage,
                "topology_and_collision": "MeshLib",
            },
            "production_eligible": False,
            "parameters": asdict(p),
            "profile_model": {
                "system": "shared_normalized_arch_perimeter_profiles",
                "profile": p.profile,
                **profile,
                "shoulder_height_mm": shoulder_height,
                "manufacturer_replica_validated": False,
            },
            "vertices": vertices,
            "faces": faces,
            "face_provenance": [
                {"kind": "synthetic_base", "generation_stage": "alpha_arch_envelope_loft"}
                for _ in range(len(faces))
            ],
            "perimeter_uv": outer_ring,
            "integrity": integrity,
            "self_collision_pair_count": self_collision_count,
            "self_collision_check": self_collision_check,
            "measured_depth_mm": measured_depth,
            "depth_error_mm": measured_depth - p.depth_mm,
            "floor_flatness_p95_mm": floor_flatness,
            "minimum_wall_thickness_mm": None,
            "wall_thickness_applicability": (
                "solid base; hollow shell wall thickness not applicable"
            ),
            "perimeter_length_mm": float(envelope.exterior.length),
            "envelope_area_mm2": float(envelope.area),
            "floor_normal": normal,
            "floor_origin": origin,
            "assembly_status": "NOT_FUSED_TO_SOURCE_SCAN",
            "acceptance_state": "PREVIEW_COMPONENT_ONLY",
        }
        return report


class ArchAssemblyValidator:
    """Separate source defects from candidate component defects and proposed interfaces."""

    def validate(
        self,
        *,
        source_vertices: Any,
        source_faces: Any,
        gingiva: dict[str, Any] | None,
        base: dict[str, Any] | None,
        tooth_meshes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        source = audit_mesh(np.asarray(source_vertices), np.asarray(source_faces))
        gingiva_integrity = (
            audit_mesh(gingiva["vertices"], gingiva["faces"]) if gingiva is not None else None
        )
        base_integrity = audit_mesh(base["vertices"], base["faces"]) if base is not None else None
        base_tooth_pairs: int | None = None
        base_gingiva_pairs: int | None = None
        clearance_check = "unavailable"
        boolean_union: dict[str, Any] = {
            "engine": "MeshLib boolean(BooleanOperation.Union)",
            "status": "not_attempted",
        }
        if base is not None:
            try:
                import meshlib.mrmeshnumpy as mn
                import meshlib.mrmeshpy as mr

                from engines.reconstruction.gingiva_presentation import to_mesh

                base_mesh = to_mesh(base["vertices"], base["faces"])
                base_tooth_pairs = 0
                for tooth in tooth_meshes or []:
                    base_tooth_pairs += int(
                        mr.findCollidingTriangles(
                            mr.MeshPart(base_mesh),
                            mr.MeshPart(to_mesh(tooth["vertices"], tooth["faces"])),
                        ).size()
                    )
                base_gingiva_pairs = (
                    int(
                        mr.findCollidingTriangles(
                            mr.MeshPart(base_mesh),
                            mr.MeshPart(to_mesh(gingiva["vertices"], gingiva["faces"])),
                        ).size()
                    )
                    if gingiva is not None
                    else None
                )
                clearance_check = "completed"
                if base is not None and gingiva is not None:
                    g_topology = gingiva_integrity or {}
                    b_topology = base_integrity or {}
                    safe_inputs = all(
                        item.get("open_edge_count") == 0
                        and item.get("nonmanifold_edge_count") == 0
                        and item.get("degenerate_face_count") == 0
                        for item in (g_topology, b_topology)
                    ) and gingiva.get("geometry_gates", {}).get("self_collision_pair_count") == 0 \
                        and base.get("self_collision_pair_count") == 0
                    if not safe_inputs:
                        boolean_union = {
                            **boolean_union,
                            "status": "blocked_by_input_geometry_gates",
                            "gingiva_open_edges": g_topology.get("open_edge_count"),
                            "gingiva_nonmanifold_edges": g_topology.get("nonmanifold_edge_count"),
                            "base_open_edges": b_topology.get("open_edge_count"),
                            "base_self_collision_pairs": base.get("self_collision_pair_count"),
                        }
                    else:
                        result = mr.boolean(
                            to_mesh(base["vertices"], base["faces"]),
                            to_mesh(gingiva["vertices"], gingiva["faces"]),
                            mr.BooleanOperation.Union,
                        )
                        union_mesh = result.mesh
                        union_faces = mr.getNumFaces(union_mesh.topology)
                        boolean_union = {
                            **boolean_union,
                            "status": "completed",
                            "result_face_count": int(union_faces),
                            "result_topology": audit_mesh(
                                mn.getNumpyVerts(union_mesh),
                                mn.getNumpyFaces(union_mesh.topology),
                            ),
                        }
            except Exception as error:
                clearance_check = f"unavailable:{type(error).__name__}"
        return {
            "schema": "s7_4_arch_assembly_validation/v1",
            "inherited_source": source,
            "gingiva_component": gingiva_integrity,
            "base_component": base_integrity,
            "gingiva_to_base_interface": "SEPARATE_COMPONENT_NO_FUSION",
            "tooth_gingiva_intersections": gingiva.get("geometry_gates", {}).get(
                "tooth_collision_pair_count"
            )
            if gingiva
            else None,
            "gingiva_self_intersections": gingiva.get("geometry_gates", {}).get(
                "self_collision_pair_count"
            )
            if gingiva
            else None,
            "base_self_intersections": base.get("self_collision_pair_count") if base else None,
            "base_to_tooth_intersections": base_tooth_pairs,
            "base_to_gingiva_intersections": base_gingiva_pairs,
            "clearance_check": clearance_check,
            "geometry_engines": {
                "meshlib_intersection_validation": (
                    "completed" if clearance_check == "completed" else clearance_check
                ),
                "meshlib_boolean_union": boolean_union,
            },
            "source_to_candidate_deviation_mm": 0.0,
            "accepted": False,
            "reason": (
                "base/gingiva-to-source interfaces and prohibited intersections are not certified"
            ),
        }


class PrintableModelExporter:
    """Export a single verified design component as STL and re-import it for integrity checks."""

    def export_stl(self, vertices: Any, faces: Any) -> dict[str, Any]:
        import trimesh

        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        before = audit_mesh(v, f)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
        payload = mesh.export(file_type="stl")
        loaded = trimesh.load(BytesIO(payload), file_type="stl", force="mesh", process=False)
        loaded.merge_vertices()
        after = audit_mesh(np.asarray(loaded.vertices), np.asarray(loaded.faces))
        return {
            "format": "binary_stl",
            "bytes": payload,
            "before": before,
            "after": after,
            "watertight_preserved": before["watertight_topology"] == after["watertight_topology"],
            "face_count_preserved": len(loaded.faces) == len(f),
            "roundtrip_valid": bool(
                len(loaded.faces) == len(f)
                and before["watertight_topology"] == after["watertight_topology"]
                and np.isfinite(loaded.vertices).all()
            ),
        }
