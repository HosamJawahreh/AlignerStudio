"""Revision-bound engineering mesh export for Screen 3 crown snapshots and stages."""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from domain.case.provenance import DataProvenance
from domain.tooth_pose.rigid_pose import apply_pose
from engines.geometry.production_geometry import MeshBuffers, get_production_geometry_adapter
from engines.planning.rigid_staging import StagingRecord

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FDI_BY_ARCH = {
    "upper": frozenset((*range(11, 19), *range(21, 29))),
    "lower": frozenset((*range(31, 39), *range(41, 49))),
}


class Screen3ExportError(ValueError):
    """A requested Screen 3 export does not match its source or revision."""

    def __init__(self, code: str, **details: Any) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


@dataclass(frozen=True)
class Screen3ToothGeometry:
    tooth_ref: str
    arch: str
    accepted_fdi: int | None
    role: str
    status: str
    status_revision_id: str
    crown_binding_sha256: str
    source_scan_sha256: str
    segmentation_artifact_sha256: str
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class Screen3ExportPackage:
    archive: bytes
    manifest: Mapping[str, Any]


@dataclass(frozen=True)
class _MeshAssessment:
    ok: bool
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


class Screen3TreatmentExportEngine:
    """Build tooth and stage surface meshes without altering source snapshots."""

    def export(
        self,
        *,
        session_id: str,
        version_id: str,
        staging: StagingRecord,
        requested_stage_indexes: Sequence[int],
        teeth: Mapping[str, Screen3ToothGeometry],
        source_bindings: Mapping[str, Mapping[str, str]],
        tooth_statuses: Sequence[Mapping[str, Any]],
    ) -> Screen3ExportPackage:
        if not _SHA256.fullmatch(session_id) or not _SHA256.fullmatch(version_id):
            raise Screen3ExportError("export_revision_invalid")
        if staging.session_id != session_id or staging.version_id != version_id:
            raise Screen3ExportError("export_staging_revision_mismatch")
        if not _SHA256.fullmatch(staging.staging_id):
            raise Screen3ExportError("export_staging_id_invalid")
        if (
            len(staging.roles) != len(staging.tooth_order)
            or len(staging.tooth_order) != len(set(staging.tooth_order))
        ):
            raise Screen3ExportError("export_staging_tooth_order_invalid")
        selected = tuple(requested_stage_indexes)
        if not selected or len(selected) != len(set(selected)):
            raise Screen3ExportError("export_stage_selection_invalid")
        stage_by_index = {stage.index: stage for stage in staging.stages}
        if any(isinstance(index, bool) or index not in stage_by_index for index in selected):
            raise Screen3ExportError("export_stage_not_found")

        binding_errors = self._validate_bindings(teeth, source_bindings)
        if binding_errors:
            raise Screen3ExportError("export_source_binding_invalid", reasons=binding_errors)

        artifacts: dict[str, bytes] = {}
        stage_results: list[dict[str, Any]] = []
        tooth_results: list[dict[str, Any]] = []
        selected_stages = [stage_by_index[index] for index in selected]

        for stage in selected_stages:
            if stage.stage_id != f"{staging.staging_id}:{stage.index:04d}":
                raise Screen3ExportError("export_stage_id_mismatch", stage_index=stage.index)
            if len(stage.poses) != len(staging.tooth_order):
                raise Screen3ExportError(
                    "export_stage_pose_count_mismatch", stage_index=stage.index
                )

            stage_items: list[bytes] = []
            stage_failures: list[dict[str, Any]] = []
            for tooth_ref, role, pose in zip(
                staging.tooth_order, staging.roles, stage.poses, strict=True
            ):
                if pose.tooth_ref != tooth_ref:
                    raise Screen3ExportError(
                        "export_stage_tooth_order_mismatch",
                        stage_index=stage.index,
                        tooth_ref=tooth_ref,
                    )
                geometry = teeth.get(tooth_ref)
                if geometry is None:
                    result = self._blocked_tooth(
                        tooth_ref, None, stage.index, "source_tooth_geometry_missing"
                    )
                    tooth_results.append(result)
                    stage_failures.append(result)
                    continue
                reason = self._tooth_geometry_reason(geometry, pose.crown_binding_sha256)
                if reason is None and geometry.role != role:
                    reason = "tooth_role_staging_mismatch"
                if reason is not None:
                    result = self._blocked_tooth(
                        tooth_ref, geometry.accepted_fdi, stage.index, reason
                    )
                    tooth_results.append(result)
                    stage_failures.append(result)
                    continue

                moved = apply_pose(
                    geometry.vertices,
                    pose.pivot_mm,
                    pose.rotation_wxyz,
                    pose.translation_mm,
                )
                assessment = self._assess_mesh(moved, geometry.faces)
                common = {
                    "tooth_ref": tooth_ref,
                    "fdi_number": geometry.accepted_fdi,
                    "tooth_status": geometry.status,
                    "status_revision_id": geometry.status_revision_id,
                    "stage_index": stage.index,
                    "stage_id": stage.stage_id,
                    "session_id": session_id,
                    "revision_id": version_id,
                    "staging_id": staging.staging_id,
                    "crown_binding_sha256": geometry.crown_binding_sha256,
                    "source_scan_sha256": geometry.source_scan_sha256,
                    "segmentation_artifact_sha256": geometry.segmentation_artifact_sha256,
                    "geometry_validation": dict(assessment.metrics),
                }
                if not assessment.ok:
                    result = {
                        **common,
                        "state": "BLOCKED",
                        "reason_codes": list(assessment.reasons),
                        "path": None,
                    }
                    tooth_results.append(result)
                    stage_failures.append(result)
                    continue

                path = f"stages/{stage.index:04d}/teeth/FDI-{geometry.accepted_fdi}.stl"
                content = self._binary_stl(moved, geometry.faces, path)
                artifacts[path] = content
                stage_items.append(content)
                tooth_results.append(
                    {
                        **common,
                        "state": "EXPORTED_SURFACE",
                        "reason_codes": [],
                        "path": path,
                        "sha256": self._sha256(content),
                        "solid_claim": "NOT_CLAIMED",
                    }
                )

            for tooth_ref in staging.excluded:
                geometry = teeth.get(tooth_ref)
                tooth_results.append(
                    {
                        "tooth_ref": tooth_ref,
                        "fdi_number": geometry.accepted_fdi if geometry else None,
                        "tooth_status": geometry.status if geometry else None,
                        "stage_index": stage.index,
                        "stage_id": stage.stage_id,
                        "session_id": session_id,
                        "revision_id": version_id,
                        "staging_id": staging.staging_id,
                        "state": "NOT_STAGED",
                        "reason_codes": ["tooth_excluded_from_staging"],
                        "path": None,
                    }
                )

            stage_path = f"stages/{stage.index:04d}/stage.stl"
            if stage_failures:
                stage_results.append(
                    {
                        "stage_index": stage.index,
                        "stage_id": stage.stage_id,
                        "revision_id": version_id,
                        "state": "PARTIAL_STAGE_BLOCKED",
                        "path": None,
                        "blocked_items": stage_failures,
                    }
                )
            elif stage_items:
                merged_path = self._binary_stl_from_files(stage_items, stage_path)
                artifacts[stage_path] = merged_path
                stage_results.append(
                    {
                        "stage_index": stage.index,
                        "stage_id": stage.stage_id,
                        "revision_id": version_id,
                        "state": "EXPORTED_SURFACE",
                        "path": stage_path,
                        "sha256": self._sha256(merged_path),
                        "tooth_count": len(stage_items),
                        "not_staged_tooth_refs": list(staging.excluded),
                        "solid_claim": "NOT_CLAIMED",
                    }
                )
            else:
                stage_results.append(
                    {
                        "stage_index": stage.index,
                        "stage_id": stage.stage_id,
                        "revision_id": version_id,
                        "state": "BLOCKED",
                        "path": None,
                        "blocked_items": [{"reason_code": "stage_has_no_exportable_teeth"}],
                    }
                )

        inventory = [
            {
                "fdi_number": item.get("fdi_number"),
                "status": item.get("status"),
                "provenance": item.get("provenance"),
                "geometry_present": item.get("geometry_present"),
                "revision_id": item.get("revision_id"),
                "state": (
                    "NOT_EXPORTED_NO_GEOMETRY"
                    if item.get("status") == "MISSING" or item.get("geometry_present") is False
                    else "STATUS_RECORDED"
                ),
                "reason_code": (
                    "doctor_confirmed_missing_has_no_geometry"
                    if item.get("status") == "MISSING" or item.get("geometry_present") is False
                    else None
                ),
            }
            for item in sorted(tooth_statuses, key=lambda value: value.get("fdi_number", 0))
        ]
        blocked_count = sum(item["state"] == "BLOCKED" for item in tooth_results)
        blocked_count += sum(
            item["state"] != "EXPORTED_SURFACE" for item in stage_results
        )
        manifest: dict[str, Any] = {
            "schema": "screen3-treatment-export/1",
            "package_kind": "revision_bound_engineering_mesh_surfaces",
            "provenance": DataProvenance.EXPERIMENTAL.value,
            "session_id": session_id,
            "revision_id": version_id,
            "staging_id": staging.staging_id,
            "requested_stage_indexes": list(selected),
            "source_bindings": {
                arch: dict(binding) for arch, binding in sorted(source_bindings.items())
            },
            "tooth_inventory": inventory,
            "tooth_exports": tooth_results,
            "stage_exports": stage_results,
            "export_state": "PARTIAL" if blocked_count else "COMPLETE",
            "blocked_item_count": blocked_count,
            "clinical_acceptance": False,
            "clinical_validation": "NOT_ESTABLISHED",
            "print_readiness": "NOT_ASSESSED",
            "files": [
                {"path": path, "sha256": self._sha256(content)}
                for path, content in sorted(artifacts.items())
            ],
            "manifest_hash_scope": "Canonical manifest content excluding manifest_sha256.",
        }
        manifest["manifest_sha256"] = self._sha256(self._json(manifest))
        artifacts["manifest.json"] = self._json(manifest)
        archive = self._zip(artifacts)
        return Screen3ExportPackage(archive=archive, manifest=manifest)

    @staticmethod
    def _validate_bindings(
        teeth: Mapping[str, Screen3ToothGeometry],
        source_bindings: Mapping[str, Mapping[str, str]],
    ) -> list[str]:
        errors: list[str] = []
        seen_fdi: set[int] = set()
        for arch, binding in source_bindings.items():
            if arch not in _FDI_BY_ARCH:
                errors.append(f"unsupported_arch:{arch}")
            for key in ("source_scan_sha256", "segmentation_artifact_sha256"):
                value = binding.get(key)
                if not isinstance(value, str) or not _SHA256.fullmatch(value):
                    errors.append(f"invalid_{key}:{arch}")
        for tooth_ref, geometry in teeth.items():
            if geometry.accepted_fdi is not None:
                if geometry.accepted_fdi in seen_fdi:
                    errors.append(f"duplicate_accepted_fdi:{geometry.accepted_fdi}")
                seen_fdi.add(geometry.accepted_fdi)
            binding = source_bindings.get(geometry.arch)
            if binding is None:
                errors.append(f"source_binding_missing:{tooth_ref}")
                continue
            if geometry.tooth_ref != tooth_ref:
                errors.append(f"tooth_ref_mismatch:{tooth_ref}")
            if geometry.source_scan_sha256 != binding.get("source_scan_sha256"):
                errors.append(f"source_scan_mismatch:{tooth_ref}")
            if geometry.segmentation_artifact_sha256 != binding.get(
                "segmentation_artifact_sha256"
            ):
                errors.append(f"segmentation_artifact_mismatch:{tooth_ref}")
        return errors

    @staticmethod
    def _tooth_geometry_reason(
        geometry: Screen3ToothGeometry, pose_crown_hash: str
    ) -> str | None:
        if geometry.accepted_fdi not in _FDI_BY_ARCH.get(geometry.arch, frozenset()):
            return "accepted_fdi_identity_unavailable_or_inconsistent"
        if geometry.role == "EXCLUDED":
            return "tooth_excluded_from_staging"
        if geometry.role not in {"ACTIVE", "PASSIVE", "LOCKED"}:
            return "tooth_role_unavailable_or_inconsistent"
        if geometry.status == "MISSING":
            return "missing_tooth_geometry_inconsistent"
        if geometry.status not in {"EXISTING", "PLANNED_EXTRACTION"}:
            return "tooth_status_unavailable_or_inconsistent"
        if not _SHA256.fullmatch(geometry.status_revision_id):
            return "tooth_status_revision_invalid"
        if geometry.crown_binding_sha256 != pose_crown_hash:
            return "crown_snapshot_pose_binding_mismatch"
        if not _SHA256.fullmatch(geometry.crown_binding_sha256):
            return "crown_snapshot_hash_invalid"
        return None

    @staticmethod
    def _blocked_tooth(
        tooth_ref: str, fdi_number: int | None, stage_index: int, reason: str
    ) -> dict[str, Any]:
        return {
            "tooth_ref": tooth_ref,
            "fdi_number": fdi_number,
            "stage_index": stage_index,
            "state": "BLOCKED",
            "reason_codes": [reason],
            "path": None,
        }

    @staticmethod
    def _assess_mesh(vertices: np.ndarray, faces: np.ndarray) -> _MeshAssessment:
        reasons: list[str] = []
        points = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(faces, dtype=np.int64)
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points):
            reasons.append("vertices_shape_or_empty")
        elif not np.isfinite(points).all():
            reasons.append("vertices_non_finite")
        if triangles.ndim != 2 or triangles.shape[1:] != (3,) or not len(triangles):
            reasons.append("faces_shape_or_empty")
        elif len(points) and (triangles.min() < 0 or triangles.max() >= len(points)):
            reasons.append("face_index_out_of_range")
        if reasons:
            return _MeshAssessment(False, tuple(reasons), {"tested": False})

        stl_points = points.astype(np.float32)
        if not np.isfinite(stl_points).all():
            reasons.append("coordinates_not_representable_in_stl_float32")
        sorted_faces = np.sort(triangles, axis=1)
        duplicate_faces = len(sorted_faces) - len(np.unique(sorted_faces, axis=0))
        triangle_points = points[triangles]
        areas = np.linalg.norm(
            np.cross(
                triangle_points[:, 1] - triangle_points[:, 0],
                triangle_points[:, 2] - triangle_points[:, 0],
            ),
            axis=1,
        ) * 0.5
        degenerate_faces = int(np.count_nonzero(areas == 0.0))
        if duplicate_faces:
            reasons.append("duplicate_faces")
        if degenerate_faces:
            reasons.append("zero_area_faces")
        topology = get_production_geometry_adapter().inspect_topology(
            MeshBuffers(
                vertices=tuple(tuple(map(float, point)) for point in points),
                faces=tuple(tuple(map(int, face)) for face in triangles),
            )
        )
        topology_metrics = topology.metrics
        if not topology.success or not {
            "watertight",
            "winding_consistent",
            "is_volume",
            "boundary_edge_count",
            "nonmanifold_edge_count",
            "connected_component_count",
        } <= topology_metrics.keys():
            reasons.append("mesh_topology_check_unavailable")
        watertight = bool(topology_metrics.get("watertight", False))
        winding_consistent = bool(topology_metrics.get("winding_consistent", False))
        is_volume = bool(topology_metrics.get("is_volume", False))
        boundary_edges = int(topology_metrics.get("boundary_edge_count", 0))
        nonmanifold_edges = int(topology_metrics.get("nonmanifold_edge_count", 0))
        components = int(topology_metrics.get("connected_component_count", 0))
        if boundary_edges:
            reasons.append("open_edges_or_holes")
        if nonmanifold_edges:
            reasons.append("nonmanifold_edges")
        if not winding_consistent:
            reasons.append("inconsistent_face_winding")
        return _MeshAssessment(
            not reasons,
            tuple(reasons),
            {
                "tested": True,
                "vertex_count": int(len(points)),
                "face_count": int(len(triangles)),
                "duplicate_face_count": int(duplicate_faces),
                "zero_area_face_count": degenerate_faces,
                "topology_backend": topology.backend,
                "topology_backend_version": topology.backend_version,
                "boundary_edge_count": boundary_edges,
                "nonmanifold_edge_count": nonmanifold_edges,
                "connected_component_count": int(components),
                "watertight_tested": True,
                "watertight": watertight,
                "winding_consistency_tested": True,
                "winding_consistent": winding_consistent,
                "volume_tested": True,
                "is_volume": is_volume,
                "self_intersection_tested": False,
                "solid_claim": "NOT_CLAIMED",
            },
        )

    @staticmethod
    def _binary_stl(vertices: np.ndarray, faces: np.ndarray, label: str) -> bytes:
        triangles = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
        if len(triangles) > 0xFFFFFFFF:
            raise Screen3ExportError("export_triangle_count_overflow")
        header = label.encode("ascii", errors="replace")[:80].ljust(80, b" ")
        output = bytearray(84 + 50 * len(triangles))
        output[:80] = header
        struct.pack_into("<I", output, 80, len(triangles))
        offset = 84
        for triangle in triangles:
            a, b, c = triangle
            normal = np.cross(b - a, c - a)
            length = float(np.linalg.norm(normal))
            if length:
                normal /= length
            values = np.asarray((*normal, *a, *b, *c), dtype=np.float32)
            if not np.isfinite(values).all():
                raise Screen3ExportError("export_coordinates_not_representable_in_stl")
            struct.pack_into("<12fH", output, offset, *map(float, values), 0)
            offset += 50
        return bytes(output)

    @classmethod
    def _binary_stl_from_files(cls, files: Sequence[bytes], label: str) -> bytes:
        triangles: list[tuple[tuple[float, float, float], ...]] = []
        for content in files:
            if len(content) < 84:
                raise Screen3ExportError("export_internal_stl_invalid")
            count = struct.unpack_from("<I", content, 80)[0]
            if len(content) != 84 + 50 * count:
                raise Screen3ExportError("export_internal_stl_invalid")
            for index in range(count):
                values = struct.unpack_from("<12f", content, 84 + 50 * index)
                triangles.append((values[3:6], values[6:9], values[9:12]))
        vertices = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
        faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
        return cls._binary_stl(vertices, faces, label)

    @staticmethod
    def _sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def _json(value: Any) -> bytes:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("utf-8")

    @classmethod
    def _zip(cls, artifacts: Mapping[str, bytes]) -> bytes:
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path, content in sorted(artifacts.items()):
                info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, content)
        return output.getvalue()
