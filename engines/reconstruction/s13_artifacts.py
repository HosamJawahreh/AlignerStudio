"""Persistence and library-evaluation metadata for S13 reconstruction runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import resource
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from domain.case.provenance import DataProvenance
from engines.reconstruction.s13_models import (
    METHOD,
    METHOD_VERSION,
    OUTPUT_ROOT,
    REGION_CODES,
    S13ArchResult,
    S13Mesh,
    S13ReconstructionError,
)
from engines.reconstruction.s13_surface import extract_mesh


def mesh_binary(mesh: S13Mesh) -> bytes:
    if len(mesh.vertices) > np.iinfo(np.uint32).max or len(mesh.faces) > np.iinfo(np.uint32).max:
        raise S13ReconstructionError("mesh is too large for Screen 3's indexed mesh format")
    vertices = np.ascontiguousarray(mesh.vertices, dtype="<f4")
    faces = np.ascontiguousarray(mesh.faces, dtype="<u4")
    return (
        np.asarray([len(vertices), len(faces)], dtype="<u4").tobytes()
        + vertices.tobytes()
        + faces.tobytes()
    )


def _atomic_bytes(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    _atomic_bytes(path, content)


def library_evaluation() -> dict[str, Any]:
    installed = {
        distribution.metadata["Name"].lower(): distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    }

    def candidate(
        name: str,
        packages: tuple[str, ...],
        method: str,
        *,
        representative_region_tested: bool = False,
    ) -> dict[str, Any]:
        versions = {package: installed[package] for package in packages if package in installed}
        return {
            "candidate": name,
            "method": method,
            "installed_versions": versions,
            "available": bool(versions),
            "representative_region_tested": representative_region_tested,
            "selection": (
                "Not integrated: absent from the current offline Python environment."
                if not versions
                else (
                    "Existing S12 real-scan output is recorded as a baseline; it is not "
                    "an apples-to-apples benchmark and is not selected for S13."
                    if representative_region_tested
                    else (
                        "Not selected for S13; candidate requires an independent "
                        "real-scan benchmark."
                    )
                )
            ),
            "license_review": (
                "No new dependency integrated; verify upstream license before adoption."
            ),
        }

    return {
        "selected_stack": {
            "numpy": installed.get("numpy"),
            "scipy": installed.get("scipy"),
            "trimesh": installed.get("trimesh"),
            "use": "exact coordinate indexing, source-face partitioning, mesh metrics",
            "cpu_fallback": True,
            "offline": True,
        },
        "candidates": [
            candidate(
                "Open CASCADE",
                ("pythonocc-core", "ocp"),
                "constrained B-spline/NURBS patch fitting",
            ),
            candidate("CGAL", ("cgal", "python-cgal"), "robust reconstruction and intersections"),
            candidate("PCL", ("pclpy", "python-pcl"), "moving least squares/local reconstruction"),
            candidate("Open3D", ("open3d",), "controlled point-cloud reconstruction baseline"),
            candidate(
                "MeshLib",
                ("meshlib",),
                "mesh processing / scalar-field reconstruction",
                representative_region_tested=True,
            ),
        ],
        "comparison_caveat": (
            "Only the existing S12 MeshLib output is available as a stored measured-scan "
            "baseline. It is not an apples-to-apples library benchmark: S13 preserves source "
            "triangles and does not infer a continuous surface. Missing candidates were not "
            "installed or assigned synthetic performance results."
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_mesh_npz(path: Path, mesh: S13Mesh) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                vertices=np.asarray(mesh.vertices, dtype="<f8"),
                faces=np.asarray(mesh.faces, dtype="<i8"),
                source_face_ids=np.asarray(mesh.source_face_ids, dtype="<i8"),
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _part_from_arch(result: S13ArchResult, mask: np.ndarray) -> S13Mesh:
    face_ids = np.flatnonzero(mask)
    return extract_mesh(
        result.vertices,
        result.faces[face_ids],
        result.source_face_ids[face_ids],
    )


def persist_s13_reconstruction(
    *,
    case_id: str,
    arches: dict[str, S13ArchResult],
    source_hashes: dict[str, str],
    segmentation_hashes: dict[str, str],
    identity_hashes: dict[str, str | None],
    output_root: Path = OUTPUT_ROOT,
    runtime_ms: float,
    peak_memory_mb: float,
    arch_runtime_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Persist an immutable, hash-bound S13 run and atomically promote its pointer."""
    if not arches or set(arches) - {"upper", "lower"}:
        raise S13ReconstructionError("S13 persistence requires upper and/or lower arches")
    if set(arches) != set(source_hashes) or set(arches) != set(segmentation_hashes):
        raise S13ReconstructionError("each output arch must bind to source and TGNet hashes")
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "case_id": case_id,
                "method": METHOD,
                "method_version": METHOD_VERSION,
                "source_hashes": source_hashes,
                "segmentation_hashes": segmentation_hashes,
                "identity_hashes": identity_hashes,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    run_id = fingerprint[:24]
    case_root = Path(output_root) / case_id
    run_root = case_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    arch_artifacts: dict[str, Any] = {}

    for arch, result in sorted(arches.items()):
        masks = {
            "tooth": result.face_regions == REGION_CODES["tooth"],
            "gingiva": np.isin(
                result.face_regions,
                (REGION_CODES["gingiva"], REGION_CODES["inferred_gingiva"]),
            ),
            "gingiva_measured": result.face_regions == REGION_CODES["gingiva"],
            "gingiva_inferred": result.face_regions == REGION_CODES["inferred_gingiva"],
            "gingiva_screen3_primary": np.isin(
                result.source_face_ids,
                result.gingiva_primary.source_face_ids,
            ),
            "gingiva_detached": np.isin(
                result.source_face_ids,
                result.gingiva_detached.source_face_ids,
            ),
            "uncertain": result.face_regions == REGION_CODES["uncertain"],
        }
        full = S13Mesh(result.vertices, result.faces, result.source_face_ids)
        teeth_mesh = _part_from_arch(result, masks["tooth"])
        gingiva_primary = result.gingiva_primary
        gingiva_all = result.gingiva
        uncertain_mesh = result.uncertain
        file_map = {
            "scan": f"{arch}.scan.npz",
            "teeth": f"{arch}.teeth.npz",
            "gingiva": f"{arch}.gingiva.npz",
            "gingiva_primary": f"{arch}.gingiva.primary.npz",
            "gingiva_detached": f"{arch}.gingiva.detached.npz",
            "gingiva_measured": f"{arch}.gingiva.measured.npz",
            "gingiva_inferred": f"{arch}.gingiva.inferred.npz",
            "uncertain": f"{arch}.uncertain.npz",
            "scan_mesh": f"{arch}.scan.mesh.bin",
            "teeth_mesh": f"{arch}.teeth.mesh.bin",
            "gingiva_mesh": f"{arch}.gingiva.mesh.bin",
            "gingiva_all_mesh": f"{arch}.gingiva.all.mesh.bin",
            "gingiva_inferred_mesh": f"{arch}.gingiva.inferred.mesh.bin",
            "uncertain_mesh": f"{arch}.uncertain.mesh.bin",
            "masks": f"{arch}.region_masks.npz",
            "anatomy": f"{arch}.surface_descriptors.npz",
            "report": f"{arch}.report.json",
        }
        _save_mesh_npz(run_root / file_map["scan"], full)
        _save_mesh_npz(run_root / file_map["teeth"], teeth_mesh)
        _save_mesh_npz(run_root / file_map["gingiva"], gingiva_all)
        _save_mesh_npz(run_root / file_map["gingiva_primary"], gingiva_primary)
        _save_mesh_npz(run_root / file_map["gingiva_detached"], result.gingiva_detached)
        _save_mesh_npz(run_root / file_map["gingiva_measured"], result.gingiva_measured)
        _save_mesh_npz(run_root / file_map["gingiva_inferred"], result.gingiva_inferred)
        _save_mesh_npz(run_root / file_map["uncertain"], uncertain_mesh)
        _atomic_bytes(run_root / file_map["scan_mesh"], mesh_binary(full))
        _atomic_bytes(run_root / file_map["teeth_mesh"], mesh_binary(teeth_mesh))
        _atomic_bytes(run_root / file_map["gingiva_mesh"], mesh_binary(gingiva_primary))
        _atomic_bytes(run_root / file_map["gingiva_all_mesh"], mesh_binary(gingiva_all))
        _atomic_bytes(
            run_root / file_map["gingiva_inferred_mesh"],
            mesh_binary(result.gingiva_inferred),
        )
        _atomic_bytes(run_root / file_map["uncertain_mesh"], mesh_binary(uncertain_mesh))

        mask_path = run_root / file_map["masks"]
        mask_temp = mask_path.with_name(f".{mask_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with mask_temp.open("wb") as stream:
                np.savez(
                    stream,
                    source_face_ids=result.source_face_ids,
                    tooth_measured=masks["tooth"],
                    gingiva_measured=masks["gingiva_measured"],
                    gingiva_inferred=masks["gingiva_inferred"],
                    gingiva_screen3_primary=masks["gingiva_screen3_primary"],
                    gingiva_detached=masks["gingiva_detached"],
                    uncertain_source=masks["uncertain"],
                    inferred=masks["gingiva_inferred"],
                )
            os.replace(mask_temp, mask_path)
        finally:
            mask_temp.unlink(missing_ok=True)

        anatomy_path = run_root / file_map["anatomy"]
        anatomy_temp = anatomy_path.with_name(
            f".{anatomy_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with anatomy_temp.open("wb") as stream:
                np.savez(
                    stream,
                    source_face_ids=result.source_face_ids,
                    face_normals=result.source_face_normals,
                    vertex_normals=result.source_vertex_normals,
                    vertex_curvature_proxy=result.source_curvature_proxy,
                    cervical_boundary_edges=result.cervical_boundary_edges,
                    cervical_boundary_points=result.vertices[
                        np.unique(result.cervical_boundary_edges)
                    ],
                )
            os.replace(anatomy_temp, anatomy_path)
        finally:
            anatomy_temp.unlink(missing_ok=True)

        tooth_artifacts: list[dict[str, Any]] = []
        for tooth in result.teeth:
            name = f"{arch}.tooth.instance_{tooth.instance_id}.npz"
            _save_mesh_npz(run_root / name, tooth.mesh)
            tooth_artifacts.append(
                {
                    "instance_id": tooth.instance_id,
                    "tooth_ref": tooth.tooth_ref,
                    "fdi_label": tooth.fdi_label,
                    "fdi_candidate": tooth.fdi_candidate,
                    "identity_state": tooth.identity_state,
                    "path": name,
                    "sha256": _sha256_file(run_root / name),
                }
            )

        artifact_hashes = {
            key: _sha256_file(run_root / file_map[key])
            for key in (
                "scan",
                "teeth",
                "gingiva",
                "gingiva_primary",
                "gingiva_detached",
                "gingiva_inferred",
                "uncertain",
                "scan_mesh",
                "teeth_mesh",
                "gingiva_mesh",
                "gingiva_all_mesh",
                "gingiva_inferred_mesh",
                "uncertain_mesh",
                "masks",
                "anatomy",
            )
        }
        report = {
            **result.report,
            "case_id": case_id,
            "run_id": run_id,
            "source_sha256": source_hashes[arch],
            "segmentation_sha256": segmentation_hashes[arch],
            "identity_sha256": identity_hashes.get(arch),
            "artifacts": {
                **{
                    key: {"path": value, "sha256": artifact_hashes[key]}
                    for key, value in file_map.items()
                    if key in artifact_hashes
                },
                "masks": {
                    "path": file_map["masks"],
                    "sha256": artifact_hashes["masks"],
                    "measured_face_masks": ["tooth_measured", "gingiva_measured"],
                    "inferred_assignment_face_count": int(
                        np.count_nonzero(masks["gingiva_inferred"])
                    ),
                    "inferred_geometry_triangle_count": 0,
                },
                "teeth": tooth_artifacts,
            },
            "runtime_ms": float((arch_runtime_ms or {}).get(arch, runtime_ms)),
            "peak_memory_mb": float(peak_memory_mb),
            "peak_memory_scope": "combined_upper_lower_process",
        }
        _atomic_json(run_root / file_map["report"], report)
        arch_artifacts[arch] = {
            "source_sha256": source_hashes[arch],
            "segmentation_sha256": segmentation_hashes[arch],
            "identity_sha256": identity_hashes.get(arch),
            "report_path": file_map["report"],
            "report_sha256": _sha256_file(run_root / file_map["report"]),
            "gingiva_mesh_path": file_map["gingiva_mesh"],
            "gingiva_mesh_sha256": artifact_hashes["gingiva_mesh"],
            "gingiva_inferred_mesh_path": file_map["gingiva_inferred_mesh"],
            "gingiva_inferred_mesh_sha256": artifact_hashes["gingiva_inferred_mesh"],
            "scan_path": file_map["scan"],
            "scan_sha256": artifact_hashes["scan"],
            "teeth_path": file_map["teeth"],
            "teeth_sha256": artifact_hashes["teeth"],
            "uncertain_path": file_map["uncertain"],
            "uncertain_sha256": artifact_hashes["uncertain"],
            "region_masks_path": file_map["masks"],
            "region_masks_sha256": artifact_hashes["masks"],
            "surface_descriptors_path": file_map["anatomy"],
            "surface_descriptors_sha256": artifact_hashes["anatomy"],
            "tooth_artifacts": tooth_artifacts,
            "report": report,
        }

    combined_artifacts: dict[str, Any] | None = None
    if set(arches) == {"upper", "lower"}:
        upper = arches["upper"]
        lower = arches["lower"]
        combined_vertices = np.vstack((upper.vertices, lower.vertices))
        combined_faces = np.vstack(
            (upper.faces, lower.faces + len(upper.vertices))
        ).astype(np.int64, copy=False)
        combined_mesh = S13Mesh(
            vertices=combined_vertices,
            faces=combined_faces,
            source_face_ids=np.r_[upper.source_face_ids, lower.source_face_ids],
        )
        combined_npz_path = run_root / "combined.scan.npz"
        combined_temp = combined_npz_path.with_name(
            f".{combined_npz_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with combined_temp.open("wb") as stream:
                np.savez(
                    stream,
                    vertices=np.asarray(combined_vertices, dtype="<f8"),
                    faces=np.asarray(combined_faces, dtype="<i8"),
                    face_arch=np.r_[
                        np.zeros(len(upper.faces), dtype=np.int8),
                        np.ones(len(lower.faces), dtype=np.int8),
                    ],
                    face_regions=np.r_[upper.face_regions, lower.face_regions],
                    source_face_ids=np.r_[
                        upper.source_face_ids,
                        lower.source_face_ids,
                    ],
                    arch_codes=np.asarray(["upper", "lower"]),
                )
            os.replace(combined_temp, combined_npz_path)
        finally:
            combined_temp.unlink(missing_ok=True)
        combined_mesh_path = run_root / "combined.scan.mesh.bin"
        _atomic_bytes(combined_mesh_path, mesh_binary(combined_mesh))
        combined_artifacts = {
            "scan_path": combined_npz_path.name,
            "scan_sha256": _sha256_file(combined_npz_path),
            "mesh_path": combined_mesh_path.name,
            "mesh_sha256": _sha256_file(combined_mesh_path),
            "vertex_count": int(len(combined_vertices)),
            "triangle_count": int(len(combined_faces)),
            "upper_lower_shared_source_coordinate_frame": True,
            "coordinate_transform_applied": False,
        }

    metadata = {
        "schema": "s13_persisted_reconstruction/v1",
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "case_id": case_id,
        "run_id": run_id,
        "run_fingerprint_sha256": fingerprint,
        "provenance": DataProvenance.EXPERIMENTAL.value,
        "fixture": False,
        "notes": (
            "Patient-specific source-constrained reconstruction. Any inferred gingival "
            "region assignment uses measured source triangles and is separately masked; "
            "no inferred coordinates are generated."
        ),
        "manufacturing_ready": False,
        "clinical_validation": "not_performed",
        "runtime_ms": float(runtime_ms),
        "peak_memory_mb": float(peak_memory_mb),
        "peak_memory_scope": "combined_upper_lower_process",
        "library_evaluation": library_evaluation(),
        "arches": arch_artifacts,
        "combined_upper_lower_model": combined_artifacts,
        "relationship_preservation": {
            "upper_lower_shared_source_coordinate_frame": set(arches) == {"upper", "lower"},
            "coordinate_transform_applied": False,
            "relative_arch_pose_changed": False,
        },
    }
    _atomic_json(run_root / "metadata.json", metadata)
    _atomic_json(
        case_root / "latest.json",
        {
            "schema": metadata["schema"],
            "method": METHOD,
            "method_version": METHOD_VERSION,
            "case_id": case_id,
            "run_id": run_id,
            "metadata_sha256": _sha256_file(run_root / "metadata.json"),
            "arches": {
                arch: {
                    "source_sha256": item["source_sha256"],
                    "report_sha256": item["report_sha256"],
                    "gingiva_mesh_sha256": item["gingiva_mesh_sha256"],
                }
                for arch, item in arch_artifacts.items()
            },
        },
    )
    return metadata


def peak_memory_mb() -> float:
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / (1024.0 if os.name == "posix" else 1.0)
