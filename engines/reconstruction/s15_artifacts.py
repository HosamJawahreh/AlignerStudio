"""Immutable S15 run persistence and integrity metadata."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from domain.case.provenance import DataProvenance
from domain.resource_paths import resource_path
from engines.reconstruction.s15_anatomical_surfaces import (
    METHOD,
    METHOD_VERSION,
    S15Arch,
    S15Surface,
)

OUTPUT_ROOT = resource_path("data", "s15_reconstruction")


class S15ArtifactError(ValueError):
    """Raised when an S15 run cannot be written or verified."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh_binary(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise S15ArtifactError("mesh vertices must have shape (n, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise S15ArtifactError("mesh faces must have shape (m, 3)")
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(points)):
        raise S15ArtifactError("mesh contains an out-of-range face index")
    if len(points) > np.iinfo(np.uint32).max or len(triangles) > np.iinfo(np.uint32).max:
        raise S15ArtifactError("mesh exceeds the Screen 3 binary format limits")
    positions = np.ascontiguousarray(points, dtype="<f4")
    indices = np.ascontiguousarray(triangles, dtype="<u4")
    return (
        np.asarray([len(positions), len(indices)], dtype="<u4").tobytes()
        + positions.tobytes()
        + indices.tobytes()
    )


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_bytes(
        path,
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"),
    )


def _save_npz(
    path: Path,
    surface: S15Surface,
) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                vertices=np.asarray(surface.vertices, dtype="<f8"),
                faces=np.asarray(surface.faces, dtype="<i8"),
                source_face_ids=np.asarray(surface.source_face_ids, dtype="<i8"),
                inferred_tissue_attribution=np.asarray(
                    surface.inferred_tissue_attribution,
                    dtype=bool,
                ),
                cervical_boundary_edges=np.asarray(
                    surface.cervical_boundary_edges,
                    dtype="<i8",
                ),
                patch_coefficients=np.asarray(surface.patch_coefficients, dtype="<f8"),
                patch_tangent=np.asarray(surface.patch_tangent, dtype="<f8"),
                patch_bitangent=np.asarray(surface.patch_bitangent, dtype="<f8"),
                patch_scales=np.asarray(surface.patch_scales, dtype="<f8"),
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _combine(
    surfaces: list[tuple[S15Surface, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    source_ids: list[np.ndarray] = []
    regions: list[np.ndarray] = []
    inferred: list[np.ndarray] = []
    offset = 0
    for surface, region in surfaces:
        vertices.append(surface.vertices)
        faces.append(surface.faces + offset)
        source_ids.append(surface.source_face_ids)
        regions.append(np.full(len(surface.faces), region, dtype=np.int8))
        inferred.append(surface.inferred_tissue_attribution)
        offset += len(surface.vertices)
    return (
        np.vstack(vertices),
        np.vstack(faces),
        np.concatenate(source_ids),
        np.concatenate(regions),
        np.concatenate(inferred),
    )


def _write_mesh_artifacts(
    run_root: Path,
    stem: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_face_ids: np.ndarray,
    region_codes: np.ndarray,
    inferred_attribution: np.ndarray,
) -> dict[str, dict[str, str]]:
    npz_path = run_root / f"{stem}.npz"
    bin_path = run_root / f"{stem}.mesh.bin"
    temporary = npz_path.with_name(f".{npz_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                vertices=np.asarray(vertices, dtype="<f8"),
                faces=np.asarray(faces, dtype="<i8"),
                source_face_ids=np.asarray(source_face_ids, dtype="<i8"),
                region_codes=np.asarray(region_codes, dtype=np.int8),
                inferred_tissue_attribution=np.asarray(inferred_attribution, dtype=bool),
            )
        os.replace(temporary, npz_path)
    finally:
        temporary.unlink(missing_ok=True)
    _atomic_bytes(bin_path, mesh_binary(vertices, faces))
    return {
        "mesh": {"path": npz_path.name, "sha256": sha256_file(npz_path)},
        "screen3_binary": {"path": bin_path.name, "sha256": sha256_file(bin_path)},
    }


def _package_evidence() -> dict[str, Any]:
    versions = {
        dist.metadata["Name"].lower(): dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    return {
        "selected": {
            "numpy": {"version": versions.get("numpy"), "license": "BSD-family"},
            "scipy": {"version": versions.get("scipy"), "license": "BSD-3-Clause"},
            "trimesh": {"version": versions.get("trimesh"), "license": "MIT"},
            "purpose": "local cubic patch fitting, adaptive edge tessellation, metrics",
            "offline": True,
            "cpu_fallback": True,
        },
        "alternatives": {
            "OpenCASCADE": "not installed; no benchmark or suitability claim",
            "PCL": "not installed; no benchmark or suitability claim",
            "Open3D": "not installed; no benchmark or suitability claim",
            "CGAL": "not installed; no benchmark or suitability claim",
            "libigl": (
                f"installed {versions.get('libigl')}; no S15 integration pending license "
                "verification and a comparable patient-region benchmark"
            ),
            "PyMeshLab": (
                f"installed {versions.get('pymeshlab')}; GPL-3.0 excludes it from integration"
            ),
            "MeshLib": (
                f"installed {versions.get('meshlib')}; package license remains uncleared"
            ),
        },
        "benchmark_scope": (
            "S15 local cubic patch held-out residuals and runtime are measured on the real "
            "patient surfaces. Unavailable or uncleared candidates are explicitly not evaluated."
        ),
    }


def persist_s15_run(
    *,
    case_id: str,
    arches: dict[str, S15Arch],
    source_hashes: dict[str, str],
    s13_binding: dict[str, Any],
    runtime_ms: float,
    peak_memory_mb: float,
    output_root: Path = OUTPUT_ROOT,
) -> tuple[Path, dict[str, Any]]:
    if set(arches) != {"upper", "lower"} or set(source_hashes) != set(arches):
        raise S15ArtifactError("S15 persistence requires both source-bound arches")
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "case_id": case_id,
                "method": METHOD,
                "method_version": METHOD_VERSION,
                "source_hashes": source_hashes,
                "s13_run_id": s13_binding["s13_run_id"],
                "s13_metadata_sha256": s13_binding["s13_metadata_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + "-"
        + fingerprint[:10]
    )
    run_root = Path(output_root) / case_id / "runs" / run_id
    run_root.parent.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(exist_ok=False)
    arch_records: dict[str, Any] = {}

    for arch, result in sorted(arches.items()):
        tooth_surfaces = [(tooth.surface, 2) for tooth in result.teeth]
        gum_surfaces = [(result.gingiva, 1)]
        tooth_data = _combine(tooth_surfaces)
        gum_data = _combine(gum_surfaces)
        scan_data = _combine(tooth_surfaces + gum_surfaces)
        scan_artifacts = _write_mesh_artifacts(
            run_root,
            f"{arch}.scan",
            *scan_data[:2],
            source_face_ids=scan_data[2],
            region_codes=scan_data[3],
            inferred_attribution=scan_data[4],
        )
        tooth_artifacts = _write_mesh_artifacts(
            run_root,
            f"{arch}.teeth",
            *tooth_data[:2],
            source_face_ids=tooth_data[2],
            region_codes=tooth_data[3],
            inferred_attribution=tooth_data[4],
        )
        gum_artifacts = _write_mesh_artifacts(
            run_root,
            f"{arch}.gingiva",
            *gum_data[:2],
            source_face_ids=gum_data[2],
            region_codes=gum_data[3],
            inferred_attribution=gum_data[4],
        )
        primary_artifacts = _write_mesh_artifacts(
            run_root,
            f"{arch}.gingiva.primary",
            result.gingiva.vertices,
            result.gingiva.faces,
            source_face_ids=result.gingiva.source_face_ids,
            region_codes=np.ones(len(result.gingiva.faces), dtype=np.int8),
            inferred_attribution=result.gingiva.inferred_tissue_attribution,
        )
        _save_npz(
            run_root / f"{arch}.gingiva.patch-representation.npz",
            result.gingiva,
        )
        cervical_segments: list[np.ndarray] = []
        cervical_instances: list[np.ndarray] = []
        for tooth in result.teeth:
            edges = tooth.surface.cervical_boundary_edges
            if len(edges):
                cervical_segments.append(tooth.surface.vertices[edges])
                cervical_instances.append(np.full(len(edges), tooth.instance_id, dtype=np.int64))
        boundary_path = run_root / f"{arch}.cervical-boundaries.npz"
        temporary = boundary_path.with_name(f".{boundary_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    edge_coordinates=(
                        np.concatenate(cervical_segments, axis=0)
                        if cervical_segments
                        else np.empty((0, 2, 3), dtype=np.float64)
                    ),
                    tooth_instance_ids=(
                        np.concatenate(cervical_instances)
                        if cervical_instances
                        else np.empty(0, dtype=np.int64)
                    ),
                )
            os.replace(temporary, boundary_path)
        finally:
            temporary.unlink(missing_ok=True)

        per_tooth: list[dict[str, Any]] = []
        for tooth in result.teeth:
            stem = f"{arch}.tooth.instance_{tooth.instance_id}"
            _save_npz(run_root / f"{stem}.npz", tooth.surface)
            _atomic_bytes(
                run_root / f"{stem}.mesh.bin",
                mesh_binary(tooth.surface.vertices, tooth.surface.faces),
            )
            per_tooth.append(
                {
                    "instance_id": tooth.instance_id,
                    "tooth_ref": tooth.tooth_ref,
                    "fdi_label": tooth.fdi_label,
                    "fdi_candidate": tooth.fdi_candidate,
                    "identity_state": tooth.identity_state,
                    "surface_path": f"{stem}.npz",
                    "surface_sha256": sha256_file(run_root / f"{stem}.npz"),
                    "mesh_path": f"{stem}.mesh.bin",
                    "mesh_sha256": sha256_file(run_root / f"{stem}.mesh.bin"),
                    "report": tooth.surface.report,
                }
            )
        artifact_hashes = {
            "scan": scan_artifacts,
            "teeth": tooth_artifacts,
            "gingiva": gum_artifacts,
            "gingiva_primary": primary_artifacts,
            "cervical_boundaries": {
                "path": boundary_path.name,
                "sha256": sha256_file(boundary_path),
            },
            "gingiva_patch_representation": {
                "path": f"{arch}.gingiva.patch-representation.npz",
                "sha256": sha256_file(
                    run_root / f"{arch}.gingiva.patch-representation.npz"
                ),
            },
        }
        report = {
            **result.report,
            "case_id": case_id,
            "artifacts": artifact_hashes,
            "teeth": per_tooth,
        }
        report_path = run_root / f"{arch}.report.json"
        _atomic_json(report_path, report)
        arch_records[arch] = {
            "source_sha256": source_hashes[arch],
            "segmentation_sha256": result.report["segmentation_sha256"],
            "identity_sha256": result.report["identity_sha256"],
            "scan_path": scan_artifacts["screen3_binary"]["path"],
            "scan_sha256": scan_artifacts["screen3_binary"]["sha256"],
            "teeth_path": tooth_artifacts["mesh"]["path"],
            "teeth_sha256": tooth_artifacts["mesh"]["sha256"],
            "gingiva_mesh_path": primary_artifacts["screen3_binary"]["path"],
            "gingiva_mesh_sha256": primary_artifacts["screen3_binary"]["sha256"],
            "gingiva_surface_path": gum_artifacts["mesh"]["path"],
            "gingiva_surface_sha256": gum_artifacts["mesh"]["sha256"],
            "gingiva_patch_representation_path": (
                f"{arch}.gingiva.patch-representation.npz"
            ),
            "gingiva_patch_representation_sha256": sha256_file(
                run_root / f"{arch}.gingiva.patch-representation.npz"
            ),
            "cervical_boundaries_path": boundary_path.name,
            "cervical_boundaries_sha256": sha256_file(boundary_path),
            "report_path": report_path.name,
            "report_sha256": sha256_file(report_path),
            "tooth_artifacts": per_tooth,
        }

    combined = _combine(
        [(tooth.surface, 2) for arch in ("upper", "lower") for tooth in arches[arch].teeth]
        + [(arches["upper"].gingiva, 1), (arches["lower"].gingiva, 1)]
    )
    combined_artifacts = _write_mesh_artifacts(
        run_root,
        "combined.scan",
        *combined[:2],
        source_face_ids=combined[2],
        region_codes=combined[3],
        inferred_attribution=combined[4],
    )
    metadata: dict[str, Any] = {
        "schema": "s15-anatomical-surface-reconstruction/1",
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "case_id": case_id,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provenance": DataProvenance.EXPERIMENTAL.value,
        "clinical_status": "experimental; not clinically reviewed",
        "manufacturing_ready": False,
        "source_hashes": source_hashes,
        "s13_binding": s13_binding,
        "arches": arch_records,
        "combined_scan": combined_artifacts,
        "runtime_ms": float(runtime_ms),
        "peak_memory_mb": float(peak_memory_mb),
        "library_benchmarks": _package_evidence(),
        "visual_comparisons": {},
        "visual_acceptance": {
            "status": "pending_render_review",
            "reference_similarity": "not claimed",
        },
        "artifact_hashes": {},
    }
    _atomic_json(run_root / "metadata.json", metadata)
    return run_root, metadata


def promote_s15_run(
    *,
    case_id: str,
    run_root: Path,
    metadata: dict[str, Any],
    output_root: Path = OUTPUT_ROOT,
) -> dict[str, Any]:
    render_paths = sorted((run_root / "renders").glob("*.png"))
    if len(render_paths) < 9:
        raise S15ArtifactError("S15 acceptance set requires nine completed visual comparisons")
    metadata["visual_comparisons"] = {
        path.name: {
            **(metadata.get("visual_comparisons", {}).get(path.name, {})),
            "path": f"renders/{path.name}",
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in render_paths
    }
    metadata["artifact_hashes"] = {
        path.relative_to(run_root).as_posix(): sha256_file(path)
        for path in sorted(run_root.rglob("*"))
        if path.is_file() and path.name != "metadata.json"
    }
    metadata_path = run_root / "metadata.json"
    _atomic_json(metadata_path, metadata)
    pointer = {
        "schema": "s15-latest-pointer/1",
        "method": METHOD,
        "run_id": metadata["run_id"],
        "metadata_sha256": sha256_file(metadata_path),
        "source_hashes": metadata["source_hashes"],
        "arches": {
            arch: {
                "source_sha256": record["source_sha256"],
                "gingiva_mesh_sha256": record["gingiva_mesh_sha256"],
                "scan_sha256": record["scan_sha256"],
            }
            for arch, record in metadata["arches"].items()
        },
    }
    case_root = Path(output_root) / case_id
    case_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(case_root / "latest.json", pointer)
    return pointer
