"""Immutable S14 run artifacts and source-bound metadata."""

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
from engines.reconstruction.s14_models import S14ArchResult, S14Surface
from engines.reconstruction.s14_surface_reconstruction import METHOD, METHOD_VERSION

OUTPUT_ROOT = resource_path("data", "s14_reconstruction")
_REGION_CODES = {"uncertain": 0, "gingiva": 1, "tooth": 2}


class S14ArtifactError(ValueError):
    """Raised when an S14 run cannot be safely persisted."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh_binary(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) > np.iinfo(np.uint32).max or len(tris) > np.iinfo(np.uint32).max:
        raise S14ArtifactError("mesh exceeds the Screen 3 indexed mesh format limits")
    if tris.size and (tris.min() < 0 or tris.max() >= len(verts)):
        raise S14ArtifactError("mesh faces reference invalid vertices")
    positions = np.ascontiguousarray(verts, dtype="<f4")
    indices = np.ascontiguousarray(tris, dtype="<u4")
    return (
        np.asarray([len(positions), len(indices)], dtype="<u4").tobytes()
        + positions.tobytes()
        + indices.tobytes()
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


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _combine_surfaces(
    surfaces: list[tuple[S14Surface, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not surfaces:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=bool),
        )
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    source_face_ids: list[np.ndarray] = []
    region_codes: list[np.ndarray] = []
    inferred: list[np.ndarray] = []
    offset = 0
    for surface, region in surfaces:
        vertices.append(surface.vertices)
        faces.append(surface.faces + offset)
        source_face_ids.append(surface.source_face_ids)
        region_codes.append(np.full(len(surface.faces), region, dtype=np.int8))
        inferred.append(surface.face_inferred_attribution)
        offset += len(surface.vertices)
    return (
        np.vstack(vertices),
        np.vstack(faces),
        np.concatenate(source_face_ids),
        np.concatenate(region_codes),
        np.concatenate(inferred),
    )


def _save_surface(path: Path, surface: S14Surface) -> None:
    _save_npz(
        path,
        vertices=np.asarray(surface.vertices, dtype="<f8"),
        faces=np.asarray(surface.faces, dtype="<i8"),
        source_face_ids=np.asarray(surface.source_face_ids, dtype="<i8"),
        face_inferred_attribution=np.asarray(surface.face_inferred_attribution, dtype=bool),
        source_vertex_count=np.asarray([surface.source_vertex_count], dtype="<i8"),
        boundary_edges=np.asarray(surface.boundary_edges, dtype="<i8"),
        cervical_boundary_edges=np.asarray(surface.cervical_boundary_edges, dtype="<i8"),
    )


def _library_evidence() -> dict[str, Any]:
    installed = {
        distribution.metadata["Name"].lower(): distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    }
    return {
        "selected": {
            "numpy": {"version": installed.get("numpy"), "license": "BSD-family"},
            "scipy": {"version": installed.get("scipy"), "license": "BSD-3-Clause"},
            "trimesh": {"version": installed.get("trimesh"), "license": "MIT"},
            "use": "KD-tree local neighborhoods, weighted least-squares patches, mesh metrics",
            "cpu_fallback": True,
            "offline": True,
        },
        "not_selected": [
            {
                "candidate": "Open CASCADE",
                "available": False,
                "reason": "No Python binding is installed in the selected environment.",
            },
            {
                "candidate": "CGAL",
                "available": False,
                "reason": "No CGAL Python binding is installed.",
            },
            {
                "candidate": "PCL",
                "available": False,
                "reason": "No PCL Python binding is installed.",
            },
            {
                "candidate": "Open3D",
                "available": False,
                "reason": "No Open3D package is installed.",
            },
            {
                "candidate": "libigl",
                "version": installed.get("libigl"),
                "reason": (
                    "Installed but not selected for production integration; package "
                    "license and dependency declaration have not been cleared."
                ),
            },
            {
                "candidate": "PyMeshLab",
                "version": installed.get("pymeshlab"),
                "license": "GPL-3.0",
                "reason": (
                    "Excluded from integration by its GPL-3.0 license. A combined "
                    "patient-data comparison process terminated with a native fault; "
                    "the failing native substep was not isolated."
                ),
            },
            {
                "candidate": "MeshLib",
                "version": installed.get("meshlib"),
                "reason": (
                    "MeshLib's package license remains uncleared for new integration; existing "
                    "S12 output is not an apples-to-apples patch-fitting benchmark."
                ),
            },
        ],
        "benchmark_caveat": (
            "The selected MLS fit is evaluated by leave-one-out on real S13 patient "
            "vertices. Candidate libraries unavailable or not license-cleared were not "
            "assigned fabricated accuracy or runtime scores."
        ),
    }


def persist_s14_reconstruction(
    *,
    case_id: str,
    arches: dict[str, S14ArchResult],
    source_hashes: dict[str, str],
    s13_binding: dict[str, Any],
    runtime_ms: float,
    peak_memory_mb: float,
    output_root: Path = OUTPUT_ROOT,
) -> tuple[Path, dict[str, Any]]:
    """Write a unique run directory without promoting the S14 latest pointer."""
    if set(arches) != {"upper", "lower"} or set(source_hashes) != set(arches):
        raise S14ArtifactError("S14 persistence requires both source-bound arches")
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
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_id = f"{timestamp}-{fingerprint[:10]}"
    case_root = Path(output_root) / case_id
    run_root = case_root / "runs" / run_id
    run_root.parent.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(exist_ok=False)
    arch_records: dict[str, Any] = {}

    for arch, result in sorted(arches.items()):
        tooth_surfaces = [(tooth.surface, _REGION_CODES["tooth"]) for tooth in result.teeth]
        gingiva_surfaces = [(result.gingiva, _REGION_CODES["gingiva"])]
        tooth_data = _combine_surfaces(tooth_surfaces)
        gingiva_data = _combine_surfaces(gingiva_surfaces)
        scan_data = _combine_surfaces(tooth_surfaces + gingiva_surfaces)
        filenames = {
            "scan": f"{arch}.scan.npz",
            "teeth": f"{arch}.teeth.npz",
            "gingiva_full": f"{arch}.gingiva.full.npz",
            "gingiva_primary": f"{arch}.gingiva.primary.npz",
            "uncertain": f"{arch}.unresolved.source.npz",
            "masks": f"{arch}.region_masks.npz",
            "boundaries": f"{arch}.cervical_boundaries.npz",
            "scan_mesh": f"{arch}.scan.mesh.bin",
            "teeth_mesh": f"{arch}.teeth.mesh.bin",
            "gingiva_mesh": f"{arch}.gingiva.mesh.bin",
            "gingiva_full_mesh": f"{arch}.gingiva.full.mesh.bin",
            "report": f"{arch}.report.json",
        }
        for key, data in (
            ("scan", scan_data),
            ("teeth", tooth_data),
            ("gingiva_full", gingiva_data),
        ):
            _save_npz(
                run_root / filenames[key],
                vertices=data[0],
                faces=data[1],
                source_face_ids=data[2],
                region_codes=data[3],
                face_inferred_attribution=data[4],
            )
        _save_surface(run_root / filenames["gingiva_primary"], result.gingiva_primary)
        _save_npz(
            run_root / filenames["uncertain"],
            vertices=result.uncertain.vertices,
            faces=result.uncertain.faces,
            source_face_ids=result.uncertain.source_face_ids,
            provenance=np.asarray(["unresolved_source_geometry"]),
        )
        _save_npz(
            run_root / filenames["masks"],
            source_face_ids=scan_data[2],
            face_region_codes=scan_data[3],
            measured_fitted=np.ones(len(scan_data[1]), dtype=bool),
            reconstructed_from_measured_boundaries=np.zeros(len(scan_data[1]), dtype=bool),
            anatomically_inferred=np.zeros(len(scan_data[1]), dtype=bool),
            inferred_tissue_attribution=scan_data[4],
            unresolved_source_face_ids=result.uncertain.source_face_ids,
        )
        boundary_xyz: list[np.ndarray] = []
        boundary_edges: list[np.ndarray] = []
        boundary_instance_ids: list[np.ndarray] = []
        boundary_offset = 0
        for tooth in result.teeth:
            edges = tooth.surface.cervical_boundary_edges
            if not len(edges):
                continue
            boundary_xyz.append(tooth.surface.vertices[edges])
            boundary_edges.append(edges + boundary_offset)
            boundary_instance_ids.append(
                np.full(len(edges), tooth.instance_id, dtype=np.int64)
            )
            boundary_offset += len(tooth.surface.vertices)
        _save_npz(
            run_root / filenames["boundaries"],
            edge_coordinates=(
                np.concatenate(boundary_xyz, axis=0)
                if boundary_xyz
                else np.empty((0, 2, 3), dtype=np.float64)
            ),
            edge_indices=(
                np.concatenate(boundary_edges, axis=0)
                if boundary_edges
                else np.empty((0, 2), dtype=np.int64)
            ),
            tooth_instance_ids=(
                np.concatenate(boundary_instance_ids)
                if boundary_instance_ids
                else np.empty(0, dtype=np.int64)
            ),
        )
        _atomic_bytes(
            run_root / filenames["scan_mesh"],
            mesh_binary(scan_data[0], scan_data[1]),
        )
        _atomic_bytes(
            run_root / filenames["teeth_mesh"],
            mesh_binary(tooth_data[0], tooth_data[1]),
        )
        _atomic_bytes(
            run_root / filenames["gingiva_mesh"],
            mesh_binary(result.gingiva_primary.vertices, result.gingiva_primary.faces),
        )
        _atomic_bytes(
            run_root / filenames["gingiva_full_mesh"],
            mesh_binary(gingiva_data[0], gingiva_data[1]),
        )
        tooth_records: list[dict[str, Any]] = []
        for tooth in result.teeth:
            npz_name = f"{arch}.tooth.instance_{tooth.instance_id}.npz"
            mesh_name = f"{arch}.tooth.instance_{tooth.instance_id}.mesh.bin"
            _save_surface(run_root / npz_name, tooth.surface)
            _atomic_bytes(
                run_root / mesh_name,
                mesh_binary(tooth.surface.vertices, tooth.surface.faces),
            )
            tooth_records.append(
                {
                    "instance_id": tooth.instance_id,
                    "tooth_ref": tooth.tooth_ref,
                    "fdi_label": tooth.fdi_label,
                    "fdi_candidate": tooth.fdi_candidate,
                    "identity_state": tooth.identity_state,
                    "path": npz_name,
                    "sha256": sha256_file(run_root / npz_name),
                    "mesh_path": mesh_name,
                    "mesh_sha256": sha256_file(run_root / mesh_name),
                    "report": tooth.surface.report,
                }
            )
        artifact_hashes = {
            name: sha256_file(run_root / filename)
            for name, filename in filenames.items()
            if name != "report"
        }
        report = {
            **result.report,
            "case_id": case_id,
            "run_id": run_id,
            "source_sha256": source_hashes[arch],
            "s13_run_id": s13_binding["s13_run_id"],
            "s13_metadata_sha256": s13_binding["s13_metadata_sha256"],
            "artifacts": {
                name: {"path": filename, "sha256": artifact_hashes[name]}
                for name, filename in filenames.items()
                if name != "report"
            },
            "teeth": tooth_records,
        }
        _atomic_json(run_root / filenames["report"], report)
        arch_records[arch] = {
            "source_sha256": source_hashes[arch],
            "segmentation_sha256": result.report["segmentation_sha256"],
            "identity_sha256": result.report["identity_sha256"],
            "gingiva_mesh_path": filenames["gingiva_mesh"],
            "gingiva_mesh_sha256": artifact_hashes["gingiva_mesh"],
            "gingiva_full_mesh_path": filenames["gingiva_full_mesh"],
            "gingiva_full_mesh_sha256": artifact_hashes["gingiva_full_mesh"],
            "scan_path": filenames["scan"],
            "scan_sha256": artifact_hashes["scan"],
            "teeth_path": filenames["teeth"],
            "teeth_sha256": artifact_hashes["teeth"],
            "region_masks_path": filenames["masks"],
            "region_masks_sha256": artifact_hashes["masks"],
            "cervical_boundaries_path": filenames["boundaries"],
            "cervical_boundaries_sha256": artifact_hashes["boundaries"],
            "report_path": filenames["report"],
            "report_sha256": sha256_file(run_root / filenames["report"]),
            "tooth_artifacts": tooth_records,
        }

    upper = arches["upper"]
    lower = arches["lower"]
    combined = _combine_surfaces(
        [
            (tooth.surface, _REGION_CODES["tooth"])
            for result in (upper, lower)
            for tooth in result.teeth
        ]
        + [
            (upper.gingiva, _REGION_CODES["gingiva"]),
            (lower.gingiva, _REGION_CODES["gingiva"]),
        ]
    )
    combined_npz = run_root / "combined.scan.npz"
    _save_npz(
        combined_npz,
        vertices=combined[0],
        faces=combined[1],
        source_face_ids=combined[2],
        region_codes=combined[3],
        face_inferred_attribution=combined[4],
    )
    combined_mesh = run_root / "combined.scan.mesh.bin"
    _atomic_bytes(combined_mesh, mesh_binary(combined[0], combined[1]))
    metadata: dict[str, Any] = {
        "schema": "s14-patient-surface-reconstruction/1",
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "case_id": case_id,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provenance": DataProvenance.GENERATED.value,
        "clinical_status": "experimental; not clinically reviewed",
        "manufacturing_ready": False,
        "source_hashes": source_hashes,
        "s13_binding": s13_binding,
        "arches": arch_records,
        "combined_scan": {
            "path": combined_npz.name,
            "sha256": sha256_file(combined_npz),
            "mesh_path": combined_mesh.name,
            "mesh_sha256": sha256_file(combined_mesh),
            "coordinate_transform": None,
        },
        "runtime_ms": float(runtime_ms),
        "peak_memory_mb": float(peak_memory_mb),
        "library_evaluation": _library_evidence(),
        "visual_comparisons": {},
        "artifact_hashes": {
            path.name: sha256_file(path)
            for path in run_root.iterdir()
            if path.is_file()
        },
    }
    _atomic_json(run_root / "metadata.json", metadata)
    return run_root, metadata


def promote_s14_run(
    *,
    case_id: str,
    run_root: Path,
    metadata: dict[str, Any],
    output_root: Path = OUTPUT_ROOT,
) -> dict[str, Any]:
    """Hash final renders and atomically promote the completed run pointer."""
    visual_details = metadata.get("visual_comparisons", {})
    metadata["visual_comparisons"] = {
        path.name: {
            **(
                visual_details.get(path.name, {})
                if isinstance(visual_details, dict)
                else {}
            ),
            "path": f"renders/{path.name}",
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted((run_root / "renders").glob("*.png"))
    }
    if not metadata["visual_comparisons"]:
        raise S14ArtifactError("S14 run cannot be promoted without visual comparison renders")
    metadata["artifact_hashes"] = {
        path.relative_to(run_root).as_posix(): sha256_file(path)
        for path in sorted(run_root.rglob("*"))
        if path.is_file() and path.name != "metadata.json"
    }
    metadata_path = run_root / "metadata.json"
    _atomic_json(metadata_path, metadata)
    metadata_sha256 = sha256_file(metadata_path)
    case_root = Path(output_root) / case_id
    pointer = {
        "schema": "s14-latest-pointer/1",
        "method": METHOD,
        "run_id": metadata["run_id"],
        "metadata_sha256": metadata_sha256,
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
    _atomic_json(case_root / "latest.json", pointer)
    return pointer
