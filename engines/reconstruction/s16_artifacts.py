"""Immutable S16 run persistence."""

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

from domain.resource_paths import resource_path
from engines.reconstruction.s16_reconstruction import METHOD, METHOD_VERSION, S16Arch

OUTPUT_ROOT = resource_path("data", "s16_reconstruction")


class S16ArtifactError(ValueError):
    """Raised when an S16 run cannot be written or verified."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh_binary(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    positions = np.ascontiguousarray(vertices, dtype="<f4")
    indices = np.ascontiguousarray(faces, dtype="<u4")
    header = np.asarray([len(positions), len(indices)], dtype="<u4").tobytes()
    return header + positions.tobytes() + indices.tobytes()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_bytes(path, json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode())


def _save_mesh(run_root: Path, stem: str, vertices: np.ndarray, faces: np.ndarray, **arrays: np.ndarray) -> dict[str, str]:
    npz_path = run_root / f"{stem}.npz"
    bin_path = run_root / f"{stem}.mesh.bin"
    temporary = npz_path.with_name(f".{npz_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, vertices=vertices, faces=faces, **arrays)
        os.replace(temporary, npz_path)
    finally:
        temporary.unlink(missing_ok=True)
    _atomic_bytes(bin_path, mesh_binary(vertices, faces))
    return {
        "npz": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "mesh_bin": bin_path.name,
        "mesh_sha256": sha256_file(bin_path),
    }


def _libraries() -> dict[str, Any]:
    versions = {
        dist.metadata["Name"].lower(): dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    return {
        "selected": {
            "numpy": versions.get("numpy"),
            "scipy": versions.get("scipy"),
            "vtk": versions.get("vtk"),
            "reason": (
                "NumPy/SciPy generate the arch-constrained sheet. VTK 9.5 is already "
                "installed and is used only for offscreen comparison renders. "
                "Open CASCADE, Open3D, PCL, and CGAL Python bindings are not installed; "
                "they were not added because the S15 failure is the local scan-following "
                "formulation, which this arch sheet replaces."
            ),
        }
    }


def persist_s16_run(
    *,
    case_id: str,
    arches: dict[str, S16Arch],
    source_hashes: dict[str, str],
    s13_binding: dict[str, Any],
    runtime_ms: float,
    peak_memory_mb: float,
    output_root: Path,
) -> tuple[Path, dict[str, Any]]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:10]
    run_root = output_root / case_id / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    arch_meta: dict[str, Any] = {}
    combined_vertices: list[np.ndarray] = []
    combined_faces: list[np.ndarray] = []
    offset = 0
    for arch_name, arch in arches.items():
        gingiva = _save_mesh(
            run_root,
            f"{arch_name}.gingiva",
            arch.gingiva.vertices,
            arch.gingiva.faces,
            source_face_ids=arch.gingiva.source_face_ids,
            face_domain=arch.gingiva.face_domain,
        )
        tooth_meta = []
        tooth_vertices = []
        tooth_faces = []
        tooth_offset = 0
        for tooth in arch.teeth:
            stem = f"{arch_name}.tooth.instance_{tooth.instance_id}"
            saved = _save_mesh(
                run_root,
                stem,
                tooth.surface.vertices,
                tooth.surface.faces,
                source_face_ids=tooth.surface.source_face_ids,
            )
            np.savez(
                run_root / f"{stem}.cervical.npz",
                loop=tooth.cervical_loop,
                closed=np.asarray([tooth.cervical_closed]),
            )
            tooth_meta.append(
                {
                    "tooth_ref": tooth.tooth_ref,
                    "instance_id": tooth.instance_id,
                    "fdi_label": tooth.fdi_label,
                    "identity_state": tooth.identity_state,
                    **saved,
                }
            )
            tooth_vertices.append(tooth.surface.vertices)
            tooth_faces.append(tooth.surface.faces + tooth_offset)
            tooth_offset += len(tooth.surface.vertices)
        teeth_saved = _save_mesh(
            run_root,
            f"{arch_name}.teeth",
            np.vstack(tooth_vertices),
            np.vstack(tooth_faces),
        )
        report_path = run_root / f"{arch_name}.report.json"
        _atomic_json(report_path, arch.report)
        arch_meta[arch_name] = {
            "source_sha256": source_hashes[arch_name],
            "gingiva_mesh_path": gingiva["mesh_bin"],
            "gingiva_mesh_sha256": gingiva["mesh_sha256"],
            "gingiva_npz": gingiva["npz"],
            "teeth": teeth_saved,
            "tooth_artifacts": tooth_meta,
            "report_path": report_path.name,
            "report_sha256": sha256_file(report_path),
        }
        for mesh_vertices, mesh_faces in (
            (arch.gingiva.vertices, arch.gingiva.faces),
            (np.vstack(tooth_vertices), np.vstack(tooth_faces)),
        ):
            combined_vertices.append(mesh_vertices)
            combined_faces.append(mesh_faces + offset)
            offset += len(mesh_vertices)
    combined = _save_mesh(
        run_root,
        "combined",
        np.vstack(combined_vertices),
        np.vstack(combined_faces),
    )
    metadata = {
        "schema": "s16-run/1",
        "case_id": case_id,
        "run_id": run_id,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "provenance": "experimental",
        "clinical_validation": "not_established",
        "manufacturing_ready": False,
        "source_hashes": source_hashes,
        "s13_binding": {
            "run_id": s13_binding.get("s13_run_id"),
            "metadata_sha256": s13_binding.get("s13_metadata_sha256"),
            "source_hashes": s13_binding.get("source_hashes"),
        },
        "runtime_ms": runtime_ms,
        "peak_memory_mb": peak_memory_mb,
        "libraries": _libraries(),
        "arches": arch_meta,
        "combined": combined,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(run_root / "metadata.json", metadata)
    metadata["metadata_sha256"] = sha256_file(run_root / "metadata.json")
    return run_root, metadata


def promote_s16_run(
    *,
    case_id: str,
    run_root: Path,
    metadata: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    pointer = {
        "schema": "s16-latest-pointer/1",
        "method": METHOD,
        "run_id": metadata["run_id"],
        "metadata_sha256": metadata["metadata_sha256"],
        "source_hashes": metadata["source_hashes"],
        "manufacturing_ready": False,
        "clinical_validation": "not_established",
        "arches": {
            arch: {
                "source_sha256": record["source_sha256"],
                "gingiva_mesh_sha256": record["gingiva_mesh_sha256"],
            }
            for arch, record in metadata["arches"].items()
        },
    }
    case_root = output_root / case_id
    case_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(case_root / "latest.json", pointer)
    if not (run_root / "metadata.json").is_file():
        raise S16ArtifactError("refusing to promote a run without metadata")
    return pointer
