"""Hash-checked loading of the immutable S13 baseline for S14."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from domain.resource_paths import resource_path
from engines.reconstruction.s14_models import (
    S14ArchInput,
    S14SurfaceInput,
    S14ToothInput,
)

S13_ROOT = resource_path("data", "s13_reconstruction")
S13_METHOD = "s13_tgnet_source_constrained_arch_reconstruction"


class S14InputError(ValueError):
    """Raised when persisted S13 inputs are absent, stale, or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_artifact_path(run_root: Path, relative_path: str) -> Path:
    path = (run_root / relative_path).resolve()
    if not path.is_relative_to(run_root.resolve()):
        raise S14InputError(f"S13 artifact path escapes the run directory: {relative_path}")
    if not path.is_file():
        raise S14InputError(f"S13 artifact is missing: {relative_path}")
    return path


def _verify_artifact(run_root: Path, record: dict[str, Any]) -> Path:
    relative = record.get("path")
    expected_hash = record.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise S14InputError("S13 artifact record lacks a path or SHA-256")
    path = _safe_artifact_path(run_root, relative)
    if sha256_file(path) != expected_hash:
        raise S14InputError(f"S13 artifact hash mismatch: {relative}")
    return path


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: np.asarray(archive[key]).copy() for key in archive.files}
    except (OSError, ValueError, KeyError) as error:
        raise S14InputError(f"Unable to read S13 geometry artifact {path}: {error}") from error


def _xyz_key(point: np.ndarray) -> bytes:
    return np.asarray(point, dtype="<f8").tobytes()


def _edge_key(vertices: np.ndarray, edge: np.ndarray) -> tuple[bytes, bytes]:
    left, right = (_xyz_key(vertices[int(index)]) for index in edge)
    return (left, right) if left < right else (right, left)


def _open_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.sort(
        np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
        axis=1,
    )
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return unique[counts == 1]


def _surface_input(
    *,
    name: str,
    mesh_data: dict[str, np.ndarray],
    attribute_ids: dict[bytes, int],
    source_normals: np.ndarray,
    source_curvature: np.ndarray,
    candidate_edge_keys: set[tuple[bytes, bytes]],
    inferred_face_ids: set[int],
) -> S14SurfaceInput:
    vertices = np.asarray(mesh_data["vertices"], dtype=np.float64)
    faces = np.asarray(mesh_data["faces"], dtype=np.int64)
    source_face_ids = np.asarray(mesh_data["source_face_ids"], dtype=np.int64)
    try:
        source_vertex_indices = np.asarray(
            [attribute_ids[_xyz_key(point)] for point in vertices],
            dtype=np.int64,
        )
    except KeyError as error:
        raise S14InputError(f"{name}: vertex does not occur in the bound S13 scan") from error

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    normals = np.asarray(source_normals[source_vertex_indices], dtype=np.float64)
    normal_lengths = np.linalg.norm(normals, axis=1)
    missing_normals = normal_lengths <= np.finfo(np.float64).eps
    if np.any(missing_normals):
        fallback = np.asarray(mesh.vertex_normals, dtype=np.float64)
        normals[missing_normals] = fallback[missing_normals]
    curvature = np.asarray(source_curvature[source_vertex_indices], dtype=np.float64)
    boundary_edges = _open_edges(faces)
    cervical_edges = np.asarray(
        [
            edge
            for edge in boundary_edges
            if _edge_key(vertices, edge) in candidate_edge_keys
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    inferred = np.isin(source_face_ids, np.fromiter(inferred_face_ids, dtype=np.int64))
    return S14SurfaceInput(
        name=name,
        vertices=vertices,
        faces=faces,
        source_face_ids=source_face_ids,
        normals=normals,
        curvature_proxy=curvature,
        inferred_attribution_faces=inferred,
        cervical_boundary_edges=cervical_edges,
    )


def _surface_record(report: dict[str, Any], key: str) -> dict[str, Any]:
    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict) or not isinstance(artifacts.get(key), dict):
        raise S14InputError(f"S13 report does not bind the required {key} artifact")
    return artifacts[key]


def load_s13_case(
    *,
    case_id: str,
    source_paths: dict[str, Path],
    s13_root: Path = S13_ROOT,
) -> tuple[dict[str, S14ArchInput], dict[str, Any]]:
    """Load exact S13 geometry and verify every source and artifact binding."""
    case_root = Path(s13_root) / case_id
    pointer_path = case_root / "latest.json"
    if not pointer_path.is_file():
        raise S14InputError(f"S13 latest pointer is missing for case {case_id}")
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise S14InputError(f"Unable to read S13 latest pointer: {error}") from error
    if (
        not isinstance(pointer, dict)
        or pointer.get("method") != S13_METHOD
        or not isinstance(pointer.get("run_id"), str)
        or not isinstance(pointer.get("arches"), dict)
    ):
        raise S14InputError("S13 latest pointer has an unsupported schema or method")
    run_root = case_root / "runs" / pointer["run_id"]
    metadata_path = run_root / "metadata.json"
    if not metadata_path.is_file():
        raise S14InputError("S13 run metadata is missing")
    if sha256_file(metadata_path) != pointer.get("metadata_sha256"):
        raise S14InputError("S13 metadata hash does not match latest.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise S14InputError(f"Unable to read S13 run metadata: {error}") from error
    if (
        not isinstance(metadata, dict)
        or metadata.get("case_id") != case_id
        or metadata.get("run_id") != pointer.get("run_id")
        or metadata.get("method") != S13_METHOD
    ):
        raise S14InputError("S13 metadata is not bound to the requested case and run")

    arches: dict[str, S14ArchInput] = {}
    for arch in ("upper", "lower"):
        if arch not in source_paths:
            raise S14InputError(f"original {arch} STL path is required")
        source_path = Path(source_paths[arch])
        source_hash = sha256_file(source_path)
        pointer_arch = pointer["arches"].get(arch)
        arch_record = (metadata.get("arches") or {}).get(arch)
        if not isinstance(pointer_arch, dict) or not isinstance(arch_record, dict):
            raise S14InputError(f"S13 {arch} arch binding is missing")
        if (
            pointer_arch.get("source_sha256") != source_hash
            or arch_record.get("source_sha256") != source_hash
        ):
            raise S14InputError(
                f"Original {arch} STL hash differs from the persisted S13 source binding"
            )
        report = arch_record.get("report")
        if not isinstance(report, dict):
            raise S14InputError(f"S13 {arch} report is missing")

        scan_record = _surface_record(report, "scan")
        scan_data = _read_npz(_verify_artifact(run_root, scan_record))
        scan_vertices = np.asarray(scan_data["vertices"], dtype=np.float64)
        scan_faces = np.asarray(scan_data["faces"], dtype=np.int64)
        scan_face_ids = np.asarray(scan_data["source_face_ids"], dtype=np.int64)
        if len(scan_face_ids) != len(scan_faces) or not np.array_equal(
            np.sort(scan_face_ids), np.arange(len(scan_faces))
        ):
            raise S14InputError(f"S13 {arch} scan face IDs are not a complete source mapping")

        masks_path = _verify_artifact(
            run_root,
            {
                "path": arch_record.get("region_masks_path"),
                "sha256": arch_record.get("region_masks_sha256"),
            },
        )
        masks = _read_npz(masks_path)
        if not np.array_equal(masks.get("source_face_ids"), scan_face_ids):
            raise S14InputError(f"S13 {arch} region masks do not align to its scan")
        required_masks = (
            "tooth_measured",
            "gingiva_measured",
            "gingiva_inferred",
            "uncertain_source",
        )
        if any(
            name not in masks or masks[name].shape != (len(scan_faces),)
            for name in required_masks
        ):
            raise S14InputError(f"S13 {arch} region masks have invalid shapes")

        descriptor_path = _verify_artifact(
            run_root,
            {
                "path": arch_record.get("surface_descriptors_path"),
                "sha256": arch_record.get("surface_descriptors_sha256"),
            },
        )
        descriptors = _read_npz(descriptor_path)
        source_normals = np.asarray(descriptors["vertex_normals"], dtype=np.float64)
        source_curvature = np.asarray(
            descriptors["vertex_curvature_proxy"],
            dtype=np.float64,
        )
        if source_normals.shape != scan_vertices.shape or source_curvature.shape != (
            len(scan_vertices),
        ):
            raise S14InputError(f"S13 {arch} anatomy descriptors do not align to its scan")
        attribute_ids = {_xyz_key(point): index for index, point in enumerate(scan_vertices)}
        candidate_edges = np.asarray(
            descriptors["cervical_boundary_edges"],
            dtype=np.int64,
        )
        if candidate_edges.ndim != 2 or candidate_edges.shape[1] != 2:
            raise S14InputError(f"S13 {arch} cervical-boundary candidates are invalid")
        if candidate_edges.size and (
            candidate_edges.min() < 0 or candidate_edges.max() >= len(scan_vertices)
        ):
            raise S14InputError(f"S13 {arch} cervical-boundary candidates are out of range")
        candidate_edge_keys = {
            _edge_key(scan_vertices, edge) for edge in candidate_edges
        }

        inferred_record = _surface_record(report, "gingiva_inferred")
        inferred_data = _read_npz(_verify_artifact(run_root, inferred_record))
        inferred_face_ids = set(
            int(value) for value in np.asarray(inferred_data["source_face_ids"], dtype=np.int64)
        )
        gingiva_record = _surface_record(report, "gingiva")
        gingiva = _surface_input(
            name=f"{arch}:gingiva",
            mesh_data=_read_npz(_verify_artifact(run_root, gingiva_record)),
            attribute_ids=attribute_ids,
            source_normals=source_normals,
            source_curvature=source_curvature,
            candidate_edge_keys=candidate_edge_keys,
            inferred_face_ids=inferred_face_ids,
        )
        if candidate_edge_keys and not len(gingiva.cervical_boundary_edges):
            raise S14InputError(
                f"S13 {arch} cervical-boundary candidates do not map to the gingiva mesh"
            )

        tooth_inputs: list[S14ToothInput] = []
        for tooth_record in arch_record.get("tooth_artifacts", []):
            if not isinstance(tooth_record, dict):
                raise S14InputError(f"S13 {arch} tooth artifact record is malformed")
            tooth_mesh_data = _read_npz(_verify_artifact(run_root, tooth_record))
            tooth_surface = _surface_input(
                name=str(tooth_record.get("tooth_ref") or "unidentified tooth"),
                mesh_data=tooth_mesh_data,
                attribute_ids=attribute_ids,
                source_normals=source_normals,
                source_curvature=source_curvature,
                candidate_edge_keys=candidate_edge_keys,
                inferred_face_ids=set(),
            )
            tooth_inputs.append(
                S14ToothInput(
                    instance_id=int(tooth_record["instance_id"]),
                    tooth_ref=str(tooth_record["tooth_ref"]),
                    fdi_label=(
                        int(tooth_record["fdi_label"])
                        if tooth_record.get("fdi_label") is not None
                        else None
                    ),
                    fdi_candidate=(
                        int(tooth_record["fdi_candidate"])
                        if tooth_record.get("fdi_candidate") is not None
                        else None
                    ),
                    identity_state=str(tooth_record.get("identity_state") or "unresolved"),
                    surface=tooth_surface,
                )
            )
        tooth_cervical_count = sum(
            len(tooth.surface.cervical_boundary_edges) for tooth in tooth_inputs
        )
        if candidate_edge_keys and not tooth_cervical_count:
            raise S14InputError(
                f"S13 {arch} cervical-boundary candidates do not map to tooth meshes"
            )

        uncertain_record = _surface_record(report, "uncertain")
        uncertain_data = _read_npz(_verify_artifact(run_root, uncertain_record))
        uncertain = _surface_input(
            name=f"{arch}:unresolved",
            mesh_data=uncertain_data,
            attribute_ids=attribute_ids,
            source_normals=source_normals,
            source_curvature=source_curvature,
            candidate_edge_keys=set(),
            inferred_face_ids=set(),
        ) if len(uncertain_data["faces"]) else S14SurfaceInput(
            name=f"{arch}:unresolved",
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            source_face_ids=np.empty(0, dtype=np.int64),
            normals=np.empty((0, 3), dtype=np.float64),
            curvature_proxy=np.empty(0, dtype=np.float64),
            inferred_attribution_faces=np.empty(0, dtype=bool),
            cervical_boundary_edges=np.empty((0, 2), dtype=np.int64),
        )

        triangle_points = scan_vertices[scan_faces]
        source_face_areas = np.linalg.norm(
            np.cross(
                triangle_points[:, 1] - triangle_points[:, 0],
                triangle_points[:, 2] - triangle_points[:, 0],
            ),
            axis=1,
        ) * 0.5
        source_region_counts = {
            name: int(np.count_nonzero(masks[mask_name]))
            for name, mask_name in (
                ("tooth", "tooth_measured"),
                ("gingiva_measured", "gingiva_measured"),
                ("gingiva_inferred_attribution", "gingiva_inferred"),
                ("uncertain", "uncertain_source"),
            )
        }
        source_region_areas = {
            name: float(np.sum(source_face_areas[masks[mask_name]]))
            for name, mask_name in (
                ("tooth", "tooth_measured"),
                ("gingiva", "gingiva_measured"),
                ("gingiva_inferred_attribution", "gingiva_inferred"),
                ("uncertain", "uncertain_source"),
            )
        }
        source_region_areas["gingiva"] += source_region_areas[
            "gingiva_inferred_attribution"
        ]
        arches[arch] = S14ArchInput(
            arch=arch,
            teeth=tuple(tooth_inputs),
            gingiva=gingiva,
            uncertain=uncertain,
            source_sha256=source_hash,
            s13_run_id=str(pointer["run_id"]),
            s13_metadata_sha256=str(pointer["metadata_sha256"]),
            segmentation_sha256=str(arch_record["segmentation_sha256"]),
            identity_sha256=arch_record.get("identity_sha256"),
            source_region_counts=source_region_counts,
            source_region_areas_mm2=source_region_areas,
        )
    return arches, {
        "case_id": case_id,
        "s13_run_id": pointer["run_id"],
        "s13_metadata_sha256": pointer["metadata_sha256"],
        "s13_method": pointer["method"],
        "source_hashes": {
            arch: sha256_file(Path(path)) for arch, path in source_paths.items()
        },
        "run_root": str(run_root),
    }
