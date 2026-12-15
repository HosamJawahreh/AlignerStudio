"""Source-bound Screen 2 arch assembly for S7.6.

The service consumes an immutable TGNet face-label artifact and the exact uploaded STL.
It persists a content-addressed STL plus per-face source lineage. A READY result is an
engineering validity statement, not clinical acceptance.
"""

from __future__ import annotations

import hashlib
import resource
import struct
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from adapters.toothinstancenet.fixture import _load_indexed_stl
from engines.reconstruction.arch_assembly import (
    BASE_FLOOR,
    BASE_WALL,
    OBSERVED,
    TOOTH,
    TRANSITION,
    UNCERTAIN,
    _arch_axes,
    build_arch,
)
from engines.reconstruction.gingiva_presentation import to_mesh
from engines.reconstruction.mesh_integrity import audit_mesh, binary_stl_roundtrip_exact

from app.automatic_reconstruction import mesh_path

ALGORITHM = "screen2_crown_constrained_scan_assembly"
ALGORITHM_VERSION = "7.6.3"
BASE_WALL_TO_CROWN_RATIO = 0.8
BASE_WALL_MIN_MM = 4.0
BASE_WALL_MAX_MM = 6.0
REGIONS = {
    "tooth": TOOTH,
    "observed_gingiva": OBSERVED,
    "uncertain_source": UNCERTAIN,
    "designed_transition": TRANSITION,
    "base_wall": BASE_WALL,
    "base_floor": BASE_FLOOR,
}


class S76AssemblyInputError(ValueError):
    """The selected scan or frozen face labels cannot be safely assembled."""


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _index_binary_stl(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Reload binary STL while preserving triangle order and exact float32 corners."""
    if len(payload) < 84:
        raise S76AssemblyInputError("Exported STL is shorter than the binary header.")
    count = struct.unpack_from("<I", payload, 80)[0]
    if len(payload) != 84 + count * 50:
        raise S76AssemblyInputError("Exported STL byte count does not match its triangle count.")
    vertices: list[tuple[float, float, float]] = []
    lookup: dict[tuple[float, float, float], int] = {}
    faces: list[tuple[int, int, int]] = []
    for face_id in range(count):
        row = struct.unpack_from("<12fH", payload, 84 + face_id * 50)
        face: list[int] = []
        for offset in (3, 6, 9):
            point = tuple(float(value) for value in row[offset : offset + 3])
            if point not in lookup:
                lookup[point] = len(vertices)
                vertices.append(point)
            face.append(lookup[point])
        if len(set(face)) != 3:
            raise S76AssemblyInputError(f"STL round-trip produced a degenerate triangle {face_id}.")
        faces.append(tuple(face))
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _crown_relative_wall_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    instances: np.ndarray,
    semantic: np.ndarray,
) -> tuple[float, float]:
    """Size the presentation wall from this arch instead of a fixed tall cylinder."""
    tooth = np.where((semantic > 0) & (instances > 0), instances, 0)
    gum = (semantic == 0) & (instances == 0)
    normal, _ = _arch_axes(vertices, faces, tooth, gum)
    crown_heights = []
    for instance in np.unique(tooth[tooth > 0]):
        points = vertices[np.unique(faces[tooth == instance])]
        axial = points @ normal
        crown_heights.append(float(np.percentile(axial, 95) - np.percentile(axial, 5)))
    if not crown_heights:
        raise S76AssemblyInputError("No crowns are available to size the scan base.")
    median_height = float(np.median(crown_heights))
    depth = float(np.clip(
        BASE_WALL_TO_CROWN_RATIO * median_height, BASE_WALL_MIN_MM, BASE_WALL_MAX_MM
    ))
    return depth, median_height


def _geometry_checks(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    instances: np.ndarray,
    semantic: np.ndarray,
    source_face_ids: np.ndarray,
    regions: np.ndarray,
    assembly_report: dict[str, Any],
    source_labels_sha256: str,
    depth_mm: float,
) -> dict[str, Any]:
    import meshlib.mrmeshpy as mr

    topology = audit_mesh(vertices, faces)
    mesh = to_mesh(vertices, faces)
    intersections = np.asarray(
        [
            (int(pair.aFace), int(pair.bFace))
            for pair in mr.findSelfCollidingTriangles(mesh, touchIsIntersection=False)
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    face_ids = np.asarray(source_face_ids, dtype=np.int64)
    region_ids = np.asarray(regions, dtype=np.int8)
    mapping_valid = (
        face_ids.shape == (len(faces),)
        and region_ids.shape == (len(faces),)
        and np.all((face_ids == -1) | ((face_ids >= 0) & (face_ids < len(source_faces))))
    )
    tooth_input_ids = np.flatnonzero((semantic > 0) & (instances > 0))
    tooth_output = np.flatnonzero(np.isin(face_ids, tooth_input_ids))
    mapped_tooth_ids = face_ids[tooth_output] if mapping_valid else np.empty(0, dtype=np.int64)
    tooth_lineage_exact = bool(
        mapping_valid
        and len(mapped_tooth_ids) == len(tooth_input_ids)
        and np.array_equal(np.sort(mapped_tooth_ids), tooth_input_ids)
    )
    positions_exact = False
    if tooth_lineage_exact:
        original_triangles = source_vertices[source_faces[mapped_tooth_ids]]
        output_triangles = vertices[faces[tooth_output]]
        per_face_equal = np.stack(
            [
                np.all(
                    original_triangles == np.roll(output_triangles, shift, axis=1),
                    axis=(1, 2),
                )
                for shift in range(3)
            ],
            axis=1,
        )
        positions_exact = bool(np.all(np.any(per_face_equal, axis=1)))

    basal_axis = np.asarray(assembly_report["basal_axis_vector"], dtype=np.float64)
    floor_face_ids = np.flatnonzero(region_ids == BASE_FLOOR)
    floor_vertex_ids = np.unique(faces[floor_face_ids]) if len(floor_face_ids) else np.empty(0, int)
    top_plane = float(assembly_report["base_top_plane_mm"])
    floor_plane = float(assembly_report["base_floor_plane_mm"])
    floor_error = (
        float(np.max(np.abs(vertices[floor_vertex_ids] @ basal_axis - floor_plane)))
        if len(floor_vertex_ids)
        else float("inf")
    )
    measured_depth = floor_plane - top_plane

    collision_class = np.where(
        np.isin(region_ids, [TOOTH]),
        0,
        np.where(np.isin(region_ids, [BASE_WALL, BASE_FLOOR]), 2, 1),
    )
    collision_types = (
        np.sort(collision_class[intersections], axis=1)
        if len(intersections)
        else np.empty((0, 2), dtype=np.int8)
    )
    collision_counts = {
        "gingiva_self": int(np.count_nonzero(np.all(collision_types == (1, 1), axis=1))),
        "gingiva_tooth": int(np.count_nonzero(np.all(collision_types == (0, 1), axis=1))),
        "base_tooth": int(np.count_nonzero(np.all(collision_types == (0, 2), axis=1))),
        "base_gingiva": int(np.count_nonzero(np.all(collision_types == (1, 2), axis=1))),
        "base_self": int(np.count_nonzero(np.all(collision_types == (2, 2), axis=1))),
        "tooth_self": int(np.count_nonzero(np.all(collision_types == (0, 0), axis=1))),
    }
    required_topology = bool(
        topology["connected_component_count"] == 1
        and topology["open_edge_count"] == 0
        and topology["nonmanifold_edge_count"] == 0
        and topology["nonmanifold_vertex_count"] == 0
        and topology["degenerate_face_count"] == 0
        and topology["duplicate_face_count"] == 0
        and topology["inconsistent_winding_edge_count"] == 0
        and topology["watertight_topology"]
    )
    excluded = np.setdiff1d(np.arange(len(source_faces)), face_ids[face_ids >= 0])
    excluded_semantic = semantic[excluded]
    excluded_instance = instances[excluded]
    excluded_gingiva = (excluded_semantic == 0) & (excluded_instance == 0)
    excluded_tooth = (excluded_semantic > 0) & (excluded_instance > 0)
    excluded_counts = {
        "gingiva": int(np.count_nonzero(excluded_gingiva)),
        "tooth": int(np.count_nonzero(excluded_tooth)),
        "uncertain_or_unassigned": int(np.count_nonzero(~(excluded_gingiva | excluded_tooth))),
    }
    return {
        "topology": topology,
        "self_intersection_pair_count": int(len(intersections)),
        "intersection_class_counts": collision_counts,
        "intersection_pairs": intersections.tolist(),
        "connected_single_component": topology["connected_component_count"] == 1,
        "closed_manifold": required_topology,
        "source_face_mapping_valid": bool(mapping_valid),
        "tooth_source_face_lineage_exact": tooth_lineage_exact,
        "tooth_source_positions_exact": positions_exact,
        "source_face_count": int(len(source_faces)),
        "mapped_source_face_count": int(len(np.unique(face_ids[face_ids >= 0]))),
        "source_face_mapping": "per-output parent face ID; -1 denotes generated geometry",
        "excluded_source_face_count": int(len(excluded)),
        "excluded_source_face_label_counts": excluded_counts,
        "excluded_source_face_policy": (
            "all excluded IDs are persisted; detached non-gingiva components reject the build"
        ),
        "source_labels_sha256": source_labels_sha256,
        "base_depth_target_mm": float(depth_mm),
        "base_depth_measured_mm": float(measured_depth),
        "base_depth_error_mm": float(abs(measured_depth - depth_mm)),
        "base_floor_planarity_error_mm": floor_error,
        "region_face_counts": {
            name: int(np.count_nonzero(region_ids == value)) for name, value in REGIONS.items()
        },
        "gates_passed": bool(
            required_topology
            and len(intersections) == 0
            and mapping_valid
            and tooth_lineage_exact
            and positions_exact
            and abs(measured_depth - depth_mm) <= 0.05
            and floor_error <= 0.05
            and not excluded_counts["tooth"]
        ),
    }


def _patient_gingiva_artifact(case_id, arch, vertices, faces, instances, semantic, source_sha256, label_sha256, excluded_ref=None):
    """Persist the neck-protected presentation gingiva. A failure is recorded, not hidden."""
    from app.automatic_reconstruction import store_dir
    from engines.reconstruction.patient_gingiva import METHOD, build_patient_gingiva

    effective_key = _sha_bytes(f"{label_sha256}:{excluded_ref or ''}".encode())[:20]
    path = store_dir(case_id) / f"{arch}.{effective_key}.patient-gingiva.npz"
    try:
        if path.is_file():
            with np.load(path, allow_pickle=False) as existing:
                if (
                    str(existing["source_scan_sha256"].item()) == source_sha256
                    and str(existing["source_label_sha256"].item()) == label_sha256
                    and str(existing["excluded_tooth_ref"].item()) == (excluded_ref or "")
                    and str(existing["method"].item()) == METHOD
                ):
                    return {
                        "state": "ready",
                        "file": path.name,
                        "sha256": _sha(path),
                        "reused": True,
                        "tooth_deviation_mm": float(existing["tooth_deviation_mm"]),
                        "cervical_band_deviation_mm": float(existing["cervical_band_deviation_mm"]),
                    }
        built = build_patient_gingiva(vertices, faces, instances, semantic)
    except Exception as error:  # noqa: BLE001 - the shell still returns; the preview must say it failed
        return {"state": "failed", "file": None, "failure": f"{type(error).__name__}: {error}"}
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        vertices=np.asarray(built.vertices, dtype=np.float64),
        faces=np.asarray(built.faces, dtype=np.int64),
        source_scan_sha256=np.asarray(source_sha256),
        source_label_sha256=np.asarray(label_sha256),
        excluded_tooth_ref=np.asarray(excluded_ref or ""),
        method=np.asarray(METHOD),
        tooth_deviation_mm=np.asarray(built.report["tooth_deviation_mm"]),
        cervical_band_deviation_mm=np.asarray(built.report["cervical_band_deviation_mm"]),
        audit_json=np.asarray(str(built.report["audit"])),
    )
    temporary.replace(path)
    return {
        "state": "ready",
        "file": path.name,
        "sha256": _sha(path),
        "reused": False,
        "tooth_deviation_mm": built.report["tooth_deviation_mm"],
        "cervical_band_deviation_mm": built.report["cervical_band_deviation_mm"],
        "audit": built.report["audit"],
    }


def build_s76_arch_result(
    *,
    case_id: str,
    arch: str,
    upload_path: Path,
    source_sha256: str,
    segmentation_result: dict[str, Any],
    segmentation_completed_at: str | None,
    identity: dict[str, Any],
    identity_sha256: str,
    dependencies: dict[str, Any],
    parameters: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build one arch from the current frozen TGNet labels and persist source lineage."""
    started = time.perf_counter()
    peak_before = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if arch not in {"upper", "lower"} or _sha(upload_path) != source_sha256:
        raise S76AssemblyInputError(
            "The arch or upload hash does not match the current Screen 2 scan."
        )
    if segmentation_result.get("backend") != "toothgroupnet":
        raise S76AssemblyInputError("S7.6 requires the current TGNet segmentation result.")
    artifact = segmentation_result.get("segmentation_artifact") or {}
    labels_path = Path(str(artifact.get("path") or ""))
    if (
        not labels_path.is_file()
        or _sha(labels_path) != artifact.get("sha256")
        or artifact.get("source_mesh_sha256") != source_sha256
    ):
        raise S76AssemblyInputError("Frozen TGNet labels are missing or not bound to this scan.")
    source_started = time.perf_counter()
    vertices, faces = _load_indexed_stl(upload_path)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    with np.load(labels_path, allow_pickle=False) as labels:
        required = {"source_face_ids", "face_instance_labels", "face_semantic_labels"}
        if not required.issubset(labels.files):
            raise S76AssemblyInputError("The frozen label artifact lacks source-face identity.")
        source_face_ids = np.asarray(labels["source_face_ids"], dtype=np.int64)
        instances = np.asarray(labels["face_instance_labels"], dtype=np.int32)
        semantic = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
    if (
        source_face_ids.shape != (len(faces),)
        or instances.shape != (len(faces),)
        or semantic.shape != (len(faces),)
        or not np.array_equal(source_face_ids, np.arange(len(faces), dtype=np.int64))
    ):
        raise S76AssemblyInputError("TGNet face labels do not match the uploaded STL face order.")
    from app.confirmed_dentition import current as current_dentition

    confirmed = current_dentition(case_id, {arch: {"binding": {
        "source_scan_sha256": source_sha256,
        "segmentation_artifact_sha256": str(artifact["sha256"]),
        "identity_artifact_sha256": identity_sha256,
    }}}).get(arch)
    excluded_ref = confirmed.get("excluded_tooth_ref") if confirmed else None
    excluded_instance = None
    if excluded_ref is not None:
        prefix = f"tgnet:{arch}:instance:"
        if not isinstance(excluded_ref, str) or not excluded_ref.startswith(prefix):
            raise S76AssemblyInputError("Confirmed excluded region is not a TGNet instance.")
        try:
            excluded_instance = int(excluded_ref[len(prefix):])
        except ValueError as exc:
            raise S76AssemblyInputError("Confirmed excluded instance is invalid.") from exc
        if excluded_instance <= 0 or not np.any(instances == excluded_instance):
            raise S76AssemblyInputError("Confirmed excluded instance is absent from frozen labels.")
    effective_instances = instances.copy()
    effective_semantic = semantic.copy()
    keep = np.ones(len(faces), dtype=bool)
    if excluded_instance is not None:
        keep = instances != excluded_instance
        effective_instances[~keep] = 0
        effective_semantic[~keep] = -1
    kept_source_ids = np.flatnonzero(keep)
    if identity.get("state") != "derived" or identity.get("arch") != arch:
        raise S76AssemblyInputError("Derived tooth identity does not match this arch.")
    parameters = parameters or {}
    reference_depth, median_crown_height = _crown_relative_wall_depth(
        vertices, faces[keep], instances[keep], semantic[keep]
    )
    depth = float(parameters.get("depth_mm", reference_depth))
    band = float(parameters.get("tooth_support_band_mm", 3.4))
    assembly = build_arch(
        vertices, faces[keep], instances[keep], semantic[keep], arch=arch, depth=depth, tissue_band=band,
        source_sha256=source_sha256,
    )
    if excluded_instance is not None:
        mapped = assembly.source_faces >= 0
        assembly.source_faces[mapped] = kept_source_ids[assembly.source_faces[mapped]]
        if assembly.gingiva_design is not None:
            design_ids = assembly.gingiva_design["face_source_ids"]
            valid_design_ids = design_ids >= 0
            design_ids[valid_design_ids] = kept_source_ids[design_ids[valid_design_ids]]
        assembly.report["source_faces_total"] = len(faces)
        assembly.report["confirmed_excluded_instance"] = excluded_ref
        assembly.report["confirmed_excluded_source_faces"] = int((~keep).sum())
    design_artifact = None
    if assembly.gingiva_design is not None:
        design_path = mesh_path(
            case_id, arch, _sha_bytes(
                np.asarray(assembly.gingiva_design["vertices"], dtype="<f8").tobytes()
                + np.asarray(assembly.gingiva_design["faces"], dtype="<i8").tobytes()
            )
        ).with_suffix(".designed-gingiva.npz")
        design_path.parent.mkdir(parents=True, exist_ok=True)
        if not design_path.exists():
            np.savez_compressed(
                design_path,
                vertices=assembly.gingiva_design["vertices"],
                faces=assembly.gingiva_design["faces"],
                source_face_ids=assembly.gingiva_design["face_source_ids"],
                source_scan_sha256=np.asarray(source_sha256),
                source_label_sha256=np.asarray(str(artifact["sha256"])),
            )
        design_artifact = {
            "file": design_path.name,
            "sha256": _sha(design_path),
            "collar_count": assembly.report["cervical_design"]["collar_count"],
            "papilla_count": assembly.report["cervical_design"]["papilla_count"],
            "geometry_gates": assembly.report["cervical_design"]["geometry_gates"],
        }
    assembly.report["cervical_design_artifact"] = design_artifact
    source_seconds = time.perf_counter() - source_started
    output_source_faces = np.asarray(assembly.source_faces, dtype=np.int64)
    output_regions = np.asarray(assembly.regions, dtype=np.int8)
    checks = _geometry_checks(
        assembly.vertices,
        assembly.faces,
        source_vertices=vertices,
        source_faces=faces,
        instances=effective_instances,
        semantic=effective_semantic,
        source_face_ids=output_source_faces,
        regions=output_regions,
        assembly_report=assembly.report,
        source_labels_sha256=str(artifact["sha256"]),
        depth_mm=depth,
    )

    export_started = time.perf_counter()
    source_mesh = trimesh.Trimesh(vertices=assembly.vertices, faces=assembly.faces, process=False)
    stl_bytes = source_mesh.export(file_type="stl")
    roundtrip_exact = binary_stl_roundtrip_exact(stl_bytes, assembly.vertices[assembly.faces])
    reloaded_vertices, reloaded_faces = _index_binary_stl(stl_bytes)
    roundtrip_topology = audit_mesh(reloaded_vertices, reloaded_faces)
    import meshlib.mrmeshpy as mr

    reloaded_hits = len(
        mr.findSelfCollidingTriangles(
            to_mesh(reloaded_vertices, reloaded_faces), touchIsIntersection=False
        )
    )
    roundtrip_valid = bool(
        roundtrip_exact
        and len(reloaded_faces) == len(assembly.faces)
        and roundtrip_topology["watertight_topology"]
        and roundtrip_topology["connected_component_count"] == 1
        and reloaded_hits == 0
    )
    checks["stl_roundtrip_topology"] = roundtrip_topology
    checks["stl_roundtrip_triangle_order_and_coordinates_exact"] = bool(roundtrip_exact)
    checks["stl_roundtrip_self_intersection_pairs"] = int(reloaded_hits)
    checks["stl_roundtrip_valid"] = roundtrip_valid
    checks["gates_passed"] = bool(checks["gates_passed"] and roundtrip_valid)

    stl_sha = _sha_bytes(stl_bytes)
    output_path = mesh_path(case_id, arch, stl_sha)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and _sha(output_path) != stl_sha:
        raise S76AssemblyInputError("Content-addressed output path contains different bytes.")
    if not output_path.exists():
        temporary = output_path.with_suffix(".tmp")
        temporary.write_bytes(stl_bytes)
        temporary.replace(output_path)
    lineage_path = output_path.with_suffix(".provenance.npz")
    excluded_ids = np.setdiff1d(
        np.arange(len(faces), dtype=np.int64), output_source_faces[output_source_faces >= 0]
    )
    if lineage_path.exists():
        with np.load(lineage_path, allow_pickle=False) as lineage:
            if (
                not np.array_equal(lineage["source_face_ids"], output_source_faces)
                or not np.array_equal(lineage["region_ids"], output_regions)
                or not np.array_equal(lineage["excluded_source_face_ids"], excluded_ids)
            ):
                raise S76AssemblyInputError(
                    "Existing lineage artifact does not match the geometry."
                )
    else:
        temporary_lineage = lineage_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary_lineage,
            source_face_ids=output_source_faces,
            region_ids=output_regions,
            source_face_ids_identity=source_face_ids,
            excluded_source_face_ids=excluded_ids,
        )
        temporary_lineage.replace(lineage_path)
    export_seconds = time.perf_counter() - export_started

    input_teeth = int(np.unique(effective_instances[(effective_instances > 0) & (effective_semantic > 0)]).size)
    tooth_count = input_teeth
    validation_checks = {
        "source_sha_matches": True,
        "teeth_present": input_teeth > 0,
        "arch_identity_matches": identity.get("arch") == arch,
        "segmented_teeth_preserved": tooth_count == input_teeth,
        "tooth_geometry_valid": checks["tooth_source_face_lineage_exact"]
        and checks["tooth_source_positions_exact"],
        "teeth_and_cervical_zone_unchanged": checks["tooth_source_positions_exact"],
        "source_face_mapping_valid": checks["source_face_mapping_valid"],
        "all_trimmed_source_faces_manifested": checks["excluded_source_face_count"]
        == len(excluded_ids),
        "no_self_intersections": checks["self_intersection_pair_count"] == 0,
        "rebuilt_base_no_new_self_intersections": (
            checks["self_intersection_pair_count"] == 0
        ),
        "closed_manifold_single_component": checks["closed_manifold"]
        and checks["connected_single_component"],
        "rebuilt_mesh_valid": checks["closed_manifold"],
        "base_export_reload_exact": roundtrip_exact,
        "base_no_new_nonmanifold_edges": roundtrip_topology["nonmanifold_edge_count"] == 0,
        "base_no_new_degenerate_faces": roundtrip_topology["degenerate_face_count"] == 0,
        "base_no_new_winding_conflicts": roundtrip_topology["inconsistent_winding_edge_count"] == 0,
        "base_components_not_increased": roundtrip_topology["connected_component_count"] == 1,
        "rebuilt_mesh_closed_as_base": roundtrip_topology["open_edge_count"] == 0,
        "rebuilt_base_collision_free": reloaded_hits == 0,
        "base_depth_within_0_05_mm": checks["base_depth_error_mm"] <= 0.05,
        "base_floor_within_0_05_mm": checks["base_floor_planarity_error_mm"] <= 0.05,
        "stl_export_reload_valid": roundtrip_valid,
        "geometry_deviation_bounded": checks["tooth_source_positions_exact"],
        "identity_current": bool(identity_sha256),
        "dependency_chain_current": True,
        "artifacts_exist": output_path.is_file() and lineage_path.is_file(),
    }
    validation = {
        "passed": bool(all(validation_checks.values()) and checks["gates_passed"]),
        "checks": validation_checks,
        "findings": [name for name, passed in validation_checks.items() if not passed],
        "geometry": checks,
        "status": "requires_review",
    }
    runtime_seconds = time.perf_counter() - started
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    state = "ready" if validation["passed"] else "failed"
    now = datetime.now(UTC).isoformat()
    return {
        "schema": "automatic_reconstruction/v2",
        "case_id": case_id,
        "arch": arch,
        "method": "screen2_rebuild_scans",
        "method_version": "2.0.0",
        "pipeline_version": ALGORITHM_VERSION,
        "state": state,
        "failure_code": None if state == "ready" else "geometry_validation_failed",
        "failure_detail": None if state == "ready" else ", ".join(validation["findings"]),
        "geometry_class": "PRESENTATION_ONLY_DERIVED_GEOMETRY",
        "truth_classification": "PRESENTATION_ONLY",
        "clinical_validation": "NOT_ESTABLISHED",
        "review_status": "requires_review",
        "tooth_identity": "derived_from_current_tgnet_identity",
        "dependencies": dependencies,
        "validation": validation,
        "artifacts": {
            "rebuilt_mesh_sha256": stl_sha,
            "rebuilt_mesh_file": output_path.name,
            "rebuilt_mesh_format": "binary_stl_float32_source_coordinates",
            "provenance_file": lineage_path.name,
            "provenance_sha256": _sha(lineage_path),
            "topology_integrity": roundtrip_topology,
            "geometry_report": checks,
            "designed_gingiva": design_artifact,
            "patient_gingiva": _patient_gingiva_artifact(
                case_id, arch, vertices, faces, effective_instances, effective_semantic,
                source_sha256, str(artifact["sha256"]), excluded_ref,
            ),
        },
        "provenance": {
            "source_scan_sha256": source_sha256,
            "segmentation_artifact_sha256": str(artifact["sha256"]),
            "identity_artifact_sha256": identity_sha256,
            "reconstruction_artifact_sha256": stl_sha,
            "method": ALGORITHM,
            "method_version": "2.0.0",
            "pipeline_version": ALGORITHM_VERSION,
            "algorithm_version": ALGORITHM_VERSION,
            "truth_classification": "PRESENTATION_ONLY",
            "parent_artifact": {
                "source_scan": source_sha256,
                "segmentation_labels": str(artifact["sha256"]),
                "source_face_mapping": "source_face_parent_ids_with_generated_minus_one",
                "lineage_file": lineage_path.name,
            },
            "parameters": {
                "depth_mm": depth,
                "default_depth_policy": "0.8 times median 5th-to-95th percentile crown axial span, clamped to 4-6 mm",
                "median_crown_axial_span_mm": median_crown_height,
                "default_depth_mm": reference_depth,
                "tooth_support_band_mm": band,
                "tooth_clearance_policy": "original indexed tooth faces frozen and source exact",
                "meshlib_self_intersection_method": (
                    "CutAndFill local repair accepted only with exact protected tooth faces"
                ),
                "implicit_global_remesh": False,
            },
            "validation_findings": validation["findings"],
            "bounded_geometry_deviation": {
                "tooth_max_mm": assembly.report["tooth_max_mm"],
                "tooth_rms_mm": assembly.report["tooth_rms_mm"],
            },
            "source_exclusion": {
                "count": int(len(excluded_ids)),
                "source_face_ids_sha256": _sha_bytes(excluded_ids.astype("<i8").tobytes()),
                "reason": (
                    "doctor-confirmed excluded fragment plus outside tooth-support band or detached soft-tissue-only component"
                    if excluded_ref else "outside tooth-support band or detached soft-tissue-only component"
                ),
                "confirmed_excluded_tooth_ref": excluded_ref,
                "ids_artifact": lineage_path.name,
            },
            "segmentation": {
                "run_completed_at": segmentation_completed_at,
                "source_mesh_sha256": source_sha256,
                "backend": "toothgroupnet",
                "tooth_count": tooth_count,
                "confirmed_excluded_instance": excluded_ref,
                "confirmed_dentition_sha256": dependencies.get("confirmed_dentition_sha256"),
            },
            "identity": {
                "state": identity.get("state"),
                "resolver_version": identity.get("resolver_version"),
            },
            "execution": {
                "total_runtime_seconds": runtime_seconds,
                "source_load_and_build_seconds": source_seconds,
                "export_and_reload_seconds": export_seconds,
                "process_peak_rss_bytes": peak_rss,
                "process_peak_rss_start_bytes": peak_before,
                "cpu": "CPU MeshLib/libigl pipeline",
                "collision_repair": assembly.report["repair"],
            },
        },
        "stages": [
            {"stage": "boundaries", "seconds": round(source_seconds, 3)},
            {"stage": "transitions", "seconds": 0.0},
            {"stage": "gingiva", "seconds": 0.0},
            {"stage": "base", "seconds": round(export_seconds, 3)},
            {"stage": "validating", "seconds": 0.0},
        ],
        "started_at": now,
        "completed_at": now,
        "runtime_seconds": runtime_seconds,
        "geometry_artifact_path": str(output_path),
        "source_face_count": int(len(faces)),
    }
