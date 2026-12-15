"""Screen 2 Rebuild Scans: per-arch rebuild of the presentation model around the segmented teeth.

For one arch of the current case this runs, in order, and records what happened:

1. ``boundaries``  — the persisted segmentation run, segmented crowns and derived tooth identity
   must belong to the current upload (exact SHA) and the current preparation;
2. ``transitions`` — smooth cervical margin re-cut on the source surface, with segmentation edge
   cleaning (``engines.reconstruction.cervical_interface`` via ``app.cervical_presentation``);
3. ``gingiva``     — bounded gingiva relaxation on the accepted R14.3 base (MeshLib M7 via
   ``app.gingiva_presentation``); a gate rejection keeps the raw accepted base;
4. ``base``        — the base/gingiva junction is rebuilt as a bounded fillet (MeshLib subdivision
   + bilaplacian fairing, ``engines.reconstruction.base_finishing``); a gate rejection keeps the
   junction as it was;
5. ``validating``  — deterministic software checks over every derived output.

The rebuilt base mesh is persisted as one artifact per arch (binary STL, SHA-256 bound); cervical
and gingiva outputs stay in their existing caches. Geometry is PRESENTATION_ONLY /
DERIVED_GEOMETRY: the segmented teeth, the identity artifact, the source upload and the accepted
base are inputs only and are never written. A READY record is a software validity statement,
never clinical approval.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.reconstruction_store import reconstruction_root

SCHEMA = "automatic_reconstruction/v2"
METHOD = "screen2_rebuild_scans"
METHOD_VERSION = "2.0.0"
S76_PIPELINE_VERSION = "7.6.3"
STAGES: tuple[str, ...] = ("boundaries", "transitions", "gingiva", "base", "validating")
TRUTH_CLASSIFICATION = "PRESENTATION_ONLY"
_SELF_INTERSECTION_TOLERANCE = 0  # derived teeth may not add self-intersections over the crown

_JOBS: dict[tuple[str, str], dict[str, Any]] = {}
_JOBS_GUARD = threading.Lock()
# One arch rebuilds at a time (the derivations are CPU/memory heavy); the other waits.
_HEAVY = threading.Lock()


class ReconstructionInputError(Exception):
    """Required source data is missing or not current; ``code`` is Doctor-safe to map."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def store_dir(case_id: str) -> Path:
    path = reconstruction_root().parent / "automatic_reconstruction" / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(case_id: str, arch: str) -> Path:
    return store_dir(case_id) / f"{arch}.json"


def mesh_path(case_id: str, arch: str, sha256: str) -> Path:
    return store_dir(case_id) / f"{arch}.{sha256[:20]}.rebuilt.stl"


# ------------------------------------------------------------------------------------------
# Dependency chain
# ------------------------------------------------------------------------------------------


_SHA_MEMO: dict[tuple[str, int, int], str] = {}


def _file_sha(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    from app.cervical_presentation import sha256_file

    stat = Path(path).stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _SHA_MEMO:
        _SHA_MEMO[key] = sha256_file(Path(path))
    return _SHA_MEMO[key]


def _upload_sha(path: Path) -> str:
    sha = _file_sha(path)
    if sha is None:
        raise ReconstructionInputError("source_missing", "uploaded scan is missing")
    return sha


def dependencies(
    case_id: str, arch: str, upload_path: Path, artifact: dict[str, Any]
) -> dict[str, Any]:
    """Identity of every input; any change makes an existing rebuild STALE."""
    from app import confirmed_dentition, segmentation_runs, tooth_identity

    upload_sha = _upload_sha(upload_path)
    run = segmentation_runs.load_run(case_id, arch, upload_sha)
    active = ((artifact or {}).get("preparation") or {}).get("active") or {}
    return {
        "upload_sha256": upload_sha,
        "prepared_sha256": active.get("output_sha256"),
        "segmentation_state": run.get("state"),
        "segmentation_completed_at": run.get("completed_at"),
        "segmentation_source_sha256": run.get("source_mesh_sha256"),
        "segmentation_artifact_sha256": _file_sha(segmentation_runs._record_path(case_id, arch)),
        "identity_artifact_sha256": tooth_identity.identity_artifact_sha256(case_id, arch),
        "confirmed_dentition_sha256": _file_sha(confirmed_dentition._path(case_id)),
    }


def _same_inputs(a: dict[str, Any] | None, b: dict[str, Any]) -> bool:
    return bool(a) and all(a.get(k) == b.get(k) for k in b)


def verify_s4_gingiva_binding(result: dict[str, Any], upload_sha: str) -> dict[str, Any]:
    """Bind automatic gingiva geometry to the immutable S4 source-face partition.

    Legacy runs without S4 remain explicitly unverified; a present but broken
    S4 partition cannot silently become the input to a new reconstruction.
    """
    s4 = result.get("gingiva_segmentation")
    if s4 is None:
        return {"state": "unavailable_legacy", "source_face_mapping_verified": False}
    artifact = result.get("segmentation_artifact") or {}
    quality = s4.get("quality") or {}
    mapping = s4.get("source_face_mapping") or {}
    count = s4.get("source_face_count")
    indices = np.asarray(s4.get("source_face_indices") or [], dtype=np.int64)
    path = Path(artifact.get("path") or "")
    if (
        s4.get("schema") != "s4_gingiva_segmentation/v1"
        or s4.get("source_mesh_sha256") != upload_sha
        or artifact.get("source_mesh_sha256") != upload_sha
        or not quality.get("source_face_mapping_exact")
        or not quality.get("source_topology_preserved")
        or mapping.get("status") != "verified_identity"
        or not isinstance(count, int)
        or count <= 0
        or s4.get("mapped_face_count") != count
        or len(indices) != quality.get("gingiva_face_count")
        or (len(indices) and (indices[0] < 0 or indices[-1] >= count))
        or (len(indices) > 1 and np.any(indices[1:] <= indices[:-1]))
        or not path.is_file()
        or _file_sha(path) != artifact.get("sha256")
    ):
        raise ReconstructionInputError(
            "s4_gingiva_mapping_invalid", "S4 gingiva faces are not bound to this source scan"
        )
    with np.load(path, allow_pickle=False) as labels:
        face_ids = labels["source_face_ids"]
        instance = labels["face_instance_labels"]
        semantic = labels["face_semantic_labels"]
        if (
            face_ids.shape != (count,)
            or instance.shape != (count,)
            or semantic.shape != (count,)
            or not np.array_equal(face_ids, np.arange(count))
            or not np.array_equal(np.flatnonzero((instance == 0) & (semantic == 0)), indices)
        ):
            raise ReconstructionInputError(
                "s4_gingiva_mapping_invalid", "S4 labels do not match their source-face partition"
            )
    return {
        "state": "verified",
        "source_face_mapping_verified": True,
        "source_mesh_sha256": upload_sha,
        "labels_sha256": artifact["sha256"],
        "source_face_count": count,
        "observed_gingiva_face_count": len(indices),
        "uncertain_face_count": quality.get("uncertain_face_count"),
        "tooth_gingiva_boundary_edge_count": quality.get("tooth_gingiva_boundary_edge_count"),
        "open_gingiva_edge_count": quality.get("open_gingiva_edge_count"),
        "nonmanifold_gingiva_edge_count": quality.get("nonmanifold_gingiva_edge_count"),
        "original_scan_modified": False,
    }


def _tooth_ref_arch(tooth_ref: Any) -> str | None:
    """Read the arch from either legacy ``upper:instance:N`` or TGNet refs."""
    parts = str(tooth_ref).split(":")
    if len(parts) >= 3 and parts[0] == "tgnet":
        return parts[1] if parts[1] in {"upper", "lower"} else None
    if len(parts) >= 3 and parts[0] in {"upper", "lower"} and parts[1] == "instance":
        return parts[0]
    return None


# ------------------------------------------------------------------------------------------
# Validation (software validity, not clinical approval)
# ------------------------------------------------------------------------------------------


def _self_collisions(vertices: np.ndarray, faces: np.ndarray) -> int | None:
    try:
        import meshlib.mrmeshpy as mr
        from engines.reconstruction import gingiva_presentation as gp

        return int(mr.findSelfCollidingTriangles(gp.to_mesh(vertices, faces)).size())
    except Exception:  # noqa: BLE001 - library unavailable: the check is reported as skipped
        return None


def _base_quality_gates(
    *, final_boundary_edges: int | None, final_self_colliding_triangles: int | None
) -> dict[str, bool]:
    """Accept a rebuilt support base only when the final mesh is closed and collision-free.

    A reduction from an already defective prepared mesh is useful diagnostic evidence, but it is
    not enough to call the delivered base ready for CAD use.
    """
    return {
        "rebuilt_mesh_closed_as_base": final_boundary_edges == 0,
        "rebuilt_base_collision_free": final_self_colliding_triangles == 0,
    }


def check_mesh(vertices: Any, faces: Any) -> dict[str, Any]:
    """Finite, non-empty, valid indices, non-degenerate normals for one triangle mesh."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    result: dict[str, Any] = {
        "non_empty": bool(len(v) >= 3 and len(f) >= 1),
        "finite_vertices": bool(np.isfinite(v).all()),
        "valid_indices": bool(len(f) == 0 or (f.min() >= 0 and f.max() < len(v))),
    }
    if result["non_empty"] and result["finite_vertices"] and result["valid_indices"]:
        cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        norm = np.linalg.norm(cross, axis=1)
        degenerate = float(np.mean(norm <= 1e-12))
        result["degenerate_face_fraction"] = round(degenerate, 6)
        result["valid_normals"] = bool(np.isfinite(norm).all() and degenerate <= 0.01)
    else:
        result["valid_normals"] = False
    result["ok"] = all(
        result[k] for k in ("non_empty", "finite_vertices", "valid_indices", "valid_normals")
    )
    return result


def validate_arch(
    clinical: dict[str, Any],
    cervical: dict[str, Any],
    gingiva: dict[str, Any] | None,
    base: tuple[np.ndarray, dict[str, Any]] | None,
    *,
    upload_sha: str,
    arch: str | None = None,
    segmented_count: int | None = None,
) -> dict[str, Any]:
    """Deterministic checks over the derived teeth and base; ``passed`` gates READY."""
    checks: dict[str, Any] = {}
    clinical_by_ref = {t["tooth_ref"]: t for t in clinical.get("teeth") or []}
    derived = cervical.get("teeth") or []
    checks["source_sha_matches"] = clinical.get("source_sha256") == upload_sha and (
        (cervical.get("provenance") or {}).get("source_sha256") in (None, upload_sha)
    )
    checks["teeth_present"] = bool(derived)
    checks["no_fabricated_teeth"] = all(t["tooth_ref"] in clinical_by_ref for t in derived)
    if arch is not None:
        checks["arch_identity_matches"] = all(
            _tooth_ref_arch(ref) == arch for ref in clinical_by_ref
        )
    if segmented_count is not None:
        checks["segmented_teeth_preserved"] = len(clinical_by_ref) == segmented_count
    per_tooth: dict[str, Any] = {}
    intersections_ok = True
    for tooth in derived:
        mesh = check_mesh(tooth["vertices"], tooth["faces"])
        source = clinical_by_ref.get(tooth["tooth_ref"])
        derived_hits = (
            _self_collisions(
                np.asarray(tooth["vertices"], np.float64), np.asarray(tooth["faces"], np.int64)
            )
            if mesh["ok"]
            else None
        )
        source_hits = (
            _self_collisions(
                np.asarray(source["vertices"], np.float64), np.asarray(source["faces"], np.int64)
            )
            if source is not None and derived_hits is not None
            else None
        )
        if derived_hits is not None and source_hits is not None:
            mesh["self_intersections"] = derived_hits
            mesh["source_self_intersections"] = source_hits
            if derived_hits > source_hits + _SELF_INTERSECTION_TOLERANCE:
                intersections_ok = False
        per_tooth[tooth["tooth_ref"]] = mesh
    checks["tooth_geometry_valid"] = bool(per_tooth) and all(m["ok"] for m in per_tooth.values())
    checks["no_new_self_intersections"] = intersections_ok
    checks["presentation_only"] = (
        cervical.get("presentation_only") is True and cervical.get("clinical_geometry") is False
    )
    if base is None:
        checks["prepared_base_valid"] = False
    else:
        from engines.reconstruction import gingiva_presentation as gp

        base_v, base_f = gp.weld_corners(base[0])
        checks["prepared_base_valid"] = check_mesh(base_v, base_f)["ok"]
    if gingiva is not None:
        checks["gingiva_gates_pass"] = gingiva.get("gates_all_pass") is True
        checks["gingiva_presentation_only"] = (
            gingiva.get("presentation_only") is True and gingiva.get("clinical_geometry") is False
        )
    required = (
        "source_sha_matches",
        "teeth_present",
        "no_fabricated_teeth",
        "tooth_geometry_valid",
        "no_new_self_intersections",
        "presentation_only",
        "prepared_base_valid",
    )
    optional = (
        "gingiva_gates_pass",
        "gingiva_presentation_only",
        "arch_identity_matches",
        "segmented_teeth_preserved",
    )
    passed = all(checks[k] for k in required) and all(checks.get(k, True) for k in optional)
    return {"passed": bool(passed), "checks": checks, "teeth": per_tooth}


def _validation_failure_detail(validation: dict[str, Any]) -> str:
    """Short, evidence-based explanation kept with a FAILED rebuild record."""
    findings = validation.get("findings") or []
    teeth = validation.get("teeth") or {}
    details: list[str] = []
    if "no_new_self_intersections" in findings:
        added = [
            item
            for item in teeth.values()
            if int(item.get("self_intersections") or 0)
            > int(item.get("source_self_intersections") or 0)
        ]
        pairs = sum(
            int(item.get("self_intersections") or 0)
            - int(item.get("source_self_intersections") or 0)
            for item in added
        )
        details.append(
            f"Cervical tooth derivation added {pairs} self-intersection reports across "
            f"{len(added)} tooth surfaces."
        )
    if "arch_identity_matches" in findings:
        details.append("One or more segmented tooth references do not identify the requested arch.")
    other = [
        str(name).replace("_", " ")
        for name in findings
        if name not in {"no_new_self_intersections", "arch_identity_matches"}
    ]
    if other:
        details.append("Failed checks: " + ", ".join(other) + ".")
    return " ".join(details) or "The rebuild failed one or more geometry checks."


def _geometry_safety_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Separate software READY state from collision-free and clinical claims.

    Legacy records call a MeshLib triangle-pair count ``self_colliding_triangles``.
    Prefer the explicit pair diagnostics on new records and label the legacy fallback.
    """
    if record.get("pipeline_version") == S76_PIPELINE_VERSION:
        geometry = (record.get("validation") or {}).get("geometry") or {}
        pair_count = geometry.get("self_intersection_pair_count")
        collision_counts = geometry.get("intersection_class_counts") or {}
        topology = geometry.get("topology") or {}
        return {
            "readiness_scope": "software_integrity_checks_only",
            "self_intersection_state": (
                "intersections_detected"
                if pair_count is not None and pair_count > 0
                else "none_reported"
                if pair_count == 0
                else "not_measured"
            ),
            "self_intersection_triangle_pair_count": pair_count,
            "counter_source": "MeshLib.findSelfCollidingTriangles(touchIsIntersection=false)",
            "self_intersection_free": pair_count == 0 if pair_count is not None else None,
            "intercomponent_collision_state": (
                "none_reported"
                if collision_counts and not any(collision_counts.values())
                else "intersections_detected"
                if collision_counts
                else "not_measured"
            ),
            "intercomponent_collision_counts": collision_counts,
            "watertight_topology": topology.get("watertight_topology"),
            "clinical_validation": record.get("clinical_validation") or "NOT_ESTABLISHED",
            "clinical_approval": "NOT_ESTABLISHED",
        }
    provenance = record.get("provenance") or {}
    finishing = provenance.get("base_finishing") or {}
    metrics = finishing.get("metrics") or {}
    pair_reports = metrics.get("self_intersection_pair_diagnostics") or {}
    finished_report = pair_reports.get("finished") or {}
    pair_count = finished_report.get("triangle_pair_count")
    counter_source = "self_intersection_pair_diagnostics.finished"
    if pair_count is None:
        legacy = metrics.get("self_colliding_triangles") or {}
        pair_count = legacy.get("finished")
        counter_source = "self_colliding_triangles.finished (legacy pair-count field)"
    try:
        pair_count = int(pair_count) if pair_count is not None else None
    except (TypeError, ValueError):
        pair_count = None
    topology = (record.get("artifacts") or {}).get("topology_integrity") or {}
    watertight = (topology.get("rebuilt") or {}).get("watertight_topology")
    if watertight is None and "rebuilt_base_not_watertight" in (
        record.get("validation", {}).get("findings") or []
    ):
        watertight = False
    return {
        "readiness_scope": "software_integrity_checks_only",
        "self_intersection_state": (
            "intersections_detected"
            if pair_count is not None and pair_count > 0
            else "none_reported"
            if pair_count == 0
            else "not_measured"
        ),
        "self_intersection_triangle_pair_count": pair_count,
        "counter_source": counter_source if pair_count is not None else None,
        "self_intersection_free": pair_count == 0 if pair_count is not None else None,
        "intercomponent_collision_state": "not_measured",
        "watertight_topology": watertight,
        "clinical_validation": record.get("clinical_validation") or "NOT_ESTABLISHED",
        "clinical_approval": "NOT_ESTABLISHED",
    }


def _s76_refresh_required(record: dict[str, Any]) -> bool:
    """Do not reuse an older TGNet rebuild after the S7.6 production switch.

    Method version stays stable for non-TGNet and legacy workflows. TGNet records are source-bound
    to the pipeline version separately, so an older ready artifact becomes stale without being
    deleted or overwritten; Automatic mode can then build and persist the S7.6 result.
    """
    provenance = record.get("provenance") or {}
    segmentation = provenance.get("segmentation") or {}
    return (
        segmentation.get("backend") == "toothgroupnet"
        and record.get("pipeline_version") != S76_PIPELINE_VERSION
    )


# ------------------------------------------------------------------------------------------
# Rebuilt base mesh
# ------------------------------------------------------------------------------------------


def _gingiva_positions(gingiva: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if not gingiva or "moved_indices_b64" not in gingiva:
        return None
    from app.gingiva_presentation import decode_positions

    return decode_positions(gingiva)


def _stl_bytes(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    import trimesh

    buffer = io.BytesIO()
    trimesh.Trimesh(vertices, faces, process=False).export(buffer, file_type="stl")
    return buffer.getvalue()


def rebuild_base(
    case_id: str,
    arch: str,
    upload_path: Path,
    base: tuple[np.ndarray, dict[str, Any]],
    clinical: dict[str, Any],
    cervical: dict[str, Any],
    gingiva: dict[str, Any] | None,
) -> dict[str, Any]:
    """Base with M7 positions and the finished junction; falls back to the junction as it was."""
    from engines.reconstruction import base_finishing as bf
    from engines.reconstruction import gingiva_presentation as gp
    from engines.reconstruction.mesh_integrity import (
        audit_mesh,
        binary_stl_roundtrip_exact,
        close_tiny_supported_boundaries,
    )

    from app import gingiva_presentation as gpres

    corners = base[0]
    base_v, base_f = gp.weld_corners(corners)
    positions = _gingiva_positions(gingiva)
    with_gingiva = base_v.copy()
    if positions is not None:
        with_gingiva[np.asarray(positions[0], np.int64)] = np.asarray(positions[1], np.float64)
    finishing: dict[str, Any]
    vertices, faces = with_gingiva, base_f
    try:
        import trimesh

        source = trimesh.load(str(upload_path), force="mesh")
        result = bf.finish_base(
            corners,
            positions,
            gpres._tooth_sets(clinical, cervical),
            source,
            bf.params_for_arch(arch),
        )
        finishing = {
            "algorithm": bf.ALGORITHM,
            "algorithm_version": bf.ALGORITHM_VERSION,
            "parameters": result["parameters"],
            "metrics": result["metrics"],
            "gates": result["gates"],
            "applied": bool(result["gates_all_pass"]),
        }
        if result["gates_all_pass"]:
            vertices, faces = result["vertices"], result["faces"]
        else:
            finishing["reason"] = "gates_rejected_junction_kept"
    except Exception as exc:  # noqa: BLE001 - the junction stays as accepted; recorded honestly
        finishing = {
            "algorithm": bf.ALGORITHM,
            "algorithm_version": bf.ALGORITHM_VERSION,
            "parameters": dict(bf.params_for_arch(arch).__dict__),
            "applied": False,
            "reason": f"not_applicable:{type(exc).__name__}",
        }
    before_integrity = audit_mesh(base_v, base_f)
    pre_closure_hits = (
        (finishing.get("metrics") or {}).get("self_colliding_triangles", {}).get("finished")
        if finishing["applied"]
        else _self_collisions(vertices, faces)
    )
    vertices_before_closure, faces_before_closure = vertices, faces
    tooth_meshes = [
        (
            np.asarray(tooth["vertices"], dtype=np.float64),
            np.asarray(tooth["faces"], dtype=np.int64),
        )
        for tooth in clinical.get("teeth") or []
        if tooth.get("vertices") and tooth.get("faces")
    ]
    vertices, faces, closure = close_tiny_supported_boundaries(vertices, faces, tooth_meshes)
    if closure["generated_face_count"]:
        closure_hits = _self_collisions(vertices, faces)
        if pre_closure_hits is None or closure_hits is None or closure_hits > pre_closure_hits:
            vertices, faces = vertices_before_closure, faces_before_closure
            closure["generated_center_vertices"] = []
            closure["generated_vertex_source_ids"] = []
            closure["generated_face_ids"] = []
            closure["loop_metrics"] = []
            closure["filled_loop_count"] = 0
            closure["generated_face_count"] = 0
            closure["rejected_loop_reasons"] = ["self_intersections_increased_or_unavailable"]
        else:
            closure["self_intersections_before"] = pre_closure_hits
            closure["self_intersections_after"] = closure_hits
    after_integrity = audit_mesh(vertices, faces)
    blob = _stl_bytes(vertices, faces)
    export_roundtrip_exact = binary_stl_roundtrip_exact(blob, vertices[faces])
    sha = hashlib.sha256(blob).hexdigest()
    path = mesh_path(case_id, arch, sha)
    if not path.is_file():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(path)
    m7_mag = np.linalg.norm(with_gingiva - base_v, axis=1)
    deviation = {
        "gingiva_max_mm": round(float(m7_mag.max()) if len(m7_mag) else 0.0, 4),
        "gingiva_limit_mm": gp.MAX_MOVE_MM,
        "base_finish_max_mm": (
            (finishing.get("metrics") or {}).get("displacement_mm", {}).get("max", 0.0)
        )
        if finishing["applied"]
        else 0.0,
        "base_finish_gingiva_band_max_mm": (finishing.get("metrics") or {})
        .get("displacement_mm", {})
        .get("source_band_max", 0.0)
        if finishing["applied"]
        else 0.0,
        "base_finish_limits_mm": {
            "gingiva_band": bf.DEFAULT_PARAMS.max_move_mm,
            "generated_wall": bf.DEFAULT_PARAMS.max_wall_move_mm,
            "outward": bf.DEFAULT_PARAMS.max_outward_mm,
        },
    }
    base_hits = _self_collisions(base_v, base_f)
    rebuilt_hits = _self_collisions(vertices, faces)
    return {
        "sha256": sha,
        "path": path,
        "vertices": vertices,
        "faces": faces,
        "finishing": finishing,
        "deviation": deviation,
        "mesh_check": check_mesh(vertices, faces),
        "boundary_edges": [
            before_integrity["open_edge_count"],
            after_integrity["open_edge_count"],
        ],
        "topology_integrity": {
            "prepared": before_integrity,
            "rebuilt": after_integrity,
            "small_boundary_closure": closure,
            "export_reload_exact_ordered_triangles": export_roundtrip_exact,
            "source_geometry_modified": False,
            "rebuilt_base_is_derived_geometry": True,
        },
        "self_intersections": {"prepared_base": base_hits, "rebuilt": rebuilt_hits},
    }


# ------------------------------------------------------------------------------------------
# Job orchestration
# ------------------------------------------------------------------------------------------


def _set_job(case_id: str, arch: str, **fields: Any) -> None:
    with _JOBS_GUARD:
        job = _JOBS.setdefault((case_id, arch), {})
        job.update(fields)


def _write_record(case_id: str, arch: str, record: dict[str, Any]) -> None:
    path = _record_path(case_id, arch)
    if path.is_file():
        previous = path.read_bytes()
        previous_sha = hashlib.sha256(previous).hexdigest()
        history = store_dir(case_id) / "history"
        history.mkdir(parents=True, exist_ok=True)
        archived = history / f"{arch}.{previous_sha}.json"
        if not archived.exists():
            archived.write_bytes(previous)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str))
    tmp.replace(path)


def _load_record(case_id: str, arch: str) -> dict[str, Any] | None:
    path = _record_path(case_id, arch)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if record.get("schema") == SCHEMA else None


def run_arch(
    case_id: str, arch: str, upload_path: Path, artifact: dict[str, Any]
) -> dict[str, Any]:
    """Run the five stages synchronously and persist the record (READY or FAILED)."""
    from engines.reconstruction import cervical_interface as ci
    from engines.reconstruction import gingiva_presentation as gp

    from app import cervical_presentation as cp
    from app import gingiva_presentation as gpres
    from app import segmentation_runs, tooth_identity

    started = time.monotonic()
    stage_log: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "case_id": case_id,
        "arch": arch,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "started_at": datetime.now(UTC).isoformat(),
        "geometry_class": "PRESENTATION_ONLY_DERIVED_GEOMETRY",
        "truth_classification": TRUTH_CLASSIFICATION,
        "clinical_validation": "NOT_ESTABLISHED",
        "tooth_identity": "not_derived_by_reconstruction",
    }

    def stage(name: str) -> None:
        if stage_log:
            stage_log[-1]["seconds"] = round(time.monotonic() - stage_log[-1]["_t"], 3)
        stage_log.append({"stage": name, "_t": time.monotonic()})
        _set_job(case_id, arch, state="reconstructing", stage=name)

    def persist() -> dict[str, Any]:
        if stage_log and "_t" in stage_log[-1]:
            stage_log[-1]["seconds"] = round(time.monotonic() - stage_log[-1]["_t"], 3)
        for entry in stage_log:
            entry.pop("_t", None)
        record["stages"] = stage_log
        record["completed_at"] = datetime.now(UTC).isoformat()
        record["runtime_seconds"] = round(time.monotonic() - started, 3)
        _write_record(case_id, arch, record)
        with _JOBS_GUARD:
            _JOBS.pop((case_id, arch), None)
        return record

    try:
        stage("boundaries")
        upload_sha = _upload_sha(upload_path)
        run = segmentation_runs.load_run(case_id, arch, upload_sha)
        if run.get("state") != "ready":
            raise ReconstructionInputError(
                "segmentation_not_current",
                f"segmentation run is {run.get('state')} for this upload",
            )
        result = run.get("result") or {}
        if result.get("source_mesh_sha256") != upload_sha:
            raise ReconstructionInputError(
                "segmentation_other_scan", "segmentation belongs to another scan"
            )
        s4_gingiva = verify_s4_gingiva_binding(result, upload_sha)
        identity = tooth_identity.derive_identity(case_id, arch, upload_path, upload_sha)
        if (
            identity.get("state") != "derived"
            or identity.get("source_mesh_sha256") != upload_sha
            or identity.get("segmentation_completed_at") != run.get("completed_at")
        ):
            raise ReconstructionInputError(
                "identity_not_current", "tooth identity is not derived for this segmentation"
            )
        deps = dependencies(case_id, arch, upload_path, artifact)
        record["dependencies"] = deps
        if not deps["identity_artifact_sha256"] or not deps["segmentation_artifact_sha256"]:
            raise ReconstructionInputError(
                "identity_not_current", "segmentation or identity artifact is missing"
            )

        if result.get("backend") == "toothgroupnet":
            stage("transitions")
            stage("gingiva")
            stage("base")
            from app.screen2_s76_assembly import build_s76_arch_result

            rebuilt = build_s76_arch_result(
                case_id=case_id,
                arch=arch,
                upload_path=upload_path,
                source_sha256=upload_sha,
                segmentation_result=result,
                segmentation_completed_at=run.get("completed_at"),
                identity=identity,
                identity_sha256=str(deps["identity_artifact_sha256"]),
                dependencies=deps,
            )
            stage("validating")
            after = dependencies(case_id, arch, upload_path, artifact)
            dependency_current = _same_inputs(deps, after)
            rebuilt["validation"]["checks"]["dependency_chain_current"] = dependency_current
            if not dependency_current:
                rebuilt["validation"]["passed"] = False
                rebuilt["validation"]["findings"].append("dependency_chain_current")
                rebuilt["state"] = "failed"
                rebuilt["failure_code"] = "stale_inputs_during_rebuild"
                rebuilt["failure_detail"] = (
                    "Screen 2 inputs changed while reconstruction was running"
                )
            started_at = record["started_at"]
            record.update(rebuilt)
            record["started_at"] = started_at
            record["dependencies"] = deps
            record["method_version"] = METHOD_VERSION
            record["pipeline_version"] = S76_PIPELINE_VERSION
            record["provenance"]["s4_gingiva_binding"] = s4_gingiva
            return persist()

        clinical = cp._load_clinical(case_id, arch)
        if clinical is None or not clinical.get("teeth"):
            raise ReconstructionInputError(
                "segmented_teeth_missing", "segmented teeth were not persisted"
            )
        if clinical.get("source_sha256") != upload_sha:
            raise ReconstructionInputError(
                "segmented_teeth_stale", "segmented teeth belong to another upload"
            )
        base = gpres.served_base(artifact)
        if base is None:
            raise ReconstructionInputError(
                "prepared_base_missing", "no accepted R14.3 prepared base"
            )

        stage("transitions")
        cervical = cp.load_presentation(case_id, arch, upload_path)
        if cervical is None or not cervical.get("teeth"):
            raise ReconstructionInputError(
                "transitions_failed", "no cervical transition could be derived"
            )

        stage("gingiva")
        gingiva = gpres.presentation_for_base(case_id, arch, upload_path, base[0], base[1])

        stage("base")
        rebuilt = rebuild_base(case_id, arch, upload_path, base, clinical, cervical, gingiva)

        stage("validating")
        segmented_count = len(result.get("tooth_instances") or []) or None
        validation = validate_arch(
            clinical,
            cervical,
            gingiva,
            base,
            upload_sha=upload_sha,
            arch=arch,
            segmented_count=segmented_count,
        )
        checks = validation["checks"]
        after = dependencies(case_id, arch, upload_path, artifact)
        checks["dependency_chain_current"] = _same_inputs(deps, after)
        cervical_cache = (
            cp.store_dir(case_id) / f"{arch}.{cervical.get('cache_key')}.presentation.json.gz"
        )
        checks["artifacts_exist"] = (
            cervical_cache.is_file()
            and rebuilt["path"].is_file()
            and (
                gingiva is None
                or (
                    gpres.store_dir(case_id) / f"{arch}.{gingiva.get('cache_key')}.gingiva.json.gz"
                ).is_file()
            )
        )
        checks["segmentation_bound_to_upload"] = result.get("source_mesh_sha256") == upload_sha
        checks["s4_gingiva_bound_when_present"] = (
            s4_gingiva["state"] == "verified" or s4_gingiva["state"] == "unavailable_legacy"
        )
        checks["identity_current"] = (
            identity.get("state") == "derived"
            and identity.get("source_mesh_sha256") == upload_sha
            and identity.get("arch") == arch
        )
        checks["rebuilt_mesh_valid"] = rebuilt["mesh_check"]["ok"]
        topology = rebuilt["topology_integrity"]
        prepared_topology = topology["prepared"]
        rebuilt_topology = topology["rebuilt"]
        checks["base_export_reload_exact"] = topology["export_reload_exact_ordered_triangles"]
        checks["base_no_new_nonmanifold_edges"] = (
            rebuilt_topology["nonmanifold_edge_count"]
            <= prepared_topology["nonmanifold_edge_count"]
        )
        checks["base_no_new_degenerate_faces"] = (
            rebuilt_topology["degenerate_face_count"] <= prepared_topology["degenerate_face_count"]
        )
        checks["base_no_new_winding_conflicts"] = (
            rebuilt_topology["inconsistent_winding_edge_count"]
            <= prepared_topology["inconsistent_winding_edge_count"]
        )
        checks["base_components_not_increased"] = (
            rebuilt_topology["connected_component_count"]
            <= prepared_topology["connected_component_count"]
        )
        base_hits = rebuilt["self_intersections"]["prepared_base"]
        rebuilt_hits = rebuilt["self_intersections"]["rebuilt"]
        checks.update(
            _base_quality_gates(
                final_boundary_edges=int(rebuilt["boundary_edges"][1]),
                final_self_colliding_triangles=(
                    int(rebuilt_hits) if rebuilt_hits is not None else None
                ),
            )
        )
        finishing = rebuilt["finishing"]
        checks["rebuilt_base_no_new_self_intersections"] = (
            True
            if base_hits is None or rebuilt_hits is None
            else (
                finishing["gates"]["no_new_self_intersections"]
                if finishing["applied"]
                else rebuilt_hits <= base_hits
            )
        )
        checks["teeth_and_cervical_zone_unchanged"] = (
            finishing["gates"]["teeth_floor_and_outside_unchanged"]
            if finishing["applied"]
            else True
        )
        dev = rebuilt["deviation"]
        limits = dev["base_finish_limits_mm"]
        checks["geometry_deviation_bounded"] = (
            dev["gingiva_max_mm"] <= dev["gingiva_limit_mm"] + 1e-6
            and dev["base_finish_gingiva_band_max_mm"] <= limits["gingiva_band"] + 1e-6
            and dev["base_finish_max_mm"] <= limits["generated_wall"] + 1e-6
        )
        for name in (
            "dependency_chain_current",
            "artifacts_exist",
            "segmentation_bound_to_upload",
            "s4_gingiva_bound_when_present",
            "identity_current",
            "rebuilt_mesh_valid",
            "base_export_reload_exact",
            "base_no_new_nonmanifold_edges",
            "base_no_new_degenerate_faces",
            "base_no_new_winding_conflicts",
            "base_components_not_increased",
            "rebuilt_mesh_closed_as_base",
            "rebuilt_base_collision_free",
            "rebuilt_base_no_new_self_intersections",
            "teeth_and_cervical_zone_unchanged",
            "geometry_deviation_bounded",
        ):
            validation["passed"] = bool(validation["passed"] and checks[name])
        validation["findings"] = [name for name, ok in checks.items() if ok is False]
        if not gingiva:
            validation["findings"].append("gingiva_relaxation_not_applied")
        if not finishing["applied"]:
            validation["findings"].append(f"base_finishing_not_applied:{finishing.get('reason')}")
        if s4_gingiva["state"] == "unavailable_legacy":
            validation["findings"].append("s4_source_partition_unavailable_in_legacy_run")
        if not rebuilt_topology["watertight_topology"]:
            validation["findings"].append("rebuilt_base_not_watertight")
        if rebuilt_hits is None:
            validation["findings"].append("rebuilt_base_collision_check_unavailable")
        elif rebuilt_hits > 0:
            validation["findings"].append(f"rebuilt_base_self_collisions:{int(rebuilt_hits)}")
        if int(rebuilt["boundary_edges"][1]) > 0:
            validation["findings"].append(
                f"rebuilt_base_open_edges:{int(rebuilt['boundary_edges'][1])}"
            )
        if not validation["passed"]:
            record["failure_detail"] = _validation_failure_detail(validation)
        stage_log[-1]["seconds"] = round(time.monotonic() - stage_log[-1]["_t"], 3)
        record.update(
            {
                "state": "ready" if validation["passed"] else "failed",
                "failure_code": None if validation["passed"] else "validation_failed",
                "validation": validation,
                "artifacts": {
                    "rebuilt_mesh_sha256": rebuilt["sha256"],
                    "rebuilt_mesh_file": rebuilt["path"].name,
                    "rebuilt_mesh_format": "binary_stl_float32_source_coordinates",
                    "topology_integrity": topology,
                },
                "provenance": {
                    "source_scan_sha256": upload_sha,
                    "segmentation_artifact_sha256": deps["segmentation_artifact_sha256"],
                    "identity_artifact_sha256": deps["identity_artifact_sha256"],
                    "reconstruction_artifact_sha256": rebuilt["sha256"],
                    "method": METHOD,
                    "method_version": METHOD_VERSION,
                    "truth_classification": TRUTH_CLASSIFICATION,
                    "parent_artifact": {
                        "prepared_base": f"prepared_active:{base[1].get('output_sha256')}",
                        "segmentation_run": f"segmentation_run:{case_id}:{arch}",
                        "tooth_identity": f"derived_tooth_identity:{case_id}:{arch}",
                    },
                    "parameters": {
                        "transitions": {"algorithm_version": ci.ALGORITHM_VERSION},
                        "gingiva": (gingiva or {}).get("provenance", {}).get("parameters"),
                        "base_finishing": finishing["parameters"],
                    },
                    "validation_findings": validation["findings"],
                    "bounded_geometry_deviation": dev,
                    "segmentation": {
                        "run_completed_at": run.get("completed_at"),
                        "source_mesh_sha256": result.get("source_mesh_sha256"),
                        "backend": result.get("backend"),
                        "source_kind": result.get("source_kind"),
                        "model_name": result.get("model_name"),
                        "model_version": result.get("model_version"),
                        "tooth_count": len(clinical["teeth"]),
                    },
                    "s4_gingiva": s4_gingiva,
                    "identity": {
                        "resolver_version": identity.get("resolver_version"),
                        "state": identity.get("state"),
                    },
                    "prepared_base": {
                        "output_sha256": base[1].get("output_sha256"),
                        "algorithm": base[1].get("base_algorithm"),
                        "frame": base[1].get("frame"),
                    },
                    "transitions": {
                        "algorithm": ci.ALGORITHM,
                        "algorithm_version": ci.ALGORITHM_VERSION,
                        "cache_key": cervical.get("cache_key"),
                        "teeth": len(cervical["teeth"]),
                    },
                    "gingiva": (
                        {
                            "algorithm": gp.ALGORITHM,
                            "algorithm_version": gp.ALGORITHM_VERSION,
                            "cache_key": gingiva.get("cache_key"),
                            "moved_count": gingiva.get("moved_count"),
                            "applied": True,
                        }
                        if gingiva is not None
                        else {
                            "applied": False,
                            "reason": "gates_rejected_or_unavailable_raw_base_kept",
                        }
                    ),
                    "base_finishing": {
                        key: finishing.get(key)
                        for key in (
                            "algorithm",
                            "algorithm_version",
                            "applied",
                            "reason",
                            "metrics",
                        )
                        if key in finishing
                    },
                },
            }
        )
    except ReconstructionInputError as exc:
        record.update({"state": "failed", "failure_code": exc.code, "failure_detail": str(exc)})
    except Exception as exc:  # noqa: BLE001 - any engine failure is a recoverable FAILED arch
        record.update(
            {"state": "failed", "failure_code": "engine_error", "failure_detail": repr(exc)}
        )
    if "dependencies" not in record:
        try:
            record["dependencies"] = dependencies(case_id, arch, upload_path, artifact)
        except Exception:  # noqa: BLE001 - inputs unreadable: the FAILED record has no binding
            record["dependencies"] = {}
    return persist()


def _worker(case_id: str, arch: str, upload_path: Path, artifact: dict[str, Any]) -> None:
    try:
        with _HEAVY:
            run_arch(case_id, arch, upload_path, artifact)
    finally:
        with _JOBS_GUARD:
            _JOBS.pop((case_id, arch), None)


def status(
    case_id: str, arch: str, upload_path: Path | None, artifact: dict[str, Any] | None
) -> dict[str, Any]:
    """``none`` / ``preparing`` / ``reconstructing`` / ``ready`` / ``failed`` / ``stale``."""
    base = {"schema": SCHEMA, "arch": arch, "planning_ready": True}
    with _JOBS_GUARD:
        job = dict(_JOBS.get((case_id, arch)) or {})
    if job:
        return {**base, "state": job.get("state", "preparing"), "stage": job.get("stage")}
    record = _load_record(case_id, arch)
    if record is None:
        return {**base, "state": "none", "stage": None}
    if upload_path is None or artifact is None:
        return {**base, "state": "stale", "stage": None, "reason": "source_missing"}
    try:
        current = dependencies(case_id, arch, upload_path, artifact)
    except ReconstructionInputError:
        return {**base, "state": "stale", "stage": None, "reason": "source_missing"}
    if not _same_inputs(record.get("dependencies"), current):
        return {**base, "state": "stale", "stage": None, "reason": "inputs_changed"}
    if _s76_refresh_required(record):
        return {
            **base,
            "state": "stale",
            "stage": None,
            "reason": "pipeline_version_changed",
        }
    artifacts = record.get("artifacts") or {}
    if record.get("state") == "ready":
        sha = artifacts.get("rebuilt_mesh_sha256")
        if not sha or _file_sha(mesh_path(case_id, arch, sha)) != sha:
            return {**base, "state": "stale", "stage": None, "reason": "artifact_missing"}
        # Older READY records only required “no worse than the prepared base”. Re-evaluate
        # their stored final geometry evidence so inherited open edges/collisions cannot keep
        # advertising an unfinished base as ready. This does not rewrite the record or mesh.
        validation = record.get("validation") or {}
        checks = validation.get("checks") or {}
        if "rebuilt_base_collision_free" not in checks:
            metrics = ((record.get("provenance") or {}).get("base_finishing") or {}).get(
                "metrics"
            ) or {}
            collision_counts = metrics.get("self_colliding_triangles") or {}
            edges = metrics.get("boundary_edges")
            final_edges = int(edges[-1]) if isinstance(edges, list) and edges else None
            collisions = collision_counts.get("finished")
            if final_edges is not None or collisions is not None:
                quality = _base_quality_gates(
                    final_boundary_edges=final_edges,
                    final_self_colliding_triangles=(
                        int(collisions) if collisions is not None else None
                    ),
                )
                if not all(quality.values()):
                    details = []
                    if final_edges is None:
                        details.append("final open-edge count unavailable")
                    elif final_edges:
                        details.append(f"{final_edges} open boundary edges")
                    if collisions is None:
                        details.append("final self-collision count unavailable")
                    elif collisions:
                        details.append(f"{collisions} self-colliding triangles")
                    return {
                        **base,
                        "state": "failed",
                        "stage": None,
                        "failure_code": "base_quality_gate_failed",
                        "failure_detail": "; ".join(details),
                        "validation": validation,
                        "geometry_safety": _geometry_safety_summary(record),
                        "reason": "base_quality_gate_failed",
                    }
    return {
        **base,
        "state": record["state"],
        "stage": None,
        "failure_code": record.get("failure_code"),
        "failure_detail": record.get("failure_detail"),
        "completed_at": record.get("completed_at"),
        "stages": record.get("stages"),
        "validation": record.get("validation"),
        "provenance": record.get("provenance"),
        "artifacts": artifacts,
        "dependencies": record.get("dependencies"),
        "geometry_class": record.get("geometry_class"),
        "truth_classification": record.get("truth_classification"),
        "clinical_validation": record.get("clinical_validation"),
        "geometry_safety": _geometry_safety_summary(record),
        "planning_ready": True,
        "planning_source": "patient_segmentation_and_derived_context",
        "tooth_identity": record.get("tooth_identity"),
        "pipeline_version": record.get("pipeline_version"),
        "review_status": record.get("review_status"),
    }


def rebuilt_mesh(
    case_id: str, arch: str, upload_path: Path | None, artifact: dict[str, Any] | None
) -> tuple[Path, str] | None:
    """Path + SHA of the current READY rebuilt mesh, or ``None`` (never a stale artifact)."""
    current = status(case_id, arch, upload_path, artifact)
    if current["state"] != "ready":
        return None
    sha = (current.get("artifacts") or {}).get("rebuilt_mesh_sha256")
    return (mesh_path(case_id, arch, sha), sha) if sha else None


def start(
    case_id: str, arch: str, upload_path: Path, artifact: dict[str, Any], *, force: bool = False
) -> dict[str, Any]:
    """Start (or join) the arch's rebuild; a current READY record is reused unless forced."""
    current = status(case_id, arch, upload_path, artifact)
    if current["state"] in {"preparing", "reconstructing"}:
        return current
    if current["state"] == "ready" and not force:
        return current
    with _JOBS_GUARD:
        if (case_id, arch) in _JOBS:
            return {"schema": SCHEMA, "arch": arch, **_JOBS[(case_id, arch)]}
        _JOBS[(case_id, arch)] = {"state": "preparing", "stage": None}
    thread = threading.Thread(
        target=_worker,
        args=(case_id, arch, Path(upload_path), artifact),
        name=f"auto-reconstruction-{arch}",
        daemon=True,
    )
    thread.start()
    return {"schema": SCHEMA, "arch": arch, "state": "preparing", "stage": None}


def clear(case_id: str) -> None:
    for pattern in ("*.json", "*.rebuilt.stl"):
        for path in store_dir(case_id).glob(pattern):
            path.unlink(missing_ok=True)
