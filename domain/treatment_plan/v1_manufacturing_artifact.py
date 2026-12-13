"""Manufacturing artifact and export foundation.

An artifact is derived from a stored preparation. A shell the kernel builds is
DERIVED_GEOMETRY. Export writes that mesh as STL and refuses stale, invalid,
or presentation geometry. Reopen is recorded for a later comparison. It is
not implemented here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import trimesh

from domain.treatment_plan.v1_manufacturing_prep import ManufacturingPrepError, _actor
from engines.geometry.production_geometry.adapter import get_production_geometry_adapter
from engines.geometry.production_geometry.types import MeshBuffers

CONTRACT_VERSION = "v1-manufacturing-artifact-1"
EXPORTER_ID = "v1_stl_export"
EXPORTER_VERSION = "1"
_SAMPLE_LIMIT = 32


class ManufacturingArtifactError(ManufacturingPrepError):
    """An artifact or export cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _digest(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "reason": reason,
        "value": None,
        "fabricated": False,
        "clinical_fact": False,
        "clinical_limit": False,
        "manufacturable": False,
        "printable": False,
    }


def _active_preparation(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    wanted = payload.get("preparation_id") or document.get("active_preparation_id")
    found = next(
        (
            item
            for item in document.get("preparations") or []
            if item.get("preparation_id") == wanted
        ),
        None,
    )
    if not isinstance(found, dict):
        raise ManufacturingArtifactError("No manufacturing preparation is available.")
    return found


def _require_current(
    document: dict[str, Any],
    preparation: dict[str, Any],
    context: dict[str, Any],
) -> None:
    if document.get("freshness") == "stale":
        raise ManufacturingArtifactError("The preparation is stale. No artifact was stored.")
    from domain.treatment_plan.v1_manufacturing_prep import _binding

    arch = str((preparation.get("binding") or {}).get("arch") or "upper")
    if preparation.get("binding") != _binding(context, arch):
        raise ManufacturingArtifactError("The preparation no longer matches its source.")


def payload_sha(
    context: dict[str, Any],
    preparation: dict[str, Any],
    expected: str | None,
) -> str | None:
    binding = preparation.get("binding") or {}
    actual = binding.get("source_sha256")
    if expected is not None and expected != actual:
        raise ManufacturingArtifactError("The source hash does not match. No artifact was stored.")
    return actual


def _mesh(vertices: list, faces: list) -> MeshBuffers:
    cleaned_vertices = []
    for point in vertices:
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            raise ManufacturingArtifactError("A vertex is incomplete.")
        coords = [float(item) for item in point[:3]]
        if not all(math.isfinite(item) for item in coords):
            raise ManufacturingArtifactError("A vertex is not finite.")
        cleaned_vertices.append(tuple(coords))
    cleaned_faces = []
    count = len(cleaned_vertices)
    for face in faces:
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            raise ManufacturingArtifactError("A face is incomplete.")
        indexes = [int(item) for item in face[:3]]
        if any(index < 0 or index >= count for index in indexes):
            raise ManufacturingArtifactError("A face references a missing vertex.")
        cleaned_faces.append(tuple(indexes))
    if not cleaned_vertices or not cleaned_faces:
        raise ManufacturingArtifactError("Stage geometry is empty.")
    return MeshBuffers(vertices=tuple(cleaned_vertices), faces=tuple(cleaned_faces))


def _arrays(payload: dict[str, Any]) -> MeshBuffers | None:
    if str(payload.get("geometry_role") or "") == "PRESENTATION_ONLY":
        raise ManufacturingArtifactError("Presentation geometry is excluded from manufacturing.")
    vertices = payload.get("vertices")
    faces = payload.get("faces")
    if vertices is None and faces is None:
        return None
    if not isinstance(vertices, list) or not isinstance(faces, list):
        raise ManufacturingArtifactError("Stage geometry must include vertices and faces.")
    return _mesh(vertices, faces)


def _trimline(payload: dict[str, Any]) -> dict[str, Any]:
    curve = payload.get("trimline")
    gingival = payload.get("gingival") if isinstance(payload.get("gingival"), dict) else None
    if curve and gingival is None:
        raise ManufacturingArtifactError("A trimline needs gingival geometry. None was fabricated.")
    if gingival is None or not curve:
        return _unavailable("No reviewed gingival surface is stored.")
    role = str(gingival.get("role") or "")
    truth = str(gingival.get("truth_state") or "NOT_AVAILABLE")
    if role == "PRESENTATION_ONLY" or truth in {"NOT_AVAILABLE", "PRESENTATION_ONLY"}:
        return _unavailable("Gingival geometry is not a reviewed surface.")
    if not isinstance(curve, list) or len(curve) < 2:
        raise ManufacturingArtifactError("A trimline curve needs at least two points.")
    points = []
    for point in curve:
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            raise ManufacturingArtifactError("A trimline point is incomplete.")
        coords = [float(item) for item in point[:3]]
        if not all(math.isfinite(item) for item in coords):
            raise ManufacturingArtifactError("A trimline point is not finite.")
        points.append(coords)
    return {
        "state": "DOCTOR_AUTHORED",
        "truth_state": "DOCTOR_AUTHORED",
        "representation": points,
        "version": 1,
        "history": [],
        "gingival_role": role or truth,
        "shell_boundary": _unavailable("The shell was not clipped to this curve."),
        "fabricated": False,
        "clinical_fact": False,
        "provenance": {"method": "doctor_trimline", "method_version": "1"},
    }


def _normals(mesh: MeshBuffers) -> dict[str, Any]:
    degenerate = 0
    for face in mesh.faces:
        a = np.asarray(mesh.vertices[face[0]], dtype=np.float64)
        b = np.asarray(mesh.vertices[face[1]], dtype=np.float64)
        c = np.asarray(mesh.vertices[face[2]], dtype=np.float64)
        normal = np.cross(b - a, c - a)
        if not bool(np.isfinite(normal).all()) or float(np.linalg.norm(normal)) == 0.0:
            degenerate += 1
    state = "INVALID" if degenerate == len(mesh.faces) else "COMPUTED"
    return {
        "state": state,
        "truth_state": state,
        "degenerate_face_count": degenerate,
        "face_count": len(mesh.faces),
        "clinical_fact": False,
    }


def _thickness(mesh: MeshBuffers) -> dict[str, Any]:
    try:
        return _thickness_samples(mesh)
    except (ValueError, RuntimeError, ImportError):
        return _unavailable("Thickness sampling could not run on this shell.")


def _thickness_samples(mesh: MeshBuffers) -> dict[str, Any]:
    solid = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=False,
    )
    if len(solid.faces) == 0:
        return _unavailable("Thickness needs a generated shell.")
    step = max(1, len(solid.faces) // _SAMPLE_LIMIT)
    origins = []
    directions = []
    for index in range(0, len(solid.faces), step):
        if len(origins) >= _SAMPLE_LIMIT:
            break
        normal = np.asarray(solid.face_normals[index], dtype=np.float64)
        length = float(np.linalg.norm(normal))
        if length == 0.0 or not bool(np.isfinite(normal).all()):
            continue
        direction = normal / length
        origins.append(np.asarray(solid.triangles_center[index]) - direction * 1e-4)
        directions.append(-direction)
    if not origins:
        return _unavailable("Face normals could not support a thickness sample.")
    locations, ray_index, _ = solid.ray.intersects_location(
        np.asarray(origins, dtype=np.float64),
        np.asarray(directions, dtype=np.float64),
        multiple_hits=False,
    )
    distances = []
    for hit_index, ray in enumerate(ray_index):
        distance = float(np.linalg.norm(locations[hit_index] - origins[int(ray)]))
        if math.isfinite(distance) and distance > 1e-6:
            distances.append(distance)
    if not distances:
        return _unavailable("No inward thickness sample hit the shell.")
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "minimum": min(distances),
        "maximum": max(distances),
        "mean": sum(distances) / len(distances),
        "sample_count": len(distances),
        "method": "inward_ray_sample",
        "method_version": "1",
        "source_hash": mesh.sha256(),
        "unit": "mesh_units",
        "acceptable_range": None,
        "clinical_limit": False,
        "clinical_fact": False,
    }


def _undercut(mesh: MeshBuffers | None, direction: list[float] | None) -> dict[str, Any]:
    if mesh is None or direction is None:
        return _unavailable("Undercut analysis needs a shell and an insertion direction.")
    candidates = 0
    used = 0
    for face in mesh.faces:
        tri = [np.asarray(mesh.vertices[index], dtype=np.float64) for index in face]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = float(np.linalg.norm(normal))
        if length == 0.0:
            continue
        used += 1
        if float(np.dot(normal / length, np.asarray(direction))) < 0.0:
            candidates += 1
    if used == 0:
        return _unavailable("Shell faces could not support an undercut measurement.")
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "candidate_face_count": candidates,
        "measured_face_count": used,
        "depth": None,
        "method": "face_normal_against_insertion",
        "method_version": "1",
        "clinical_retention": False,
        "insertable": False,
        "clinical_fact": False,
    }


def _unit(vector: list[float] | None) -> list[float] | None:
    if vector is None:
        return None
    if len(vector) != 3 or not all(math.isfinite(float(item)) for item in vector):
        raise ManufacturingArtifactError("Insertion direction must be a finite 3-vector.")
    length = math.sqrt(sum(float(item) ** 2 for item in vector))
    if length == 0.0:
        raise ManufacturingArtifactError("Insertion direction cannot be zero.")
    return [float(item) / length for item in vector]


def _insertion(payload: dict[str, Any]) -> dict[str, Any]:
    direction = _unit(payload.get("insertion_direction"))
    if direction is None:
        return _unavailable("No insertion direction was authored.")
    return {
        "state": "DOCTOR_AUTHORED",
        "truth_state": "DOCTOR_AUTHORED",
        "value": direction,
        "kind": "manufacturing_preference",
        "measured": False,
        "clinical_fact": False,
        "insertable": False,
    }


def _generate_shell(
    source: MeshBuffers | None,
    distance: Any,
) -> tuple[MeshBuffers | None, dict[str, Any]]:
    if source is None:
        return None, _unavailable("No stage mesh was supplied. No shell was created.")
    if not isinstance(distance, (int, float)) or isinstance(distance, bool):
        return None, _unavailable("No offset parameter was authored.")
    if not math.isfinite(float(distance)) or float(distance) <= 0:
        raise ManufacturingArtifactError("Offset distance must be finite and greater than zero.")
    adapter = get_production_geometry_adapter()
    result = adapter.engineering_offset(source, distance=float(distance))
    record = {
        "state": "NOT_AVAILABLE" if not result.supported else "FAILED",
        "truth_state": "NOT_AVAILABLE" if not result.supported else "FAILED",
        "offset_distance": float(distance),
        "distance_kind": "manufacturing_preference",
        "clinically_validated_thickness": False,
        "output_hash": None,
        "input_hash": source.sha256(),
        "vertex_count": None,
        "face_count": None,
        "algorithm": result.backend,
        "algorithm_version": result.backend_version,
        "message": result.message,
        "elapsed_ms": result.elapsed_ms,
        "manufacturable": False,
        "printable": False,
    }
    if result.success and result.output_mesh is not None and result.output_hash:
        record["state"] = "DERIVED_GEOMETRY"
        record["truth_state"] = "DERIVED_GEOMETRY"
        record["output_hash"] = result.output_hash
        record["vertex_count"] = len(result.output_mesh.vertices)
        record["face_count"] = len(result.output_mesh.faces)
        return result.output_mesh, record
    return None, record


def _attachments(context: dict[str, Any], preparation: dict[str, Any]) -> dict[str, Any]:
    from domain.treatment_plan.v1_manufacturing_prep import _active_plan

    arch = str((preparation.get("binding") or {}).get("arch") or "upper")
    staging = _active_plan(context.get("stagings"), arch)
    if staging is None:
        return _unavailable("No staging record is available for attachment integration.")
    version = staging.get("version")
    rows = []
    for record in staging.get("attachment_records") or []:
        if not isinstance(record, dict) or record.get("status") == "REMOVED":
            continue
        geometry = record.get("derived_geometry")
        geometry = geometry if isinstance(geometry, dict) else {}
        current = (
            record.get("stale") is not True
            and record.get("source_staging_version") == version
            and bool(geometry.get("mesh_hash"))
        )
        rows.append(
            {
                "record_id": record.get("record_id"),
                "source_hash": geometry.get("mesh_hash"),
                "geometry_reference": geometry.get("mesh_hash"),
                "integration_state": "REFERENCED" if current else "STALE",
                "truth_state": geometry.get("truth_state") or "NOT_AVAILABLE",
                "baked_into_anatomy": False,
            }
        )
    if not rows:
        return _unavailable("No current derived attachment geometry is stored.")
    if any(item["integration_state"] != "REFERENCED" for item in rows):
        return {
            "state": "STALE",
            "truth_state": "STALE",
            "records": rows,
            "baked_into_anatomy": False,
            "clinical_fact": False,
        }
    return {
        "state": "REFERENCED",
        "truth_state": "DERIVED_GEOMETRY",
        "records": rows,
        "baked_into_anatomy": False,
        "clinical_fact": False,
    }


def _qc(
    *,
    shell: dict[str, Any],
    normals: dict[str, Any] | None,
    topology: dict[str, Any] | None,
    intersections: dict[str, Any] | None,
    thickness: dict[str, Any],
    trimline: dict[str, Any],
    undercut: dict[str, Any],
    insertion: dict[str, Any],
    attachments: dict[str, Any],
    provenance_complete: bool,
    source_hash: str | None,
) -> list[dict[str, Any]]:
    rows = [
        _check(
            "finite_geometry",
            "computed" if shell.get("output_hash") else "not_available",
            shell.get("message"),
        ),
        _check(
            "topology",
            "computed" if topology and topology.get("ran") else "not_available",
            None if topology is None else topology.get("message"),
        ),
        _check(
            "empty_geometry",
            "invalid" if shell.get("state") == "BLOCKED" else "computed",
            None,
        ),
        _check("source_hash", "computed" if source_hash else "invalid", source_hash),
        _check("stale_preparation", "computed", "The preparation matched its source."),
        _check(
            "trimline",
            "computed" if trimline.get("state") == "DOCTOR_AUTHORED" else "not_available",
            trimline.get("reason"),
        ),
        _check(
            "shell",
            "computed" if shell.get("state") == "DERIVED_GEOMETRY" else "not_available",
            shell.get("message"),
        ),
        _check("attachments", _attachment_state(attachments), attachments.get("reason")),
        _check(
            "thickness",
            "computed" if thickness.get("state") == "COMPUTED" else "not_available",
            thickness.get("reason"),
        ),
        _check(
            "undercut",
            "computed" if undercut.get("state") == "COMPUTED" else "not_available",
            undercut.get("reason"),
        ),
        _check(
            "insertion",
            "computed" if insertion.get("state") == "DOCTOR_AUTHORED" else "not_available",
            insertion.get("reason"),
        ),
        _check("provenance", "computed" if provenance_complete else "invalid", None),
    ]
    if normals and normals.get("state") == "INVALID":
        rows.append(_check("normals", "invalid", "Every shell face is degenerate."))
    elif normals:
        detail = f"Degenerate faces: {normals.get('degenerate_face_count')}."
        rows.append(_check("normals", "computed", detail))
    else:
        rows.append(_check("normals", "not_available", "No shell was available for normals."))
    if intersections and intersections.get("ran"):
        count = intersections.get("self_colliding_pairs")
        state = "requires_review" if count else "computed"
        rows.append(_check("self_intersection", state, intersections.get("message")))
    else:
        rows.append(
            _check("self_intersection", "not_available", "Self-intersection was not measured.")
        )
    if topology and topology.get("watertight") is False:
        rows.append(_check("watertight", "requires_review", "The shell is not watertight."))
    return rows


def _attachment_state(attachments: dict[str, Any]) -> str:
    if attachments.get("state") == "STALE":
        return "invalid"
    if attachments.get("state") == "REFERENCED":
        return "computed"
    return "not_available"


def _check(rule_id: str, state: str, detail: Any) -> dict[str, Any]:
    blocks = rule_id in {
        "finite_geometry",
        "topology",
        "shell",
        "thickness",
        "self_intersection",
        "normals",
        "watertight",
    }
    return {
        "rule_id": rule_id,
        "state": state,
        "detail": detail,
        "blocks_ready": blocks and state != "computed",
        "manufacturing_approved": False,
    }


def _readiness(shell: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    if any(item["state"] == "invalid" for item in checks) or shell.get("state") == "BLOCKED":
        return "BLOCKED"
    if shell.get("state") in {None, "NOT_AVAILABLE"}:
        return "NOT_AVAILABLE"
    if shell.get("state") != "DERIVED_GEOMETRY":
        return "REQUIRES_REVIEW"
    if any(item.get("blocks_ready") for item in checks):
        return "REQUIRES_REVIEW"
    if any(item["state"] == "requires_review" for item in checks):
        return "REQUIRES_REVIEW"
    return "READY_FOR_MANUFACTURING_REVIEW"


def _validation_snapshot(context: dict[str, Any]) -> dict[str, Any]:
    document = context.get("validation") if isinstance(context.get("validation"), dict) else {}
    active_id = document.get("active_report_id")
    report = next(
        (item for item in document.get("reports") or [] if item.get("validation_id") == active_id),
        None,
    )
    if not isinstance(report, dict):
        return {
            "state": "NOT_AVAILABLE",
            "validation_id": None,
            "version": None,
            "content_hash": None,
        }
    return {
        "state": "REFERENCED",
        "validation_id": report.get("validation_id"),
        "version": report.get("version"),
        "content_hash": report.get("content_hash"),
        "changes_findings": False,
    }


def _inspect(
    mesh: MeshBuffers | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    if mesh is None:
        return None, None, None
    adapter = get_production_geometry_adapter()
    topology = adapter.inspect_topology(mesh)
    intersections = adapter.self_intersections(mesh)
    return (
        _normals(mesh),
        {
            "ran": bool(topology.supported and topology.success),
            "message": topology.message,
            "watertight": (topology.metrics or {}).get("watertight"),
            "backend": topology.backend,
            "backend_version": topology.backend_version,
        },
        {
            "ran": bool(intersections.supported and intersections.success),
            "message": intersections.message,
            "self_colliding_pairs": (intersections.metrics or {}).get("self_colliding_pairs"),
            "backend": intersections.backend,
            "backend_version": intersections.backend_version,
            "elapsed_ms": intersections.elapsed_ms,
        },
    )


def create_manufacturing_artifact(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    preparation = _active_preparation(document, payload)
    _require_current(document, preparation, context)
    source_hash = payload_sha(context, preparation, payload.get("expected_source_sha256"))
    role = _actor(payload.get("actor_role"))
    started = datetime.now(UTC)
    trimline = _trimline(payload)
    source = _arrays(payload)
    shell_mesh, shell = _generate_shell(source, payload.get("offset_distance"))
    shell_started = shell.get("elapsed_ms")
    if trimline.get("state") == "DOCTOR_AUTHORED" and document.get("artifacts"):
        previous = document["artifacts"][-1].get("trimline") or {}
        if previous.get("representation") not in (None, trimline.get("representation")):
            trimline["history"] = [
                {
                    "version": previous.get("version"),
                    "representation": previous.get("representation"),
                }
            ]
            trimline["version"] = int(previous.get("version") or 1) + 1
    insertion = _insertion(payload)
    direction = insertion.get("value") if isinstance(insertion.get("value"), list) else None
    undercut = _undercut(shell_mesh, direction)
    thickness_started = datetime.now(UTC)
    thickness = _thickness(shell_mesh) if shell_mesh is not None else _unavailable(
        "Thickness needs a generated shell."
    )
    thickness_ms = (datetime.now(UTC) - thickness_started).total_seconds() * 1000
    normals, topology, intersections = _inspect(shell_mesh)
    attachments = _attachments(context, preparation)
    provenance = {
        "method": "v1_manufacturing_artifact",
        "method_version": "1",
        "author_role": role,
        "timestamp": _now(),
        "preparation_id": preparation.get("preparation_id"),
        "preparation_version": preparation.get("version"),
    }
    required = ("method", "author_role", "timestamp", "preparation_id")
    complete = all(provenance.get(key) for key in required)
    qc_started = datetime.now(UTC)
    checks = _qc(
        shell=shell,
        normals=normals,
        topology=topology,
        intersections=intersections,
        thickness=thickness,
        trimline=trimline,
        undercut=undercut,
        insertion=insertion,
        attachments=attachments,
        provenance_complete=complete and bool(source_hash),
        source_hash=source_hash,
    )
    qc_ms = (datetime.now(UTC) - qc_started).total_seconds() * 1000
    readiness = _readiness(shell, checks)
    version = len(document.get("artifacts") or []) + 1
    artifact_id = _digest(preparation.get("preparation_id"), version, shell.get("output_hash"))
    before = copy.deepcopy(document.get("artifacts") or [])
    artifact = {
        "artifact_id": artifact_id,
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "case_id": context.get("case_id"),
        "preparation_id": preparation.get("preparation_id"),
        "preparation_version": preparation.get("version"),
        "binding": copy.deepcopy(preparation.get("binding")),
        "selected_stage": preparation.get("selected_stage"),
        "source_hashes": {
            "source_sha256": source_hash,
            "prepared_sha256": (preparation.get("binding") or {}).get("prepared_sha256"),
            "input_geometry_hash": shell.get("input_hash"),
        },
        "geometry_hash": shell.get("output_hash"),
        "geometry_type": "manufacturing_shell" if shell.get("output_hash") else "NOT_AVAILABLE",
        "units": _unavailable("Mesh units were not measured."),
        "scale": _unavailable("Scale was not measured."),
        "trimline": trimline,
        "shell": shell,
        "thickness": thickness,
        "undercut": undercut,
        "insertion_direction": insertion,
        "attachment_integration": attachments,
        "normals": normals,
        "topology": topology,
        "self_intersection": intersections,
        "validation": _validation_snapshot(context),
        "qc": checks,
        "readiness": readiness,
        "truth_state": shell.get("truth_state") or "NOT_AVAILABLE",
        "provenance": provenance,
        "timestamp": provenance["timestamp"],
        "manufacturable": False,
        "printable": False,
        "manufacturing_approved": False,
        "clinically_approved": False,
        "clinical_approval": False,
        "timings_ms": {
            "shell": shell_started,
            "thickness": thickness_ms,
            "qc": qc_ms,
            "artifact": (datetime.now(UTC) - started).total_seconds() * 1000,
        },
    }
    if document.get("artifacts") != before:
        raise ManufacturingArtifactError("Artifact creation edited a stored artifact.")
    document.setdefault("artifacts", []).append(artifact)
    document["active_artifact_id"] = artifact_id
    document["manufacturable"] = False
    document["clinically_approved"] = False
    return document


def _active_artifact(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    wanted = payload.get("artifact_id") or document.get("active_artifact_id")
    found = next(
        (item for item in document.get("artifacts") or [] if item.get("artifact_id") == wanted),
        None,
    )
    if not isinstance(found, dict):
        raise ManufacturingArtifactError("No manufacturing artifact is available to export.")
    return found


def _stl(mesh: MeshBuffers) -> bytes:
    solid = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=False,
    )
    payload = solid.export(file_type="stl")
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return bytes(payload)


def export_manufacturing_artifact(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    if document.get("freshness") == "stale":
        raise ManufacturingArtifactError("A stale artifact cannot be exported.")
    artifact = _active_artifact(document, payload)
    _require_current(document, {"binding": artifact.get("binding")}, context)
    if artifact.get("readiness") == "BLOCKED" or artifact.get("geometry_hash") is None:
        raise ManufacturingArtifactError("Missing manufacturing geometry cannot be exported.")
    provenance = artifact.get("provenance") or {}
    required = ("method", "author_role", "timestamp", "preparation_id")
    if not all(provenance.get(key) for key in required):
        raise ManufacturingArtifactError("Export needs complete manufacturing provenance.")
    if str(payload.get("geometry_role") or "") == "PRESENTATION_ONLY":
        raise ManufacturingArtifactError("Presentation geometry is excluded from export.")
    source = _arrays(payload)
    started = datetime.now(UTC)
    distance = payload.get("offset_distance")
    if distance is None:
        distance = (artifact.get("shell") or {}).get("offset_distance")
    shell_mesh, shell = _generate_shell(source, distance)
    if shell_mesh is None or shell.get("output_hash") != artifact.get("geometry_hash"):
        raise ManufacturingArtifactError("Export geometry does not match the artifact.")
    encoded = _stl(shell_mesh)
    exported_hash = _sha256_bytes(encoded)
    version = len(document.get("exports") or []) + 1
    before = copy.deepcopy(document.get("exports") or [])
    binding = artifact.get("binding") or {}
    validation = artifact.get("validation") or {}
    record = {
        "export_id": _digest(artifact.get("artifact_id"), version, exported_hash),
        "version": version,
        "manufacturing_artifact_id": artifact.get("artifact_id"),
        "manufacturing_artifact_version": artifact.get("version"),
        "format": "stl",
        "geometry_hash": artifact.get("geometry_hash"),
        "exported_sha256": exported_hash,
        "byte_length": len(encoded),
        "source_hashes": copy.deepcopy(artifact.get("source_hashes")),
        "validation_snapshot": copy.deepcopy(validation),
        "timestamp": _now(),
        "exporter": {"id": EXPORTER_ID, "version": EXPORTER_VERSION},
        "provenance": {
            "method": EXPORTER_ID,
            "method_version": EXPORTER_VERSION,
            "author_role": _actor(payload.get("actor_role")),
            "preparation_id": artifact.get("preparation_id"),
        },
        "printer_compatibility": "NOT_AVAILABLE",
        "manufacturable": False,
        "printable": False,
        "manufacturing_approved": False,
        "clinically_approved": False,
        "reopen": {
            "implemented": False,
            "compare": {
                "manufacturing_artifact_id": artifact.get("artifact_id"),
                "source_sha256": binding.get("source_sha256"),
                "exported_sha256": exported_hash,
                "geometry_hash": artifact.get("geometry_hash"),
                "setup_version": binding.get("setup_version"),
                "staging_version": binding.get("staging_version"),
                "validation_version": validation.get("version"),
            },
        },
        "timings_ms": {"export": (datetime.now(UTC) - started).total_seconds() * 1000},
    }
    if document.get("exports") != before:
        raise ManufacturingArtifactError("Export edited a stored export.")
    document.setdefault("exports", []).append(record)
    document["active_export_id"] = record["export_id"]
    document["manufacturable"] = False
    return document


def apply_artifact_action(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    if action == "create_artifact":
        return create_manufacturing_artifact(document, context, payload)
    if action == "export":
        return export_manufacturing_artifact(document, context, payload)
    if action == "reverify":
        from domain.treatment_plan.v1_manufacturing_reverify import reverify_manufacturing_export

        return reverify_manufacturing_export(document, context, payload)
    raise ManufacturingArtifactError("Unknown manufacturing artifact action.")
