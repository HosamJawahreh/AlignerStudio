"""Manufacturing preparation foundation.

Records what can be prepared from the current stage. Missing gingiva, thickness,
undercut, or a shell the kernel did not build stay NOT_AVAILABLE. A generated
offset is DERIVED_GEOMETRY and is not a manufacturable appliance.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import UTC, datetime
from typing import Any

from domain.treatment_plan.v1_setup_foundation import SetupFoundationError, _actor

CONTRACT_VERSION = "v1-manufacturing-prep-1"
READINESS_STATES = frozenset(
    {
        "BLOCKED",
        "NOT_AVAILABLE",
        "REQUIRES_REVIEW",
        "PREREQUISITES_RECORDED",
        "READY_FOR_MANUFACTURING_REVIEW",
    }
)


class ManufacturingPrepError(SetupFoundationError):
    """A manufacturing preparation cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _digest(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def empty_manufacturing_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "preparations": [],
        "active_preparation_id": None,
        "freshness": "unavailable",
        "stale_reason": None,
        "manufacturable": False,
        "clinically_approved": False,
        "clinical_approval": False,
        "artifacts": [],
        "active_artifact_id": None,
        "exports": [],
        "active_export_id": None,
        "verifications": [],
        "active_verification_id": None,
        "packages": [],
        "active_package_id": None,
        "package_exports": [],
        "active_package_export_id": None,
        "package_verifications": [],
        "active_package_verification_id": None,
        "package_freshness": "unavailable",
        "package_stale_reason": None,
    }


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "value": None,
        "reason": reason,
        "fabricated": False,
        "clinical_fact": False,
        "manufacturable": False,
    }


def _active_plan(documents: dict[str, Any] | None, arch: str) -> dict[str, Any] | None:
    if not isinstance(documents, dict):
        return None
    document = documents.get(arch)
    if not isinstance(document, dict):
        return None
    active = document.get("active_staging_id")
    return next(
        (item for item in document.get("stagings") or [] if item.get("staging_id") == active),
        None,
    )


def _active_setup(documents: dict[str, Any] | None, arch: str) -> dict[str, Any] | None:
    if not isinstance(documents, dict):
        return None
    document = documents.get(arch)
    if not isinstance(document, dict):
        return None
    active = document.get("active_setup_id")
    return next(
        (item for item in document.get("setups") or [] if item.get("setup_id") == active),
        None,
    )


def _artifact(context: dict[str, Any], arch: str) -> dict[str, Any] | None:
    found = None
    for item in context.get("artifacts") or []:
        if not isinstance(item, dict) or item.get("role") == "BITE_REGISTRATION":
            continue
        recorded = item.get("arch")
        name = recorded.get("arch") if isinstance(recorded, dict) else recorded
        if name == arch:
            found = item
    return found


def _binding(context: dict[str, Any], arch: str) -> dict[str, Any]:
    artifact = _artifact(context, arch)
    setup = _active_setup(context.get("setups"), arch)
    staging = _active_plan(context.get("stagings"), arch)
    return {
        "arch": arch,
        "source_sha256": None if artifact is None else artifact.get("sha256"),
        "prepared_sha256": None if artifact is None else artifact.get("prepared_sha256"),
        "setup_id": None if setup is None else setup.get("setup_id"),
        "setup_version": None if setup is None else setup.get("version"),
        "staging_id": None if staging is None else staging.get("staging_id"),
        "staging_version": None if staging is None else staging.get("version"),
    }


def note_manufacturing_stale(document: dict[str, Any], context: dict[str, Any]) -> None:
    """A parent change retires the active preparation without editing it."""
    preparations = document.get("preparations") or []
    if preparations:
        active_id = document.get("active_preparation_id")
        active = next(
            (item for item in preparations if item.get("preparation_id") == active_id),
            preparations[-1],
        )
        arch = str((active.get("binding") or {}).get("arch") or "upper")
        if active.get("binding") != _binding(context, arch):
            document["freshness"] = "stale"
            document["stale_reason"] = (
                "A parent record changed. The stored manufacturing preparation is not current."
            )
            document["manufacturable"] = False
    from domain.treatment_plan.v1_manufacturing_package import note_package_stale

    note_package_stale(document, context)


def _trimline(payload: dict[str, Any]) -> dict[str, Any]:
    gingival = payload.get("gingival") if isinstance(payload.get("gingival"), dict) else None
    curve = payload.get("trimline")
    if curve and gingival is None:
        raise ManufacturingPrepError(
            "A trimline edit needs a gingival surface. No margin was fabricated."
        )
    if gingival is None:
        return _unavailable("No gingival surface is stored. The trimline was not fabricated.")
    role = str(gingival.get("role") or "")
    truth = str(gingival.get("truth_state") or "NOT_AVAILABLE")
    if role == "PRESENTATION_ONLY" or truth in {"NOT_AVAILABLE", "PRESENTATION_ONLY"}:
        return _unavailable("Gingival geometry is not a reviewed surface.")
    if not isinstance(curve, list) or len(curve) < 2:
        return _unavailable("The gingival reference has no trimline curve.")
    return {
        "state": "DOCTOR_AUTHORED",
        "truth_state": "DOCTOR_AUTHORED",
        "representation": curve,
        "gingival_role": role or truth,
        "fabricated": False,
        "clinical_fact": False,
        "provenance": {
            "method": "doctor_trimline",
            "author_role": _actor(payload.get("actor_role")),
        },
    }


def _unit(vector: list[float] | None) -> list[float] | None:
    if vector is None:
        return None
    if len(vector) != 3 or not all(math.isfinite(float(item)) for item in vector):
        raise ManufacturingPrepError("Insertion direction must be a finite 3-vector.")
    length = math.sqrt(sum(float(item) ** 2 for item in vector))
    if length == 0.0:
        raise ManufacturingPrepError("Insertion direction cannot be zero.")
    return [float(item) / length for item in vector]


def _insertion(payload: dict[str, Any]) -> dict[str, Any]:
    direction = _unit(payload.get("insertion_direction"))
    if direction is None:
        return _unavailable("No insertion direction was authored. None was assumed.")
    return {
        "state": "DOCTOR_AUTHORED",
        "truth_state": "DOCTOR_AUTHORED",
        "value": direction,
        "kind": "manufacturing_preference",
        "measured": False,
        "clinical_fact": False,
        "provenance": {
            "method": "doctor_insertion_direction",
            "author_role": _actor(payload.get("actor_role")),
        },
    }


def _mesh_arrays(payload: dict[str, Any]) -> tuple[list, list] | None:
    vertices = payload.get("vertices")
    faces = payload.get("faces")
    if vertices is None and faces is None:
        return None
    if not isinstance(vertices, list) or not isinstance(faces, list):
        raise ManufacturingPrepError("Stage geometry must include vertices and faces.")
    return vertices, faces


def _presentation(payload: dict[str, Any]) -> bool:
    return str(payload.get("geometry_role") or "") == "PRESENTATION_ONLY"


def _invalid_mesh(vertices: list, faces: list) -> str | None:
    if not vertices or not faces:
        return "Stage geometry is empty."
    for point in vertices:
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            return "A stage vertex is incomplete."
        coords = point[:3]
        finite = all(
            isinstance(item, (int, float)) and math.isfinite(float(item)) for item in coords
        )
        if not finite:
            return "A stage vertex is not finite."
    return None


def _undercut(vertices: list, faces: list, direction: list[float] | None) -> dict[str, Any]:
    if direction is None:
        return _unavailable("Undercut analysis needs an insertion direction and stage geometry.")
    candidates = 0
    used = 0
    for face in faces:
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            continue
        try:
            index = [int(face[0]), int(face[1]), int(face[2])]
            tri = [vertices[item] for item in index]
        except (TypeError, ValueError, IndexError):
            continue
        ax, ay, az = (float(tri[0][i]) for i in range(3))
        bx, by, bz = (float(tri[1][i]) for i in range(3))
        cx, cy, cz = (float(tri[2][i]) for i in range(3))
        normal = (
            (by - ay) * (cz - az) - (bz - az) * (cy - ay),
            (bz - az) * (cx - ax) - (bx - ax) * (cz - az),
            (bx - ax) * (cy - ay) - (by - ay) * (cx - ax),
        )
        length = math.sqrt(sum(item * item for item in normal))
        if length == 0.0:
            continue
        used += 1
        dot = sum((normal[i] / length) * direction[i] for i in range(3))
        if dot < 0.0:
            candidates += 1
    if used == 0:
        return _unavailable("Stage faces could not support an undercut measurement.")
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "candidate_face_count": candidates,
        "measured_face_count": used,
        "depth_mm": None,
        "clinical_diagnosis": False,
        "clinical_fact": False,
        "method": "face_normal_against_insertion",
        "method_version": "1",
    }


def _thickness() -> dict[str, Any]:
    return _unavailable(
        "No thickness map was measured. Offset distance is not a thickness result."
    )


def _shell(
    payload: dict[str, Any],
    vertices: list | None,
    faces: list | None,
    blocked: str | None,
) -> dict[str, Any]:
    distance = payload.get("offset_distance")
    base = {
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "offset_distance": None,
        "distance_kind": "manufacturing_preference",
        "clinically_validated_thickness": False,
        "output_hash": None,
        "vertex_count": None,
        "face_count": None,
        "algorithm": None,
        "algorithm_version": None,
        "message": "No offset parameter was authored.",
        "manufacturable": False,
    }
    if blocked:
        base["state"] = "BLOCKED"
        base["truth_state"] = "INVALID"
        base["message"] = blocked
        return base
    if vertices is None:
        base["message"] = "No stage mesh was supplied. No shell was created."
        return base
    if not isinstance(distance, (int, float)) or isinstance(distance, bool):
        return base
    if not math.isfinite(float(distance)) or float(distance) <= 0:
        raise ManufacturingPrepError("Offset distance must be a finite number greater than zero.")
    base["offset_distance"] = float(distance)
    from engines.geometry.production_geometry.adapter import get_production_geometry_adapter
    from engines.geometry.production_geometry.types import MeshBuffers

    mesh = MeshBuffers(
        vertices=tuple(tuple(float(item) for item in point[:3]) for point in vertices),
        faces=tuple(tuple(int(item) for item in face[:3]) for face in faces or []),
    )
    adapter = get_production_geometry_adapter()
    integrity = adapter.inspect_integrity(mesh)
    if not integrity.success:
        base["state"] = "BLOCKED"
        base["truth_state"] = "INVALID"
        base["message"] = integrity.message
        base["algorithm"] = integrity.backend
        return base
    result = adapter.engineering_offset(mesh, distance=float(distance))
    base["algorithm"] = result.backend
    base["algorithm_version"] = result.backend_version
    base["message"] = result.message
    base["elapsed_ms"] = result.elapsed_ms
    if result.success and result.output_mesh is not None and result.output_hash:
        base["state"] = "DERIVED_GEOMETRY"
        base["truth_state"] = "DERIVED_GEOMETRY"
        base["output_hash"] = result.output_hash
        base["vertex_count"] = len(result.output_mesh.vertices)
        base["face_count"] = len(result.output_mesh.faces)
        base["input_hash"] = result.input_hash
        return base
    base["state"] = "NOT_AVAILABLE" if not result.supported else "FAILED"
    base["truth_state"] = base["state"]
    base["output_hash"] = None
    return base


def _attachments(staging: dict[str, Any] | None) -> dict[str, Any]:
    if staging is None:
        return _unavailable("No staging record is available for attachment integration.")
    rows = []
    for record in staging.get("attachment_records") or []:
        if not isinstance(record, dict):
            continue
        geometry = record.get("derived_geometry")
        geometry = geometry if isinstance(geometry, dict) else {}
        rows.append(
            {
                "record_id": record.get("record_id"),
                "instance_id": record.get("instance_id"),
                "source_hash": geometry.get("mesh_hash"),
                "geometry_reference": geometry.get("mesh_hash"),
                "integration_state": "STALE" if record.get("stale") else "REFERENCED",
                "truth_state": geometry.get("truth_state") or "NOT_AVAILABLE",
                "baked_into_anatomy": False,
            }
        )
    if not rows:
        return _unavailable("No derived attachment geometry is stored.")
    return {
        "state": "REFERENCED",
        "truth_state": "DERIVED_GEOMETRY",
        "records": rows,
        "baked_into_anatomy": False,
        "clinical_fact": False,
    }


def _readiness(
    *,
    blocked: str | None,
    shell: dict[str, Any],
    staging: dict[str, Any] | None,
    artifact: dict[str, Any] | None,
) -> str:
    if blocked or shell.get("state") == "BLOCKED":
        return "BLOCKED"
    if shell.get("state") == "FAILED":
        return "REQUIRES_REVIEW"
    if staging is None or artifact is None:
        return "NOT_AVAILABLE"
    if shell.get("truth_state") == "DERIVED_GEOMETRY":
        return "READY_FOR_MANUFACTURING_REVIEW"
    return "PREREQUISITES_RECORDED"


def _reject_stale(payload: dict[str, Any], binding: dict[str, Any]) -> None:
    expected_setup = payload.get("expected_setup_version")
    expected_staging = payload.get("expected_staging_version")
    expected_sha = payload.get("expected_source_sha256")
    setup_version = int(binding.get("setup_version") or -1)
    staging_version = int(binding.get("staging_version") or -1)
    if expected_setup is not None and int(expected_setup) != setup_version:
        raise ManufacturingPrepError("The setup version is stale. Preparation was not stored.")
    if expected_staging is not None and int(expected_staging) != staging_version:
        raise ManufacturingPrepError("The staging version is stale. Preparation was not stored.")
    if expected_sha is not None and expected_sha != binding.get("source_sha256"):
        raise ManufacturingPrepError("The source hash does not match. Preparation was not stored.")


def build_preparation(
    context: dict[str, Any],
    payload: dict[str, Any],
    *,
    version: int,
) -> dict[str, Any]:
    role = _actor(payload.get("actor_role"))
    arch = str(payload.get("arch") or "upper")
    if arch not in {"upper", "lower"}:
        raise ManufacturingPrepError("Arch must be upper or lower.")
    binding = _binding(context, arch)
    _reject_stale(payload, binding)
    artifact = _artifact(context, arch)
    staging = _active_plan(context.get("stagings"), arch)
    stage_index = payload.get("stage_index")
    stages = [] if staging is None else list(staging.get("stages") or [])
    if stage_index is None and stages:
        stage_index = 0
    if isinstance(stage_index, int) and stages and not 0 <= stage_index < len(stages):
        raise ManufacturingPrepError("That stage is not in the plan.")
    arrays = _mesh_arrays(payload)
    blocked = None
    vertices = None
    faces = None
    if _presentation(payload):
        blocked = "Presentation geometry is excluded from manufacturing preparation."
    elif arrays is not None:
        vertices, faces = arrays
        blocked = _invalid_mesh(vertices, faces)
    if blocked:
        vertices, faces = None, None
    started = datetime.now(UTC)
    shell = _shell(payload, vertices, faces, blocked)
    insertion = _insertion(payload)
    direction = insertion.get("value") if isinstance(insertion.get("value"), list) else None
    undercut = (
        _undercut(vertices, faces, direction)
        if vertices is not None and blocked is None
        else _unavailable("Undercut analysis was not run.")
    )
    trimline = _trimline(payload)
    thickness = _thickness()
    attachments = _attachments(staging)
    readiness = _readiness(blocked=blocked, shell=shell, staging=staging, artifact=artifact)
    if readiness not in READINESS_STATES:
        raise ManufacturingPrepError("Manufacturing readiness state is not recognized.")
    elapsed_ms = (datetime.now(UTC) - started).total_seconds() * 1000
    preparation_id = _digest(context.get("case_id"), version, binding, shell.get("output_hash"))
    session_meta = context.get("session_binding") if isinstance(context.get("session_binding"), dict) else None
    geometry_meta = (
        payload.get("session_geometry") if isinstance(payload.get("session_geometry"), dict) else None
    )
    return {
        "preparation_id": preparation_id,
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "case_id": context.get("case_id"),
        "binding": binding,
        "session_binding": session_meta,
        "selected_stage": stage_index,
        "input_geometry": geometry_meta,
        "trimline": trimline,
        "shell": shell,
        "thickness": thickness,
        "undercut": undercut,
        "insertion_direction": insertion,
        "attachment_integration": attachments,
        "geometry_validation": {
            "state": "INVALID" if blocked else "RECORDED",
            "message": blocked,
            "truth_state": "INVALID" if blocked else "COMPUTED",
        },
        "readiness": readiness,
        "manufacturable": False,
        "clinically_approved": False,
        "clinical_approval": False,
        "truth_state": (
            "DERIVED_GEOMETRY" if shell.get("truth_state") == "DERIVED_GEOMETRY" else "COMPUTED"
        ),
        "provenance": {
            "method": "v1_manufacturing_preparation",
            "method_version": "1",
            "author_role": role,
            "timestamp": _now(),
            "session_bound": bool(session_meta),
            "plan_id": None if session_meta is None else session_meta.get("plan_id"),
            "staging_id": None if session_meta is None else session_meta.get("staging_id"),
            "validation_report_id": (
                None if session_meta is None else session_meta.get("validation_report_id")
            ),
        },
        "timestamp": _now(),
        "timings_ms": {"preparation": elapsed_ms, "shell": shell.get("elapsed_ms")},
        "findings": _findings(blocked, shell, trimline, thickness, undercut),
        # STL artifact export + package/reverify actions are implemented; editable session
        # restore from a manufacturing ZIP remains unavailable (see export.reopen.implemented).
        "export_implemented": True,
    }


def _findings(
    blocked: str | None,
    shell: dict[str, Any],
    trimline: dict[str, Any],
    thickness: dict[str, Any],
    undercut: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    if blocked:
        rows.append({"rule_id": "manufacturing.blocked", "state": "invalid", "title": blocked})
    for name, item in (
        ("shell", shell),
        ("trimline", trimline),
        ("thickness", thickness),
        ("undercut", undercut),
    ):
        if item.get("state") in {"NOT_AVAILABLE", "FAILED"}:
            rows.append(
                {
                    "rule_id": f"manufacturing.{name}",
                    "state": "not_available" if item.get("state") != "FAILED" else "invalid",
                    "title": item.get("message") or item.get("reason") or name,
                }
            )
    return rows


def prepare_manufacturing(
    document: dict[str, Any] | None,
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    holder = document if isinstance(document, dict) else empty_manufacturing_document(
        str(context.get("case_id") or "")
    )
    previous = copy.deepcopy(holder.get("preparations") or [])
    version = len(previous) + 1
    preparation = build_preparation(context, payload, version=version)
    if previous and holder["preparations"] != previous:
        raise ManufacturingPrepError("A new preparation edited a stored preparation.")
    holder["preparations"].append(preparation)
    holder["active_preparation_id"] = preparation["preparation_id"]
    holder["freshness"] = "current"
    holder["stale_reason"] = None
    holder["manufacturable"] = False
    holder["clinically_approved"] = False
    holder["clinical_approval"] = False
    return holder


def apply_manufacturing_action(
    document: dict[str, Any] | None,
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    action = str(payload.get("action") or "prepare")
    if action == "prepare":
        return prepare_manufacturing(document, context, payload)
    if action in {"create_artifact", "export", "reverify"}:
        from domain.treatment_plan.v1_manufacturing_artifact import apply_artifact_action

        holder = document if isinstance(document, dict) else empty_manufacturing_document(
            str(context.get("case_id") or "")
        )
        return apply_artifact_action(holder, context, payload)
    if action in {"create_package", "inspect_package", "export_package", "verify_package"}:
        from domain.treatment_plan.v1_manufacturing_package import apply_package_action

        holder = document if isinstance(document, dict) else empty_manufacturing_document(
            str(context.get("case_id") or "")
        )
        return apply_package_action(holder, context, payload)
    raise ManufacturingPrepError("Unknown manufacturing preparation action.")
