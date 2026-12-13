"""CAD movement on a versioned setup.

Preview does not persist. Commit archives the previous version.
Clinical limits stay unavailable unless a doctor authored a numeric limit,
which this prescription contract does not contain.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import trimesh

from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    _descriptors,
    _find,
    _now,
    _quaternion,
    _remember_version,
    _tooth,
    _translation,
    refine_tooth,
)
from engines.validation.geometric_engine import measure_mesh_contact

_FRAMES = frozenset({"WORLD", "CROWN_AXIS"})


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "source": None,
        "method": None,
        "availability": "NOT_AVAILABLE",
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "parameters": None,
        "validation": "not_checked",
        "reason": reason,
        "clinical_limit": False,
        "clinical_diagnosis": False,
    }


def movement_constraints(prescription: dict[str, Any] | None) -> dict[str, Any]:
    """Prescription text is configuration. It is not a millimetre or degree limit."""
    fields = prescription if isinstance(prescription, dict) else {}
    preference = str(fields.get("movement_preferences") or "")
    if preference:
        authored = {
            "source": "doctor_prescription",
            "method": "plan0_text_preference",
            "availability": "CONFIGURATION",
            "state": "DOCTOR_AUTHORED",
            "truth_state": "DOCTOR_AUTHORED",
            "parameters": {"text": preference},
            "validation": "preference_is_not_a_clinical_limit",
            "reason": "The doctor text is stored. No numeric limit was authored.",
            "clinical_limit": False,
            "clinical_diagnosis": False,
        }
    else:
        authored = _unavailable("Movement preferences are empty.")
    reasons = {
        "translation_limits": "No doctor-authored translation limit is on the prescription.",
        "rotation_limits": "No doctor-authored rotation limit is on the prescription.",
        "axis_constraints": "No doctor-authored axis limit is on the prescription.",
        "collision_constraints": "No clinical collision limit is authored.",
        "attachment_constraints": "Attachment constraints are not in this stage.",
        "root_constraints": "No reviewed root geometry is available.",
    }
    report = {name: _unavailable(reason) for name, reason in reasons.items()}
    report["doctor_preference"] = authored
    report["clinical_limit_invented"] = False
    return report


def _basis(axis: list[float]) -> np.ndarray:
    direction = np.asarray(axis, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length == 0.0 or not bool(np.isfinite(direction).all()):
        raise SetupFoundationError("The crown axis cannot define a coordinate frame.")
    direction = direction / length
    helper = np.asarray([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    first = np.cross(helper, direction)
    first = first / float(np.linalg.norm(first))
    second = np.cross(direction, first)
    return np.column_stack((first, second, direction))


def _matrix_from_quaternion(rotation: list[float]) -> np.ndarray:
    w, x, y, z = rotation
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quaternion_from_matrix(matrix: np.ndarray) -> list[float]:
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = [
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ]
    elif matrix[0, 0] >= matrix[1, 1] and matrix[0, 0] >= matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quaternion = [
            (matrix[2, 1] - matrix[1, 2]) / scale,
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
        ]
    elif matrix[1, 1] >= matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quaternion = [
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
        ]
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quaternion = [
            (matrix[1, 0] - matrix[0, 1]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            0.25 * scale,
        ]
    return _quaternion(quaternion)


def _world_transform(
    tooth: dict[str, Any], payload: dict[str, Any]
) -> tuple[list[float], list[float], str]:
    frame = str(payload.get("coordinate_frame") or "WORLD")
    if frame not in _FRAMES:
        raise SetupFoundationError("The coordinate frame is not valid.")
    translation = _translation(payload.get("translation"))
    rotation = _quaternion(payload.get("rotation"))
    if frame == "WORLD":
        return translation, rotation, frame
    axis = ((tooth.get("placement") or {}).get("axis_reference") or {}).get("value")
    if not isinstance(axis, list):
        raise SetupFoundationError("The coordinate frame is not valid.")
    basis = _basis(axis)
    world_translation = basis @ np.asarray(translation, dtype=np.float64)
    local = _matrix_from_quaternion(rotation)
    world = basis @ local @ basis.T
    return (
        [float(item) for item in world_translation],
        _quaternion_from_matrix(world),
        frame,
    )


def _locked(
    tooth: dict[str, Any],
    prescription: dict[str, Any] | None,
    payload: dict[str, Any],
) -> None:
    fields = prescription if isinstance(prescription, dict) else {}
    locks = [str(item) for item in fields.get("locks") or [] if str(item).strip()]
    identity = str(tooth.get("identity_label") or "")
    instance_id = str(tooth.get("instance_id") or "")
    if instance_id not in locks and identity not in locks:
        return
    if payload.get("override") is True:
        return
    raise SetupFoundationError("This tooth is locked by the doctor prescription.")


def _require_version(setup: dict[str, Any], payload: dict[str, Any]) -> None:
    expected = payload.get("expected_version")
    if expected is None or int(expected) != int(setup.get("version") or 0):
        raise SetupFoundationError("The setup version is stale.")


def _same_transform(left: dict[str, Any], right: dict[str, Any]) -> bool:
    same_translation = left.get("translation") == right.get("translation")
    same_rotation = left.get("rotation") == right.get("rotation")
    return bool(same_translation and same_rotation)


def movement_descriptors(
    *,
    baseline: dict[str, Any],
    previous: dict[str, Any],
    proposed: dict[str, Any],
) -> dict[str, Any]:
    base_translation = np.asarray(baseline.get("translation") or [0, 0, 0], dtype=np.float64)
    previous_translation = np.asarray(previous.get("translation") or [0, 0, 0], dtype=np.float64)
    current_translation = np.asarray(proposed.get("translation") or [0, 0, 0], dtype=np.float64)
    from_previous = current_translation - previous_translation
    from_baseline = current_translation - base_translation
    previous_rotation = list(previous.get("rotation") or [1, 0, 0, 0])
    angle, axis = _axis_angle(previous_rotation, list(proposed.get("rotation")))
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "translation_magnitude": float(np.linalg.norm(from_previous)),
        "rotation_angle_degrees": angle,
        "rotation_axis": axis,
        "displacement_from_baseline": [float(item) for item in from_baseline],
        "displacement_from_previous": [float(item) for item in from_previous],
        "method": "setup_transform_delta",
        "algorithm_version": "1",
        "clinical_diagnosis": False,
        "treatment_success": False,
    }


def _axis_angle(previous: list[float], current: list[float]) -> tuple[float, dict[str, Any]]:
    inverse = [previous[0], -previous[1], -previous[2], -previous[3]]
    lw, lx, ly, lz = current
    rw, rx, ry, rz = inverse
    delta = [
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ]
    cosine = min(1.0, abs(float(delta[0])))
    angle = float(math.degrees(2.0 * math.acos(cosine)))
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    if angle == 0.0 or sine < 1e-8:
        return 0.0, _unavailable("A zero rotation has no axis.")
    sign = 1.0 if delta[0] >= 0.0 else -1.0
    axis = [float(sign * item / sine) for item in delta[1:]]
    return angle, {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "value": axis,
        "clinical": False,
    }


def _face_map(artifact: dict[str, Any]) -> dict[str, list[int]]:
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    found: dict[str, list[int]] = {}
    for instance in review.get("instances") or []:
        if not isinstance(instance, dict):
            continue
        geometry = instance.get("geometry_ref")
        geometry = geometry if isinstance(geometry, dict) else {}
        if geometry.get("role") == "PRESENTATION_ONLY":
            continue
        found[str(instance.get("instance_id"))] = [
            int(index) for index in geometry.get("face_indices") or []
        ]
    return found


def _transform_vertices(
    vertices: np.ndarray, translation: list[float], rotation: list[float]
) -> np.ndarray:
    matrix = _matrix_from_quaternion(rotation)
    return vertices @ matrix.T + np.asarray(translation, dtype=np.float64)


def geometric_contact(
    setup: dict[str, Any],
    artifact: dict[str, Any],
    *,
    vertices: np.ndarray | None,
    mesh_faces: np.ndarray | None,
) -> dict[str, Any]:
    if vertices is None or mesh_faces is None:
        body = _unavailable("Crown surfaces were not supplied for a geometric collision check.")
        body["geometric_collision"] = "NOT_AVAILABLE"
        body["clinical_feasibility"] = "NOT_AVAILABLE"
        return body
    membership = _face_map(artifact)
    meshes: list[tuple[str, trimesh.Trimesh]] = []
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(mesh_faces, dtype=np.int64)
    for tooth in setup.get("teeth") or []:
        faces = membership.get(str(tooth.get("instance_id"))) or []
        current = (tooth.get("placement") or {}).get("current_transform") or {}
        if not faces or current.get("truth_state") == "NOT_AVAILABLE":
            continue
        chosen = face_array[np.asarray(faces, dtype=np.int64)]
        used = np.unique(chosen.reshape(-1))
        local = vertex_array[used]
        moved = _transform_vertices(
            local,
            list(current.get("translation") or [0, 0, 0]),
            list(current.get("rotation") or [1, 0, 0, 0]),
        )
        remap = {int(origin): index for index, origin in enumerate(used)}
        remapped = np.asarray(
            [[remap[int(index)] for index in face] for face in chosen],
            dtype=np.int64,
        )
        mesh = trimesh.Trimesh(moved, remapped, process=False)
        meshes.append((str(tooth.get("instance_id")), mesh))
    if len(meshes) < 2:
        body = _unavailable("Geometric collision needs two crown surfaces.")
        body["geometric_collision"] = "NOT_AVAILABLE"
        body["clinical_feasibility"] = "NOT_AVAILABLE"
        return body
    pairs = []
    collided = False
    for index, (left_id, left_mesh) in enumerate(meshes):
        for right_id, right_mesh in meshes[index + 1 :]:
            measured = measure_mesh_contact(left_mesh, right_mesh, 0.0, 1e-8)
            overlap = bool(measured.intersects)
            collided = collided or overlap
            pairs.append(
                {
                    "instance_id": left_id,
                    "other_instance_id": right_id,
                    "intersects": overlap,
                    "distance": measured.clearance if math.isfinite(measured.clearance) else None,
                    "penetration": measured.depth,
                    "basis": "transformed_crown_triangles",
                    "clinical_diagnosis": False,
                }
            )
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "availability": "COMPUTED",
        "method": "triangle_contact",
        "algorithm_version": "1",
        "geometric_collision": collided,
        "clinical_feasibility": "NOT_AVAILABLE",
        "clinical_diagnosis": False,
        "pairs": pairs,
        "source": "setup_crown_surfaces",
        "parameters": {"intersection_tolerance": 1e-8},
        "validation": "computed",
    }


def preview_movement(
    document: dict[str, Any],
    artifact: dict[str, Any],
    payload: dict[str, Any],
    *,
    prescription: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return a movement proposal. The stored setup is not changed."""
    before = copy.deepcopy(document)
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    _require_version(setup, payload)
    tooth = _tooth(setup, str(payload.get("instance_id") or ""))
    current = (tooth.get("placement") or {}).get("current_transform")
    if not isinstance(current, dict) or current.get("truth_state") == "NOT_AVAILABLE":
        raise SetupFoundationError("No planning transform is available to refine.")
    _locked(tooth, prescription, payload)
    translation, rotation, frame = _world_transform(tooth, payload)
    trial = copy.deepcopy(document)
    commit_movement(
        trial,
        artifact,
        {**payload, "translation": translation, "rotation": rotation, "coordinate_frame": "WORLD"},
        prescription=prescription,
        vertices=vertices,
        mesh_faces=mesh_faces,
    )
    proposed = _tooth(
        _find(trial, setup["setup_id"]),
        str(tooth.get("instance_id")),
    )["placement"]["current_transform"]
    baseline = (tooth.get("baseline_placement") or {}).get("current_transform") or {}
    if document != before:
        raise SetupFoundationError("Preview changed the stored setup.")
    return {
        "persisted": False,
        "operation": "preview",
        "setup_id": setup.get("setup_id"),
        "parent_version": setup.get("version"),
        "instance_id": tooth.get("instance_id"),
        "translation": translation,
        "rotation": rotation,
        "coordinate_frame": frame,
        "truth_state": "PROPOSED",
        "descriptors": movement_descriptors(
            baseline=baseline,
            previous=current,
            proposed=proposed,
        ),
        "constraints": movement_constraints(prescription),
        "geometric_contact": geometric_contact(
            _find(trial, setup["setup_id"]),
            artifact,
            vertices=vertices,
            mesh_faces=mesh_faces,
        ),
        "clinically_verified": False,
    }


def commit_movement(
    document: dict[str, Any],
    artifact: dict[str, Any],
    payload: dict[str, Any],
    *,
    prescription: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    _require_version(setup, payload)
    tooth = _tooth(setup, str(payload.get("instance_id") or ""))
    _locked(tooth, prescription, payload)
    translation, rotation, frame = _world_transform(tooth, payload)
    refine_tooth(
        document,
        {
            **payload,
            "translation": translation,
            "rotation": rotation,
            "coordinate_frame": frame,
            "operation": str(payload.get("operation") or "commit"),
        },
    )
    updated = _find(document, setup["setup_id"])
    updated["constraints"] = movement_constraints(prescription)
    updated["geometric_contact"] = geometric_contact(
        updated,
        artifact,
        vertices=vertices,
        mesh_faces=mesh_faces,
    )
    archived = updated["history"][-1]
    archived_placement = archived["placements"][str(tooth.get("instance_id"))]
    updated["movement"] = movement_descriptors(
        baseline=(tooth.get("baseline_placement") or {}).get("current_transform") or {},
        previous=archived_placement.get("current_transform") or {},
        proposed=_tooth(updated, str(tooth.get("instance_id")))["placement"]["current_transform"],
    )
    return document


def cancel_movement(document: dict[str, Any], _payload: dict[str, Any]) -> dict[str, Any]:
    """Cancel discards an uncommitted preview. Persisted versions stay as stored."""
    return document


def reset_tooth(
    document: dict[str, Any],
    artifact: dict[str, Any],
    payload: dict[str, Any],
    *,
    prescription: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    _require_version(setup, payload)
    tooth = _tooth(setup, str(payload.get("instance_id") or ""))
    current = (tooth.get("placement") or {}).get("current_transform")
    baseline = (tooth.get("baseline_placement") or {}).get("current_transform")
    if not isinstance(current, dict) or current.get("truth_state") == "NOT_AVAILABLE":
        raise SetupFoundationError("No planning transform is available to refine.")
    if not isinstance(baseline, dict):
        raise SetupFoundationError("No planning transform is available to refine.")
    if _same_transform(current, baseline):
        return document
    return commit_movement(
        document,
        artifact,
        {
            **payload,
            "translation": baseline.get("translation"),
            "rotation": baseline.get("rotation"),
            "coordinate_frame": "WORLD",
            "operation": "reset",
            "comment": payload.get("comment") or "reset to baseline",
        },
        prescription=prescription,
        vertices=vertices,
        mesh_faces=mesh_faces,
    )


def restore_version(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    _require_version(setup, payload)
    requested = payload.get("version")
    entry = next(
        (item for item in setup.get("history") or [] if item.get("version") == requested),
        None,
    )
    if not isinstance(entry, dict):
        raise SetupFoundationError("That setup version is not in the history.")
    before = len(setup.get("history") or [])
    _remember_version(setup)
    for tooth in setup.get("teeth") or []:
        saved = (entry.get("placements") or {}).get(str(tooth.get("instance_id")))
        if isinstance(saved, dict):
            tooth["placement"] = copy.deepcopy(saved)
    parent_version = setup["version"]
    setup["version"] = parent_version + 1
    setup["last_operation"] = "restore"
    setup["last_affected_instances"] = list(entry.get("affected_instances") or [])
    setup["last_comment"] = str(payload.get("comment") or "")
    setup["updated_at"] = _now()
    setup["author_role"] = _actor(payload.get("actor_role"))
    setup["status"] = "DOCTOR_REFINED"
    setup["clinically_verified"] = False
    setup["descriptors"] = _descriptors(setup)
    setup["edits"].append(
        {
            "kind": "restore",
            "actor_role": setup["author_role"],
            "timestamp": setup["updated_at"],
            "previous_version": parent_version,
            "restored_version": requested,
            "comment": setup["last_comment"],
            "parent_version": parent_version,
            "setup_id": setup["setup_id"],
            "operation": "restore",
        }
    )
    if len(setup["history"]) < before:
        raise SetupFoundationError("Restore deleted setup history.")
    return document
