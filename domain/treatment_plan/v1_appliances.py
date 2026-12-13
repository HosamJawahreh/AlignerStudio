"""Versioned IPR, attachment, and auxiliary records on a staging plan.

Doctor-authored amounts stay authored. Geometric clearance is a measurement.
Attachment meshes are derived geometry and are not written into tooth anatomy.
Manufacturing output is not produced here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np

from domain.treatment_plan.fv07_attachment import AttachmentShape
from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    _quaternion,
    _translation,
)
from domain.treatment_plan.v1_setup_movement import _face_map, _transform_vertices
from engines.planning.fv06_contact import measure_surface_clearance
from engines.planning.fv07_attachment import generate_local_mesh

LIBRARY_VERSION = 1
AUXILIARY_TYPES = (
    "button",
    "hook",
    "bite_stop",
    "ramp",
    "precision_cut",
    "negative_feature",
    "pontic_placeholder",
)
_RECORD_KEYS = ("ipr_records", "attachment_records", "auxiliary_records")
_SURFACE_TOLERANCE = 1.0


class ApplianceError(SetupFoundationError):
    """An IPR, attachment, or auxiliary edit cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "availability": "NOT_AVAILABLE",
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "source": None,
        "method": None,
        "parameters": None,
        "value": None,
        "reason": reason,
        "clinical_limit": False,
        "clinical_appropriateness": "NOT_AVAILABLE",
        "clinical_efficacy": "NOT_AVAILABLE",
        "manufacturing_ready": False,
    }


def attachment_library() -> list[dict[str, Any]]:
    """Parametric solids. Dimensions are library geometry, not a clinical size."""
    shared = {
        "placement_target": "crown_surface",
        "source": "parametric_library",
        "version": LIBRARY_VERSION,
        "truth_state": "LIBRARY_DEFINITION",
        "clinical_efficacy": "NOT_AVAILABLE",
        "clinical_force": "NOT_AVAILABLE",
        "clinical_superiority": False,
        "manufacturing_ready": False,
        "provenance": {
            "method": "fv07_parametric_attachment",
            "algorithm_version": "fv07-attachment-1",
            "role": "library_definition",
        },
    }
    specs = (
        ("rectangular", "Rectangular solid", "rectangular"),
        ("ellipsoid", "Ellipsoid solid", "ellipsoid"),
    )
    library = []
    for definition_id, name, kind in specs:
        entry = {
            "definition_id": definition_id,
            "name": name,
            "type": kind,
            "dimensions": {"width": 2.0, "height": 1.5, "depth": 1.0},
            "orientation": {"yaw_radians": 0.0, "tilt_radians": 0.0},
        }
        entry.update(copy.deepcopy(shared))
        library.append(entry)
    return library


def empty_appliance_fields() -> dict[str, Any]:
    return {
        "ipr_records": [],
        "attachment_records": [],
        "auxiliary_records": [],
        "attachment_library": attachment_library(),
        "appliance_validation": [],
    }


def mark_appliance_stale(staging: dict[str, Any], reason: str) -> None:
    """Flag dependent records. Amounts, stages, and meshes stay as authored."""
    for key in _RECORD_KEYS:
        for record in staging.get(key) or []:
            if record.get("status") == "REMOVED" or record.get("stale") is True:
                continue
            record["stale"] = True
            record["stale_reason"] = reason
    sync_appliance_links(staging)


def retarget_branch_records(
    staging: dict[str, Any],
    *,
    parent_staging_id: str,
    parent_version: int,
) -> None:
    """Copy appliance identity onto a branch without ranking it."""
    for key in _RECORD_KEYS:
        rewritten = []
        for record in staging.get(key) or []:
            copied = copy.deepcopy(record)
            copied["parent_record_id"] = record.get("record_id")
            copied["record_id"] = uuid.uuid4().hex
            copied["staging_id"] = staging.get("staging_id")
            copied["source_staging_version"] = staging.get("version")
            copied["parent_staging_id"] = parent_staging_id
            copied["parent_staging_version"] = parent_version
            copied["stale"] = False
            provenance = dict(copied.get("provenance") or {})
            provenance["method"] = "branch_from_staging"
            provenance["parent_staging_id"] = parent_staging_id
            provenance["parent_staging_version"] = parent_version
            copied["provenance"] = provenance
            rewritten.append(copied)
        staging[key] = rewritten
    sync_appliance_links(staging)


def create_ipr_record(
    staging: dict[str, Any],
    payload: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    _require_current(staging, payload)
    index = payload.get("stage_index")
    instances = payload.get("affected_instances")
    if not isinstance(index, int) or not isinstance(instances, list):
        raise ApplianceError("An IPR record needs a stage and two instances.")
    pair = list(dict.fromkeys(str(item) for item in instances))
    _require_pair(staging, index, pair)
    _require_unique_pair(staging, index, pair, ignore_id=None)
    amount, amount_state = _amount(payload.get("amount"))
    role = _actor(payload.get("actor_role"))
    created = _now()
    record = {
        "record_id": uuid.uuid4().hex,
        "version": 1,
        "parent_version": None,
        "status": "ACTIVE",
        "staging_id": staging["staging_id"],
        "source_staging_version": staging["version"],
        "source_setup_id": staging.get("source_setup_id"),
        "source_setup_version": staging.get("source_setup_version"),
        "stage_index": index,
        "affected_instances": pair,
        "amount": amount,
        "amount_state": amount_state,
        "geometric_clearance": _clearance(
            staging,
            index,
            pair,
            artifact=artifact,
            vertices=vertices,
            mesh_faces=mesh_faces,
        ),
        "clinical_appropriateness": "NOT_AVAILABLE",
        "clinical_limit": "NOT_AVAILABLE",
        "actor_role": role,
        "timestamp": created,
        "comment": str(payload.get("comment") or ""),
        "stale": False,
        "stale_reason": None,
        "truth_state": "DOCTOR_AUTHORED",
        "validation_state": "REQUIRES_REVIEW",
        "provenance": {
            "method": "doctor_ipr_record",
            "author_role": role,
            "timestamp": created,
            "parent_version": None,
            "staging_id": staging["staging_id"],
            "staging_version": staging["version"],
        },
        "history": [],
    }
    staging.setdefault("ipr_records", []).append(record)
    sync_appliance_links(staging)
    return record


def edit_ipr_record(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    record = _ipr(staging, payload)
    _require_fresh(record, staging)
    _require_current(staging, payload)
    if record.get("status") == "REMOVED":
        raise ApplianceError("A removed IPR record cannot be edited.")
    amount, amount_state = _amount(payload.get("amount", record.get("amount")))
    index = payload.get("stage_index", record.get("stage_index"))
    instances = payload.get("affected_instances", record.get("affected_instances"))
    if not isinstance(index, int) or not isinstance(instances, list):
        raise ApplianceError("An IPR record needs a stage and two instances.")
    pair = list(dict.fromkeys(str(item) for item in instances))
    _require_pair(staging, index, pair)
    _require_unique_pair(staging, index, pair, ignore_id=record["record_id"])
    _archive_ipr(record)
    role = _actor(payload.get("actor_role"))
    record["amount"] = amount
    record["amount_state"] = amount_state
    record["stage_index"] = index
    record["affected_instances"] = pair
    record["comment"] = str(payload.get("comment", record.get("comment") or ""))
    record["version"] = int(record["version"]) + 1
    record["parent_version"] = int(record["version"]) - 1
    record["actor_role"] = role
    record["timestamp"] = _now()
    record["source_staging_version"] = staging["version"]
    record["provenance"] = {
        "method": "doctor_ipr_edit",
        "author_role": role,
        "timestamp": record["timestamp"],
        "parent_version": record["parent_version"],
        "staging_id": staging["staging_id"],
        "staging_version": staging["version"],
    }
    sync_appliance_links(staging)
    return record


def remove_ipr_record(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    record = _ipr(staging, payload)
    _require_fresh(record, staging)
    if record.get("status") == "REMOVED":
        raise ApplianceError("The IPR record is already removed.")
    _archive_ipr(record)
    role = _actor(payload.get("actor_role"))
    record["status"] = "REMOVED"
    record["version"] = int(record["version"]) + 1
    record["parent_version"] = int(record["version"]) - 1
    record["actor_role"] = role
    record["timestamp"] = _now()
    record["provenance"] = {
        "method": "doctor_ipr_remove",
        "author_role": role,
        "timestamp": record["timestamp"],
        "parent_version": record["parent_version"],
        "staging_id": staging["staging_id"],
        "staging_version": staging["version"],
    }
    sync_appliance_links(staging)
    return record


def reassign_ipr_stage(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload.get("stage_index"), int):
        raise ApplianceError("Stage reassignment needs a stage index.")
    updated = dict(payload)
    record = _ipr(staging, payload)
    updated["amount"] = record.get("amount")
    updated["affected_instances"] = list(record.get("affected_instances") or [])
    return edit_ipr_record(staging, updated)


def place_attachment(
    staging: dict[str, Any],
    payload: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    _require_current(staging, payload)
    instance_id = str(payload.get("instance_id") or "")
    placement = payload.get("placement_stage")
    removal = payload.get("removal_stage")
    definition = _definition(str(payload.get("definition_id") or ""))
    if not isinstance(placement, int) or not isinstance(removal, int):
        raise ApplianceError("Attachment placement needs a stage range.")
    count = len(staging.get("stages") or [])
    if removal <= placement or placement < 0 or removal > count:
        raise ApplianceError("Attachment placement references a stage that does not exist.")
    known = _known_instances(staging)
    if instance_id not in known:
        raise ApplianceError(
            "Attachment placement references an instance that is not in the setup."
        )
    crown = _crown(artifact, instance_id, vertices, mesh_faces)
    if crown is None:
        raise ApplianceError("Crown geometry is not available for attachment placement.")
    try:
        translation = _translation(payload.get("translation"))
        rotation = _orientation(payload.get("rotation"))
    except SetupFoundationError as exc:
        raise ApplianceError(str(exc)) from exc
    _require_on_surface(crown[0], crown[1], translation)
    dimensions = _dimensions(payload, definition)
    shape = AttachmentShape(
        width=dimensions["width"],
        height=dimensions["height"],
        depth=dimensions["depth"],
    )
    local = generate_local_mesh(definition["type"], shape)
    if local is None:
        raise ApplianceError("Attachment geometry could not be derived.")
    local_vertices, local_faces = local
    world = _transform_vertices(
        np.asarray(local_vertices, dtype=np.float64),
        translation,
        rotation,
    )
    world_vertices = [[float(item) for item in row] for row in world]
    faces = [list(face) for face in local_faces]
    role = _actor(payload.get("actor_role"))
    created = _now()
    record = {
        "record_id": uuid.uuid4().hex,
        "lineage_id": uuid.uuid4().hex,
        "version": 1,
        "parent_version": None,
        "status": "ACTIVE",
        "staging_id": staging["staging_id"],
        "source_staging_version": staging["version"],
        "source_setup_id": staging.get("source_setup_id"),
        "source_setup_version": staging.get("source_setup_version"),
        "instance_id": instance_id,
        "placement_stage": placement,
        "removal_stage": removal,
        "definition_id": definition["definition_id"],
        "definition_version": definition["version"],
        "transform": {
            "translation": translation,
            "rotation": rotation,
            "truth_state": "DOCTOR_AUTHORED",
            "coordinate_frame": "WORLD",
        },
        "tooth_binding": _tooth_binding(staging, instance_id, placement, translation, rotation),
        "library_definition": {
            "definition_id": definition["definition_id"],
            "type": definition["type"],
            "truth_state": "LIBRARY_DEFINITION",
        },
        "derived_geometry": {
            "truth_state": "DERIVED_GEOMETRY",
            "vertices": world_vertices,
            "faces": faces,
            "mesh_hash": _mesh_hash(world_vertices, faces),
            "method": "fv07_parametric_attachment",
            "baked_into_anatomy": False,
        },
        "manufacturing_geometry": _unavailable("Manufacturing geometry is not produced here."),
        "actor_role": role,
        "timestamp": created,
        "stale": False,
        "stale_reason": None,
        "clinical_efficacy": "NOT_AVAILABLE",
        "clinical_force": "NOT_AVAILABLE",
        "provenance": {
            "method": "doctor_attachment_placement",
            "author_role": role,
            "timestamp": created,
            "parent_version": None,
            "staging_id": staging["staging_id"],
            "staging_version": staging["version"],
        },
        "validation_findings": [],
        "history": [],
    }
    staging.setdefault("attachment_records", []).append(record)
    sync_appliance_links(staging)
    return record


def edit_attachment(
    staging: dict[str, Any],
    payload: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    record = _attachment(staging, payload)
    _require_attachment_fresh(record, staging)
    _require_current(staging, payload)
    if record.get("status") == "REMOVED":
        raise ApplianceError("A removed attachment record cannot be edited.")

    placement = payload.get("placement_stage", record.get("placement_stage"))
    removal = payload.get("removal_stage", record.get("removal_stage"))
    if not isinstance(placement, int) or not isinstance(removal, int):
        raise ApplianceError("Attachment placement needs a stage range.")
    count = len(staging.get("stages") or [])
    if removal <= placement or placement < 0 or removal > count:
        raise ApplianceError("Attachment placement references a stage that does not exist.")

    instance_id = str(payload.get("instance_id", record.get("instance_id") or ""))
    if instance_id not in _known_instances(staging):
        raise ApplianceError("Attachment placement references an instance that is not in the setup.")
    crown = _crown(artifact, instance_id, vertices, mesh_faces)
    if crown is None:
        raise ApplianceError("Crown geometry is not available for attachment placement.")

    definition = _definition(str(payload.get("definition_id", record.get("definition_id") or "")))
    try:
        translation = _translation(payload.get("translation", record["transform"]["translation"]))
        rotation = _orientation(payload.get("rotation", record["transform"]["rotation"]))
    except SetupFoundationError as exc:
        raise ApplianceError(str(exc)) from exc
    _require_on_surface(crown[0], crown[1], translation)
    dimensions = _dimensions(payload, definition)
    shape = AttachmentShape(
        width=dimensions["width"],
        height=dimensions["height"],
        depth=dimensions["depth"],
    )
    local = generate_local_mesh(definition["type"], shape)
    if local is None:
        raise ApplianceError("Attachment geometry could not be derived.")
    local_vertices, local_faces = local
    world = _transform_vertices(
        np.asarray(local_vertices, dtype=np.float64),
        translation,
        rotation,
    )
    world_vertices = [[float(item) for item in row] for row in world]
    faces = [list(face) for face in local_faces]

    old_version = int(record["version"])
    _archive_attachment(record)
    role = _actor(payload.get("actor_role"))
    created = _now()
    record["instance_id"] = instance_id
    record["placement_stage"] = placement
    record["removal_stage"] = removal
    record["definition_id"] = definition["definition_id"]
    record["definition_version"] = definition["version"]
    record["transform"] = {
        "translation": translation,
        "rotation": rotation,
        "truth_state": "DOCTOR_AUTHORED",
        "coordinate_frame": "WORLD",
    }
    record["tooth_binding"] = _tooth_binding(staging, instance_id, placement, translation, rotation)
    record["library_definition"] = {
        "definition_id": definition["definition_id"],
        "type": definition["type"],
        "truth_state": "LIBRARY_DEFINITION",
    }
    record["derived_geometry"] = {
        "truth_state": "DERIVED_GEOMETRY",
        "vertices": world_vertices,
        "faces": faces,
        "mesh_hash": _mesh_hash(world_vertices, faces),
        "method": "fv07_parametric_attachment",
        "baked_into_anatomy": False,
    }
    record["source_staging_version"] = staging["version"]
    record["stale"] = False
    record["stale_reason"] = None
    record["actor_role"] = role
    record["timestamp"] = created
    record["version"] = old_version + 1
    record["parent_version"] = old_version
    record["provenance"] = {
        "method": "doctor_attachment_edit",
        "author_role": role,
        "timestamp": created,
        "parent_version": old_version,
        "staging_id": staging["staging_id"],
        "staging_version": staging["version"],
    }
    sync_appliance_links(staging)
    return record


def remove_attachment(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    record = _attachment(staging, payload)
    _require_attachment_fresh(record, staging)
    _require_current(staging, payload)
    if record.get("status") == "REMOVED":
        raise ApplianceError("The attachment record is already removed.")
    _archive_attachment(record)
    created = _now()
    record["status"] = "REMOVED"
    record["timestamp"] = created
    record["actor_role"] = _actor(payload.get("actor_role"))
    old_version = int(record["version"])
    record["version"] = old_version + 1
    record["parent_version"] = old_version
    record["stale"] = False
    record["stale_reason"] = None
    record["provenance"] = {
        "method": "doctor_attachment_remove",
        "author_role": record["actor_role"],
        "timestamp": created,
        "parent_version": old_version,
        "staging_id": staging["staging_id"],
        "staging_version": staging["version"],
    }
    sync_appliance_links(staging)
    return record


def create_auxiliary(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    _require_current(staging, payload)
    kind = str(payload.get("auxiliary_type") or "")
    if kind not in AUXILIARY_TYPES:
        raise ApplianceError("That auxiliary type is not supported.")
    instance_id = str(payload.get("instance_id") or "")
    placement = payload.get("placement_stage")
    removal = payload.get("removal_stage")
    if instance_id and instance_id not in _known_instances(staging):
        raise ApplianceError("The auxiliary references an instance that is not in the setup.")
    if not isinstance(placement, int) or not isinstance(removal, int):
        raise ApplianceError("An auxiliary record needs a stage range.")
    count = len(staging.get("stages") or [])
    if removal <= placement or placement < 0 or removal > count:
        raise ApplianceError("The auxiliary references a stage that does not exist.")
    role = _actor(payload.get("actor_role"))
    created = _now()
    record = {
        "record_id": uuid.uuid4().hex,
        "version": 1,
        "parent_version": None,
        "status": "ACTIVE",
        "auxiliary_type": kind,
        "role": "DOCTOR_AUTHORED",
        "staging_id": staging["staging_id"],
        "source_staging_version": staging["version"],
        "source_setup_id": staging.get("source_setup_id"),
        "source_setup_version": staging.get("source_setup_version"),
        "instance_id": instance_id or None,
        "placement_stage": placement,
        "removal_stage": removal,
        "proposed": False,
        "derived_geometry": _unavailable("This auxiliary has no derived geometry."),
        "presentation_only": False,
        "availability": "NOT_AVAILABLE",
        "actor_role": role,
        "timestamp": created,
        "comment": str(payload.get("comment") or ""),
        "stale": False,
        "stale_reason": None,
        "clinical_behavior": "NOT_AVAILABLE",
        "provenance": {
            "method": "doctor_auxiliary_record",
            "author_role": role,
            "timestamp": created,
            "parent_version": None,
            "staging_id": staging["staging_id"],
            "staging_version": staging["version"],
        },
        "history": [],
    }
    staging.setdefault("auxiliary_records", []).append(record)
    sync_appliance_links(staging)
    return record


def sync_appliance_links(staging: dict[str, Any]) -> None:
    if not any(staging.get(key) for key in _RECORD_KEYS):
        return
    count = len(staging.get("stages") or [])
    for stage in staging.get("stages") or []:
        stage["ipr_record_ids"] = []
        stage["attachment_record_ids"] = []
        stage["auxiliary_record_ids"] = []
    for record in staging.get("ipr_records") or []:
        index = record.get("stage_index")
        if not _linked(record) or not isinstance(index, int) or not 0 <= index < count:
            continue
        staging["stages"][index]["ipr_record_ids"].append(record["record_id"])
    for record in staging.get("attachment_records") or []:
        if not _linked(record):
            continue
        placement = int(record["placement_stage"])
        removal = int(record["removal_stage"])
        for index in range(placement, min(removal, count)):
            staging["stages"][index]["attachment_record_ids"].append(record["record_id"])
    for record in staging.get("auxiliary_records") or []:
        if not _linked(record):
            continue
        placement = int(record["placement_stage"])
        removal = int(record["removal_stage"])
        for index in range(placement, min(removal, count)):
            staging["stages"][index]["auxiliary_record_ids"].append(record["record_id"])


def validate_appliances(staging: dict[str, Any]) -> list[str]:
    """Report appliance failures. Authored values are not repaired."""
    reasons: list[str] = []
    seen_ipr: set[str] = set()
    active_pairs: set[tuple[int, tuple[str, ...]]] = set()
    count = len(staging.get("stages") or [])
    known = _known_instances(staging)
    version = staging.get("version")
    for record in staging.get("ipr_records") or []:
        record_id = str(record.get("record_id") or "")
        if not record_id or record_id in seen_ipr:
            reasons.append("duplicate_ipr")
        seen_ipr.add(record_id)
        if not (record.get("provenance") or {}).get("method"):
            reasons.append("provenance_incomplete")
        if record.get("status") == "REMOVED":
            continue
        if record.get("stale") is True or record.get("source_staging_version") != version:
            reasons.append("stale_staging")
        index = record.get("stage_index")
        pair = record.get("affected_instances")
        if not isinstance(index, int) or not 0 <= index < count:
            reasons.append("invalid_ipr_stage")
        if not isinstance(pair, list) or len(set(map(str, pair))) < 2:
            reasons.append("invalid_ipr_reference")
        elif any(item not in known for item in map(str, pair)):
            reasons.append("invalid_ipr_reference")
        amount = record.get("amount")
        if amount is not None and (
            isinstance(amount, bool)
            or not isinstance(amount, int | float)
            or not math.isfinite(float(amount))
            or float(amount) < 0
        ):
            reasons.append("invalid_ipr_value")
        if (
            isinstance(index, int)
            and isinstance(pair, list)
            and record.get("status") == "ACTIVE"
            and record.get("stale") is not True
        ):
            key = (index, tuple(sorted(str(item) for item in pair)))
            if key in active_pairs:
                reasons.append("conflicting_ipr")
            active_pairs.add(key)
        if record.get("clinical_limit") not in {None, "NOT_AVAILABLE", False}:
            reasons.append("fabricated_clinical_limit")
    for record in staging.get("attachment_records") or []:
        if not (record.get("provenance") or {}).get("method"):
            reasons.append("provenance_incomplete")
        if record.get("status") == "REMOVED":
            continue
        if record.get("stale") is True or record.get("source_staging_version") != version:
            reasons.append("stale_staging")
        if record.get("instance_id") not in known:
            reasons.append("invalid_attachment_reference")
        geometry = record.get("derived_geometry") or {}
        if geometry.get("truth_state") == "NOT_AVAILABLE" or not geometry.get("vertices"):
            reasons.append("missing_crown_geometry")
        if geometry.get("baked_into_anatomy") is True:
            reasons.append("baked_attachment_geometry")
        manufacturing = record.get("manufacturing_geometry") or {}
        if manufacturing.get("manufacturing_ready") is True:
            reasons.append("manufacturing_geometry")
        transform = record.get("transform") or {}
        try:
            _translation(transform.get("translation"))
            _quaternion(transform.get("rotation"))
        except SetupFoundationError:
            reasons.append("invalid_attachment_transform")
        if record.get("clinical_efficacy") not in {None, "NOT_AVAILABLE"}:
            reasons.append("fabricated_clinical_efficacy")
    for record in staging.get("auxiliary_records") or []:
        if not (record.get("provenance") or {}).get("method"):
            reasons.append("provenance_incomplete")
        if record.get("auxiliary_type") not in AUXILIARY_TYPES:
            reasons.append("unsupported_auxiliary")
        geometry = record.get("derived_geometry") or {}
        if geometry.get("vertices"):
            reasons.append("unsupported_auxiliary_geometry")
        if record.get("clinical_behavior") not in {None, "NOT_AVAILABLE"}:
            reasons.append("unsupported_auxiliary_behavior")
    return list(dict.fromkeys(reasons))


def _require_current(staging: dict[str, Any], payload: dict[str, Any]) -> None:
    expected = payload.get("expected_staging_version")
    if expected is not None and int(expected) != int(staging.get("version") or -1):
        raise ApplianceError("The staging version is stale.")


def _require_fresh(record: dict[str, Any], staging: dict[str, Any]) -> None:
    stale = record.get("stale") is True
    wrong_version = record.get("source_staging_version") != staging.get("version")
    if stale or wrong_version:
        raise ApplianceError("The IPR record is stale against the staging version.")


def _ipr(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    record_id = str(payload.get("record_id") or "")
    found = next(
        (item for item in staging.get("ipr_records") or [] if item.get("record_id") == record_id),
        None,
    )
    if not isinstance(found, dict):
        raise ApplianceError("The IPR record was not found.")
    return found


def _require_pair(staging: dict[str, Any], index: int, pair: list[str]) -> None:
    count = len(staging.get("stages") or [])
    if index < 0 or index >= count:
        raise ApplianceError("An IPR record references a stage that does not exist.")
    distinct = list(dict.fromkeys(pair))
    if len(distinct) < 2:
        raise ApplianceError("An IPR record needs two instances.")
    known = _known_instances(staging)
    if any(item not in known for item in distinct):
        raise ApplianceError("An IPR record references an instance that is not in the setup.")


def _require_unique_pair(
    staging: dict[str, Any],
    index: int,
    pair: list[str],
    *,
    ignore_id: str | None,
) -> None:
    key = tuple(sorted(pair))
    for record in staging.get("ipr_records") or []:
        if record.get("record_id") == ignore_id or record.get("status") != "ACTIVE":
            continue
        if record.get("stale") is True:
            continue
        other = tuple(sorted(str(item) for item in record.get("affected_instances") or []))
        if record.get("stage_index") == index and other == key:
            raise ApplianceError("An active IPR record already covers that pair on this stage.")


def _amount(value: Any) -> tuple[float | None, str]:
    if value is None:
        return None, "NOT_AVAILABLE"
    if isinstance(value, bool):
        raise ApplianceError("An IPR amount must be a finite non-negative number.")
    try:
        amount = float(value)
    except (TypeError, ValueError) as exc:
        raise ApplianceError("An IPR amount must be a finite non-negative number.") from exc
    if not math.isfinite(amount) or amount < 0:
        raise ApplianceError("An IPR amount must be a finite non-negative number.")
    return amount, "DOCTOR_AUTHORED"


def _archive_ipr(record: dict[str, Any]) -> None:
    record.setdefault("history", []).append(
        {
            "version": record.get("version"),
            "parent_version": record.get("parent_version"),
            "stage_index": record.get("stage_index"),
            "amount": record.get("amount"),
            "amount_state": record.get("amount_state"),
            "affected_instances": list(record.get("affected_instances") or []),
            "comment": record.get("comment"),
            "actor_role": record.get("actor_role"),
            "timestamp": record.get("timestamp"),
            "status": record.get("status"),
        }
    )


def _attachment(staging: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    record_id = str(payload.get("record_id") or payload.get("attachment_reference") or "")
    found = next(
        (
            item
            for item in staging.get("attachment_records") or []
            if item.get("record_id") == record_id or item.get("lineage_id") == record_id
        ),
        None,
    )
    if not isinstance(found, dict):
        raise ApplianceError("The attachment record was not found.")
    return found


def _require_attachment_fresh(record: dict[str, Any], staging: dict[str, Any]) -> None:
    if record.get("stale") is True:
        raise ApplianceError("The attachment record is stale against the staging or setup revision.")
    if record.get("source_staging_version") != staging.get("version"):
        raise ApplianceError("The attachment record is stale against the staging version.")


def _archive_attachment(record: dict[str, Any]) -> None:
    record.setdefault("history", []).append(
        {
            "version": record.get("version"),
            "placement_stage": record.get("placement_stage"),
            "removal_stage": record.get("removal_stage"),
            "instance_id": record.get("instance_id"),
            "definition_id": record.get("definition_id"),
            "transform": copy.deepcopy(record.get("transform")),
            "derived_geometry": copy.deepcopy(record.get("derived_geometry")),
            "tooth_binding": copy.deepcopy(record.get("tooth_binding")),
            "actor_role": record.get("actor_role"),
            "timestamp": record.get("timestamp"),
            "status": record.get("status"),
        }
    )


def _orientation(value: Any) -> list[float]:
    if isinstance(value, list | tuple) and len(value) == 4:
        return _quaternion(value)
    if not isinstance(value, list | tuple) or len(value) != 9:
        raise SetupFoundationError("Rotation must be a unit quaternion or 3x3 rotation matrix.")
    matrix = np.asarray(value, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = [(matrix[2, 1] - matrix[1, 2]) / scale,
                      (matrix[0, 2] - matrix[2, 0]) / scale,
                      (matrix[1, 0] - matrix[0, 1]) / scale,
                      0.25 * scale]
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quaternion = [0.25 * scale,
                      (matrix[0, 1] + matrix[1, 0]) / scale,
                      (matrix[0, 2] + matrix[2, 0]) / scale,
                      (matrix[2, 1] - matrix[1, 2]) / scale]
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quaternion = [(matrix[0, 1] + matrix[1, 0]) / scale,
                      0.25 * scale,
                      (matrix[0, 2] + matrix[2, 0]) / scale,
                      (matrix[1, 2] + matrix[2, 1]) / scale]
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quaternion = [(matrix[0, 2] + matrix[2, 0]) / scale,
                      (matrix[1, 2] + matrix[2, 1]) / scale,
                      0.25 * scale,
                      (matrix[0, 1] - matrix[1, 0]) / scale]
    return _quaternion(quaternion)


def _tooth_binding(
    staging: dict[str, Any],
    instance_id: str,
    placement_stage: int,
    translation: list[float],
    rotation: list[float],
) -> dict[str, Any]:
    stages = staging.get("stages") or []
    tooth = None
    if 0 <= placement_stage < len(stages):
        tooth = next(
            (item for item in stages[placement_stage].get("teeth") or [] if str(item.get("instance_id")) == instance_id),
            None,
        )
    if not isinstance(tooth, dict):
        raise ApplianceError("The attachment cannot bind to a verified tooth identity at the placement stage.")
    placement = tooth.get("placement") or {}
    tooth_translation = placement.get("translation") or {}
    tooth_rotation = placement.get("rotation") or {}
    baseline_translation = _translation(tooth_translation.get("value") if isinstance(tooth_translation, dict) else tooth_translation)
    baseline_rotation = _orientation(tooth_rotation.get("value") if isinstance(tooth_rotation, dict) else tooth_rotation)
    offset = [float(a) - float(b) for a, b in zip(translation, baseline_translation, strict=True)]
    return {
        "instance_id": instance_id,
        "placement_stage": placement_stage,
        "baseline_translation": baseline_translation,
        "baseline_rotation": baseline_rotation,
        "relative_translation": offset,
        "relative_rotation": rotation,
        "binding_status": "BOUND_VERIFIED_INSTANCE",
        "geometry_identity_change_requires_review": True,
    }


def _known_instances(staging: dict[str, Any]) -> set[str]:
    stages = staging.get("stages") or []
    if not stages:
        return set()
    return {str(tooth.get("instance_id")) for tooth in stages[0].get("teeth") or []}


def _definition(definition_id: str) -> dict[str, Any]:
    found = next(
        (item for item in attachment_library() if item["definition_id"] == definition_id),
        None,
    )
    if found is None:
        raise ApplianceError("The attachment definition is not in the library.")
    return found


def _dimensions(payload: dict[str, Any], definition: dict[str, Any]) -> dict[str, float]:
    stored = definition["dimensions"]
    values = {}
    for name in ("width", "height", "depth"):
        raw = payload.get(name, stored[name])
        try:
            number = float(raw)
        except (TypeError, ValueError) as exc:
            raise ApplianceError("Attachment dimensions must be finite.") from exc
        if not math.isfinite(number) or number < 1e-4 or number > 50:
            raise ApplianceError("Attachment dimensions are outside the supported geometric range.")
        values[name] = number
    return values


def _crown(
    artifact: dict[str, Any] | None,
    instance_id: str,
    vertices: np.ndarray | None,
    mesh_faces: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if artifact is None or vertices is None or mesh_faces is None:
        return None
    faces = _face_map(artifact).get(instance_id) or []
    if not faces:
        return None
    face_array = np.asarray(mesh_faces, dtype=np.int64)
    chosen = face_array[np.asarray(faces, dtype=np.int64)]
    used = np.unique(chosen.reshape(-1))
    local = np.asarray(vertices, dtype=np.float64)[used]
    remap = {int(origin): index for index, origin in enumerate(used)}
    remapped = np.asarray(
        [[remap[int(index)] for index in face] for face in chosen],
        dtype=np.int64,
    )
    if len(local) < 3 or len(remapped) < 1:
        return None
    return local, remapped


def _require_on_surface(
    crown_vertices: np.ndarray,
    crown_faces: np.ndarray,
    translation: list[float],
) -> None:
    import trimesh

    mesh = trimesh.Trimesh(crown_vertices, crown_faces, process=False)
    point = np.asarray([translation], dtype=np.float64)
    _closest, distance, _face = trimesh.proximity.closest_point(mesh, point)
    if not math.isfinite(float(distance[0])) or float(distance[0]) > _SURFACE_TOLERANCE:
        raise ApplianceError("The attachment transform is not on the crown surface.")


def _clearance(
    staging: dict[str, Any],
    index: int,
    pair: list[str],
    *,
    artifact: dict[str, Any] | None,
    vertices: np.ndarray | None,
    mesh_faces: np.ndarray | None,
) -> dict[str, Any]:
    if artifact is None or vertices is None or mesh_faces is None:
        return _unavailable("Crown surfaces were not supplied for geometric clearance.")
    left = _posed_crown(staging, index, pair[0], artifact, vertices, mesh_faces)
    right = _posed_crown(staging, index, pair[1], artifact, vertices, mesh_faces)
    if left is None or right is None:
        return _unavailable("Geometric clearance needs two crown surfaces.")
    measured = measure_surface_clearance(
        left[0],
        left[1],
        right[0],
        right[1],
        tooth_a=pair[0],
        tooth_b=pair[1],
        setup_version_id=str(staging.get("source_setup_version")),
    )
    if measured.clearance is None:
        return _unavailable("Geometric clearance is not available for this pair.")
    return {
        "availability": "COMPUTED",
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "source": "crown_mesh_clearance",
        "method": "geometric_engine_mesh_clearance",
        "value": measured.clearance,
        "overlap_depth": measured.depth,
        "clinical_limit": False,
        "clinical_appropriateness": "NOT_AVAILABLE",
        "ipr_amount": False,
    }


def _posed_crown(
    staging: dict[str, Any],
    index: int,
    instance_id: str,
    artifact: dict[str, Any],
    vertices: np.ndarray,
    mesh_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    crown = _crown(artifact, instance_id, vertices, mesh_faces)
    if crown is None or index >= len(staging.get("stages") or []):
        return None
    stage = staging["stages"][index]
    tooth = next(
        (item for item in stage.get("teeth") or [] if item.get("instance_id") == instance_id),
        None,
    )
    if not isinstance(tooth, dict):
        return None
    placement = tooth.get("placement") or {}
    if placement.get("truth_state") == "NOT_AVAILABLE":
        return None
    translation = (placement.get("translation") or {}).get("value")
    rotation = (placement.get("rotation") or {}).get("value")
    try:
        moved = _transform_vertices(crown[0], _translation(translation), _quaternion(rotation))
    except SetupFoundationError:
        return None
    return moved, crown[1]


def _mesh_hash(vertices: list[list[float]], faces: list[list[int]]) -> str:
    payload = json.dumps({"vertices": vertices, "faces": faces}, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _linked(record: dict[str, Any]) -> bool:
    return record.get("status") == "ACTIVE" and record.get("stale") is not True
