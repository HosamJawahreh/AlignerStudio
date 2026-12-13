"""Versioned staging derived from a treatment setup.

Linear interpolation is a geometric proposal. It does not invent a clinical
movement limit, IPR amount, or attachment shape. The source setup is not written.
"""

from __future__ import annotations

import copy
import math
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np

from domain.case.foundation import empty_prescription
from domain.treatment_plan.v1_appliances import (
    create_auxiliary,
    create_ipr_record,
    edit_attachment,
    edit_ipr_record,
    empty_appliance_fields,
    mark_appliance_stale,
    place_attachment,
    reassign_ipr_stage,
    remove_attachment,
    remove_ipr_record,
    retarget_branch_records,
    validate_appliances,
)
from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    _find,
    _quaternion,
    _translation,
)
from domain.treatment_plan.v1_setup_movement import geometric_contact, movement_constraints

STAGING_STATUSES = frozenset(
    {"DRAFT", "PROPOSED", "DOCTOR_REFINED", "ACCEPTED_FOR_REVIEW"}
)
ALGORITHM = "linear_transform_interpolation"
ALGORITHM_VERSION = "1"
_TOLERANCE = 1e-5


class StagingError(SetupFoundationError):
    """A staging value is missing, stale, or not a valid doctor edit."""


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
        "validation": "not_checked",
        "reason": reason,
        "clinical_limit": False,
        "clinical_diagnosis": False,
    }


def _slerp(start: list[float], end: list[float], factor: float) -> list[float]:
    left = np.asarray(_quaternion(start), dtype=np.float64)
    right = np.asarray(_quaternion(end), dtype=np.float64)
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right = -right
        dot = -dot
    if dot > 0.9995:
        blended = left + factor * (right - left)
        length = float(np.linalg.norm(blended))
        if length == 0.0:
            raise StagingError("Rotation interpolation collapsed.")
        blended = blended / length
        return [float(item) for item in blended]
    dot = min(1.0, dot)
    theta = math.acos(dot)
    sine = math.sin(theta)
    if sine == 0.0:
        raise StagingError("Rotation interpolation collapsed.")
    weight_start = math.sin((1.0 - factor) * theta) / sine
    weight_end = math.sin(factor * theta) / sine
    blended = weight_start * left + weight_end * right
    return _quaternion([float(item) for item in blended])


def _lerp(start: list[float], end: list[float], factor: float) -> list[float]:
    left = np.asarray(_translation(start), dtype=np.float64)
    right = np.asarray(_translation(end), dtype=np.float64)
    blended = (1.0 - factor) * left + factor * right
    if not bool(np.isfinite(blended).all()):
        raise StagingError("Translation interpolation is not finite.")
    return [float(item) for item in blended]


def _active_setup(document: dict[str, Any], setup_id: str | None) -> dict[str, Any]:
    if not document.get("setups"):
        raise StagingError("A treatment setup is required.")
    return _find(document, str(setup_id or document.get("active_setup_id") or ""))


def _endpoints(setup: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for tooth in setup.get("teeth") or []:
        if not isinstance(tooth, dict):
            continue
        baseline = (tooth.get("baseline_placement") or {}).get("current_transform")
        target = (tooth.get("placement") or {}).get("current_transform")
        available = (
            isinstance(baseline, dict)
            and isinstance(target, dict)
            and baseline.get("truth_state") != "NOT_AVAILABLE"
            and target.get("truth_state") != "NOT_AVAILABLE"
        )
        if available:
            _translation(baseline.get("translation"))
            _quaternion(baseline.get("rotation"))
            _translation(target.get("translation"))
            _quaternion(target.get("rotation"))
        rows.append(
            {
                "instance_id": tooth.get("instance_id"),
                "available": available,
                "baseline_translation": None if not available else list(baseline["translation"]),
                "baseline_rotation": None if not available else list(baseline["rotation"]),
                "target_translation": None if not available else list(target["translation"]),
                "target_rotation": None if not available else list(target["rotation"]),
            }
        )
    if not rows:
        raise StagingError("The setup has no teeth to stage.")
    return rows


def _pose(row: dict[str, Any], factor: float) -> dict[str, Any]:
    if not row["available"]:
        missing = _unavailable("This tooth has no planning transform to stage.")
        return {
            "translation": missing,
            "rotation": missing,
            "truth_state": "NOT_AVAILABLE",
            "unchanged": False,
        }
    translation = _lerp(row["baseline_translation"], row["target_translation"], factor)
    rotation = _slerp(row["baseline_rotation"], row["target_rotation"], factor)
    same = translation == row["baseline_translation"] and rotation == row["baseline_rotation"]
    return {
        "translation": {
            "state": "PROPOSED",
            "truth_state": "PROPOSED",
            "value": translation,
            "clinical": False,
        },
        "rotation": {
            "state": "PROPOSED",
            "truth_state": "PROPOSED",
            "value": rotation,
            "clinical": False,
        },
        "truth_state": "PROPOSED",
        "unchanged": same
        or (
            row["baseline_translation"] == row["target_translation"]
            and row["baseline_rotation"] == row["target_rotation"]
        ),
    }


def _delta(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    if current.get("truth_state") == "NOT_AVAILABLE":
        return _unavailable("Stage delta needs a planning transform.")
    if previous is None or previous.get("truth_state") == "NOT_AVAILABLE":
        return _unavailable("Stage delta needs a previous planning transform.")
    start = np.asarray(previous["translation"]["value"], dtype=np.float64)
    end = np.asarray(current["translation"]["value"], dtype=np.float64)
    change = end - start
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "translation_delta": [float(item) for item in change],
        "translation_magnitude": float(np.linalg.norm(change)),
        "method": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "clinical_diagnosis": False,
        "treatment_success": False,
    }


def _build_stages(
    staging_id: str,
    endpoints: list[dict[str, Any]],
    count: int,
    setup_version: int,
) -> list[dict[str, Any]]:
    if count < 2:
        raise StagingError("Staging needs a baseline stage and a target stage.")
    stages = []
    previous_poses: dict[str, dict[str, Any]] | None = None
    for index in range(count):
        factor = index / (count - 1)
        stage_id = f"{staging_id}-{index}"
        teeth = []
        for row in endpoints:
            pose = _pose(row, factor)
            teeth.append(
                {
                    "instance_id": row["instance_id"],
                    "placement": pose,
                    "unchanged": pose["unchanged"],
                    "delta_from_previous": _delta(
                        None
                        if previous_poses is None
                        else previous_poses.get(str(row["instance_id"])),
                        pose,
                    ),
                    "displacement_from_baseline": _delta(_pose(row, 0.0), pose)
                    if row["available"]
                    else _unavailable("Displacement needs a planning transform."),
                }
            )
        operation = "baseline" if index == 0 else "target" if index == count - 1 else "interpolated"
        stages.append(
            {
                "stage_id": stage_id,
                "stage_index": index,
                "parent_stage_id": None if index == 0 else f"{staging_id}-{index - 1}",
                "factor": factor,
                "source_setup_version": setup_version,
                "operation": operation,
                "teeth": teeth,
                "ipr_event_ids": [],
                "attachment_event_ids": [],
                "constraints": _stage_constraints(),
                "geometric_contact": _unavailable(
                    "Crown surfaces were not supplied for this stage."
                ),
                "validation_findings": [],
                "comment": "",
                "provenance": {
                    "method": ALGORITHM,
                    "algorithm_version": ALGORITHM_VERSION,
                    "interpolation_mode": "LINEAR",
                    "factor": factor,
                    "clinically_verified": False,
                    "clinically_approved": False,
                },
                "truth_state": "PROPOSED" if operation != "baseline" else "COMPUTED",
                "clinically_verified": False,
            }
        )
        previous_poses = {str(tooth["instance_id"]): tooth["placement"] for tooth in teeth}
    return stages


def _stage_constraints() -> dict[str, Any]:
    report = movement_constraints(None)
    report["auxiliary_constraints"] = _unavailable("Auxiliary constraints are not in this stage.")
    return report


def _contact_for_stages(
    stages: list[dict[str, Any]],
    artifact: dict[str, Any] | None,
    vertices: np.ndarray | None,
    mesh_faces: np.ndarray | None,
) -> None:
    if artifact is None or vertices is None or mesh_faces is None:
        return
    for stage in stages:
        proxy = {
            "teeth": [
                {
                    "instance_id": tooth["instance_id"],
                    "placement": {"current_transform": _contact_transform(tooth["placement"])},
                }
                for tooth in stage["teeth"]
            ]
        }
        stage["geometric_contact"] = geometric_contact(
            proxy,
            artifact,
            vertices=vertices,
            mesh_faces=mesh_faces,
        )


def _contact_transform(placement: dict[str, Any]) -> dict[str, Any]:
    if placement.get("truth_state") == "NOT_AVAILABLE":
        return {"truth_state": "NOT_AVAILABLE"}
    return {
        "truth_state": "PROPOSED",
        "translation": placement["translation"]["value"],
        "rotation": placement["rotation"]["value"],
    }


def _prescription_block(
    prescription: dict[str, Any] | None,
    state_hash: str | None,
) -> dict[str, Any]:
    fields = empty_prescription()
    source = prescription if isinstance(prescription, dict) else {}
    for key in fields:
        if key in source:
            fields[key] = copy.deepcopy(source[key])
    return {
        "role": "DOCTOR_AUTHORED",
        "state_hash": state_hash,
        "fields": fields,
        "satisfies_clinical_goals": False,
        "movement_limit": _unavailable("No clinically validated movement limit is authored."),
    }


def _empty_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": "v1-staging-1",
        "case_id": case_id,
        "active_staging_id": None,
        "stagings": [],
        "ranked": False,
        "clinically_verified": False,
    }


def generate_staging(
    setup_document: dict[str, Any],
    *,
    case_id: str,
    stage_count: int,
    prescription: dict[str, Any] | None = None,
    prescription_state_hash: str | None = None,
    author_role: str = "doctor",
    setup_id: str | None = None,
    document: dict[str, Any] | None = None,
    artifact: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Create staging from the current setup target. The setup document is not written."""
    holder = document if isinstance(document, dict) else _empty_document(case_id)
    if holder.get("stagings"):
        raise StagingError("A staging plan already exists. Branch it to make an alternative.")
    setup = _active_setup(setup_document, setup_id)
    count = int(stage_count)
    endpoints = _endpoints(setup)
    role = _actor(author_role)
    created = _now()
    staging_id = uuid.uuid4().hex
    stages = _build_stages(staging_id, endpoints, count, int(setup["version"]))
    _contact_for_stages(stages, artifact, vertices, mesh_faces)
    staging = {
        "case_id": case_id,
        "staging_id": staging_id,
        "parent_staging_id": None,
        "parent_version": None,
        "version": 1,
        "source_setup_id": setup["setup_id"],
        "source_setup_version": setup["version"],
        "stage_count": count,
        "derived_stage_count": count,
        "current_stage_index": 0,
        "status": "PROPOSED",
        "author_role": role,
        "created_at": created,
        "updated_at": created,
        "prescription": _prescription_block(prescription, prescription_state_hash),
        "endpoints": endpoints,
        "stages": stages,
        "ipr_events": [],
        "attachment_events": [],
        **empty_appliance_fields(),
        "history": [],
        "provenance": {
            "method": ALGORITHM,
            "algorithm_version": ALGORITHM_VERSION,
            "interpolation_mode": "LINEAR",
            "author_role": role,
            "timestamp": created,
            "movement_limit": "NOT_AVAILABLE",
        },
        "validation_findings": [],
        "truth_state": "PROPOSED",
        "validation_state": "REQUIRES_REVIEW",
        "stages_stale": False,
        "clinically_verified": False,
        "clinically_approved": False,
        "ranked": False,
    }
    holder = copy.deepcopy(holder)
    holder["case_id"] = case_id
    holder["active_staging_id"] = staging_id
    holder["stagings"] = [staging]
    holder["clinically_verified"] = False
    return holder


def _staging(document: dict[str, Any], staging_id: str | None) -> dict[str, Any]:
    found = next(
        (
            item
            for item in document.get("stagings") or []
            if item.get("staging_id") == (staging_id or document.get("active_staging_id"))
        ),
        None,
    )
    if not isinstance(found, dict):
        raise StagingError("The staging plan was not found.")
    return found


def _require_setup(staging: dict[str, Any], setup_document: dict[str, Any]) -> dict[str, Any]:
    try:
        setup = _find(setup_document, str(staging.get("source_setup_id") or ""))
    except SetupFoundationError as exc:
        raise StagingError("The source setup is missing.") from exc
    if int(setup.get("version") or -1) != int(staging.get("source_setup_version") or -2):
        raise StagingError("The staging source setup version is stale.")
    return setup


def _remember(staging: dict[str, Any]) -> None:
    staging.setdefault("history", []).append(
        {
            "version": staging.get("version"),
            "parent_version": None if staging.get("version") == 1 else int(staging["version"]) - 1,
            "stage_count": staging.get("stage_count"),
            "status": staging.get("status"),
            "author_role": staging.get("author_role"),
            "timestamp": staging.get("updated_at"),
            "stages": copy.deepcopy(staging.get("stages")),
            "clinically_verified": False,
        }
    )


def set_stage_count(
    document: dict[str, Any],
    setup_document: dict[str, Any],
    payload: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    staging = _staging(document, payload.get("staging_id"))
    _require_setup(staging, setup_document)
    raw_count = payload.get("stage_count")
    if isinstance(raw_count, bool) or not isinstance(raw_count, int):
        raise StagingError("Stage count must be an integer.")
    count = raw_count
    if count < 2:
        raise StagingError("Staging needs a baseline stage and a target stage.")
    _remember(staging)
    staging["stages"] = _build_stages(
        staging["staging_id"],
        staging["endpoints"],
        count,
        int(staging["source_setup_version"]),
    )
    _contact_for_stages(staging["stages"], artifact, vertices, mesh_faces)
    _relink_events(staging)
    staging["stage_count"] = count
    staging["derived_stage_count"] = count
    staging["stages_stale"] = False
    staging["current_stage_index"] = min(int(staging.get("current_stage_index") or 0), count - 1)
    staging["version"] = int(staging["version"]) + 1
    staging["status"] = "DOCTOR_REFINED"
    staging["updated_at"] = _now()
    staging["author_role"] = _actor(payload.get("actor_role"))
    staging["clinically_verified"] = False
    mark_appliance_stale(staging, "stale_staging")
    return document


def _relink_events(staging: dict[str, Any]) -> None:
    for stage in staging["stages"]:
        stage["ipr_event_ids"] = []
        stage["attachment_event_ids"] = []
    count = len(staging["stages"])
    for event in staging.get("ipr_events") or []:
        index = int(event["stage_index"])
        if index < 0 or index >= count:
            raise StagingError("An IPR event references a stage that does not exist.")
        staging["stages"][index]["ipr_event_ids"].append(event["event_id"])
    for event in staging.get("attachment_events") or []:
        placement = int(event["placement_stage"])
        removal = int(event["removal_stage"])
        if placement < 0 or removal > count or removal <= placement:
            raise StagingError("An attachment event references a stage that does not exist.")
        for index in range(placement, removal):
            staging["stages"][index]["attachment_event_ids"].append(event["event_id"])


def add_ipr_event(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    staging = _staging(document, payload.get("staging_id"))
    index = payload.get("stage_index")
    instances = payload.get("affected_instances")
    if not isinstance(index, int) or not isinstance(instances, list) or len(instances) < 2:
        raise StagingError("An IPR event needs a stage and two instances.")
    if index < 0 or index >= len(staging["stages"]):
        raise StagingError("An IPR event references a stage that does not exist.")
    known = {tooth["instance_id"] for tooth in staging["stages"][0]["teeth"]}
    if any(item not in known for item in instances):
        raise StagingError("An IPR event references an instance that is not in the setup.")
    amount = payload.get("amount")
    if amount is None:
        amount_state = "NOT_AVAILABLE"
        amount_value = None
    else:
        try:
            amount_value = float(amount)
        except (TypeError, ValueError) as exc:
            raise StagingError("An IPR amount must be a finite number.") from exc
        if not math.isfinite(amount_value):
            raise StagingError("An IPR amount must be a finite number.")
        amount_state = "DOCTOR_AUTHORED"
    role = _actor(payload.get("actor_role"))
    event = {
        "event_id": uuid.uuid4().hex,
        "stage_index": index,
        "affected_instances": [str(item) for item in instances],
        "amount": amount_value,
        "amount_state": amount_state,
        "actor_role": role,
        "timestamp": _now(),
        "comment": str(payload.get("comment") or ""),
        "clinical_safety": False,
        "clinically_appropriate": False,
        "provenance": {
            "method": "doctor_ipr_event",
            "parent_version": staging["version"],
            "author_role": role,
        },
    }
    _remember(staging)
    staging.setdefault("ipr_events", []).append(event)
    staging["stages"][index]["ipr_event_ids"].append(event["event_id"])
    staging["version"] = int(staging["version"]) + 1
    staging["status"] = "DOCTOR_REFINED"
    staging["updated_at"] = event["timestamp"]
    staging["clinically_verified"] = False
    return document


def add_attachment_event(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    staging = _staging(document, payload.get("staging_id"))
    placement = payload.get("placement_stage")
    removal = payload.get("removal_stage")
    instance_id = str(payload.get("instance_id") or "")
    reference = str(payload.get("attachment_reference") or "").strip()
    if not isinstance(placement, int) or not isinstance(removal, int) or not reference:
        raise StagingError("An attachment event needs placement, removal, and a reference.")
    count = len(staging["stages"])
    if removal <= placement or placement < 0 or removal > count:
        raise StagingError("An attachment event references a stage that does not exist.")
    known = {tooth["instance_id"] for tooth in staging["stages"][0]["teeth"]}
    if instance_id not in known:
        raise StagingError("An attachment event references an instance that is not in the setup.")
    role = _actor(payload.get("actor_role"))
    event = {
        "event_id": uuid.uuid4().hex,
        "placement_stage": placement,
        "removal_stage": removal,
        "instance_id": instance_id,
        "attachment_reference": reference,
        "geometry_created": False,
        "actor_role": role,
        "timestamp": _now(),
        "comment": str(payload.get("comment") or ""),
        "provenance": {
            "method": "doctor_attachment_timing",
            "parent_version": staging["version"],
            "author_role": role,
        },
    }
    _remember(staging)
    staging.setdefault("attachment_events", []).append(event)
    for index in range(placement, removal):
        staging["stages"][index]["attachment_event_ids"].append(event["event_id"])
    staging["version"] = int(staging["version"]) + 1
    staging["status"] = "DOCTOR_REFINED"
    staging["updated_at"] = event["timestamp"]
    staging["clinically_verified"] = False
    return document


def branch_staging(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    parent = _staging(document, payload.get("staging_id"))
    role = _actor(payload.get("actor_role"))
    created = _now()
    child = copy.deepcopy(parent)
    child["staging_id"] = uuid.uuid4().hex
    child["parent_staging_id"] = parent["staging_id"]
    child["parent_version"] = parent["version"]
    child["version"] = 1
    child["status"] = "DRAFT"
    fallback = f"Staging {len(document.get('stagings') or []) + 1}"
    child["label"] = str(payload.get("label") or fallback)
    child["created_at"] = created
    child["updated_at"] = created
    child["author_role"] = role
    child["ranked"] = False
    child["clinically_verified"] = False
    child["provenance"] = {
        "method": "branch_from_staging",
        "parent_staging_id": parent["staging_id"],
        "parent_version": parent["version"],
        "author_role": role,
        "timestamp": created,
    }
    for index, stage in enumerate(child["stages"]):
        stage["stage_id"] = f"{child['staging_id']}-{index}"
        stage["parent_stage_id"] = None if index == 0 else f"{child['staging_id']}-{index - 1}"
    document["stagings"].append(child)
    document["active_staging_id"] = child["staging_id"]
    document["ranked"] = False
    retarget_branch_records(
        child,
        parent_staging_id=parent["staging_id"],
        parent_version=int(parent["version"]),
    )
    return document


def set_staging_status(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    staging = _staging(document, payload.get("staging_id"))
    status = str(payload.get("status") or "")
    if status not in STAGING_STATUSES:
        raise StagingError(
            "Staging status must be draft, proposed, doctor refined, or accepted for review."
        )
    _remember(staging)
    staging["status"] = status
    staging["version"] = int(staging["version"]) + 1
    staging["updated_at"] = _now()
    staging["author_role"] = _actor(payload.get("actor_role"))
    staging["clinically_verified"] = False
    if payload.get("comment"):
        index = int(payload.get("stage_index") or staging.get("current_stage_index") or 0)
        staging["stages"][index]["comment"] = str(payload["comment"])
    mark_appliance_stale(staging, "stale_staging")
    return document


def validate_staging(
    staging: dict[str, Any],
    *,
    setup_document: dict[str, Any] | None = None,
) -> list[str]:
    """Return validation failures. Invalid staging is not repaired."""
    reasons: list[str] = []
    if staging.get("clinically_verified") is True or staging.get("clinically_approved") is True:
        reasons.append("clinical_claim")
    if staging.get("ranked") is True:
        reasons.append("ranked_alternative")
    if staging.get("stages_stale") is True:
        reasons.append("stale_derived_stages")
    if int(staging.get("stage_count") or -1) != len(staging.get("stages") or []):
        reasons.append("inconsistent_stage_count")
    if staging.get("derived_stage_count") != staging.get("stage_count"):
        reasons.append("stale_derived_stages")
    source = staging.get("provenance") if isinstance(staging.get("provenance"), dict) else {}
    if (
        not staging.get("staging_id")
        or not staging.get("source_setup_id")
        or not source.get("method")
    ):
        reasons.append("provenance_incomplete")
    if setup_document is not None:
        try:
            _require_setup(staging, setup_document)
        except StagingError:
            reasons.append("stale_setup")
    seen_ids: set[str] = set()
    previous_index = -1
    endpoints = {row["instance_id"]: row for row in staging.get("endpoints") or []}
    for stage in staging.get("stages") or []:
        stage_id = str(stage.get("stage_id") or "")
        if stage_id in seen_ids or not stage_id:
            reasons.append("duplicate_stage_id")
        seen_ids.add(stage_id)
        index = stage.get("stage_index")
        if index != previous_index + 1:
            reasons.append("stage_ordering")
        previous_index = index if isinstance(index, int) else previous_index
        if index == 0 and stage.get("parent_stage_id") is not None:
            reasons.append("missing_parent_stage")
        expected_parent = f"{staging['staging_id']}-{index - 1}" if isinstance(index, int) else ""
        if isinstance(index, int) and index > 0 and stage.get("parent_stage_id") != expected_parent:
            reasons.append("missing_parent_stage")
        for tooth in stage.get("teeth") or []:
            placement = tooth.get("placement") or {}
            row = endpoints.get(tooth.get("instance_id"))
            if placement.get("truth_state") == "NOT_AVAILABLE":
                continue
            try:
                translation = _translation(placement["translation"]["value"])
                rotation = _quaternion(placement["rotation"]["value"])
            except SetupFoundationError:
                reasons.append("invalid_transform")
                continue
            if isinstance(row, dict) and row.get("available") and isinstance(index, int):
                count = len(staging.get("stages") or [])
                factor = 0.0 if count < 2 else index / (count - 1)
                expected_translation = _lerp(
                    row["baseline_translation"],
                    row["target_translation"],
                    factor,
                )
                expected_rotation = _slerp(row["baseline_rotation"], row["target_rotation"], factor)
                translation_error = np.linalg.norm(
                    np.asarray(translation) - np.asarray(expected_translation)
                )
                rotation_error = np.linalg.norm(
                    np.asarray(rotation) - np.asarray(expected_rotation)
                )
                if float(translation_error) > _TOLERANCE or float(rotation_error) > _TOLERANCE:
                    reasons.append("broken_interpolation")
    count = len(staging.get("stages") or [])
    for event in staging.get("ipr_events") or []:
        if not isinstance(event.get("stage_index"), int) or not 0 <= event["stage_index"] < count:
            reasons.append("invalid_ipr")
        if not event.get("provenance"):
            reasons.append("provenance_incomplete")
    for event in staging.get("attachment_events") or []:
        placement = event.get("placement_stage")
        removal = event.get("removal_stage")
        if (
            not isinstance(placement, int)
            or not isinstance(removal, int)
            or removal <= placement
            or placement < 0
            or removal > count
        ):
            reasons.append("invalid_attachment")
        if event.get("geometry_created") is True:
            reasons.append("attachment_geometry")
    return list(dict.fromkeys(reasons))


def note_setup_version(
    document: dict[str, Any] | None,
    setup_document: dict[str, Any],
) -> dict[str, Any] | None:
    """Mark staging stale when its source setup version changed. Stages are not rewritten."""
    if not isinstance(document, dict):
        return document
    for staging in document.get("stagings") or []:
        try:
            _require_setup(staging, setup_document)
        except StagingError:
            staging["stages_stale"] = True
            findings = list(staging.get("validation_findings") or [])
            if "stale_setup" not in findings:
                findings.append("stale_setup")
            staging["validation_findings"] = findings
            mark_appliance_stale(staging, "stale_setup")
    return document


def apply_staging_action(
    document: dict[str, Any] | None,
    setup_document: dict[str, Any],
    payload: dict[str, Any],
    *,
    case_id: str,
    prescription: dict[str, Any] | None = None,
    prescription_state_hash: str | None = None,
    artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    holder = document if isinstance(document, dict) else _empty_document(case_id)
    if action == "generate":
        result = generate_staging(
            setup_document,
            case_id=case_id,
            stage_count=int(payload.get("stage_count") or 0),
            prescription=prescription,
            prescription_state_hash=prescription_state_hash,
            author_role=str(payload.get("actor_role") or "doctor"),
            setup_id=payload.get("setup_id"),
            document=holder,
            artifact=artifact,
        )
    elif action == "set_stage_count":
        result = set_stage_count(holder, setup_document, payload, artifact=artifact)
    elif action == "add_ipr":
        result = add_ipr_event(holder, payload)
    elif action == "add_attachment":
        result = add_attachment_event(holder, payload)
    elif action == "create_ipr":
        result = holder
        create_ipr_record(_staging(holder, payload.get("staging_id")), payload, artifact=artifact)
    elif action == "edit_ipr":
        result = holder
        edit_ipr_record(_staging(holder, payload.get("staging_id")), payload)
    elif action == "remove_ipr":
        result = holder
        remove_ipr_record(_staging(holder, payload.get("staging_id")), payload)
    elif action == "reassign_ipr":
        result = holder
        reassign_ipr_stage(_staging(holder, payload.get("staging_id")), payload)
    elif action == "place_attachment":
        result = holder
        place_attachment(_staging(holder, payload.get("staging_id")), payload, artifact=artifact)
    elif action == "edit_attachment":
        result = holder
        edit_attachment(
            _staging(holder, payload.get("staging_id")),
            payload,
            artifact=artifact,
        )
    elif action == "remove_attachment":
        result = holder
        remove_attachment(_staging(holder, payload.get("staging_id")), payload)
    elif action == "create_auxiliary":
        result = holder
        create_auxiliary(_staging(holder, payload.get("staging_id")), payload)
    elif action == "branch":
        result = branch_staging(holder, payload)
    elif action == "set_status":
        result = set_staging_status(holder, payload)
    elif action == "set_current_stage":
        staging = _staging(holder, payload.get("staging_id"))
        index = payload.get("stage_index")
        if not isinstance(index, int) or not 0 <= index < len(staging["stages"]):
            raise StagingError("That stage is not in the plan.")
        staging["current_stage_index"] = index
        result = holder
    else:
        raise StagingError("Unknown staging action.")
    for staging in result.get("stagings") or []:
        staging["validation_findings"] = validate_staging(staging, setup_document=setup_document)
        staging["appliance_validation"] = validate_appliances(staging)
    return result
