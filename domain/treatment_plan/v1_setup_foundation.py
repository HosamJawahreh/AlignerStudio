"""Treatment-setup foundation on a reviewed segmentation.

A setup is a derived planning record. It does not rewrite segmentation,
model output, or tooth intelligence.
"""

from __future__ import annotations

import copy
import math
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np

from domain.case.foundation import empty_prescription
from domain.tooth.v1_tooth_intelligence import CONTRACT_VERSION as ANATOMY_VERSION
from domain.tooth.v1_tooth_intelligence import build_tooth_intelligence

CONTRACT_VERSION = "v1-setup-foundation-1"
SETUP_STATUSES = frozenset(
    {"DRAFT", "PROPOSED", "DOCTOR_REFINED", "ACCEPTED_FOR_REVIEW"}
)
_ACTOR_ROLES = frozenset({"doctor", "technician", "reviewer"})
_PRESCRIPTION_FIELDS = (
    "treatment_goals",
    "movement_preferences",
    "staging_preferences",
    "ipr_preferences",
    "attachment_preferences",
    "notes",
    "constraints",
    "locks",
    "exclusions",
)
_IDENTITY = [1.0, 0.0, 0.0, 0.0]
_ZERO = [0.0, 0.0, 0.0]


class SetupFoundationError(ValueError):
    """A setup value is missing, stale, or not a valid doctor edit."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _actor(value: Any) -> str:
    role = str(value or "doctor").strip().lower()
    if role not in _ACTOR_ROLES:
        raise SetupFoundationError("Actor role must be doctor, technician, or reviewer.")
    return role


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "value": None,
        "reason": reason,
        "clinical": False,
        "clinically_verified": False,
        "treatment_success": False,
    }


def _finite_vector(value: Any, size: int, label: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != size:
        raise SetupFoundationError(f"{label} must be {size} numbers.")
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SetupFoundationError(f"{label} must be finite.") from exc
    if vector.shape != (size,) or not bool(np.isfinite(vector).all()):
        raise SetupFoundationError(f"{label} must be finite.")
    return [float(item) for item in vector]


def _translation(value: Any) -> list[float]:
    return _finite_vector(value, 3, "Translation")


def _quaternion(value: Any) -> list[float]:
    vector = _finite_vector(value, 4, "Rotation")
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        raise SetupFoundationError("Rotation has zero length.")
    if abs(length - 1.0) > 1e-6:
        raise SetupFoundationError("Rotation must already be a unit quaternion.")
    return vector


def _prescription_fields(prescription: dict[str, Any] | None) -> dict[str, Any]:
    stored = empty_prescription()
    source = prescription if isinstance(prescription, dict) else {}
    for field in _PRESCRIPTION_FIELDS:
        if field in source:
            stored[field] = copy.deepcopy(source[field])
    return stored


def _anatomy(artifact: dict[str, Any]) -> dict[str, Any]:
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else None
    if not isinstance(review, dict) or not review.get("instances"):
        raise SetupFoundationError("A reviewed segmentation is required.")
    existing = review.get("anatomy")
    if isinstance(existing, dict) and existing.get("contract_version") == ANATOMY_VERSION:
        return existing
    return build_tooth_intelligence(artifact)


def _movable(tooth: dict[str, Any]) -> bool:
    axis = tooth.get("axis") if isinstance(tooth.get("axis"), dict) else {}
    return (
        tooth.get("excluded_presentation") is not True
        and tooth.get("surface_availability") == "FACE_INDEX_PARTITION"
        and axis.get("kind") in {"CROWN_COMPUTED", "DOCTOR_ADJUSTED"}
        and isinstance(tooth.get("descriptors"), dict)
    )


def _placement(tooth: dict[str, Any], *, parent_version: int) -> dict[str, Any]:
    if not _movable(tooth):
        reason = "No reviewed crown surface and axis are available for a planning transform."
        return {
            "translation": _unavailable(reason),
            "rotation": _unavailable(reason),
            "axis_reference": _unavailable(reason),
            "current_transform": _unavailable(reason),
            "parent_version": parent_version,
            "truth_state": "NOT_AVAILABLE",
            "provenance": {
                "method": "not_available",
                "source_instance_id": tooth.get("instance_id"),
            },
        }
    axis = tooth["axis"]
    transform = {
        "translation": _ZERO.copy(),
        "rotation": _IDENTITY.copy(),
        "truth_state": "COMPUTED",
        "method": "baseline_identity",
        "algorithm_version": "1",
        "source_instance_id": tooth.get("instance_id"),
        "source_geometry_hash": axis.get("source_geometry_hash"),
        "parent_version": parent_version,
        "clinical": False,
        "clinically_verified": False,
    }
    return {
        "translation": {
            "state": "COMPUTED",
            "truth_state": "COMPUTED",
            "value": _ZERO.copy(),
            "clinical": False,
        },
        "rotation": {
            "state": "COMPUTED",
            "truth_state": "COMPUTED",
            "value": _IDENTITY.copy(),
            "clinical": False,
        },
        "axis_reference": {
            "state": axis.get("kind"),
            "truth_state": axis.get("truth_state") or "COMPUTED",
            "value": copy.deepcopy(axis.get("value")),
            "method": axis.get("method"),
            "source_geometry_hash": axis.get("source_geometry_hash"),
            "clinical_root_axis": False,
        },
        "current_transform": transform,
        "parent_version": parent_version,
        "truth_state": "COMPUTED",
        "provenance": {
            "method": "baseline_identity",
            "algorithm_version": "1",
            "source_instance_id": tooth.get("instance_id"),
            "source_geometry_hash": axis.get("source_geometry_hash"),
            "parent_version": parent_version,
        },
    }


def _setup_tooth(tooth: dict[str, Any]) -> dict[str, Any]:
    identity = tooth.get("doctor_authored_identity")
    label = identity.get("label") if isinstance(identity, dict) else None
    placement = _placement(tooth, parent_version=0)
    return {
        "instance_id": tooth.get("instance_id"),
        "source_instance_id": tooth.get("instance_id"),
        "doctor_authored_identity": copy.deepcopy(identity) if isinstance(identity, dict) else None,
        "identity_label": label,
        "fdi": None,
        "fdi_inferred": False,
        "model_class_is_identity": False,
        "geometry_availability": tooth.get("geometry_availability"),
        "surface_availability": tooth.get("surface_availability"),
        "excluded_presentation": bool(tooth.get("excluded_presentation")),
        "observed_centroid": copy.deepcopy((tooth.get("descriptors") or {}).get("centroid"))
        if isinstance(tooth.get("descriptors"), dict)
        else None,
        "baseline_placement": copy.deepcopy(placement),
        "placement": placement,
        "truth_state": placement["truth_state"]
        if placement["truth_state"] == "NOT_AVAILABLE"
        else "COMPUTED",
        "clinically_verified": False,
    }


def _arch_block(anatomy: dict[str, Any]) -> dict[str, Any]:
    arch = anatomy.get("arch") if isinstance(anatomy.get("arch"), dict) else {}
    centerline = arch.get("geometric_centerline")
    if not isinstance(centerline, dict):
        centerline = _unavailable("No geometric centerline is on the tooth intelligence.")
        centerline["clinical_midline"] = False
    return {
        "user_arch": arch.get("arch"),
        "user_arch_truth": arch.get("truth") or "NOT_AVAILABLE",
        "geometric_centerline": copy.deepcopy(centerline),
        "clinical_midline": copy.deepcopy(
            arch.get("clinical_midline")
            or _unavailable("No validated clinical midline is available.")
        ),
        "doctor_curve": _unavailable("No doctor arch curve has been recorded."),
        "descriptors": _unavailable(
            "Arch descriptors need a geometric centerline and crown centroids."
        ),
        "clinical_diagnosis": False,
    }


def _source_block(artifact: dict[str, Any], anatomy: dict[str, Any]) -> dict[str, Any]:
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    return {
        "segmentation_review_id": str(
            review.get("run_id") or anatomy.get("reviewed_result_id") or ""
        ),
        "model_snapshot_hash": str(review.get("model_snapshot_hash") or ""),
        "source_sha256": str(anatomy.get("source_sha256") or artifact.get("sha256") or ""),
        "prepared_sha256": str(anatomy.get("prepared_sha256") or ""),
        "tooth_intelligence_version": str(anatomy.get("contract_version") or ""),
        "tooth_intelligence_parent_version": anatomy.get("parent_version"),
        "tooth_intelligence_parent_snapshot_hash": str(anatomy.get("parent_snapshot_hash") or ""),
    }


def _empty_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "active_setup_id": None,
        "setups": [],
        "ranked": False,
        "clinically_verified": False,
    }


def _labels(document: dict[str, Any]) -> str:
    index = len(document.get("setups") or [])
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    suffix = alphabet[index] if index < len(alphabet) else str(index + 1)
    return f"Setup {suffix}"


def create_baseline(
    artifact: dict[str, Any],
    *,
    case_id: str,
    prescription: dict[str, Any] | None = None,
    prescription_state_hash: str | None = None,
    author_role: str = "doctor",
    document: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a baseline setup. The artifact and its anatomy are not written."""
    holder = document if isinstance(document, dict) else _empty_document(case_id)
    if holder.get("setups"):
        raise SetupFoundationError("A baseline already exists. Branch it to make an alternative.")
    anatomy = _anatomy(artifact)
    if not anatomy.get("teeth"):
        raise SetupFoundationError("A reviewed segmentation is required.")
    role = _actor(author_role)
    created = _now()
    setup_id = uuid.uuid4().hex
    teeth = [_setup_tooth(tooth) for tooth in anatomy.get("teeth") or [] if isinstance(tooth, dict)]
    setup = {
        "case_id": case_id,
        "setup_id": setup_id,
        "parent_setup_id": None,
        "parent_version": None,
        "version": 1,
        "status": "DRAFT",
        "label": _labels(holder),
        "created_at": created,
        "updated_at": created,
        "author_role": role,
        "source": _source_block(artifact, anatomy),
        "prescription": {
            "role": "DOCTOR_AUTHORED",
            "state_hash": prescription_state_hash,
            "fields": _prescription_fields(prescription),
            "satisfies_clinical_goals": False,
        },
        "truth_state": "COMPUTED",
        "provenance": {
            "method": "baseline_from_reviewed_segmentation",
            "algorithm_version": "1",
            "parent_version": 0,
            "author_role": role,
            "timestamp": created,
        },
        "validation_state": "REQUIRES_REVIEW",
        "clinically_verified": False,
        "fdi_required": False,
        "fdi_inferred": False,
        "teeth": teeth,
        "arch": _arch_block(anatomy),
        "edits": [],
        "history": [],
        "last_operation": "baseline",
        "last_affected_instances": [],
        "last_comment": "",
        "alternatives_ranked": False,
        "clinical_superiority": False,
    }
    setup["descriptors"] = _descriptors(setup)
    setup["arch"]["descriptors"] = _arch_descriptors(setup)
    holder = copy.deepcopy(holder)
    holder["case_id"] = case_id
    holder["active_setup_id"] = setup_id
    holder["setups"] = [setup]
    holder["clinically_verified"] = False
    return holder


def _find(document: dict[str, Any], setup_id: str) -> dict[str, Any]:
    found = next(
        (item for item in document.get("setups") or [] if item.get("setup_id") == setup_id),
        None,
    )
    if not isinstance(found, dict):
        raise SetupFoundationError("The setup was not found.")
    return found


def _tooth(setup: dict[str, Any], instance_id: str) -> dict[str, Any]:
    found = next(
        (item for item in setup.get("teeth") or [] if item.get("instance_id") == instance_id),
        None,
    )
    if not isinstance(found, dict):
        raise SetupFoundationError("The setup tooth was not found.")
    return found


def _remember_version(setup: dict[str, Any]) -> None:
    """Keep the current setup version. Later edits do not delete it."""
    placements = {
        str(tooth.get("instance_id")): copy.deepcopy(tooth.get("placement"))
        for tooth in setup.get("teeth") or []
        if isinstance(tooth, dict)
    }
    setup.setdefault("history", []).append(
        {
            "version": setup.get("version"),
            "parent_version": None if setup.get("version") == 1 else int(setup["version"]) - 1,
            "actor_role": setup.get("author_role"),
            "operation": setup.get("last_operation") or "baseline",
            "timestamp": setup.get("updated_at"),
            "affected_instances": list(setup.get("last_affected_instances") or []),
            "comment": setup.get("last_comment") or "",
            "validation_findings": list((setup.get("validation") or {}).get("findings") or []),
            "placements": placements,
            "clinically_verified": False,
        }
    )


def refine_tooth(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Record a doctor transform. Source segmentation is not an argument and is not written."""
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    tooth = _tooth(setup, str(payload.get("instance_id") or ""))
    current = tooth["placement"].get("current_transform")
    if not isinstance(current, dict) or current.get("truth_state") == "NOT_AVAILABLE":
        raise SetupFoundationError("No planning transform is available to refine.")
    _remember_version(setup)
    translation = _translation(payload.get("translation"))
    rotation = _quaternion(payload.get("rotation"))
    previous = {
        "translation": copy.deepcopy(current.get("translation")),
        "rotation": copy.deepcopy(current.get("rotation")),
    }
    role = _actor(payload.get("actor_role"))
    parent_version = setup["version"]
    updated = {
        "translation": translation,
        "rotation": rotation,
        "truth_state": "PROPOSED",
        "method": "doctor_setup_refinement",
        "algorithm_version": "1",
        "source_instance_id": tooth.get("source_instance_id"),
        "source_geometry_hash": current.get("source_geometry_hash"),
        "parent_version": parent_version,
        "actor_role": role,
        "comment": str(payload.get("comment") or ""),
        "timestamp": _now(),
        "clinical": False,
        "clinically_verified": False,
        "rewrites_model_output": False,
        "coordinate_frame": str(payload.get("coordinate_frame") or "WORLD"),
        "operation": str(payload.get("operation") or "refine"),
    }
    tooth["placement"]["current_transform"] = updated
    tooth["placement"]["translation"] = {
        "state": "PROPOSED",
        "truth_state": "PROPOSED",
        "value": translation,
        "clinical": False,
    }
    tooth["placement"]["rotation"] = {
        "state": "PROPOSED",
        "truth_state": "PROPOSED",
        "value": rotation,
        "clinical": False,
    }
    tooth["placement"]["truth_state"] = "PROPOSED"
    tooth["truth_state"] = "PROPOSED"
    setup["edits"].append(
        {
            "kind": "tooth_transform",
            "instance_id": tooth.get("instance_id"),
            "actor_role": role,
            "timestamp": updated["timestamp"],
            "previous": previous,
            "value": {"translation": translation, "rotation": rotation},
            "comment": updated["comment"],
            "parent_version": parent_version,
            "setup_id": setup["setup_id"],
            "coordinate_frame": str(payload.get("coordinate_frame") or "WORLD"),
            "operation": str(payload.get("operation") or "refine"),
        }
    )
    setup["version"] = parent_version + 1
    setup["last_operation"] = str(payload.get("operation") or "refine")
    setup["last_affected_instances"] = [tooth.get("instance_id")]
    setup["last_comment"] = updated["comment"]
    setup["coordinate_frame"] = str(payload.get("coordinate_frame") or "WORLD")
    setup["status"] = "DOCTOR_REFINED"
    setup["truth_state"] = "PROPOSED"
    setup["updated_at"] = updated["timestamp"]
    setup["author_role"] = role
    setup["clinically_verified"] = False
    setup["descriptors"] = _descriptors(setup)
    document["active_setup_id"] = setup["setup_id"]
    return document


def adjust_arch(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    points = payload.get("control_points")
    if not isinstance(points, list) or len(points) < 2:
        raise SetupFoundationError("An arch curve needs at least two control points.")
    cleaned = [_translation(point) for point in points]
    role = _actor(payload.get("actor_role"))
    previous = copy.deepcopy(setup["arch"].get("doctor_curve"))
    parent_version = setup["version"]
    timestamp = _now()
    setup["arch"]["doctor_curve"] = {
        "state": "DOCTOR_AUTHORED",
        "truth_state": "DOCTOR_AUTHORED",
        "value": cleaned,
        "method": "doctor_arch_curve",
        "actor_role": role,
        "timestamp": timestamp,
        "comment": str(payload.get("comment") or ""),
        "parent_version": parent_version,
        "clinical_midline": False,
        "clinical_diagnosis": False,
        "clinically_verified": False,
    }
    setup["edits"].append(
        {
            "kind": "arch_curve",
            "actor_role": role,
            "timestamp": timestamp,
            "previous": previous,
            "value": cleaned,
            "comment": str(payload.get("comment") or ""),
            "parent_version": parent_version,
            "setup_id": setup["setup_id"],
        }
    )
    setup["version"] = parent_version + 1
    setup["status"] = "DOCTOR_REFINED"
    setup["updated_at"] = timestamp
    setup["clinically_verified"] = False
    document["active_setup_id"] = setup["setup_id"]
    return document


def branch_setup(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    parent = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    role = _actor(payload.get("actor_role"))
    created = _now()
    child = copy.deepcopy(parent)
    child["setup_id"] = uuid.uuid4().hex
    child["parent_setup_id"] = parent["setup_id"]
    child["parent_version"] = parent["version"]
    child["version"] = 1
    child["status"] = "DRAFT"
    child["label"] = str(payload.get("label") or _labels(document))
    child["created_at"] = created
    child["updated_at"] = created
    child["author_role"] = role
    child["clinically_verified"] = False
    child["alternatives_ranked"] = False
    child["clinical_superiority"] = False
    child["provenance"] = {
        "method": "branch_from_setup",
        "algorithm_version": "1",
        "parent_setup_id": parent["setup_id"],
        "parent_version": parent["version"],
        "author_role": role,
        "timestamp": created,
    }
    document["setups"].append(child)
    document["active_setup_id"] = child["setup_id"]
    document["ranked"] = False
    return document


def set_setup_status(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    setup = _find(document, str(payload.get("setup_id") or document.get("active_setup_id") or ""))
    status = str(payload.get("status") or "")
    if status not in SETUP_STATUSES:
        raise SetupFoundationError(
            "Setup status must be draft, proposed, doctor refined, or accepted for review."
        )
    role = _actor(payload.get("actor_role"))
    parent_version = setup["version"]
    timestamp = _now()
    setup["edits"].append(
        {
            "kind": "status",
            "actor_role": role,
            "timestamp": timestamp,
            "previous": setup.get("status"),
            "value": status,
            "comment": str(payload.get("comment") or ""),
            "parent_version": parent_version,
            "setup_id": setup["setup_id"],
            "clinical_verification": False,
        }
    )
    setup["status"] = status
    setup["version"] = parent_version + 1
    setup["updated_at"] = timestamp
    setup["author_role"] = role
    setup["clinically_verified"] = False
    if status == "PROPOSED":
        setup["truth_state"] = "PROPOSED"
    document["active_setup_id"] = setup["setup_id"]
    document["clinically_verified"] = False
    return document


def _quat_multiply(left: list[float], right: list[float]) -> list[float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return [
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ]


def _rotation_degrees(baseline: list[float], current: list[float]) -> float:
    inverse = [baseline[0], -baseline[1], -baseline[2], -baseline[3]]
    delta = _quat_multiply(current, inverse)
    cosine = min(1.0, abs(float(delta[0])))
    return float(math.degrees(2.0 * math.acos(cosine)))


def _descriptors(setup: dict[str, Any]) -> dict[str, Any]:
    rows = []
    positioned: list[tuple[str, np.ndarray]] = []
    for tooth in setup.get("teeth") or []:
        current = (tooth.get("placement") or {}).get("current_transform")
        baseline = (tooth.get("baseline_placement") or {}).get("current_transform")
        if not isinstance(current, dict) or current.get("truth_state") == "NOT_AVAILABLE":
            rows.append(
                {
                    "instance_id": tooth.get("instance_id"),
                    **_unavailable("Displacement needs a planning transform."),
                }
            )
            continue
        base_translation = np.asarray(baseline.get("translation"), dtype=np.float64)
        current_translation = np.asarray(current.get("translation"), dtype=np.float64)
        delta = current_translation - base_translation
        rows.append(
            {
                "instance_id": tooth.get("instance_id"),
                "state": "COMPUTED",
                "truth_state": "COMPUTED",
                "translation_delta": [float(item) for item in delta],
                "translation_magnitude": float(np.linalg.norm(delta)),
                "rotation_delta_degrees": _rotation_degrees(
                    list(baseline.get("rotation") or _IDENTITY),
                    list(current.get("rotation") or _IDENTITY),
                ),
                "method": "baseline_transform_delta",
                "algorithm_version": "1",
                "clinical": False,
                "treatment_success": False,
                "clinical_diagnosis": False,
            }
        )
        centroid = tooth.get("observed_centroid")
        if isinstance(centroid, list):
            positioned.append(
                (
                    str(tooth.get("instance_id")),
                    np.asarray(centroid, dtype=np.float64) + current_translation,
                )
            )
    spacing = _unavailable("Spacing candidates need crown centroids.")
    if len(positioned) >= 2:
        pairs = []
        for left_id, left_point in positioned:
            nearest_id = None
            nearest = None
            for right_id, right_point in positioned:
                if right_id == left_id:
                    continue
                distance = float(np.linalg.norm(left_point - right_point))
                if nearest is None or distance < nearest:
                    nearest = distance
                    nearest_id = right_id
            if nearest_id is not None:
                pairs.append(
                    {
                        "instance_id": left_id,
                        "nearest_instance_id": nearest_id,
                        "separation": nearest,
                        "basis": "setup_centroid",
                        "identity": "geometry_derived",
                        "fdi": None,
                    }
                )
        spacing = {
            "state": "COMPUTED",
            "truth_state": "COMPUTED",
            "pairs": pairs,
            "clinical_crowding": False,
            "clinical_spacing": False,
            "clinical_diagnosis": False,
            "treatment_success": False,
            "method": "transformed_centroid_separation",
            "algorithm_version": "1",
        }
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "teeth": rows,
        "spacing": spacing,
        "clinical_diagnosis": False,
        "treatment_success": False,
        "method": "baseline_transform_delta",
        "algorithm_version": "1",
    }


def _arch_descriptors(setup: dict[str, Any]) -> dict[str, Any]:
    centerline = (setup.get("arch") or {}).get("geometric_centerline") or {}
    value = centerline.get("value") if isinstance(centerline, dict) else None
    if centerline.get("state") != "COMPUTED" or not isinstance(value, dict):
        body = _unavailable("Arch descriptors need a geometric centerline and crown centroids.")
        body["clinical_diagnosis"] = False
        body["clinical_midline"] = False
        return body
    origin = np.asarray(value.get("origin"), dtype=np.float64)
    direction = np.asarray(value.get("direction"), dtype=np.float64)
    if origin.shape != (3,) or direction.shape != (3,) or not bool(np.isfinite(origin).all()):
        raise SetupFoundationError("The geometric centerline is not finite.")
    offsets = []
    for tooth in setup.get("teeth") or []:
        centroid = tooth.get("observed_centroid")
        current = (tooth.get("placement") or {}).get("current_transform") or {}
        translation = current.get("translation")
        if not isinstance(centroid, list) or not isinstance(translation, list):
            continue
        point = np.asarray(centroid, dtype=np.float64) + np.asarray(translation, dtype=np.float64)
        offset = point - origin
        along = float(np.dot(offset, direction))
        perpendicular = float(np.linalg.norm(offset - along * direction))
        offsets.append(
            {
                "instance_id": tooth.get("instance_id"),
                "along": along,
                "perpendicular": perpendicular,
                "fdi": None,
            }
        )
    if len(offsets) < 2:
        body = _unavailable("Arch descriptors need crown centroids.")
        body["clinical_diagnosis"] = False
        return body
    widths = [item["perpendicular"] for item in offsets]
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "positions": offsets,
        "max_perpendicular": max(widths),
        "method": "centroid_to_geometric_centerline",
        "algorithm_version": "1",
        "clinical_midline": False,
        "clinical_diagnosis": False,
        "treatment_success": False,
    }


def require_current(setup: dict[str, Any], artifact: dict[str, Any]) -> None:
    anatomy = _anatomy(artifact)
    source = setup.get("source") if isinstance(setup.get("source"), dict) else {}
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    review_id = str(review.get("run_id") or "")
    if source.get("segmentation_review_id") != review_id:
        raise SetupFoundationError("The setup source review is stale.")
    snapshot = str(review.get("model_snapshot_hash") or "")
    if source.get("model_snapshot_hash") != snapshot:
        raise SetupFoundationError("The setup source review is stale.")
    if source.get("tooth_intelligence_version") != str(anatomy.get("contract_version") or ""):
        raise SetupFoundationError("The setup tooth-intelligence version is stale.")
    if source.get("tooth_intelligence_parent_version") != anatomy.get("parent_version"):
        raise SetupFoundationError("The setup tooth-intelligence version is stale.")
    if source.get("source_sha256") and anatomy.get("source_sha256"):
        if source.get("source_sha256") != anatomy.get("source_sha256"):
            raise SetupFoundationError("The setup source hash does not match the review.")


def _walk_parents(document: dict[str, Any], setup: dict[str, Any]) -> str | None:
    seen: set[str] = set()
    current = setup
    while current.get("parent_setup_id"):
        parent_id = str(current.get("parent_setup_id"))
        if parent_id in seen:
            return "branch_cycle"
        seen.add(parent_id)
        parent = next(
            (item for item in document.get("setups") or [] if item.get("setup_id") == parent_id),
            None,
        )
        if parent is None:
            return "missing_parent"
        parent_review = parent.get("source", {}).get("segmentation_review_id")
        child_review = setup.get("source", {}).get("segmentation_review_id")
        if parent_review != child_review:
            return "branch_integrity"
        current = parent
    return None


def validate_setup(
    setup: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
    document: dict[str, Any] | None = None,
) -> list[str]:
    """Return validation failures. Invalid values are not repaired."""
    reasons: list[str] = []
    if setup.get("clinically_verified") is True or setup.get("fdi_inferred") is True:
        reasons.append("clinical_claim")
    if setup.get("clinical_superiority") is True or setup.get("alternatives_ranked") is True:
        reasons.append("ranked_alternative")
    source = setup.get("source") if isinstance(setup.get("source"), dict) else {}
    required = (
        "segmentation_review_id",
        "source_sha256",
        "tooth_intelligence_version",
    )
    if any(source.get(name) in (None, "") for name in required):
        reasons.append("provenance_incomplete")
    if not setup.get("setup_id") or not setup.get("author_role") or not setup.get("created_at"):
        reasons.append("provenance_incomplete")
    if setup.get("status") not in SETUP_STATUSES:
        reasons.append("invalid_status")
    if document is not None:
        branch_reason = _walk_parents(document, setup)
        if branch_reason:
            reasons.append(branch_reason)
    if artifact is not None:
        try:
            require_current(setup, artifact)
        except SetupFoundationError:
            reasons.append("stale_source")
        session = artifact.get("segmentation")
        session = session if isinstance(session, dict) else {}
        review = session.get("review") if isinstance(session.get("review"), dict) else {}
        known = {
            item.get("instance_id")
            for item in review.get("instances") or []
            if isinstance(item, dict)
        }
        prepared = source.get("prepared_sha256")
        for instance in review.get("instances") or []:
            geometry = instance.get("geometry_ref")
            geometry = geometry if isinstance(geometry, dict) else {}
            if prepared and geometry.get("prepared_sha256") not in (None, "", prepared):
                reasons.append("source_hash_mismatch")
    else:
        known = None
    for tooth in setup.get("teeth") or []:
        if tooth.get("fdi_inferred") is True or tooth.get("fdi") is not None:
            reasons.append("fdi_inferred")
        placement_state = (tooth.get("placement") or {}).get("truth_state")
        if tooth.get("excluded_presentation") and placement_state != "NOT_AVAILABLE":
            reasons.append("presentation_geometry")
        if known is not None and tooth.get("source_instance_id") not in known:
            reasons.append("missing_geometry_reference")
        current = (tooth.get("placement") or {}).get("current_transform")
        if isinstance(current, dict) and current.get("truth_state") != "NOT_AVAILABLE":
            try:
                _translation(current.get("translation"))
                _quaternion(current.get("rotation"))
            except SetupFoundationError:
                reasons.append("invalid_transform")
            if not current.get("method") or current.get("parent_version") is None:
                reasons.append("provenance_incomplete")
    return list(dict.fromkeys(reasons))


def apply_setup_action(
    document: dict[str, Any] | None,
    artifact: dict[str, Any],
    payload: dict[str, Any],
    *,
    case_id: str,
    prescription: dict[str, Any] | None = None,
    prescription_state_hash: str | None = None,
) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    holder = document if isinstance(document, dict) else _empty_document(case_id)
    if action != "create_baseline" and holder.get("setups"):
        current = _find(
            holder,
            str(payload.get("setup_id") or holder.get("active_setup_id") or ""),
        )
        require_current(current, artifact)
    if action == "create_baseline":
        result = create_baseline(
            artifact,
            case_id=case_id,
            prescription=prescription,
            prescription_state_hash=prescription_state_hash,
            author_role=str(payload.get("actor_role") or "doctor"),
            document=holder,
        )
    elif action == "refine":
        result = refine_tooth(holder, payload)
    elif action == "commit":
        from domain.treatment_plan.v1_setup_movement import commit_movement

        result = commit_movement(holder, artifact, payload, prescription=prescription)
    elif action == "preview":
        from domain.treatment_plan.v1_setup_movement import preview_movement

        preview_movement(holder, artifact, payload, prescription=prescription)
        result = holder
    elif action == "cancel":
        from domain.treatment_plan.v1_setup_movement import cancel_movement

        result = cancel_movement(holder, payload)
    elif action == "reset":
        from domain.treatment_plan.v1_setup_movement import reset_tooth

        result = reset_tooth(holder, artifact, payload, prescription=prescription)
    elif action == "restore":
        from domain.treatment_plan.v1_setup_movement import restore_version

        result = restore_version(holder, payload)
    elif action == "adjust_arch":
        result = adjust_arch(holder, payload)
    elif action == "branch":
        result = branch_setup(holder, payload)
    elif action == "set_status":
        result = set_setup_status(holder, payload)
    else:
        raise SetupFoundationError("Unknown setup action.")
    from domain.treatment_plan.v1_setup_movement import movement_constraints

    for setup in result.get("setups") or []:
        if not isinstance(setup.get("constraints"), dict):
            setup["constraints"] = movement_constraints(prescription)
    for setup in result.get("setups") or []:
        setup["validation"] = {
            "findings": validate_setup(setup, artifact=artifact, document=result),
            "repaired": False,
        }
    return result
