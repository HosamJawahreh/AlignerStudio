"""FV-04 presentation contract for a sealed segmentation run.

Model instance ids and model class predictions stay model outputs.
Clinical tooth identity, FDI, axes, landmarks, roots, and occlusion stay unavailable.
This module does not edit sealed evidence.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from domain.tooth.segmentation_review import (
    REVIEW_AUTHORSHIP,
    SEMANTIC_IDENTITY_NOT_ESTABLISHED,
)

SCHEMA = "fv04-cad-interaction-1"
NOT_AVAILABLE = "NOT_AVAILABLE"
COMPUTED_GEOMETRIC = "COMPUTED_GEOMETRIC"


class CadInteractionError(ValueError):
    """The CAD presentation request is not a valid view of the sealed run."""


def build_cad_interaction(
    artifact: dict[str, Any],
    *,
    coordinates_by_instance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a sealed run into a CAD view. Sealed evidence is not copied or edited."""
    session, run = _sealed_run(artifact)
    _reject_native_relabel(run)
    instances = list(run.get("instances") or [])
    if not instances:
        raise CadInteractionError("The sealed run has no model instances.")
    overlay = _overlay(artifact, str(run.get("run_id")))
    cards = []
    for instance in instances:
        if instance.get("fdi") is not None or instance.get("fdi_assigned") is True:
            raise CadInteractionError("A sealed instance carries an FDI claim.")
        cards.append(_card(instance, run, coordinates_by_instance or {}))
    ids = [card["instance_id"] for card in cards]
    if len(ids) != len(set(ids)):
        raise CadInteractionError("Sealed instance ids are not unique.")
    selected = [item for item in overlay.get("selected_instance_ids") or [] if item in ids]
    stored_visibility = overlay.get("visibility") or {}
    visibility = {
        instance_id: bool(stored_visibility.get(instance_id, True)) for instance_id in ids
    }
    for card in cards:
        card["visible"] = visibility[card["instance_id"]]
        card["selected"] = card["instance_id"] in selected
        card["highlighted"] = card["selected"] and card["visible"]
    document = {
        "schema": SCHEMA,
        "run_id": run.get("run_id"),
        "prepared_sha256": run.get("prepared_sha256"),
        "evidence_sha256": run.get("evidence_sha256") or run.get("evidence_bundle_sha256"),
        "execution_origin": run.get("execution_origin"),
        "native_execution": False,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "clinical_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "review_state": "MODEL_PREDICTION",
        "semantic_identity_state": "REQUIRES_REVIEW",
        "clinical_axes": NOT_AVAILABLE,
        "landmarks": NOT_AVAILABLE,
        "roots": NOT_AVAILABLE,
        "occlusion": NOT_AVAILABLE,
        "contacts": NOT_AVAILABLE,
        "bite_registration": NOT_AVAILABLE,
        "clinical_orientation": NOT_AVAILABLE,
        "selected_instance_ids": selected,
        "highlighted_instance_ids": [
            instance_id for instance_id in selected if visibility[instance_id]
        ],
        "visibility": visibility,
        "instances": cards,
        "lower_arch": NOT_AVAILABLE,
        "measurement": _measurement_state(cards),
        "collision": _collision_state(cards),
        "gizmo": _gizmo_state(),
        "presentation_geometry": _presentation_state(coordinates_by_instance),
        "undo_available": bool(overlay.get("undo")),
        "redo_available": bool(overlay.get("redo")),
        "source_generation": session.get("generation"),
    }
    report = validate_cad_interaction(
        document, run=run, coordinates_by_instance=coordinates_by_instance
    )
    if not report["passed"]:
        raise CadInteractionError(
            "CAD interaction contract failed: " + ", ".join(report["reasons"])
        )
    document["technical_validation"] = report
    return document


def apply_cad_presentation(
    artifact: dict[str, Any],
    action: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Change selection or visibility. Model class, FDI, and sealed evidence stay put."""
    body = payload if isinstance(payload, dict) else {}
    _reject_identity_claim(action, body)
    session, run = _sealed_run(artifact)
    before_evidence = run.get("evidence_sha256") or run.get("evidence_bundle_sha256")
    before_classes = _class_snapshot(run)
    current = build_cad_interaction(artifact)
    ids = [card["instance_id"] for card in current["instances"]]
    selected = list(current["selected_instance_ids"])
    visibility = dict(current["visibility"])
    undo_stack, redo_stack = _history(artifact, str(run.get("run_id")))
    before = _snapshot(selected, visibility)
    if action == "select":
        requested = body.get("selected_instance_ids")
        if not isinstance(requested, list) or not all(isinstance(item, str) for item in requested):
            raise CadInteractionError("selected_instance_ids must be a list of instance ids.")
        unknown = [item for item in requested if item not in ids]
        if unknown:
            raise CadInteractionError("Unknown model instance id.")
        selected = list(dict.fromkeys(requested))
        undo_stack.append(before)
        redo_stack.clear()
    elif action == "set_visibility":
        instance_id = body.get("instance_id")
        visible = body.get("visible")
        if instance_id not in ids or not isinstance(visible, bool):
            raise CadInteractionError("Visibility requires a known instance id and a boolean.")
        visibility[str(instance_id)] = visible
        undo_stack.append(before)
        redo_stack.clear()
    elif action == "clear_selection":
        selected = []
        undo_stack.append(before)
        redo_stack.clear()
    elif action == "undo":
        if not undo_stack:
            raise CadInteractionError("Nothing to undo.")
        redo_stack.append(before)
        restored = undo_stack.pop()
        selected = list(restored["selected_instance_ids"])
        visibility = dict(restored["visibility"])
    elif action == "redo":
        if not redo_stack:
            raise CadInteractionError("Nothing to redo.")
        undo_stack.append(before)
        restored = redo_stack.pop()
        selected = list(restored["selected_instance_ids"])
        visibility = dict(restored["visibility"])
    else:
        raise CadInteractionError("Unknown CAD presentation action.")
    artifact["cad_interaction"] = {
        "schema": SCHEMA,
        "run_id": run.get("run_id"),
        "selected_instance_ids": selected,
        "visibility": visibility,
        "undo": undo_stack,
        "redo": redo_stack,
    }
    document = build_cad_interaction(artifact)
    after_evidence = run.get("evidence_sha256") or run.get("evidence_bundle_sha256")
    if before_evidence != after_evidence or before_classes != _class_snapshot(run):
        raise CadInteractionError("Sealed evidence changed during CAD presentation.")
    if session.get("semantic_identity") != SEMANTIC_IDENTITY_NOT_ESTABLISHED:
        raise CadInteractionError("Semantic identity was claimed.")
    return document


def validate_cad_interaction(
    document: dict[str, Any],
    *,
    run: dict[str, Any],
    coordinates_by_instance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic checks. They do not grant clinical identity."""
    reasons: list[str] = []
    if document.get("schema") != SCHEMA:
        reasons.append("schema")
    if document.get("run_id") != run.get("run_id"):
        reasons.append("run_mismatch")
    evidence = run.get("evidence_sha256") or run.get("evidence_bundle_sha256")
    if document.get("evidence_sha256") != evidence:
        reasons.append("evidence_mismatch")
    if document.get("prepared_sha256") != run.get("prepared_sha256"):
        reasons.append("prepared_sha_mismatch")
    clinical = document.get("clinical_identity")
    if document.get("fdi_assigned") is True or clinical != "NOT_ESTABLISHED":
        reasons.append("clinical_identity_claimed")
    if document.get("semantic_identity") != SEMANTIC_IDENTITY_NOT_ESTABLISHED:
        reasons.append("semantic_identity_claimed")
    if document.get("native_execution") is True:
        reasons.append("native_execution_claimed")
    if document.get("execution_origin") != run.get("execution_origin"):
        reasons.append("origin_mismatch")
    for field in (
        "clinical_axes",
        "landmarks",
        "roots",
        "occlusion",
        "contacts",
        "bite_registration",
        "clinical_orientation",
        "lower_arch",
    ):
        if document.get(field) != NOT_AVAILABLE:
            reasons.append(f"{field}_claimed")
    if document.get("review_state") != "MODEL_PREDICTION":
        reasons.append("review_state")
    measurement = document.get("measurement") or {}
    collision = document.get("collision") or {}
    gizmo = document.get("gizmo") or {}
    if measurement.get("clinical") is True or collision.get("clinical") is True:
        reasons.append("clinical_measurement_claimed")
    if gizmo.get("status") != NOT_AVAILABLE:
        reasons.append("gizmo_claimed")
    if measurement.get("status") not in {NOT_AVAILABLE, "AVAILABLE"}:
        reasons.append("measurement_state")
    if collision.get("status") != NOT_AVAILABLE:
        reasons.append("collision_claimed")
    presentation = document.get("presentation_geometry") or {}
    if presentation.get("observed_anatomy") is True or presentation.get("clinical_surface") is True:
        reasons.append("presentation_anatomy_claimed")
    if document.get("semantic_identity_state") != "REQUIRES_REVIEW":
        reasons.append("semantic_review")
    source = {str(item.get("instance_id")): item for item in run.get("instances") or []}
    cards = list(document.get("instances") or [])
    if [card.get("instance_id") for card in cards] != list(source):
        reasons.append("instance_set")
    selected = list(document.get("selected_instance_ids") or [])
    if any(item not in source for item in selected) or len(selected) != len(set(selected)):
        reasons.append("selection")
    visibility = document.get("visibility") or {}
    if set(visibility) != set(source):
        reasons.append("visibility")
    highlighted = list(document.get("highlighted_instance_ids") or [])
    expected_highlight = [item for item in selected if visibility.get(item) is True]
    if highlighted != expected_highlight:
        reasons.append("highlight")
    supplied = coordinates_by_instance or {}
    for card in cards:
        instance_id = str(card.get("instance_id"))
        source_instance = source.get(instance_id) or {}
        if card.get("fdi") is not None or card.get("fdi_assigned") is True:
            reasons.append("fdi_present")
        if card.get("raw_model_class") != source_instance.get("raw_model_class"):
            reasons.append("model_class_changed")
        if card.get("model_confidence") != source_instance.get("confidence"):
            reasons.append("confidence_changed")
        if card.get("review_state") not in REVIEW_AUTHORSHIP:
            reasons.append("instance_review_state")
        if card.get("clinical_axes") != NOT_AVAILABLE:
            reasons.append("instance_clinical_axes")
        geometry = card.get("geometry") or {}
        if geometry.get("clinical_axes") != NOT_AVAILABLE:
            reasons.append("geometry_clinical_axes")
        if geometry.get("index_sha256") != _index_sha(_indices(source_instance)):
            reasons.append("geometry_index_mismatch")
        _check_derived(geometry, supplied.get(instance_id), reasons)
    unique = list(dict.fromkeys(reasons))
    return {
        "passed": not unique,
        "reasons": unique,
        "clinical_validation": False,
        "fdi_assigned": False,
    }


def _reject_identity_claim(action: str, body: dict[str, Any]) -> None:
    if action in {"assign_fdi", "set_clinical_axes", "set_occlusion"}:
        raise CadInteractionError(
            "Clinical tooth identity, axes, and occlusion are not established."
        )
    claimed = ("fdi", "fdi_number", "clinical_axes", "occlusion", "roots", "landmarks")
    if any(key in body for key in claimed):
        raise CadInteractionError("Model class IDs are not FDI numbers or clinical axes.")


def _sealed_run(artifact: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    session = artifact.get("segmentation")
    if not isinstance(session, dict):
        raise CadInteractionError("No sealed segmentation run is available.")
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    run_id = review.get("run_id") or session.get("active_run_id")
    run = next(
        (item for item in session.get("runs") or [] if item.get("run_id") == run_id),
        None,
    )
    if not isinstance(run, dict) or run.get("sealed") is not True:
        raise CadInteractionError("No sealed segmentation run is available.")
    if run.get("semantic_identity") != SEMANTIC_IDENTITY_NOT_ESTABLISHED:
        raise CadInteractionError("Semantic identity was claimed on the sealed run.")
    return session, run


def _reject_native_relabel(run: dict[str, Any]) -> None:
    if run.get("execution_origin") == "EXTERNAL_CUDA" and run.get("native_execution") is True:
        raise CadInteractionError("External CUDA evidence cannot be presented as native execution.")


def _has_face_surface(cards: list[dict[str, Any]]) -> bool:
    return any(
        (card.get("geometry") or {}).get("surface") == "FACE_INDEX_PARTITION" for card in cards
    )


def _measurement_state(cards: list[dict[str, Any]]) -> dict[str, Any]:
    has_surface = _has_face_surface(cards)
    return {
        "status": "AVAILABLE" if has_surface else NOT_AVAILABLE,
        "reason": None if has_surface else "surface_geometry_absent",
        "clinical": False,
    }


def _collision_state(cards: list[dict[str, Any]]) -> dict[str, Any]:
    has_surface = _has_face_surface(cards)
    return {
        "status": NOT_AVAILABLE,
        "reason": "surface_geometry_absent" if not has_surface else "collision_not_computed",
        "clinical": False,
    }


def _gizmo_state() -> dict[str, Any]:
    return {
        "status": NOT_AVAILABLE,
        "reason": "treatment_gizmo_not_attached_to_model_instances",
        "clinical": False,
    }


def _presentation_state(coordinates_by_instance: dict[str, Any] | None) -> dict[str, Any]:
    supplied = bool(coordinates_by_instance)
    return {
        "truth_state": "PRESENTATION_ONLY" if supplied else NOT_AVAILABLE,
        "geometry_class": "DERIVED_PRESENTATION" if supplied else NOT_AVAILABLE,
        "observed_anatomy": False,
        "clinical_surface": False,
    }


def _snapshot(selected: list[str], visibility: dict[str, bool]) -> dict[str, Any]:
    return {
        "selected_instance_ids": list(selected),
        "visibility": {key: bool(value) for key, value in visibility.items()},
    }


def _history(artifact: dict[str, Any], run_id: str) -> tuple[list[Any], list[Any]]:
    stored = artifact.get("cad_interaction")
    if not isinstance(stored, dict) or stored.get("run_id") != run_id:
        return [], []
    undo = stored.get("undo") if isinstance(stored.get("undo"), list) else []
    redo = stored.get("redo") if isinstance(stored.get("redo"), list) else []
    return undo, redo


def _overlay(artifact: dict[str, Any], run_id: str) -> dict[str, Any]:
    stored = artifact.get("cad_interaction")
    if not isinstance(stored, dict) or stored.get("run_id") != run_id:
        return {"selected_instance_ids": [], "visibility": {}}
    return stored


def _card(
    instance: dict[str, Any],
    run: dict[str, Any],
    coordinates_by_instance: dict[str, Any],
) -> dict[str, Any]:
    instance_id = str(instance.get("instance_id"))
    indices = _indices(instance)
    geometry_ref = instance.get("geometry_ref") or {}
    faces = [int(index) for index in (geometry_ref.get("face_indices") or [])]
    points = [int(index) for index in (geometry_ref.get("point_indices") or [])]
    derived = _derive(indices, coordinates_by_instance.get(instance_id))
    available = bool(instance.get("confidence_available"))
    return {
        "instance_id": instance_id,
        "model_instance_identity": instance_id,
        "raw_model_class": instance.get("raw_model_class"),
        "model_class_label": instance.get("model_class_label") or "model-defined class",
        "model_confidence": instance.get("confidence") if available else None,
        "confidence_available": available,
        "confidence_type": "MODEL_PREDICTION_CONFIDENCE" if available else NOT_AVAILABLE,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "clinical_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi": None,
        "fdi_assigned": False,
        "review_state": instance.get("review_state") or "MODEL_PREDICTION",
        "semantic_identity_state": "REQUIRES_REVIEW",
        "truth_state": instance.get("truth_state") or "PREDICTED",
        "validation_state": "REQUIRES_REVIEW",
        "clinical_axes": NOT_AVAILABLE,
        "landmarks": NOT_AVAILABLE,
        "roots": NOT_AVAILABLE,
        "occlusion": NOT_AVAILABLE,
        "run_id": run.get("run_id"),
        "geometry": {
            "role": geometry_ref.get("role"),
            "prepared_sha256": geometry_ref.get("prepared_sha256"),
            "surface": "FACE_INDEX_PARTITION" if faces else NOT_AVAILABLE,
            "point_partition": "AVAILABLE" if points else NOT_AVAILABLE,
            "point_count": len(points),
            "face_count": len(faces),
            "index_sha256": _index_sha(indices),
            "replaces_prepared_mesh": False,
            "centroid_status": derived["status"],
            "centroid": derived["centroid"],
            "aabb": derived["aabb"],
            "derived_reason": derived["reason"],
            "coordinate_sha256": derived["coordinate_sha256"],
            "clinical_axes": NOT_AVAILABLE,
            "provenance": (
                COMPUTED_GEOMETRIC if derived["status"] == COMPUTED_GEOMETRIC else NOT_AVAILABLE
            ),
        },
    }


def _indices(instance: dict[str, Any]) -> list[int]:
    geometry = instance.get("geometry_ref") or {}
    points = geometry.get("point_indices") or []
    faces = geometry.get("face_indices") or []
    chosen = points if points else faces
    return [int(index) for index in chosen]


def _derive(indices: list[int], coordinates: Any) -> dict[str, Any]:
    empty = {
        "status": NOT_AVAILABLE,
        "centroid": None,
        "aabb": None,
        "reason": "coordinates_not_stored",
        "coordinate_sha256": None,
    }
    if coordinates is None:
        return empty
    if not indices:
        empty["reason"] = "geometry_indices_missing"
        return empty
    if not isinstance(coordinates, list) or len(coordinates) != len(indices):
        empty["reason"] = "coordinate_count_mismatch"
        return empty
    parsed: list[tuple[float, float, float]] = []
    for point in coordinates:
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            empty["reason"] = "coordinates_invalid"
            return empty
        try:
            xyz = (float(point[0]), float(point[1]), float(point[2]))
        except (TypeError, ValueError):
            empty["reason"] = "coordinates_invalid"
            return empty
        if not all(value == value and abs(value) != float("inf") for value in xyz):
            empty["reason"] = "coordinates_not_finite"
            return empty
        parsed.append(xyz)
    count = float(len(parsed))
    centroid = [sum(point[axis] for point in parsed) / count for axis in range(3)]
    aabb = {
        "min": [min(point[axis] for point in parsed) for axis in range(3)],
        "max": [max(point[axis] for point in parsed) for axis in range(3)],
    }
    return {
        "status": COMPUTED_GEOMETRIC,
        "centroid": centroid,
        "aabb": aabb,
        "reason": None,
        "coordinate_sha256": _index_sha(parsed),
    }


def _check_derived(geometry: dict[str, Any], coordinates: Any, reasons: list[str]) -> None:
    status = geometry.get("centroid_status")
    if status == NOT_AVAILABLE:
        if geometry.get("centroid") is not None or geometry.get("clinical_axes") != NOT_AVAILABLE:
            reasons.append("derived_geometry")
        return
    if status != COMPUTED_GEOMETRIC:
        reasons.append("derived_geometry")
        return
    if geometry.get("clinical_axes") != NOT_AVAILABLE:
        reasons.append("derived_clinical_axes")
    if coordinates is None:
        if not geometry.get("coordinate_sha256") or not geometry.get("centroid"):
            reasons.append("derived_geometry")
        return
    recomputed = _derive(_placeholder_indices(coordinates), coordinates)
    if recomputed["coordinate_sha256"] != geometry.get("coordinate_sha256"):
        reasons.append("derived_geometry_mismatch")
    if recomputed["centroid"] != geometry.get("centroid"):
        reasons.append("derived_geometry_mismatch")


def _placeholder_indices(coordinates: Any) -> list[int]:
    if not isinstance(coordinates, list):
        return []
    return list(range(len(coordinates)))


def _index_sha(values: Any) -> str:
    encoded = json.dumps(values, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _class_snapshot(run: dict[str, Any]) -> list[tuple[Any, Any, Any]]:
    return [
        (item.get("instance_id"), item.get("raw_model_class"), item.get("fdi"))
        for item in run.get("instances") or []
    ]
