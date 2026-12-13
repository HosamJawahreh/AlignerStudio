"""FV-03 segmentation candidate and review contract.

A candidate is a model partition of an accepted prepared mesh.
It is not FDI, clinical tooth identity, or clinical validation.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from domain.case.preparation import (
    PreparationReadiness,
    failed_job_reference,
    structural_preparation_gate,
)

SEGMENTATION_TRUTH_STATES = frozenset(
    {"SEGMENTED", "PREDICTED", "PROPOSED", "REQUIRES_REVIEW", "VERIFIED", "INVALID"}
)
REVIEW_AUTHORSHIP = frozenset(
    {
        "MODEL_PREDICTION",
        "DOCTOR_MODIFIED",
        "DOCTOR_ACCEPTED",
        "DOCTOR_REJECTED",
        "REQUIRES_REVIEW",
    }
)
SEGMENTATION_INPUT_READINESS = frozenset(
    {
        PreparationReadiness.READY_FOR_SEGMENTATION.value,
        PreparationReadiness.READY_WITH_WARNINGS.value,
    }
)
CAPABILITY_STATES = frozenset(
    {
        "AVAILABLE",
        "DRIVER_UNAVAILABLE",
        "PYTORCH_UNAVAILABLE",
        "CUDA_EXTENSION_UNAVAILABLE",
        "MODEL_CONTRACT_UNAVAILABLE",
        "MODEL_ARTIFACT_UNAVAILABLE",
        "INPUT_UNSUPPORTED",
        "BACKEND_ERROR",
    }
)
ENVIRONMENT_CAPABILITY_STATES = frozenset(
    {
        "DRIVER_UNAVAILABLE",
        "PYTORCH_UNAVAILABLE",
        "CUDA_EXTENSION_UNAVAILABLE",
        "MODEL_ARTIFACT_UNAVAILABLE",
        "BACKEND_ERROR",
    }
)
SEMANTIC_IDENTITY_NOT_ESTABLISHED = "NOT_ESTABLISHED"
DOWNSTREAM_ARTIFACTS = (
    "anatomy",
    "setup",
    "staging",
    "appliances",
    "occlusion",
    "validation",
    "manufacturing",
    "export",
)
VERIFICATION_STATES = frozenset({"PRESENT", "UNASSIGNED", "MISSING", "REQUIRES_REVIEW"})
BOUNDARY_NOT_AVAILABLE_REASON = (
    "Boundary correction is NOT_AVAILABLE. The stored partition is a preprocessed point "
    "partition without a source_to_prepared_vertex_face_map onto the prepared mesh. "
    "Brush editing would invent faces."
)
REFUSED_REVIEW_ACTIONS = {
    "assign_fdi": (
        "FDI is not established. The seven-class model output is not a tooth number."
    ),
    "assign_semantic_class": (
        "Semantic identity is NOT_ESTABLISHED. A model class was not mapped to a tooth identity."
    ),
    "brush": (
        "Brush painting is unavailable. The point partition is not a prepared-mesh face map."
    ),
    "paint": (
        "Brush painting is unavailable. The point partition is not a prepared-mesh face map."
    ),
    "boundary_edit": BOUNDARY_NOT_AVAILABLE_REASON,
    "boundary_correct": BOUNDARY_NOT_AVAILABLE_REASON,
}


class SegmentationReviewError(ValueError):
    """A review edit is not a valid change of the candidate partition."""


def manual_segmentation_contract() -> dict[str, Any]:
    """Manual correction is not a substitute for model segmentation or verification."""
    return {
        "capability": "manual_segmentation_correction",
        "status": "NOT_IMPLEMENTED",
        "substitutes_automatic_segmentation": False,
        "substitutes_model_prediction": False,
        "clinical_verification": False,
        "editor": False,
        "distinct_from": [
            "automatic_model_segmentation",
            "MODEL_PREDICTION",
            "clinical_verification",
        ],
    }


def empty_segmentation() -> dict[str, Any]:
    return {
        "generation": 0,
        "active_run_id": None,
        "runs": [],
        "jobs": [],
        "review": None,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "clinically_segmented": False,
        "clinical_accuracy_claim": False,
        "clinical_axes": False,
        "occlusion_established": False,
        "clinical_validation": False,
        "availability": None,
        "capability_state": None,
        "split_available": False,
        "split_unavailable_reason": "SPLIT_UNAVAILABLE",
        "manual_segmentation": manual_segmentation_contract(),
    }


def segmentation_input_reasons(
    artifact: dict[str, Any] | None,
    *,
    geometry: dict[str, Any] | None = None,
) -> list[str]:
    """Structural gate. Mesh finiteness is added by the caller when geometry is loaded."""
    reasons: list[str] = []
    current = artifact or {}
    session = current.get("preparation") if isinstance(current.get("preparation"), dict) else None
    if session is None:
        return ["preparation_missing", "raw_unprepared_input"]
    if session.get("accepted") is not True:
        reasons.append("not_accepted")
    readiness = session.get("readiness")
    if readiness not in SEGMENTATION_INPUT_READINESS:
        reasons.append("readiness_not_segmentation_input")
    operations = list(session.get("operations") or [])
    if not operations:
        reasons.append("raw_unprepared_input")
    # Cap / legacy presentation extrude remain blocked. MeshLib prepared-arch extrude is allowed.
    for item in operations:
        op = str(item.get("operation") or "")
        algo = str(item.get("algorithm") or "")
        if op == "cap":
            reasons.append("presentation_geometry_in_preparation_chain")
            break
        if op == "extrude_base" and algo != "meshlib_extend_holes_prepared_arch":
            reasons.append("presentation_geometry_in_preparation_chain")
            break
    active = session.get("active") or {}
    output_path = str(active.get("output_path") or "")
    if output_path.endswith(".partial"):
        reasons.append("partial_output")
    truth = str(active.get("truth_state") or "")
    role = str(active.get("role") or "")
    if truth == "PRESENTATION_ONLY" or role == "PRESENTATION_ONLY":
        reasons.append("presentation_geometry")
    reasons.extend(structural_preparation_gate(session, current.get("sha256")))
    reasons.extend(failed_job_reference(session))
    active_lineage = None
    for item in reversed(session.get("lineage") or []):
        if isinstance(item, dict) and item.get("lifecycle") == "active":
            active_lineage = item
            break
    if operations and active_lineage is None:
        reasons.append("superseded_prepared_artifact")
    elif active_lineage is not None and active_lineage.get("lifecycle") != "active":
        reasons.append("superseded_prepared_artifact")
    if geometry is not None:
        if geometry.get("source_exists") is False:
            reasons.append("source_missing")
        if geometry.get("source_hash_matches") is False:
            reasons.append("source_hash_mismatch")
        if geometry.get("derived_exists") is False:
            reasons.append("derived_missing")
        if geometry.get("derived_hash_matches") is False:
            reasons.append("derived_hash_mismatch")
        if geometry.get("finite") is False:
            reasons.append("geometry_not_finite")
        if geometry.get("face_vertex_consistent") is False:
            reasons.append("face_vertex_inconsistent")
    return list(dict.fromkeys(reasons))


def candidate_instance(
    *,
    instance_id: str,
    run_id: str,
    prepared_sha256: str,
    face_indices: list[int],
    backend_name: str,
    backend_version: str,
    model_id: str,
    model_sha256: str | None,
    raw_model_class: int | None,
    confidence: float | None,
    confidence_available: bool,
    uncertainty: float | None = None,
    uncertainty_available: bool = False,
    truth_state: str = "PREDICTED",
    review_state: str = "MODEL_PREDICTION",
    real_inference: bool = False,
) -> dict[str, Any]:
    if confidence is not None and not confidence_available:
        raise SegmentationReviewError("Confidence was supplied without a model source.")
    if uncertainty is not None and not uncertainty_available:
        raise SegmentationReviewError("Uncertainty was supplied without a model source.")
    if truth_state not in SEGMENTATION_TRUTH_STATES:
        raise SegmentationReviewError("Unknown segmentation truth state.")
    if review_state not in REVIEW_AUTHORSHIP:
        raise SegmentationReviewError("Unknown review authorship.")
    if review_state == "MODEL_PREDICTION" and truth_state == "VERIFIED":
        raise SegmentationReviewError("A model prediction cannot be marked verified.")
    return {
        "instance_id": instance_id,
        "run_id": run_id,
        "geometry_ref": {
            "role": "predicted_partition",
            "prepared_sha256": prepared_sha256,
            "face_indices": list(face_indices),
            "face_count": len(face_indices),
            "replaces_prepared_mesh": False,
        },
        "backend": {
            "name": backend_name,
            "version": backend_version,
            "model_id": model_id,
            "model_sha256": model_sha256,
        },
        "raw_model_class": raw_model_class,
        "model_class_label": "model-defined class",
        "model_class_mapping": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "confidence": confidence if confidence_available else None,
        "confidence_available": confidence_available,
        "uncertainty": uncertainty if uncertainty_available else None,
        "uncertainty_available": uncertainty_available,
        "truth_state": truth_state,
        "validation_state": "REQUIRES_REVIEW",
        "review_state": review_state,
        "verification_state": "UNASSIGNED",
        "visible": True,
        "fdi": None,
        "arch_inferred": False,
        "left_right_inferred": False,
        "missing_teeth_inferred": False,
        "missing_explicit": False,
        "real_inference": real_inference,
        "limitations": [
            "Semantic identity is NOT_ESTABLISHED.",
            "The model class is not an FDI number.",
            "Clinical tooth identity, landmarks, roots, and axes are not established.",
        ],
    }


def _faces(instance: dict[str, Any]) -> list[int]:
    return list((instance.get("geometry_ref") or {}).get("face_indices") or [])


def validate_segmentation_run(
    run: dict[str, Any],
    *,
    face_count: int | None,
    finite: bool | None,
) -> dict[str, Any]:
    """Deterministic technical checks. This is not clinical validation."""
    reasons: list[str] = []
    prepared = run.get("prepared_sha256")
    recorded_input = (run.get("input") or {}).get("prepared_sha256")
    if not prepared or prepared != recorded_input:
        reasons.append("input_provenance")
    if not (run.get("source_sha256")):
        reasons.append("source_provenance")
    backend = run.get("backend") or {}
    if not backend.get("name"):
        reasons.append("backend_missing")
    if run.get("real_inference") and not backend.get("model_sha256"):
        reasons.append("model_sha_missing")
    if run.get("fixture") is True:
        reasons.append("fixture_output")
    if run.get("fdi_assigned") is True or run.get("clinical_accuracy_claim") is True:
        reasons.append("clinical_claim")
    if run.get("semantic_identity") != SEMANTIC_IDENTITY_NOT_ESTABLISHED:
        reasons.append("semantic_identity_claimed")
    status = run.get("status")
    instances = list(run.get("instances") or [])
    if status == "blocked" and instances:
        reasons.append("blocked_run_has_instances")
    seen: set[str] = set()
    for instance in instances:
        instance_id = str(instance.get("instance_id") or "")
        if not instance_id or instance_id in seen:
            reasons.append("duplicate_instance_id")
        seen.add(instance_id)
        if instance.get("run_id") != run.get("run_id"):
            reasons.append("lineage_run_mismatch")
        if instance.get("fdi") is not None:
            reasons.append("fdi_present")
        if instance.get("model_class_mapping") != SEMANTIC_IDENTITY_NOT_ESTABLISHED:
            reasons.append("identity_mapping_claimed")
        if instance.get("confidence") is not None and not instance.get("confidence_available"):
            reasons.append("fake_confidence")
        if instance.get("uncertainty") is not None and not instance.get("uncertainty_available"):
            reasons.append("fake_uncertainty")
        if instance.get("truth_state") not in SEGMENTATION_TRUTH_STATES:
            reasons.append("truth_state")
        if instance.get("review_state") not in REVIEW_AUTHORSHIP:
            reasons.append("review_state")
        if (
            instance.get("review_state") == "MODEL_PREDICTION"
            and instance.get("truth_state") == "VERIFIED"
        ):
            reasons.append("auto_verified")
        geometry = instance.get("geometry_ref") or {}
        if geometry.get("prepared_sha256") != prepared:
            reasons.append("orphaned_geometry")
        if geometry.get("replaces_prepared_mesh") is True:
            reasons.append("prepared_mesh_replaced")
        faces = list(geometry.get("face_indices") or [])
        if geometry.get("face_count") != len(faces):
            reasons.append("face_count_inconsistent")
        if face_count is not None and any(index < 0 or index >= face_count for index in faces):
            reasons.append("face_index_out_of_range")
        if not (instance.get("backend") or {}).get("name"):
            reasons.append("instance_backend_missing")
    if finite is False:
        reasons.append("geometry_not_finite")
    unique = list(dict.fromkeys(reasons))
    passed = not unique
    reviewable = passed and status == "completed" and not run.get("blocked")
    report = {
        "passed": passed,
        "reasons": unique,
        "clinical_validation": False,
        "reviewable": reviewable,
    }
    run["technical_validation"] = report
    run["reviewable"] = reviewable
    return report


def _session(artifact: dict[str, Any]) -> dict[str, Any]:
    current = artifact.get("segmentation")
    if not isinstance(current, dict):
        current = empty_segmentation()
        artifact["segmentation"] = current
    return current


def _review(session: dict[str, Any]) -> dict[str, Any]:
    review = session.get("review")
    if not isinstance(review, dict) or not review.get("instances"):
        raise SegmentationReviewError("There is no reviewable segmentation candidate.")
    run_id = review.get("run_id")
    run = next((item for item in session.get("runs") or [] if item.get("run_id") == run_id), None)
    if run is None or not run.get("reviewable"):
        raise SegmentationReviewError("This segmentation run is not reviewable.")
    return review


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _instance_state(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "instance_id": item.get("instance_id"),
            "review_state": item.get("review_state"),
            "truth_state": item.get("truth_state"),
            "visible": item.get("visible"),
            "faces": list((item.get("geometry_ref") or {}).get("face_indices") or []),
        }
        for item in instances
    ]


def _geometry_state(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "instance_id": item.get("instance_id"),
            "prepared_sha256": (item.get("geometry_ref") or {}).get("prepared_sha256"),
            "faces": list((item.get("geometry_ref") or {}).get("face_indices") or []),
        }
        for item in instances
    ]


def _prepare(review: dict[str, Any]) -> None:
    instances = list(review.get("instances") or [])
    review["_pending"] = {
        "previous": _canonical_hash(_instance_state(instances)),
        "geometry": _canonical_hash(_geometry_state(instances)),
        "before": copy.deepcopy(instances),
    }


def _operation_id(review: dict[str, Any]) -> str:
    counter = int(review.get("operation_counter") or 0) + 1
    review["operation_counter"] = counter
    return f"op-{counter}"


def _event(
    review: dict[str, Any],
    action: str,
    detail: dict[str, Any],
    *,
    affected: list[str] | None = None,
    restore: bool = False,
) -> dict[str, Any]:
    pending = review.pop("_pending", None) or {}
    instances = list(review.get("instances") or [])
    geometry_now = _canonical_hash(_geometry_state(instances))
    previous_geometry = pending.get("geometry")
    geometry_changed = previous_geometry is not None and geometry_now != previous_geometry
    operation_id = _operation_id(review)
    record = {
        "operation_id": operation_id,
        "operation": action,
        "action": action,
        "parameters": detail,
        "detail": detail,
        "affected_instance_ids": list(affected or []),
        "previous_segmentation_state": pending.get("previous"),
        "resulting_geometry_hash": geometry_now if geometry_changed else None,
        "timestamp": datetime.now(UTC).isoformat(),
        "mutates_model_prediction": False,
        "clinical_verification": False,
        "author": "doctor",
    }
    if pending.get("before") is not None and not restore:
        record["before_instances"] = pending["before"]
        review.setdefault("undo", []).append(operation_id)
        if action != "redo":
            review["redo"] = []
    review.setdefault("events", []).append(record)
    review.pop("_pending", None)
    return record


def _geometry_reference_ok(instance: dict[str, Any]) -> bool:
    geometry = instance.get("geometry_ref") or {}
    faces = geometry.get("face_indices")
    if not isinstance(faces, list) or not faces:
        return False
    if geometry.get("face_count") != len(faces):
        return False
    if not geometry.get("prepared_sha256"):
        return False
    if geometry.get("replaces_prepared_mesh") is True:
        return False
    return all(isinstance(index, int) and not isinstance(index, bool) for index in faces)


def _find(review: dict[str, Any], instance_id: str) -> dict[str, Any]:
    match = next(
        (item for item in review.get("instances") or [] if item.get("instance_id") == instance_id),
        None,
    )
    if match is None:
        raise SegmentationReviewError("Segmentation instance was not found.")
    return match


def _next_id(review: dict[str, Any], prefix: str) -> str:
    counter = int(review.get("id_counter") or 0) + 1
    review["id_counter"] = counter
    return f"{prefix}{counter}"


def resolve_verification_state(instance: dict[str, Any]) -> str:
    """Tooth verification state. Never invents FDI or missing anatomy."""
    if instance.get("missing_explicit") is True:
        return "MISSING"
    authored = instance.get("verification_state")
    if (
        instance.get("verification_state_authored") is True
        and authored in VERIFICATION_STATES
        and authored != "MISSING"
    ):
        return str(authored)
    if instance.get("review_state") in {"REQUIRES_REVIEW", "DOCTOR_REJECTED"}:
        return "REQUIRES_REVIEW"
    if instance.get("doctor_authored_identity"):
        return "PRESENT"
    if instance.get("review_state") == "DOCTOR_ACCEPTED":
        return "PRESENT"
    return "UNASSIGNED"


def instance_identity(instance: dict[str, Any]) -> dict[str, Any]:
    """Stable instance id. A model class is shown only when a mapping is actually supported."""
    mapping = instance.get("model_class_mapping")
    supported = bool(mapping) and mapping != SEMANTIC_IDENTITY_NOT_ESTABLISHED
    missing_explicit = instance.get("missing_explicit") is True
    doctor = instance.get("doctor_authored_identity") or {}
    doctor_label = doctor.get("label") if isinstance(doctor, dict) else None
    doctor_fdi = doctor.get("fdi") if isinstance(doctor, dict) else None
    if missing_explicit:
        display = "Doctor-authored missing"
    elif doctor_label:
        display = f"Doctor-authored {doctor_label}"
    elif supported:
        display = instance.get("semantic_label")
    else:
        display = "Unassigned · requires review"
    doctor_truth = (
        "DOCTOR_AUTHORED" if doctor_label or doctor_fdi is not None else "NOT_AVAILABLE"
    )
    return {
        "instance_id": instance.get("instance_id"),
        "supported": supported,
        "display": display,
        "raw_model_class": instance.get("raw_model_class"),
        "raw_model_class_is_fdi": False,
        "fdi": doctor_fdi if isinstance(doctor_fdi, int) else None,
        "doctor_authored_label": doctor_label,
        "doctor_authored_truth": doctor_truth,
        "verification_state": resolve_verification_state(instance),
        "missing_status": "EXPLICIT" if missing_explicit else "NOT_AVAILABLE",
    }


def _membership(instance: dict[str, Any]) -> tuple[list[int], list[int], str | None]:
    geometry = instance.get("geometry_ref") or {}
    faces = [int(index) for index in (geometry.get("face_indices") or [])]
    points = [int(index) for index in (geometry.get("point_indices") or [])]
    space = geometry.get("coordinate_space")
    return faces, points, None if space is None else str(space)


def _partition_state(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in instances:
        faces, points, space = _membership(item)
        doctor = item.get("doctor_authored_identity") or {}
        rows.append(
            {
                "instance_id": item.get("instance_id"),
                "truth_state": item.get("truth_state"),
                "faces": faces,
                "points": points,
                "coordinate_space": space,
                "doctor_identity": doctor.get("label") if isinstance(doctor, dict) else None,
                "doctor_fdi": doctor.get("fdi") if isinstance(doctor, dict) else None,
                "missing_explicit": item.get("missing_explicit") is True,
            }
        )
    return rows


def boundary_correction_capability(review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Honest boundary tool status. Point partitions cannot host brush editing."""
    del review  # Capability is geometry-map gated, not review-state gated.
    return {
        "status": "NOT_AVAILABLE",
        "capability": "boundary_correction",
        "boundary_edit": "UNAVAILABLE",
        "brush": "UNAVAILABLE",
        "split": "UNAVAILABLE",
        "reason": BOUNDARY_NOT_AVAILABLE_REASON,
        "technical_blocker": (
            "prepared_mesh_face_map_absent; "
            "source_to_prepared_vertex_face_map not stored on this segmentation; "
            "point partition is not a prepared-mesh face map"
        ),
        "fabricates_geometry": False,
        "clinical_verification": False,
    }


def _lock_model_snapshot(review: dict[str, Any]) -> str:
    current = _canonical_hash(_geometry_state(list(review.get("model_instances") or [])))
    stored = review.get("model_snapshot_hash")
    if stored is None:
        review["model_snapshot_hash"] = current
        return current
    if stored != current:
        raise SegmentationReviewError(
            "The model prediction snapshot changed. No edit was applied."
        )
    return current


def _active_run(session: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    run_id = review.get("run_id")
    return next(
        (item for item in session.get("runs") or [] if item.get("run_id") == run_id),
        {},
    )


def publish_review_workspace(session: dict[str, Any], review: dict[str, Any]) -> None:
    """Separate source, model prediction, doctor derivative, and presentation."""
    snapshot = _lock_model_snapshot(review)
    run = _active_run(session, review)
    model_instances = list(review.get("model_instances") or [])
    doctor_instances = list(review.get("instances") or [])
    model_partition = _canonical_hash(_partition_state(model_instances))
    doctor_partition = _canonical_hash(_partition_state(doctor_instances))
    modified = doctor_partition != model_partition
    prepared = str(run.get("prepared_sha256") or "")
    source = str(run.get("source_sha256") or "")
    review["layers"] = {
        "source_scan": {
            "role": "SOURCE",
            "truth_class": "OBSERVED",
            "source_sha256": source,
            "immutable": True,
            "clinical_verification": False,
        },
        "model_prediction": {
            "role": "MODEL_PREDICTION",
            "truth_class": "PREDICTED",
            "snapshot_hash": snapshot,
            "run_id": review.get("run_id"),
            "prepared_sha256": prepared,
            "immutable": True,
            "instance_count": len(model_instances),
            "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
            "fdi_assigned": False,
            "clinical_verification": False,
        },
        "doctor_modified": {
            "role": "DOCTOR_MODIFIED",
            "truth_class": "PROPOSED" if modified else "PREDICTED",
            "derivative_hash": _canonical_hash(_instance_state(doctor_instances)),
            "parent_snapshot_hash": snapshot,
            "instance_count": len(doctor_instances),
            "clinical_verification": False,
            "doctor_acceptance_is_clinical_verification": False,
        },
        "presentation": {
            "role": "PRESENTATION_ONLY",
            "truth_class": "PRESENTATION_ONLY",
            "anatomy": False,
            "clinical": False,
            "excluded_from": list(DOWNSTREAM_ARTIFACTS),
        },
    }
    review["doctor_modified_result"] = {
        "role": "DOCTOR_MODIFIED",
        "truth_class": "PROPOSED" if modified else "PREDICTED",
        "modified": modified,
        "parent_model_snapshot_hash": snapshot,
        "source_run_id": review.get("run_id"),
        "source_sha256": source,
        "prepared_sha256": prepared,
        "semantic_identity": SEMANTIC_IDENTITY_NOT_ESTABLISHED,
        "fdi_assigned": False,
        "clinical_verification": False,
        "doctor_acceptance_is_clinical_verification": False,
        "replaces_model_prediction": False,
    }
    reason = "segmentation_doctor_modified" if modified else None
    review["downstream_freshness"] = {
        name: {
            "status": "STALE" if modified else "CURRENT",
            "reason": reason,
            "clinical_verification": False,
        }
        for name in DOWNSTREAM_ARTIFACTS
    }
    review["boundary_correction"] = boundary_correction_capability(review)
    for item in doctor_instances:
        if isinstance(item, dict):
            item["verification_state"] = resolve_verification_state(item)
    session["clinical_validation"] = False
    session["fdi_assigned"] = False
    session["clinically_segmented"] = False
    review["deterministic_validation"] = deterministic_segmentation_validation(
        review,
        source_sha256=source,
        prepared_sha256=prepared,
        run_id=str(review.get("run_id") or ""),
    )
    from domain.tooth.v1_tooth_intelligence import build_tooth_intelligence

    holder = {
        "sha256": source,
        "arch": session.get("arch_assignment")
        if isinstance(session.get("arch_assignment"), dict)
        else {},
        "segmentation": session,
    }
    anatomy = build_tooth_intelligence(holder)
    if isinstance(anatomy, dict):
        anatomy["freshness"] = "STALE" if modified else "CURRENT"
        if modified:
            anatomy["stale_reason"] = "segmentation_doctor_modified"
            anatomy["regeneration_required"] = True
        else:
            anatomy.pop("stale_reason", None)
            anatomy["regeneration_required"] = False
    review["anatomy"] = anatomy
    review["verification"] = {
        "role": "TOOTH_VERIFICATION",
        "clinical_verification": False,
        "doctor_acceptance_is_clinical_verification": False,
        "rows": [
            {
                "instance_id": item.get("instance_id"),
                "arch": (session.get("arch_assignment") or {}).get("arch"),
                "model_class": item.get("raw_model_class"),
                "model_class_is_fdi": False,
                "identity": instance_identity(item),
                "verification_state": resolve_verification_state(item),
                "review_state": item.get("review_state"),
                "geometry_status": (
                    "POINT_PARTITION"
                    if (item.get("geometry_ref") or {}).get("point_indices")
                    else (
                        "FACE_PARTITION"
                        if (item.get("geometry_ref") or {}).get("face_indices")
                        else "NOT_AVAILABLE"
                    )
                ),
                "missing_explicit": item.get("missing_explicit") is True,
                "provenance": {
                    "run_id": item.get("run_id"),
                    "parent_snapshot_hash": review.get("model_snapshot_hash"),
                    "doctor_modified": item.get("review_state")
                    in {"DOCTOR_MODIFIED", "DOCTOR_ACCEPTED", "DOCTOR_REJECTED"},
                },
            }
            for item in doctor_instances
            if isinstance(item, dict)
        ],
    }


_ACTOR_ROLES = frozenset({"doctor", "technician", "reviewer"})
_DOCTOR_FDI = frozenset(
    set(range(11, 19)) | set(range(21, 29)) | set(range(31, 39)) | set(range(41, 49))
)


def _actor_role(value: Any) -> str:
    role = str(value or "doctor").strip().lower()
    if role not in _ACTOR_ROLES:
        raise SegmentationReviewError("Actor role must be doctor, technician, or reviewer.")
    return role


def _finding(name: str, state: str, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "state": state,
        "detail": detail,
        "clinically_ready": False,
        "clinical_accuracy": "NOT_ESTABLISHED",
    }


def deterministic_segmentation_validation(
    review: dict[str, Any],
    *,
    source_sha256: str,
    prepared_sha256: str,
    run_id: str,
) -> dict[str, Any]:
    """Geometry checks only. They do not assign tooth identity or clinical accuracy."""
    instances = [item for item in review.get("instances") or [] if isinstance(item, dict)]
    ids = [str(item.get("instance_id") or "") for item in instances]
    unique = bool(ids) and len(ids) == len(set(ids)) and all(ids)
    prepared_ok = bool(prepared_sha256) and all(
        (item.get("geometry_ref") or {}).get("prepared_sha256") == prepared_sha256
        for item in instances
    )
    traced = bool(run_id) and all(item.get("run_id") == run_id for item in instances)
    finite_values: list[bool] = []
    invalid_geometry = False
    has_faces = False
    has_points = False
    face_sets: list[set[int]] = []
    point_sets: list[set[int]] = []
    for item in instances:
        geometry = item.get("geometry_ref") or {}
        faces = [int(index) for index in (geometry.get("face_indices") or [])]
        points = [int(index) for index in (geometry.get("point_indices") or [])]
        if faces:
            has_faces = True
            face_sets.append(set(faces))
        if points:
            has_points = True
            point_sets.append(set(points))
        if any(index < 0 for index in faces) or any(index < 0 for index in points):
            invalid_geometry = True
        recorded_finite = geometry.get("finite")
        if isinstance(recorded_finite, bool):
            finite_values.append(recorded_finite)
    overlap = False
    if has_faces:
        for index, left in enumerate(face_sets):
            for right in face_sets[index + 1 :]:
                overlap = overlap or bool(left & right)
    elif has_points:
        for index, left in enumerate(point_sets):
            for right in point_sets[index + 1 :]:
                overlap = overlap or bool(left & right)
    if finite_values:
        finite_state = "INVALID" if not all(finite_values) else "COMPUTED"
        finite_detail = (
            "Non-finite coordinates were recorded."
            if finite_state == "INVALID"
            else "Recorded coordinates are finite."
        )
    else:
        finite_state = "NOT_AVAILABLE"
        finite_detail = "Coordinate finiteness was not loaded with this partition."
    if has_faces or has_points:
        overlap_state = "COMPUTED"
        overlap_detail = (
            "Membership overlap was found." if overlap else "No membership overlap was found."
        )
    else:
        overlap_state = "NOT_AVAILABLE"
        overlap_detail = "Overlap was not measured. This partition has no face or point membership."
    findings = [
        _finding(
            "unique_instance_ids",
            "COMPUTED" if unique else "INVALID",
            "Instance ids are unique." if unique else "Instance ids are missing or repeated.",
        ),
        _finding(
            "source_reference",
            "COMPUTED" if source_sha256 and prepared_ok else "INVALID",
            "Each instance points at the prepared mesh."
            if prepared_ok
            else "An instance is missing the prepared-mesh reference.",
        ),
        _finding("finite_coordinates", finite_state, finite_detail),
        _finding(
            "orphan_geometry",
            "COMPUTED" if prepared_ok else "INVALID",
            "Geometry stays on the prepared artifact."
            if prepared_ok
            else "Geometry is not tied to the prepared artifact.",
        ),
        _finding(
            "source_sha",
            "COMPUTED" if source_sha256 else "INVALID",
            "The source hash is recorded." if source_sha256 else "The source hash is missing.",
        ),
        _finding(
            "model_run_trace",
            "COMPUTED" if traced else "INVALID",
            (
                "Instances trace to the model run."
                if traced
                else "An instance does not trace to the run."
            ),
        ),
        _finding(
            "invalid_geometry",
            "INVALID" if invalid_geometry else "COMPUTED",
            (
                "A membership index is negative."
                if invalid_geometry
                else "Membership indices are in range."
            ),
        ),
        _finding(
            "connected_components",
            "NOT_AVAILABLE",
            "Component connectivity was not measured on this partition.",
        ),
        _finding("overlap", overlap_state, overlap_detail),
    ]
    return {
        "role": "DETERMINISTIC_GEOMETRY_VALIDATION",
        "truth_state": "COMPUTED",
        "clinically_ready": False,
        "clinical_accuracy": "NOT_ESTABLISHED",
        "semantic_correctness": "NOT_ESTABLISHED",
        "surface_geometry": "FACE_INDEX_PARTITION" if has_faces else "NOT_AVAILABLE",
        "hole_filling": False,
        "roots_fabricated": False,
        "watertight_reconstruction": False,
        "source_sha256": source_sha256,
        "prepared_sha256": prepared_sha256,
        "model_snapshot_hash": review.get("model_snapshot_hash"),
        "findings": findings,
    }


def _author_identity(review: dict[str, Any], payload: dict[str, Any]) -> None:
    if payload.get("raw_model_class") is not None or payload.get("infer_from_model_class"):
        raise SegmentationReviewError("Identity is not inferred from the model class.")
    instance = _find(review, str(payload.get("instance_id") or ""))
    label = payload.get("label")
    fdi = payload.get("fdi")
    if isinstance(label, str):
        label = label.strip()
    else:
        label = None
    fdi_invalid = fdi is not None and (
        isinstance(fdi, bool) or not isinstance(fdi, int) or fdi not in _DOCTOR_FDI
    )
    if fdi_invalid:
        raise SegmentationReviewError("A doctor-authored FDI label must be an explicit FDI number.")
    if not label and fdi is None:
        raise SegmentationReviewError("Doctor identity needs an explicit label.")
    previous = copy.deepcopy(instance.get("doctor_authored_identity"))
    _prepare(review)
    authored = {
        "role": "DOCTOR_AUTHORED",
        "label": label or str(fdi),
        "fdi": fdi,
        "actor_role": _actor_role(payload.get("actor_role")),
        "timestamp": datetime.now(UTC).isoformat(),
        "comment": str(payload.get("comment") or ""),
        "previous": previous,
        "parent_instance_id": instance["instance_id"],
        "parent_run_id": instance.get("run_id"),
        "parent_snapshot_hash": review.get("model_snapshot_hash"),
        "model_class_unchanged": True,
        "inferred": False,
        "clinical_verification": False,
        "truth_state": "DOCTOR_AUTHORED",
    }
    instance["doctor_authored_identity"] = authored
    instance["missing_explicit"] = False
    instance["verification_state"] = "PRESENT"
    instance["verification_state_authored"] = True
    if instance.get("review_state") == "MODEL_PREDICTION":
        instance["review_state"] = "DOCTOR_MODIFIED"
    instance["fdi"] = None
    instance["model_class_mapping"] = SEMANTIC_IDENTITY_NOT_ESTABLISHED
    _event(
        review,
        "author_identity",
        {
            "instance_id": instance["instance_id"],
            "previous": None if previous is None else previous.get("label"),
            "label": authored["label"],
            "fdi": authored["fdi"],
            "actor_role": authored["actor_role"],
            "comment": authored["comment"],
        },
        affected=[instance["instance_id"]],
    )


def _author_missing(review: dict[str, Any], payload: dict[str, Any]) -> None:
    """Doctor-authored missing assertion. Does not invent geometry or FDI."""
    if payload.get("infer_from_model_class") or payload.get("raw_model_class") is not None:
        raise SegmentationReviewError("Missing state is not inferred from the model class.")
    if payload.get("fdi") is not None:
        raise SegmentationReviewError(
            "FDI is not established. Missing-tooth authorship does not assign a tooth number."
        )
    instance = _find(review, str(payload.get("instance_id") or ""))
    _prepare(review)
    previous = {
        "missing_explicit": instance.get("missing_explicit") is True,
        "verification_state": instance.get("verification_state"),
        "doctor_authored_identity": copy.deepcopy(instance.get("doctor_authored_identity")),
    }
    instance["missing_explicit"] = True
    instance["verification_state"] = "MISSING"
    instance["verification_state_authored"] = True
    instance["missing_teeth_inferred"] = False
    if instance.get("review_state") == "MODEL_PREDICTION":
        instance["review_state"] = "DOCTOR_MODIFIED"
    instance["fdi"] = None
    instance["model_class_mapping"] = SEMANTIC_IDENTITY_NOT_ESTABLISHED
    _event(
        review,
        "declare_missing",
        {
            "instance_id": instance["instance_id"],
            "actor_role": _actor_role(payload.get("actor_role")),
            "comment": str(payload.get("comment") or ""),
            "previous": previous,
            "fabricates_geometry": False,
            "inferred": False,
            "clinical_verification": False,
        },
        affected=[instance["instance_id"]],
    )


def _clear_missing(review: dict[str, Any], payload: dict[str, Any]) -> None:
    instance = _find(review, str(payload.get("instance_id") or ""))
    if instance.get("missing_explicit") is not True:
        raise SegmentationReviewError("This instance is not marked missing.")
    _prepare(review)
    instance["missing_explicit"] = False
    instance["verification_state_authored"] = True
    instance["verification_state"] = (
        "PRESENT" if instance.get("doctor_authored_identity") else "UNASSIGNED"
    )
    if instance.get("review_state") == "MODEL_PREDICTION":
        instance["review_state"] = "DOCTOR_MODIFIED"
    _event(
        review,
        "clear_missing",
        {
            "instance_id": instance["instance_id"],
            "actor_role": _actor_role(payload.get("actor_role")),
            "clinical_verification": False,
        },
        affected=[instance["instance_id"]],
    )


def _set_verification(review: dict[str, Any], payload: dict[str, Any]) -> None:
    state = str(payload.get("verification_state") or payload.get("state") or "").upper()
    if state not in VERIFICATION_STATES:
        raise SegmentationReviewError(
            "Verification state must be PRESENT, UNASSIGNED, MISSING, or REQUIRES_REVIEW."
        )
    if state == "MISSING":
        _author_missing(review, payload)
        return
    instance = _find(review, str(payload.get("instance_id") or ""))
    if payload.get("infer_from_model_class") or payload.get("fdi") is not None:
        raise SegmentationReviewError(
            "Verification state does not invent FDI from the model class."
        )
    _prepare(review)
    instance["verification_state"] = state
    instance["verification_state_authored"] = True
    if state != "MISSING":
        instance["missing_explicit"] = False
    if instance.get("review_state") == "MODEL_PREDICTION":
        instance["review_state"] = "DOCTOR_MODIFIED"
    if state == "REQUIRES_REVIEW":
        instance["review_state"] = "REQUIRES_REVIEW"
        instance["validation_state"] = "REQUIRES_REVIEW"
    _event(
        review,
        "set_verification",
        {
            "instance_id": instance["instance_id"],
            "verification_state": state,
            "actor_role": _actor_role(payload.get("actor_role")),
            "clinical_verification": False,
        },
        affected=[instance["instance_id"]],
    )


def apply_review_action(
    artifact: dict[str, Any], action: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Apply one doctor review edit. The stored model prediction is not rewritten."""
    if action in REFUSED_REVIEW_ACTIONS:
        raise SegmentationReviewError(REFUSED_REVIEW_ACTIONS[action])
    if payload.get("fdi") is not None and action != "author_identity":
        raise SegmentationReviewError(
            "FDI is not established. The seven-class model output is not a tooth number."
        )
    session = _session(artifact)
    if isinstance(artifact.get("arch"), dict):
        session["arch_assignment"] = artifact["arch"]
    if action in {"undo", "redo", "reset"}:
        review = session.get("review")
        if not isinstance(review, dict):
            raise SegmentationReviewError("There is no review state to change.")
        _lock_model_snapshot(review)
        if action == "undo":
            stack = list(review.get("undo") or [])
            if not stack:
                raise SegmentationReviewError("There is no review edit to undo.")
            operation_id = stack.pop()
            review["undo"] = stack
            event = next(
                (
                    item
                    for item in review.get("events") or []
                    if item.get("operation_id") == operation_id
                ),
                None,
            )
            if not isinstance(event, dict) or "before_instances" not in event:
                raise SegmentationReviewError("The review operation cannot be restored.")
            review.setdefault("redo", []).append(
                {
                    "operation_id": operation_id,
                    "instances": copy.deepcopy(review.get("instances") or []),
                }
            )
            _prepare(review)
            review["instances"] = copy.deepcopy(event["before_instances"])
            _event(
                review,
                "undo",
                {"restores_operation_id": operation_id},
                affected=list(event.get("affected_instance_ids") or []),
                restore=True,
            )
        elif action == "redo":
            stack = list(review.get("redo") or [])
            if not stack:
                raise SegmentationReviewError("There is no review edit to redo.")
            item = stack.pop()
            review["redo"] = stack
            _prepare(review)
            review["instances"] = copy.deepcopy(item.get("instances") or [])
            _event(
                review,
                "redo",
                {"restores_operation_id": item.get("operation_id")},
                affected=[],
                restore=False,
            )
        else:
            _prepare(review)
            affected = [
                str(item.get("instance_id"))
                for item in review.get("instances") or []
                if item.get("instance_id")
            ]
            review["instances"] = copy.deepcopy(review.get("model_instances") or [])
            _event(review, "reset", {}, affected=affected)
        publish_review_workspace(session, review)
        return session
    review = _review(session)
    _lock_model_snapshot(review)
    if action == "select":
        instance_id = str(payload.get("instance_id") or "")
        _find(review, instance_id)
        review["selected_instance_id"] = instance_id
        _prepare(review)
        _event(review, "select", {"instance_id": instance_id}, affected=[instance_id], restore=True)
        publish_review_workspace(session, review)
        return session
    if action == "focus":
        instance_id = str(payload.get("instance_id") or "")
        _find(review, instance_id)
        review["selected_instance_id"] = instance_id
        review["focused_instance_id"] = instance_id
        _prepare(review)
        _event(
            review,
            "focus",
            {"instance_id": instance_id, "camera": "fit-selection"},
            affected=[instance_id],
            restore=True,
        )
        publish_review_workspace(session, review)
        return session
    if action == "inspect":
        instance_id = str(payload.get("instance_id") or "")
        _find(review, instance_id)
        review["inspected_instance_id"] = instance_id
        _prepare(review)
        _event(
            review, "inspect", {"instance_id": instance_id}, affected=[instance_id], restore=True
        )
        publish_review_workspace(session, review)
        return session
    if action in {"hide", "show"}:
        instance = _find(review, str(payload.get("instance_id") or ""))
        _prepare(review)
        instance["visible"] = action == "show"
        _event(
            review,
            action,
            {"instance_id": instance["instance_id"]},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "mark_review":
        instance = _find(review, str(payload.get("instance_id") or ""))
        _prepare(review)
        instance["review_state"] = "REQUIRES_REVIEW"
        instance["validation_state"] = "REQUIRES_REVIEW"
        instance["verification_state"] = "REQUIRES_REVIEW"
        instance["verification_state_authored"] = True
        _event(
            review,
            "mark_review",
            {"instance_id": instance["instance_id"]},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "accept":
        instance = _find(review, str(payload.get("instance_id") or ""))
        _prepare(review)
        instance["review_state"] = "DOCTOR_ACCEPTED"
        instance["verification_state"] = (
            "MISSING" if instance.get("missing_explicit") is True else "PRESENT"
        )
        instance["verification_state_authored"] = True
        if instance.get("truth_state") == "VERIFIED":
            instance["truth_state"] = "PREDICTED"
        _event(
            review,
            "accept",
            {"instance_id": instance["instance_id"]},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "reject":
        instance = _find(review, str(payload.get("instance_id") or ""))
        _prepare(review)
        instance["review_state"] = "DOCTOR_REJECTED"
        instance["truth_state"] = "INVALID"
        instance["verification_state"] = "REQUIRES_REVIEW"
        instance["verification_state_authored"] = True
        _event(
            review,
            "reject",
            {"instance_id": instance["instance_id"]},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "remove":
        instance = _find(review, str(payload.get("instance_id") or ""))
        rejected = instance.get("review_state") == "DOCTOR_REJECTED"
        invalid = instance.get("truth_state") == "INVALID"
        if not rejected or not invalid:
            raise SegmentationReviewError(
                "Remove applies only to a rejected instance. The model prediction was not changed."
            )
        _prepare(review)
        review["instances"] = [
            item
            for item in review["instances"]
            if item.get("instance_id") != instance["instance_id"]
        ]
        if review.get("selected_instance_id") == instance["instance_id"]:
            review["selected_instance_id"] = None
        if review.get("focused_instance_id") == instance["instance_id"]:
            review["focused_instance_id"] = None
        _event(
            review,
            "remove",
            {"instance_id": instance["instance_id"], "operation": "remove"},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "isolate":
        instance = _find(review, str(payload.get("instance_id") or ""))
        _prepare(review)
        for item in review.get("instances") or []:
            item["visible"] = item.get("instance_id") == instance["instance_id"]
        review["selected_instance_id"] = instance["instance_id"]
        review["isolated_instance_id"] = instance["instance_id"]
        _event(
            review,
            "isolate",
            {"instance_id": instance["instance_id"]},
            affected=[str(item.get("instance_id")) for item in review.get("instances") or []],
        )
        publish_review_workspace(session, review)
        return session
    if action == "show_all":
        _prepare(review)
        for item in review.get("instances") or []:
            item["visible"] = True
        review["isolated_instance_id"] = None
        _event(review, "show_all", {}, affected=[])
        publish_review_workspace(session, review)
        return session
    if action == "merge":
        left = _find(review, str(payload.get("instance_id") or ""))
        right = _find(review, str(payload.get("other_instance_id") or ""))
        _merge_instances(review, left, right)
        publish_review_workspace(session, review)
        return session
    if action == "split":
        raise SegmentationReviewError(
            "SPLIT_UNAVAILABLE: no safe split control is exposed. No geometry was changed."
        )
    if action == "comment":
        instance = _find(review, str(payload.get("instance_id") or ""))
        text = str(payload.get("comment") or "").strip()
        if not text:
            raise SegmentationReviewError("A review comment needs text.")
        _prepare(review)
        instance.setdefault("findings", []).append(
            {
                "comment": text,
                "actor_role": _actor_role(payload.get("actor_role")),
                "parent_instance_id": instance["instance_id"],
                "parent_run_id": instance.get("run_id"),
                "clinical_verification": False,
            }
        )
        _event(
            review,
            "comment",
            {"instance_id": instance["instance_id"], "comment": text},
            affected=[instance["instance_id"]],
        )
        publish_review_workspace(session, review)
        return session
    if action == "author_identity":
        _author_identity(review, payload)
        publish_review_workspace(session, review)
        return session
    if action in {"declare_missing", "author_missing"}:
        _author_missing(review, payload)
        publish_review_workspace(session, review)
        return session
    if action == "clear_missing":
        _clear_missing(review, payload)
        publish_review_workspace(session, review)
        return session
    if action in {"set_verification", "verify_tooth"}:
        _set_verification(review, payload)
        publish_review_workspace(session, review)
        return session
    if action == "adjust_axis":
        from domain.tooth.v1_tooth_intelligence import ToothIntelligenceError, adjust_crown_axis

        try:
            adjust_crown_axis(artifact, payload)
        except ToothIntelligenceError as exc:
            raise SegmentationReviewError(str(exc)) from exc
        publish_review_workspace(session, review)
        return session
    raise SegmentationReviewError("Unknown review action.")


def _membership_kind(faces: list[int], points: list[int]) -> str:
    if faces and points:
        return "mixed"
    if faces:
        return "face"
    if points:
        return "point"
    return "empty"


def _merge_instances(review: dict[str, Any], left: dict[str, Any], right: dict[str, Any]) -> None:
    if left["instance_id"] == right["instance_id"]:
        raise SegmentationReviewError("Merge needs two instances.")
    rejected = "DOCTOR_REJECTED"
    if left.get("review_state") == rejected or right.get("review_state") == rejected:
        raise SegmentationReviewError("A rejected instance cannot be merged.")
    left_faces, left_points, left_space = _membership(left)
    right_faces, right_points, right_space = _membership(right)
    left_kind = _membership_kind(left_faces, left_points)
    right_kind = _membership_kind(right_faces, right_points)
    if left_kind == "mixed" or right_kind == "mixed" or left_kind != right_kind:
        raise SegmentationReviewError(
            "Merge requires the same geometry membership. "
            "Face and point partitions were not combined."
        )
    if left_kind == "empty":
        raise SegmentationReviewError(
            "Merge requires a disjoint face partition or a disjoint point partition. "
            "No geometry was invented."
        )
    left_sha = (left.get("geometry_ref") or {}).get("prepared_sha256")
    right_sha = (right.get("geometry_ref") or {}).get("prepared_sha256")
    if not left_sha or left_sha != right_sha:
        raise SegmentationReviewError("Merge requires the same prepared artifact.")
    if left_kind == "face":
        if set(left_faces) & set(right_faces):
            raise SegmentationReviewError("Merge requires disjoint face sets.")
        if not _geometry_reference_ok(left) or not _geometry_reference_ok(right):
            raise SegmentationReviewError("Merge requires valid geometry references.")
        face_indices = left_faces + [index for index in right_faces if index not in set(left_faces)]
        point_indices: list[int] = []
        coordinate_space = None
    else:
        if left_space != right_space:
            raise SegmentationReviewError("Merge requires the same point coordinate space.")
        if set(left_points) & set(right_points):
            raise SegmentationReviewError("Merge requires disjoint point sets.")
        face_indices = []
        point_indices = left_points + [
            index for index in right_points if index not in set(left_points)
        ]
        coordinate_space = left_space
    _prepare(review)
    merged = candidate_instance(
        instance_id=_next_id(review, "inst-m"),
        run_id=left["run_id"],
        prepared_sha256=str(left_sha),
        face_indices=face_indices,
        backend_name=(left.get("backend") or {}).get("name") or "",
        backend_version=(left.get("backend") or {}).get("version") or "",
        model_id=(left.get("backend") or {}).get("model_id") or "",
        model_sha256=(left.get("backend") or {}).get("model_sha256"),
        raw_model_class=None,
        confidence=None,
        confidence_available=False,
        truth_state="PROPOSED",
        review_state="DOCTOR_MODIFIED",
        real_inference=bool(left.get("real_inference")),
    )
    if left_kind == "point":
        merged["geometry_ref"]["role"] = "predicted_point_partition"
        merged["geometry_ref"]["point_indices"] = point_indices
        merged["geometry_ref"]["point_count"] = len(point_indices)
        merged["geometry_ref"]["coordinate_space"] = coordinate_space
        merged["geometry_ref"]["face_count"] = 0
    merged["parent_instance_ids"] = [left["instance_id"], right["instance_id"]]
    merged["model_prediction_preserved"] = True
    remaining = [
        item
        for item in review["instances"]
        if item["instance_id"] not in {left["instance_id"], right["instance_id"]}
    ]
    review["instances"] = [*remaining, merged]
    _event(
        review,
        "merge",
        {
            "instance_id": merged["instance_id"],
            "parents": merged["parent_instance_ids"],
            "operation": "merge",
            "geometry_kind": left_kind,
            "parent_raw_model_classes": [
                left.get("raw_model_class"),
                right.get("raw_model_class"),
            ],
        },
        affected=[left["instance_id"], right["instance_id"], merged["instance_id"]],
    )
