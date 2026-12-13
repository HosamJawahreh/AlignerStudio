"""Bite-dependent occlusion foundation.

Contacts are geometric measurements. They are computed only from two real
arches, a supplied bite or rigid registration, and crown surfaces. A missing
arch is not invented. Presentation geometry is not an occlusal surface.
Clinical Class labels and clinical occlusal contact stay unassigned.
"""

from __future__ import annotations

import copy
import math
import uuid
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

import numpy as np
import trimesh

from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    _quaternion,
    _translation,
)
from domain.treatment_plan.v1_setup_movement import _face_map, _transform_vertices
from engines.validation.geometric_engine import _aabb_distance, measure_mesh_contact

CONTRACT_VERSION = "v1-occlusion-1"
CONTACT_METHOD = "interarch_triangle_proximity"
CONTACT_METHOD_VERSION = "v1-occlusion-contact-1"
BITE_METHOD = "bite_scan_reference"
TRANSFORM_METHOD = "doctor_rigid_transform"
CONTACT_CANDIDATE_MM = 0.2
_ARCHES = ("upper", "lower")
_REVIEW_STATES = frozenset({"accepted_for_review", "requires_review", "rejected"})
_EVALUATION_TARGETS = frozenset({"baseline", "current_setup", "stage", "source_arches"})


class OcclusionError(SetupFoundationError):
    """An occlusion action cannot be applied."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "availability": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "value": None,
        "reason": reason,
        "clinical_interpretation": "NOT_AVAILABLE",
        "method": None,
        "method_version": None,
    }


def _analysis_block() -> dict[str, Any]:
    return {
        "overjet": _unavailable(
            "Overjet needs a reviewed registration and validated incisor references."
        ),
        "overbite": _unavailable(
            "Overbite needs a reviewed registration and validated incisor references."
        ),
        "crossbite_candidates": _unavailable(
            "Crossbite is a clinical interpretation and is not assigned from geometry."
        ),
        "posterior_contact_map": _unavailable(
            "Posterior contact maps need reviewed tooth identity."
        ),
        "anterior_contact_map": _unavailable(
            "Anterior contact maps need reviewed tooth identity."
        ),
        "occlusal_clearance": _unavailable(
            "Geometric occlusal clearance is computed only from opposing crown surfaces."
        ),
        "bite_shift": _unavailable(
            "No planned jaw transform is stored. Tooth motion is not a bite shift."
        ),
    }


def empty_occlusion_document(case_id: str) -> dict[str, Any]:
    created = _now()
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "record": {
            "case_id": case_id,
            "upper_source": None,
            "lower_source": None,
            "bite_registration_ref": None,
            "source_scan_hashes": {"upper": None, "lower": None},
            "prepared_hashes": {"upper": None, "lower": None},
            "setup_version": {"upper": None, "lower": None},
            "staging_version": {"upper": None, "lower": None},
            "registration_method": None,
            "provenance": None,
            "truth_state": "NOT_AVAILABLE",
            "validation_state": "NOT_EVALUATED",
            "timestamp": created,
            "author_role": None,
        },
        "registration": _empty_registration(
            "No bite registration or explicit rigid transform is stored."
        ),
        "reviewed_registration": None,
        "registration_attempts": [],
        "arch_relationship": _empty_relationship(
            "No registered arch relationship is available."
        ),
        "contacts": _empty_contacts(
            "Geometric contact needs both arches and a reviewed registration."
        ),
        "clearance": _empty_clearance(
            "Inter-arch clearance needs both arches and a reviewed registration."
        ),
        "evaluation": {
            "evaluated_against": None,
            "stage_index": None,
            "setup_versions": {"upper": None, "lower": None},
            "staging_versions": {"upper": None, "lower": None},
            "source_hashes": {"upper": None, "lower": None},
            "prepared_hashes": {"upper": None, "lower": None},
            "reason": "Occlusion has not been evaluated.",
        },
        "computed_results": [],
        "active_result_id": None,
        "review": {
            "state": "not_available",
            "comment": "",
            "finding": "",
            "author_role": None,
            "timestamp": None,
            "clinical_verification": False,
            "result_id": None,
        },
        "analysis": _analysis_block(),
        "validation_findings": [],
        "freshness": "unavailable",
        "stale": False,
        "stale_reason": None,
        "clinically_approved": False,
        "clinical_occlusal_contact": None,
        "timings_ms": {},
        "limitations": [
            "Geometric contact is not a clinical occlusal contact.",
            "Angle classification is not assigned.",
            "Doctor acceptance is not clinical verification.",
            "A single arch does not create occlusion.",
        ],
    }


def _empty_registration(reason: str) -> dict[str, Any]:
    return {
        "registration_id": None,
        "availability": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "review_state": "not_available",
        "active_for_contacts": False,
        "original_bite_source": None,
        "source_hash": None,
        "derived_registration": None,
        "transform_4x4": None,
        "transform_applies_to": None,
        "method": None,
        "method_version": None,
        "upper_sha256": None,
        "lower_sha256": None,
        "upper_prepared_sha256": None,
        "lower_prepared_sha256": None,
        "upper_artifact_id": None,
        "lower_artifact_id": None,
        "provenance": None,
        "author_role": None,
        "timestamp": None,
        "residual_error": None,
        "reason": reason,
    }


def _empty_relationship(reason: str) -> dict[str, Any]:
    return {
        "availability": "NOT_AVAILABLE",
        "observed_bite": _unavailable(reason),
        "registered_geometry": _unavailable(reason),
        "computed_relationship": _unavailable(reason),
        "clinical_interpretation": "NOT_AVAILABLE",
        "class_i_ii_iii": "NOT_AVAILABLE",
        "reason": reason,
    }


def _empty_contacts(reason: str) -> dict[str, Any]:
    return {
        "availability": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "reason": reason,
        "items": [],
        "freshness": "unavailable",
        "current": False,
        "clinical_interpretation": "NOT_AVAILABLE",
        "clinical_occlusal_contact": None,
        "method": None,
        "method_version": None,
    }


def _empty_clearance(reason: str) -> dict[str, Any]:
    return {
        "availability": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "reason": reason,
        "inter_arch_clearance": None,
        "penetration": None,
        "geometric_overlap": None,
        "contact_candidates": [],
        "pairs": [],
        "unit": "mm",
        "clinical_bite_claim": False,
        "clinical_interpretation": "NOT_AVAILABLE",
        "method": None,
        "method_version": None,
    }


def _arch_name(artifact: dict[str, Any] | None) -> str | None:
    if not isinstance(artifact, dict):
        return None
    recorded = artifact.get("arch")
    if isinstance(recorded, dict):
        return recorded.get("arch")
    if isinstance(recorded, str):
        return recorded
    return None


def _artifact_id(artifact: dict[str, Any]) -> str | None:
    value = artifact.get("artifact_id") or artifact.get("sha256")
    return str(value) if value else None


def _prepared_sha(artifact: dict[str, Any]) -> str | None:
    direct = artifact.get("prepared_sha256")
    if direct:
        return str(direct)
    segmentation = artifact.get("segmentation")
    if isinstance(segmentation, dict) and segmentation.get("prepared_sha256"):
        return str(segmentation["prepared_sha256"])
    return None


def _source_ref(artifact: dict[str, Any] | None, arch: str) -> dict[str, Any] | None:
    if not isinstance(artifact, dict):
        return None
    return {
        "arch": arch,
        "artifact_id": _artifact_id(artifact),
        "sha256": artifact.get("sha256"),
        "prepared_sha256": _prepared_sha(artifact),
        "role": artifact.get("role"),
    }


def _active_row(
    document: dict[str, Any] | None,
    id_key: str,
    rows_key: str,
    row_id_key: str,
) -> dict[str, Any] | None:
    if not isinstance(document, dict):
        return None
    rows = [row for row in document.get(rows_key) or [] if isinstance(row, dict)]
    active = document.get(id_key)
    for row in rows:
        if row.get(row_id_key) == active:
            return row
    return rows[-1] if rows else None


def _version_pointer(row: dict[str, Any] | None, id_key: str) -> dict[str, Any] | None:
    if row is None:
        return None
    return {"id": row.get(id_key), "version": row.get("version")}


def _plan_versions(
    setups: dict[str, Any] | None,
    stagings: dict[str, Any] | None,
) -> dict[str, dict[str, Any | None]]:
    setup_map = setups if isinstance(setups, dict) else {}
    staging_map = stagings if isinstance(stagings, dict) else {}
    setup_versions: dict[str, Any | None] = {}
    staging_versions: dict[str, Any | None] = {}
    for arch in _ARCHES:
        setup = _active_row(setup_map.get(arch), "active_setup_id", "setups", "setup_id")
        staging = _active_row(
            staging_map.get(arch), "active_staging_id", "stagings", "staging_id"
        )
        setup_versions[arch] = _version_pointer(setup, "setup_id")
        staging_versions[arch] = _version_pointer(staging, "staging_id")
    return {"setup": setup_versions, "staging": staging_versions}


def _provenance(method: str, version: str, role: str, timestamp: str) -> dict[str, Any]:
    return {
        "method": method,
        "method_version": version,
        "author_role": role,
        "timestamp": timestamp,
        "source": "v1_occlusion",
    }


def _rigid_transform(value: Any) -> tuple[list[list[float]] | None, str | None]:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None, "invalid_registration_transform"
    if matrix.shape != (4, 4) or not bool(np.isfinite(matrix).all()):
        return None, "invalid_registration_transform"
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        return None, "invalid_registration_transform"
    linear = matrix[:3, :3]
    if abs(float(np.linalg.det(linear)) - 1.0) > 1e-4:
        return None, "invalid_registration_transform"
    if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-4):
        return None, "invalid_registration_transform"
    return [[float(item) for item in row] for row in matrix], None


def _apply_matrix(vertices: np.ndarray, transform: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    homogeneous = np.concatenate(
        [vertices, np.ones((len(vertices), 1), dtype=np.float64)],
        axis=1,
    )
    return (homogeneous @ matrix.T)[:, :3]


def _pose_lists(payload: dict[str, Any] | None) -> tuple[list[float], list[float]] | None:
    if not isinstance(payload, dict) or payload.get("truth_state") == "NOT_AVAILABLE":
        return None
    translation = payload.get("translation")
    rotation = payload.get("rotation")
    if isinstance(translation, dict):
        if translation.get("truth_state") == "NOT_AVAILABLE":
            return None
        translation = translation.get("value")
    if isinstance(rotation, dict):
        if rotation.get("truth_state") == "NOT_AVAILABLE":
            return None
        rotation = rotation.get("value")
    if translation is None or rotation is None:
        return None
    try:
        return _translation(translation), _quaternion(rotation)
    except SetupFoundationError:
        return None


def _tooth_pose(
    instance_id: str,
    arch: str,
    context: dict[str, Any],
    target: str,
    stage_index: int | None,
) -> tuple[list[float], list[float]] | None:
    if target == "source_arches":
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    setup = _active_row(context.get(f"{arch}_setup"), "active_setup_id", "setups", "setup_id")
    if target == "stage":
        staging = _active_row(
            context.get(f"{arch}_staging"), "active_staging_id", "stagings", "staging_id"
        )
        if staging is None or not isinstance(stage_index, int):
            return None
        stages = staging.get("stages") or []
        if stage_index < 0 or stage_index >= len(stages):
            return None
        for tooth in stages[stage_index].get("teeth") or []:
            if str(tooth.get("instance_id")) == instance_id:
                return _pose_lists(tooth.get("placement"))
        return None
    if setup is None:
        return None
    for tooth in setup.get("teeth") or []:
        if str(tooth.get("instance_id")) != instance_id:
            continue
        if target == "baseline":
            return _pose_lists((tooth.get("baseline_placement") or {}).get("current_transform"))
        return _pose_lists((tooth.get("placement") or {}).get("current_transform"))
    return None


def _sync_record(document: dict[str, Any], context: dict[str, Any], role: str | None) -> None:
    record = document["record"]
    upper = _source_ref(context.get("upper"), "upper")
    lower = _source_ref(context.get("lower"), "lower")
    record["upper_source"] = upper
    record["lower_source"] = lower
    record["source_scan_hashes"] = {
        "upper": None if upper is None else upper.get("sha256"),
        "lower": None if lower is None else lower.get("sha256"),
    }
    record["prepared_hashes"] = {
        "upper": None if upper is None else upper.get("prepared_sha256"),
        "lower": None if lower is None else lower.get("prepared_sha256"),
    }
    versions = _plan_versions(
        {arch: context.get(f"{arch}_setup") for arch in _ARCHES},
        {arch: context.get(f"{arch}_staging") for arch in _ARCHES},
    )
    record["setup_version"] = versions["setup"]
    record["staging_version"] = versions["staging"]
    record["timestamp"] = _now()
    if role:
        record["author_role"] = role
    document["clinical_occlusal_contact"] = None
    document["clinically_approved"] = False


def _add_finding(findings: list[str], code: str) -> None:
    if code not in findings:
        findings.append(code)


def _retire_active_results(document: dict[str, Any], reason: str) -> None:
    """Keep stored measurements. Stop presenting them as the current occlusion."""
    if document.get("computed_results"):
        document["stale"] = True
        document["stale_reason"] = reason
        document["freshness"] = "stale"
        _add_finding(document["validation_findings"], "stale_occlusion_results")
    document["contacts"] = _empty_contacts(reason)
    document["clearance"] = _empty_clearance(reason)
    document["active_result_id"] = None


def validate_occlusion(document: dict[str, Any], context: dict[str, Any]) -> list[str]:
    """Report occlusion defects. This does not rewrite transforms or arches."""
    findings = list(document.get("validation_findings") or [])
    upper = context.get("upper") if isinstance(context.get("upper"), dict) else None
    lower = context.get("lower") if isinstance(context.get("lower"), dict) else None
    if upper is None or lower is None:
        _add_finding(findings, "missing_arch")
    if upper is not None and _arch_name(upper) not in {None, "upper"}:
        _add_finding(findings, "inconsistent_arch_references")
    if lower is not None and _arch_name(lower) not in {None, "lower"}:
        _add_finding(findings, "inconsistent_arch_references")
    reviewed = document.get("reviewed_registration")
    registration = reviewed if isinstance(reviewed, dict) else document.get("registration") or {}
    if isinstance(registration, dict) and registration.get("availability") == "RECORDED":
        if registration.get("upper_artifact_id") and upper is not None:
            if registration["upper_artifact_id"] != _artifact_id(upper):
                _add_finding(findings, "inconsistent_arch_references")
        if registration.get("lower_artifact_id") and lower is not None:
            if registration["lower_artifact_id"] != _artifact_id(lower):
                _add_finding(findings, "inconsistent_arch_references")
        for arch, artifact in (("upper", upper), ("lower", lower)):
            if artifact is None:
                continue
            stored = registration.get(f"{arch}_sha256")
            current = artifact.get("sha256")
            if stored and current and stored != current:
                _add_finding(findings, "source_hash_mismatch")
            stored_prepared = registration.get(f"{arch}_prepared_sha256")
            current_prepared = _prepared_sha(artifact)
            if stored_prepared and current_prepared and stored_prepared != current_prepared:
                _add_finding(findings, "source_hash_mismatch")
        if not registration.get("provenance") or not registration.get("method"):
            _add_finding(findings, "missing_provenance")
        if registration.get("transform_4x4") is not None:
            _, invalid = _rigid_transform(registration.get("transform_4x4"))
            if invalid:
                _add_finding(findings, "invalid_registration_transform")
    if not isinstance(reviewed, dict) and (
        not isinstance(registration, dict) or registration.get("availability") != "RECORDED"
    ):
        _add_finding(findings, "missing_bite_registration")
    if document.get("stale") is True:
        _add_finding(findings, "stale_occlusion_results")
    return findings


def _blocking(findings: list[str]) -> bool:
    return any(
        code in findings
        for code in (
            "missing_arch",
            "inconsistent_arch_references",
            "missing_bite_registration",
            "invalid_registration_transform",
            "source_hash_mismatch",
            "missing_provenance",
            "stale_setup_staging",
            "invalid_geometry",
        )
    )


def note_plan_version(
    document: dict[str, Any],
    *,
    setups: dict[str, Any] | None,
    stagings: dict[str, Any] | None,
    upper: dict[str, Any] | None = None,
    lower: dict[str, Any] | None = None,
) -> None:
    """A new setup or staging version retires current occlusion without editing it."""
    versions = _plan_versions(setups, stagings)
    record = document.setdefault("record", {})
    record["setup_version"] = versions["setup"]
    record["staging_version"] = versions["staging"]
    if not document.get("computed_results"):
        return
    evaluation = document.get("evaluation") or {}
    changed = evaluation.get("setup_versions") != versions["setup"] or evaluation.get(
        "staging_versions"
    ) != versions["staging"]
    if upper is not None or lower is not None:
        hashes = evaluation.get("source_hashes") or {}
        if upper is not None and hashes.get("upper") and hashes.get("upper") != upper.get("sha256"):
            changed = True
            _add_finding(document.setdefault("validation_findings", []), "source_hash_mismatch")
        if lower is not None and hashes.get("lower") and hashes.get("lower") != lower.get("sha256"):
            changed = True
            _add_finding(document.setdefault("validation_findings", []), "source_hash_mismatch")
    if changed:
        _add_finding(document.setdefault("validation_findings", []), "stale_setup_staging")
        _retire_active_results(
            document,
            "The setup or staging version changed. Previous occlusion is stale and is not reused.",
        )


def _require_role(payload: dict[str, Any]) -> str:
    return _actor(payload.get("actor_role"))


def _bind_registration(
    context: dict[str, Any],
    *,
    method: str,
    method_version: str,
    role: str,
    transform: list[list[float]] | None,
    bite_source: dict[str, Any] | None,
    source_hash: str | None,
) -> dict[str, Any]:
    created = _now()
    registration_id = uuid.uuid4().hex
    upper = _source_ref(context.get("upper"), "upper")
    lower = _source_ref(context.get("lower"), "lower")
    derived = None
    if transform is not None:
        derived = {
            "registration_id": registration_id,
            "transform_4x4": transform,
            "transform_applies_to": "lower_into_upper",
            "method": method,
            "method_version": method_version,
            "residual_error": None,
            "author_role": role,
            "timestamp": created,
        }
    return {
        "registration_id": registration_id,
        "availability": "RECORDED",
        "truth_state": "USER_PROVIDED",
        "review_state": "requires_review",
        "active_for_contacts": False,
        "original_bite_source": bite_source,
        "source_hash": source_hash,
        "derived_registration": derived,
        "transform_4x4": transform,
        "transform_applies_to": None if transform is None else "lower_into_upper",
        "method": method,
        "method_version": method_version,
        "upper_sha256": None if upper is None else upper.get("sha256"),
        "lower_sha256": None if lower is None else lower.get("sha256"),
        "upper_prepared_sha256": None if upper is None else upper.get("prepared_sha256"),
        "lower_prepared_sha256": None if lower is None else lower.get("prepared_sha256"),
        "upper_artifact_id": None if upper is None else upper.get("artifact_id"),
        "lower_artifact_id": None if lower is None else lower.get("artifact_id"),
        "provenance": _provenance(method, method_version, role, created),
        "author_role": role,
        "timestamp": created,
        "residual_error": None,
        "reason": "Registration is stored and requires review before geometric contact.",
    }


def _reject_attempt(document: dict[str, Any], reason: str) -> None:
    document["registration_attempts"].append(
        {
            "status": "rejected",
            "reason": reason,
            "transform_stored": False,
            "timestamp": _now(),
        }
    )
    _add_finding(document["validation_findings"], reason)


def register_bite(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    role = _require_role(payload)
    _sync_record(document, context, role)
    document["validation_findings"] = [
        code
        for code in document["validation_findings"]
        if code
        not in {"missing_bite_registration", "missing_provenance", "invalid_registration_transform"}
    ]
    if context.get("upper") is None or context.get("lower") is None:
        _add_finding(document["validation_findings"], "missing_arch")
        document["record"]["truth_state"] = "NOT_AVAILABLE"
        document["record"]["validation_state"] = "INVALID"
        return document
    source_hash = payload.get("source_hash")
    method = str(payload.get("method") or "")
    method_version = str(payload.get("method_version") or "")
    if not source_hash or not method or not method_version:
        code = "missing_provenance" if not method else "missing_bite_registration"
        _reject_attempt(document, code)
        if not source_hash:
            _add_finding(document["validation_findings"], "missing_bite_registration")
        document["record"]["validation_state"] = "INVALID"
        return document
    bite = context.get("bite") if isinstance(context.get("bite"), dict) else None
    if bite is not None and bite.get("sha256") and bite.get("sha256") != source_hash:
        _reject_attempt(document, "source_hash_mismatch")
        document["record"]["validation_state"] = "INVALID"
        return document
    transform = None
    if payload.get("transform_4x4") is not None:
        transform, invalid = _rigid_transform(payload.get("transform_4x4"))
        if invalid:
            _reject_attempt(document, invalid)
            document["record"]["validation_state"] = "INVALID"
            return document
    bite_source = {
        "source_id": payload.get("bite_source_id")
        or (None if bite is None else _artifact_id(bite)),
        "source_hash": source_hash,
        "role": "bite_registration",
    }
    registration = _bind_registration(
        context,
        method=method,
        method_version=method_version,
        role=role,
        transform=transform,
        bite_source=bite_source,
        source_hash=str(source_hash),
    )
    document["registration"] = registration
    document["registration_attempts"].append(copy.deepcopy(registration))
    record = document["record"]
    record["bite_registration_ref"] = bite_source
    record["registration_method"] = method
    record["provenance"] = registration["provenance"]
    record["truth_state"] = "USER_PROVIDED"
    record["validation_state"] = "REQUIRES_REVIEW"
    return document


def set_registration_transform(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    role = _require_role(payload)
    _sync_record(document, context, role)
    if context.get("upper") is None or context.get("lower") is None:
        _add_finding(document["validation_findings"], "missing_arch")
        document["record"]["truth_state"] = "NOT_AVAILABLE"
        document["record"]["validation_state"] = "INVALID"
        return document
    method = str(payload.get("method") or TRANSFORM_METHOD)
    method_version = str(payload.get("method_version") or "")
    if not method_version:
        _reject_attempt(document, "missing_provenance")
        document["record"]["validation_state"] = "INVALID"
        return document
    transform, invalid = _rigid_transform(payload.get("transform_4x4"))
    if invalid or transform is None:
        _reject_attempt(document, "invalid_registration_transform")
        document["record"]["validation_state"] = "INVALID"
        return document
    previous_bite = (document.get("registration") or {}).get("original_bite_source")
    registration = _bind_registration(
        context,
        method=method,
        method_version=method_version,
        role=role,
        transform=transform,
        bite_source=previous_bite,
        source_hash=(document.get("registration") or {}).get("source_hash"),
    )
    document["registration"] = registration
    document["registration_attempts"].append(copy.deepcopy(registration))
    record = document["record"]
    record["registration_method"] = method
    record["provenance"] = registration["provenance"]
    record["truth_state"] = "USER_PROVIDED"
    record["validation_state"] = "REQUIRES_REVIEW"
    return document


def review_registration(
    document: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    role = _require_role(payload)
    state = str(payload.get("review_state") or "")
    if state not in _REVIEW_STATES:
        raise OcclusionError("Registration review state is not recognized.")
    registration = document.get("registration") or {}
    if registration.get("availability") != "RECORDED":
        raise OcclusionError("There is no registration to review.")
    updated = copy.deepcopy(registration)
    updated["review_state"] = state
    updated["review"] = {
        "state": state,
        "comment": str(payload.get("comment") or ""),
        "finding": str(payload.get("finding") or ""),
        "author_role": role,
        "timestamp": _now(),
        "clinical_verification": False,
    }
    updated["active_for_contacts"] = bool(
        state == "accepted_for_review" and updated.get("transform_4x4") is not None
    )
    document["registration"] = updated
    if state == "accepted_for_review" and updated["active_for_contacts"]:
        previous = document.get("reviewed_registration")
        document["reviewed_registration"] = copy.deepcopy(updated)
        if (
            isinstance(previous, dict)
            and previous.get("registration_id") != updated.get("registration_id")
            and document.get("computed_results")
        ):
            _retire_active_results(
                document,
                "Reviewed registration changed. Previous occlusion is stale until re-evaluated.",
            )
    elif state == "rejected":
        document["reviewed_registration"] = None
        _retire_active_results(
            document,
            "The registration was rejected. Geometric contact is not available.",
        )
    document["record"]["validation_state"] = (
        "REQUIRES_REVIEW" if state != "accepted_for_review" else "ACCEPTED_FOR_REVIEW"
    )
    document["clinically_approved"] = False
    return document


def review_findings(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    role = _require_role(payload)
    state = str(payload.get("review_state") or "")
    if state not in _REVIEW_STATES:
        raise OcclusionError("Occlusion review state is not recognized.")
    result_id = document.get("active_result_id")
    if result_id is None:
        raise OcclusionError("There is no current occlusion result to review.")
    document["review"] = {
        "state": state,
        "comment": str(payload.get("comment") or ""),
        "finding": str(payload.get("finding") or ""),
        "author_role": role,
        "timestamp": _now(),
        "clinical_verification": False,
        "result_id": result_id,
    }
    document["clinically_approved"] = False
    document["clinical_occlusal_contact"] = None
    return document


def set_bite_shift(
    document: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    role = _require_role(payload)
    transform, invalid = _rigid_transform(payload.get("transform_4x4"))
    if invalid or transform is None:
        _add_finding(document["validation_findings"], "invalid_registration_transform")
        document["analysis"]["bite_shift"] = _unavailable(
            "The planned jaw transform is not a valid rigid transform."
        )
        return document
    created = _now()
    document["analysis"]["bite_shift"] = {
        "availability": "RECORDED",
        "truth_state": "USER_PROVIDED",
        "value": transform,
        "reason": "Planned jaw transform stored separately from tooth motion.",
        "clinical_interpretation": "NOT_AVAILABLE",
        "method": "planned_jaw_transform",
        "method_version": str(payload.get("method_version") or "v1"),
        "author_role": role,
        "timestamp": created,
        "applied_to_contacts": False,
        "provenance": _provenance(
            "planned_jaw_transform",
            str(payload.get("method_version") or "v1"),
            role,
            created,
        ),
    }
    if document.get("computed_results"):
        _retire_active_results(
            document,
            "The planned jaw transform changed. Previous occlusion is stale until re-evaluated.",
        )
    return document


def _relationship_from_registration(registration: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(registration, dict) or registration.get("availability") != "RECORDED":
        return _empty_relationship("No reviewed registration establishes an arch relationship.")
    observed = registration.get("original_bite_source")
    transform = registration.get("transform_4x4")
    observed_block = (
        {
            "availability": "RECORDED",
            "truth_state": "USER_PROVIDED",
            "value": copy.deepcopy(observed),
            "reason": "Observed bite source supplied with the registration.",
            "clinical_interpretation": "NOT_AVAILABLE",
            "method": registration.get("method"),
            "method_version": registration.get("method_version"),
        }
        if observed
        else _unavailable("No bite scan source is stored with this registration.")
    )
    if transform is None:
        return {
            "availability": "NOT_AVAILABLE",
            "observed_bite": observed_block,
            "registered_geometry": _unavailable("A registration transform was not supplied."),
            "computed_relationship": _unavailable(
                "An arch relationship is not computed without a registration transform."
            ),
            "clinical_interpretation": "NOT_AVAILABLE",
            "class_i_ii_iii": "NOT_AVAILABLE",
            "reason": "Bite evidence is incomplete for a spatial relationship.",
        }
    translation = [float(transform[0][3]), float(transform[1][3]), float(transform[2][3])]
    return {
        "availability": "COMPUTED",
        "observed_bite": observed_block,
        "registered_geometry": {
            "availability": "RECORDED",
            "truth_state": "USER_PROVIDED",
            "value": copy.deepcopy(transform),
            "transform_applies_to": "lower_into_upper",
            "reason": "Rigid registration supplied for the lower arch.",
            "clinical_interpretation": "NOT_AVAILABLE",
            "method": registration.get("method"),
            "method_version": registration.get("method_version"),
        },
        "computed_relationship": {
            "availability": "COMPUTED",
            "truth_state": "COMPUTED",
            "value": {"translation": translation},
            "reason": "Translation of the supplied rigid registration. Not a clinical bite class.",
            "clinical_interpretation": "NOT_AVAILABLE",
            "clinical_label": None,
            "method": registration.get("method"),
            "method_version": registration.get("method_version"),
        },
        "clinical_interpretation": "NOT_AVAILABLE",
        "class_i_ii_iii": "NOT_AVAILABLE",
        "reason": "Geometric relationship only. Clinical class is not assigned.",
    }


def _instance_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: list[int],
    translation: list[float],
    rotation: list[float],
    registration: list[list[float]] | None,
) -> trimesh.Trimesh | None:
    if not face_indices:
        return None
    chosen_index = np.asarray(face_indices, dtype=np.int64)
    if (
        chosen_index.size == 0
        or int(chosen_index.min()) < 0
        or int(chosen_index.max()) >= len(faces)
    ):
        return None
    chosen = faces[chosen_index]
    if chosen.ndim != 2 or chosen.shape[1] != 3:
        return None
    used = np.unique(chosen.reshape(-1))
    if used.size == 0 or int(used.min()) < 0 or int(used.max()) >= len(vertices):
        return None
    local = vertices[used]
    moved = _transform_vertices(local, translation, rotation)
    if registration is not None:
        moved = _apply_matrix(moved, registration)
    if not bool(np.isfinite(moved).all()):
        return None
    remap = {int(origin): index for index, origin in enumerate(used)}
    remapped = np.asarray(
        [[remap[int(index)] for index in face] for face in chosen],
        dtype=np.int64,
    )
    return trimesh.Trimesh(moved, remapped, process=False)


def measure_interarch_contacts(
    *,
    upper_vertices: np.ndarray,
    upper_faces: np.ndarray,
    lower_vertices: np.ndarray,
    lower_faces: np.ndarray,
    upper_membership: dict[str, list[int]],
    lower_membership: dict[str, list[int]],
    upper_poses: dict[str, tuple[list[float], list[float]]],
    lower_poses: dict[str, tuple[list[float], list[float]]],
    registration_transform: list[list[float]],
    evaluation: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic geometric contact and clearance. No clinical label is assigned."""
    started = perf_counter()
    findings: list[str] = []
    upper_meshes: list[tuple[str, trimesh.Trimesh]] = []
    lower_meshes: list[tuple[str, trimesh.Trimesh]] = []
    for instance_id, indices in sorted(upper_membership.items()):
        pose = upper_poses.get(instance_id)
        if pose is None:
            continue
        mesh = _instance_mesh(
            upper_vertices, upper_faces, indices, pose[0], pose[1], None
        )
        if mesh is None:
            _add_finding(findings, "invalid_geometry")
            continue
        upper_meshes.append((instance_id, mesh))
    for instance_id, indices in sorted(lower_membership.items()):
        pose = lower_poses.get(instance_id)
        if pose is None:
            continue
        mesh = _instance_mesh(
            lower_vertices,
            lower_faces,
            indices,
            pose[0],
            pose[1],
            registration_transform,
        )
        if mesh is None:
            _add_finding(findings, "invalid_geometry")
            continue
        lower_meshes.append((instance_id, mesh))
    pairs: list[dict[str, Any]] = []
    if not upper_meshes or not lower_meshes:
        _add_finding(findings, "invalid_geometry")
    for upper_id, upper_mesh in upper_meshes:
        for lower_id, lower_mesh in lower_meshes:
            separation = _aabb_distance(upper_mesh.bounds, lower_mesh.bounds)
            measured = measure_mesh_contact(
                upper_mesh,
                lower_mesh,
                max(CONTACT_CANDIDATE_MM, separation + 1e-4),
                1e-8,
                proximity_threshold=CONTACT_CANDIDATE_MM,
            )
            clearance = measured.clearance
            depth = measured.depth
            finite_clearance = isinstance(clearance, (int, float)) and math.isfinite(
                float(clearance)
            )
            finite_depth = isinstance(depth, (int, float)) and math.isfinite(float(depth))
            if not finite_clearance:
                _add_finding(findings, "non_finite_measurement")
                continue
            point_a = (
                None if measured.point_a is None else [float(item) for item in measured.point_a]
            )
            point_b = (
                None if measured.point_b is None else [float(item) for item in measured.point_b]
            )
            intersects = bool(measured.intersects)
            pairs.append(
                {
                    "upper_instance_id": upper_id,
                    "lower_instance_id": lower_id,
                    "location": {"upper": point_a, "lower": point_b},
                    "clearance": float(clearance),
                    "intersection": intersects,
                    "penetration": float(depth) if intersects and finite_depth else None,
                    "stage_index": evaluation.get("stage_index"),
                    "setup_versions": copy.deepcopy(evaluation.get("setup_versions")),
                    "staging_versions": copy.deepcopy(evaluation.get("staging_versions")),
                    "method": CONTACT_METHOD,
                    "method_version": CONTACT_METHOD_VERSION,
                    "truth_state": "COMPUTED",
                    "provenance": copy.deepcopy(provenance),
                    "semantics": (
                        "geometric_contact"
                        if intersects or float(clearance) <= CONTACT_CANDIDATE_MM
                        else "geometric_proximity"
                    ),
                    "clinical_interpretation": None,
                    "clinical_occlusal_contact": None,
                }
            )
    elapsed_ms = (perf_counter() - started) * 1000.0
    candidates = [
        pair
        for pair in pairs
        if pair["intersection"] or pair["clearance"] <= CONTACT_CANDIDATE_MM
    ]
    finite_clearances = [pair["clearance"] for pair in pairs]
    penetrations = [pair["penetration"] for pair in pairs if pair["penetration"] is not None]
    return {
        "pairs": pairs,
        "candidates": candidates,
        "inter_arch_clearance": min(finite_clearances) if finite_clearances else None,
        "penetration": max(penetrations) if penetrations else None,
        "geometric_overlap": any(pair["intersection"] for pair in pairs) if pairs else None,
        "findings": findings,
        "timings_ms": {"geometric_contact": elapsed_ms},
    }


def _poses_for_arch(
    arch: str,
    membership: dict[str, list[int]],
    context: dict[str, Any],
    target: str,
    stage_index: int | None,
) -> dict[str, tuple[list[float], list[float]]] | None:
    poses: dict[str, tuple[list[float], list[float]]] = {}
    for instance_id in membership:
        pose = _tooth_pose(instance_id, arch, context, target, stage_index)
        if pose is None:
            return None
        poses[instance_id] = pose
    return poses


def _evaluation_target(
    payload: dict[str, Any],
    context: dict[str, Any],
) -> tuple[str, int | None, str | None]:
    requested = str(payload.get("evaluate_against") or "")
    if requested == "":
        if context.get("upper_setup") or context.get("lower_setup"):
            requested = "current_setup"
        else:
            requested = "source_arches"
    if requested not in _EVALUATION_TARGETS:
        return "source_arches", None, "The requested evaluation target is not recognized."
    stage_index = payload.get("stage_index")
    if requested == "stage":
        if not isinstance(stage_index, int):
            return requested, None, "A stage index is required to evaluate staged positions."
        if context.get("upper_staging") is None or context.get("lower_staging") is None:
            return (
                requested,
                stage_index,
                "Staged positions were requested and a staging version is missing.",
            )
        return requested, stage_index, None
    if requested in {"baseline", "current_setup"} and (
        context.get("upper_setup") is None or context.get("lower_setup") is None
    ):
        return requested, None, "That setup evaluation needs both arch setup versions."
    return requested, None, None


def evaluate_occlusion(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    role = _require_role(payload)
    _sync_record(document, context, role)
    document["validation_findings"] = [
        code
        for code in document.get("validation_findings") or []
        if code
        not in {
            "missing_arch",
            "missing_bite_registration",
            "invalid_geometry",
            "non_finite_measurement",
            "stale_setup_staging",
            "inconsistent_arch_references",
            "source_hash_mismatch",
            "missing_provenance",
            "invalid_registration_transform",
        }
    ]
    target, stage_index, target_reason = _evaluation_target(payload, context)
    versions = _plan_versions(
        {arch: context.get(f"{arch}_setup") for arch in _ARCHES},
        {arch: context.get(f"{arch}_staging") for arch in _ARCHES},
    )
    if target == "stage" and target_reason is None:
        for arch in _ARCHES:
            staging = _active_row(
                context.get(f"{arch}_staging"),
                "active_staging_id",
                "stagings",
                "staging_id",
            )
            setup = versions["setup"][arch]
            if isinstance(staging, dict) and setup is not None:
                if staging.get("source_setup_version") != setup.get("version"):
                    target_reason = "Staging does not match the current setup version."
                    _add_finding(document["validation_findings"], "stale_setup_staging")
    findings = validate_occlusion(document, context)
    document["validation_findings"] = findings
    registration = document.get("reviewed_registration")
    ready = (
        isinstance(registration, dict)
        and registration.get("active_for_contacts") is True
        and registration.get("review_state") == "accepted_for_review"
    )
    if target_reason or not ready or _blocking(findings):
        reason = target_reason
        if context.get("upper") is None or context.get("lower") is None:
            missing = "upper" if context.get("upper") is None else "lower"
            reason = (
                f"The {missing} arch is missing. Occlusion is not inferred from one arch."
            )
        elif not ready:
            reason = reason or (
                "Geometric contact waits for a reviewed registration transform. "
                "Two arches alone are not occlusion."
            )
        elif "source_hash_mismatch" in findings:
            reason = "A source hash does not match the registration. Occlusion was not recomputed."
        elif "invalid_registration_transform" in findings:
            reason = "The registration transform is invalid. It was not replaced."
        elif "invalid_geometry" in findings:
            reason = "Crown surfaces are invalid. Occlusion contact was not computed."
        document["arch_relationship"] = _relationship_from_registration(
            registration if isinstance(registration, dict) else None
        )
        document["record"]["truth_state"] = (
            "USER_PROVIDED" if ready else document["record"].get("truth_state") or "NOT_AVAILABLE"
        )
        if not ready and document["record"]["truth_state"] == "NOT_AVAILABLE":
            document["record"]["validation_state"] = "INVALID" if findings else "NOT_AVAILABLE"
        _retire_active_results(document, reason or "Occlusion cannot be evaluated.")
        if not document.get("computed_results"):
            document["stale"] = False
            document["freshness"] = "unavailable"
            document["stale_reason"] = None
            document["validation_findings"] = [
                code
                for code in document["validation_findings"]
                if code != "stale_occlusion_results"
            ]
        document["evaluation"]["reason"] = reason
        return document

    upper_vertices = context.get("upper_vertices")
    lower_vertices = context.get("lower_vertices")
    upper_faces = context.get("upper_faces")
    lower_faces = context.get("lower_faces")
    if (
        upper_vertices is None
        or lower_vertices is None
        or upper_faces is None
        or lower_faces is None
    ):
        reason = "Crown surfaces were not supplied. Geometric contact stays NOT_AVAILABLE."
        document["arch_relationship"] = _relationship_from_registration(registration)
        _retire_active_results(document, reason)
        if not document.get("computed_results"):
            document["stale"] = False
            document["freshness"] = "unavailable"
            document["stale_reason"] = None
            document["validation_findings"] = [
                code
                for code in document["validation_findings"]
                if code != "stale_occlusion_results"
            ]
        document["evaluation"]["reason"] = reason
        return document

    upper_membership = _face_map(context["upper"])
    lower_membership = _face_map(context["lower"])
    if not upper_membership or not lower_membership:
        reason = (
            "Presentation geometry is not an occlusion surface. "
            "No crown faces are available for geometric contact."
            if _presentation_only(context["upper"]) or _presentation_only(context["lower"])
            else "Crown surfaces were not supplied. Geometric contact stays NOT_AVAILABLE."
        )
        if _presentation_only(context["upper"]) or _presentation_only(context["lower"]):
            _add_finding(document["validation_findings"], "invalid_geometry")
        document["arch_relationship"] = _relationship_from_registration(registration)
        _retire_active_results(document, reason)
        document["evaluation"]["reason"] = reason
        return document

    upper_poses = _poses_for_arch("upper", upper_membership, context, target, stage_index)
    lower_poses = _poses_for_arch("lower", lower_membership, context, target, stage_index)
    if upper_poses is None or lower_poses is None:
        reason = "A requested setup or stage pose is missing. Contact was not computed."
        _add_finding(document["validation_findings"], "stale_setup_staging")
        document["arch_relationship"] = _relationship_from_registration(registration)
        _retire_active_results(document, reason)
        document["evaluation"]["reason"] = reason
        return document

    created = _now()
    provenance = _provenance(CONTACT_METHOD, CONTACT_METHOD_VERSION, role, created)
    evaluation = {
        "evaluated_against": target,
        "stage_index": stage_index,
        "setup_versions": versions["setup"],
        "staging_versions": versions["staging"],
        "source_hashes": {
            "upper": context["upper"].get("sha256"),
            "lower": context["lower"].get("sha256"),
        },
        "prepared_hashes": {
            "upper": _prepared_sha(context["upper"]),
            "lower": _prepared_sha(context["lower"]),
        },
        "reason": None,
    }
    measured = measure_interarch_contacts(
        upper_vertices=np.asarray(upper_vertices, dtype=np.float64),
        upper_faces=np.asarray(upper_faces, dtype=np.int64),
        lower_vertices=np.asarray(lower_vertices, dtype=np.float64),
        lower_faces=np.asarray(lower_faces, dtype=np.int64),
        upper_membership=upper_membership,
        lower_membership=lower_membership,
        upper_poses=upper_poses,
        lower_poses=lower_poses,
        registration_transform=registration["transform_4x4"],
        evaluation=evaluation,
        provenance=provenance,
    )
    for code in measured["findings"]:
        _add_finding(document["validation_findings"], code)
    document["timings_ms"] = measured["timings_ms"]
    document["arch_relationship"] = _relationship_from_registration(registration)
    if not measured["pairs"]:
        reason = "Geometric measurements were not finite. No contact value was stored."
        if "invalid_geometry" in measured["findings"]:
            reason = "Crown surfaces are invalid. Occlusion contact was not computed."
        _retire_active_results(document, reason)
        document["evaluation"] = evaluation
        document["evaluation"]["reason"] = reason
        return document
    items = []
    for pair in measured["candidates"]:
        item = copy.deepcopy(pair)
        item["contact_id"] = uuid.uuid4().hex
        items.append(item)
    contacts = {
        "availability": "COMPUTED",
        "truth_state": "COMPUTED",
        "reason": (
            "Geometric contact candidates within the technical threshold."
            if items
            else "No geometric contact candidates within the technical threshold."
        ),
        "items": items,
        "freshness": "current",
        "current": True,
        "clinical_interpretation": "NOT_AVAILABLE",
        "clinical_occlusal_contact": None,
        "method": CONTACT_METHOD,
        "method_version": CONTACT_METHOD_VERSION,
        "technical_threshold_mm": CONTACT_CANDIDATE_MM,
        "provenance": provenance,
    }
    clearance = {
        "availability": "COMPUTED",
        "truth_state": "COMPUTED",
        "reason": "Geometric inter-arch clearance. Not a clinical bite claim.",
        "inter_arch_clearance": measured["inter_arch_clearance"],
        "penetration": measured["penetration"],
        "geometric_overlap": measured["geometric_overlap"],
        "contact_candidates": [
            pair["upper_instance_id"] + ":" + pair["lower_instance_id"] for pair in items
        ],
        "pairs": measured["pairs"],
        "unit": "mm",
        "clinical_bite_claim": False,
        "clinical_interpretation": "NOT_AVAILABLE",
        "method": CONTACT_METHOD,
        "method_version": CONTACT_METHOD_VERSION,
        "provenance": provenance,
    }
    result_id = uuid.uuid4().hex
    snapshot = {
        "result_id": result_id,
        "contacts": copy.deepcopy(contacts),
        "clearance": copy.deepcopy(clearance),
        "evaluation": copy.deepcopy(evaluation),
        "registration_id": registration.get("registration_id"),
        "provenance": provenance,
        "timestamp": created,
        "clinical_occlusal_contact": None,
        "clinically_approved": False,
    }
    document["computed_results"].append(snapshot)
    document["contacts"] = contacts
    document["clearance"] = clearance
    document["evaluation"] = evaluation
    document["active_result_id"] = result_id
    document["freshness"] = "current"
    document["stale"] = False
    document["stale_reason"] = None
    document["validation_findings"] = [
        code for code in document["validation_findings"] if code != "stale_occlusion_results"
    ]
    document["record"]["truth_state"] = "COMPUTED"
    document["record"]["validation_state"] = (
        "INVALID" if document["validation_findings"] else "VALID"
    )
    document["record"]["provenance"] = provenance
    clearance_value = measured["inter_arch_clearance"]
    document["analysis"]["occlusal_clearance"] = {
        "availability": "COMPUTED",
        "truth_state": "COMPUTED",
        "value": clearance_value,
        "unit": "mm",
        "reason": "Geometric clearance only. Not a clinical occlusal diagnosis.",
        "clinical_interpretation": "NOT_AVAILABLE",
        "method": CONTACT_METHOD,
        "method_version": CONTACT_METHOD_VERSION,
    }
    document["review"] = {
        "state": "requires_review",
        "comment": "",
        "finding": "",
        "author_role": role,
        "timestamp": created,
        "clinical_verification": False,
        "result_id": result_id,
    }
    return document


def _presentation_only(artifact: dict[str, Any]) -> bool:
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    instances = [item for item in review.get("instances") or [] if isinstance(item, dict)]
    if not instances:
        return False
    return all(
        ((item.get("geometry_ref") or {}).get("role") == "PRESENTATION_ONLY")
        for item in instances
    )


def apply_occlusion_action(
    document: dict[str, Any] | None,
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    holder = document if isinstance(document, dict) else empty_occlusion_document(
        str(context.get("case_id") or "")
    )
    action = str(payload.get("action") or "")
    if action == "evaluate":
        return evaluate_occlusion(holder, context, payload)
    if action == "register_bite":
        return register_bite(holder, context, payload)
    if action == "set_registration_transform":
        return set_registration_transform(holder, context, payload)
    if action == "review_registration":
        return review_registration(holder, payload)
    if action == "review":
        return review_findings(holder, payload)
    if action == "set_bite_shift":
        return set_bite_shift(holder, payload)
    raise OcclusionError("Unknown occlusion action.")
