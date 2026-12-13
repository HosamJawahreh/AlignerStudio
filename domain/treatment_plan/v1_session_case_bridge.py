"""Authoritative TreatmentSession → case-document planning bridge.

Validation, refinement, and manufacturing prep share one projection of session
identifiers and lightweight instance records. Meshes are never copied onto Case
documents. Explicit Case `treatment_setups` / `staging_documents` still win when
present so existing V1 fixtures stay compatible.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

from domain.treatment_plan.v1_manufacturing_session_bridge import (
    resolve_stage_arch_mesh,
    session_binding,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _artifact_arch_name(item: dict[str, Any]) -> str | None:
    recorded = item.get("arch")
    if isinstance(recorded, dict):
        name = recorded.get("arch")
        return str(name) if name else None
    if recorded is None:
        return None
    return str(recorded)


def _source_hashes(artifacts: list[dict[str, Any]], arch: str) -> dict[str, str | None]:
    source_sha256 = None
    prepared_sha256 = None
    for item in artifacts:
        if not isinstance(item, dict) or item.get("role") == "BITE_REGISTRATION":
            continue
        if _artifact_arch_name(item) != arch:
            continue
        source_sha256 = item.get("sha256")
        prepared_sha256 = item.get("prepared_sha256")
    return {"source_sha256": source_sha256, "prepared_sha256": prepared_sha256}


def _arch_of_state(state: Any) -> str | None:
    """Match review_bundle arch resolution.

    Uses stored tooth_number when present; never invents FDI.
    """
    arch = getattr(state, "arch", None)
    if arch in ("upper", "lower"):
        return str(arch)
    ref = str(getattr(state, "tooth_ref", None) or "")
    if ref.startswith("upper:"):
        return "upper"
    if ref.startswith("lower:"):
        return "lower"
    number = getattr(state, "tooth_number", None)
    if number is not None:
        return "upper" if int(number) < 30 else "lower"
    return None


def _instance_id_for_state(state: Any) -> str:
    # Prefer doctor-facing refs / FDI numbers already stored on the session.
    ref = str(getattr(state, "tooth_ref", None) or "")
    if ":instance:" in ref:
        return ref.rsplit(":instance:", 1)[-1]
    if ref:
        return ref
    number = getattr(state, "tooth_number", None)
    if number is not None:
        return str(number)
    source = getattr(state, "source_instance_id", None)
    if source is not None and str(source) != "":
        return str(source)
    return ""


def _movement_translation(state: Any) -> list[float]:
    movement = getattr(state, "movement", None)
    if movement is None:
        return [0.0, 0.0, 0.0]
    return [
        float(getattr(movement, "translation_x", 0.0) or 0.0),
        float(getattr(movement, "translation_y", 0.0) or 0.0),
        float(getattr(movement, "translation_z", 0.0) or 0.0),
    ]


def _session_arch_states(session: Any, arch: str) -> list[Any]:
    proposal = getattr(session, "proposal", None)
    setup = getattr(proposal, "setup", None)
    targets = list(getattr(setup, "target_states", ()) or ())
    return [state for state in targets if _arch_of_state(state) == arch]


def _session_stage_rows(session: Any) -> list[dict[str, Any]]:
    staging = getattr(session, "staging", None)
    stages = list(getattr(staging, "stages", ()) or ())
    rows: list[dict[str, Any]] = []
    for index, stage in enumerate(stages):
        tooth_states = list(getattr(stage, "tooth_states", ()) or ())
        refs = []
        for state in tooth_states:
            ref = getattr(state, "tooth_ref", None) or _instance_id_for_state(state)
            if ref:
                refs.append(str(ref))
        rows.append(
            {
                "stage_id": getattr(stage, "stage_id", None) or f"session-stage-{index}",
                "stage_index": getattr(stage, "stage_index", index),
                "type": getattr(getattr(stage, "stage_type", None), "value", None)
                or getattr(stage, "type", None)
                or (
                    "initial"
                    if index == 0
                    else "final"
                    if index == len(stages) - 1
                    else "intermediate"
                ),
                "tooth_count": len(refs),
                "tooth_refs": refs,
                "null_fdi_count": sum(
                    1 for state in tooth_states if getattr(state, "tooth_number", None) is None
                ),
            }
        )
    return rows


def _projected_review(
    *,
    arch: str,
    states: list[Any],
    binding: dict[str, Any],
    hashes: dict[str, str | None],
) -> dict[str, Any]:
    review_id = (
        "session-review:"
        f"{arch}:{binding.get('plan_version_id') or binding.get('plan_id') or 'none'}"
    )
    instances = []
    for state in states:
        instance_id = _instance_id_for_state(state)
        tooth_ref = getattr(state, "tooth_ref", None) or instance_id
        instances.append(
            {
                "instance_id": instance_id,
                "tooth_ref": tooth_ref,
                "arch": arch,
                "fdi": None,
                "identity_label": None,
                "geometry_ref": {
                    "role": "PLANNED_MESH",
                    "tooth_ref": tooth_ref,
                    "source_sha256": hashes.get("source_sha256"),
                    "prepared_sha256": hashes.get("prepared_sha256"),
                    # Face indices stay on the TreatmentSession meshes; not copied here.
                    "face_indices": None,
                },
            }
        )
    return {
        "review_id": review_id,
        "run_id": review_id,
        "state": "REQUIRES_REVIEW",
        "stale": False,
        "instances": instances,
        "model_snapshot_hash": str(binding.get("plan_version_id") or ""),
        "binding": {
            "source": "treatment_session",
            "plan_id": binding.get("plan_id"),
            "plan_version_id": binding.get("plan_version_id"),
            "staging_id": binding.get("staging_id"),
            "tooth_count": len(instances),
        },
        "anatomy": {
            "contract_version": "session-projection-1",
            "source_sha256": hashes.get("source_sha256"),
            "prepared_sha256": hashes.get("prepared_sha256"),
            "parent_version": 0,
            "parent_snapshot_hash": str(binding.get("plan_version_id") or ""),
            "reviewed_result_id": review_id,
            "teeth": [
                {
                    "instance_id": item["instance_id"],
                    "tooth_ref": item["tooth_ref"],
                    "arch": arch,
                    "fdi": None,
                }
                for item in instances
            ],
        },
        "projected_from_treatment_session": True,
        "clinically_approved": False,
    }


def project_artifacts_with_session_reviews(
    artifacts: list[dict[str, Any]] | None,
    session: Any | None,
) -> list[dict[str, Any]]:
    """Return artifact rows; attach ephemeral session reviews when Case review is absent."""
    rows = [copy.deepcopy(item) for item in (artifacts or []) if isinstance(item, dict)]
    if session is None:
        return rows
    binding = session_binding(session)
    by_arch = {_artifact_arch_name(item): item for item in rows if _artifact_arch_name(item)}
    for arch in ("upper", "lower"):
        states = _session_arch_states(session, arch)
        if not states:
            continue
        hashes = _source_hashes(rows, arch)
        review = _projected_review(arch=arch, states=states, binding=binding, hashes=hashes)
        existing = by_arch.get(arch)
        if existing is None:
            projected = {
                "role": "SOURCE_FILE",
                "sha256": hashes.get("source_sha256"),
                "prepared_sha256": hashes.get("prepared_sha256"),
                "arch": {"arch": arch},
                "segmentation": {
                    "review": review,
                    "source_sha256": hashes.get("source_sha256"),
                    "prepared_sha256": hashes.get("prepared_sha256"),
                    "projected_from_treatment_session": True,
                },
                "projected_from_treatment_session": True,
            }
            rows.append(projected)
            by_arch[arch] = projected
            continue
        segmentation = existing.get("segmentation")
        if not isinstance(segmentation, dict):
            segmentation = {}
            existing["segmentation"] = segmentation
        current_review = segmentation.get("review")
        if isinstance(current_review, dict) and current_review.get("instances"):
            continue
        segmentation["review"] = review
        segmentation.setdefault(
            "source_sha256",
            hashes.get("source_sha256") or existing.get("sha256"),
        )
        segmentation.setdefault("prepared_sha256", hashes.get("prepared_sha256"))
        segmentation["projected_from_treatment_session"] = True
    return rows


def project_session_setups_and_stagings(
    session: Any,
    *,
    artifacts: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Project arch setup/staging documents from the TreatmentSession (no meshes)."""
    binding = session_binding(session)
    artifact_rows = [item for item in (artifacts or []) if isinstance(item, dict)]
    stage_rows = _session_stage_rows(session)
    setups: dict[str, Any] = {}
    stagings: dict[str, Any] = {}
    tooth_counts: dict[str, int] = {}
    for arch in ("upper", "lower"):
        states = _session_arch_states(session, arch)
        mesh = resolve_stage_arch_mesh(session, arch=arch, stage_index=0)
        hashes = _source_hashes(artifact_rows, arch)
        if not states and mesh is None and not hashes["source_sha256"]:
            continue
        tooth_counts[arch] = len(states) if states else int((mesh or {}).get("tooth_count") or 0)
        setup_id = binding["plan_version_id"] or binding["plan_id"] or f"session-setup-{arch}"
        staging_id = binding["staging_id"] or f"session-staging-{arch}"
        review_id = (
            "session-review:"
            f"{arch}:{binding.get('plan_version_id') or binding.get('plan_id') or 'none'}"
        )
        teeth = []
        for state in states:
            instance_id = _instance_id_for_state(state)
            translation = _movement_translation(state)
            transform = {
                "translation": translation,
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "truth_state": "COMPUTED",
                "method": "treatment_session_target",
                "algorithm_version": "1",
                "source_instance_id": instance_id,
                "parent_version": 0,
                "clinical": False,
                "clinically_verified": False,
            }
            teeth.append(
                {
                    "instance_id": instance_id,
                    "source_instance_id": instance_id,
                    "tooth_ref": getattr(state, "tooth_ref", None),
                    "arch": arch,
                    "fdi": None,
                    "fdi_inferred": False,
                    "excluded_presentation": False,
                    "truth_state": "COMPUTED",
                    "placement": {
                        "translation": {
                            "state": "COMPUTED",
                            "truth_state": "COMPUTED",
                            "value": translation,
                            "clinical": False,
                        },
                        "rotation": {
                            "state": "COMPUTED",
                            "truth_state": "COMPUTED",
                            "value": [1.0, 0.0, 0.0, 0.0],
                            "clinical": False,
                        },
                        "current_transform": transform,
                        "truth_state": "COMPUTED",
                        "parent_version": 0,
                    },
                }
            )
        created = _now()
        setups[arch] = {
            "contract_version": "session-projection-1",
            "case_id": getattr(getattr(session, "proposal", None), "case_id", None),
            "active_setup_id": setup_id,
            "setups": [
                {
                    "setup_id": setup_id,
                    "parent_setup_id": None,
                    "parent_version": None,
                    "version": 1,
                    "status": "DRAFT",
                    "label": f"Session {arch}",
                    "created_at": created,
                    "updated_at": created,
                    "author_role": "system",
                    "source": {
                        "segmentation_review_id": review_id,
                        "model_snapshot_hash": str(binding.get("plan_version_id") or ""),
                        "source_sha256": hashes.get("source_sha256") or "",
                        "prepared_sha256": hashes.get("prepared_sha256") or "",
                        "tooth_intelligence_version": "session-projection-1",
                        "tooth_intelligence_parent_version": 0,
                        "tooth_intelligence_parent_snapshot_hash": str(
                            binding.get("plan_version_id") or ""
                        ),
                        "plan_id": binding.get("plan_id"),
                        "plan_version_id": binding.get("plan_version_id"),
                    },
                    "truth_state": "COMPUTED",
                    "provenance": {
                        "method": "projected_from_treatment_session",
                        "algorithm_version": "1",
                        "author_role": "system",
                        "timestamp": created,
                        "plan_id": binding.get("plan_id"),
                        "plan_version_id": binding.get("plan_version_id"),
                    },
                    "validation_state": "REQUIRES_REVIEW",
                    "clinically_verified": False,
                    "fdi_required": False,
                    "fdi_inferred": False,
                    "teeth": teeth,
                    "edits": [],
                    "history": [],
                    "last_operation": "session_projection",
                    "last_affected_instances": [],
                    "projected_from_treatment_session": True,
                }
            ],
            "ranked": False,
            "clinically_verified": False,
            "projected_from_treatment_session": True,
            "session_binding": binding,
        }
        stagings[arch] = {
            "contract_version": "session-projection-1",
            "active_staging_id": staging_id,
            "stagings": [
                {
                    "staging_id": staging_id,
                    "version": 1,
                    "stage_count": len(stage_rows),
                    "derived_stage_count": len(stage_rows),
                    "stages": stage_rows,
                    "stages_stale": False,
                    "source_setup_id": setup_id,
                    "source_setup_version": 1,
                    "provenance": {
                        "method": "projected_from_treatment_session",
                        "plan_id": binding.get("plan_id"),
                        "plan_version_id": binding.get("plan_version_id"),
                        "staging_id": staging_id,
                    },
                    "clinically_verified": False,
                    "clinically_approved": False,
                    "ranked": False,
                    "projected_from_treatment_session": True,
                }
            ],
            "projected_from_treatment_session": True,
            "session_binding": binding,
        }
    binding_payload = {
        **binding,
        "tooth_counts": tooth_counts,
        "total_teeth": sum(tooth_counts.values()),
        "stage_count": len(stage_rows),
    }
    return setups, stagings, binding_payload


def build_case_planning_context(
    *,
    case_id: str,
    artifacts: list[dict[str, Any]] | None,
    setups: dict[str, Any] | None,
    stagings: dict[str, Any] | None,
    occlusion: dict[str, Any] | None = None,
    validation: dict[str, Any] | None = None,
    session: Any | None = None,
) -> dict[str, Any]:
    """Case planning context for validation/manufacturing, preferring Case docs then session."""
    artifact_rows = project_artifacts_with_session_reviews(artifacts, session)
    context: dict[str, Any] = {
        "case_id": case_id,
        "artifacts": artifact_rows,
        "setups": setups or {},
        "stagings": stagings or {},
        "occlusion": occlusion,
        "validation": validation,
    }
    if session is None:
        return context
    session_setups, session_stagings, binding = project_session_setups_and_stagings(
        session, artifacts=artifact_rows
    )
    if not context["setups"]:
        context["setups"] = session_setups
    if not context["stagings"]:
        context["stagings"] = session_stagings
    context["treatment_session"] = session
    context["session_binding"] = binding
    return context


def ensure_case_bound_to_session(case: Any, session: Any | None) -> dict[str, Any]:
    """Materialize thin session projections onto Case when V1 docs are absent.

    Projections are derived views (`projected_from_treatment_session=True`), not a
    competing clinical store. Existing Case documents are left untouched.
    """
    binding: dict[str, Any] = {}
    if session is None:
        return binding
    artifacts = list(getattr(case, "intake_artifacts", None) or [])
    projected_artifacts = project_artifacts_with_session_reviews(artifacts, session)

    def _has_instances(rows: list[dict[str, Any]]) -> int:
        count = 0
        for item in rows:
            review = ((item.get("segmentation") or {}) if isinstance(item, dict) else {}).get(
                "review"
            )
            if isinstance(review, dict) and review.get("instances"):
                count += 1
        return count

    # Persist review projections only when the Case lacked review instances.
    if _has_instances(projected_artifacts) > _has_instances(
        [item for item in artifacts if isinstance(item, dict)]
    ):
        case.intake_artifacts = projected_artifacts
    setups = getattr(case, "treatment_setups", None) or {}
    stagings = getattr(case, "staging_documents", None) or {}
    session_setups, session_stagings, binding = project_session_setups_and_stagings(
        session, artifacts=projected_artifacts
    )
    if not setups:
        case.treatment_setups = session_setups
    if not stagings:
        case.staging_documents = session_stagings
    return binding


def resolve_session_tooth_key(session: Any, *, arch: str, instance_id: str) -> str | int:
    """Map a V1 instance_id to a TreatmentSession tooth_ref / tooth_number."""
    wanted = str(instance_id)
    # Also search all arches — engineering fixtures may omit arch on states.
    candidates = list(_session_arch_states(session, arch))
    proposal = getattr(session, "proposal", None)
    setup = getattr(proposal, "setup", None)
    for state in list(getattr(setup, "target_states", ()) or ()):
        if state not in candidates:
            candidates.append(state)
    for state in candidates:
        if _instance_id_for_state(state) == wanted:
            ref = getattr(state, "tooth_ref", None)
            if ref:
                return str(ref)
            number = getattr(state, "tooth_number", None)
            if number is not None:
                return number
            source = getattr(state, "source_instance_id", None)
            if source is not None:
                return source
            return wanted
        ref = str(getattr(state, "tooth_ref", None) or "")
        if ref == wanted or ref.endswith(f":instance:{wanted}"):
            return ref
        if str(getattr(state, "source_instance_id", None)) == wanted:
            number = getattr(state, "tooth_number", None)
            if number is not None:
                return number
            if ref:
                return ref
    # Fall back to arch-qualified session ref used by the dual-arch path.
    return f"{arch}:instance:{wanted}"


def sync_session_edit_from_refinement(
    session_store: Any,
    case_id: str,
    *,
    arch: str,
    instance_id: str,
    translation: list[float] | None,
    reason: str = "doctor_edit",
) -> Any:
    """Apply a refinement transform onto the authoritative TreatmentSession."""
    session = session_store.get(case_id)
    tooth_key = resolve_session_tooth_key(session, arch=arch, instance_id=str(instance_id))
    tx, ty, tz = 0.0, 0.0, 0.0
    if isinstance(translation, list) and len(translation) >= 3:
        tx, ty, tz = float(translation[0]), float(translation[1]), float(translation[2])
    return session_store.apply_edit(
        case_id,
        tooth_key,
        {
            "translation_x": tx,
            "translation_y": ty,
            "translation_z": tz,
        },
        reason=reason,
        restage=False,
    )


def reproject_setup_version_after_session_edit(
    case: Any,
    session: Any,
    *,
    arch: str,
    instance_id: str,
    comment: str,
    actor_role: str,
) -> tuple[int | None, int | None, str | None]:
    """Bump the projected Case setup version after an authoritative session edit."""
    setups = getattr(case, "treatment_setups", None) or {}
    document = setups.get(arch) if isinstance(setups, dict) else None
    if not isinstance(document, dict):
        ensure_case_bound_to_session(case, session)
        setups = getattr(case, "treatment_setups", None) or {}
        document = setups.get(arch) if isinstance(setups, dict) else None
    if not isinstance(document, dict):
        return None, None, None
    active_id = document.get("active_setup_id")
    setup = next(
        (item for item in document.get("setups") or [] if item.get("setup_id") == active_id),
        None,
    )
    if not isinstance(setup, dict):
        return None, None, None
    parent_version = int(setup.get("version") or 1)
    # Refresh teeth from the live session while preserving the setup_id lineage.
    fresh_setups, _, binding = project_session_setups_and_stagings(
        session, artifacts=list(getattr(case, "intake_artifacts", None) or [])
    )
    fresh = ((fresh_setups.get(arch) or {}).get("setups") or [None])[0]
    if not isinstance(fresh, dict):
        return parent_version, None, active_id
    setup.setdefault("history", []).append(
        {
            "version": parent_version,
            "parent_version": None if parent_version == 1 else parent_version - 1,
            "actor_role": actor_role,
            "operation": "correct_setup_transform",
            "timestamp": _now(),
            "affected_instances": [str(instance_id)],
            "comment": comment,
            "plan_version_id": binding.get("plan_version_id"),
            "clinically_verified": False,
        }
    )
    setup["teeth"] = copy.deepcopy(fresh.get("teeth") or [])
    setup["version"] = parent_version + 1
    setup["parent_version"] = parent_version
    setup["status"] = "DOCTOR_REFINED"
    setup["truth_state"] = "PROPOSED"
    setup["updated_at"] = _now()
    setup["author_role"] = actor_role
    setup["last_operation"] = "correct_setup_transform"
    setup["last_affected_instances"] = [str(instance_id)]
    setup["last_comment"] = comment
    setup["clinically_verified"] = False
    setup["source"] = copy.deepcopy(fresh.get("source") or setup.get("source") or {})
    setup["source"]["plan_version_id"] = binding.get("plan_version_id")
    setup["projected_from_treatment_session"] = True
    # Mark staging projection stale relative to the new setup version.
    stagings = getattr(case, "staging_documents", None) or {}
    staging_doc = stagings.get(arch) if isinstance(stagings, dict) else None
    if isinstance(staging_doc, dict):
        for row in staging_doc.get("stagings") or []:
            if isinstance(row, dict):
                row["stages_stale"] = True
                row["source_setup_version"] = parent_version
    return parent_version, int(setup["version"]), str(active_id)
