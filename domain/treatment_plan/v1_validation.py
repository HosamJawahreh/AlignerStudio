"""Deterministic technical validation across the current case plan.

Findings are computed from stored records. A missing input stays unavailable.
An invalid record stays invalid. Neither state is a clinical approval.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from domain.tooth.v1_tooth_intelligence import validate_anatomy_report
from domain.treatment_plan.v1_appliances import validate_appliances
from domain.treatment_plan.v1_occlusion import validate_occlusion
from domain.treatment_plan.v1_setup_foundation import (
    SetupFoundationError,
    _actor,
    validate_setup,
)
from domain.treatment_plan.v1_staging import validate_staging

CONTRACT_VERSION = "v1-validation-1"
VALIDATOR_ID = "v1_case_validation"
VALIDATOR_VERSION = "1"
_ARCHES = ("upper", "lower")
_DOMAINS = (
    "source",
    "segmentation",
    "anatomy",
    "setup",
    "movement",
    "staging",
    "ipr",
    "attachment",
    "occlusion",
    "manufacturing",
)
_REVIEW_STATES = frozenset({"acknowledged", "resolved", "reopened", "comment"})
_IPR_CODES = frozenset(
    {
        "duplicate_ipr",
        "invalid_ipr_stage",
        "invalid_ipr_reference",
        "invalid_ipr_value",
        "conflicting_ipr",
        "fabricated_clinical_limit",
    }
)
_ATTACHMENT_CODES = frozenset(
    {
        "invalid_attachment_reference",
        "missing_crown_geometry",
        "baked_attachment_geometry",
        "manufacturing_geometry",
        "invalid_transform",
    }
)


class ValidationError(SetupFoundationError):
    """A validation action cannot be applied."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _digest(*parts: Any) -> str:
    return hashlib.sha256(_canonical(list(parts)).encode("utf-8")).hexdigest()[:16]


def empty_validation_document(case_id: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "active_report_id": None,
        "freshness": "unavailable",
        "stale_reason": None,
        "reports": [],
        "acknowledgements": [],
        "clinically_approved": False,
        "clinically_safe": None,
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


def _arch_name(artifact: dict[str, Any]) -> str | None:
    recorded = artifact.get("arch")
    if isinstance(recorded, dict):
        return recorded.get("arch")
    if isinstance(recorded, str):
        return recorded
    return None


def _review(artifact: dict[str, Any]) -> dict[str, Any]:
    session = artifact.get("segmentation")
    session = session if isinstance(session, dict) else {}
    review = session.get("review")
    return review if isinstance(review, dict) else {}


def _anatomy(artifact: dict[str, Any]) -> dict[str, Any] | None:
    anatomy = _review(artifact).get("anatomy")
    return anatomy if isinstance(anatomy, dict) else None


def _binding(context: dict[str, Any]) -> dict[str, Any]:
    artifacts = []
    for artifact in context.get("artifacts") or []:
        if not isinstance(artifact, dict):
            continue
        review = _review(artifact)
        anatomy = _anatomy(artifact)
        artifacts.append(
            {
                "arch": _arch_name(artifact),
                "sha256": artifact.get("sha256"),
                "prepared_sha256": artifact.get("prepared_sha256"),
                "review_id": review.get("review_id"),
                "anatomy_hash": None if anatomy is None else anatomy.get("source_sha256"),
            }
        )
    setups = context.get("setups") if isinstance(context.get("setups"), dict) else {}
    stagings = context.get("stagings") if isinstance(context.get("stagings"), dict) else {}
    setup_versions = {}
    staging_versions = {}
    for arch in _ARCHES:
        setup = _active_row(setups.get(arch), "active_setup_id", "setups", "setup_id")
        staging = _active_row(
            stagings.get(arch), "active_staging_id", "stagings", "staging_id"
        )
        setup_versions[arch] = None if setup is None else {
            "id": setup.get("setup_id"),
            "version": setup.get("version"),
        }
        staging_versions[arch] = None if staging is None else {
            "id": staging.get("staging_id"),
            "version": staging.get("version"),
        }
    occlusion = context.get("occlusion") if isinstance(context.get("occlusion"), dict) else {}
    evaluation = occlusion.get("evaluation")
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    session_binding = (
        context.get("session_binding")
        if isinstance(context.get("session_binding"), dict)
        else None
    )
    return {
        "artifacts": artifacts,
        "setup_versions": setup_versions,
        "staging_versions": staging_versions,
        "occlusion_result_id": occlusion.get("active_result_id"),
        "occlusion_freshness": occlusion.get("freshness"),
        "occlusion_evaluation": {
            "setup_versions": evaluation.get("setup_versions"),
            "staging_versions": evaluation.get("staging_versions"),
        },
        "session_binding": session_binding,
    }


def _finding(
    *,
    domain: str,
    rule_id: str,
    state: str,
    severity: str,
    title: str,
    blocking: bool,
    affected: dict[str, Any],
    remediation: str,
    timestamp: str,
) -> dict[str, Any]:
    return {
        "finding_id": _digest(domain, rule_id, state, affected),
        "domain": domain,
        "severity": severity,
        "state": state,
        "title": title,
        "rule_id": rule_id,
        "rule_version": VALIDATOR_VERSION,
        "affected": affected,
        "source": VALIDATOR_ID,
        "provenance": {
            "method": VALIDATOR_ID,
            "method_version": VALIDATOR_VERSION,
            "rule_id": rule_id,
        },
        "remediation": remediation,
        "timestamp": timestamp,
        "blocking": blocking,
        "clinical_diagnosis": False,
        "clinical_limit": False,
    }


def _codes(validator, *args, **kwargs) -> list[str]:
    try:
        return list(validator(*args, **kwargs))
    except (SetupFoundationError, KeyError, TypeError, ValueError):
        return ["invalid_record"]


def _add(findings: list[dict[str, Any]], item: dict[str, Any]) -> None:
    if any(existing["finding_id"] == item["finding_id"] for existing in findings):
        return
    findings.append(item)


def _affected(arch: str | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"arch": arch}
    payload.update(extra)
    return payload


def _source_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    artifacts = [item for item in context.get("artifacts") or [] if isinstance(item, dict)]
    if not artifacts:
        _add(
            findings,
            _finding(
                domain="source",
                rule_id="source.missing",
                state="not_available",
                severity="info",
                title="No source scan is stored.",
                blocking=True,
                affected=_affected(),
                remediation="Upload a source scan before treating validation as current.",
                timestamp=timestamp,
            ),
        )
        return findings
    for artifact in artifacts:
        arch = _arch_name(artifact)
        if not artifact.get("sha256"):
            _add(
                findings,
                _finding(
                    domain="source",
                    rule_id="source.missing",
                    state="not_available",
                    severity="info",
                    title="A source hash is missing.",
                    blocking=True,
                    affected=_affected(arch),
                    remediation="Keep the original source hash with the intake artifact.",
                    timestamp=timestamp,
                ),
            )
        session = artifact.get("segmentation")
        session = session if isinstance(session, dict) else {}
        run_sha = session.get("source_sha256")
        if artifact.get("sha256") and run_sha and artifact.get("sha256") != run_sha:
            _add(
                findings,
                _finding(
                    domain="source",
                    rule_id="source.hash_mismatch",
                    state="invalid",
                    severity="error",
                    title="The source hash does not match segmentation.",
                    blocking=True,
                    affected=_affected(arch, sha256=artifact.get("sha256")),
                    remediation="Do not repair the hash. Rebind segmentation to this source.",
                    timestamp=timestamp,
                ),
            )
        readiness = artifact.get("readiness")
        prepared = artifact.get("prepared_sha256") or session.get("prepared_sha256")
        if readiness == "BLOCKED_INVALID_INPUT" or (
            session.get("prepared_valid") is False
        ):
            _add(
                findings,
                _finding(
                    domain="source",
                    rule_id="source.invalid_prepared",
                    state="invalid",
                    severity="error",
                    title="The prepared artifact is invalid.",
                    blocking=True,
                    affected=_affected(arch, prepared_sha256=prepared),
                    remediation="Replace the prepared artifact. Validation will not rewrite it.",
                    timestamp=timestamp,
                ),
            )
    return findings


def _segmentation_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    artifacts = [item for item in context.get("artifacts") or [] if isinstance(item, dict)]
    if not artifacts:
        return findings
    for artifact in artifacts:
        arch = _arch_name(artifact)
        review = _review(artifact)
        if not review:
            _add(
                findings,
                _finding(
                    domain="segmentation",
                    rule_id="segmentation.missing",
                    state="not_available",
                    severity="info",
                    title="Reviewed segmentation is not stored.",
                    blocking=False,
                    affected=_affected(arch),
                    remediation="Review segmentation before setup validation can bind to it.",
                    timestamp=timestamp,
                ),
            )
            continue
        if review.get("stale") is True:
            _add(
                findings,
                _finding(
                    domain="segmentation",
                    rule_id="segmentation.stale",
                    state="stale",
                    severity="warning",
                    title="Reviewed segmentation is stale.",
                    blocking=True,
                    affected=_affected(arch, review_id=review.get("review_id")),
                    remediation="Re-review segmentation. The stale review is not rewritten.",
                    timestamp=timestamp,
                ),
            )
        instances = review.get("instances")
        if not isinstance(instances, list) or review.get("state") == "INVALID":
            _add(
                findings,
                _finding(
                    domain="segmentation",
                    rule_id="segmentation.invalid",
                    state="invalid",
                    severity="error",
                    title="Reviewed segmentation is invalid.",
                    blocking=True,
                    affected=_affected(arch, review_id=review.get("review_id")),
                    remediation="Correct the review record. Invalid instances are not repaired.",
                    timestamp=timestamp,
                ),
            )
        elif instances:
            roles = [
                ((item.get("geometry_ref") or {}).get("role"))
                for item in instances
                if isinstance(item, dict)
            ]
            if roles and all(role == "PRESENTATION_ONLY" for role in roles):
                _add(
                    findings,
                    _finding(
                        domain="segmentation",
                        rule_id="segmentation.presentation_only",
                        state="not_available",
                        severity="info",
                        title="Only presentation geometry is stored.",
                        blocking=False,
                        affected=_affected(arch),
                        remediation="Presentation surfaces are excluded from validation truth.",
                        timestamp=timestamp,
                    ),
                )
            elif not any(
                (item.get("geometry_ref") or {}).get("face_indices")
                for item in instances
                if isinstance(item, dict)
                and (item.get("geometry_ref") or {}).get("role") != "PRESENTATION_ONLY"
            ):
                _add(
                    findings,
                    _finding(
                        domain="segmentation",
                        rule_id="segmentation.face_map_unavailable",
                        state="not_available",
                        severity="info",
                        title="A crown face map is not available.",
                        blocking=False,
                        affected=_affected(arch),
                        remediation="Face-map checks stay unavailable until crown faces exist.",
                        timestamp=timestamp,
                    ),
                )
            if any(
                isinstance(item, dict)
                and item.get("fdi") is None
                and not item.get("identity_label")
                for item in instances
            ):
                _add(
                    findings,
                    _finding(
                        domain="segmentation",
                        rule_id="identity.unavailable",
                        state="not_available",
                        severity="info",
                        title="Tooth identity is not available.",
                        blocking=False,
                        affected=_affected(arch),
                        remediation="Identity stays unavailable until a doctor records it.",
                        timestamp=timestamp,
                    ),
                )
    return findings


def _anatomy_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for artifact in context.get("artifacts") or []:
        if not isinstance(artifact, dict) or not _review(artifact):
            continue
        arch = _arch_name(artifact)
        anatomy = _anatomy(artifact)
        if anatomy is None:
            _add(
                findings,
                _finding(
                    domain="anatomy",
                    rule_id="anatomy.missing",
                    state="not_available",
                    severity="info",
                    title="Anatomy is not stored for this arch.",
                    blocking=False,
                    affected=_affected(arch),
                    remediation="Build anatomy from the reviewed segmentation first.",
                    timestamp=timestamp,
                ),
            )
            continue
        for code in _codes(validate_anatomy_report, anatomy, artifact=artifact):
            state = "stale" if code == "stale_parent" else "invalid"
            severity = "warning" if state == "stale" else "error"
            _add(
                findings,
                _finding(
                    domain="anatomy",
                    rule_id=f"anatomy.{code}",
                    state=state,
                    severity=severity,
                    title=f"Anatomy check {code.replace('_', ' ')}.",
                    blocking=True,
                    affected=_affected(arch, code=code),
                    remediation="The anatomy record was not changed by this check.",
                    timestamp=timestamp,
                ),
            )
        if anatomy.get("source_sha256") and artifact.get("sha256"):
            if anatomy.get("source_sha256") != artifact.get("sha256"):
                _add(
                    findings,
                    _finding(
                        domain="anatomy",
                        rule_id="anatomy.parent_mismatch",
                        state="invalid",
                        severity="error",
                        title="Anatomy does not match its segmentation parent.",
                        blocking=True,
                        affected=_affected(arch),
                        remediation="Recompute anatomy from the current review.",
                        timestamp=timestamp,
                    ),
                )
        for tooth in anatomy.get("teeth") or []:
            if not isinstance(tooth, dict):
                continue
            root = tooth.get("root_axis") or {}
            if root.get("state", "NOT_AVAILABLE") == "NOT_AVAILABLE":
                _add(
                    findings,
                    _finding(
                        domain="anatomy",
                        rule_id="movement.root_unavailable",
                        state="not_available",
                        severity="info",
                        title="Root constraints are not available.",
                        blocking=False,
                        affected=_affected(arch, instance_id=tooth.get("instance_id")),
                        remediation="Root constraints stay unavailable without reviewed roots.",
                        timestamp=timestamp,
                    ),
                )
                break
    return findings


def _setup_documents(
    context: dict[str, Any],
) -> list[tuple[str, dict[str, Any], dict[str, Any] | None]]:
    setups = context.get("setups") if isinstance(context.get("setups"), dict) else {}
    artifacts = {
        _arch_name(item): item
        for item in context.get("artifacts") or []
        if isinstance(item, dict) and _arch_name(item)
    }
    rows = []
    for arch, document in setups.items():
        if not isinstance(document, dict):
            continue
        rows.append((str(arch), document, artifacts.get(str(arch))))
    return rows


def _setup_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    rows = _setup_documents(context)
    if not rows:
        _add(
            findings,
            _finding(
                domain="setup",
                rule_id="setup.missing",
                state="not_available",
                severity="info",
                title="No treatment setup is stored.",
                blocking=False,
                affected=_affected(),
                remediation="Create a setup before setup validation can run.",
                timestamp=timestamp,
            ),
        )
        return findings
    for arch, document, artifact in rows:
        setup = _active_row(document, "active_setup_id", "setups", "setup_id")
        if setup is None:
            continue
        for code in _codes(validate_setup, setup, artifact=artifact, document=document):
            if code in {"stale_source"}:
                state, severity, rule = "stale", "warning", "setup.stale"
            elif code in {"invalid_transform"}:
                state, severity, rule = "invalid", "error", "movement.invalid_transform"
            elif code in {"missing_parent", "branch_integrity"}:
                state, severity, rule = "invalid", "error", "setup.branch"
            else:
                state, severity, rule = "invalid", "error", "setup.invalid"
            domain = "movement" if rule.startswith("movement.") else "setup"
            _add(
                findings,
                _finding(
                    domain=domain,
                    rule_id=rule,
                    state=state,
                    severity=severity,
                    title=f"Setup check {code.replace('_', ' ')}.",
                    blocking=True,
                    affected=_affected(arch, setup_id=setup.get("setup_id"), code=code),
                    remediation="The setup record was not changed by this check.",
                    timestamp=timestamp,
                ),
            )
        anatomy = None if artifact is None else _anatomy(artifact)
        source = setup.get("source") if isinstance(setup.get("source"), dict) else {}
        if anatomy and source.get("source_sha256") and anatomy.get("source_sha256"):
            if source.get("source_sha256") != anatomy.get("source_sha256"):
                _add(
                    findings,
                    _finding(
                        domain="setup",
                        rule_id="setup.parent_mismatch",
                        state="invalid",
                        severity="error",
                        title="Setup does not match its anatomy parent.",
                        blocking=True,
                        affected=_affected(arch, setup_id=setup.get("setup_id")),
                        remediation="Rebuild the setup from the current anatomy.",
                        timestamp=timestamp,
                    ),
                )
    return findings


def _movement_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for arch, document, _artifact in _setup_documents(context):
        setup = _active_row(document, "active_setup_id", "setups", "setup_id")
        if setup is None:
            continue
        constraints = setup.get("constraints") if isinstance(setup.get("constraints"), dict) else {}
        limits = constraints.get("translation_limits") or {}
        unavailable = limits.get("availability", "NOT_AVAILABLE") == "NOT_AVAILABLE"
        if not isinstance(limits, dict) or unavailable:
            _add(
                findings,
                _finding(
                    domain="movement",
                    rule_id="movement.limits_unavailable",
                    state="not_available",
                    severity="info",
                    title="Clinical movement limits are not available.",
                    blocking=False,
                    affected=_affected(arch, setup_id=setup.get("setup_id")),
                    remediation="A missing numeric limit is not a violation and is not invented.",
                    timestamp=timestamp,
                ),
            )
    return findings


def _staging_rows(
    context: dict[str, Any],
) -> list[tuple[str, dict[str, Any], dict[str, Any] | None]]:
    stagings = context.get("stagings") if isinstance(context.get("stagings"), dict) else {}
    setups = context.get("setups") if isinstance(context.get("setups"), dict) else {}
    rows = []
    for arch, document in stagings.items():
        if isinstance(document, dict):
            setup_document = setups.get(arch)
            setup_document = setup_document if isinstance(setup_document, dict) else None
            rows.append((str(arch), document, setup_document))
    return rows


def _staging_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    rows = _staging_rows(context)
    if not rows:
        _add(
            findings,
            _finding(
                domain="staging",
                rule_id="staging.missing",
                state="not_available",
                severity="info",
                title="No staging plan is stored.",
                blocking=False,
                affected=_affected(),
                remediation="Generate staging before stage validation can run.",
                timestamp=timestamp,
            ),
        )
        return findings
    for arch, document, setup_document in rows:
        staging = _active_row(document, "active_staging_id", "stagings", "staging_id")
        if staging is None:
            continue
        setup = None if setup_document is None else _active_row(
            setup_document, "active_setup_id", "setups", "setup_id"
        )
        if setup is not None and staging.get("source_setup_version") != setup.get("version"):
            _add(
                findings,
                _finding(
                    domain="staging",
                    rule_id="staging.stale",
                    state="stale",
                    severity="warning",
                    title="Staging does not match the current setup version.",
                    blocking=True,
                    affected=_affected(arch, staging_id=staging.get("staging_id")),
                    remediation="Regenerate staging. The stored stages are not rewritten here.",
                    timestamp=timestamp,
                ),
            )
        for code in _codes(validate_staging, staging, setup_document=setup_document):
            if code in {"stale_setup", "stale_derived_stages"}:
                state, severity, rule = "stale", "warning", "staging.stale"
            elif code == "invalid_transform":
                state, severity, rule = "invalid", "error", "movement.invalid_transform"
            else:
                state, severity, rule = "invalid", "error", "staging.invalid"
            domain = "movement" if rule.startswith("movement.") else "staging"
            _add(
                findings,
                _finding(
                    domain=domain,
                    rule_id=rule,
                    state=state,
                    severity=severity,
                    title=f"Staging check {code.replace('_', ' ')}.",
                    blocking=True,
                    affected=_affected(
                        arch,
                        staging_id=staging.get("staging_id"),
                        code=code,
                    ),
                    remediation="The staging record was not changed by this check.",
                    timestamp=timestamp,
                ),
            )
    return findings


def _appliance_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    saw_ipr = False
    saw_attachment = False
    for arch, document, _setup in _staging_rows(context):
        staging = _active_row(document, "active_staging_id", "stagings", "staging_id")
        if staging is None:
            continue
        if staging.get("ipr_records"):
            saw_ipr = True
        if staging.get("attachment_records") or staging.get("auxiliary_records"):
            saw_attachment = True
        for code in _codes(validate_appliances, staging):
            mapped: list[tuple[str, str, str, str, bool]] = []
            if code == "stale_staging":
                if staging.get("ipr_records"):
                    mapped.append(("ipr", "ipr.stale", "stale", "warning", True))
                if staging.get("attachment_records") or staging.get("auxiliary_records"):
                    mapped.append(("attachment", "attachment.stale", "stale", "warning", True))
            elif code in _IPR_CODES:
                mapped.append(("ipr", "ipr.invalid", "invalid", "error", True))
            elif code == "missing_crown_geometry":
                mapped.append(
                    (
                        "attachment",
                        "attachment.geometry_unavailable",
                        "not_available",
                        "info",
                        False,
                    )
                )
            elif code in _ATTACHMENT_CODES or code == "invalid_record":
                mapped.append(
                    ("attachment", "attachment.invalid_geometry", "invalid", "error", True)
                )
            elif code == "provenance_incomplete":
                domain = "ipr" if staging.get("ipr_records") else "attachment"
                rule = "ipr.invalid" if domain == "ipr" else "attachment.invalid_geometry"
                mapped.append((domain, rule, "invalid", "error", True))
            for domain, rule, state, severity, blocking in mapped:
                _add(
                    findings,
                    _finding(
                        domain=domain,
                        rule_id=rule,
                        state=state,
                        severity=severity,
                        title=f"Appliance check {code.replace('_', ' ')}.",
                        blocking=blocking,
                        affected=_affected(
                            arch,
                            staging_id=staging.get("staging_id"),
                            code=code,
                        ),
                        remediation="Authored appliance values were not overwritten.",
                        timestamp=timestamp,
                    ),
                )
    if not saw_ipr:
        _add(
            findings,
            _finding(
                domain="ipr",
                rule_id="ipr.missing",
                state="not_available",
                severity="info",
                title="No IPR records are stored.",
                blocking=False,
                affected=_affected(),
                remediation="Missing IPR is not an invalid IPR amount.",
                timestamp=timestamp,
            ),
        )
    if not saw_attachment:
        _add(
            findings,
            _finding(
                domain="attachment",
                rule_id="attachment.missing",
                state="not_available",
                severity="info",
                title="No attachment records are stored.",
                blocking=False,
                affected=_affected(),
                remediation="Missing attachments are not invalid attachment geometry.",
                timestamp=timestamp,
            ),
        )
    return findings


def _occlusion_context(context: dict[str, Any]) -> dict[str, Any]:
    artifacts = [item for item in context.get("artifacts") or [] if isinstance(item, dict)]
    upper = next((item for item in artifacts if _arch_name(item) == "upper"), None)
    lower = next((item for item in artifacts if _arch_name(item) == "lower"), None)
    return {"upper": upper, "lower": lower}


def _occlusion_findings(context: dict[str, Any], timestamp: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    occlusion = context.get("occlusion") if isinstance(context.get("occlusion"), dict) else None
    if occlusion is None:
        _add(
            findings,
            _finding(
                domain="occlusion",
                rule_id="occlusion.bite_unavailable",
                state="not_available",
                severity="info",
                title="Bite data is not available.",
                blocking=False,
                affected=_affected(),
                remediation="A missing bite is not an occlusal pass and is not invented.",
                timestamp=timestamp,
            ),
        )
        return findings
    if occlusion.get("stale") is True or occlusion.get("freshness") == "stale":
        _add(
            findings,
            _finding(
                domain="occlusion",
                rule_id="occlusion.stale",
                state="stale",
                severity="warning",
                title="Occlusion results are stale.",
                blocking=True,
                affected=_affected(result_id=occlusion.get("active_result_id")),
                remediation="Re-evaluate occlusion. The stored result is not reused as current.",
                timestamp=timestamp,
            ),
        )
    codes = _codes(validate_occlusion, occlusion, _occlusion_context(context))
    for code in codes:
        if code in {"missing_arch", "missing_bite_registration"}:
            rule = "occlusion.bite_unavailable"
            state, severity, blocking = "not_available", "info", False
        elif code in {"stale_occlusion_results", "stale_setup_staging"}:
            rule, state, severity, blocking = "occlusion.stale", "stale", "warning", True
        elif code in {"invalid_registration_transform", "source_hash_mismatch", "invalid_geometry"}:
            rule = "occlusion.invalid_registration"
            state, severity, blocking = "invalid", "error", True
        else:
            rule = "occlusion.requires_review"
            state, severity, blocking = "requires_review", "warning", False
        _add(
            findings,
            _finding(
                domain="occlusion",
                rule_id=rule,
                state=state,
                severity=severity,
                title=f"Occlusion check {code.replace('_', ' ')}.",
                blocking=blocking,
                affected=_affected(code=code),
                remediation="Occlusion records were not repaired by validation.",
                timestamp=timestamp,
            ),
        )
    return findings


def _manufacturing_findings(
    findings: list[dict[str, Any]],
    context: dict[str, Any],
    timestamp: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    extra: list[dict[str, Any]] = []
    prepared = any(
        isinstance(item, dict) and (item.get("prepared_sha256") or item.get("sha256"))
        for item in context.get("artifacts") or []
    )
    if not prepared:
        _add(
            extra,
            _finding(
                domain="manufacturing",
                rule_id="manufacturing.missing_prerequisite",
                state="not_available",
                severity="info",
                title="Prepared geometry required for manufacturing is missing.",
                blocking=True,
                affected=_affected(prerequisite="prepared_geometry"),
                remediation="Manufacturing readiness stays unavailable without prepared geometry.",
                timestamp=timestamp,
            ),
        )
    _add(
        extra,
        _finding(
            domain="manufacturing",
            rule_id="manufacturing.data_unavailable",
            state="not_available",
            severity="info",
            title="Trim and shell data are not available.",
            blocking=False,
            affected=_affected(prerequisite="trim_shell"),
            remediation="This check does not generate a shell or a trimline.",
            timestamp=timestamp,
        ),
    )
    blockers = [
        item
        for item in [*findings, *extra]
        if item["blocking"] and item["state"] in {"invalid", "error", "stale", "not_available"}
        and item["rule_id"] != "manufacturing.data_unavailable"
    ]
    if blockers:
        state = "BLOCKED"
    elif not prepared:
        state = "NOT_AVAILABLE"
    else:
        state = "PREREQUISITES_RECORDED"
    report = {
        "state": state,
        "manufacturable": False,
        "certification": "NOT_AVAILABLE",
        "clinical_approval": False,
        "reason": (
            "Prerequisite checks are recorded. They do not make the case manufacturable."
        ),
    }
    return extra, report


def _technical_state(findings: list[dict[str, Any]]) -> str:
    states = {item["state"] for item in findings}
    if states & {"invalid", "error"}:
        return "INVALID"
    if "stale" in states:
        return "STALE"
    if states & {"requires_review", "not_available"}:
        return "REQUIRES_REVIEW"
    if findings:
        return "COMPUTED"
    return "NOT_AVAILABLE"


def _domain_summary(findings: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for domain in _DOMAINS:
        rows = [item for item in findings if item["domain"] == domain]
        if any(item["state"] in {"invalid", "error"} for item in rows):
            state = "INVALID"
        elif any(item["state"] == "stale" for item in rows):
            state = "STALE"
        elif any(item["state"] in {"not_available", "requires_review"} for item in rows):
            state = "REQUIRES_REVIEW"
        elif rows:
            state = "COMPUTED"
        else:
            state = "NOT_AVAILABLE"
        summary[domain] = {"state": state, "finding_count": len(rows)}
    return summary


def build_validation_report(context: dict[str, Any], *, version: int) -> dict[str, Any]:
    """Run every domain once. The same inputs produce the same finding ids."""
    started = perf_counter()
    timestamp = _now()
    case_id = str(context.get("case_id") or "")
    binding = _binding(context)
    findings: list[dict[str, Any]] = []
    for batch in (
        _source_findings(context, timestamp),
        _segmentation_findings(context, timestamp),
        _anatomy_findings(context, timestamp),
        _setup_findings(context, timestamp),
        _movement_findings(context, timestamp),
        _staging_findings(context, timestamp),
        _appliance_findings(context, timestamp),
        _occlusion_findings(context, timestamp),
    ):
        for item in batch:
            _add(findings, item)
    manufacturing_findings, manufacturing = _manufacturing_findings(findings, context, timestamp)
    for item in manufacturing_findings:
        _add(findings, item)
    findings.sort(key=lambda item: (item["domain"], item["rule_id"], item["finding_id"]))
    semantic = [
        {key: value for key, value in item.items() if key != "timestamp"} for item in findings
    ]
    content_hash = hashlib.sha256(_canonical(semantic).encode("utf-8")).hexdigest()
    report_id = _digest(case_id, version, content_hash)
    elapsed_ms = (perf_counter() - started) * 1000.0
    return {
        "contract_version": CONTRACT_VERSION,
        "case_id": case_id,
        "validation_id": report_id,
        "version": version,
        "evaluated": {
            "setup_versions": binding["setup_versions"],
            "staging_versions": binding["staging_versions"],
            "segmentation_reviews": [
                {"arch": item["arch"], "review_id": item["review_id"]}
                for item in binding["artifacts"]
            ],
            "anatomy_references": [
                {"arch": item["arch"], "source_sha256": item["anatomy_hash"]}
                for item in binding["artifacts"]
            ],
            "appliance_references": binding["staging_versions"],
            "occlusion_reference": {
                "result_id": binding["occlusion_result_id"],
                "freshness": binding["occlusion_freshness"],
            },
        },
        "timestamp": timestamp,
        "validator": {"id": VALIDATOR_ID, "version": VALIDATOR_VERSION},
        "findings": findings,
        "technical_state": _technical_state(findings),
        "truth_state": "COMPUTED",
        "provenance": {
            "method": VALIDATOR_ID,
            "method_version": VALIDATOR_VERSION,
            "author_role": "validator",
            "timestamp": timestamp,
        },
        "domains": _domain_summary(findings),
        "manufacturing": manufacturing,
        "binding": binding,
        "content_hash": content_hash,
        "timings_ms": {"validation": elapsed_ms},
        "clinically_approved": False,
        "clinically_safe": None,
        "clinical_diagnosis": False,
        "export_artifact": {
            "role": "validation_report",
            "contract_version": CONTRACT_VERSION,
            "validation_id": report_id,
            "content_hash": content_hash,
            "embeddable": True,
            "export_implemented": False,
        },
    }


def equivalent_findings(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """True when two runs found the same rules, states, and objects."""

    def project(report: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for item in report.get("findings") or []:
            rows.append(
                {
                    "finding_id": item.get("finding_id"),
                    "domain": item.get("domain"),
                    "rule_id": item.get("rule_id"),
                    "state": item.get("state"),
                    "severity": item.get("severity"),
                    "affected": item.get("affected"),
                }
            )
        return rows

    return project(left) == project(right)


def note_validation_stale(document: dict[str, Any], context: dict[str, Any]) -> None:
    """A parent change retires the current report without editing its findings."""
    if not document.get("reports"):
        return
    current = _binding(context)
    active_id = document.get("active_report_id")
    active = next(
        (item for item in document["reports"] if item.get("validation_id") == active_id),
        document["reports"][-1],
    )
    if active.get("binding") != current:
        document["freshness"] = "stale"
        document["stale_reason"] = (
            "A parent record changed. The stored validation report is not current."
        )


def evaluate_validation(document: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    version = len(document.get("reports") or []) + 1
    report = build_validation_report(context, version=version)
    document["reports"].append(report)
    document["active_report_id"] = report["validation_id"]
    document["freshness"] = "current"
    document["stale_reason"] = None
    document["clinically_approved"] = False
    document["clinically_safe"] = None
    return document


def acknowledge_finding(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    role = _actor(payload.get("actor_role"))
    state = str(payload.get("review_state") or "")
    if state not in _REVIEW_STATES:
        raise ValidationError("Validation review state is not recognized.")
    finding_id = str(payload.get("finding_id") or "")
    active_id = document.get("active_report_id")
    active = next(
        (item for item in document.get("reports") or [] if item.get("validation_id") == active_id),
        None,
    )
    known = any(item.get("finding_id") == finding_id for item in active["findings"])
    if active is None or not known:
        raise ValidationError("That finding is not in the current validation report.")
    before = copy.deepcopy(active["findings"])
    previous = str(payload.get("previous_state") or "unreviewed")
    document["acknowledgements"].append(
        {
            "acknowledgement_id": _digest(finding_id, state, len(document["acknowledgements"])),
            "finding_id": finding_id,
            "validation_id": active_id,
            "parent_validation_version": active.get("version"),
            "previous_state": previous,
            "state": state,
            "comment": str(payload.get("comment") or ""),
            "actor_role": role,
            "timestamp": _now(),
            "provenance": {
                "method": "validation_acknowledgement",
                "method_version": VALIDATOR_VERSION,
                "author_role": role,
            },
            "clinical_verification": False,
            "changes_computed_findings": False,
        }
    )
    if active["findings"] != before:
        raise ValidationError("Acknowledgement changed a computed finding.")
    document["clinically_approved"] = False
    return document


def apply_validation_action(
    document: dict[str, Any] | None,
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    holder = document if isinstance(document, dict) else empty_validation_document(
        str(context.get("case_id") or "")
    )
    action = str(payload.get("action") or "")
    if action == "evaluate":
        return evaluate_validation(holder, context)
    if action == "acknowledge":
        return acknowledge_finding(holder, payload)
    raise ValidationError("Unknown validation action.")
