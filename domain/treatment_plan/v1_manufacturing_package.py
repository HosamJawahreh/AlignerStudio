"""Versioned production package over a stored manufacturing export.

The package manifest references current, explicitly selected artifacts. It does
not rewrite artifacts, exports, or re-verification records. EXPORTABLE means
the manifest can be hashed and exported. It is not clinical approval.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from domain.treatment_plan.v1_manufacturing_prep import (
    ManufacturingPrepError,
    _actor,
    _binding,
)

CONTRACT_VERSION = "v1-manufacturing-package-1"
PACKAGE_KIND = "production_manufacturing_package"
READINESS_STATES = frozenset(
    {
        "BLOCKED",
        "NOT_AVAILABLE",
        "REQUIRES_REVIEW",
        "READY_FOR_MANUFACTURING_REVIEW",
        "EXPORTABLE",
    }
)
_LIMITATIONS = (
    "This package is an integrity record, not a device certificate.",
    "Units, scale, and printer compatibility were not established.",
    "Exportable does not mean manufacturable, printable, or clinically approved.",
)


class ManufacturingPackageError(ManufacturingPrepError):
    """A production package cannot be stored."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_text(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _digest(*parts: object) -> str:
    return _sha256_text(_canonical(parts))[:16]


def note_package_stale(document: dict[str, Any], context: dict[str, Any]) -> None:
    """A parent change retires the active package without editing its manifest."""
    package = _active_package(document, {})
    if package is None:
        return
    reason = _stale_reason(package, document, context)
    document["manufacturable"] = False
    if reason:
        document["package_freshness"] = "stale"
        document["package_stale_reason"] = reason
        return
    document["package_freshness"] = "current"
    document["package_stale_reason"] = None


def apply_package_action(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    if action == "create_package":
        return create_production_package(document, context, payload)
    if action == "inspect_package":
        note_package_stale(document, context)
        return document
    if action == "export_package":
        return export_production_package(document, context, payload)
    if action == "verify_package":
        return verify_production_package(document, context, payload)
    raise ManufacturingPackageError("Unknown production package action.")


def create_production_package(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    before_artifacts = copy.deepcopy(document.get("artifacts"))
    before_exports = copy.deepcopy(document.get("exports"))
    before_verifications = copy.deepcopy(document.get("verifications"))
    before_packages = copy.deepcopy(document.get("packages") or [])
    started = datetime.now(UTC)
    selected = sorted({str(item) for item in payload.get("artifact_ids") or [] if item})
    included, omissions = _select(document, context, selected)
    readiness = _readiness(selected, included, omissions)
    if readiness not in READINESS_STATES:
        raise ManufacturingPackageError("Package readiness state is not recognized.")
    manifest = _manifest(document, context, selected, included, omissions, readiness)
    encoded = _canonical(manifest)
    manifest_hash = _sha256_text(encoded)
    version = len(before_packages) + 1
    record = {
        "package_id": _digest(context.get("case_id"), version, manifest_hash),
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "package_kind": PACKAGE_KIND,
        "readiness": readiness,
        "manifest": manifest,
        "manifest_hash": manifest_hash,
        "package_hash": manifest_hash,
        "selected_artifact_ids": selected,
        "provenance": {
            "method": "v1_manufacturing_package",
            "method_version": "1",
            "author_role": _actor(payload.get("actor_role")),
            "timestamp": _now(),
        },
        "units": "NOT_AVAILABLE",
        "scale": "NOT_AVAILABLE",
        "printer_compatibility": "NOT_AVAILABLE",
        "manufacturable": False,
        "printable": False,
        "clinically_approved": False,
        "clinically_safe": None,
        "changes_artifacts": False,
        "changes_verifications": False,
        "timings_ms": {"package": (datetime.now(UTC) - started).total_seconds() * 1000},
    }
    if (
        document.get("artifacts") != before_artifacts
        or document.get("exports") != before_exports
        or document.get("verifications") != before_verifications
        or (document.get("packages") or []) != before_packages
    ):
        raise ManufacturingPackageError("Package creation edited a stored manufacturing record.")
    document.setdefault("packages", []).append(record)
    document["active_package_id"] = record["package_id"]
    stale_selection = readiness == "BLOCKED" and _blocked_stale(omissions)
    document["package_freshness"] = "stale" if stale_selection else "current"
    if document["package_freshness"] != "stale":
        document["package_stale_reason"] = None
    else:
        document["package_stale_reason"] = "The selected manufacturing source is stale."
    document["manufacturable"] = False
    document["clinically_approved"] = False
    return document


def export_production_package(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    note_package_stale(document, context)
    package = _require_package(document, payload)
    before_package = copy.deepcopy(package)
    before_exports = copy.deepcopy(document.get("package_exports") or [])
    if document.get("package_freshness") == "stale":
        raise ManufacturingPackageError("A stale production package cannot be exported.")
    if package.get("readiness") != "EXPORTABLE":
        raise ManufacturingPackageError("A package that is not exportable cannot be exported.")
    encoded = _canonical(package.get("manifest"))
    digest = _sha256_text(encoded)
    if digest != package.get("manifest_hash") or digest != package.get("package_hash"):
        raise ManufacturingPackageError("Package manifest does not match its stored hash.")
    version = len(before_exports) + 1
    record = {
        "package_export_id": _digest(package.get("package_id"), version, digest),
        "version": version,
        "package_id": package.get("package_id"),
        "package_version": package.get("version"),
        "format": "production_package_manifest",
        "manifest_hash": digest,
        "package_hash": digest,
        "byte_length": len(encoded.encode("utf-8")),
        "provenance": {
            "method": "v1_manufacturing_package_export",
            "method_version": "1",
            "author_role": _actor(payload.get("actor_role")),
            "package_id": package.get("package_id"),
            "timestamp": _now(),
        },
        "units": "NOT_AVAILABLE",
        "scale": "NOT_AVAILABLE",
        "printer_compatibility": "NOT_AVAILABLE",
        "manufacturable": False,
        "printable": False,
        "clinically_approved": False,
        "clinically_safe": None,
    }
    if package != before_package or (document.get("package_exports") or []) != before_exports:
        raise ManufacturingPackageError("Package export edited a stored package.")
    document.setdefault("package_exports", []).append(record)
    document["active_package_export_id"] = record["package_export_id"]
    document["manufacturable"] = False
    document["clinically_approved"] = False
    return document


def verify_production_package(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    package = _require_package(document, payload)
    before_packages = copy.deepcopy(document.get("packages"))
    before_exports = copy.deepcopy(document.get("package_exports"))
    before_verifications = copy.deepcopy(document.get("verifications"))
    started = datetime.now(UTC)
    encoded = _canonical(package.get("manifest"))
    recomputed = _sha256_text(encoded)
    stored = package.get("manifest_hash")
    package_hash = package.get("package_hash")
    export = _package_export(document, package)
    export_hash = None if export is None else export.get("package_hash")
    same_package = recomputed == stored == package_hash
    same_export = export is None or export_hash == recomputed
    hashes_match = same_package and same_export
    reason = _stale_reason(package, document, context)
    if document.get("package_freshness") == "stale" or reason:
        state = "STALE"
        document["package_freshness"] = "stale"
        document["package_stale_reason"] = reason or document.get("package_stale_reason")
    elif not isinstance(package.get("manifest"), dict) or not stored:
        state = "INVALID"
    elif not hashes_match:
        state = "MISMATCH"
    else:
        state = "MATCH"
    version = len(document.get("package_verifications") or []) + 1
    record = {
        "package_verification_id": _digest(package.get("package_id"), version, state),
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "package_id": package.get("package_id"),
        "package_version": package.get("version"),
        "manifest_hash": stored,
        "recomputed_hash": recomputed,
        "package_hash": package_hash,
        "export_hash": export_hash,
        "verification_state": state,
        "checks": [
            {
                "rule_id": "manifest_hash",
                "state": "match" if recomputed == stored else "mismatch",
                "blocks": recomputed != stored,
            },
            {
                "rule_id": "upstream",
                "state": "stale" if state == "STALE" else "match",
                "blocks": state == "STALE",
            },
        ],
        "provenance": {
            "method": "v1_manufacturing_package_verify",
            "method_version": "1",
            "author_role": _actor(payload.get("actor_role")),
            "package_id": package.get("package_id"),
        },
        "manufacturable": False,
        "printable": False,
        "clinically_approved": False,
        "clinically_safe": None,
        "printer_compatibility": "NOT_AVAILABLE",
        "changes_package": False,
        "timings_ms": {"verify": (datetime.now(UTC) - started).total_seconds() * 1000},
    }
    if (
        document.get("packages") != before_packages
        or document.get("package_exports") != before_exports
        or document.get("verifications") != before_verifications
    ):
        raise ManufacturingPackageError("Package verification changed a stored package.")
    document.setdefault("package_verifications", []).append(record)
    document["active_package_verification_id"] = record["package_verification_id"]
    document["manufacturable"] = False
    document["clinically_approved"] = False
    return document


def _blocked_stale(omissions: list[dict[str, Any]]) -> bool:
    return any(item.get("kind") == "stale" for item in omissions)


def _readiness(
    selected: list[str],
    included: list[dict[str, Any]],
    omissions: list[dict[str, Any]],
) -> str:
    if not selected:
        return "NOT_AVAILABLE"
    if omissions:
        return "BLOCKED"
    roles = {item.get("package_role") for item in included}
    if "not_available" in roles or not included:
        return "NOT_AVAILABLE"
    if "requires_review" in roles:
        return "REQUIRES_REVIEW"
    if "ready_for_review" in roles:
        return "READY_FOR_MANUFACTURING_REVIEW"
    if roles == {"exportable"}:
        return "EXPORTABLE"
    return "REQUIRES_REVIEW"


def _manifest(
    document: dict[str, Any],
    context: dict[str, Any],
    selected: list[str],
    included: list[dict[str, Any]],
    omissions: list[dict[str, Any]],
    readiness: str,
) -> dict[str, Any]:
    binding = _binding(context, "upper")
    if included:
        binding = {
            "arch": included[0].get("arch"),
            "source_sha256": included[0].get("source_sha256"),
            "setup_id": included[0].get("setup_id"),
            "setup_version": included[0].get("setup_version"),
            "staging_id": included[0].get("staging_id"),
            "staging_version": included[0].get("staging_version"),
        }
    stage_values = [item.get("stage") for item in included + omissions]
    stages = sorted({stage for stage in stage_values if stage is not None})
    findings = [
        {
            "rule_id": f"package.{item.get('kind')}",
            "state": item.get("kind"),
            "title": item.get("reason"),
            "blocks": True,
        }
        for item in omissions
    ]
    for item in included:
        if item.get("package_role") != "exportable":
            findings.append(
                {
                    "rule_id": f"package.{item.get('package_role')}",
                    "state": item.get("package_role"),
                    "title": item.get("reason"),
                    "blocks": item.get("package_role") != "ready_for_review",
                }
            )
    truth = "NOT_AVAILABLE"
    if included and all(item.get("truth_state") == "DERIVED_GEOMETRY" for item in included):
        truth = "DERIVED_GEOMETRY"
    return {
        "package_kind": PACKAGE_KIND,
        "contract_version": CONTRACT_VERSION,
        "case_id": context.get("case_id") or document.get("case_id"),
        "setup": {
            "setup_id": binding.get("setup_id"),
            "setup_version": binding.get("setup_version"),
        },
        "staging": {
            "staging_id": binding.get("staging_id"),
            "staging_version": binding.get("staging_version"),
        },
        "stages": stages,
        "selected_artifact_ids": selected,
        "artifacts": included,
        "omissions": omissions,
        "findings": findings,
        "validation_snapshot": None if not included else included[0].get("validation"),
        "reverification": None if not included else included[0].get("reverification"),
        "units": "NOT_AVAILABLE",
        "scale": "NOT_AVAILABLE",
        "printer_compatibility": "NOT_AVAILABLE",
        "manufacturable": False,
        "printable": False,
        "clinically_approved": False,
        "clinically_safe": None,
        "truth_state": truth,
        "readiness": readiness,
        "limitations": list(_LIMITATIONS),
    }


def _select(
    document: dict[str, Any],
    context: dict[str, Any],
    selected: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    included: list[dict[str, Any]] = []
    omissions: list[dict[str, Any]] = []
    for artifact_id in selected:
        artifact = _artifact(document, artifact_id)
        kind, reason, role = _classify(document, context, artifact, artifact_id)
        if kind:
            omissions.append(
                {
                    "artifact_id": artifact_id,
                    "kind": kind,
                    "reason": reason,
                    "stage": None if artifact is None else artifact.get("selected_stage"),
                }
            )
            continue
        included.append(_entry(document, artifact or {}, role or "not_available", reason))
    return included, omissions


def _classify(
    document: dict[str, Any],
    context: dict[str, Any],
    artifact: dict[str, Any] | None,
    artifact_id: str,
) -> tuple[str | None, str, str | None]:
    if artifact is None:
        return "missing", "The selected manufacturing artifact is not stored.", None
    if _presentation(artifact):
        return "presentation", "Presentation geometry is excluded from the package.", None
    if _superseded(document, artifact):
        return "superseded", "A newer manufacturing artifact supersedes this selection.", None
    stale = _artifact_stale(document, context, artifact)
    if stale:
        return "stale", stale, None
    if _invalid(artifact):
        return "invalid", "The manufacturing artifact is invalid or incomplete.", None
    verification = _verification_for(document, artifact)
    export = _export_for(document, artifact, verification)
    if verification and verification.get("verification_state") in {"MISMATCH", "INVALID"}:
        return "invalid", "Re-verification does not match the stored export.", None
    if verification and verification.get("verification_state") == "STALE":
        return "stale", "Re-verification is stale.", None
    if export is None or verification is None:
        return None, "No export or re-verification is stored for this artifact.", "not_available"
    if not _hashes_agree(artifact, export, verification):
        return "invalid", "Stored geometry and export hashes do not agree.", None
    qc_states = {str(item.get("state")) for item in artifact.get("qc") or []}
    review = (
        artifact.get("readiness") == "REQUIRES_REVIEW"
        or verification.get("verification_state") == "REQUIRES_REVIEW"
        or bool(qc_states & {"invalid", "requires_review"})
    )
    if review:
        return None, "Manufacturing QC or re-verification still requires review.", "requires_review"
    if not qc_states:
        return None, "No manufacturing QC record is stored.", "not_available"
    ready = (
        artifact.get("readiness") == "READY_FOR_MANUFACTURING_REVIEW"
        and verification.get("verification_state") == "MATCH"
    )
    if ready and "not_available" in qc_states:
        return None, "A manufacturing check did not run.", "ready_for_review"
    if ready and qc_states <= {"computed"}:
        return None, "The selected artifact can be exported as an integrity package.", "exportable"
    return None, "The selected artifact is not ready to export.", "requires_review"


def _entry(
    document: dict[str, Any], artifact: dict[str, Any], role: str, reason: str
) -> dict[str, Any]:
    verification = _verification_for(document, artifact) or {}
    export = _export_for(document, artifact, verification) or {}
    binding = artifact.get("binding") or {}
    return {
        "artifact_id": artifact.get("artifact_id"),
        "artifact_version": artifact.get("version"),
        "preparation_id": artifact.get("preparation_id"),
        "preparation_version": artifact.get("preparation_version"),
        "arch": binding.get("arch"),
        "setup_id": binding.get("setup_id"),
        "setup_version": binding.get("setup_version"),
        "staging_id": binding.get("staging_id"),
        "staging_version": binding.get("staging_version"),
        "source_sha256": binding.get("source_sha256"),
        "stage": artifact.get("selected_stage"),
        "geometry_hash": artifact.get("geometry_hash"),
        "export_id": export.get("export_id"),
        "exported_sha256": export.get("exported_sha256"),
        "validation": copy.deepcopy(artifact.get("validation")),
        "qc": copy.deepcopy(artifact.get("qc")),
        "reverification": {
            "verification_id": verification.get("verification_id"),
            "verification_state": verification.get("verification_state"),
            "export_hash": verification.get("export_hash"),
            "reopened_hash": verification.get("reopened_hash"),
            "geometry_hash": verification.get("geometry_hash"),
        },
        "truth_state": artifact.get("truth_state"),
        "artifact_readiness": artifact.get("readiness"),
        "package_role": role,
        "reason": reason,
        "units": "NOT_AVAILABLE",
        "scale": "NOT_AVAILABLE",
        "printer_compatibility": "NOT_AVAILABLE",
    }


def _presentation(artifact: dict[str, Any]) -> bool:
    truth = str(artifact.get("truth_state") or "")
    shell = str((artifact.get("shell") or {}).get("truth_state") or "")
    return truth == "PRESENTATION_ONLY" or shell == "PRESENTATION_ONLY"


def _superseded(document: dict[str, Any], artifact: dict[str, Any]) -> bool:
    version = int(artifact.get("version") or 0)
    for other in document.get("artifacts") or []:
        if other.get("artifact_id") == artifact.get("artifact_id"):
            continue
        same_target = (
            other.get("preparation_id") == artifact.get("preparation_id")
            and other.get("selected_stage") == artifact.get("selected_stage")
        )
        if same_target and int(other.get("version") or 0) > version:
            return True
    return False


def _artifact_stale(
    document: dict[str, Any], context: dict[str, Any], artifact: dict[str, Any]
) -> str | None:
    if document.get("freshness") == "stale":
        return "The manufacturing document is stale."
    binding = artifact.get("binding") or {}
    arch = str(binding.get("arch") or "upper")
    if binding != _binding(context, arch):
        return "An upstream setup, staging, or source changed."
    preparations = {
        item.get("preparation_id")
        for item in document.get("preparations") or []
        if isinstance(item, dict)
    }
    if artifact.get("preparation_id") not in preparations:
        return "The preparation changed."
    return None


def _invalid(artifact: dict[str, Any]) -> bool:
    provenance = artifact.get("provenance") or {}
    timestamp = provenance.get("timestamp") or artifact.get("timestamp")
    required = ("method", "author_role", "preparation_id")
    complete = all(provenance.get(key) for key in required) and bool(timestamp)
    return (
        artifact.get("readiness") == "BLOCKED"
        or not artifact.get("geometry_hash")
        or artifact.get("geometry_type") in {None, "NOT_AVAILABLE"}
        or not complete
    )


def _hashes_agree(
    artifact: dict[str, Any], export: dict[str, Any], verification: dict[str, Any]
) -> bool:
    geometry = artifact.get("geometry_hash")
    exported = export.get("exported_sha256")
    return bool(geometry) and bool(exported) and (
        export.get("geometry_hash") == geometry
        and export.get("manufacturing_artifact_id") == artifact.get("artifact_id")
        and verification.get("export_hash") == exported
        and verification.get("reopened_hash") == exported
        and verification.get("geometry_hash") in {None, geometry}
    )


def _artifact(document: dict[str, Any], artifact_id: str) -> dict[str, Any] | None:
    rows = document.get("artifacts") or []
    found = next((item for item in rows if item.get("artifact_id") == artifact_id), None)
    return found if isinstance(found, dict) else None


def _verification_for(document: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any] | None:
    rows = [item for item in document.get("verifications") or [] if isinstance(item, dict)]
    active_id = document.get("active_verification_id")
    active = next((item for item in rows if item.get("verification_id") == active_id), None)
    if active and active.get("artifact_id") == artifact.get("artifact_id"):
        return active
    matches = [item for item in rows if item.get("artifact_id") == artifact.get("artifact_id")]
    return matches[-1] if matches else None


def _export_for(
    document: dict[str, Any],
    artifact: dict[str, Any],
    verification: dict[str, Any] | None,
) -> dict[str, Any] | None:
    rows = [item for item in document.get("exports") or [] if isinstance(item, dict)]
    wanted = None if verification is None else verification.get("export_id")
    if wanted:
        found = next((item for item in rows if item.get("export_id") == wanted), None)
        if found and found.get("manufacturing_artifact_id") == artifact.get("artifact_id"):
            return found
    artifact_id = artifact.get("artifact_id")
    matches = [item for item in rows if item.get("manufacturing_artifact_id") == artifact_id]
    return matches[-1] if matches else None


def _active_package(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any] | None:
    wanted = payload.get("package_id") or document.get("active_package_id")
    found = next(
        (item for item in document.get("packages") or [] if item.get("package_id") == wanted),
        None,
    )
    return found if isinstance(found, dict) else None


def _require_package(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    package = _active_package(document, payload)
    if package is None:
        raise ManufacturingPackageError("No production package is available.")
    return package


def _package_export(document: dict[str, Any], package: dict[str, Any]) -> dict[str, Any] | None:
    rows = [
        item
        for item in document.get("package_exports") or []
        if isinstance(item, dict) and item.get("package_id") == package.get("package_id")
    ]
    return rows[-1] if rows else None


def _stale_reason(
    package: dict[str, Any], document: dict[str, Any], context: dict[str, Any]
) -> str | None:
    if document.get("freshness") == "stale":
        return "The manufacturing document is stale."
    manifest = package.get("manifest") or {}
    for entry in manifest.get("artifacts") or []:
        artifact = _artifact(document, str(entry.get("artifact_id")))
        if artifact is None:
            return "A manufacturing artifact changed."
        geometry_changed = artifact.get("geometry_hash") != entry.get("geometry_hash")
        version_changed = artifact.get("version") != entry.get("artifact_version")
        if geometry_changed or version_changed:
            return "A manufacturing artifact changed."
        binding = artifact.get("binding") or {}
        arch = str(binding.get("arch") or "upper")
        current = _binding(context, arch)
        if binding != current:
            if current.get("setup_version") != binding.get("setup_version"):
                return "The setup changed."
            if current.get("staging_version") != binding.get("staging_version"):
                return "The staging changed."
            if current.get("source_sha256") != binding.get("source_sha256"):
                return "The source changed."
            return "An upstream source changed."
        if entry.get("setup_version") != binding.get("setup_version"):
            return "The setup changed."
        if entry.get("staging_version") != binding.get("staging_version"):
            return "The staging changed."
        if entry.get("source_sha256") != binding.get("source_sha256"):
            return "The source changed."
        preparations = {
            item.get("preparation_id"): item
            for item in document.get("preparations") or []
            if isinstance(item, dict)
        }
        preparation = preparations.get(entry.get("preparation_id"))
        if preparation is None or preparation.get("version") != entry.get("preparation_version"):
            return "The preparation changed."
        verification = _verification_for(document, artifact)
        recorded = entry.get("reverification") or {}
        recorded_id = recorded.get("verification_id")
        if verification is None or verification.get("verification_id") != recorded_id:
            return "The re-verification changed."
        if verification.get("verification_state") != recorded.get("verification_state"):
            return "The re-verification changed."
        if verification.get("export_hash") != recorded.get("export_hash"):
            return "The re-verification changed."
        if document.get("active_verification_id") != verification.get("verification_id"):
            return "The re-verification changed."
    return None
