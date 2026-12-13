"""Re-open and re-verify a stored manufacturing export.

The stored export and artifact are compared, not rewritten. Geometry is
recomputed only when the same stage mesh is supplied. Units stay unavailable
unless a measurement already established them.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

from domain.treatment_plan.v1_manufacturing_artifact import (
    ManufacturingArtifactError,
    _actor,
    _arrays,
    _digest,
    _generate_shell,
    _sha256_bytes,
    _stl,
)
from domain.treatment_plan.v1_manufacturing_prep import _binding

CONTRACT_VERSION = "v1-manufacturing-reverify-1"
_STATES = frozenset(
    {"MATCH", "MISMATCH", "STALE", "INVALID", "NOT_AVAILABLE", "REQUIRES_REVIEW"}
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _check(rule_id: str, state: str, detail: str, *, blocks: bool = True) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "state": state,
        "detail": detail,
        "blocks": blocks,
        "manufacturing_approved": False,
        "clinically_approved": False,
    }


def _export(document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    wanted = payload.get("export_id") or document.get("active_export_id")
    found = next(
        (item for item in document.get("exports") or [] if item.get("export_id") == wanted),
        None,
    )
    if not isinstance(found, dict):
        raise ManufacturingArtifactError("No manufacturing export is available to verify.")
    return found


def _artifact(document: dict[str, Any], export: dict[str, Any]) -> dict[str, Any] | None:
    wanted = export.get("manufacturing_artifact_id")
    return next(
        (item for item in document.get("artifacts") or [] if item.get("artifact_id") == wanted),
        None,
    )


def _complete(record: dict[str, Any] | None) -> bool:
    if not isinstance(record, dict):
        return False
    provenance = record.get("provenance") or {}
    timestamp = provenance.get("timestamp") or record.get("timestamp")
    present = all(provenance.get(key) for key in ("method", "author_role", "preparation_id"))
    return bool(present and timestamp)


def _unavailable_meta(item: dict[str, Any] | None) -> bool:
    return not isinstance(item, dict) or item.get("state") == "NOT_AVAILABLE"


def _final(checks: list[dict[str, Any]]) -> str:
    states = {item["state"] for item in checks}
    if "invalid" in states:
        return "INVALID"
    if "stale" in states:
        return "STALE"
    if "mismatch" in states:
        return "MISMATCH"
    if any(item["state"] == "requires_review" and item.get("blocks") for item in checks):
        return "REQUIRES_REVIEW"
    if any(item["state"] == "not_available" and item.get("blocks") for item in checks):
        return "NOT_AVAILABLE"
    return "MATCH"


def _recompute(
    payload: dict[str, Any], artifact: dict[str, Any] | None
) -> tuple[str | None, str | None, str | None]:
    if payload.get("vertices") is None and payload.get("faces") is None:
        return None, None, None
    if str(payload.get("geometry_role") or "") == "PRESENTATION_ONLY":
        return None, None, "Presentation geometry is excluded from verification."
    try:
        source = _arrays(payload)
    except ManufacturingArtifactError as exc:
        return None, None, str(exc)
    if artifact is None or source is None:
        return None, None, "No artifact geometry is available to recompute."
    distance = payload.get("offset_distance")
    if distance is None:
        distance = (artifact.get("shell") or {}).get("offset_distance")
    try:
        mesh, shell = _generate_shell(source, distance)
    except ManufacturingArtifactError as exc:
        return None, None, str(exc)
    if mesh is None or not shell.get("output_hash"):
        return None, None, shell.get("message") or "The shell was not regenerated."
    return str(shell["output_hash"]), _sha256_bytes(_stl(mesh)), None


def reverify_manufacturing_export(
    document: dict[str, Any],
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    export = _export(document, payload)
    artifact = _artifact(document, export)
    before_exports = copy.deepcopy(document.get("exports"))
    before_artifacts = copy.deepcopy(document.get("artifacts"))
    started = datetime.now(UTC)
    reopened_geometry, reopened_stl, recompute_error = _recompute(payload, artifact)
    checks = _checks(
        document,
        context,
        export,
        artifact,
        reopened_geometry,
        reopened_stl,
        recompute_error,
        vertices_supplied=payload.get("vertices") is not None,
    )
    state = _final(checks)
    if state not in _STATES:
        raise ManufacturingArtifactError("Verification state is not recognized.")
    findings = [
        {
            "rule_id": item["rule_id"],
            "state": item["state"],
            "title": item["detail"],
            "blocks": item["blocks"],
        }
        for item in checks
        if item["state"] != "match"
    ]
    binding = {} if artifact is None else artifact.get("binding") or {}
    source_hashes = {} if artifact is None else artifact.get("source_hashes") or {}
    version = len(document.get("verifications") or []) + 1
    record = {
        "verification_id": _digest(export.get("export_id"), version, state),
        "version": version,
        "contract_version": CONTRACT_VERSION,
        "artifact_id": None if artifact is None else artifact.get("artifact_id"),
        "artifact_version": None if artifact is None else artifact.get("version"),
        "export_id": export.get("export_id"),
        "export_hash": export.get("exported_sha256"),
        "reopened_hash": reopened_stl,
        "geometry_hash": export.get("geometry_hash"),
        "reopened_geometry_hash": reopened_geometry,
        "source_hashes": copy.deepcopy(source_hashes),
        "preparation_id": None if artifact is None else artifact.get("preparation_id"),
        "setup_version": binding.get("setup_version"),
        "staging_version": binding.get("staging_version"),
        "timestamp": _now(),
        "checks": checks,
        "findings": findings,
        "verification_state": state,
        "provenance": {
            "method": "v1_manufacturing_reverify",
            "method_version": "1",
            "author_role": _actor(payload.get("actor_role")),
            "export_id": export.get("export_id"),
        },
        "units": "NOT_AVAILABLE",
        "scale": "NOT_AVAILABLE",
        "printer_compatibility": "NOT_AVAILABLE",
        "manufacturable": False,
        "printable": False,
        "clinically_approved": False,
        "manufacturing_approved": False,
        "changes_export": False,
        "timings_ms": {"reverify": (datetime.now(UTC) - started).total_seconds() * 1000},
    }
    if document.get("exports") != before_exports or document.get("artifacts") != before_artifacts:
        raise ManufacturingArtifactError("Verification changed a stored export or artifact.")
    document.setdefault("verifications", []).append(record)
    document["active_verification_id"] = record["verification_id"]
    document["manufacturable"] = False
    document["clinically_approved"] = False
    return document


def _checks(
    document: dict[str, Any],
    context: dict[str, Any],
    export: dict[str, Any],
    artifact: dict[str, Any] | None,
    reopened_geometry: str | None,
    reopened_stl: str | None,
    recompute_error: str | None,
    *,
    vertices_supplied: bool,
) -> list[dict[str, Any]]:
    if artifact is None:
        identity = _check("artifact_identity", "invalid", "The exported artifact is not stored.")
    elif (
        export.get("manufacturing_artifact_id") == artifact.get("artifact_id")
        and export.get("manufacturing_artifact_version") == artifact.get("version")
    ):
        identity = _check("artifact_identity", "match", "Artifact id and version match the export.")
    else:
        identity = _check("artifact_identity", "mismatch", "Artifact id or version differs.")
    binding = {} if artifact is None else artifact.get("binding") or {}
    compared = (export.get("reopen") or {}).get("compare") or {}
    binding_ok = (
        artifact is not None
        and compared.get("setup_version") == binding.get("setup_version")
        and compared.get("staging_version") == binding.get("staging_version")
        and compared.get("manufacturing_artifact_id") == artifact.get("artifact_id")
    )
    source = {} if artifact is None else artifact.get("source_hashes") or {}
    exported_source = export.get("source_hashes") or {}
    source_ok = (
        artifact is not None
        and exported_source.get("source_sha256") == source.get("source_sha256")
        and exported_source.get("source_sha256") == binding.get("source_sha256")
    )
    geometry_ok = (
        artifact is not None
        and bool(export.get("geometry_hash"))
        and export.get("geometry_hash") == artifact.get("geometry_hash")
        and compared.get("geometry_hash") == export.get("geometry_hash")
    )
    stored_export_hash = export.get("exported_sha256")
    recorded_export_hash = compared.get("exported_sha256")
    export_hash_ok = bool(stored_export_hash) and stored_export_hash == recorded_export_hash
    format_state = "match" if export.get("format") == "stl" else "invalid"
    provenance_ok = _complete(export) and _complete(artifact)
    units = None if artifact is None else artifact.get("units")
    scale = None if artifact is None else artifact.get("scale")
    validation = {} if artifact is None else artifact.get("validation") or {}
    snapshot = export.get("validation_snapshot") or {}
    if not validation and not snapshot:
        validation_state = "not_available"
        validation_detail = "No validation snapshot is stored."
    elif validation.get("validation_id") == snapshot.get("validation_id") and validation.get(
        "version"
    ) == snapshot.get("version"):
        validation_state = "match"
        validation_detail = "Validation snapshot matches the export."
    else:
        validation_state = "mismatch"
        validation_detail = "Validation snapshot differs from the export."
    qc = [] if artifact is None else artifact.get("qc") or []
    if artifact is None or not qc:
        qc_state, qc_detail = "not_available", "No QC record is stored."
    elif any(item.get("state") in {"invalid", "requires_review"} for item in qc):
        qc_state, qc_detail = "requires_review", "QC contains a blocking finding."
    else:
        qc_state, qc_detail = "match", "QC record is present."
    arch = str(binding.get("arch") or "upper")
    current = _binding(context, arch)
    stale = document.get("freshness") == "stale" or (artifact is not None and binding != current)
    preparation_ids = {
        item.get("preparation_id")
        for item in document.get("preparations") or []
        if isinstance(item, dict)
    }
    if artifact is not None and artifact.get("preparation_id") not in preparation_ids:
        stale = True
    if vertices_supplied and recompute_error:
        geometry_reopen = _check("reopened_geometry", "invalid", recompute_error)
        stl_reopen = _check("reopened_stl", "invalid", recompute_error)
    elif not vertices_supplied:
        geometry_reopen = _check(
            "reopened_geometry",
            "not_available",
            "Stage geometry was not supplied, so the shell was not recomputed.",
        )
        stl_reopen = _check(
            "reopened_stl",
            "not_available",
            "Stage geometry was not supplied, so the STL was not recomputed.",
        )
    else:
        geometry_reopen = _check(
            "reopened_geometry",
            "match" if reopened_geometry == export.get("geometry_hash") else "mismatch",
            "Recomputed shell hash compared with the stored geometry hash.",
        )
        stl_reopen = _check(
            "reopened_stl",
            "match" if reopened_stl == export.get("exported_sha256") else "mismatch",
            "Recomputed STL hash compared with the stored export hash.",
        )
    return [
        identity,
        _check(
            "bindings",
            "match" if binding_ok else "mismatch",
            "Setup, staging, and artifact bindings compared with the export.",
        ),
        _check(
            "source_hash",
            "match" if source_ok else "mismatch",
            "Source hash compared across the export and the artifact.",
        ),
        _check(
            "geometry_hash",
            "match" if geometry_ok else "mismatch",
            "Stored geometry hash compared with the artifact.",
        ),
        _check(
            "export_hash",
            "match" if export_hash_ok else "mismatch",
            "Stored STL hash compared with the export record.",
        ),
        _check("format", format_state, f"Export format is {export.get('format') or 'missing'}."),
        _check(
            "units",
            "not_available",
            "Units were not established.",
            blocks=not _unavailable_meta(units),
        ),
        _check(
            "scale",
            "not_available",
            "Scale was not established.",
            blocks=not _unavailable_meta(scale),
        ),
        _check(
            "provenance",
            "match" if provenance_ok else "invalid",
            "Export and artifact provenance are complete."
            if provenance_ok
            else "Provenance is incomplete.",
        ),
        _check(
            "validation_snapshot",
            validation_state,
            validation_detail,
            blocks=validation_state != "not_available",
        ),
        _check("qc", qc_state, qc_detail, blocks=qc_state != "match"),
        _check(
            "upstream",
            "stale" if stale else "match",
            "An upstream source changed." if stale else "The export still matches its source.",
        ),
        geometry_reopen,
        stl_reopen,
    ]
