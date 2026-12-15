"""Scan-bound doctor dentition correction, leaving frozen segmentation untouched."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from typing import Any

from app.confirmed_absence import current as current_absence
from app.reconstruction_store import reconstruction_root
from app.verify_review import ReviewError, arch_ordinal, is_fdi_for_arch

SCHEMA = "confirmed_arch_dentition/v1"
_LOCK = threading.Lock()


def _path(case_id: str):
    return reconstruction_root().parent / "confirmed_arch_dentition" / case_id / "record.json"


def _binding(context: dict[str, Any]) -> dict[str, str | None]:
    return {key: context["binding"].get(key) for key in (
        "source_scan_sha256", "segmentation_artifact_sha256", "identity_artifact_sha256"
    )}


def current(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    path = _path(case_id)
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if record.get("schema") != SCHEMA or record.get("case_id") != case_id:
        return {}
    return {
        arch: entry for arch, entry in (record.get("arches") or {}).items()
        if arch in contexts and entry.get("binding") == _binding(contexts[arch])
    }


def set_arch(
    case_id: str,
    contexts: dict[str, dict[str, Any]],
    arch: str,
    present_fdi: list[int],
    excluded_tooth_ref: str,
) -> dict[str, Any]:
    context = contexts.get(arch)
    if context is None or context.get("problems"):
        raise ReviewError("segmentation_not_current", 409, "Current segmentation is required.")
    absent = set(current_absence(case_id, contexts).get(arch, []))
    expected = {quadrant * 10 + position for quadrant in ((4, 3) if arch == "lower" else (1, 2))
                for position in range(1, 9)}
    if (
        not isinstance(present_fdi, list)
        or len(present_fdi) != len(set(present_fdi))
        or any(not is_fdi_for_arch(fdi, arch) for fdi in present_fdi)
        or set(present_fdi) | absent != expected
        or set(present_fdi) & absent
    ):
        raise ReviewError("dentition_positions_inconsistent", 409, "The present and absent FDI positions must cover this arch exactly.")
    ordered_fdi = sorted(present_fdi, key=lambda fdi: arch_ordinal(fdi, arch))
    ordered_teeth = sorted(context["teeth"], key=lambda tooth: (
        tooth["sequence_index"] is None, tooth["sequence_index"] or 0
    ))
    if any(tooth["sequence_index"] is None for tooth in ordered_teeth):
        raise ReviewError("tooth_sequence_unavailable", 409, "The segmented arch has no reliable sequence.")
    if len(ordered_teeth) != len(ordered_fdi) + 1:
        raise ReviewError("dentition_count_mismatch", 409, "Expected exactly one excess segmented region.")
    outliers = {finding.get("tooth_ref") for finding in context.get("segmentation_size_findings") or []
                if finding.get("code") == "relative_small_instance"}
    if excluded_tooth_ref not in outliers:
        raise ReviewError("exclusion_not_supported", 409, "The excluded region is not a verified size outlier for review.")
    if sum(tooth["tooth_instance_id"] == excluded_tooth_ref for tooth in ordered_teeth) != 1:
        raise ReviewError("excluded_instance_not_found", 409, "The region is not in this segmentation.")
    remaining = [tooth for tooth in ordered_teeth if tooth["tooth_instance_id"] != excluded_tooth_ref]
    mapping = {tooth["tooth_instance_id"]: fdi for tooth, fdi in zip(remaining, ordered_fdi)}
    for tooth in remaining:
        proposed = tooth["model_proposed"]
        if proposed["identity_state"] == "verified" and proposed["fdi_candidate"] != mapping[tooth["tooth_instance_id"]]:
            raise ReviewError("verified_identity_conflict", 409, "A verified tooth would change position; review manually.")
    now = datetime.now(UTC).isoformat()
    with _LOCK:
        path = _path(case_id)
        previous = json.loads(path.read_text()) if path.is_file() else {}
        arches = dict(previous.get("arches") or {}) if previous.get("schema") == SCHEMA else {}
        arches[arch] = {
            "binding": _binding(context),
            "present_fdi": ordered_fdi,
            "excluded_tooth_ref": excluded_tooth_ref,
            "fdi_by_tooth_ref": mapping,
            "author": "doctor",
            "decided_at": now,
            "method": "doctor_confirmed_arch_list_plus_relative_fragment_review",
        }
        record = {"schema": SCHEMA, "case_id": case_id, "arches": arches,
                  "updated_at": now, "events": [*(previous.get("events") or []),
                  {"at": now, "arch": arch, "action": "set_arch_dentition", "author": "doctor"}]}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True))
        temporary.replace(path)
    return arches[arch]


def apply(teeth: list[dict[str, Any]], entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    corrected = []
    for tooth in teeth:
        entry = entries.get(tooth["arch"])
        if entry is None:
            corrected.append(tooth)
            continue
        if tooth["tooth_instance_id"] == entry["excluded_tooth_ref"]:
            corrected.append({**tooth, "status": "excluded_fragment", "fdi": None,
                              "proposed_fdi": None,
                              "decision": {"tooth_instance_id": tooth["tooth_instance_id"],
                                           "arch": tooth["arch"], "decision": "excluded_fragment",
                                           "fdi": None, "author": "doctor",
                                           "decided_at": entry["decided_at"]}})
            continue
        fdi = entry["fdi_by_tooth_ref"].get(tooth["tooth_instance_id"])
        if fdi is None:
            corrected.append(tooth)
            continue
        corrected.append({
            **tooth,
            "fdi": fdi,
            "proposed_fdi": fdi,
            "status": "doctor_confirmed" if tooth["model_proposed"]["fdi_candidate"] == fdi else "doctor_override",
            "decision": {"tooth_instance_id": tooth["tooth_instance_id"], "arch": tooth["arch"],
                         "decision": "doctor_confirmed" if tooth["model_proposed"]["fdi_candidate"] == fdi else "doctor_override",
                         "fdi": fdi, "author": "doctor", "decided_at": entry["decided_at"]},
        })
    return corrected
