"""Screen 2 Verify Teeth: doctor review of the derived tooth numbering, and its acceptance.

The derived identity (``tooth_identity``) stays the model proposal and is never rewritten. Doctor
decisions (number override, confirmation of a proposed number, missing) are stored beside it with
provenance, bound to the exact scan / segmentation / identity / rebuilt-model artifacts they were
made against. When any of those change the stored review stops applying: its decisions are not
shown on the new geometry and its acceptance is void. An identity produced by another resolver
version, or for another source scan, is not current and is never shown.

Undo restores the doctor's previous state for a tooth (per-tooth history), not the model proposal.

Acceptance records that the doctor accepted the reviewed case state. It does not establish
clinical validation of the automated identity.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engines.identity.fdi_resolver import RESOLVER_VERSION

from app.reconstruction_store import reconstruction_root

SCHEMA = "verify_review/v1"
METHOD = "screen2_verify_teeth"
METHOD_VERSION = "1.1.0"
HISTORY_LIMIT = 50
ARCH_ORDER = ("upper", "lower")
# (patient right quadrant, patient left quadrant) per arch.
QUADRANTS = {"upper": (1, 2), "lower": (4, 3)}
DECISIONS = ("doctor_override", "doctor_confirmed", "missing")
ACCEPTANCE_STATEMENT = (
    "The doctor accepted the reviewed tooth numbering for this case state. This records a doctor "
    "decision on the automated tooth identity; clinical validation not established."
)
BINDING_KEYS = (
    "source_scan_sha256",
    "segmentation_artifact_sha256",
    "identity_artifact_sha256",
    "rebuilt_mesh_sha256",
)

_LOCK = threading.Lock()


class ReviewError(Exception):
    def __init__(self, code: str, status: int, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.status = status
        self.detail = detail


def store_dir(case_id: str) -> Path:
    return reconstruction_root().parent / "verify_review" / case_id


def _record_path(case_id: str) -> Path:
    return store_dir(case_id) / "review.json"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def is_fdi_for_arch(fdi: Any, arch: str) -> bool:
    if isinstance(fdi, bool) or not isinstance(fdi, int) or arch not in QUADRANTS:
        return False
    quadrant, position = divmod(fdi, 10)
    return quadrant in QUADRANTS[arch] and 1 <= position <= 8


def arch_ordinal(fdi: int, arch: str) -> int:
    """Position along the arch from patient right (1) to patient left (16)."""
    right, _left = QUADRANTS[arch]
    quadrant, position = divmod(fdi, 10)
    return 9 - position if quadrant == right else 8 + position


def _tooth_instance_arch(tooth_instance_id: str) -> str | None:
    """Read the arch from supported legacy and TGNet instance namespaces."""
    parts = tooth_instance_id.split(":")
    if len(parts) >= 3 and parts[0] == "tgnet":
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return None


# --------------------------------------------------------------------------- current case context


def segmentation_arch_context(
    arch: str,
    run: dict[str, Any],
    identity: dict[str, Any],
    source_sha: str,
    resolver_version: str = RESOLVER_VERSION,
) -> dict[str, Any]:
    """Build a planning context directly from the prepared scan and segmentation result."""
    problems: list[str] = []
    if run.get("state") != "ready":
        problems.append("segmentation_not_current")
    if identity.get("state") != "derived":
        problems.append("identity_unavailable")
    identity_sha = identity.get("artifact_sha256")
    result = run.get("result") or {}
    # Cheap relative-size audit on the already-loaded run. This does not isolate
    # or remesh any crown and is cached with the segmentation context.
    import numpy as np
    from engines.segmentation.tooth_isolation import flag_relative_small_instances

    size_rows = []
    for instance in result.get("tooth_instances") or []:
        vertices = np.asarray(instance.get("vertices") or [], dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) == 0:
            continue
        size_rows.append({
            "tooth_ref": instance.get("tooth_ref"),
            "face_count": len(instance.get("faces") or []),
            "bbox_extents_mm": np.ptp(vertices, axis=0).tolist(),
            "review_findings": [],
            "status": "valid",
        })
    flag_relative_small_instances(size_rows)
    label = result.get("segmentation_artifact") or {}
    label_sha = label.get("sha256")
    if identity.get("source_mesh_sha256") != source_sha:
        problems.append("identity_source_changed")
    if identity.get("resolver_version") != resolver_version:
        problems.append("identity_resolver_changed")
    binding = {
        "source_scan_sha256": source_sha,
        "segmentation_artifact_sha256": label_sha,
        "identity_artifact_sha256": identity_sha,
        "rebuilt_mesh_sha256": None,
    }
    if not problems and not all((binding["source_scan_sha256"], binding["segmentation_artifact_sha256"], binding["identity_artifact_sha256"])):
        problems.append("binding_incomplete")
    sequence = list((identity.get("arch_checks") or {}).get("sequence") or [])
    order = {tooth_id: index for index, tooth_id in enumerate(sequence)}
    teeth = []
    for record in identity.get("records") or []:
        tooth_id = str(record.get("tooth_instance_id") or "")
        if not tooth_id:
            continue
        candidate = record.get("fdi_candidate")
        teeth.append({
            "tooth_instance_id": tooth_id,
            "arch": record.get("arch") or arch,
            "sequence_index": order.get(tooth_id),
            "model_proposed": {
                "fdi_candidate": candidate if isinstance(candidate, int) else None,
                "identity_state": record.get("identity_state") or "not_available",
                "reasons": list(record.get("reasons") or []),
            },
        })
    teeth.sort(key=lambda t: (t["sequence_index"] is None, t["sequence_index"] or 0, t["tooth_instance_id"]))
    return {
        "arch": arch,
        "problems": problems,
        "binding": binding,
        "sequence": sequence,
        "teeth": teeth,
        "resolver_version": identity.get("resolver_version"),
        "segmentation_size_findings": [
            {**finding, "arch": arch}
            for row in size_rows for finding in row["review_findings"]
        ],
        "reconstruction": {
            "method": "segmentation_only",
            "method_version": result.get("model_version") or result.get("backend"),
            "segmentation": "prepared_refined_input",
        },
    }


def arch_context(
    arch: str,
    rebuild: dict[str, Any],
    identity: dict[str, Any],
    resolver_version: str = RESOLVER_VERSION,
) -> dict[str, Any]:
    """Binding + model proposals for one arch, or the reasons the arch is not reviewable."""
    problems: list[str] = []
    provenance = rebuild.get("provenance") or {}
    artifacts = rebuild.get("artifacts") or {}
    if rebuild.get("state") != "ready":
        problems.append("rebuild_not_current")
    if identity.get("state") != "derived":
        problems.append("identity_unavailable")
    identity_sha = identity.get("artifact_sha256")
    if not identity_sha or identity_sha != provenance.get("identity_artifact_sha256"):
        problems.append("identity_changed")
    if identity.get("state") == "derived":
        if identity.get("resolver_version") != resolver_version:
            problems.append("identity_resolver_changed")
        if identity.get("source_mesh_sha256") != provenance.get("source_scan_sha256"):
            problems.append("identity_source_changed")
    binding = {
        "source_scan_sha256": provenance.get("source_scan_sha256"),
        "segmentation_artifact_sha256": provenance.get("segmentation_artifact_sha256"),
        "identity_artifact_sha256": identity_sha,
        "rebuilt_mesh_sha256": artifacts.get("rebuilt_mesh_sha256"),
    }
    if not problems and not all(binding[key] for key in BINDING_KEYS):
        problems.append("binding_incomplete")
    sequence = list((identity.get("arch_checks") or {}).get("sequence") or [])
    order = {tooth_id: index for index, tooth_id in enumerate(sequence)}
    teeth = []
    for record in identity.get("records") or []:
        tooth_id = str(record.get("tooth_instance_id") or "")
        if not tooth_id:
            continue
        candidate = record.get("fdi_candidate")
        teeth.append(
            {
                "tooth_instance_id": tooth_id,
                "arch": record.get("arch") or arch,
                "sequence_index": order.get(tooth_id),
                "model_proposed": {
                    "fdi_candidate": candidate if isinstance(candidate, int) else None,
                    "identity_state": record.get("identity_state") or "not_available",
                    "reasons": list(record.get("reasons") or []),
                },
            }
        )
    teeth.sort(
        key=lambda t: (t["sequence_index"] is None, t["sequence_index"] or 0, t["tooth_instance_id"])
    )
    return {
        "arch": arch,
        "problems": problems,
        "binding": binding,
        "sequence": sequence,
        "teeth": teeth,
        "resolver_version": identity.get("resolver_version"),
        "reconstruction": {
            "method": provenance.get("method"),
            "method_version": provenance.get("method_version"),
            "segmentation": provenance.get("segmentation"),
        },
    }


def _bindings(contexts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {arch: contexts[arch]["binding"] for arch in contexts}


# --------------------------------------------------------------------------------------- persistence


def _load(case_id: str) -> dict[str, Any] | None:
    path = _record_path(case_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(case_id: str, record: dict[str, Any]) -> None:
    path = _record_path(case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True))
    tmp.replace(path)


def _supersede(case_id: str, record: dict[str, Any]) -> None:
    """Keep a review that no longer applies (case changed) instead of deleting doctor decisions."""
    stamp = _now().replace(":", "").replace("+", "_")
    target = store_dir(case_id) / f"review.superseded.{stamp}.json"
    target.write_text(json.dumps(record, indent=2, sort_keys=True))


def _new_record(case_id: str, bindings: dict[str, Any]) -> dict[str, Any]:
    now = _now()
    return {
        "schema": SCHEMA,
        "case_id": case_id,
        "created_at": now,
        "updated_at": now,
        "bindings": bindings,
        "decisions": {},
        "absent_fdi": {},
        "history": {},
        "events": [],
        "acceptance": None,
    }


# ------------------------------------------------------------------------------- effective review


def effective_teeth(
    contexts: dict[str, dict[str, Any]], decisions: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    teeth = []
    for arch in ARCH_ORDER:
        if arch not in contexts:
            continue
        for tooth in contexts[arch]["teeth"]:
            proposed = tooth["model_proposed"]
            decision = decisions.get(tooth["tooth_instance_id"])
            candidate = proposed["fdi_candidate"]
            if decision is not None:
                status = decision["decision"]
                fdi = decision.get("fdi") if status != "missing" else None
            elif proposed["identity_state"] == "verified" and is_fdi_for_arch(candidate, arch):
                status, fdi = "verified", candidate
            elif proposed["identity_state"] in ("verified", "requires_review"):
                status, fdi = "requires_review", None
            else:
                status, fdi = "not_available", None
            teeth.append(
                {
                    **tooth,
                    "status": status,
                    "fdi": fdi,
                    "proposed_fdi": candidate if is_fdi_for_arch(candidate, arch) else None,
                    "decision": decision,
                }
            )
    return teeth


def _with_confirmed_empty_positions(
    teeth: list[dict[str, Any]], absent_fdi: dict[str, list[int]]
) -> list[dict[str, Any]]:
    """Keep the resolver proposal for audit, but do not present an absent slot as a tooth label."""
    empty = {arch: set(numbers) for arch, numbers in absent_fdi.items()}
    return [
        {**tooth, "proposed_fdi": None}
        if tooth["status"] == "requires_review"
        and tooth.get("proposed_fdi") in empty.get(tooth["arch"], set())
        else tooth
        for tooth in teeth
    ]


def _absence_consistency_findings(
    teeth: list[dict[str, Any]], absent_fdi: dict[str, list[int]]
) -> list[dict[str, Any]]:
    """Chart capacity and occupied-slot checks, without diagnosing the cause."""
    findings: list[dict[str, Any]] = []
    for arch, absent in absent_fdi.items():
        arch_teeth = [tooth for tooth in teeth if tooth["arch"] == arch and tooth["status"] not in ("missing", "excluded_fragment")]
        if len(arch_teeth) + len(absent) > 16:
            findings.append({
                "code": "tooth_count_exceeds_available_fdi_positions",
                "arch": arch,
                "segmented_instances": len(arch_teeth),
                "confirmed_absent_positions": len(absent),
                "available_positions": 16 - len(absent),
            })
        for tooth in arch_teeth:
            if tooth.get("fdi") in absent:
                findings.append({
                    "code": "confirmed_absent_position_assigned_to_tooth",
                    "arch": arch,
                    "fdi": tooth["fdi"],
                    "tooth_instance_id": tooth["tooth_instance_id"],
                })
    return findings


def run_checks(
    contexts: dict[str, dict[str, Any]],
    teeth: list[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic pre-acceptance checks; returns (checks, blockers)."""
    blockers: list[dict[str, Any]] = []

    def check(check_id: str, found: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        blockers.extend(found)
        return {"id": check_id, "passed": not found, **extra}

    checks = []
    checks.append(
        check(
            "case_current",
            [
                {"code": problem, "arch": arch}
                for arch, ctx in contexts.items()
                for problem in ctx["problems"]
            ]
            + ([{"code": "no_arches"}] if not contexts else []),
        )
    )
    checks.append(
        check(
            "teeth_present",
            [{"code": "no_teeth", "arch": arch} for arch, ctx in contexts.items() if not ctx["teeth"]],
        )
    )
    checks.append(
        check(
            "every_tooth_resolved",
            [
                {"code": "unresolved_review", "tooth_instance_id": t["tooth_instance_id"], "arch": t["arch"]}
                for t in teeth
                if t["status"] in ("requires_review", "not_available")
            ],
        )
    )
    checks.append(
        check(
            "fdi_valid_for_arch",
            [
                {"code": "invalid_fdi", "tooth_instance_id": t["tooth_instance_id"], "fdi": t["fdi"]}
                for t in teeth
                if t["fdi"] is not None and not is_fdi_for_arch(t["fdi"], t["arch"])
            ],
        )
    )
    holders: dict[int, list[str]] = {}
    for t in teeth:
        if t["fdi"] is not None:
            holders.setdefault(t["fdi"], []).append(t["tooth_instance_id"])
    checks.append(
        check(
            "no_duplicate_fdi",
            [
                {"code": "duplicate_fdi", "fdi": fdi, "tooth_instance_ids": ids}
                for fdi, ids in sorted(holders.items())
                if len(ids) > 1
            ],
        )
    )
    checks.append(
        check(
            "arch_consistency",
            [
                {"code": "arch_mismatch", "tooth_instance_id": t["tooth_instance_id"], "arch": t["arch"]}
                for arch, ctx in contexts.items()
                for t in ctx["teeth"]
                if t["arch"] != arch or _tooth_instance_arch(t["tooth_instance_id"]) != arch
            ],
        )
    )
    ordering: list[dict[str, Any]] = []
    checkable = True
    for arch, ctx in contexts.items():
        numbered = [
            t
            for t in teeth
            if t["arch"] == arch and t["fdi"] is not None and is_fdi_for_arch(t["fdi"], arch)
        ]
        if any(t["sequence_index"] is None for t in numbered):
            checkable = False
            continue
        numbered.sort(key=lambda t: t["sequence_index"])
        for before, after in zip(numbered, numbered[1:]):
            if arch_ordinal(before["fdi"], arch) >= arch_ordinal(after["fdi"], arch):
                ordering.append(
                    {
                        "code": "ordering_conflict",
                        "arch": arch,
                        "tooth_instance_ids": [before["tooth_instance_id"], after["tooth_instance_id"]],
                        "fdi": [before["fdi"], after["fdi"]],
                    }
                )
    checks.append(check("ordering_consistent", ordering, checkable=checkable))
    known = {t["tooth_instance_id"] for t in teeth}
    checks.append(
        check(
            "decisions_bound",
            [
                {"code": "orphan_decision", "tooth_instance_id": tooth_id}
                for tooth_id in sorted(decisions)
                if tooth_id not in known
            ],
        )
    )
    # Optional geometry report. It is not part of review_sha256. Hard failures use the
    # existing gate. Suspicious findings stay visible and do not rewrite tooth status.
    isolation_failures: list[dict[str, Any]] = []
    isolation_review: list[dict[str, Any]] = []
    isolation_reports: dict[str, Any] = {}
    for arch, ctx in contexts.items():
        report = ctx.get("tooth_isolation")
        if not isinstance(report, dict):
            continue
        isolation_reports[arch] = {
            "algorithm": report.get("algorithm"),
            "algorithm_version": report.get("algorithm_version"),
            "status": report.get("status"),
            "source_upload_sha256": report.get("source_upload_sha256"),
            "segmentation_artifact_sha256": report.get("segmentation_artifact_sha256"),
        }
        for item in report.get("hard_failures") or []:
            if isinstance(item, dict):
                isolation_failures.append({**item, "arch": item.get("arch") or arch})
        for item in report.get("review_findings") or []:
            if isinstance(item, dict):
                isolation_review.append({**item, "arch": item.get("arch") or arch})
    if isolation_reports:
        checks.append(
            check(
                "tooth_isolation",
                isolation_failures,
                review_required=isolation_review,
                reports=isolation_reports,
                clinical_validation="NOT_ESTABLISHED",
            )
        )
    return checks, blockers


def _summary(teeth: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for t in teeth:
        row = summary.setdefault(
            t["arch"],
            {
                "total": 0,
                "numbered": 0,
                "verified": 0,
                "requires_review": 0,
                "not_available": 0,
                "doctor_override": 0,
                "doctor_confirmed": 0,
                "missing": 0,
                "excluded_fragment": 0,
            },
        )
        if t["status"] != "excluded_fragment":
            row["total"] += 1
        row[t["status"]] += 1
        if t["fdi"] is not None:
            row["numbered"] += 1
    return summary


def review_sha256(
    bindings: dict[str, Any],
    teeth: list[dict[str, Any]],
    absent_fdi: dict[str, list[int]] | None = None,
    crown_bindings: dict[str, Any] | None = None,
) -> str:
    """Content hash of what the doctor sees: the bound case and every tooth's effective state.

    Historical reviews pass no ``crown_bindings``. The payload is then exactly the
    bindings and tooth decisions. New keep-all runs add ``verify_review_crown_binding/v2``.
    """
    payload = {
        "bindings": bindings,
        "teeth": [
            {
                "tooth_instance_id": t["tooth_instance_id"],
                "status": t["status"],
                "fdi": t["fdi"],
                "proposed_fdi": t["proposed_fdi"],
            }
            for t in teeth
        ],
    }
    if absent_fdi:
        payload["absent_fdi"] = {
            arch: sorted(set(numbers))
            for arch, numbers in absent_fdi.items()
            if numbers
        }
    if crown_bindings:
        payload["crown_bindings"] = crown_bindings
        payload["review_integrity"] = "verify_review_crown_binding/v2"
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _crown_bindings(contexts: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    found = {
        arch: ctx["crown_binding"]
        for arch, ctx in contexts.items()
        if isinstance(ctx.get("crown_binding"), dict)
    }
    return found or None


def build_view(
    case_id: str, contexts: dict[str, dict[str, Any]], record: dict[str, Any] | None
) -> dict[str, Any]:
    bindings = _bindings(contexts)
    current_case = all(not ctx["problems"] for ctx in contexts.values()) and bool(contexts)
    invalidated = record is not None and record.get("bindings") != bindings
    decisions = {} if record is None or invalidated else dict(record.get("decisions") or {})
    teeth = effective_teeth(contexts, decisions)
    absent_fdi_record = {} if record is None or invalidated else dict(record.get("absent_fdi") or {})
    from app.confirmed_absence import current as current_confirmed_absence

    # Scan-bound doctor observations remain current when only the rebuild changes.
    # The separate record is ignored automatically if source or labels change.
    for arch, numbers in current_confirmed_absence(case_id, contexts).items():
        absent_fdi_record[arch] = numbers
    absent_fdi = {
        arch: sorted({int(value) for value in numbers if isinstance(value, int) and not isinstance(value, bool)})
        for arch, numbers in absent_fdi_record.items()
        if isinstance(numbers, list)
    }
    teeth = _with_confirmed_empty_positions(teeth, absent_fdi)
    from app.confirmed_dentition import apply as apply_confirmed_dentition, current as current_dentition

    dentition = current_dentition(case_id, contexts)
    teeth = apply_confirmed_dentition(teeth, dentition)
    checks, blockers = run_checks(contexts, teeth, decisions)
    absence_findings = _absence_consistency_findings(teeth, absent_fdi)
    if absent_fdi:
        checks.append({"id": "confirmed_absence_consistency", "passed": not absence_findings,
                       "review_required": absence_findings})
        blockers.extend(absence_findings)
    digest = review_sha256(bindings, teeth, absent_fdi, _crown_bindings(contexts))
    acceptance = None if record is None or invalidated else record.get("acceptance")
    if acceptance is not None and acceptance.get("review_sha256") != digest:
        acceptance = None
    if not current_case:
        state = "unavailable"
        acceptance = None
    elif acceptance is not None:
        state = "accepted"
    else:
        state = "open"
    return {
        "schema": SCHEMA,
        "case_id": case_id,
        "state": state,
        "problems": [{"arch": arch, "code": p} for arch, ctx in contexts.items() for p in ctx["problems"]],
        "previous_review_invalidated": bool(invalidated),
        "bindings": bindings,
        "teeth": teeth if current_case else [],
        "absent_fdi": absent_fdi,
        "summary": _summary(teeth) if current_case else {},
        "checks": checks,
        "gate": {"passed": not blockers, "blockers": blockers},
        "review_sha256": digest,
        "acceptance": acceptance,
        "updated_at": None if record is None or invalidated else record.get("updated_at"),
        "clinical_validation": "NOT_ESTABLISHED",
    }


# -------------------------------------------------------------------------------------- operations


def get_review(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return build_view(case_id, contexts, _load(case_id))


def _require_current(contexts: dict[str, dict[str, Any]]) -> None:
    if not contexts or any(ctx["problems"] for ctx in contexts.values()):
        raise ReviewError(
            "case_not_current", 409, "The rebuilt model or tooth numbering is not current."
        )


def _current_record(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    bindings = _bindings(contexts)
    record = _load(case_id)
    if record is not None and record.get("bindings") != bindings:
        _supersede(case_id, record)
        record = None
    return record or _new_record(case_id, bindings)


def set_decision(
    case_id: str,
    contexts: dict[str, dict[str, Any]],
    tooth_instance_id: str,
    decision: str,
    fdi: Any = None,
) -> dict[str, Any]:
    """Store, clear (``"clear"``) or undo (``"undo"``) one doctor decision; voids any acceptance.

    ``"undo"`` restores the doctor's previous state for the tooth (which may be no decision).
    """
    _require_current(contexts)
    if decision not in (*DECISIONS, "clear", "undo"):
        raise ReviewError("invalid_decision", 400, f"Unknown decision {decision!r}.")
    with _LOCK:
        record = _current_record(case_id, contexts)
        decisions = dict(record.get("decisions") or {})
        teeth = {t["tooth_instance_id"]: t for t in effective_teeth(contexts, decisions)}
        tooth = teeth.get(tooth_instance_id)
        if tooth is None:
            raise ReviewError("tooth_not_found", 404, "Tooth is not part of the current case.")
        arch = tooth["arch"]
        candidate = tooth["model_proposed"]["fdi_candidate"]
        history = {key: list(value) for key, value in (record.get("history") or {}).items()}
        stack = history.get(tooth_instance_id, [])
        previous = decisions.get(tooth_instance_id)
        restored: dict[str, Any] | None = None
        if decision == "undo":
            if not stack and previous is None:
                raise ReviewError("nothing_to_undo", 409, "There is no change to undo for this tooth.")
            restored = stack.pop() if stack else None
            fdi = restored.get("fdi") if restored and restored.get("decision") != "missing" else None
        elif decision == "doctor_override":
            if not is_fdi_for_arch(fdi, arch):
                raise ReviewError("invalid_fdi", 400, f"{fdi!r} is not a valid {arch} tooth number.")
        elif decision == "doctor_confirmed":
            if tooth["model_proposed"]["identity_state"] != "requires_review" or not is_fdi_for_arch(
                candidate, arch
            ):
                raise ReviewError(
                    "nothing_to_confirm", 409, "This tooth has no proposed number to confirm."
                )
            fdi = candidate
        else:
            fdi = None
        if fdi is not None:
            holder = next(
                (
                    other
                    for other in teeth.values()
                    if other["tooth_instance_id"] != tooth_instance_id and other["fdi"] == fdi
                ),
                None,
            )
            if holder is not None:
                raise ReviewError(
                    "duplicate_fdi",
                    409,
                    f"Tooth {fdi} is already assigned to another tooth.",
                )
        now = _now()
        if decision != "undo":
            stack = [*stack, previous][-HISTORY_LIMIT:]
        if decision == "undo" and restored is not None:
            decisions[tooth_instance_id] = restored
        elif decision in ("undo", "clear"):
            decisions.pop(tooth_instance_id, None)
        else:
            decisions[tooth_instance_id] = {
                "tooth_instance_id": tooth_instance_id,
                "arch": arch,
                "decision": decision,
                "fdi": fdi,
                "model_proposed": tooth["model_proposed"],
                "decided_at": now,
                "author": "doctor",
                "provenance": {
                    "source": "verify_teeth_review",
                    "method": METHOD,
                    "method_version": METHOD_VERSION,
                    "bound_identity_artifact_sha256": contexts[arch]["binding"][
                        "identity_artifact_sha256"
                    ],
                },
            }
        history[tooth_instance_id] = stack
        events = list(record.get("events") or [])
        current = decisions.get(tooth_instance_id)
        events.append(
            {
                "at": now,
                "action": decision if decision in ("clear", "undo") else "set",
                "tooth_instance_id": tooth_instance_id,
                "decision": current["decision"] if current else None,
                "fdi": fdi,
                "previous": previous,
                "author": "doctor",
            }
        )
        if record.get("acceptance") is not None:
            events.append({"at": now, "action": "acceptance_revoked", "author": "doctor"})
        record.update(
            {
                "decisions": decisions,
                "history": history,
                "events": events,
                "acceptance": None,
                "updated_at": now,
            }
        )
        _write(case_id, record)
        return build_view(case_id, contexts, record)


def set_absent_fdi(
    case_id: str,
    contexts: dict[str, dict[str, Any]],
    arch: str,
    fdi: Any,
    action: str,
    confirm_tooth_instance_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Record an absent FDI position and, when explicitly requested, confirm its linked proposals."""
    _require_current(contexts)
    if arch not in ("upper", "lower"):
        raise ReviewError("invalid_arch", 400, "Missing FDI position requires an upper or lower arch.")
    if action not in ("set", "clear"):
        raise ReviewError("invalid_missing_action", 400, "Missing FDI action must be set or clear.")
    if not is_fdi_for_arch(fdi, arch):
        raise ReviewError("invalid_fdi", 400, f"{fdi!r} is not a valid {arch} tooth number.")
    confirm_ids = confirm_tooth_instance_ids or []
    if confirm_ids and (arch != "lower" or fdi != 35 or action != "set"):
        raise ReviewError(
            "invalid_confirmation_targets",
            400,
            "Batch tooth confirmation is only available when confirming lower FDI 35 missing.",
        )
    with _LOCK:
        record = _current_record(case_id, contexts)
        decisions = dict(record.get("decisions") or {})
        teeth = effective_teeth(contexts, decisions)
        if any(tooth.get("fdi") == fdi for tooth in teeth if tooth.get("arch") == arch):
            raise ReviewError("absent_fdi_is_tooth", 409, "That FDI position already belongs to a tooth.")
        if confirm_ids:
            if len(confirm_ids) != 3 or len(set(confirm_ids)) != 3:
                raise ReviewError(
                    "invalid_confirmation_targets",
                    409,
                    "The current 46–48 proposals changed. Refresh the numbering and try again.",
                )
            effective_by_id = {tooth["tooth_instance_id"]: tooth for tooth in teeth}
            target_teeth = [effective_by_id.get(tooth_id) for tooth_id in confirm_ids]
            if any(
                tooth is None
                or tooth["arch"] != "lower"
                or tooth["status"] != "requires_review"
                or tooth["model_proposed"]["identity_state"] != "requires_review"
                or tooth["model_proposed"]["fdi_candidate"] not in (46, 47, 48)
                for tooth in target_teeth
            ) or {tooth["model_proposed"]["fdi_candidate"] for tooth in target_teeth if tooth} != {
                46,
                47,
                48,
            }:
                raise ReviewError(
                    "invalid_confirmation_targets",
                    409,
                    "The current 46–48 proposals changed. Refresh the numbering and try again.",
                )
            target_ids = set(confirm_ids)
            if any(
                tooth["fdi"] in (46, 47, 48) and tooth["tooth_instance_id"] not in target_ids
                for tooth in teeth
            ):
                raise ReviewError(
                    "invalid_confirmation_targets",
                    409,
                    "A proposed 46–48 number is already assigned to another tooth.",
                )
            if any(tooth["sequence_index"] is None for tooth in target_teeth):
                raise ReviewError(
                    "invalid_confirmation_targets",
                    409,
                    "The 46–48 proposals do not follow the current lower-arch sequence.",
                )
            sequence_order = sorted(target_teeth, key=lambda tooth: tooth["sequence_index"])
            if any(
                arch_ordinal(before["model_proposed"]["fdi_candidate"], "lower")
                >= arch_ordinal(after["model_proposed"]["fdi_candidate"], "lower")
                for before, after in zip(sequence_order, sequence_order[1:])
            ):
                raise ReviewError(
                    "invalid_confirmation_targets",
                    409,
                    "The 46–48 proposals do not follow the current lower-arch sequence.",
                )
        else:
            target_teeth = []
        absent = dict(record.get("absent_fdi") or {})
        numbers = {int(value) for value in absent.get(arch, []) if isinstance(value, int)}
        if action == "set":
            numbers.add(int(fdi))
        else:
            numbers.discard(int(fdi))
        if numbers:
            absent[arch] = sorted(numbers)
        else:
            absent.pop(arch, None)
        now = _now()
        events = list(record.get("events") or [])
        events.append({
            "at": now,
            "action": "missing_fdi_set" if action == "set" else "missing_fdi_clear",
            "arch": arch,
            "fdi": int(fdi),
            "author": "doctor",
        })
        history = {key: list(value) for key, value in (record.get("history") or {}).items()}
        for tooth in target_teeth:
            tooth_id = tooth["tooth_instance_id"]
            previous = decisions.get(tooth_id)
            history[tooth_id] = [*history.get(tooth_id, []), previous][-HISTORY_LIMIT:]
            candidate = tooth["model_proposed"]["fdi_candidate"]
            decisions[tooth_id] = {
                "tooth_instance_id": tooth_id,
                "arch": "lower",
                "decision": "doctor_confirmed",
                "fdi": candidate,
                "model_proposed": tooth["model_proposed"],
                "decided_at": now,
                "author": "doctor",
                "provenance": {
                    "source": "verify_teeth_review",
                    "method": METHOD,
                    "method_version": METHOD_VERSION,
                    "bound_identity_artifact_sha256": contexts["lower"]["binding"][
                        "identity_artifact_sha256"
                    ],
                    "confirmation_context": {"absent_fdi": 35},
                },
            }
            events.append({
                "at": now,
                "action": "set",
                "tooth_instance_id": tooth_id,
                "decision": "doctor_confirmed",
                "fdi": candidate,
                "previous": previous,
                "confirmation_context": {"arch": "lower", "absent_fdi": 35},
                "author": "doctor",
            })
        if record.get("acceptance") is not None:
            events.append({"at": now, "action": "acceptance_revoked", "author": "doctor"})
        record.update({
            "absent_fdi": absent,
            "decisions": decisions,
            "history": history,
            "events": events,
            "acceptance": None,
            "updated_at": now,
        })
        _write(case_id, record)
        return build_view(case_id, contexts, record)


def accept(
    case_id: str, contexts: dict[str, dict[str, Any]], expected_review_sha256: str | None
) -> dict[str, Any]:
    """Persist the doctor's acceptance when every deterministic check passes."""
    _require_current(contexts)
    with _LOCK:
        record = _current_record(case_id, contexts)
        view = build_view(case_id, contexts, record)
        if expected_review_sha256 and expected_review_sha256 != view["review_sha256"]:
            raise ReviewError(
                "review_changed", 409, "The review changed since it was displayed. Reload and review."
            )
        if not view["gate"]["passed"]:
            raise ReviewError("gate_blocked", 409, "Resolve the open review items before accepting.")
        if view["state"] == "accepted":
            return view
        now = _now()
        record["acceptance"] = {
            "accepted_at": now,
            "author": "doctor",
            "review_sha256": view["review_sha256"],
            "bindings": view["bindings"],
            "teeth": [
                {
                    "tooth_instance_id": t["tooth_instance_id"],
                    "arch": t["arch"],
                    "status": t["status"],
                    "fdi": t["fdi"],
                    "model_proposed": t["model_proposed"],
                    "decision": t["decision"],
                }
                for t in view["teeth"]
            ],
            "summary": view["summary"],
            "checks": view["checks"],
            "statement": ACCEPTANCE_STATEMENT,
            "clinical_validation": "NOT_ESTABLISHED",
            "provenance": {
                "method": METHOD,
                "method_version": METHOD_VERSION,
                "arches": {
                    arch: {
                        **ctx["binding"],
                        "identity_resolver_version": ctx["resolver_version"],
                        "reconstruction": ctx["reconstruction"],
                    }
                    for arch, ctx in contexts.items()
                },
            },
        }
        record["events"] = [*(record.get("events") or []), {"at": now, "action": "accepted", "author": "doctor"}]
        record["updated_at"] = now
        _write(case_id, record)
        return build_view(case_id, contexts, record)


def automatic_draft_state(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A planning-only state bound to current segmentation and identity artifacts.

    Reconstruction validity is not required. The result is explicitly an automatic
    draft, never a doctor acceptance.
    """
    if not contexts:
        raise ReviewError("no_arches", 409, "No analyzed arches are available.")
    available = {
        arch: ctx for arch, ctx in contexts.items()
        if not ctx.get("problems")
        and ctx.get("teeth")
        and ctx.get("binding", {}).get("source_scan_sha256")
        and ctx.get("binding", {}).get("segmentation_artifact_sha256")
        and ctx.get("binding", {}).get("identity_artifact_sha256")
    }
    if not available:
        raise ReviewError("screen2_not_ready", 409, "Completed identity artifacts are unavailable.")
    from app.confirmed_absence import current as current_confirmed_absence

    teeth = effective_teeth(dict(available), {})
    bindings = _bindings(dict(available))
    absent_fdi = current_confirmed_absence(case_id, available)
    teeth = _with_confirmed_empty_positions(teeth, absent_fdi)
    from app.confirmed_dentition import apply as apply_confirmed_dentition, current as current_dentition

    dentition = current_dentition(case_id, available)
    teeth = apply_confirmed_dentition(teeth, dentition)
    absence_findings = _absence_consistency_findings(teeth, absent_fdi)
    size_findings = [
        finding for context in available.values()
        for finding in context.get("segmentation_size_findings") or []
        if finding.get("tooth_ref") != (dentition.get(finding.get("arch")) or {}).get("excluded_tooth_ref")
    ]
    digest = review_sha256(bindings, teeth, absent_fdi, _crown_bindings(dict(available)))
    return {
        "schema": SCHEMA,
        "case_id": case_id,
        "review_sha256": digest,
        "acceptance": None,
        "teeth": teeth,
        "absent_fdi": absent_fdi,
        "excluded_tooth_refs": {arch: entry["excluded_tooth_ref"] for arch, entry in dentition.items()},
        "review_required": [*absence_findings, *size_findings],
        "summary": _summary(teeth),
        "bindings": bindings,
        "clinical_validation": "NOT_ESTABLISHED",
        "state": "open",
        "planning_ready": True,
    }


def accepted_state(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The accepted Screen 2 state for Screen 3; only when it is current."""
    view = get_review(case_id, contexts)
    if view["state"] != "accepted":
        raise ReviewError("not_accepted", 409, "Verify Teeth has not been accepted for this case.")
    return {
        "schema": SCHEMA,
        "case_id": case_id,
        "review_sha256": view["review_sha256"],
        "acceptance": view["acceptance"],
        "teeth": view["teeth"],
        "summary": view["summary"],
        "bindings": view["bindings"],
        "absent_fdi": view["absent_fdi"],
        "clinical_validation": "NOT_ESTABLISHED",
    }
