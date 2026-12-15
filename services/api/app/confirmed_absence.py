"""Doctor-confirmed empty FDI positions bound to the analyzed scan, independent of rebuild.

This record describes an empty chart position, not a missing segmented tooth instance.
It survives a rebuild of the same segmentation and is ignored after a scan or label change.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from typing import Any

from app.reconstruction_store import reconstruction_root

SCHEMA = "confirmed_fdi_absence/v1"
_LOCK = threading.Lock()


def _path(case_id: str):
    return reconstruction_root().parent / "confirmed_fdi_absence" / case_id / "record.json"


def _binding(contexts: dict[str, dict[str, Any]]) -> dict[str, dict[str, str | None]]:
    return {
        arch: {
            "source_scan_sha256": context["binding"].get("source_scan_sha256"),
            "segmentation_artifact_sha256": context["binding"].get("segmentation_artifact_sha256"),
        }
        for arch, context in contexts.items()
    }


def current(case_id: str, contexts: dict[str, dict[str, Any]]) -> dict[str, list[int]]:
    path = _path(case_id)
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if record.get("schema") != SCHEMA or record.get("case_id") != case_id:
        return {}
    bindings = _binding(contexts)
    return {
        arch: sorted({number for number in values if isinstance(number, int) and not isinstance(number, bool)})
        for arch, values in (record.get("absent_fdi") or {}).items()
        if arch in bindings and record.get("bindings", {}).get(arch) == bindings[arch]
        and isinstance(values, list)
    }


def set_position(
    case_id: str,
    contexts: dict[str, dict[str, Any]],
    arch: str,
    fdi: int,
    action: str,
) -> dict[str, list[int]]:
    from app.verify_review import ReviewError, effective_teeth, is_fdi_for_arch

    if arch not in contexts or contexts[arch].get("problems"):
        raise ReviewError("segmentation_not_current", 409, "Current segmentation is required.")
    if not is_fdi_for_arch(fdi, arch):
        raise ReviewError("invalid_fdi", 400, "Invalid FDI position for this arch.")
    if action not in ("set", "clear"):
        raise ReviewError("invalid_missing_action", 400, "Action must be set or clear.")
    if action == "set" and any(
        tooth["arch"] == arch and tooth["fdi"] == fdi
        for tooth in effective_teeth(contexts, {})
    ):
        raise ReviewError("absent_fdi_is_tooth", 409, "A verified tooth occupies that FDI position.")
    with _LOCK:
        path = _path(case_id)
        try:
            previous = json.loads(path.read_text()) if path.is_file() else {}
        except (OSError, ValueError):
            previous = {}
        existing = current(case_id, contexts)
        positions = set(existing.get(arch, []))
        if action == "set":
            positions.add(fdi)
        else:
            positions.discard(fdi)
        if positions:
            existing[arch] = sorted(positions)
        else:
            existing.pop(arch, None)
        now = datetime.now(UTC).isoformat()
        history = previous.get("events") if previous.get("schema") == SCHEMA else []
        record = {
            "schema": SCHEMA,
            "case_id": case_id,
            "bindings": _binding(contexts),
            "absent_fdi": existing,
            "events": [*(history or []), {"at": now, "arch": arch, "fdi": fdi, "action": action, "author": "doctor"}],
            "updated_at": now,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True))
        temporary.replace(path)
        return existing
