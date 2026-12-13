"""Persisted Screen 2 segmentation run record (workflow state, not clinical truth).

The pipeline POST stores its own response per arch, bound to the SHA-256 of the uploaded mesh it
segmented. Refresh / reopen reads the record back instead of re-running segmentation; a record
whose source SHA no longer matches the current upload is reported as ``stale`` and never served.

Nothing here edits the segmentation output. The stored ``result`` is the exact response the
pipeline returned. Segmentation does not consume doctor markers, so every record states
``markers_required = false`` and ``markers_consumed_by_segmentation = false``.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from domain.resource_paths import rebase_resource_references
from engines.segmentation.keep_all_crowns import REPRESENTATION_SCHEMA, representation_errors

from app.reconstruction_store import reconstruction_root

RUN_SCHEMA = "screen2_segmentation_run/v1"
RUN_SCHEMA_V2 = "screen2_segmentation_run/v2"
ACCEPTED_SCHEMAS = frozenset({RUN_SCHEMA, RUN_SCHEMA_V2})
_FAILED_STATES = frozenset({"segmentation_failed", "model_unavailable", "blocked_by_environment"})


def store_dir(case_id: str) -> Path:
    path = reconstruction_root().parent / "segmentation_runs" / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(case_id: str, arch: str) -> Path:
    return store_dir(case_id) / f"{arch}.run.json.gz"


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def run_state(result: dict[str, Any]) -> str:
    """``ready`` only when the pipeline returned real tooth instances; otherwise ``failed``.

    Mirrors the Doctor client's fail-closed rule (segmentationRunOutcome.archFailed).
    """
    if str(result.get("state", "")) in _FAILED_STATES:
        return "failed"
    if result.get("segmentation_truth_state") == "failed":
        return "failed"
    if not (result.get("tooth_instances") or []):
        return "failed"
    return "ready"


def record_run(case_id: str, arch: str, source_sha256: str, result: dict[str, Any]) -> dict[str, Any]:
    """Persist a historical-representation run. New keep-all runs use ``record_keep_all_run``."""
    return _write_record(case_id, arch, source_sha256, result, schema=RUN_SCHEMA, crown_representation=None)


def record_keep_all_run(
    case_id: str,
    arch: str,
    source_sha256: str,
    result: dict[str, Any],
    crown_representation: dict[str, Any],
) -> dict[str, Any]:
    """Persist a new run whose crowns are the keep-all meshes.

    Refuses to write when the representation is missing, the wrong schema, or
    does not match the tooth meshes. It does not fall back to schema v1.
    """
    stored = {key: value for key, value in result.items() if key != "crown_representation"}
    errors = representation_errors(stored.get("tooth_instances") or [], crown_representation)
    if crown_representation.get("schema") != REPRESENTATION_SCHEMA or errors:
        raise ValueError("keep-all crown representation does not match the tooth meshes")
    if crown_representation.get("source_upload_sha256") != source_sha256:
        raise ValueError("keep-all crown representation is not bound to this upload")
    return _write_record(
        case_id,
        arch,
        source_sha256,
        stored,
        schema=RUN_SCHEMA_V2,
        crown_representation=crown_representation,
    )


def _write_record(
    case_id: str,
    arch: str,
    source_sha256: str,
    result: dict[str, Any],
    *,
    schema: str,
    crown_representation: dict[str, Any] | None,
) -> dict[str, Any]:
    record = {
        "schema": schema,
        "case_id": case_id,
        "arch": arch,
        "source_mesh_sha256": source_sha256,
        "state": run_state(result),
        "completed_at": datetime.now(UTC).isoformat(),
        "markers_required": False,
        "markers_consumed_by_segmentation": False,
        "result": result,
    }
    if crown_representation is not None:
        record["crown_representation"] = crown_representation
    path = _record_path(case_id, arch)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(record, handle, separators=(",", ":"), default=_jsonable)
    tmp.replace(path)
    return record


def load_run(case_id: str, arch: str, current_source_sha256: str | None) -> dict[str, Any]:
    """Return ``{"state": "none" | "stale" | "ready" | "failed", ...}`` for the current upload."""
    path = _record_path(case_id, arch)
    base = {
        "arch": arch,
        "markers_required": False,
        "markers_consumed_by_segmentation": False,
    }
    if not path.is_file():
        return {**base, "state": "none", "result": None}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            record = rebase_resource_references(json.load(handle))
    except (OSError, ValueError):
        return {**base, "state": "none", "result": None}
    if record.get("schema") not in ACCEPTED_SCHEMAS:
        return {**base, "state": "none", "result": None}
    recorded_sha = record.get("source_mesh_sha256")
    if not current_source_sha256 or recorded_sha != current_source_sha256:
        return {**base, "state": "stale", "source_mesh_sha256": recorded_sha, "result": None}
    loaded = {
        **base,
        "state": record.get("state", "failed"),
        "schema": record.get("schema"),
        "source_mesh_sha256": recorded_sha,
        "completed_at": record.get("completed_at"),
        "result": record.get("result"),
    }
    if record.get("schema") == RUN_SCHEMA_V2:
        loaded["crown_representation"] = record.get("crown_representation")
    return loaded


def clear_runs(case_id: str) -> None:
    for pattern in ("*.run.json.gz", "*.identity.json.gz"):
        for path in store_dir(case_id).glob(pattern):
            path.unlink(missing_ok=True)
