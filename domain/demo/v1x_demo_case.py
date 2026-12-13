"""Authoritative V1-X doctor-demo case registry.

The live dual-arch demo case is distinct from the historical FV-03.2 sealed
upper inventory case. This module records that freeze without copying case
state into a second store.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from domain.resource_paths import rebase_resource_references, resource_path

# Frozen V1-X doctor-demo case (real 14+14 validated ToothInstanceNet path).
V1X_DEMO_CASE_ID = "b44f35b5-8241-4e5a-a5e0-9c956509db37"

# Historical sealed inventory (FV-03.2 upper). Preserved; not the V1-X demo case.
V1X_HISTORICAL_SEALED_CASE_ID = "b48f1546-58db-4b7b-b74d-6e9ecba29ade"
V1X_HISTORICAL_SEALED_RUN_ID = "fv032-a100-d2d02d948a706e2b"

ENV_DEMO_CASE_ID = "ALIGNERSTUDIO_V1X_DEMO_CASE_ID"
ENV_CASE_STORE = "ALIGNERSTUDIO_CASE_STORE"


def resolve_v1x_demo_case_id() -> str:
    """Return the authoritative V1-X demo case id (env override, else freeze)."""
    override = str(os.environ.get(ENV_DEMO_CASE_ID) or "").strip()
    return override or V1X_DEMO_CASE_ID


def default_demo_case_store_path() -> Path:
    configured = str(os.environ.get(ENV_CASE_STORE) or "").strip()
    if configured:
        return Path(configured)
    return resource_path("fixtures", "verified_segmentation_demo", "cases.json")


def _case_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("cases"), list):
            return [item for item in payload["cases"] if isinstance(item, dict)]
        if all(isinstance(value, dict) for value in payload.values()):
            # id -> case mapping
            rows = []
            for key, value in payload.items():
                if not isinstance(value, dict):
                    continue
                row = dict(value)
                row.setdefault("id", key)
                rows.append(row)
            return rows
    return []


def load_case_store(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return _case_rows(rebase_resource_references(json.loads(path.read_text(encoding="utf-8"))))


def demo_case_in_store(
    *,
    case_id: str | None = None,
    store_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return the demo case row when present in the configured case store."""
    wanted = case_id or resolve_v1x_demo_case_id()
    path = store_path or default_demo_case_store_path()
    for row in load_case_store(path):
        if str(row.get("id") or "") == wanted:
            return row
    return None


def assert_v1x_demo_case_resolves(
    *,
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Raise if the authoritative V1-X demo case is missing from the demo store."""
    path = store_path or default_demo_case_store_path()
    case_id = resolve_v1x_demo_case_id()
    found = demo_case_in_store(case_id=case_id, store_path=path)
    if found is None:
        raise FileNotFoundError(
            f"V1-X demo case {case_id} is not present in case store {path}"
        )
    return found
