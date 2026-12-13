"""Application configuration for the API service."""

from __future__ import annotations

import os
from pathlib import Path

from domain.resource_paths import resource_path


def _configured_path(name: str, default: Path) -> Path:
    configured = str(os.environ.get(name) or "").strip()
    return Path(configured).expanduser().resolve() if configured else default


UPLOAD_DIR = _configured_path("ALIGNERSTUDIO_UPLOAD_DIR", resource_path("data", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CASE_STORE_PATH = _configured_path(
    "ALIGNERSTUDIO_CASE_STORE", UPLOAD_DIR.parent / "cases.json"
)
TREATMENT_SESSION_DIR = _configured_path(
    "ALIGNERSTUDIO_TREATMENT_SESSION_DIR", UPLOAD_DIR.parent / "treatment_sessions"
)
TREATMENT_SESSION_DIR.mkdir(parents=True, exist_ok=True)
