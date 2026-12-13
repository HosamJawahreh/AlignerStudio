from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from domain.license.offline_license import LicenseError, LicensePayload, verify_license

LICENSE_FILE_ENV = "ALIGNERSTUDIO_LICENSE_FILE"
PUBLIC_KEY_ENV = "ALIGNERSTUDIO_LICENSE_PUBLIC_KEY"


def default_license_path() -> Path:
    override = os.getenv(LICENSE_FILE_ENV)
    if override:
        return Path(override).expanduser()
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "AlignerStudio" / "license.json"
    return Path.home() / ".alignerstudio" / "license.json"


def public_key_pem() -> bytes:
    value = os.getenv(PUBLIC_KEY_ENV)
    if not value:
        raise LicenseError(
            "license_public_key_unavailable",
            "License public key is not configured.",
        )
    path = Path(value).expanduser()
    if path.is_file():
        return path.read_bytes()
    return value.encode("utf-8")


def load_license_envelope(path: Path | None = None) -> Mapping[str, Any] | None:
    license_path = path or default_license_path()
    if not license_path.is_file():
        return None
    try:
        value = json.loads(license_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LicenseError("license_file_invalid", "Installed license file is unreadable.") from exc
    if not isinstance(value, dict):
        raise LicenseError("license_file_invalid", "Installed license file is invalid.")
    return value


def verify_installed_license(
    path: Path | None = None,
) -> tuple[LicensePayload | None, dict[str, Any]]:
    try:
        envelope = load_license_envelope(path)
        if envelope is None:
            return None, {
                "authorized": False,
                "reason": "license_not_installed",
                "message": "No offline license is installed.",
            }
        payload = verify_license(envelope, public_key_pem())
        if "export" not in payload.features:
            return payload, {
                "authorized": False,
                "reason": "license_feature_unavailable",
                "message": "The installed license does not include export.",
            }
        return payload, {
            "authorized": True,
            "reason": None,
            "message": "Offline license is valid for this device.",
        }
    except LicenseError as exc:
        return None, {
            "authorized": False,
            "reason": exc.code,
            "message": exc.message,
        }


def activate_license(envelope: Mapping[str, Any], path: Path | None = None) -> LicensePayload:
    payload = verify_license(envelope, public_key_pem())
    license_path = path or default_license_path()
    license_path.parent.mkdir(parents=True, exist_ok=True)
    license_path.write_text(
        json.dumps(dict(envelope), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload
