"""Offline device-bound license verification.

This module verifies licenses only. Private signing keys belong to the separate
license generator and must never be packaged in the application runtime.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

LICENSE_SCHEMA = "alignerstudio-license/1"


class LicenseError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class LicensePayload:
    license_id: str
    device_id: str
    issued_at: str
    expires_at: str
    features: tuple[str, ...]

    def canonical(self) -> dict[str, Any]:
        return {
            "schema": LICENSE_SCHEMA,
            "license_id": self.license_id,
            "device_id": self.device_id,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "features": list(self.features),
        }


def canonical_license_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LicenseError(
            "license_payload_invalid",
            "License payload is not canonical JSON.",
        ) from exc


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise LicenseError("license_payload_invalid", f"License {field} is missing.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise LicenseError("license_payload_invalid", f"License {field} is invalid.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def current_device_id() -> str:
    """Return a stable, privacy-preserving SHA-256 device fingerprint."""
    system = platform.system().lower()
    raw: str | None = None

    if system == "linux":
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                value = Path(path).read_text(encoding="utf-8").strip()
                if value:
                    raw = value
                    break
            except OSError:
                continue
    elif system == "windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
            ) as key:
                raw = str(winreg.QueryValueEx(key, "MachineGuid")[0])
        except (ImportError, OSError):
            raw = None
    elif system == "darwin":
        try:
            result = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                check=True,
                capture_output=True,
                text=True,
            )
            for line in result.stdout.splitlines():
                if "IOPlatformUUID" in line:
                    raw = line.split("=", 1)[1].strip().strip('"')
                    break
        except (OSError, subprocess.SubprocessError):
            raw = None

    if not raw:
        raw = "|".join((platform.node(), os.name, system))
    return "dev-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def verify_license(
    envelope: Mapping[str, Any],
    public_key_pem: bytes,
    *,
    device_id: str | None = None,
    now: datetime | None = None,
) -> LicensePayload:
    if envelope.get("schema") != "alignerstudio-license-envelope/1":
        raise LicenseError("license_envelope_invalid", "License envelope schema is invalid.")

    payload = envelope.get("payload")
    signature_b64 = envelope.get("signature")
    if not isinstance(payload, Mapping) or not isinstance(signature_b64, str):
        raise LicenseError("license_payload_invalid", "License payload or signature is missing.")
    if payload.get("schema") != LICENSE_SCHEMA:
        raise LicenseError("license_payload_invalid", "License payload schema is invalid.")

    license_id = payload.get("license_id")
    licensed_device = payload.get("device_id")
    issued_at = payload.get("issued_at")
    expires_at = payload.get("expires_at")
    features = payload.get("features")
    if not isinstance(license_id, str) or not license_id:
        raise LicenseError("license_payload_invalid", "License ID is missing.")
    if not isinstance(licensed_device, str) or not licensed_device:
        raise LicenseError("license_payload_invalid", "Licensed device ID is missing.")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(item, str) for item in features)
    ):
        raise LicenseError("license_payload_invalid", "License features are invalid.")

    issued = _parse_timestamp(issued_at, "issued_at")
    expires = _parse_timestamp(expires_at, "expires_at")
    if expires <= issued:
        raise LicenseError("license_payload_invalid", "License expiry must follow issue time.")

    try:
        signature = base64.b64decode(signature_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise LicenseError(
            "license_signature_invalid",
            "License signature is not valid base64.",
        ) from exc

    try:
        public_key = serialization.load_pem_public_key(public_key_pem)
    except (ValueError, TypeError) as exc:
        raise LicenseError("license_public_key_invalid", "License public key is invalid.") from exc
    if not isinstance(public_key, Ed25519PublicKey):
        raise LicenseError("license_public_key_invalid", "License public key must be Ed25519.")

    try:
        public_key.verify(signature, canonical_license_bytes(payload))
    except InvalidSignature as exc:
        raise LicenseError(
            "license_signature_invalid",
            "License signature verification failed.",
        ) from exc

    actual_device = device_id or current_device_id()
    if licensed_device != actual_device:
        raise LicenseError("license_device_mismatch", "License is not valid for this device.")

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    if current < issued:
        raise LicenseError("license_not_yet_valid", "License is not yet valid.")
    if current >= expires:
        raise LicenseError("license_expired", "License has expired.")

    return LicensePayload(
        license_id=license_id,
        device_id=licensed_device,
        issued_at=issued_at,
        expires_at=expires_at,
        features=tuple(dict.fromkeys(features)),
    )
