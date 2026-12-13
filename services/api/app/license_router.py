from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from app.license_center import activate_license, verify_installed_license

router = APIRouter(prefix="/license", tags=["license"])


class ActivateLicenseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    license: dict[str, Any]


@router.get("/status")
def license_status() -> dict[str, Any]:
    payload, status = verify_installed_license()
    return {
        **status,
        "license_id": payload.license_id if payload else None,
        "device_bound": payload is not None,
        "expires_at": payload.expires_at if payload else None,
        "features": list(payload.features) if payload else [],
    }


@router.post("/activate")
def license_activate(body: ActivateLicenseRequest) -> dict[str, Any]:
    payload = activate_license(body.license)
    verified, status = verify_installed_license()
    if verified is None or not status["authorized"]:
        return {
            "authorized": False,
            "reason": "license_activation_failed",
            "message": "License activation verification failed.",
        }
    return {
        "authorized": True,
        "reason": None,
        "message": "Offline license activated for this device.",
        "license_id": payload.license_id,
        "expires_at": payload.expires_at,
        "features": list(payload.features),
    }
