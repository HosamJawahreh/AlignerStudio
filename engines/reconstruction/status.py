"""Reconstruction UX state machine (presentation only)."""

from __future__ import annotations

from enum import Enum


class ReconstructionPhase(str, Enum):
    SEGMENTED = "SEGMENTED"
    REBUILDING = "REBUILDING"
    BASE_BUILDING = "BASE_BUILDING"
    REBUILT = "REBUILT"
    REBUILT_WITHOUT_BASE = "REBUILT_WITHOUT_BASE"
    VERIFY = "VERIFY"
    FAILED = "FAILED"


REBUILDING_COPY = {
    "title": "REBUILDING...",
    "body": "Reconstructing teeth and gums.\nPlease wait.",
    "progress": "indeterminate",  # No fake percentage unless measurable.
}

BASE_BUILDING_COPY = {
    "title": "BASE BUILDING...",
    "body": "Generating presentation horseshoe base.\nPlease wait.",
    "progress": "indeterminate",
}


def next_phase(current: ReconstructionPhase, *, success: bool | None = None) -> ReconstructionPhase:
    if current == ReconstructionPhase.SEGMENTED:
        return ReconstructionPhase.REBUILDING
    if current == ReconstructionPhase.REBUILDING:
        if success is False:
            return ReconstructionPhase.FAILED
        return ReconstructionPhase.BASE_BUILDING
    if current == ReconstructionPhase.BASE_BUILDING:
        if success is False:
            return ReconstructionPhase.REBUILT_WITHOUT_BASE
        return ReconstructionPhase.REBUILT
    if current in {ReconstructionPhase.REBUILT, ReconstructionPhase.REBUILT_WITHOUT_BASE}:
        return ReconstructionPhase.VERIFY
    return current
