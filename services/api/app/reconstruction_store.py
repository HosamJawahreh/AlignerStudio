"""Persist PRESENTATION_ONLY reconstruction artifacts beside the case store."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.config import CASE_STORE_PATH
from domain.resource_paths import resource_path

ENV_RECON_ROOT = "ALIGNERSTUDIO_RECONSTRUCTION_DIR"
ENV_FIXTURE = "ALIGNERSTUDIO_RECONSTRUCTION_FIXTURE_DIR"


def reconstruction_root() -> Path:
    configured = str(os.environ.get(ENV_RECON_ROOT) or "").strip()
    if configured:
        path = Path(configured)
    else:
        # Prefer sibling of case store when using verified demo layout.
        case_parent = Path(CASE_STORE_PATH).resolve().parent
        path = case_parent / "reconstruction"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fixture_root() -> Path:
    configured = str(os.environ.get(ENV_FIXTURE) or "").strip()
    if configured:
        return Path(configured)
    return resource_path("fixtures", "official_real_case_stage2_verified_v1")


def case_reconstruction_dir(case_id: str) -> Path:
    path = reconstruction_root() / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_pointer_path(case_id: str) -> Path:
    return case_reconstruction_dir(case_id) / "latest.json"


def save_latest(case_id: str, payload: dict[str, Any]) -> Path:
    path = latest_pointer_path(case_id)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_latest(case_id: str) -> dict[str, Any] | None:
    path = latest_pointer_path(case_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def labeled_source_package_path(case_id: str) -> Path:
    """Stable ORIGINAL_SOURCE_LABELED package beside latest stitch/rebuild pointer."""
    return case_reconstruction_dir(case_id) / "latest.original_source_labeled.json"


def save_labeled_source_package(case_id: str, payload: dict[str, Any]) -> Path:
    """Persist ORIGINAL_SOURCE_LABELED + presentation overlays for SEGMENTED view."""
    path = labeled_source_package_path(case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def load_labeled_source_package(case_id: str) -> dict[str, Any] | None:
    """Load the promoted labeled-source package when present.

    Does not invent labels. Falls back to historical bak only when the stable
    sibling is missing (research demos).
    """
    candidates = (
        labeled_source_package_path(case_id),
        case_reconstruction_dir(case_id) / "latest.json.v8_bak",
        case_reconstruction_dir(case_id) / "latest.json.v7_bak",
    )
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("segmentation_surface_mode") != "ORIGINAL_SOURCE_LABELED":
            continue
        if not (payload.get("labeled_source") or []):
            continue
        if payload.get("validation_ok") is False:
            continue
        return payload
    return None


def segmentation_surface_dir(case_id: str) -> Path:
    path = reconstruction_root().parent / "segmentation_surface" / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_segmentation_surface(case_id: str) -> dict[str, Any] | None:
    path = segmentation_surface_dir(case_id) / "latest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _payload_from_latest(
    case_id: str, latest: dict[str, Any], *, truth_state: str
) -> dict[str, Any]:
    teeth = []
    gingiva = []
    bases = []
    for mesh in latest.get("meshes") or []:
        entry = {
            "toothRef": mesh["tooth_ref"],
            "instanceId": mesh["instance_id"],
            "arch": mesh["arch"],
            "role": mesh["role"],
            "vertices": mesh["vertices"],
            "faces": mesh["faces"],
            "geometryClassification": mesh["geometry_classification"],
            "presentationOnly": truth_state == "PRESENTATION_ONLY",
        }
        role = mesh.get("role")
        if role == "gingiva":
            gingiva.append(entry)
        elif role == "presentation_base":
            bases.append(entry)
        else:
            teeth.append(entry)
    base_artifacts = latest.get("presentation_base_artifacts") or {}
    # After a successful rebuild, never carry ORIGINAL_SOURCE_LABELED into Verify —
    # that binding hides per-tooth presentation meshes and reads as raw IOS clay.
    surface_mode = latest.get("segmentation_surface_mode")
    labeled_source = list(latest.get("labeled_source") or [])
    if truth_state == "PRESENTATION_ONLY" and teeth:
        surface_mode = "PRESENTATION_REBUILT"
        labeled_source = []
    return {
        "case_id": case_id,
        "phase": latest.get("phase"),
        "reconstruction_run_id": latest.get("reconstruction_run_id"),
        "algorithm": latest.get("algorithm"),
        "algorithm_version": latest.get("algorithm_version"),
        "artifact_sha256": latest.get("artifact_sha256"),
        "truth_state": truth_state,
        "clinical_segmentation_unchanged": True,
        "segmentation_surface_mode": surface_mode,
        "labeled_source": labeled_source,
        "teeth": teeth,
        "gingiva": gingiva,
        "presentationBases": bases,
        "presentationBaseArtifacts": base_artifacts,
        "runtime_ms": latest.get("runtime_ms"),
        "diagnostics_after": latest.get("diagnostics_after"),
        "cache_hit": latest.get("cache_hit"),
        "arches": latest.get("arches"),
        "case_source": latest.get("case_source"),
        "fixture_stl_substituted": bool(latest.get("fixture_stl_substituted", False)),
    }


def presentation_payload(case_id: str, *, prefer_rebuild: bool = False) -> dict[str, Any] | None:
    """Compact payload for StageViewer merge (tooth_ref → meshes + gingiva).

    R10: After a successful case-sourced rebuild, prefer PRESENTATION_ONLY
    latest.json over ORIGINAL_SOURCE_LABELED so Verify shows reconstructed
    geometry rather than raw labeled IOS surfaces.
    """
    latest = load_latest(case_id)
    if prefer_rebuild and latest and latest.get("validation_ok"):
        meshes = latest.get("meshes") or []
        has_tooth_meshes = any(
            isinstance(m, dict) and m.get("role") not in {"gingiva", "presentation_base"}
            for m in meshes
        )
        if has_tooth_meshes or latest.get("algorithm"):
            return _payload_from_latest(case_id, latest, truth_state="PRESENTATION_ONLY")

    labeled = load_labeled_source_package(case_id)
    if labeled is None:
        if latest and latest.get("validation_ok"):
            if latest.get("segmentation_surface_mode") == "ORIGINAL_SOURCE_LABELED" and (
                latest.get("labeled_source") or []
            ):
                labeled = latest
    if labeled is not None and not prefer_rebuild:
        return _payload_from_latest(case_id, labeled, truth_state="SEGMENTED")

    if latest and latest.get("validation_ok"):
        return _payload_from_latest(case_id, latest, truth_state="PRESENTATION_ONLY")
    surface = load_segmentation_surface(case_id)
    if surface and surface.get("validation_ok"):
        return _payload_from_latest(case_id, surface, truth_state="OBSERVED_SEGMENTED")
    return None
