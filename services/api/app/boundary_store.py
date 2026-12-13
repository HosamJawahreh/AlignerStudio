"""Persist PRESENTATION_ONLY boundary artifacts for Adjust Boundaries → reconstruction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.reconstruction_store import case_reconstruction_dir


def boundary_dir(case_id: str) -> Path:
    path = case_reconstruction_dir(case_id) / "boundaries"
    path.mkdir(parents=True, exist_ok=True)
    return path


def boundary_package_path(case_id: str, arch: str) -> Path:
    return boundary_dir(case_id) / f"{arch}_presentation_boundaries.json"


def doctor_edits_path(case_id: str, arch: str) -> Path:
    return boundary_dir(case_id) / f"{arch}_doctor_boundary_edits.json"


def save_boundary_package_json(case_id: str, arch: str, payload: dict[str, Any]) -> Path:
    path = boundary_package_path(case_id, arch)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_boundary_package_json(case_id: str, arch: str) -> dict[str, Any] | None:
    path = boundary_package_path(case_id, arch)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_doctor_boundary_overrides(case_id: str, arch: str) -> dict[int, list[list[float]]]:
    path = doctor_edits_path(case_id, arch)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, list[list[float]]] = {}
    for item in payload.get("teeth") or []:
        tid = item.get("tooth_instance_id")
        poly = item.get("boundary_vertices")
        if tid is None or not poly:
            continue
        out[int(tid)] = [[float(c) for c in row] for row in poly]
    return out


def upsert_doctor_boundary_polyline(
    case_id: str,
    arch: str,
    tooth_instance_id: int,
    boundary_vertices: list[list[float]],
    *,
    edit_record: dict[str, Any] | None = None,
) -> Path:
    path = doctor_edits_path(case_id, arch)
    payload: dict[str, Any]
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"case_id": case_id, "arch": arch, "teeth": [], "truth_class": "PRESENTATION_ONLY"}
    teeth = list(payload.get("teeth") or [])
    found = False
    for item in teeth:
        if int(item.get("tooth_instance_id", -999)) == int(tooth_instance_id):
            item["boundary_vertices"] = boundary_vertices
            history = list(item.get("edits") or [])
            if edit_record:
                history.append(edit_record)
            item["edits"] = history
            item["clinical_truth_unchanged"] = False
            found = True
            break
    if not found:
        teeth.append(
            {
                "tooth_instance_id": int(tooth_instance_id),
                "boundary_vertices": boundary_vertices,
                "edits": [edit_record] if edit_record else [],
                "clinical_truth_unchanged": False,
            }
        )
    payload["teeth"] = teeth
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
