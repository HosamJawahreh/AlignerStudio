"""Case binding for the doctor boundary review (Adjust Boundaries).

Single source of truth for boundary status, acceptance and the Next gate. Boundaries
are computed from the CURRENT case upload + persisted per-arch labels; nothing here
opens fixture STL bytes or alters clinical labels.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engines.reconstruction.boundary_review import (
    BOUNDARY_REVIEW_VERSION,
    TOOTH_SCALE_RATIO,
    apply_acceptance,
    boundary_fingerprint,
    build_arch_review,
    record_edit,
    review_gate,
    tooth_reference_extents,
)

from app.boundary_store import (
    boundary_dir,
    boundary_package_path,
    load_boundary_package_json,
    load_doctor_boundary_overrides,
    save_boundary_package_json,
    upsert_doctor_boundary_polyline,
)
from app.store import case_store

ARCHES = ("upper", "lower")
DEFAULT_VARIANT = "D_harmonic_igl_isoline"


class BoundaryReviewError(ValueError):
    """Input problem (missing case, mesh or labels). Maps to HTTP 400/404."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> str:
    return datetime.now(UTC).isoformat()


def review_state_path(case_id: str, arch: str) -> Path:
    return boundary_dir(case_id) / f"{arch}_boundary_review.json"


def load_review_state(case_id: str, arch: str) -> dict[str, Any]:
    path = review_state_path(case_id, arch)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_review_state(case_id: str, arch: str, state: dict[str, Any]) -> Path:
    path = review_state_path(case_id, arch)
    payload = {**state, "case_id": case_id, "arch": arch, "version": BOUNDARY_REVIEW_VERSION}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def case_arches(case_id: str) -> list[str]:
    case = case_store.get(case_id)
    if case is None:
        raise BoundaryReviewError("Case not found", status_code=404)
    return [arch for arch in ARCHES if any(asset.arch == arch for asset in case.meshes)]


def _mesh_path(case_id: str, arch: str) -> Path:
    case = case_store.get(case_id)
    if case is None:
        raise BoundaryReviewError("Case not found", status_code=404)
    mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
    if mesh is None:
        raise BoundaryReviewError(f"No uploaded mesh for arch '{arch}'", status_code=404)
    return Path(mesh.file_path)


def _labels(case_id: str, arch: str) -> dict[str, Any]:
    from app.reconstruction_jobs import _persisted_label_paths

    path = _persisted_label_paths(case_id).get(arch)
    if path is None or not path.is_file():
        raise BoundaryReviewError("Segmentation labels not persisted for arch")
    return json.loads(path.read_text(encoding="utf-8"))


def _source_sha(case_id: str, arch: str) -> str:
    from engines.reconstruction.case_source import sha256_file

    return sha256_file(_mesh_path(case_id, arch))


def _ensure_reference(case_id: str, arch: str, state: dict[str, Any], source_sha: str) -> dict[str, Any]:
    """Crown reference extents are measured once per source scan and cached."""
    if state.get("reference_source_sha256") == source_sha and state.get("reference_extents_mm"):
        return state
    from adapters.toothinstancenet.fixture import _load_indexed_stl

    verts, _faces = _load_indexed_stl(_mesh_path(case_id, arch))
    instances = _labels(case_id, arch).get("instances") or []
    extents = tooth_reference_extents(verts, instances)
    state = {
        **state,
        "reference_source_sha256": source_sha,
        "reference_extents_mm": {str(k): round(v, 4) for k, v in extents.items()},
        "reference_basis": "median_principal_extent_of_labelled_crown_vertices",
        "tooth_scale_ratio": TOOTH_SCALE_RATIO,
    }
    save_review_state(case_id, arch, state)
    return state


def compute_arch_boundaries(
    case_id: str,
    arch: str,
    *,
    variant: str = DEFAULT_VARIANT,
    markers: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Extract boundaries for one arch, persist the package and refresh review references."""
    from adapters.toothinstancenet.fixture import _load_indexed_stl
    from engines.reconstruction.presentation_boundary import (
        extract_presentation_boundaries,
        save_boundary_package,
    )

    mesh_path = _mesh_path(case_id, arch)
    try:
        verts, faces = _load_indexed_stl(mesh_path)
    except Exception as error:  # noqa: BLE001 - surfaced as input error
        raise BoundaryReviewError(f"Unreadable mesh: {error}") from error
    labels = _labels(case_id, arch)
    instances = labels.get("instances") or []
    source_sha = _source_sha(case_id, arch)
    package = extract_presentation_boundaries(
        case_id=case_id,
        arch=arch,
        vertices=verts,
        faces=faces,
        vertex_instances=instances,
        variant=variant,
        source_scan_sha256=source_sha,
        markers=markers,
        doctor_boundary_overrides=load_doctor_boundary_overrides(case_id, arch) or None,
    )
    save_boundary_package(boundary_package_path(case_id, arch), package)
    payload = package.to_dict()
    save_boundary_package_json(case_id, arch, payload)

    state = _ensure_reference(case_id, arch, load_review_state(case_id, arch), source_sha)
    # Acceptance is pinned to geometry: a recompute that changes a polyline voids it.
    current = {
        str(int(item["tooth_instance_id"])): boundary_fingerprint(item.get("boundary_vertices") or [])
        for item in payload.get("artifacts") or []
    }
    kept: dict[str, Any] = {}
    superseded = list(state.get("superseded_acceptances") or [])
    for tid, record in (state.get("acceptances") or {}).items():
        if current.get(str(tid)) == record.get("fingerprint"):
            kept[str(tid)] = record
        else:
            superseded.append({**record, "tooth_instance_id": int(tid), "superseded_at": _now(), "reason": "recomputed"})
    state = {**state, "acceptances": kept, "superseded_acceptances": superseded[-200:]}
    state["computed_at"] = _now()
    state["variant"] = variant
    save_review_state(case_id, arch, state)
    return payload


def package_is_current(case_id: str, arch: str) -> bool:
    """True when a persisted package exists for the current upload SHA."""
    package = load_boundary_package_json(case_id, arch)
    if not package or not package.get("artifacts"):
        return False
    source_sha = _source_sha(case_id, arch)
    return all(
        str(item.get("source_scan_sha256") or "") == source_sha for item in package["artifacts"]
    )


def arch_review(case_id: str, arch: str) -> dict[str, Any]:
    labels = _labels(case_id, arch)
    source_sha = _source_sha(case_id, arch)
    package = load_boundary_package_json(case_id, arch)
    state = load_review_state(case_id, arch)
    if package is not None:
        state = _ensure_reference(case_id, arch, state, source_sha)
    review = build_arch_review(
        arch=arch,
        expected_ids=labels.get("instances") or [],
        package=package,
        review_state=state,
        current_source_sha256=source_sha,
    )
    review["source_scan_sha256"] = source_sha
    review["variant"] = (package or {}).get("variant")
    review["label_source"] = labels.get("label_source")
    return review


def case_review(case_id: str) -> dict[str, Any]:
    arches = case_arches(case_id)
    reviews = [arch_review(case_id, arch) for arch in arches]
    return {
        "case_id": case_id,
        "version": BOUNDARY_REVIEW_VERSION,
        "truth_class": "PRESENTATION_ONLY",
        "rule": {
            "min_points": 8,
            "closed": True,
            "self_crossings_in_best_fit_plane": 0,
            "tooth_scale_ratio": TOOTH_SCALE_RATIO,
            "reference": "median principal extent of the labelled crown",
        },
        "arches": reviews,
        "gate": review_gate(reviews),
    }


def accept_boundaries(
    case_id: str,
    *,
    scope: str,
    items: Sequence[dict[str, Any]] = (),
    via: str | None = None,
) -> dict[str, Any]:
    """Doctor acceptance. ``items`` entries carry ``arch``, ``tooth_instance_id``, ``fingerprint``."""
    if scope not in {"valid", "items"}:
        raise BoundaryReviewError("scope must be 'valid' or 'items'")
    accepted: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    for arch in case_arches(case_id):
        review = arch_review(case_id, arch)
        if scope == "items":
            arch_items = [item for item in items if str(item.get("arch")) == arch]
            if not arch_items:
                continue
        else:
            arch_items = []
        state = load_review_state(case_id, arch)
        new_state, ok, no = apply_acceptance(
            state,
            review,
            scope=scope,
            items=arch_items,
            via=via or ("accept_valid" if scope == "valid" else "accept_tooth"),
            now=_now(),
        )
        if ok:
            save_review_state(case_id, arch, new_state)
        accepted.extend(ok)
        refused.extend(no)
    unknown_arches = {str(item.get("arch")) for item in items} - set(case_arches(case_id))
    for arch in sorted(unknown_arches):
        refused.append({"key": f"{arch}:?", "reason": "UNKNOWN_ARCH", "message": "Arch must be upper or lower."})
    return {**case_review(case_id), "accepted": accepted, "refused": refused}


def _artifact_from_dict(raw: dict[str, Any], *, case_id: str, arch: str):
    from engines.reconstruction.presentation_boundary import PresentationBoundaryArtifact

    return PresentationBoundaryArtifact(
        case_id=str(raw.get("case_id") or case_id),
        arch=str(raw.get("arch") or arch),
        tooth_instance_id=int(raw["tooth_instance_id"]),
        source_scan_sha256=str(raw.get("source_scan_sha256") or ""),
        segmentation_artifact_id=raw.get("segmentation_artifact_id"),
        marker_artifact_id=raw.get("marker_artifact_id"),
        boundary_method=str(raw.get("boundary_method") or "doctor_edit"),
        boundary_method_version=str(raw.get("boundary_method_version") or "r11"),
        boundary_vertices=tuple(tuple(map(float, p)) for p in raw.get("boundary_vertices") or []),
        boundary_source_vertex_indices=tuple(int(v) for v in (raw.get("boundary_source_vertex_indices") or [])),
        boundary_edges=tuple((int(a), int(b)) for a, b in (raw.get("boundary_edges") or [])),
        closed=bool(raw.get("closed", True)),
        perimeter=float(raw.get("perimeter") or 0.0),
        source_projection_rmse=float(raw.get("source_projection_rmse") or 0.0),
        self_intersection_count=int(raw.get("self_intersection_count") or 0),
        curvature_evidence=dict(raw.get("curvature_evidence") or {}),
        doctor_edits=tuple(raw.get("doctor_edits") or ()),
        truth_class="PRESENTATION_ONLY",
        clinical_truth_unchanged=bool(raw.get("clinical_truth_unchanged", True)),
        warnings=tuple(raw.get("warnings") or ()),
        deterministic_fingerprint=str(raw.get("deterministic_fingerprint") or ""),
        accepted=bool(raw.get("accepted", True)),
        reject_reason=str(raw.get("reject_reason") or ""),
    )


def edit_boundary(
    case_id: str,
    *,
    arch: str,
    tooth_instance_id: int,
    operation: str,
    center: Sequence[float],
    radius: float,
    strength: float,
) -> dict[str, Any]:
    """Apply a doctor Sculpt/Smooth to the CURRENT polyline and persist it immediately.

    The package is updated in place (so successive edits accumulate and the review sees
    them at once), the override file feeds reconstruction, and any earlier acceptance
    of this tooth is cleared.
    """
    from adapters.toothinstancenet.fixture import _load_indexed_stl
    from engines.reconstruction.presentation_boundary import apply_doctor_boundary_edit

    if arch not in ARCHES:
        raise BoundaryReviewError("arch must be upper or lower")
    if operation not in {"sculpt", "smooth"}:
        raise BoundaryReviewError("operation must be sculpt or smooth")
    if len(center) != 3:
        raise BoundaryReviewError("center must be [x,y,z]")
    package = load_boundary_package_json(case_id, arch)
    if not package:
        raise BoundaryReviewError("Boundaries have not been computed for this arch", status_code=409)
    artifacts = list(package.get("artifacts") or [])
    index = next(
        (
            i
            for i, item in enumerate(artifacts)
            if int(item.get("tooth_instance_id", -1)) == int(tooth_instance_id)
            and str(item.get("arch") or arch) == arch
        ),
        None,
    )
    if index is None:
        raise BoundaryReviewError(
            f"No boundary for {arch} tooth {int(tooth_instance_id)}", status_code=404
        )
    current = artifacts[index]
    points = np.asarray(current.get("boundary_vertices") or [], dtype=np.float64).reshape(-1, 3)
    # Same minimum radius as apply_doctor_boundary_edit.
    reach = max(0.2, float(radius))
    if not len(points) or float(np.min(np.linalg.norm(points - np.asarray(center, dtype=np.float64), axis=1))) > reach:
        # Brush missed the polyline. The edit engine would still re-regularize the whole
        # loop, so nothing is applied, persisted or recorded: a miss never yields DOCTOR_EDITED.
        review = case_review(case_id)
        return {
            "case_id": case_id,
            "arch": arch,
            "truth_class": "PRESENTATION_ONLY",
            "clinical_truth_unchanged": True,
            "changed": False,
            "artifact": current,
            "tooth": _review_tooth(review, arch, int(tooth_instance_id)),
            "review": review,
        }
    source_vertices, _faces = _load_indexed_stl(_mesh_path(case_id, arch))
    edited = apply_doctor_boundary_edit(
        _artifact_from_dict(current, case_id=case_id, arch=arch),
        operation=operation,
        center=list(center),
        radius=radius,
        strength=strength,
        source_vertices=source_vertices,
    )
    edited_dict = {**edited.to_dict(), "doctor_edited": True}
    artifacts[index] = edited_dict
    package = {
        **package,
        "artifacts": artifacts,
        "accepted_count": sum(1 for a in artifacts if a.get("accepted")),
        "rejected_count": sum(1 for a in artifacts if not a.get("accepted")),
    }
    save_boundary_package_json(case_id, arch, package)
    upsert_doctor_boundary_polyline(
        case_id,
        arch,
        int(tooth_instance_id),
        [list(p) for p in edited.boundary_vertices],
        edit_record={"operation": operation, "center": list(center), "radius": radius, "at": _now()},
    )
    fingerprint = boundary_fingerprint(edited_dict["boundary_vertices"])
    state = record_edit(
        load_review_state(case_id, arch),
        tooth_instance_id=int(tooth_instance_id),
        fingerprint=fingerprint,
        operation=operation,
        now=_now(),
    )
    save_review_state(case_id, arch, state)
    review = case_review(case_id)
    return {
        "case_id": case_id,
        "arch": arch,
        "truth_class": "PRESENTATION_ONLY",
        "clinical_truth_unchanged": False,
        "changed": True,
        "artifact": edited_dict,
        "tooth": _review_tooth(review, arch, int(tooth_instance_id)),
        "review": review,
    }


def _review_tooth(review: dict[str, Any], arch: str, tooth_instance_id: int) -> dict[str, Any] | None:
    return next(
        (
            t
            for a in review["arches"]
            if a["arch"] == arch
            for t in a["teeth"]
            if t["tooth_instance_id"] == tooth_instance_id
        ),
        None,
    )


def accepted_boundary_snapshot(case_id: str) -> dict[str, Any]:
    """What reconstruction depends on: every accepted polyline, pinned by fingerprint."""
    review = case_review(case_id)
    arches: dict[str, list[dict[str, Any]]] = {}
    for arch_review_payload in review["arches"]:
        arch = arch_review_payload["arch"]
        package = load_boundary_package_json(case_id, arch) or {}
        by_id = {int(a["tooth_instance_id"]): a for a in package.get("artifacts") or []}
        teeth = []
        for tooth in arch_review_payload["teeth"]:
            if tooth["status"] != "DOCTOR_ACCEPTED":
                continue
            artifact = by_id.get(int(tooth["tooth_instance_id"])) or {}
            teeth.append(
                {
                    "tooth_instance_id": tooth["tooth_instance_id"],
                    "fingerprint": tooth["fingerprint"],
                    "accepted_at": (tooth.get("accepted") or {}).get("accepted_at"),
                    "via": (tooth.get("accepted") or {}).get("via"),
                    "edited": bool((tooth.get("accepted") or {}).get("edited")),
                    "boundary_vertices": artifact.get("boundary_vertices") or [],
                }
            )
        arches[arch] = teeth
    return {
        "version": BOUNDARY_REVIEW_VERSION,
        "gate": review["gate"],
        "arches": arches,
        "source_scan_sha256": {a["arch"]: a["source_scan_sha256"] for a in review["arches"]},
        "provenance": "doctor_acceptance",
        "truth_class": "PRESENTATION_ONLY",
    }


__all__ = [
    "BoundaryReviewError",
    "accept_boundaries",
    "accepted_boundary_snapshot",
    "arch_review",
    "case_arches",
    "case_review",
    "compute_arch_boundaries",
    "edit_boundary",
    "load_review_state",
    "package_is_current",
    "review_state_path",
]
