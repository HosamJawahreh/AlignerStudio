"""FV-02 source-artifact contract.

The source file is immutable. Arch, units, FDI, and occlusion are recorded
only when the caller actually supplied them. Filename text is not an arch.
"""

from __future__ import annotations

import copy
from enum import StrEnum
from typing import Any


class IntakeReadiness(StrEnum):
    READY = "READY"
    READY_WITH_WARNINGS = "READY_WITH_WARNINGS"
    BLOCKED_INVALID_INPUT = "BLOCKED_INVALID_INPUT"


class ArchAssignment(StrEnum):
    UPPER = "upper"
    LOWER = "lower"
    ARCH_UNKNOWN = "ARCH_UNKNOWN"


class OrientationKind(StrEnum):
    SOURCE_COORDINATES = "SOURCE_COORDINATES"
    NORMALIZED_VIEW_COORDINATES = "NORMALIZED_VIEW_COORDINATES"
    CLINICAL_ORIENTATION = "CLINICAL_ORIENTATION"
    MODEL_ORIENTATION = "MODEL_ORIENTATION"
    COMPUTED_GEOMETRIC_ORIENTATION = "COMPUTED_GEOMETRIC_ORIENTATION"


def resolve_arch(*, explicit: str | None) -> dict[str, Any]:
    """Persist an arch only when the caller supplied upper or lower."""
    normalized = (explicit or "").strip().lower()
    if normalized in {ArchAssignment.UPPER.value, ArchAssignment.LOWER.value}:
        return {
            "arch": normalized,
            "truth": "USER_PROVIDED",
            "method": "explicit_upload_parameter",
            "confidence": None,
            "filename_used": False,
        }
    return {
        "arch": ArchAssignment.ARCH_UNKNOWN.value,
        "truth": ArchAssignment.ARCH_UNKNOWN.value,
        "method": None,
        "confidence": None,
        "filename_used": False,
    }


def case_arch_summary(artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    """One, both, or neither arch. Dual presence is not occlusion."""
    arches = {item.get("arch", {}).get("arch") for item in artifacts}
    return {
        "upper_present": "upper" in arches,
        "lower_present": "lower" in arches,
        "unknown_present": ArchAssignment.ARCH_UNKNOWN.value in arches,
        "arch_count": len([item for item in artifacts if item.get("role") == "SOURCE_FILE"]),
        "requires_both_arches": False,
        "occlusion_established": False,
        "bite_registration_established": False,
        "contact_established": False,
        "jaw_relationship_established": False,
        "fdi_assigned": False,
    }


def readiness_from_findings(*, blockers: list[str], warnings: list[str]) -> str:
    if blockers:
        return IntakeReadiness.BLOCKED_INVALID_INPUT.value
    if warnings:
        return IntakeReadiness.READY_WITH_WARNINGS.value
    return IntakeReadiness.READY.value


_PRIVATE_KEYS = {"original_filename", "patient_reference", "source_path", "output_path"}


def privacy_log_view(record: dict[str, Any]) -> dict[str, Any]:
    """Technical log payload. Drops filename, patient reference, and stored paths."""

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: scrub(item)
                for key, item in value.items()
                if key not in _PRIVATE_KEYS
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    scrubbed = scrub(record)
    return scrubbed if isinstance(scrubbed, dict) else {}


def segmentation_input_binding(
    source_sha256: str,
    derived_sha256: str | None = None,
    *,
    uses_prepared_mesh: bool = False,
) -> dict[str, Any]:
    """Point segmentation at a prepared mesh without replacing the source hash."""
    prepared = derived_sha256 if uses_prepared_mesh and derived_sha256 else None
    return {
        "role": "SEGMENTATION_INPUT",
        "sha256": source_sha256,
        "source_sha256": source_sha256,
        "prepared_sha256": prepared,
        "derived_sha256": derived_sha256,
        "uses_prepared_mesh": prepared is not None,
        "uses_derived_hash_as_source": False,
        "clinically_ready": False,
        "input_role": "PREPARED_ARTIFACT" if prepared else "NOT_SELECTED",
    }


def upload_replacement_decision(
    previous: dict[str, Any] | None,
    incoming: dict[str, Any],
) -> str:
    """Decide whether a new upload may become the active source.

    Same bytes never replace the active source. An invalid file never
    replaces a source that already passed inspection.
    """
    if previous is None:
        return "accept"
    previous_hash = previous.get("sha256")
    if previous_hash and previous_hash == incoming.get("sha256"):
        return "duplicate_refused"
    previous_blocked = previous.get("readiness") == IntakeReadiness.BLOCKED_INVALID_INPUT.value
    incoming_blocked = incoming.get("readiness") == IntakeReadiness.BLOCKED_INVALID_INPUT.value
    if incoming_blocked and not previous_blocked:
        return "invalid_refused"
    return "accept"


def mark_source_superseded(artifact: dict[str, Any]) -> dict[str, Any]:
    """Keep a replaced source addressable. The file itself is not deleted."""
    archived = copy.deepcopy(artifact)
    archived["lifecycle"] = "superseded"
    archived["superseded_reason"] = "replaced_by_new_upload"
    return archived


def _quality_row(name: str, label: str, state: str, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "state": state,
        "detail": detail,
        "clinically_ready": False,
    }


def quality_report(artifact: dict[str, Any]) -> dict[str, Any]:
    """Technical mesh report. It does not assign clinical readiness."""
    quality = artifact.get("quality") if isinstance(artifact.get("quality"), dict) else {}
    checks = quality.get("checks") if isinstance(quality.get("checks"), dict) else {}
    blockers = [str(item) for item in artifact.get("blockers") or []]
    measured = bool(checks)
    welded = bool(checks.get("topology_welded_for_inspection"))
    empty = bool(
        checks.get("empty_mesh") or checks.get("zero_vertices") or checks.get("zero_faces")
    )
    unreadable = ("unreadable", "file_missing", "zero_vertices", "zero_faces")
    if not measured and any(item in blockers for item in unreadable):
        empty = True

    def availability(present: bool) -> str:
        return "COMPUTED" if measured and present else "NOT_AVAILABLE"

    non_finite = bool(checks.get("non_finite_coordinates"))
    degenerate = int(checks.get("degenerate_faces") or 0)
    duplicate_faces = int(checks.get("duplicate_face_groups") or 0)
    boundary = int(checks.get("boundary_edges") or 0)
    non_manifold = int(checks.get("non_manifold_edges") or 0)
    components = int(checks.get("component_count") or 0)
    extent = checks.get("max_extent")
    self_intersection = checks.get("self_intersection")
    if self_intersection in (None, "not_run"):
        intersection_state = "NOT_AVAILABLE"
        intersection_detail = "This check did not run."
    else:
        intersection_state = "COMPUTED"
        intersection_detail = f"Recorded value: {self_intersection}."

    if welded:
        duplicate_vertex_state = "NOT_AVAILABLE"
        duplicate_vertex_detail = (
            "Duplicate vertex groups are not counted on STL. "
            "The file has no shared vertex index."
        )
    elif not measured:
        duplicate_vertex_state = "NOT_AVAILABLE"
        duplicate_vertex_detail = "Duplicate vertices were not measured."
    else:
        groups = int(checks.get("duplicate_vertex_groups") or 0)
        duplicate_vertex_state = "COMPUTED"
        duplicate_vertex_detail = f"{groups} duplicate vertex groups."

    scale_detail = "Units are not encoded in this file."
    if isinstance(extent, int | float):
        scale_detail = f"Maximum extent {float(extent):.6g}. {scale_detail}"
        if checks.get("suspicious_scale"):
            scale_detail += " The extent is outside the usual scan range. No unit was assigned."
    elif not measured:
        scale_detail = f"Scale was not measured. {scale_detail}"

    rows = [
        _quality_row(
            "empty_mesh",
            "Empty mesh",
            "INVALID" if empty else availability(True),
            "No usable triangles." if empty else "Vertices and faces are present.",
        ),
        _quality_row(
            "non_finite_coordinates",
            "Non-finite vertices",
            "INVALID" if non_finite else availability(True),
            "Non-finite coordinates block preparation."
            if non_finite
            else "Coordinates are finite."
            if measured
            else "Coordinates were not measured.",
        ),
        _quality_row(
            "degenerate_faces",
            "Degenerate geometry",
            availability(True),
            (
                f"{degenerate} degenerate faces."
                if measured
                else "Degenerate faces were not measured."
            ),
        ),
        _quality_row(
            "duplicate_vertices",
            "Duplicate vertices",
            duplicate_vertex_state,
            duplicate_vertex_detail,
        ),
        _quality_row(
            "duplicate_faces",
            "Duplicate faces",
            availability(True),
            f"{duplicate_faces} duplicate face groups."
            if measured
            else "Duplicate faces were not measured.",
        ),
        _quality_row(
            "non_manifold_edges",
            "Non-manifold edges",
            availability(True),
            (
                f"{non_manifold} non-manifold edges."
                if measured
                else "Non-manifold edges were not measured."
            ),
        ),
        _quality_row(
            "boundary_edges",
            "Boundaries and open surfaces",
            availability(True),
            (
                (
                    f"{boundary} boundary edges. An open surface is a warning "
                    "and can still be prepared."
                )
                if measured
                else "Boundaries were not measured."
            ),
        ),
        _quality_row(
            "connected_components",
            "Connected components",
            availability(True),
            f"{components} connected components." if measured else "Components were not measured.",
        ),
        _quality_row(
            "scale",
            "Scale",
            availability(isinstance(extent, int | float)),
            scale_detail,
        ),
        _quality_row(
            "watertight",
            "Watertightness",
            availability(True),
            (
                "The inspection mesh is watertight."
                if measured and checks.get("watertight")
                else "The inspection mesh is not watertight. An open surface stays a warning."
                if measured
                else "Watertightness was not measured."
            ),
        ),
        _quality_row(
            "self_intersection",
            "Self-intersection",
            intersection_state,
            intersection_detail,
        ),
    ]
    return {
        "role": "MESH_QUALITY",
        "truth_state": "COMPUTED",
        "clinically_ready": False,
        "rows": rows,
    }
