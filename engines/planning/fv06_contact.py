"""FV-06 contact and clearance records.

Measurements come from GeometricValidationEngine mesh pairs. A centroid gap is
not an IPR value. Nothing here is a clinical prescription or an occlusion claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from domain.case.provenance import DataProvenance
from domain.treatment_plan.proposals import (
    IPRMeasurement,
    IPRSite,
    ProposalStatus,
    ProposalWarning,
)
from domain.treatment_plan.validation import ValidationStatus
from engines.validation.geometric_engine import (
    _aabb_distance,
    measure_mesh_contact,
    validate_mesh_geometry,
)

ALGORITHM = "geometric_engine_mesh_clearance"
ALGORITHM_VERSION = "fv06-contact-1"
PROXIMITY_THRESHOLD = 1.0
INTERSECTION_TOLERANCE = 0.0


@dataclass(frozen=True)
class ContactClearance:
    tooth_a: str
    tooth_b: str
    clearance: float | None
    depth: float | None
    face_a: int | None
    face_b: int | None
    point_a: tuple[float, float, float] | None
    point_b: tuple[float, float, float] | None
    validation_status: str
    setup_version_id: str
    reason: str | None
    source: str


def active_ipr_source(site: IPRSite) -> str:
    """The source of the active IPR value. Measurement, proposal, or doctor entry."""
    if site.doctor_entered_amount is not None:
        return "DOCTOR_ENTERED"
    measured_methods = {ALGORITHM, "aabb_clearance_lower_bound"}
    if (
        site.proposed_amount is not None
        and site.proposed_amount > 0
        and site.current_measurement.method in measured_methods
    ):
        return "PROPOSED"
    if (
        site.current_measurement.value is not None
        and site.current_measurement.method in measured_methods
    ):
        return "COMPUTED"
    return "NOT_AVAILABLE"


def measure_surface_clearance(
    vertices_a,
    faces_a,
    vertices_b,
    faces_b,
    *,
    tooth_a: str,
    tooth_b: str,
    setup_version_id: str,
    presentation: bool = False,
) -> ContactClearance:
    """Mesh clearance for one eligible pair. Missing or presentation surfaces fail closed.

    Pairs whose AABB gap already exceeds PROXIMITY_THRESHOLD skip triangle narrow-phase.
    Their clearance is the AABB gap (a proven lower bound on the true mesh clearance).
    Close pairs still use GeometricValidationEngine triangle metrics unchanged.
    """
    refused = _refused(tooth_a, tooth_b, setup_version_id)
    if presentation:
        return refused("presentation_geometry_excluded")
    first = _mesh(vertices_a, faces_a)
    second = _mesh(vertices_b, faces_b)
    if first is None or second is None:
        return refused("surface_geometry_absent")
    aabb_gap = _aabb_distance(first.bounds, second.bounds)
    if aabb_gap > PROXIMITY_THRESHOLD:
        # Far pair: exact triangle search is not needed for IPR candidacy. True clearance
        # is at least the AABB gap; depth is zero. Contact anchors are AABB closest points.
        point_a, point_b = _aabb_closest_points(first.bounds, second.bounds)
        return ContactClearance(
            tooth_a=tooth_a,
            tooth_b=tooth_b,
            clearance=float(aabb_gap),
            depth=0.0,
            face_a=None,
            face_b=None,
            point_a=point_a,
            point_b=point_b,
            validation_status=ValidationStatus.PASS.value,
            setup_version_id=setup_version_id,
            reason=None,
            source="AABB_LOWER_BOUND",
        )
    measured = measure_mesh_contact(
        first,
        second,
        PROXIMITY_THRESHOLD,
        INTERSECTION_TOLERANCE,
        proximity_threshold=PROXIMITY_THRESHOLD,
    )
    if measured.validation_status == ValidationStatus.INVALID.value:
        return refused("surface_geometry_absent")
    clearance = None if not np.isfinite(measured.clearance) else float(measured.clearance)
    return ContactClearance(
        tooth_a=tooth_a,
        tooth_b=tooth_b,
        clearance=clearance,
        depth=float(measured.depth) if measured.intersects else 0.0,
        face_a=measured.face_a,
        face_b=measured.face_b,
        point_a=measured.point_a,
        point_b=measured.point_b,
        validation_status=measured.validation_status,
        setup_version_id=setup_version_id,
        reason=None,
        source="COMPUTED",
    )


def _aabb_closest_points(
    first_bounds: np.ndarray, second_bounds: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Deterministic closest points between two axis-aligned boxes."""
    point_a = np.empty(3, dtype=np.float64)
    point_b = np.empty(3, dtype=np.float64)
    for axis in range(3):
        a0, a1 = float(first_bounds[0, axis]), float(first_bounds[1, axis])
        b0, b1 = float(second_bounds[0, axis]), float(second_bounds[1, axis])
        if a1 < b0:
            point_a[axis] = a1
            point_b[axis] = b0
        elif b1 < a0:
            point_a[axis] = a0
            point_b[axis] = b1
        else:
            low = max(a0, b0)
            high = min(a1, b1)
            mid = 0.5 * (low + high)
            point_a[axis] = mid
            point_b[axis] = mid
    return (
        (float(point_a[0]), float(point_a[1]), float(point_a[2])),
        (float(point_b[0]), float(point_b[1]), float(point_b[2])),
    )


def build_ipr_site(plan, source_a, source_b, target_a, target_b) -> IPRSite:
    """One interproximal record from target (and source) mesh clearance."""
    tooth_a = _tooth_key(source_a)
    tooth_b = _tooth_key(source_b)
    presentation = any(
        _state_is_presentation(state) for state in (source_a, source_b, target_a, target_b)
    )
    current = measure_surface_clearance(
        source_a.source_vertices,
        source_a.source_faces,
        source_b.source_vertices,
        source_b.source_faces,
        tooth_a=tooth_a,
        tooth_b=tooth_b,
        setup_version_id=plan.version_id,
        presentation=presentation,
    )
    target = measure_surface_clearance(
        target_a.target_vertices,
        target_a.target_faces,
        target_b.target_vertices,
        target_b.target_faces,
        tooth_a=tooth_a,
        tooth_b=tooth_b,
        setup_version_id=plan.version_id,
        presentation=presentation,
    )
    measured = target if target.clearance is not None else current
    available = current.clearance is not None or target.clearance is not None
    # A measured pair records the overlap depth. Zero is a computed result, not a missing record.
    if not available or measured.depth is None:
        proposed = None
    else:
        proposed = float(measured.depth) if measured.depth > 0 else 0.0
    status = ProposalStatus.NEEDS_REVIEW if available else ProposalStatus.UNABLE_TO_DETERMINE
    reason = measured.reason or current.reason or target.reason
    warning = (
        ProposalWarning(
            "not_a_prescription",
            "Mesh clearance is not a clinical IPR prescription and is not occlusion.",
        )
        if available
        else ProposalWarning(
            reason or "surface_geometry_absent",
            "Interproximal clearance is not available. No IPR amount was invented.",
        )
    )
    site_key = f"{plan.version_id}:ipr:{tooth_a}:{tooth_b}:{ALGORITHM}"

    def _method(record: ContactClearance) -> str:
        if record.clearance is None:
            return "not_available"
        if record.source == "AABB_LOWER_BOUND":
            return "aabb_clearance_lower_bound"
        return ALGORITHM

    return IPRSite(
        site_id=_hash(site_key),
        tooth_a=_identity(source_a),
        tooth_b=_identity(source_b),
        current_measurement=IPRMeasurement(
            current.clearance,
            "model-space units (unverified)",
            _method(current),
            status,
        ),
        target_measurement=IPRMeasurement(
            target.clearance,
            "model-space units (unverified)",
            _method(target),
            status,
        ),
        required_space=proposed,
        proposed_amount=proposed,
        confidence=0.0,
        status=status,
        warnings=(warning,),
        provenance=DataProvenance.GENERATED,
        fixture=plan.fixture,
        stage_index=None,
        contact_face_a=measured.face_a,
        contact_face_b=measured.face_b,
        contact_point_a=measured.point_a,
        contact_point_b=measured.point_b,
        setup_version_id=plan.version_id,
    )


def _refused(tooth_a: str, tooth_b: str, setup_version_id: str):
    def build(reason: str) -> ContactClearance:
        return ContactClearance(
            tooth_a,
            tooth_b,
            None,
            None,
            None,
            None,
            None,
            None,
            ValidationStatus.INVALID.value,
            setup_version_id,
            reason,
            "NOT_AVAILABLE",
        )

    return build


def _mesh(vertices, faces) -> trimesh.Trimesh | None:
    if vertices is None or faces is None:
        return None
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 3:
        return None
    if triangles.ndim != 2 or triangles.shape[0] < 1 or triangles.shape[1] != 3:
        return None
    if not np.all(np.isfinite(points)):
        return None
    check = validate_mesh_geometry(points, triangles)
    if not check["passed"]:
        return None
    return trimesh.Trimesh(vertices=points, faces=triangles, process=False)


def _state_is_presentation(state) -> bool:
    notes = str(getattr(state, "notes", "") or "")
    return "PRESENTATION_ONLY" in notes or getattr(state, "presentation_only", False) is True


def _tooth_key(state) -> str:
    if getattr(state, "tooth_ref", None):
        return str(state.tooth_ref)
    if state.tooth_number is not None:
        return str(state.tooth_number)
    return ""


def _identity(state):
    if state.tooth_number is not None:
        return state.tooth_number
    return state.tooth_ref


def _hash(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode()).hexdigest()
