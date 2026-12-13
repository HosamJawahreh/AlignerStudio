"""FV-07 parametric attachment solids.

A doctor places a rectangular or ellipsoid mesh on a validated tooth surface.
The surface point comes from a closest-point query. Missing, presentation, or
non-finite surfaces return NOT_AVAILABLE and store no mesh. A setup-version
change marks the record stale and does not rewrite its setup id.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace

import numpy as np
import trimesh

from domain.case.provenance import DataProvenance
from domain.treatment_plan.fv07_attachment import (
    ELLIPSOID_RINGS,
    ELLIPSOID_SEGMENTS,
    TRUTH_CLASS,
    AttachmentRecord,
    AttachmentShape,
)
from engines.validation.geometric_engine import GeometricValidationEngine

ALGORITHM = "fv07_parametric_attachment"
ALGORITHM_VERSION = "fv07-attachment-1"
MIN_DIMENSION = 1e-4
MAX_DIMENSION = 50.0
DOWNSTREAM = (
    "staging_attachment_timing",
    "manufacturing_relief",
    "aligner_shell",
)


@dataclass(frozen=True)
class SurfaceQuery:
    """Tooth mesh plus the point the doctor indicated. The mesh is the authority."""

    vertices: tuple
    faces: tuple
    query_point: tuple[float, float, float]
    presentation: bool = False


@dataclass(frozen=True)
class AttachmentRefusal:
    status: str
    reason: str
    tooth_instance_id: str | None = None
    setup_version_id: str | None = None
    truth_class: str = "NOT_AVAILABLE"
    clinical_prescription: bool = False
    verified: bool = False


@dataclass(frozen=True)
class AttachmentTemplate:
    attachment_type: str
    shape: AttachmentShape


@dataclass(frozen=True)
class AttachmentEditorState:
    records: tuple[AttachmentRecord, ...]
    undo_stack: tuple[tuple[AttachmentRecord, ...], ...]
    redo_stack: tuple[tuple[AttachmentRecord, ...], ...]
    clipboard: AttachmentTemplate | None
    selected_lineage_id: str | None
    observed_setup_version_id: str
    place_armed: bool = False
    last_refusal: str | None = None


def empty_editor(setup_version_id: str) -> AttachmentEditorState:
    return AttachmentEditorState(
        records=(),
        undo_stack=(),
        redo_stack=(),
        clipboard=None,
        selected_lineage_id=None,
        observed_setup_version_id=setup_version_id,
    )


def displayed_status(record: AttachmentRecord, observed_setup_version_id: str) -> str:
    """Freshness against the current setup. Does not rewrite the stored version id."""
    if record.setup_version_id != observed_setup_version_id:
        return "STALE"
    return record.validation_status


def generate_local_mesh(
    attachment_type: str,
    shape: AttachmentShape,
) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, int, int], ...]] | None:
    """Deterministic local solid centered on the origin. Local +Z is the surface normal."""
    if attachment_type not in {"rectangular", "ellipsoid"}:
        return None
    if not _dimensions_ok(shape):
        return None
    half = (shape.width / 2.0, shape.height / 2.0, shape.depth / 2.0)
    if attachment_type == "rectangular":
        vertices, faces = _box(half)
    else:
        vertices, faces = _ellipsoid(half, shape.ellipsoid_rings, shape.ellipsoid_segments)
    return _round_vertices(vertices), tuple(faces)


def create_attachment(
    state: AttachmentEditorState,
    *,
    tooth_instance_id: str,
    setup_version_id: str,
    attachment_type: str,
    shape: AttachmentShape,
    surface: SurfaceQuery | None,
    fixture: bool = False,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    built = _build(
        tooth_instance_id=tooth_instance_id,
        setup_version_id=setup_version_id,
        attachment_type=attachment_type,
        shape=shape,
        surface=surface,
        fixture=fixture,
        known_teeth=known_teeth,
        lineage_id=None,
        version=1,
        parent_attachment_id=None,
    )
    if isinstance(built, AttachmentRefusal):
        return replace(state, last_refusal=built.reason)
    return _commit(state, (*state.records, built), built.lineage_id)


def reposition(
    state: AttachmentEditorState,
    lineage_id: str,
    surface: SurfaceQuery | None,
    *,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    current = _selected(state, lineage_id)
    if isinstance(current, str):
        return replace(state, last_refusal=current)
    stale = _stale_refusal(state, current)
    if stale is not None:
        return replace(state, last_refusal=stale)
    built = _build(
        tooth_instance_id=current.tooth_instance_id,
        setup_version_id=current.setup_version_id,
        attachment_type=current.attachment_type,
        shape=current.shape,
        surface=surface,
        fixture=current.provenance is DataProvenance.FIXTURE,
        known_teeth=known_teeth,
        lineage_id=current.lineage_id,
        version=current.version + 1,
        parent_attachment_id=current.attachment_id,
    )
    if isinstance(built, AttachmentRefusal):
        return replace(state, last_refusal=built.reason)
    return _commit(state, _replace_lineage(state.records, built), built.lineage_id)


def rotate(
    state: AttachmentEditorState,
    lineage_id: str,
    *,
    yaw_radians: float,
    tilt_radians: float,
    surface: SurfaceQuery | None,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    current = _selected(state, lineage_id)
    if isinstance(current, str):
        return replace(state, last_refusal=current)
    stale = _stale_refusal(state, current)
    if stale is not None:
        return replace(state, last_refusal=stale)
    if not math.isfinite(yaw_radians) or not math.isfinite(tilt_radians):
        return replace(state, last_refusal="non_finite_orientation")
    shape = replace(current.shape, yaw_radians=float(yaw_radians), tilt_radians=float(tilt_radians))
    built = _build(
        tooth_instance_id=current.tooth_instance_id,
        setup_version_id=current.setup_version_id,
        attachment_type=current.attachment_type,
        shape=shape,
        surface=surface,
        fixture=current.provenance is DataProvenance.FIXTURE,
        known_teeth=known_teeth,
        lineage_id=current.lineage_id,
        version=current.version + 1,
        parent_attachment_id=current.attachment_id,
        anchored_point=current.position,
        anchored_normal=current.surface_normal,
        anchored_face=current.surface_face,
    )
    if isinstance(built, AttachmentRefusal):
        return replace(state, last_refusal=built.reason)
    return _commit(state, _replace_lineage(state.records, built), built.lineage_id)


def resize(
    state: AttachmentEditorState,
    lineage_id: str,
    dimensions: tuple[float, float, float],
    *,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    current = _selected(state, lineage_id)
    if isinstance(current, str):
        return replace(state, last_refusal=current)
    stale = _stale_refusal(state, current)
    if stale is not None:
        return replace(state, last_refusal=stale)
    width, height, depth = dimensions
    shape = replace(current.shape, width=width, height=height, depth=depth)
    built = _build(
        tooth_instance_id=current.tooth_instance_id,
        setup_version_id=current.setup_version_id,
        attachment_type=current.attachment_type,
        shape=shape,
        surface=None,
        fixture=current.provenance is DataProvenance.FIXTURE,
        known_teeth=known_teeth,
        lineage_id=current.lineage_id,
        version=current.version + 1,
        parent_attachment_id=current.attachment_id,
        anchored_point=current.position,
        anchored_normal=current.surface_normal,
        anchored_face=current.surface_face,
    )
    if isinstance(built, AttachmentRefusal):
        return replace(state, last_refusal=built.reason)
    return _commit(state, _replace_lineage(state.records, built), built.lineage_id)


def set_type(
    state: AttachmentEditorState,
    lineage_id: str,
    attachment_type: str,
    *,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    current = _selected(state, lineage_id)
    if isinstance(current, str):
        return replace(state, last_refusal=current)
    stale = _stale_refusal(state, current)
    if stale is not None:
        return replace(state, last_refusal=stale)
    built = _build(
        tooth_instance_id=current.tooth_instance_id,
        setup_version_id=current.setup_version_id,
        attachment_type=attachment_type,
        shape=current.shape,
        surface=None,
        fixture=current.provenance is DataProvenance.FIXTURE,
        known_teeth=known_teeth,
        lineage_id=current.lineage_id,
        version=current.version + 1,
        parent_attachment_id=current.attachment_id,
        anchored_point=current.position,
        anchored_normal=current.surface_normal,
        anchored_face=current.surface_face,
    )
    if isinstance(built, AttachmentRefusal):
        return replace(state, last_refusal=built.reason)
    return _commit(state, _replace_lineage(state.records, built), built.lineage_id)


def remove_attachment(state: AttachmentEditorState, lineage_id: str) -> AttachmentEditorState:
    if _find(state.records, lineage_id) is None:
        return replace(state, last_refusal="unknown_attachment")
    remaining = tuple(item for item in state.records if item.lineage_id != lineage_id)
    return _commit(state, remaining, None)


def undo(state: AttachmentEditorState) -> AttachmentEditorState:
    if not state.undo_stack:
        return replace(state, last_refusal="undo_empty")
    previous = state.undo_stack[-1]
    return replace(
        state,
        records=previous,
        undo_stack=state.undo_stack[:-1],
        redo_stack=state.redo_stack + (state.records,),
        selected_lineage_id=previous[-1].lineage_id if previous else None,
        last_refusal=None,
    )


def redo(state: AttachmentEditorState) -> AttachmentEditorState:
    if not state.redo_stack:
        return replace(state, last_refusal="redo_empty")
    nxt = state.redo_stack[-1]
    return replace(
        state,
        records=nxt,
        undo_stack=state.undo_stack + (state.records,),
        redo_stack=state.redo_stack[:-1],
        selected_lineage_id=nxt[-1].lineage_id if nxt else None,
        last_refusal=None,
    )


def copy_attachment(state: AttachmentEditorState, lineage_id: str) -> AttachmentEditorState:
    current = _find(state.records, lineage_id)
    if current is None:
        return replace(state, last_refusal="unknown_attachment")
    template = AttachmentTemplate(current.attachment_type, current.shape)
    return replace(state, clipboard=template, last_refusal=None)


def paste_attachment(
    state: AttachmentEditorState,
    *,
    tooth_instance_id: str,
    setup_version_id: str,
    surface: SurfaceQuery | None,
    fixture: bool = False,
    known_teeth: tuple[str, ...] | None = None,
) -> AttachmentEditorState:
    if state.clipboard is None:
        return replace(state, last_refusal="clipboard_empty")
    return create_attachment(
        state,
        tooth_instance_id=tooth_instance_id,
        setup_version_id=setup_version_id,
        attachment_type=state.clipboard.attachment_type,
        shape=state.clipboard.shape,
        surface=surface,
        fixture=fixture,
        known_teeth=known_teeth,
    )


def select_attachment(
    state: AttachmentEditorState, lineage_id: str | None
) -> AttachmentEditorState:
    if lineage_id is not None and _find(state.records, lineage_id) is None:
        return replace(state, last_refusal="unknown_attachment")
    return replace(state, selected_lineage_id=lineage_id, last_refusal=None)


def arm_placement(state: AttachmentEditorState, armed: bool) -> AttachmentEditorState:
    return replace(state, place_armed=armed, last_refusal=None)


def observe_setup(state: AttachmentEditorState, setup_version_id: str) -> AttachmentEditorState:
    """Record that the setup changed. Attachment setup ids stay where they were."""
    if state.observed_setup_version_id == setup_version_id:
        return state
    return replace(state, observed_setup_version_id=setup_version_id)


def validate_attachment(
    record: AttachmentRecord,
    *,
    known_teeth: tuple[str, ...] | None,
    observed_setup_version_id: str,
) -> dict[str, object]:
    """Geometric checks. A passing mesh stays REQUIRES_REVIEW, never VERIFIED."""
    findings: list[str] = []
    if not record.tooth_instance_id:
        findings.append("missing_tooth_reference")
    elif known_teeth is not None and record.tooth_instance_id not in known_teeth:
        findings.append("orphan_tooth_reference")
    if not record.setup_version_id:
        findings.append("missing_setup_version")
    if record.setup_version_id != observed_setup_version_id:
        findings.append("setup_identity_mismatch")
    if not _finite_vec(record.position) or not _finite_vec(record.orientation):
        findings.append("non_finite_transform")
    elif not _orientation_ok(record.orientation):
        findings.append("invalid_orientation")
    if not _dimensions_ok(record.shape):
        findings.append("invalid_dimensions")
    if not record.vertices or not record.faces:
        findings.append("orphan_geometry")
    mesh_check = GeometricValidationEngine().check_mesh(record.vertices, record.faces)
    if not mesh_check["passed"]:
        findings.append(str(mesh_check["reason"]))
    if record.truth_class != TRUTH_CLASS or record.verified:
        findings.append("clinical_truth_leak")
    if record.clinical_prescription or record.clinical_axes or record.occlusion:
        findings.append("clinical_truth_leak")
    if record.provenance is DataProvenance.CLINICALLY_REVIEWED:
        findings.append("clinical_truth_leak")
    digest = _mesh_hash(record.vertices, record.faces)
    if digest != record.mesh_hash:
        findings.append("mesh_hash_mismatch")
    stale = record.setup_version_id != observed_setup_version_id
    status = record.validation_status
    if stale and "clinical_truth_leak" not in findings:
        status = "STALE"
    if findings and not stale:
        status = "INVALID"
    elif findings and stale and set(findings) <= {"setup_identity_mismatch"}:
        status = "STALE"
    elif findings:
        status = "INVALID"
    return {
        "status": status,
        "findings": tuple(findings),
        "mesh_check": mesh_check["passed"],
        "truth_class": record.truth_class,
        "verified": False,
        "clinical_prescription": False,
        "authority": "GeometricValidationEngine",
        "downstream": {name: "NOT_AVAILABLE" for name in record.downstream},
    }


def _build(
    *,
    tooth_instance_id: str,
    setup_version_id: str,
    attachment_type: str,
    shape: AttachmentShape,
    surface: SurfaceQuery | None,
    fixture: bool,
    known_teeth: tuple[str, ...] | None,
    lineage_id: str | None,
    version: int,
    parent_attachment_id: str | None,
    anchored_point: tuple[float, float, float] | None = None,
    anchored_normal: tuple[float, float, float] | None = None,
    anchored_face: int | None = None,
) -> AttachmentRecord | AttachmentRefusal:
    if not tooth_instance_id:
        return AttachmentRefusal("NOT_AVAILABLE", "missing_tooth_reference", None, setup_version_id)
    if known_teeth is not None and tooth_instance_id not in known_teeth:
        return AttachmentRefusal(
            "NOT_AVAILABLE", "missing_tooth_reference", tooth_instance_id, setup_version_id
        )
    if not setup_version_id:
        return AttachmentRefusal("NOT_AVAILABLE", "missing_setup_version", tooth_instance_id, None)
    if attachment_type not in {"rectangular", "ellipsoid"}:
        return AttachmentRefusal(
            "NOT_AVAILABLE", "unknown_attachment_type", tooth_instance_id, setup_version_id
        )
    if not _dimensions_ok(shape) or not math.isfinite(shape.yaw_radians) or not math.isfinite(
        shape.tilt_radians
    ):
        return AttachmentRefusal(
            "INVALID", "invalid_dimensions", tooth_instance_id, setup_version_id
        )
    placed = _place(surface, anchored_point, anchored_normal, anchored_face)
    if isinstance(placed, AttachmentRefusal):
        return replace(
            placed,
            tooth_instance_id=tooth_instance_id,
            setup_version_id=setup_version_id,
        )
    point, normal, face_index = placed
    orientation = _frame(normal, shape.yaw_radians, shape.tilt_radians)
    if orientation is None:
        return AttachmentRefusal(
            "NOT_AVAILABLE", "surface_frame_unavailable", tooth_instance_id, setup_version_id
        )
    local = generate_local_mesh(attachment_type, shape)
    if local is None:
        return AttachmentRefusal(
            "INVALID", "mesh_generation_failed", tooth_instance_id, setup_version_id
        )
    local_vertices, faces = local
    world = _transform(local_vertices, orientation, point, normal, shape.depth)
    mesh_check = GeometricValidationEngine().check_mesh(world, faces)
    if not mesh_check["passed"]:
        return AttachmentRefusal(
            "INVALID", str(mesh_check["reason"]), tooth_instance_id, setup_version_id
        )
    lineage = lineage_id or _hash(
        f"{tooth_instance_id}|{setup_version_id}|{attachment_type}|{point}|{version}"
    )
    mesh_hash = _mesh_hash(world, faces)
    attachment_id = _hash(
        json.dumps(
            {
                "lineage": lineage,
                "version": version,
                "parent": parent_attachment_id,
                "tooth": tooth_instance_id,
                "setup": setup_version_id,
                "algorithm": ALGORITHM,
                "algorithm_version": ALGORITHM_VERSION,
                "type": attachment_type,
                "shape": list(shape.dimensions) + [shape.yaw_radians, shape.tilt_radians],
                "position": list(point),
                "orientation": list(orientation),
                "mesh": mesh_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return AttachmentRecord(
        attachment_id=attachment_id,
        lineage_id=lineage,
        tooth_instance_id=tooth_instance_id,
        setup_version_id=setup_version_id,
        source="doctor",
        provenance=DataProvenance.FIXTURE if fixture else DataProvenance.GENERATED,
        truth_class=TRUTH_CLASS,
        attachment_type=attachment_type,
        shape=shape,
        position=point,
        orientation=orientation,
        surface_face=face_index,
        surface_normal=normal,
        vertices=world,
        faces=faces,
        mesh_hash=mesh_hash,
        version=version,
        parent_attachment_id=parent_attachment_id,
        created_at=f"lineage:{lineage}:v{version}",
        validation_status="REQUIRES_REVIEW",
        downstream=DOWNSTREAM,
    )


def _place(
    surface: SurfaceQuery | None,
    anchored_point: tuple[float, float, float] | None,
    anchored_normal: tuple[float, float, float] | None,
    anchored_face: int | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], int] | AttachmentRefusal:
    if surface is None:
        if anchored_point is None or anchored_normal is None or anchored_face is None:
            return AttachmentRefusal("NOT_AVAILABLE", "surface_geometry_absent")
        if not _finite_vec(anchored_point) or not _finite_vec(anchored_normal):
            return AttachmentRefusal("INVALID", "non_finite_transform")
        return anchored_point, _unit(anchored_normal), anchored_face
    if surface.presentation:
        return AttachmentRefusal("NOT_AVAILABLE", "presentation_geometry_excluded")
    mesh = _tooth_mesh(surface.vertices, surface.faces)
    if mesh is None:
        return AttachmentRefusal("NOT_AVAILABLE", "surface_geometry_absent")
    query = np.asarray(surface.query_point, dtype=np.float64)
    if query.shape != (3,) or not np.all(np.isfinite(query)):
        return AttachmentRefusal("NOT_AVAILABLE", "surface_geometry_absent")
    try:
        closest, _distance, face_ids = trimesh.proximity.closest_point(mesh, query.reshape(1, 3))
    except (ValueError, IndexError, RuntimeError, FloatingPointError):
        return AttachmentRefusal("NOT_AVAILABLE", "surface_geometry_absent")
    point = np.asarray(closest[0], dtype=np.float64)
    face_index = int(face_ids[0])
    if not np.all(np.isfinite(point)) or face_index < 0 or face_index >= len(mesh.faces):
        return AttachmentRefusal("NOT_AVAILABLE", "surface_geometry_absent")
    triangle = np.asarray(mesh.triangles[face_index], dtype=np.float64)
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    length = float(np.linalg.norm(normal))
    if length <= 1e-12 or not np.isfinite(length):
        return AttachmentRefusal("NOT_AVAILABLE", "surface_frame_unavailable")
    normal = normal / length
    if float(np.dot(query - point, normal)) < 0.0:
        normal = -normal
    return _vec3(point), _vec3(normal), face_index


def _tooth_mesh(vertices, faces) -> trimesh.Trimesh | None:
    if vertices is None or faces is None:
        return None
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 3:
        return None
    if triangles.ndim != 2 or triangles.shape[0] < 1 or triangles.shape[1] != 3:
        return None
    check = GeometricValidationEngine().check_mesh(points, triangles)
    if not check["passed"]:
        return None
    return trimesh.Trimesh(vertices=points, faces=triangles, process=False)


def _frame(
    normal: tuple[float, float, float],
    yaw: float,
    tilt: float,
) -> tuple[float, float, float, float, float, float, float, float, float] | None:
    z = np.asarray(normal, dtype=np.float64)
    length = float(np.linalg.norm(z))
    if length <= 1e-12 or not np.isfinite(length):
        return None
    z = z / length
    helper = np.array([0.0, 1.0, 0.0]) if abs(float(z[1])) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x_length = float(np.linalg.norm(x))
    if x_length <= 1e-12:
        return None
    x = x / x_length
    y = np.cross(z, x)
    cosine, sine = math.cos(yaw), math.sin(yaw)
    x2 = x * cosine + y * sine
    y2 = -x * sine + y * cosine
    cosine_t, sine_t = math.cos(tilt), math.sin(tilt)
    y3 = y2 * cosine_t + z * sine_t
    z3 = np.cross(x2, y3)
    z_length = float(np.linalg.norm(z3))
    y_length = float(np.linalg.norm(y3))
    if z_length <= 1e-12 or y_length <= 1e-12:
        return None
    y3 = y3 / y_length
    z3 = z3 / z_length
    x3 = np.cross(y3, z3)
    columns = (x3, y3, z3)
    flat = tuple(float(value) for axis in columns for value in axis)
    if len(flat) != 9 or not _finite_vec(flat):
        return None
    return flat  # type: ignore[return-value]


def _transform(local, orientation, point, normal, depth):
    # Rows of the stored matrix are the local axes. local @ rotation maps local +Z onto the normal.
    rotation = np.asarray(orientation, dtype=np.float64).reshape(3, 3)
    offset = np.asarray(point, dtype=np.float64) + np.asarray(normal, dtype=np.float64) * (
        depth / 2.0
    )
    world = np.asarray(local, dtype=np.float64) @ rotation + offset
    return _round_vertices(tuple(tuple(float(value) for value in row) for row in world))


def _box(half: tuple[float, float, float]):
    hx, hy, hz = half
    vertices = (
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )
    faces = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    )
    return vertices, _outward(vertices, faces)


def _ellipsoid(half: tuple[float, float, float], rings: int, segments: int):
    if rings != ELLIPSOID_RINGS or segments != ELLIPSOID_SEGMENTS:
        rings, segments = ELLIPSOID_RINGS, ELLIPSOID_SEGMENTS
    hx, hy, hz = half
    vertices: list[tuple[float, float, float]] = [(0.0, 0.0, hz)]
    for index in range(1, rings):
        phi = math.pi * index / rings
        for step in range(segments):
            theta = 2.0 * math.pi * step / segments
            vertices.append(
                (
                    hx * math.sin(phi) * math.cos(theta),
                    hy * math.sin(phi) * math.sin(theta),
                    hz * math.cos(phi),
                )
            )
    vertices.append((0.0, 0.0, -hz))
    south = len(vertices) - 1

    def ring_start(index: int) -> int:
        return 1 + (index - 1) * segments

    faces: list[tuple[int, int, int]] = []
    for step in range(segments):
        faces.append((0, ring_start(1) + step, ring_start(1) + (step + 1) % segments))
    for index in range(1, rings - 1):
        for step in range(segments):
            a = ring_start(index) + step
            b = ring_start(index) + (step + 1) % segments
            c = ring_start(index + 1) + (step + 1) % segments
            d = ring_start(index + 1) + step
            faces.append((a, b, c))
            faces.append((a, c, d))
    last = rings - 1
    for step in range(segments):
        a = ring_start(last) + step
        b = ring_start(last) + (step + 1) % segments
        faces.append((a, south, b))
    return tuple(vertices), _outward(tuple(vertices), tuple(faces))


def _outward(vertices, faces) -> tuple[tuple[int, int, int], ...]:
    points = np.asarray(vertices, dtype=np.float64)
    fixed: list[tuple[int, int, int]] = []
    for a, b, c in faces:
        triangle = points[[a, b, c]]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if float(np.dot(normal, triangle.mean(axis=0))) < 0.0:
            fixed.append((a, c, b))
        else:
            fixed.append((int(a), int(b), int(c)))
    return tuple(fixed)


def _dimensions_ok(shape: AttachmentShape) -> bool:
    values = (shape.width, shape.height, shape.depth)
    return all(math.isfinite(value) and MIN_DIMENSION <= value <= MAX_DIMENSION for value in values)


def _finite_vec(values) -> bool:
    return all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in values)


def _orientation_ok(orientation) -> bool:
    if len(orientation) != 9:
        return False
    matrix = np.asarray(orientation, dtype=np.float64).reshape(3, 3)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(np.abs(norms - 1.0) > 1e-3):
        return False
    return float(np.linalg.det(matrix)) > 0.5


def _unit(values: tuple[float, float, float]) -> tuple[float, float, float]:
    vector = np.asarray(values, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        return values
    return _vec3(vector / length)


def _vec3(values) -> tuple[float, float, float]:
    return tuple(round(float(value), 9) for value in values)  # type: ignore[return-value]


def _round_vertices(vertices) -> tuple[tuple[float, float, float], ...]:
    return tuple(_vec3(row) for row in vertices)


def _mesh_hash(vertices, faces) -> str:
    return _hash(json.dumps({"v": vertices, "f": faces}, separators=(",", ":")))


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _find(records: tuple[AttachmentRecord, ...], lineage_id: str) -> AttachmentRecord | None:
    return next((item for item in records if item.lineage_id == lineage_id), None)


def _selected(state: AttachmentEditorState, lineage_id: str) -> AttachmentRecord | str:
    found = _find(state.records, lineage_id)
    if found is None:
        return "unknown_attachment"
    return found


def _stale_refusal(state: AttachmentEditorState, record: AttachmentRecord) -> str | None:
    if record.setup_version_id != state.observed_setup_version_id:
        return "stale_setup_version"
    return None


def _replace_lineage(
    records: tuple[AttachmentRecord, ...],
    updated: AttachmentRecord,
) -> tuple[AttachmentRecord, ...]:
    return tuple(updated if item.lineage_id == updated.lineage_id else item for item in records)


def _commit(
    state: AttachmentEditorState,
    records: tuple[AttachmentRecord, ...],
    selected: str | None,
) -> AttachmentEditorState:
    return replace(
        state,
        records=records,
        undo_stack=state.undo_stack + (state.records,),
        redo_stack=(),
        selected_lineage_id=selected,
        place_armed=False,
        last_refusal=None,
    )
