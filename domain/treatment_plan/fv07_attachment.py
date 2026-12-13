"""FV-07 attachment solid. A mesh with a transform, not a status flag.

Generated geometry is DERIVED_GEOMETRY. Placement never sets VERIFIED and never
claims a clinical axis, a prescription, or occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass

from domain.case.provenance import DataProvenance

FRAME_CONVENTION = "geometric_surface_normal_v1"
PLACEMENT = "base_center_on_surface"
TRUTH_CLASS = "DERIVED_GEOMETRY"
ELLIPSOID_RINGS = 4
ELLIPSOID_SEGMENTS = 8


@dataclass(frozen=True)
class AttachmentShape:
    """Parametric size and the geometric angles applied on top of the surface frame."""

    width: float
    height: float
    depth: float
    yaw_radians: float = 0.0
    tilt_radians: float = 0.0
    frame_convention: str = FRAME_CONVENTION
    placement: str = PLACEMENT
    ellipsoid_rings: int = ELLIPSOID_RINGS
    ellipsoid_segments: int = ELLIPSOID_SEGMENTS

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return (self.width, self.height, self.depth)

    @property
    def scale(self) -> tuple[float, float, float]:
        """Scale and dimensions are one triple. There is no second hidden scale."""
        return self.dimensions


@dataclass(frozen=True)
class AttachmentRecord:
    """One immutable attachment version."""

    attachment_id: str
    lineage_id: str
    tooth_instance_id: str
    setup_version_id: str
    source: str
    provenance: DataProvenance
    truth_class: str
    attachment_type: str
    shape: AttachmentShape
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float, float, float, float, float, float]
    surface_face: int
    surface_normal: tuple[float, float, float]
    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]
    mesh_hash: str
    version: int
    parent_attachment_id: str | None
    created_at: str
    validation_status: str
    author: str = "doctor"
    clinical_prescription: bool = False
    clinical_axes: bool = False
    occlusion: bool = False
    verified: bool = False
    downstream: tuple[str, ...] = (
        "staging_attachment_timing",
        "manufacturing_relief",
        "aligner_shell",
    )

    def __post_init__(self) -> None:
        if self.truth_class != TRUTH_CLASS:
            raise ValueError("Attachment geometry is DERIVED_GEOMETRY")
        if self.verified or self.truth_class == "VERIFIED":
            raise ValueError("Attachment generation cannot set VERIFIED")
        if self.clinical_prescription or self.clinical_axes or self.occlusion:
            raise ValueError("Attachment geometry is not clinical truth")
        if self.provenance is DataProvenance.CLINICALLY_REVIEWED:
            raise ValueError("Placement is not clinical review")
        if self.validation_status == "VERIFIED":
            raise ValueError("Attachment validation cannot be VERIFIED")
