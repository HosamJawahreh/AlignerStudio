"""Typed S14 inputs and fitted surface outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class S14SurfaceInput:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray
    normals: np.ndarray
    curvature_proxy: np.ndarray
    inferred_attribution_faces: np.ndarray
    cervical_boundary_edges: np.ndarray


@dataclass(frozen=True)
class S14ToothInput:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    fdi_candidate: int | None
    identity_state: str
    surface: S14SurfaceInput


@dataclass(frozen=True)
class S14ArchInput:
    arch: str
    teeth: tuple[S14ToothInput, ...]
    gingiva: S14SurfaceInput
    uncertain: S14SurfaceInput
    source_sha256: str
    s13_run_id: str
    s13_metadata_sha256: str
    segmentation_sha256: str
    identity_sha256: str | None
    source_region_counts: dict[str, int]
    source_region_areas_mm2: dict[str, float]


@dataclass(frozen=True)
class S14Surface:
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray
    face_inferred_attribution: np.ndarray
    source_vertex_count: int
    boundary_edges: np.ndarray
    cervical_boundary_edges: np.ndarray
    report: dict[str, Any]


@dataclass(frozen=True)
class S14Tooth:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    fdi_candidate: int | None
    identity_state: str
    surface: S14Surface


@dataclass(frozen=True)
class S14ArchResult:
    arch: str
    teeth: tuple[S14Tooth, ...]
    gingiva: S14Surface
    gingiva_primary: S14Surface
    uncertain: S14SurfaceInput
    report: dict[str, Any]
