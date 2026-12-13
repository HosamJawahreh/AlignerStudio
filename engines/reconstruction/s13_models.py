"""Typed S13 geometry inputs and artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from domain.resource_paths import resource_path

METHOD = "s13_tgnet_source_constrained_arch_reconstruction"
METHOD_VERSION = "1.0.0"
OUTPUT_ROOT = resource_path("data", "s13_reconstruction")
REGION_CODES = {"uncertain": 0, "gingiva": 1, "tooth": 2, "inferred_gingiva": 3}


@dataclass(frozen=True)
class S13Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray


@dataclass(frozen=True)
class S13Tooth:
    instance_id: int
    tooth_ref: str
    fdi_label: int | None
    identity_state: str
    fdi_candidate: int | None
    mesh: S13Mesh


@dataclass(frozen=True)
class S13ArchResult:
    arch: str
    vertices: np.ndarray
    faces: np.ndarray
    source_face_ids: np.ndarray
    face_instance_labels: np.ndarray
    face_semantic_labels: np.ndarray
    face_regions: np.ndarray
    source_face_normals: np.ndarray
    source_vertex_normals: np.ndarray
    source_curvature_proxy: np.ndarray
    teeth: tuple[S13Tooth, ...]
    gingiva: S13Mesh
    gingiva_primary: S13Mesh
    gingiva_detached: S13Mesh
    gingiva_measured: S13Mesh
    gingiva_inferred: S13Mesh
    uncertain: S13Mesh
    cervical_boundary_edges: np.ndarray
    report: dict[str, Any]


class S13ReconstructionError(ValueError):
    """Invalid or inconsistent S13 input data."""
