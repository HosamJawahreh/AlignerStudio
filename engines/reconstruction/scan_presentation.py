"""Color + gingiva presence investigation on real scan inputs (UX-2R Phase 6–7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def inspect_scan_colors(path: str | Path) -> dict[str, Any]:
    mesh = trimesh.load(path, force="mesh", process=False)
    visual = getattr(mesh, "visual", None)
    has_vertex_colors = False
    has_uv = False
    has_texture = False
    material_name = None
    if visual is not None:
        kind = getattr(visual, "kind", None)
        if kind == "vertex":
            has_vertex_colors = True
        if getattr(visual, "uv", None) is not None:
            try:
                has_uv = len(visual.uv) > 0
            except Exception:
                has_uv = False
        material = getattr(visual, "material", None)
        if material is not None:
            material_name = type(material).__name__
            image = getattr(material, "image", None)
            has_texture = image is not None
    return {
        "path": str(path),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "has_vertex_colors": has_vertex_colors,
        "has_uv": has_uv,
        "has_texture": has_texture,
        "material_name": material_name,
        "recommendation": (
            "preserve_optional_source_color"
            if has_vertex_colors or has_texture
            else "use_professional_presentation_materials"
        ),
        "claim": "Generated presentation materials are not patient-observed colors.",
    }


def gingiva_strategy_from_labels(
    *,
    gingiva_face_count: int,
    tooth_face_count: int,
    mixed_face_count: int,
) -> dict[str, Any]:
    if gingiva_face_count >= max(200, tooth_face_count // 20):
        priority = "OBSERVED_SOURCE_GINGIVA"
        action = "extract_and_clean_source_gingiva"
    elif gingiva_face_count > 0:
        priority = "DERIVED_SOURCE_SURFACE_GINGIVA"
        action = "extract_sparse_source_gingiva_plus_boundary_completion"
    else:
        priority = "PRESENTATION_ONLY_SYNTHETIC_COMPLETION"
        action = "synthetic_completion_only_where_missing"
    return {
        "gingiva_face_count": gingiva_face_count,
        "tooth_face_count": tooth_face_count,
        "mixed_face_count": mixed_face_count,
        "priority": priority,
        "action": action,
        "synthetic_loft_preferred": False,
        "note": (
            "Priority: OBSERVED SOURCE GINGIVA > DERIVED SOURCE-SURFACE GINGIVA > "
            "PRESENTATION-ONLY SYNTHETIC COMPLETION"
        ),
    }


def estimate_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return np.asarray(mesh.vertex_normals, dtype=np.float64)
