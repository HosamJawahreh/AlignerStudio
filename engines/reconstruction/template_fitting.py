"""Shape-prior helpers for automatic tooth reconstruction.

No external proprietary tooth templates are bundled.
Family classification is PRESENTATION/RECONSTRUCTION metadata only — not FDI.
Self-derived low-frequency priors are lawful and patient-specific.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import trimesh


class PresentationFamily(str, Enum):
    INCISOR = "INCISOR"
    CANINE = "CANINE"
    PREMOLAR = "PREMOLAR"
    MOLAR = "MOLAR"
    UNKNOWN = "UNKNOWN"


FAMILY_TRUTH = "INFERRED_FOR_RECONSTRUCTION"


@dataclass(frozen=True)
class FamilyHint:
    family: PresentationFamily
    truth: str
    evidence: dict[str, float]


def classify_presentation_family(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    arch_tooth_count: int | None = None,
) -> FamilyHint:
    """Geometric family hint from PCA extents — never clinical FDI."""
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    if mesh.is_empty or len(mesh.vertices) < 8:
        return FamilyHint(PresentationFamily.UNKNOWN, FAMILY_TRUTH, {})
    try:
        extents = np.sort(mesh.bounding_box.extents)[::-1]
    except Exception:
        extents = np.sort(np.ptp(mesh.vertices, axis=0))[::-1]
    volume = float(mesh.volume) if mesh.is_volume else float(mesh.convex_hull.volume)
    area = float(mesh.area)
    elong = float(extents[0] / max(extents[2], 1e-6))
    flat = float(extents[1] / max(extents[2], 1e-6))
    evidence = {
        "extent0": float(extents[0]),
        "extent1": float(extents[1]),
        "extent2": float(extents[2]),
        "elongation": elong,
        "flatness": flat,
        "volume": volume,
        "area": area,
    }
    # Heuristic bins — presentation metadata only.
    if volume > 180.0 or (extents[0] > 9.5 and flat > 1.35):
        fam = PresentationFamily.MOLAR
    elif volume > 70.0 and elong < 2.2:
        fam = PresentationFamily.PREMOLAR
    elif elong > 2.4 and extents[2] < 5.5:
        fam = PresentationFamily.INCISOR
    elif elong > 1.9:
        fam = PresentationFamily.CANINE
    else:
        fam = PresentationFamily.PREMOLAR
    _ = arch_tooth_count  # reserved; do not map instance index → FDI
    return FamilyHint(fam, FAMILY_TRUTH, evidence)


def build_self_shape_prior(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    smooth_iterations: int = 40,
    alpha: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Low-frequency prior from the same tooth via Laplacian smoothing.

    Lawful substitute when no external template library exists.
    Labeled as SELF_SHAPE_PRIOR / INFERRED_FOR_RECONSTRUCTION.
    """
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64).copy(),
        faces=np.asarray(faces, dtype=np.int64).copy(),
        process=False,
    )
    if mesh.is_empty:
        return mesh.vertices, mesh.faces
    # Uniform Laplacian-like smooth on vertices (cotangent-free, deterministic).
    verts = mesh.vertices.copy()
    faces_i = mesh.faces
    n = len(verts)
    # adjacency
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b, c in faces_i:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    for _ in range(max(1, smooth_iterations)):
        nxt = verts.copy()
        for i in range(n):
            nbrs = adj[i]
            if not nbrs:
                continue
            mean = verts[list(nbrs)].mean(axis=0)
            nxt[i] = (1.0 - alpha) * verts[i] + alpha * mean
        verts = nxt
    return verts, faces_i


def blend_prior_with_source(
    prior_vertices: np.ndarray,
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    *,
    crown_blend: float = 0.75,
) -> np.ndarray:
    """Pull prior vertices toward source surface (patient-specific crown)."""
    src = trimesh.Trimesh(
        vertices=np.asarray(source_vertices, dtype=np.float64),
        faces=np.asarray(source_faces, dtype=np.int64),
        process=False,
    )
    prior = np.asarray(prior_vertices, dtype=np.float64).copy()
    if src.is_empty or len(prior) == 0:
        return prior
    try:
        closest, _d, _ = trimesh.proximity.closest_point(src, prior)
        blend = float(np.clip(crown_blend, 0.0, 1.0))
        return (1.0 - blend) * prior + blend * np.asarray(closest, dtype=np.float64)
    except Exception:
        return prior
