"""Triangle adjacency graph for segmentation boundary refinement.

Deterministic. Does not copy source geometry; indexes source faces only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FACE_GRAPH_VERSION = "ux2r_face_graph_v1"


@dataclass(frozen=True)
class FaceGraph:
    """Local triangle adjacency with geometric features."""

    version: str
    face_count: int
    centroids: np.ndarray  # (F, 3)
    normals: np.ndarray  # (F, 3)
    areas: np.ndarray  # (F,)
    neighbors: tuple[tuple[int, ...], ...]  # per-face neighbor face IDs
    dihedral: tuple[tuple[float, ...], ...]  # dihedral (rad) aligned with neighbors
    edge_keys: tuple[tuple[tuple[int, int], ...], ...]  # shared edge key per neighbor

    def to_meta(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "face_count": self.face_count,
            "mean_neighbors": float(np.mean([len(n) for n in self.neighbors]))
            if self.face_count
            else 0.0,
        }


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def build_face_graph(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> FaceGraph:
    """Build deterministic face adjacency from source mesh triangles."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n = len(tris)
    if n == 0:
        return FaceGraph(
            version=FACE_GRAPH_VERSION,
            face_count=0,
            centroids=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            areas=np.zeros((0,), dtype=np.float64),
            neighbors=(),
            dihedral=(),
            edge_keys=(),
        )

    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross.copy()
    lengths = np.linalg.norm(normals, axis=1)
    ok = lengths > 1e-12
    normals[ok] /= lengths[ok, None]
    normals[~ok] = np.array([0.0, 0.0, 1.0])
    centroids = (a + b + c) / 3.0

    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (i, j, k) in enumerate(tris):
        for u, v in ((int(i), int(j)), (int(j), int(k)), (int(k), int(i))):
            edge_to_faces.setdefault(_edge_key(u, v), []).append(fi)

    neigh: list[list[int]] = [[] for _ in range(n)]
    dih: list[list[float]] = [[] for _ in range(n)]
    ekeys: list[list[tuple[int, int]]] = [[] for _ in range(n)]

    for key, flist in edge_to_faces.items():
        if len(flist) < 2:
            continue
        # Manifold: pair first two; extra rare — connect all pairs deterministically.
        for ia in range(len(flist)):
            for ib in range(ia + 1, len(flist)):
                fa, fb = flist[ia], flist[ib]
                na, nb = normals[fa], normals[fb]
                # Dihedral via normals: 0 = coplanar same side, π = fold.
                cosang = float(np.clip(np.dot(na, nb), -1.0, 1.0))
                angle = float(np.arccos(cosang))
                neigh[fa].append(fb)
                neigh[fb].append(fa)
                dih[fa].append(angle)
                dih[fb].append(angle)
                ekeys[fa].append(key)
                ekeys[fb].append(key)

    # Stable neighbor order
    for fi in range(n):
        order = sorted(range(len(neigh[fi])), key=lambda t: neigh[fi][t])
        neigh[fi] = [neigh[fi][t] for t in order]
        dih[fi] = [dih[fi][t] for t in order]
        ekeys[fi] = [ekeys[fi][t] for t in order]

    return FaceGraph(
        version=FACE_GRAPH_VERSION,
        face_count=n,
        centroids=centroids,
        normals=normals,
        areas=areas,
        neighbors=tuple(tuple(x) for x in neigh),
        dihedral=tuple(tuple(x) for x in dih),
        edge_keys=tuple(tuple(x) for x in ekeys),
    )
