"""Independent S7.9 arch-level gingiva envelope candidate (never production STL)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def generate_arch_gingiva_envelope(
    teeth: list[dict[str, Any]],
    reference_points: np.ndarray,
    *,
    voxel_mm: float = 0.45,
    envelope_radius_mm: float = 1.0,
    max_grid_voxels: int = 5_000_000,
    tooth_clearance_mm: float = 0.15,
    cervical_attachment_band_mm: float = 0.35,
) -> dict[str, Any]:
    """Extract a single implicit envelope from scan support and cervical curves.

    This is an unvalidated research candidate. The field is a union of bounded-radius
    balls centered on observed gum samples and actual cervical-loop vertices. Original
    tooth geometry is used only as immutable collision obstacles.
    """
    import meshlib.mrmeshnumpy as mn
    import meshlib.mrmeshpy as mr

    from engines.reconstruction.gingiva_design import extract_cervical_margin
    from engines.reconstruction.gingiva_presentation import to_mesh
    from engines.reconstruction.mesh_integrity import audit_mesh

    support = np.asarray(reference_points, dtype=np.float64)
    if (
        support.ndim != 2
        or support.shape[1] != 3
        or not len(support)
        or not np.isfinite(support).all()
    ):
        raise ValueError("reference_points must be a finite Nx3 array")
    if not 0.2 <= voxel_mm <= 1.0 or not 0.35 <= envelope_radius_mm <= 2.0:
        raise ValueError("voxel/radius outside safe research bounds")
    margins = []
    frozen = []
    for tooth in teeth:
        v = np.asarray(tooth["vertices"], dtype=np.float64)
        f = np.asarray(tooth["faces"], dtype=np.int64)
        frozen.append((v.copy(), f.copy()))
        supplied = tooth.get("cervical_boundary_vertex_ids")
        loop = (
            np.asarray(supplied, dtype=np.int64)
            if supplied is not None
            else extract_cervical_margin(v, f)
        )
        margins.append(v[loop])
    centers = np.vstack([support, *margins])
    padding = envelope_radius_mm + 2 * voxel_mm
    lower = centers.min(axis=0) - padding
    upper = centers.max(axis=0) + padding
    dims_np = np.ceil((upper - lower) / voxel_mm).astype(int) + 1
    if int(np.prod(dims_np, dtype=np.int64)) > max_grid_voxels:
        raise ValueError(f"implicit grid exceeds voxel budget: {dims_np.tolist()}")
    dims = mr.Vector3i(*map(int, dims_np))
    step = mr.Vector3f(voxel_mm, voxel_mm, voxel_mm)
    tree = cKDTree(centers)
    margin_tree = cKDTree(np.vstack(margins))
    tooth_obstacles = []
    for tooth in teeth:
        tooth_mesh = to_mesh(np.asarray(tooth["vertices"]), np.asarray(tooth["faces"]))
        tooth_obstacles.append(
            (
                mr.MeshPart(tooth_mesh),
                np.asarray(tooth["vertices"], dtype=np.float64).min(axis=0),
                np.asarray(tooth["vertices"], dtype=np.float64).max(axis=0),
            )
        )

    def field(index):
        point = lower + np.array([index.x, index.y, index.z], dtype=np.float64) * voxel_mm
        envelope_sdf = float(tree.query(point, k=1)[0] - envelope_radius_mm)
        cervical = margin_tree.query(point, k=1)[0] <= cervical_attachment_band_mm
        exclusion = -np.inf
        for obstacle, lo, hi in tooth_obstacles:
            if np.any(point < lo - tooth_clearance_mm) or np.any(point > hi + tooth_clearance_mm):
                continue
            signed = mr.findSignedDistance(mr.Vector3f(*map(float, point)), obstacle).dist
            allowed_clearance = 0.0 if cervical else tooth_clearance_mm
            exclusion = max(exclusion, allowed_clearance - float(signed))
        return float(max(envelope_sdf, exclusion))

    volume = mr.FunctionVolume(mr.func_float_from_Vector3_int(field), dims, step)
    params = mr.MarchingCubesParams()
    params.origin = mr.Vector3f(*map(float, lower))
    params.iso = 0.0
    params.lessInside = True
    mesh = mr.marchingCubes(volume, params)
    vertices = mn.getNumpyVerts(mesh).astype(np.float64)
    faces = mn.getNumpyFaces(mesh.topology).astype(np.int64)
    topology = audit_mesh(vertices, faces)
    if any(
        not np.array_equal(np.asarray(t["vertices"]), old_v)
        or not np.array_equal(np.asarray(t["faces"]), old_f)
        for t, (old_v, old_f) in zip(teeth, frozen, strict=True)
    ):
        raise RuntimeError("protected tooth geometry changed")
    design_part = mr.MeshPart(mesh)
    collisions = [
        int(
            mr.findCollidingTriangles(
                design_part, mr.MeshPart(to_mesh(np.asarray(t["vertices"]), np.asarray(t["faces"])))
            ).size()
        )
        for t in teeth
    ]
    return {
        "vertices": vertices,
        "faces": faces,
        "topology": topology,
        "tooth_intersection_pair_counts": collisions,
        "voxel_mm": voxel_mm,
        "tooth_clearance_mm": tooth_clearance_mm,
        "cervical_attachment_band_mm": cervical_attachment_band_mm,
        "envelope_radius_mm": envelope_radius_mm,
        "support_point_count": int(len(centers)),
        "grid_dimensions": dims_np.tolist(),
        "candidate_only": True,
        "requires_review": True,
    }
