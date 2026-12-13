"""Rebuild Scans — "Finishing scan base": bounded fillet of the R14.3 base seam.

PRESENTATION_ONLY / DERIVED_GEOMETRY. The R14.3 Product Extrude base meets the scanned gingiva
along a single loop (the controlled-surface cut). The generated wall below it is a sparse
64-sample loft, so the junction reads as a hard horizontal crease and the wall as faceted bands.

This module rebuilds only that junction, with MeshLib operators (no custom mesh algorithm):

1. classify base vertices: on a tooth / scanned gingiva / generated wall / floor;
2. region = scanned-gingiva band just above the junction (far from every tooth) + the generated
   wall above the floor;
3. ``subdivideMesh`` the region faces (the loft is too coarse to carry a curved transition);
4. ``positionVertsSmoothly`` (bilaplacian fairing, smooth across the region boundary) over the
   region, with everything else fixed;
5. bound the result: scanned-gingiva vertices blend back to their position across the band and
   never move more than ``max_move_mm``; generated vertices never move outward more than
   ``max_outward_mm`` (no anterior flare) nor more than ``max_wall_move_mm``.

Teeth, the cervical zone, the floor and every vertex outside the region are bit-identical. The
accepted base, the source upload and the segmented teeth are inputs only.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from engines.reconstruction import gingiva_presentation as gp

ALGORITHM = "meshlib_base_seam_fillet_subdivide_bilaplacian_bounded"
ALGORITHM_VERSION = "1.1.0"
TRUTH_CLASS = "PRESENTATION_ONLY_DERIVED_GEOMETRY"


@dataclass(frozen=True)
class BaseFinishParams:
    include_wall: bool = True
    # Broader transition bands let fairing absorb low-amplitude boundary noise while the
    # tooth-clearance and movement bounds below keep it out of crown anatomy.
    source_band_mm: float = 2.4
    tooth_clearance_mm: float = 2.5
    wall_band_mm: float = 4.5
    floor_clearance_mm: float = 0.6
    # The prior 0.6 mm loft retained visible facets on wide, curved arches.
    subdivide_max_edge_mm: float = 0.35
    max_edge_splits: int = 600_000
    max_move_mm: float = 1.2
    max_wall_move_mm: float = 3.0
    max_outward_mm: float = 0.3
    on_source_mm: float = gp.ON_SOURCE_MM


DEFAULT_PARAMS = BaseFinishParams()


def params_for_arch(arch: str) -> BaseFinishParams:
    """Choose a tested fairing resolution for each scan class; keep safety limits identical."""
    if arch == "lower":
        # The lower real scan self-intersects under the finer upper profile. This tested
        # resolution still softens its seam while passing the unchanged collision gate.
        return BaseFinishParams(source_band_mm=2.0, wall_band_mm=4.0, subdivide_max_edge_mm=0.5)
    return DEFAULT_PARAMS


class BaseFinishError(RuntimeError):
    pass


def _log(message: str) -> None:
    import os

    if os.environ.get("ALIGNERSTUDIO_BASE_FINISH_DEBUG"):
        print(f"[base_finishing] {message}", flush=True)


def _ml():
    import meshlib.mrmeshnumpy as mn
    import meshlib.mrmeshpy as mr

    return mr, mn


def _edges_with_faces(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undirected manifold edges (k,2) and their two faces (k,2)."""
    f = np.asarray(faces, np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(f)), 3)
    key = e[:, 0] * (int(f.max()) + 2) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, fid, e = key[order], fid[order], e[order]
    same = key[1:] == key[:-1]
    return e[:-1][same], np.stack([fid[:-1][same], fid[1:][same]], axis=1)


def boundary_edge_count(faces: np.ndarray) -> int:
    f = np.asarray(faces, np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _final_mesh_quality_gates(
    *, final_collision_pairs: int | None, final_boundary_edges: int | None
) -> dict[str, bool]:
    """A finished support base is usable only when its final topology is closed and collision-free.

    Pair counts are tessellation-dependent, so comparing the subdivided and finished counts can
    hide inherited defects. These gates check the delivered mesh itself.
    """
    return {
        "no_new_self_intersections": final_collision_pairs == 0,
        "no_new_boundary_edges": final_boundary_edges == 0,
    }


def _dihedral_deg(v: np.ndarray, faces: np.ndarray, edges_faces: np.ndarray) -> np.ndarray:
    n = gp.face_normals(v, faces)
    cos = (n[edges_faces[:, 0]] * n[edges_faces[:, 1]]).sum(1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _self_collision_diagnostics(v: np.ndarray, f: np.ndarray) -> dict[str, Any]:
    """Return MeshLib's unique intersecting triangle pairs and their face IDs.

    The old ``self_colliding_triangles`` field stored the number of *pairs*, not
    the number of distinct triangles. Pair counts can change when subdivision
    changes tessellation even when the represented surface has not moved.
    """
    mr, _ = _ml()
    pairs = mr.findSelfCollidingTriangles(gp.to_mesh(v, f), touchIsIntersection=False)
    face_pairs = sorted(
        {
            tuple(sorted((int(pair.aFace), int(pair.bFace))))
            for pair in pairs
        }
    )
    faces = np.asarray(f, dtype=np.int64)
    shared_vertex_histogram: dict[str, int] = {}
    for face_a, face_b in face_pairs:
        shared = len(np.intersect1d(faces[face_a], faces[face_b], assume_unique=True))
        key = str(shared)
        shared_vertex_histogram[key] = shared_vertex_histogram.get(key, 0) + 1
    return {
        "detector": "MeshLib.findSelfCollidingTriangles",
        "touch_is_intersection": False,
        "triangle_pair_count": len(face_pairs),
        "unique_involved_face_count": len({face for pair in face_pairs for face in pair}),
        "shared_vertex_count_histogram": shared_vertex_histogram,
        "face_pairs": [list(pair) for pair in face_pairs],
        "involved_face_ids": sorted({face for pair in face_pairs for face in pair}),
    }


def _self_collisions(v: np.ndarray, f: np.ndarray) -> int:
    """Compatibility wrapper; returns MeshLib intersecting triangle-pair count."""
    return int(_self_collision_diagnostics(v, f)["triangle_pair_count"])


def _floor_faces(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    from engines.geometry.dental_base_contour import _largest_coplanar_facet_faces

    return _largest_coplanar_facet_faces(v, f)


def _junction_dihedral(
    v: np.ndarray, faces: np.ndarray, junction_pts: np.ndarray, radius: float
) -> dict[str, float]:
    edges, ef = _edges_with_faces(faces)
    mid = 0.5 * (v[edges[:, 0]] + v[edges[:, 1]])
    near = cKDTree(junction_pts).query(mid)[0] <= radius
    if not near.any():
        return {"edges": 0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    d = _dihedral_deg(v, faces, ef[near])
    return {
        "edges": int(near.sum()),
        "p50": round(float(np.percentile(d, 50)), 2),
        "p95": round(float(np.percentile(d, 95)), 2),
        "max": round(float(d.max()), 2),
    }


def finish_base(
    corners: np.ndarray,
    gingiva_positions: tuple[np.ndarray, np.ndarray] | None,
    tooth_vertex_sets: list[np.ndarray],
    source_mesh: Any,
    params: BaseFinishParams = DEFAULT_PARAMS,
) -> dict[str, Any]:
    """Rebuild the base/gingiva junction. Returns the new mesh, metrics and gates."""
    mr, mn = _ml()
    p = params
    t0 = time.perf_counter()
    base_v, faces = gp.weld_corners(corners)
    v_in = base_v.copy()
    if gingiva_positions is not None:
        idx, pos = gingiva_positions
        v_in[np.asarray(idx, np.int64)] = np.asarray(pos, np.float64)
    if not tooth_vertex_sets:
        raise BaseFinishError("no tooth geometry to protect")
    tooth_pts = np.vstack(tooth_vertex_sets)
    d_tooth = cKDTree(tooth_pts).query(base_v)[0]
    on_tooth = d_tooth < gp.ON_TOOTH_MM
    derived = (gp.source_distance(base_v, source_mesh, p.on_source_mm) > p.on_source_mm) & ~on_tooth
    if not derived.any():
        raise BaseFinishError("base has no generated wall")
    floor_f = _floor_faces(base_v, faces)
    floor_v = np.zeros(len(base_v), bool)
    floor_v[faces[floor_f].ravel()] = True
    fn = gp.face_normals(base_v, faces[floor_f])
    floor_n = fn.mean(0)
    floor_n /= np.linalg.norm(floor_n) + 1e-18
    floor_h = float((base_v[floor_v] @ floor_n).mean())
    height = np.abs(base_v @ floor_n - floor_h)

    # Junction: generated vertices sharing an edge with scanned gingiva.
    edges, _ = _edges_with_faces(faces)
    a, b = edges[:, 0], edges[:, 1]
    src = ~derived & ~on_tooth
    cross = (derived[a] & src[b]) | (derived[b] & src[a])
    junction = np.zeros(len(base_v), bool)
    junction[a[cross]] = True
    junction[b[cross]] = True
    junction_pts = base_v[junction & derived]
    if len(junction_pts) < 8:
        raise BaseFinishError("no base/gingiva junction found")
    d_junction = cKDTree(junction_pts).query(base_v)[0]

    band = src & (d_junction <= p.source_band_mm) & (d_tooth > p.tooth_clearance_mm)
    wall = derived & ~floor_v & (height > p.floor_clearance_mm) & (d_tooth > p.tooth_clearance_mm)
    if not p.include_wall:
        wall &= d_junction <= p.wall_band_mm
    region = band | wall
    _log(
        f"classified band={int(band.sum())} wall={int(wall.sum())} "
        f"junction={len(junction_pts)} t={time.perf_counter()-t0:.1f}"
    )
    if not region.any():
        raise BaseFinishError("empty finishing region")

    # Subdivide region faces (any corner in the region) so the fillet can curve.
    mesh = gp.to_mesh(v_in, faces)
    region_faces = region[faces].any(axis=1) & ~(on_tooth[faces].any(axis=1))
    fbs = mn.faceBitSetFromBools(region_faces)
    settings = mr.SubdivideSettings()
    settings.maxEdgeLen = float(p.subdivide_max_edge_mm)
    settings.maxEdgeSplits = int(p.max_edge_splits)
    settings.region = fbs
    splits = int(mr.subdivideMesh(mesh, settings))
    v_sub = gp.mesh_points(mesh)
    f_sub = mn.getNumpyFaces(mesh.topology).astype(np.int64)
    n0 = len(base_v)
    n1 = len(v_sub)
    is_new = np.zeros(n1, bool)
    is_new[n0:] = True
    movable = np.zeros(n1, bool)
    movable[:n0] = region
    movable |= is_new
    # New vertices split from floor-ring edges or inside the tooth clearance stay where they were
    # created (on the original faces), so the floor outline and the cervical zone never change.
    if n1 > n0:
        new_height = np.abs(v_sub[n0:] @ floor_n - floor_h)
        new_d_tooth = cKDTree(tooth_pts).query(v_sub[n0:])[0]
        movable[n0:] &= (new_height > p.floor_clearance_mm) & (new_d_tooth > p.tooth_clearance_mm)
    t1 = time.perf_counter()
    _log(f"subdivided splits={splits} verts {n0}->{n1} movable={int(movable.sum())} t={t1-t0:.1f}")

    faired = gp.to_mesh(v_sub, f_sub)
    mr.positionVertsSmoothly(faired, mn.vertBitSetFromBools(movable))
    v_fair = gp.mesh_points(faired)
    t2 = time.perf_counter()
    _log(f"faired t={t2-t1:.1f}")

    # Bounds. Original vertices: blend source band back toward the outer band edge, clamp.
    out = v_sub.copy()
    delta = v_fair - v_sub
    w = np.ones(n1)
    band_w = 1.0 - gp.smoothstep(d_junction[:n0] / max(p.source_band_mm, 1e-9))
    w[:n0][band] = band_w[band]
    # New vertices inherit the weight of their nearest original region vertex.
    if (n1 - n0) and region.any():
        ridx = np.nonzero(region)[0]
        near = cKDTree(base_v[ridx]).query(v_sub[n0:])[1]
        w[n0:] = np.where(band[ridx[near]], band_w[ridx[near]], 1.0)
    delta *= w[:, None]
    delta[~movable] = 0.0
    # No flare: outward component along the original surface normal is capped.
    vn = gp.vertex_normals(v_sub, f_sub)
    outward = (delta * vn).sum(1)
    over = outward > p.max_outward_mm
    delta[over] -= (outward[over] - p.max_outward_mm)[:, None] * vn[over]
    mag = np.linalg.norm(delta, axis=1)
    is_band = np.zeros(n1, bool)
    is_band[:n0] = band
    if (n1 - n0) and region.any():
        is_band[n0:] = band[ridx[near]]
    limit = np.where(is_band, p.max_move_mm, p.max_wall_move_mm)
    over = mag > limit
    delta[over] *= (limit[over] / mag[over])[:, None]
    out = v_sub + delta
    t3 = time.perf_counter()

    # Metrics / gates.
    final_mag = np.linalg.norm(out - v_sub, axis=1)
    protected = np.zeros(n1, bool)
    protected[:n0] = (d_tooth <= p.tooth_clearance_mm) | floor_v | ~region
    # Splitting an already-colliding triangle multiplies the count without moving anything, so the
    # gate compares the faired mesh with the same subdivided topology before fairing.
    collision_reports = {
        "base": _self_collision_diagnostics(v_in, faces),
        "subdivided": _self_collision_diagnostics(v_sub, f_sub),
        "finished": _self_collision_diagnostics(out, f_sub),
    }
    sc0 = collision_reports["base"]["triangle_pair_count"]
    sc_sub = collision_reports["subdivided"]["triangle_pair_count"]
    sc1 = collision_reports["finished"]["triangle_pair_count"]
    be0 = boundary_edge_count(faces)
    be1 = boundary_edge_count(f_sub)
    outward_final = ((out - v_sub) * vn).sum(1)
    crease_before = _junction_dihedral(v_in, faces, junction_pts, 1.0)
    crease_after = _junction_dihedral(out, f_sub, junction_pts, 1.0)
    metrics = {
        "vertices": [int(n0), int(n1)],
        "faces": [int(len(faces)), int(len(f_sub))],
        "edge_splits": splits,
        "region": {
            "source_band": int(band.sum()),
            "generated_wall": int(wall.sum()),
            "junction": int(len(junction_pts)),
        },
        "junction_dihedral_deg": {"before": crease_before, "after": crease_after},
        "displacement_mm": {
            "max": round(float(final_mag.max()), 4),
            "source_band_max": round(float(final_mag[is_band].max()) if is_band.any() else 0.0, 4),
            "wall_max": round(float(final_mag[~is_band].max()), 4),
        },
        "max_outward_mm": round(float(outward_final.max()), 4),
        "protected_vertices_changed": int((final_mag[protected] > 0).sum()),
        "self_intersection_pair_counts": {
            stage: report["triangle_pair_count"]
            for stage, report in collision_reports.items()
        },
        "self_colliding_triangles": {"base": sc0, "subdivided": sc_sub, "finished": sc1},
        "self_intersection_pair_diagnostics": collision_reports,
        "boundary_edges": [be0, be1],
        "runtime_seconds": {
            "classify_subdivide": round(t1 - t0, 3),
            "fair": round(t2 - t1, 3),
            "bound": round(t3 - t2, 3),
        },
    }
    gates = {
        "finite_positions": bool(np.isfinite(out).all()),
        "teeth_floor_and_outside_unchanged": metrics["protected_vertices_changed"] == 0,
        "source_band_bounded": (
            metrics["displacement_mm"]["source_band_max"] <= p.max_move_mm + 1e-6
        ),
        "wall_bounded": metrics["displacement_mm"]["wall_max"] <= p.max_wall_move_mm + 1e-6,
        "no_outward_flare": metrics["max_outward_mm"] <= p.max_outward_mm + 1e-6,
        "seam_softened": crease_after["p95"] < crease_before["p95"],
    }
    gates.update(
        _final_mesh_quality_gates(
            final_collision_pairs=sc1,
            final_boundary_edges=be1,
        )
    )
    return {
        "vertices": out,
        "faces": f_sub,
        "metrics": metrics,
        "gates": gates,
        "gates_all_pass": all(gates.values()),
        "parameters": asdict(p),
    }


def mesh_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices, dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(faces, dtype="<u4").tobytes())
    return h.hexdigest()
