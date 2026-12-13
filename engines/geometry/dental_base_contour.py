"""
R14 / R14.1 / R14.2 — Dental model base from DentalBaseContour (not MeshLib hole extension).

Research basis (concepts only; no Blender runtime dependency):
  ODC solid base: select outer non-manifold border → relax → extrude border →
  flatten extruded verts to a single floor plane → fill bottom.
  3Shape / Formlabs: generate virtual base from a controlled soft-tissue spline.

R14.2 pipeline (controlled surface cut + contour loft):
  TRIMMED REAL SCAN (derived weld)
  → classify / select OUTER model contour (fail closed if ambiguous)
  → DentalBaseContour (smooth ordered points + arch frame + hash)
  → project contour onto derived scan (fail closed on projection error)
  → MeshLib cutMeshByContour → delete fringe → NEW clean boundary
  → prefill residual micro-holes
  → resample cut boundary (64 pts) → 3-ring controlled contour loft + floor
  → zip dense hole to sparse top ring → drop micro components
  → fill residual micro-holes only
  → PREPARED dental model

Do NOT use MeshLib buildBottom for the product base wall.
Do NOT drive walls from raw source_vertex_indices.
Do NOT use extendAllHoles as the base generator.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np

METHOD = "r14_dental_base_contour"
METHOD_VERSION = "1.4.0"
LIBRARY = "MeshLib+numpy"
TRUTH_CLASS = "DERIVED_GEOMETRY"
GEOMETRY_CLASS = "PREPARED_SCAN"
# Outer-contour samples used for the surface cut. 64 leaves samples in gum
# notches (about 3 mm off the scan) whose projected path crosses itself.
# 128 stays on the surface; repair_cut_contour removes any doubled-back spur.
CUT_SAMPLE_COUNT = 128
# Loft ring sample count (do not inherit thousands of cut-boundary edges).
LOFT_SAMPLE_COUNT = 64
# Soft surface-projection tolerance (mm). The mean of the contour must stay inside it.
MAX_PROJECTION_MM = 2.5
# One sample farther than this has snapped onto a different surface.
PROJECTION_HARD_MAX_MM = 6.0
# Share of samples allowed to sit in a local notch beyond the soft limit.
PROJECTION_OUTLIER_FRACTION = 0.12
# Residual holes smaller than this may be filled after the primary base.
RESIDUAL_HOLE_PERIMETER_MM = 40.0
# R14.2 loft profile (initial experiment; recorded in provenance).
LOFT_SHOULDER_OFFSET_MM = 1.5
LOFT_SHOULDER_DEPTH_MM = 2.5
LOFT_BASE_OFFSET_MM = 3.0
# R14.3 floor fill (Ring2 only; does not alter loft rings / contour / crowns).
#   earcut                              — R14.2 baseline
#   meshlib_min_tri_angle               — fillHole + getMinTriAngleMetric
#   meshlib_fill_nicely_min_tri_angle   — fillHoleNicely + subdiv (maxEdgeLen)
FLOOR_FILL_METHOD = "meshlib_fill_nicely_min_tri_angle"
FLOOR_SUBDIV_MAX_EDGE_MM = 4.0
FLOOR_SUBDIV_MAX_SPLITS = 2000
# BASE depth defaults to base_height parameter (8.0 mm).

# Loft ring parameterization. "fixed" is the manual R14.3 profile above. "boundary_adaptive"
# keeps the same rings/zip/floor pipeline but derives ring depths from the resampled cut
# boundary (heights along the contour-plane normal) and lofts without outward flare.
LOFT_DEPTH_MODE_FIXED = "fixed"
LOFT_DEPTH_MODE_BOUNDARY_ADAPTIVE = "boundary_adaptive"
LOFT_DEPTH_MODES = (LOFT_DEPTH_MODE_FIXED, LOFT_DEPTH_MODE_BOUNDARY_ADAPTIVE)
ADAPTIVE_FLOOR_CLEARANCE_MM = 1.5
ADAPTIVE_SHOULDER_CLEARANCE_MM = 0.5
ADAPTIVE_MIN_DEPTH_MM = 2.0
ADAPTIVE_MAX_DEPTH_MM = 10.0
# The floor and shoulder rings must stay strictly below every top-ring point.
ADAPTIVE_RING_MARGIN_MM = 0.25
LOFT_OPTION_KEYS = frozenset(
    {
        "depth_mode",
        "shoulder_offset_mm",
        "shoulder_depth_mm",
        "base_offset_mm",
        "floor_clearance_mm",
        "shoulder_clearance_mm",
        "min_depth_mm",
        "max_depth_mm",
        "share_cut_boundary",
        "edge_profile_mm",
    }
)


def boundary_adaptive_loft_options() -> dict[str, Any]:
    """Loft options used by Screen 2 automatic preparation (deterministic, bounded)."""
    return {
        "depth_mode": LOFT_DEPTH_MODE_BOUNDARY_ADAPTIVE,
        "shoulder_offset_mm": 0.0,
        "base_offset_mm": 0.0,
        "floor_clearance_mm": ADAPTIVE_FLOOR_CLEARANCE_MM,
        "shoulder_clearance_mm": ADAPTIVE_SHOULDER_CLEARANCE_MM,
        "min_depth_mm": ADAPTIVE_MIN_DEPTH_MM,
        "max_depth_mm": ADAPTIVE_MAX_DEPTH_MM,
    }


def _validated_loft_options(options: dict[str, Any] | None) -> dict[str, Any]:
    if not options:
        return {}
    unknown = set(options) - LOFT_OPTION_KEYS
    if unknown:
        raise DentalBaseError(f"unknown loft options: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for key, value in options.items():
        if key == "depth_mode":
            if value not in LOFT_DEPTH_MODES:
                raise DentalBaseError(f"unknown loft depth_mode: {value!r}")
            out[key] = str(value)
            continue
        if key == "share_cut_boundary":
            if not isinstance(value, bool):
                raise DentalBaseError("share_cut_boundary must be a boolean")
            out[key] = value
            continue
        num = float(value)
        if not np.isfinite(num) or num < 0:
            raise DentalBaseError(f"loft option {key} must be finite and >= 0")
        out[key] = num
    return out


class DentalBaseError(RuntimeError):
    """Fail-closed dental base generation."""


class ContourType(str, Enum):
    OUTER_MODEL_BOUNDARY = "OUTER_MODEL_BOUNDARY"
    INTERNAL_ORAL_OPENING = "INTERNAL_ORAL_OPENING"
    NOISE = "NOISE"
    UNKNOWN = "UNKNOWN"


@dataclass
class BoundaryLoopInfo:
    index: int
    points: np.ndarray
    vertex_indices: np.ndarray  # ordered mesh vertex ids for this loop
    perimeter_mm: float
    projected_area: float
    planar_deviation_mm: float
    centroid_dist_mm: float
    mean_radius_mm: float
    uv_extent_u: float
    uv_extent_v: float
    aspect_ratio: float
    contour_type: ContourType
    score: float
    score_components: dict[str, float] = field(default_factory=dict)
    discovery: str = "unknown"


@dataclass
class DentalBaseContour:
    points: np.ndarray  # (N, 3) ordered, closed (first != last)
    plane_origin: np.ndarray
    plane_normal: np.ndarray
    plane_x: np.ndarray
    plane_y: np.ndarray
    contour_type: ContourType
    source_loop_index: int
    source_perimeter_mm: float
    source_vertex_indices: np.ndarray  # ordered indices into source mesh
    parameters: dict[str, Any]
    provenance: dict[str, Any]
    contour_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_count": int(len(self.points)),
            "contour_type": self.contour_type.value,
            "source_loop_index": int(self.source_loop_index),
            "source_perimeter_mm": float(self.source_perimeter_mm),
            "source_vertex_count": int(len(self.source_vertex_indices)),
            "plane_origin": [float(x) for x in self.plane_origin],
            "plane_normal": [float(x) for x in self.plane_normal],
            "parameters": dict(self.parameters),
            "provenance": dict(self.provenance),
            "contour_hash": self.contour_hash,
        }


@dataclass
class PreparedDentalBaseResult:
    vertices: np.ndarray
    faces: np.ndarray
    contour: DentalBaseContour
    loop_inventory: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def meshlib_available() -> bool:
    try:
        import meshlib.mrmeshpy as mr  # noqa: F401

        return True
    except Exception:
        return False


def _sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def geometry_hash(vertices: np.ndarray, faces: np.ndarray) -> str:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1).round(4)
    f = np.asarray(faces, dtype=np.int64).reshape(-1)
    return _sha_bytes(v.tobytes() + f.tobytes())


def _contour_hash(points: np.ndarray, params: dict[str, Any]) -> str:
    pts = np.asarray(points, dtype=np.float64).reshape(-1).round(4)
    return _sha_bytes(pts.tobytes() + repr(sorted(params.items())).encode())


def _boundary_loops_trimesh(
    vertices: np.ndarray, faces: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ordered unique boundary loops as (points, vertex_indices)."""
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    if len(mesh.faces) == 0:
        return []
    edges = np.asarray(mesh.edges_sorted, dtype=np.int64)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary) < 3:
        return []
    # Unwelded STL dumps mark nearly every edge as boundary — refuse rather than hang.
    if len(boundary) > max(10_000, int(0.25 * len(edges))):
        raise DentalBaseError(
            "REQUIRES_REVIEW: BASE_CONTOUR "
            f"(boundary edges={len(boundary)} look unwelded; weld derived mesh first)"
        )
    adj: dict[int, list[int]] = {}
    for a, b in boundary:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    unused = set(adj.keys())
    loops: list[tuple[np.ndarray, np.ndarray]] = []
    while unused:
        start = min(unused)
        loop_idx = [start]
        unused.discard(start)
        prev = -1
        cur = start
        guard = 0
        while guard < len(adj) + 2:
            guard += 1
            nbrs = [n for n in adj.get(cur, []) if n != prev]
            if not nbrs:
                break
            nxt_candidates = [n for n in nbrs if n in unused]
            if not nxt_candidates:
                break
            nxt = min(nxt_candidates)
            if nxt == start:
                break
            loop_idx.append(nxt)
            unused.discard(nxt)
            prev, cur = cur, nxt
        if len(loop_idx) >= 8:
            idx = np.asarray(loop_idx, dtype=np.int64)
            loops.append((np.asarray(mesh.vertices[idx], dtype=np.float64), idx))
    return loops


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    pts = np.asarray(points, dtype=np.float64)
    origin = pts.mean(axis=0)
    X = pts - origin
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    # Prefer normal pointing away from +world-Z flip ambiguity later.
    if normal[2] < 0:
        normal = -normal
    # Orthonormal frame in plane
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, normal)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-12)
    y_axis = np.cross(normal, x_axis)
    planar_dev = float(np.std(X @ normal))
    return origin, normal, x_axis, y_axis, planar_dev


def _project_to_plane(
    points: np.ndarray, origin: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray
) -> np.ndarray:
    rel = np.asarray(points, dtype=np.float64) - origin
    u = rel @ x_axis
    v = rel @ y_axis
    return np.column_stack([u, v])


def _from_plane(
    uv: np.ndarray, origin: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, height: float = 0.0,
    normal: np.ndarray | None = None,
) -> np.ndarray:
    pts = origin + np.outer(uv[:, 0], x_axis) + np.outer(uv[:, 1], y_axis)
    if normal is not None and abs(height) > 0:
        pts = pts + normal * float(height)
    return pts


def _shoelace_area(uv: np.ndarray) -> float:
    x, y = uv[:, 0], uv[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _perimeter(points: np.ndarray) -> float:
    closed = np.vstack([points, points[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def _map_points_to_vertex_indices(
    points: np.ndarray, vertices: np.ndarray, *, max_dist_mm: float = 0.05
) -> np.ndarray:
    """Nearest-neighbor map of loop points onto a welded source mesh."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(vertices, dtype=np.float64))
    dist, idx = tree.query(np.asarray(points, dtype=np.float64), k=1)
    if float(np.max(dist)) > float(max_dist_mm):
        raise DentalBaseError(
            "REQUIRES_REVIEW: BASE_CONTOUR "
            f"(hole-to-mesh map max_dist={float(np.max(dist)):.4f}mm)"
        )
    return np.asarray(idx, dtype=np.int64)


def _boundary_loops_meshlib(
    vertices: np.ndarray, faces: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Discover true topological holes via MeshLib (matches R14 audit inventory).

    Prefer this over raw boundary-edge walking: welded IOS shells can have
    non-manifold junctions that split one physical outer hole into fragments.
    """
    if not meshlib_available():
        return []
    import meshlib.mrmeshpy as mr
    from engines.geometry.meshlib_prepared_arch import _numpy_to_mesh

    mesh = _numpy_to_mesh(mr, vertices, faces)
    try:
        edges = mesh.topology.findHoleRepresentiveEdges()
    except Exception:
        return []
    loops: list[tuple[np.ndarray, np.ndarray]] = []
    for e in list(edges):
        try:
            ring = mesh.topology.getLeftRing(e)
        except Exception:
            continue
        pts_list: list[list[float]] = []
        try:
            n = int(ring.size())
        except Exception:
            n = len(list(ring))
        for k in range(n):
            try:
                eid = ring[k]
            except Exception:
                break
            org = mesh.topology.org(eid)
            p = mesh.points[org]
            pts_list.append([float(p.x), float(p.y), float(p.z)])
        if len(pts_list) < 8:
            # Keep tiny holes for inventory (noise classification later).
            if len(pts_list) < 3:
                continue
        pts = np.asarray(pts_list, dtype=np.float64)
        # Deduplicate consecutive identical orgs if any.
        if len(pts) >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) < 1e-9:
            pts = pts[:-1]
        if len(pts) < 3:
            continue
        try:
            vidx = _map_points_to_vertex_indices(pts, vertices)
        except DentalBaseError:
            if _perimeter(pts) > 80.0:
                raise
            continue
        loops.append((pts, vidx))
    return loops


def _boundary_loops(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Prefer MeshLib hole rings; fall back to boundary-edge walking."""
    ml = _boundary_loops_meshlib(vertices, faces)
    if ml:
        return ml, "meshlib_hole_rings"
    return _boundary_loops_trimesh(vertices, faces), "trimesh_boundary_walk"


def _point_in_poly_fraction(query_uv: np.ndarray, poly_uv: np.ndarray) -> float:
    """Fraction of query points inside polygon (2D)."""
    if len(query_uv) == 0 or len(poly_uv) < 3:
        return 0.0
    try:
        from matplotlib.path import Path as MPath

        return float(MPath(np.asarray(poly_uv, dtype=np.float64)).contains_points(query_uv).mean())
    except Exception:
        return 0.0


def classify_boundary_loops(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> list[BoundaryLoopInfo]:
    loops, discovery = _boundary_loops(vertices, faces)
    if not loops:
        return []
    mesh_c = np.asarray(vertices, dtype=np.float64).mean(axis=0)
    # Arch frame from PCA of all verts (stable for relative loop placement).
    X = np.asarray(vertices, dtype=np.float64) - mesh_c
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    arch_normal = vt[-1]
    arch_normal = arch_normal / max(float(np.linalg.norm(arch_normal)), 1e-12)
    if arch_normal[2] < 0:
        arch_normal = -arch_normal
    ref = np.array([1.0, 0.0, 0.0]) if abs(arch_normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    arch_x = np.cross(ref, arch_normal)
    arch_x = arch_x / max(float(np.linalg.norm(arch_x)), 1e-12)
    arch_y = np.cross(arch_normal, arch_x)

    raw: list[dict[str, Any]] = []
    for i, (pts, vidx) in enumerate(loops):
        origin, normal, x_axis, y_axis, planar_dev = _fit_plane(pts)
        uv = _project_to_plane(pts, origin, x_axis, y_axis)
        peri = _perimeter(pts)
        area = _shoelace_area(uv)
        c = pts.mean(axis=0)
        dist = float(np.linalg.norm(c - mesh_c))
        mean_r = float(np.linalg.norm(pts - mesh_c, axis=1).mean())
        ext = uv.max(axis=0) - uv.min(axis=0)
        eu, ev = float(ext[0]), float(ext[1])
        aspect = float(max(eu, ev) / max(min(eu, ev), 1e-6))
        # Arch-frame UV centroid for midline relation.
        arch_uv = _project_to_plane(pts, mesh_c, arch_x, arch_y)
        arch_uv_c = arch_uv.mean(axis=0)
        raw.append(
            {
                "index": i,
                "points": pts,
                "vidx": vidx,
                "peri": peri,
                "area": area,
                "planar_dev": planar_dev,
                "dist": dist,
                "mean_r": mean_r,
                "eu": eu,
                "ev": ev,
                "aspect": aspect,
                "uv": uv,
                "arch_uv_c": arch_uv_c,
                "normal": normal,
            }
        )

    # Nesting: for each pair, fraction of smaller-area loop inside larger.
    areas = [r["area"] for r in raw]
    for i, ri in enumerate(raw):
        nested_in = 0.0
        for j, rj in enumerate(raw):
            if i == j:
                continue
            if rj["area"] >= ri["area"] * 0.95:
                nested_in = max(nested_in, _point_in_poly_fraction(ri["uv"], rj["uv"]))
        ri["nested_in_larger"] = float(nested_in)

    max_peri = max((r["peri"] for r in raw), default=1.0) or 1.0
    max_area = max((r["area"] for r in raw), default=1.0) or 1.0
    max_mean_r = max((r["mean_r"] for r in raw), default=1.0) or 1.0

    infos: list[BoundaryLoopInfo] = []
    for r in raw:
        # Weighted evidence for OUTER MODEL / SOFT-TISSUE boundary.
        # Prefer large perimeter + large enclosed area; penalize nesting (internal),
        # extreme skinny aspect (slice artifacts), and high planar deviation.
        c_peri = 0.35 * (r["peri"] / max_peri)
        c_area = 0.35 * (np.sqrt(max(r["area"], 0.0)) / np.sqrt(max_area))
        c_spread = 0.15 * (r["mean_r"] / max_mean_r)
        c_planarity = 0.10 * max(0.0, 1.0 - r["planar_dev"] / 5.0)
        c_nest = -0.40 * r["nested_in_larger"]
        # Mild midline preference: outer vestibule centroids tend not to sit on center.
        mid_off = float(np.linalg.norm(r["arch_uv_c"]))
        c_mid = 0.05 * min(mid_off / 20.0, 1.0)
        skinny_pen = -0.15 if r["aspect"] > 4.0 and r["area"] < 0.5 * max_area else 0.0
        score = float(c_peri + c_area + c_spread + c_planarity + c_nest + c_mid + skinny_pen)
        components = {
            "perimeter": float(c_peri),
            "area": float(c_area),
            "mean_radius": float(c_spread),
            "planarity": float(c_planarity),
            "nesting_penalty": float(c_nest),
            "midline_offset": float(c_mid),
            "skinny_penalty": float(skinny_pen),
            "nested_in_larger": float(r["nested_in_larger"]),
        }

        if r["peri"] < 20.0 or r["area"] < 5.0:
            ctype = ContourType.NOISE
            score -= 10.0
        elif r["nested_in_larger"] > 0.55:
            ctype = ContourType.INTERNAL_ORAL_OPENING
            score -= 1.0
        elif r["peri"] > 80.0 and r["area"] > 50.0:
            ctype = ContourType.OUTER_MODEL_BOUNDARY
        else:
            ctype = ContourType.INTERNAL_ORAL_OPENING
            score -= 0.5

        infos.append(
            BoundaryLoopInfo(
                index=int(r["index"]),
                points=r["points"],
                vertex_indices=r["vidx"],
                perimeter_mm=float(r["peri"]),
                projected_area=float(r["area"]),
                planar_deviation_mm=float(r["planar_dev"]),
                centroid_dist_mm=float(r["dist"]),
                mean_radius_mm=float(r["mean_r"]),
                uv_extent_u=float(r["eu"]),
                uv_extent_v=float(r["ev"]),
                aspect_ratio=float(r["aspect"]),
                contour_type=ctype,
                score=score,
                score_components=components,
                discovery=discovery,
            )
        )
    infos.sort(key=lambda x: x.score, reverse=True)
    return infos


def select_outer_base_contour(
    loops: list[BoundaryLoopInfo],
    *,
    # Require clear evidence separation — not a single perimeter threshold.
    min_score_margin: float = 0.12,
    min_perimeter_dominance: float = 0.55,
) -> BoundaryLoopInfo:
    """
    Select a single OUTER model contour using recorded weighted evidence.

    Fail closed if two OUTER candidates remain genuinely indistinguishable.
    """
    candidates = [L for L in loops if L.contour_type == ContourType.OUTER_MODEL_BOUNDARY]
    if not candidates:
        candidates = [L for L in loops if L.contour_type != ContourType.NOISE]
    if not candidates:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (no usable boundary loop)")

    best = candidates[0]
    if best.perimeter_mm < 80.0:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (outer perimeter too small)")

    if len(candidates) >= 2:
        second = candidates[1]
        score_gap = best.score - second.score
        peri_ratio = second.perimeter_mm / max(best.perimeter_mm, 1e-9)
        area_ratio = second.projected_area / max(best.projected_area, 1e-9)
        # Decisive if best wins on both score margin AND geometric dominance.
        decisive = score_gap >= min_score_margin and (
            peri_ratio < min_perimeter_dominance or area_ratio < min_perimeter_dominance
        )
        # Also decisive when second is clearly nested / internal-typed already filtered,
        # or best perimeter is overwhelmingly larger.
        if peri_ratio < 0.35 or area_ratio < 0.35:
            decisive = True
        if not decisive and (
            score_gap < min_score_margin
            or (peri_ratio >= 0.70 and area_ratio >= 0.70 and score_gap < 0.25)
        ):
            raise DentalBaseError(
                "REQUIRES_REVIEW: BASE_CONTOUR "
                f"(ambiguous loops peri={best.perimeter_mm:.1f}/{second.perimeter_mm:.1f} "
                f"area={best.projected_area:.1f}/{second.projected_area:.1f} "
                f"score={best.score:.3f}/{second.score:.3f} gap={score_gap:.3f})"
            )
    return best


def smooth_contour(
    points: np.ndarray,
    *,
    sample_count: int = 128,
    smooth_passes: int = 6,
    spike_zscore: float = 4.0,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 8:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (too few contour points)")
    # Remove obvious spikes via local chord deviation.
    if len(pts) >= 12:
        keep = np.ones(len(pts), dtype=bool)
        for i in range(len(pts)):
            prev = pts[(i - 1) % len(pts)]
            nxt = pts[(i + 1) % len(pts)]
            mid = 0.5 * (prev + nxt)
            d = float(np.linalg.norm(pts[i] - mid))
            chord = float(np.linalg.norm(nxt - prev)) + 1e-9
            if d > spike_zscore * 0.15 * chord and d > 1.5:
                keep[i] = False
        if int(np.count_nonzero(keep)) >= 12:
            pts = pts[keep]
    # Resample by arc length
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (degenerate perimeter)")
    samples = np.linspace(0.0, total, int(sample_count), endpoint=False)
    out = []
    for s in samples:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = max(0, min(k, len(pts) - 1))
        t = (s - cum[k]) / max(1e-9, seg[k])
        out.append((1 - t) * closed[k] + t * closed[k + 1])
    pts = np.asarray(out, dtype=np.float64)
    for _ in range(max(0, smooth_passes)):
        nxt = pts.copy()
        n = len(pts)
        for i in range(n):
            nxt[i] = 0.2 * pts[(i - 1) % n] + 0.6 * pts[i] + 0.2 * pts[(i + 1) % n]
        pts = nxt
    return pts


def build_dental_base_contour(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    case_id: str = "",
    source_scan_hash: str = "",
    arch: str = "",
    sample_count: int = 128,
    smooth_passes: int = 6,
) -> tuple[DentalBaseContour, list[BoundaryLoopInfo]]:
    if not 0 <= int(smooth_passes) <= 12:
        raise DentalBaseError("smooth_passes must be within [0, 12]")
    loops = classify_boundary_loops(vertices, faces)
    selected = select_outer_base_contour(loops)
    # Presentation contour is smoothed; attachment uses exact source loop verts.
    smoothed = smooth_contour(
        selected.points, sample_count=sample_count, smooth_passes=int(smooth_passes)
    )
    origin, normal, x_axis, y_axis, planar_dev = _fit_plane(smoothed)
    # Arch frame: floor direction is opposite the mesh centroid side of the plane.
    mesh_c = np.asarray(vertices, dtype=np.float64).mean(axis=0)
    if float(np.dot(mesh_c - origin, normal)) <= 0:
        normal = -normal
        x_axis = -x_axis
    params = {
        "sample_count": int(sample_count),
        "smooth_passes": int(smooth_passes),
        "planar_deviation_mm": float(planar_dev),
        "arch": arch,
    }
    prov = {
        "source_case_id": case_id,
        "source_scan_hash": source_scan_hash,
        "source_arch": arch,
        "derived": True,
        "presentation_only": True,
        "observed_anatomy": False,
        "method": METHOD,
        "method_version": METHOD_VERSION,
    }
    contour = DentalBaseContour(
        points=smoothed,
        plane_origin=origin,
        plane_normal=normal,
        plane_x=x_axis,
        plane_y=y_axis,
        contour_type=ContourType.OUTER_MODEL_BOUNDARY,
        source_loop_index=selected.index,
        source_perimeter_mm=selected.perimeter_mm,
        source_vertex_indices=np.asarray(selected.vertex_indices, dtype=np.int64),
        parameters=params,
        provenance=prov,
        contour_hash=_contour_hash(smoothed, params),
    )
    return contour, loops


def _triangulate_profile_meshlib(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a closed 2D contour to a planar mesh (UV → z=0)."""
    if not meshlib_available():
        raise DentalBaseError("MeshLib required for planar triangulation")
    import meshlib.mrmeshpy as mr

    # Closed contour: first == last required by MeshLib.
    closed = np.vstack([uv, uv[:1]]).astype(np.float64)
    try:
        contour_d = mr.Contour2d()
        contour_d.resize(len(closed))
        for i, (x, y) in enumerate(closed):
            contour_d[i] = mr.Vector2d(float(x), float(y))
        contours_d = mr.Contours2d()
        contours_d.resize(1)
        contours_d[0] = contour_d
        mesh = mr.triangulateContours(contours_d)
    except Exception as exc:
        raise DentalBaseError(f"profile triangulation failed: {exc}") from exc
    points = mesh.points.vec
    verts = np.asarray([[p.x, p.y, p.z] for p in points], dtype=np.float64)
    tris = mesh.topology.getAllTriVerts()
    faces = np.asarray([[int(t[0]), int(t[1]), int(t[2])] for t in tris], dtype=np.int64)
    if len(faces) < 3:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (profile triangulation failed)")
    return verts, faces


def _offset_uv(uv: np.ndarray, offset_mm: float) -> np.ndarray:
    """Outward offset of a closed 2D polyline (simple vertex normal offset)."""
    if abs(offset_mm) < 1e-9:
        return uv.copy()
    n = len(uv)
    out = np.zeros_like(uv)
    for i in range(n):
        prev = uv[(i - 1) % n]
        nxt = uv[(i + 1) % n]
        t = nxt - prev
        tn = float(np.linalg.norm(t))
        if tn < 1e-9:
            out[i] = uv[i]
            continue
        t = t / tn
        nrm = np.array([-t[1], t[0]])
        out[i] = uv[i] + nrm * float(offset_mm)
    if _shoelace_area(out) < 1e-6:
        c = uv.mean(axis=0)
        rad = np.linalg.norm(uv - c, axis=1, keepdims=True)
        out = c + (uv - c) * (1.0 + float(offset_mm) / np.maximum(rad, 1.0))
    return out


def generate_solid_base_from_contour(
    contour: DentalBaseContour,
    *,
    base_height: float = 8.0,
    contour_offset_mm: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    CLOSED CONTOUR → OFFSET PROFILE → TRIANGULATE → SOLIDIFY (vertical walls + floor).

    Standalone base solid (no scan attachment). Prefer attach_outer_loop_base for product.
    """
    if not np.isfinite(base_height) or base_height <= 0:
        raise DentalBaseError("base_height must be positive")
    uv = _project_to_plane(
        contour.points, contour.plane_origin, contour.plane_x, contour.plane_y
    )
    uv_outer = _offset_uv(uv, float(contour_offset_mm))
    # Keep the cap triangulation on the exact contour ring. The prior profile triangulator
    # returned an independently tessellated point set, so wall rim vertices had no shared
    # indices with the caps and the advertised standalone solid retained an open perimeter.
    plate_uv = uv_outer
    plate_f = _triangulate_closed_uv(plate_uv)

    top_pts = _from_plane(
        uv_outer, contour.plane_origin, contour.plane_x, contour.plane_y, 0.0, contour.plane_normal
    )
    top_plate = _from_plane(
        plate_uv, contour.plane_origin, contour.plane_x, contour.plane_y, 0.0, contour.plane_normal
    )
    bottom_plate = top_plate - contour.plane_normal * float(base_height)

    n = len(top_pts)
    bottom_rim = top_pts - contour.plane_normal * float(base_height)
    vertices = [top_pts, bottom_rim, top_plate, bottom_plate]
    faces: list[list[int]] = []
    base_top = 0
    base_bot = n
    for i in range(n):
        j = (i + 1) % n
        a, b = base_top + i, base_top + j
        c, d = base_bot + i, base_bot + j
        faces.append([a, b, d])
        faces.append([a, d, c])
    top_off = 2 * n
    bot_off = 2 * n + len(top_plate)
    for a, b, c in plate_f.tolist():
        faces.append([top_off + a, top_off + c, top_off + b])
        faces.append([bot_off + a, bot_off + b, bot_off + c])

    V = np.vstack(vertices)
    F = np.asarray(faces, dtype=np.int64)
    meta = {
        "base_height": float(base_height),
        "contour_offset_mm": float(contour_offset_mm),
        "rim_samples": int(n),
        "plate_faces": int(len(plate_f)),
        "strategy": "contour_offset_profile_vertical_walls_floor_plate",
    }
    return V, F, meta


def _triangulate_closed_uv(uv: np.ndarray) -> np.ndarray:
    """Earcut triangulation of a closed 2D ring. Returns (M,3) indices into uv."""
    pts = np.asarray(uv, dtype=np.float64)
    if len(pts) < 3:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (floor ring too short)")
    try:
        from mapbox_earcut import triangulate_float64

        ring_ends = np.asarray([len(pts)], dtype=np.uint32)
        idxs = triangulate_float64(pts, ring_ends)
        faces = np.asarray(idxs, dtype=np.int64).reshape(-1, 3)
    except Exception:
        _plate, faces_ml = _triangulate_profile_meshlib(pts)
        faces = faces_ml
    if len(faces) < 1:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (floor triangulation empty)")
    return faces


def attach_outer_loop_base(
    scan_v: np.ndarray,
    scan_f: np.ndarray,
    contour: DentalBaseContour,
    *,
    base_height: float = 8.0,
    contour_offset_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Legacy R14 raw-loop extrude (research only).

    Product path uses prepare_base_via_controlled_surface_cut (R14.1).
    Kept for comparison / unit experiments — do not call from product Extrude.
    """
    if not np.isfinite(base_height) or base_height <= 0:
        raise DentalBaseError("base_height must be positive")
    loop_idx = np.asarray(contour.source_vertex_indices, dtype=np.int64)
    if len(loop_idx) < 8:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (outer loop too short)")

    rim_pts = np.asarray(scan_v[loop_idx], dtype=np.float64)
    uv = _project_to_plane(
        rim_pts, contour.plane_origin, contour.plane_x, contour.plane_y
    )
    share_scan_verts = abs(float(contour_offset_mm)) < 1e-9
    if not share_scan_verts:
        uv = _offset_uv(uv, float(contour_offset_mm))
        top_rim = _from_plane(
            uv, contour.plane_origin, contour.plane_x, contour.plane_y, 0.0, contour.plane_normal
        )
    else:
        top_rim = rim_pts

    floor_pts = _from_plane(
        uv,
        contour.plane_origin,
        contour.plane_x,
        contour.plane_y,
        -float(base_height),
        contour.plane_normal,
    )
    floor_faces = _triangulate_closed_uv(uv)
    n = len(top_rim)

    if share_scan_verts:
        out_v = np.vstack([np.asarray(scan_v, dtype=np.float64), floor_pts])
        floor_off = len(scan_v)
        faces: list[list[int]] = [list(map(int, t)) for t in np.asarray(scan_f, dtype=np.int64)]
        for i in range(n):
            j = (i + 1) % n
            a = int(loop_idx[i])
            b = int(loop_idx[j])
            c = floor_off + i
            d = floor_off + j
            faces.append([a, b, d])
            faces.append([a, d, c])
        for a, b, c in floor_faces.tolist():
            faces.append([floor_off + int(a), floor_off + int(b), floor_off + int(c)])
    else:
        out_v = np.vstack([np.asarray(scan_v, dtype=np.float64), top_rim, floor_pts])
        top_off = len(scan_v)
        floor_off = top_off + n
        faces = [list(map(int, t)) for t in np.asarray(scan_f, dtype=np.int64)]
        for i in range(n):
            j = (i + 1) % n
            faces.append([top_off + i, top_off + j, floor_off + j])
            faces.append([top_off + i, floor_off + j, floor_off + i])
        for a, b, c in floor_faces.tolist():
            faces.append([floor_off + int(a), floor_off + int(b), floor_off + int(c)])

    meta = {
        "base_height": float(base_height),
        "contour_offset_mm": float(contour_offset_mm),
        "rim_samples": int(n),
        "plate_faces": int(len(floor_faces)),
        "strategy": "odc_outer_loop_extrude_flatten_fill",
        "shared_scan_boundary_verts": bool(share_scan_verts),
        "source_loop_index": int(contour.source_loop_index),
        "floor_triangulator": "mapbox_earcut",
    }
    return out_v, np.asarray(faces, dtype=np.int64), meta


def assess_contour_projection(
    dists: list[float] | np.ndarray,
    max_projection_mm: float,
) -> dict[str, Any]:
    """Decide whether a projected contour still belongs on this scan.

    Every sample is already moved onto the mesh. A single notch a few tenths
    over the soft limit is kept. The cut fails when the contour as a whole
    leaves the surface, when too many samples do, or when one sample jumps
    onto another surface.
    """
    values = np.asarray(dists, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise DentalBaseError(
            "R14.1_CONTROLLED_SURFACE_CUT_FAILED (projection is not finite)"
        )
    limit = float(max_projection_mm)
    proj_mean = float(np.mean(values))
    proj_max = float(np.max(values))
    outliers = int(np.sum(values > limit))
    fraction = outliers / float(values.size)
    if proj_mean > limit or proj_max > PROJECTION_HARD_MAX_MM or fraction > PROJECTION_OUTLIER_FRACTION:
        raise DentalBaseError(
            "R14.1_CONTROLLED_SURFACE_CUT_FAILED "
            f"(projection_max={proj_max:.4f}mm > {limit:.4f}mm "
            f"mean={proj_mean:.4f}mm)"
        )
    return {
        "projection_mean_mm": proj_mean,
        "projection_max_mm": proj_max,
        "projection_p95_mm": float(np.percentile(values, 95)),
        "projection_count": int(values.size),
        "projection_outlier_count": outliers,
        "max_projection_mm": limit,
    }


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def turn(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0


def _segment_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    u = b - a
    v = d - c
    w = a - c
    uu = float(np.dot(u, u))
    vv = float(np.dot(v, v))
    uv = float(np.dot(u, v))
    uw = float(np.dot(u, w))
    vw = float(np.dot(v, w))
    den = uu * vv - uv * uv
    s = 0.0 if den < 1e-12 else float(np.clip((uv * vw - vv * uw) / den, 0.0, 1.0))
    t = 0.0 if vv < 1e-12 else float(np.clip((uv * s + vw) / vv, 0.0, 1.0))
    if uu > 1e-12:
        s = float(np.clip((uv * t - uw) / uu, 0.0, 1.0))
    return float(np.linalg.norm((a + s * u) - (c + t * v)))


def repair_cut_contour(
    points: np.ndarray,
    origin: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
) -> np.ndarray:
    """Drop samples that make the cut ring cross itself.

    MeshLib refuses a contour whose path doubles back on itself, even when the
    fold is only a fraction of a millimetre. A horseshoe stays in order. A
    crossing spike is removed, then any short there-and-back spur.
    """
    pts = np.asarray(points, dtype=np.float64)
    uv = _project_to_plane(pts, origin, x_axis, y_axis)
    keep = list(range(len(pts)))

    def crossing(order: list[int]) -> tuple[int, int] | None:
        xy = uv[order]
        n = len(order)
        for i in range(n):
            a = xy[i]
            b = xy[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = xy[j]
                d = xy[(j + 1) % n]
                if _segments_cross(a, b, c, d):
                    return i, j
        return None

    while True:
        hit = crossing(keep)
        if hit is None:
            break
        if len(keep) <= 12:
            raise DentalBaseError(
                "R14.1_CONTROLLED_SURFACE_CUT_FAILED (contour self intersections)"
            )
        i, j = hit
        n = len(keep)
        xy = uv[keep]
        worst = i
        worst_d = -1.0
        for index in (i, (i + 1) % n, j, (j + 1) % n):
            mid = 0.5 * (xy[(index - 1) % n] + xy[(index + 1) % n])
            dist = float(np.linalg.norm(xy[index] - mid))
            if dist > worst_d:
                worst_d = dist
                worst = index
        del keep[worst]

    # A spur that leaves the outline and returns within 0.25 mm overlaps itself
    # on the scan. Remove the widest such fold, then look again.
    spur_tol = 0.25
    while True:
        xyz = pts[np.asarray(keep, dtype=np.int64)]
        n = len(keep)
        best: tuple[int, float, int, int] | None = None
        for i in range(n):
            a = xyz[i]
            b = xyz[(i + 1) % n]
            for gap in range(2, 8):
                j = (i + gap) % n
                dist = _segment_distance(a, b, xyz[j], xyz[(j + 1) % n])
                span = gap + 1
                if dist < spur_tol and (best is None or span > best[0] or (span == best[0] and dist < best[1])):
                    best = (span, dist, i, gap)
        if best is None or len(keep) - best[3] < 12:
            break
        _, _, i, gap = best
        drop = {(i + k) % n for k in range(1, gap + 1)}
        keep = [keep[index] for index in range(n) if index not in drop]

    if len(keep) < 8:
        raise DentalBaseError("R14.1_CONTROLLED_SURFACE_CUT_FAILED (too few contour points)")
    return np.asarray(pts[np.asarray(keep, dtype=np.int64)], dtype=np.float64)


def _project_contour_to_meshlib(
    mesh: Any,
    mr: Any,
    points: np.ndarray,
    *,
    max_projection_mm: float,
) -> tuple[np.ndarray, list[float], dict[str, Any]]:
    """Project ordered contour samples onto the derived MeshLib mesh."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 8:
        raise DentalBaseError("R14.1_CONTROLLED_SURFACE_CUT_FAILED (too few contour points)")
    projected: list[list[float]] = []
    dists: list[float] = []
    for p in pts:
        pr = mr.findProjection(
            mr.Vector3f(float(p[0]), float(p[1]), float(p[2])),
            mr.MeshPart(mesh),
        )
        d = float(np.sqrt(max(float(pr.distSq), 0.0)))
        dists.append(d)
        q = pr.proj.point
        projected.append([float(q.x), float(q.y), float(q.z)])
    meta = assess_contour_projection(dists, float(max_projection_mm))
    return np.asarray(projected, dtype=np.float64), dists, meta


def _delete_fringe_faces(mesh: Any, mr: Any, left_faces: Any) -> str:
    """Delete the minority side of a cut (apical fringe), keep dental surface."""
    n_all = int(mesh.topology.numValidFaces())
    n_left = int(left_faces.count())
    if n_all <= 0:
        raise DentalBaseError("R14.1_CONTROLLED_SURFACE_CUT_FAILED (no faces after cut)")
    if n_left < 0.5 * n_all:
        mesh.deleteFaces(left_faces)
        return "left_fringe"
    allf = mesh.topology.getValidFaces()
    rem = mr.FaceBitSet()
    rem.resize(allf.size())
    for i in range(allf.size()):
        fid = mr.FaceId(i)
        if allf.test(fid) and not left_faces.test(fid):
            rem.set(fid)
    mesh.deleteFaces(rem)
    return "complement_fringe"


def _largest_hole_edge(mesh: Any, mr: Any) -> tuple[Any, float, list[dict[str, float]]]:
    edges = list(mesh.topology.findHoleRepresentiveEdges())
    if not edges:
        raise DentalBaseError("R14.1_CONTROLLED_SURFACE_CUT_FAILED (no hole after cut)")
    inventory: list[dict[str, float]] = []
    best = edges[0]
    best_peri = -1.0
    for e in edges:
        peri = float(mr.holePerimeter(mesh.topology, mesh.points, e))
        inventory.append({"perimeter_mm": peri})
        if peri > best_peri:
            best_peri = peri
            best = e
    if best_peri < 80.0:
        raise DentalBaseError(
            "R14.1_CONTROLLED_SURFACE_CUT_FAILED "
            f"(new boundary perimeter too small: {best_peri:.1f}mm)"
        )
    return best, best_peri, inventory


def _hole_loop_vertex_indices(mesh: Any, mr: Any, hole_edge: Any) -> np.ndarray:
    """Ordered unique origin vertex ids around a MeshLib hole."""
    ring = mesh.topology.getLeftRing(hole_edge)
    try:
        n = int(ring.size())
    except Exception:
        n = len(list(ring))
    idxs: list[int] = []
    for k in range(n):
        eid = ring[k]
        idxs.append(int(mesh.topology.org(eid)))
    if len(idxs) >= 2 and idxs[0] == idxs[-1]:
        idxs = idxs[:-1]
    return np.asarray(idxs, dtype=np.int64)


def _resample_polyline_arc(points: np.ndarray, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Arc-length resample a closed polyline.

    Returns (samples, cumulative_params_in_[0,1) for each sample).
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise DentalBaseError("R14.2_CONTROLLED_CONTOUR_LOFT_FAILED (hole polyline too short)")
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        raise DentalBaseError("R14.2_CONTROLLED_CONTOUR_LOFT_FAILED (degenerate hole perimeter)")
    n = int(sample_count)
    targets = np.linspace(0.0, total, n, endpoint=False)
    out = np.zeros((n, 3), dtype=np.float64)
    params = targets / total
    for i, s in enumerate(targets):
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = max(0, min(k, len(pts) - 1))
        t = (s - cum[k]) / max(1e-9, seg[k])
        out[i] = (1.0 - t) * closed[k] + t * closed[k + 1]
    return out, params


def _ensure_outward_offset(uv: np.ndarray, offset_mm: float) -> np.ndarray:
    """Offset in 2D; flip sign if the result shrinks enclosed area."""
    if abs(offset_mm) < 1e-12:
        return np.asarray(uv, dtype=np.float64).copy()
    a0 = _shoelace_area(uv)
    cand = _offset_uv(uv, float(offset_mm))
    if _shoelace_area(cand) + 1e-6 < a0:
        cand = _offset_uv(uv, float(-offset_mm))
    return cand


def _ensure_inward_offset(uv: np.ndarray, offset_mm: float) -> np.ndarray:
    """Offset a closed 2D profile inward by a bounded distance."""
    if abs(offset_mm) < 1e-12:
        return np.asarray(uv, dtype=np.float64).copy()
    area = abs(_shoelace_area(uv))
    candidates = (_offset_uv(uv, -abs(offset_mm)), _offset_uv(uv, abs(offset_mm)))
    inward = [candidate for candidate in candidates if 1e-6 < abs(_shoelace_area(candidate)) < area]
    if not inward:
        raise DentalBaseError("inward perimeter offset collapsed or expanded the profile")
    return min(inward, key=lambda candidate: abs(_shoelace_area(candidate)))


def _strip_quads(a_off: int, b_off: int, n: int) -> list[list[int]]:
    """Consistent strip triangulation between two corresponding rings of size n."""
    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        a0, a1 = a_off + i, a_off + j
        b0, b1 = b_off + i, b_off + j
        faces.append([a0, a1, b1])
        faces.append([a0, b1, b0])
    return faces




def _zip_dense_to_sparse(
    dense_idx: np.ndarray,
    dense_pts: np.ndarray,
    sparse_abs_off: int,
    sparse_pts: np.ndarray,
) -> list[list[int]]:
    """
    Stitch dense hole → sparse loft top by arc-length correspondence.

    Guarantees every dense boundary edge is adjacent to ≥1 zip face, and every
    sparse top-ring edge is adjacent to ≥1 zip face.
    """
    d_pts = np.asarray(dense_pts, dtype=np.float64)
    s_pts = np.asarray(sparse_pts, dtype=np.float64)
    m = len(dense_idx)
    n = len(s_pts)
    if m < 3 or n < 3:
        raise DentalBaseError("R14.2_CONTROLLED_CONTOUR_LOFT_FAILED (zip ring too short)")

    closed = np.vstack([d_pts, d_pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = max(float(cum[-1]), 1e-9)
    pd = cum[:-1] / total
    sparse_of = np.asarray(
        [int(round(float(p) * n)) % n for p in pd], dtype=np.int64
    )

    faces: list[list[int]] = []

    def _s(i: int) -> int:
        return int(sparse_abs_off) + (int(i) % n)

    def _d(k: int) -> int:
        return int(dense_idx[int(k) % m])

    for k in range(m):
        k1 = (k + 1) % m
        da, db = _d(k), _d(k1)
        if da == db:
            continue
        sa, sb = int(sparse_of[k]), int(sparse_of[k1])
        if sa == sb:
            faces.append([da, db, _s(sa)])
        else:
            forward = (sb - sa) % n
            backward = (sa - sb) % n
            if forward <= backward:
                faces.append([da, db, _s(sa)])
                cur = sa
                while cur != sb:
                    nxt = (cur + 1) % n
                    faces.append([db, _s(nxt), _s(cur)])
                    cur = nxt
            else:
                faces.append([da, db, _s(sa)])
                cur = sa
                while cur != sb:
                    nxt = (cur - 1) % n
                    faces.append([db, _s(nxt), _s(cur)])
                    cur = nxt

    used_sparse_edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if (
                sparse_abs_off <= u < sparse_abs_off + n
                and sparse_abs_off <= v < sparse_abs_off + n
            ):
                used_sparse_edges.add((min(u, v), max(u, v)))
    for i in range(n):
        si, sj = _s(i), _s(i + 1)
        key = (min(si, sj), max(si, sj))
        if key in used_sparse_edges:
            continue
        t0 = i / float(n)
        t1 = (i + 1) / float(n)
        k0 = int(np.argmin(np.minimum(np.abs(pd - t0), 1.0 - np.abs(pd - t0))))
        k1 = int(np.argmin(np.minimum(np.abs(pd - t1), 1.0 - np.abs(pd - t1))))
        faces.append([si, sj, _d(k1)])
        if k0 != k1:
            faces.append([si, _d(k1), _d(k0)])
        else:
            faces.append([si, sj, _d(k0)])

    uniq: list[list[int]] = []
    seen: set[tuple[int, int, int]] = set()
    for a, b, c in faces:
        if a == b or b == c or a == c:
            continue
        key = tuple(sorted((a, b, c)))
        if key in seen:
            continue
        seen.add(key)
        uniq.append([a, b, c])
    if len(uniq) < n:
        raise DentalBaseError(
            "R14.2_CONTROLLED_CONTOUR_LOFT_FAILED (zip produced too few faces)"
        )
    return uniq


def _cap_tiny_boundary_loops(
    vertices: np.ndarray, faces: np.ndarray, *, max_edges: int = 8
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fan-fill microscopic residual boundary loops (no MeshLib round-trip)."""
    import trimesh
    from collections import defaultdict

    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    be = tm.edges[trimesh.grouping.group_rows(tm.edges_sorted, require_count=1)]
    if len(be) == 0:
        return vertices, faces, 0
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in be:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    # Only simple degree-2 loops.
    if any(len(ns) != 2 for ns in adj.values()):
        return vertices, faces, 0
    seen: set[int] = set()
    loops: list[list[int]] = []
    for start in list(adj):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        cur = start
        prev: int | None = None
        while True:
            opts = [x for x in adj[cur] if x != prev]
            nxt = opts[0] if opts else None
            if nxt is None or nxt == start:
                break
            if nxt in seen:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
            if len(loop) > max_edges + 2:
                break
        if 3 <= len(loop) <= max_edges:
            loops.append(loop)
    if not loops:
        return vertices, faces, 0
    extra: list[list[int]] = []
    for loop in loops:
        # Fan from first vertex.
        a0 = loop[0]
        for i in range(1, len(loop) - 1):
            extra.append([a0, loop[i], loop[i + 1]])
    if not extra:
        return vertices, faces, 0
    out_f = np.vstack([faces, np.asarray(extra, dtype=np.int64)])
    return vertices, out_f, len(loops)


def _triangulate_ring_floor(
    uv: np.ndarray,
    origin: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    normal: np.ndarray,
    height: float,
    vert_offset: int,
) -> tuple[np.ndarray, list[list[int]], str]:
    """Planar floor from ring UV — temporary earcut; R14.3 may replace via MeshLib fill."""
    method = "mapbox_earcut"
    try:
        plate_uv3, plate_f = _triangulate_profile_meshlib(uv)
        method = "meshlib_triangulateContours"
        plate_uv = plate_uv3[:, :2]
        # Remap: prefer earcut on exact ring verts for 1:1 boundary match.
        # triangulateContours invents its own boundary verts — use earcut for shared ring.
        raise RuntimeError("prefer_earcut_shared_ring")
    except Exception:
        faces_idx = _triangulate_closed_uv(uv)
        method = "mapbox_earcut"
        floor_pts = _from_plane(uv, origin, x_axis, y_axis, float(height), normal)
        faces = [
            [vert_offset + int(a), vert_offset + int(b), vert_offset + int(c)]
            for a, b, c in faces_idx.tolist()
        ]
        return floor_pts, faces, method


def _largest_coplanar_facet_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Face indices of the largest coplanar facet (R14.2/R14.3 Ring2 floor)."""
    import trimesh

    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    facets = list(tm.facets)
    if not facets:
        raise DentalBaseError("R14.3_FLOOR_FILL_FAILED (no coplanar facets)")
    areas = [float(tm.area_faces[f].sum()) for f in facets]
    return np.asarray(facets[int(np.argmax(areas))], dtype=np.int64)


def replace_base_floor_triangulation(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    method: str = FLOOR_FILL_METHOD,
    subdiv_max_edge_mm: float = FLOOR_SUBDIV_MAX_EDGE_MM,
    subdiv_max_splits: int = FLOOR_SUBDIV_MAX_SPLITS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    R14.3: replace ONLY the largest coplanar base-floor facet triangulation.

    Preserves Ring2 boundary vertex positions (verified). Does not move loft
    shoulder/top rings or crown surface. Does not restore buildBottom.
    """
    if method in {"earcut", "mapbox_earcut", "none", ""}:
        return (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            {"floor_method": "mapbox_earcut", "floor_replaced": False},
        )
    if not meshlib_available():
        raise DentalBaseError("R14.3_FLOOR_FILL_FAILED (MeshLib required)")

    import meshlib.mrmeshpy as mr
    from engines.geometry.meshlib_prepared_arch import _mesh_to_numpy, _numpy_to_mesh

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    floor_fi = _largest_coplanar_facet_faces(v, f)
    if len(floor_fi) < 3:
        raise DentalBaseError("R14.3_FLOOR_FILL_FAILED (floor facet too small)")

    # Snapshot Ring2 boundary positions from the earcut floor before delete.
    from collections import Counter

    ec: Counter = Counter()
    for tri in f[floor_fi]:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            ec[(min(a, b), max(a, b))] += 1
    boundary_ids = sorted({a for e, c in ec.items() if c == 1 for a in e})
    boundary_pts = v[np.asarray(boundary_ids, dtype=np.int64)].copy()

    keep = np.ones(len(f), dtype=bool)
    keep[floor_fi] = False
    mesh = _numpy_to_mesh(mr, v, f[keep])
    holes = list(mesh.topology.findHoleRepresentiveEdges())
    if not holes:
        raise DentalBaseError("R14.3_FLOOR_FILL_FAILED (no hole after floor delete)")
    # Unique primary hole should be Ring2 (~loft sample count).
    best = holes[0]
    best_n = -1
    for e in holes:
        ring = mesh.topology.getLeftRing(e)
        try:
            n = int(ring.size())
        except Exception:
            n = len(list(ring))
        if n > best_n:
            best_n = n
            best = e
    if best_n < 16:
        raise DentalBaseError(
            f"R14.3_FLOOR_FILL_FAILED (floor hole too small: {best_n} edges)"
        )

    if method == "meshlib_min_tri_angle":
        params = mr.FillHoleParams()
        params.metric = mr.getMinTriAngleMetric(mesh)
        params.smoothBd = False
        mr.fillHole(mesh, best, params)
        floor_method = "meshlib_fillHole_getMinTriAngleMetric"
    elif method == "meshlib_fill_nicely_min_tri_angle":
        settings = mr.FillHoleNicelySettings()
        settings.smoothCurvature = False
        settings.triangulateOnly = False
        settings.triangulateParams.metric = mr.getMinTriAngleMetric(mesh)
        settings.triangulateParams.smoothBd = False
        settings.subdivideSettings.maxEdgeLen = float(subdiv_max_edge_mm)
        settings.subdivideSettings.maxEdgeSplits = int(subdiv_max_splits)
        mr.fillHoleNicely(mesh, best, settings)
        floor_method = (
            f"meshlib_fillHoleNicely_getMinTriAngleMetric_"
            f"maxEdgeLen={float(subdiv_max_edge_mm)}"
        )
    else:
        raise DentalBaseError(f"R14.3_FLOOR_FILL_FAILED (unknown method={method})")

    out_v, out_f = _mesh_to_numpy(mesh)

    # Verify Ring2 boundary positions survived (nearest-neighbour match).
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(out_v).query(boundary_pts, k=1)
    max_dev = float(np.max(dist))
    if max_dev > 1e-3:
        raise DentalBaseError(
            "R14.3_FLOOR_FILL_FAILED "
            f"(Ring2 boundary moved max_dev={max_dev:.6f}mm)"
        )

    meta = {
        "floor_method": floor_method,
        "floor_replaced": True,
        "floor_fill_method": method,
        "floor_subdiv_max_edge_mm": float(subdiv_max_edge_mm)
        if "nicely" in method
        else None,
        "floor_hole_edges": int(best_n),
        "ring2_boundary_max_dev_mm": max_dev,
        "earcut_floor_faces_removed": int(len(floor_fi)),
        "build_bottom_used": False,
    }
    return out_v, out_f, meta


def build_controlled_contour_loft(
    *,
    dense_hole_idx: np.ndarray,
    dense_hole_pts: np.ndarray,
    contour: DentalBaseContour,
    base_height: float,
    loft_samples: int = LOFT_SAMPLE_COUNT,
    shoulder_offset_mm: float = LOFT_SHOULDER_OFFSET_MM,
    shoulder_depth_mm: float = LOFT_SHOULDER_DEPTH_MM,
    base_offset_mm: float = LOFT_BASE_OFFSET_MM,
    depth_mode: str = LOFT_DEPTH_MODE_FIXED,
    floor_clearance_mm: float = ADAPTIVE_FLOOR_CLEARANCE_MM,
    shoulder_clearance_mm: float = ADAPTIVE_SHOULDER_CLEARANCE_MM,
    min_depth_mm: float = ADAPTIVE_MIN_DEPTH_MM,
    max_depth_mm: float = ADAPTIVE_MAX_DEPTH_MM,
    edge_profile_mm: float = 0.0,
    share_cut_boundary: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], list[list[int]], dict[str, Any]]:
    """
    Build a loft from the exact dense cut boundary, then walls + floor.

    Returns (new_vertices, ring0_pts, loft_faces_local, zip_faces_abs_ready, meta).
    ``share_cut_boundary=True`` returns the exact dense cut ring for experimental
    shared-index assembly. The default retains the existing resampled ring and
    zipper, because the exact-boundary candidate currently increases real-case
    collisions and has not passed geometry acceptance.

    depth_mode="boundary_adaptive" ignores base_height/shoulder_depth_mm and resolves
    them from the top-ring heights: floor = deepest boundary point - floor_clearance_mm,
    clamped to [min_depth_mm, max_depth_mm] below the ring mean; fails closed when the
    clamp would put the floor above any boundary point.
    """
    if depth_mode not in LOFT_DEPTH_MODES:
        raise DentalBaseError(f"unknown loft depth_mode: {depth_mode!r}")
    if share_cut_boundary:
        ring0 = np.asarray(dense_hole_pts, dtype=np.float64).copy()
    else:
        ring0, _params = _resample_polyline_arc(dense_hole_pts, int(loft_samples))
    origin = np.asarray(contour.plane_origin, dtype=np.float64)
    normal = np.asarray(contour.plane_normal, dtype=np.float64)
    x_axis = np.asarray(contour.plane_x, dtype=np.float64)
    y_axis = np.asarray(contour.plane_y, dtype=np.float64)

    uv0 = _project_to_plane(ring0, origin, x_axis, y_axis)
    heights = (ring0 - origin) @ normal
    ring0_h = float(np.mean(heights))
    deepest_below = float(ring0_h - np.min(heights))
    highest_above = float(np.max(heights) - ring0_h)
    depth_clamped = False
    if depth_mode == LOFT_DEPTH_MODE_BOUNDARY_ADAPTIVE:
        if not (0 < float(min_depth_mm) <= float(max_depth_mm)):
            raise DentalBaseError("adaptive loft requires 0 < min_depth_mm <= max_depth_mm")
        wanted = deepest_below + float(floor_clearance_mm)
        base_height = float(np.clip(wanted, float(min_depth_mm), float(max_depth_mm)))
        depth_clamped = abs(base_height - wanted) > 1e-9
        if base_height < deepest_below + ADAPTIVE_RING_MARGIN_MM:
            raise DentalBaseError(
                "R14.2_CONTROLLED_CONTOUR_LOFT_FAILED "
                f"(boundary depth {deepest_below:.2f}mm exceeds adaptive max {float(max_depth_mm):.2f}mm)"
            )
        shoulder_depth_mm = min(
            deepest_below + float(shoulder_clearance_mm),
            base_height - ADAPTIVE_RING_MARGIN_MM,
        )
    if not np.isfinite(edge_profile_mm) or edge_profile_mm < 0:
        raise DentalBaseError("edge_profile_mm must be finite and >= 0")
    if edge_profile_mm >= float(base_height):
        raise DentalBaseError("edge profile must be smaller than base depth")
    shoulder_h = ring0_h - float(shoulder_depth_mm)
    floor_h = ring0_h - float(base_height)
    walls = heights - floor_h
    uv1 = _ensure_outward_offset(uv0, float(shoulder_offset_mm))
    uv2 = _ensure_outward_offset(uv0, float(base_offset_mm))
    ring1 = _from_plane(
        uv1, origin, x_axis, y_axis, ring0_h - float(shoulder_depth_mm), normal
    )
    n = len(ring0)
    rings = [ring0, ring1]
    profile_offsets: list[float] = []
    profile_heights: list[float] = []
    if edge_profile_mm > 1e-9:
        outer_area = abs(_shoelace_area(uv2))
        floor_uv = _ensure_inward_offset(uv2, float(edge_profile_mm))
        floor_area = abs(_shoelace_area(floor_uv))
        if floor_area <= 1e-8 or floor_area >= outer_area:
            raise DentalBaseError("edge profile produces an invalid or non-inset floor perimeter")
        # A four-segment quarter round rolls the lower outside edge into the flat
        # floor.  Each ring has identical sample correspondence, so no remeshing or
        # source-scan vertex changes are introduced.
        for angle in np.linspace(0.0, np.pi / 2.0, 5):
            offset = float(base_offset_mm) - float(edge_profile_mm) * (1.0 - np.cos(angle))
            height = float(base_height) - float(edge_profile_mm) * (1.0 - np.sin(angle))
            uv = (
                _ensure_inward_offset(uv2, float(edge_profile_mm) * (1.0 - np.cos(angle)))
                if angle > 1e-9
                else uv2.copy()
            )
            rings.append(
                _from_plane(uv, origin, x_axis, y_axis, ring0_h - height, normal)
            )
            profile_offsets.append(offset)
            profile_heights.append(height)
        floor_uv = _project_to_plane(rings[-1], origin, x_axis, y_axis)
        ring2 = rings[-1]
    else:
        ring2 = _from_plane(
            uv2, origin, x_axis, y_axis, ring0_h - float(base_height), normal
        )
        rings.append(ring2)
        floor_uv = uv2
    new_v = np.vstack(rings)
    ring_offsets = [index * n for index in range(len(rings))]
    loft_faces: list[list[int]] = []
    for first, second in zip(ring_offsets[:-1], ring_offsets[1:], strict=True):
        loft_faces.extend(_strip_quads(first, second, n))
    _floor_pts, floor_faces, floor_method = _triangulate_ring_floor(
        floor_uv, origin, x_axis, y_axis, normal, ring0_h - float(base_height), ring_offsets[-1]
    )
    loft_faces.extend(floor_faces)

    zip_local = (
        []
        if share_cut_boundary
        else _zip_dense_to_sparse(dense_hole_idx, dense_hole_pts, 0, ring0)
    )

    meta = {
        "base_generation_method": "controlled_contour_loft",
        "build_bottom_used": False,
        "loft_ring_count": len(rings),
        "loft_samples": int(n),
        "loft_top_ring_vertices": int(n),
        "loft_top_ring_shared_with_cut": bool(share_cut_boundary),
        "top_ring_correspondence": (
            "exact_cut_boundary_vertex_indices"
            if share_cut_boundary
            else "resampled_ring_with_dense_boundary_zipper"
        ),
        "shoulder_offset_mm": float(shoulder_offset_mm),
        "shoulder_depth_mm": float(shoulder_depth_mm),
        "base_offset_mm": float(base_offset_mm),
        "edge_profile_mm": float(edge_profile_mm),
        "edge_profile_ring_offsets_mm": profile_offsets,
        "edge_profile_ring_heights_mm": profile_heights,
        "base_depth_mm": float(base_height),
        "loft_depth_mode": str(depth_mode),
        "boundary_height_spread_mm": float(np.max(heights) - np.min(heights)),
        "boundary_deepest_below_mean_mm": deepest_below,
        "boundary_highest_above_mean_mm": highest_above,
        "loft_depth_clamped": bool(depth_clamped),
        "loft_ring0_points_below_shoulder": int(np.sum(heights < shoulder_h)),
        "loft_wall_min_mm": float(np.min(walls)),
        "loft_wall_max_mm": float(np.max(walls)),
        "loft_wall_mean_mm": float(np.mean(walls)),
        **(
            {
                "floor_clearance_mm": float(floor_clearance_mm),
                "shoulder_clearance_mm": float(shoulder_clearance_mm),
                "min_depth_mm": float(min_depth_mm),
                "max_depth_mm": float(max_depth_mm),
            }
            if depth_mode == LOFT_DEPTH_MODE_BOUNDARY_ADAPTIVE
            else {}
        ),
        "floor_method": floor_method,
        "ring0_mean_height": ring0_h,
        "dense_hole_verts": int(len(dense_hole_idx)),
        "top_ring_deviation_mm": (
            0.0
            if share_cut_boundary
            else float(np.mean([np.min(np.linalg.norm(dense_hole_pts - p, axis=1)) for p in ring0]))
        ),
        "top_ring_deviation_max_mm": (
            0.0
            if share_cut_boundary
            else float(np.max([np.min(np.linalg.norm(dense_hole_pts - p, axis=1)) for p in ring0]))
        ),
    }
    return new_v, ring0, loft_faces, zip_local, meta


def prepare_base_via_controlled_surface_cut(
    scan_v: np.ndarray,
    scan_f: np.ndarray,
    contour: DentalBaseContour,
    *,
    base_height: float = 8.0,
    contour_offset_mm: float = 0.0,
    max_projection_mm: float = MAX_PROJECTION_MM,
    loft_samples: int = LOFT_SAMPLE_COUNT,
    floor_fill_method: str = FLOOR_FILL_METHOD,
    loft_options: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    R14.2/R14.3: project → cut → controlled contour loft; R14.3 replaces floor only.
    """
    loft_kwargs = _validated_loft_options(loft_options)
    if abs(float(contour_offset_mm)) > 1e-9:
        raise DentalBaseError(
            "R14.1_CONTROLLED_SURFACE_CUT_FAILED "
            "(contour_offset_mm must be 0 for the cut experiment)"
        )
    if not meshlib_available():
        raise DentalBaseError("R14.1_CONTROLLED_SURFACE_CUT_FAILED (MeshLib required)")
    if not np.isfinite(base_height) or base_height <= 0:
        raise DentalBaseError("base_height must be positive")

    import meshlib.mrmeshpy as mr
    from engines.geometry.meshlib_prepared_arch import _mesh_to_numpy, _numpy_to_mesh
    from scipy.spatial import cKDTree

    mesh = _numpy_to_mesh(mr, scan_v, scan_f)
    driver = np.asarray(contour.points, dtype=np.float64)
    projected, _dists, proj_meta = _project_contour_to_meshlib(
        mesh, mr, driver, max_projection_mm=float(max_projection_mm)
    )
    projected = repair_cut_contour(
        projected, contour.plane_origin, contour.plane_x, contour.plane_y
    )
    proj_meta["cut_contour_points"] = int(len(projected))

    cont = mr.std_vector_Vector3_float()
    for p in projected:
        cont.append(mr.Vector3f(float(p[0]), float(p[1]), float(p[2])))

    try:
        left = mr.cutMeshByContour(mesh, cont)
    except Exception as exc:
        raise DentalBaseError(
            f"R14.1_CONTROLLED_SURFACE_CUT_FAILED (cutMeshByContour: {exc})"
        ) from exc

    deleted_side = _delete_fringe_faces(mesh, mr, left)

    # Prefill micro noise holes so only the controlled outer hole remains for lofting.
    prefill = mr.std_vector_Id_EdgeTag()
    for e in list(mesh.topology.findHoleRepresentiveEdges()):
        peri = float(mr.holePerimeter(mesh.topology, mesh.points, e))
        if 0.0 < peri < RESIDUAL_HOLE_PERIMETER_MM:
            prefill.append(e)
    prefilled = int(len(prefill))
    if prefilled:
        pp = mr.FillHoleParams()
        try:
            pp.metric = mr.getUniversalMetric(mesh)
        except Exception:
            pass
        mr.fillHoles(mesh, prefill, pp)

    best_edge, best_peri, hole_inv = _largest_hole_edge(mesh, mr)

    cut_v, cut_f = _mesh_to_numpy(mesh)
    hole_idx_ml = _hole_loop_vertex_indices(mesh, mr, best_edge)
    hole_pts_ml = np.asarray(
        [
            [
                mesh.points[mr.VertId(int(i))].x,
                mesh.points[mr.VertId(int(i))].y,
                mesh.points[mr.VertId(int(i))].z,
            ]
            for i in hole_idx_ml
        ],
        dtype=np.float64,
    )
    tree = cKDTree(cut_v)
    dist, hole_idx_np = tree.query(hole_pts_ml, k=1)
    if float(np.max(dist)) > 1e-3:
        raise DentalBaseError(
            "R14.2_CONTROLLED_CONTOUR_LOFT_FAILED "
            f"(hole map max_dist={float(np.max(dist)):.6f})"
        )
    hole_idx_np = np.asarray(hole_idx_np, dtype=np.int64)
    hole_pts = cut_v[hole_idx_np]

    try:
        loft_v, ring0, loft_faces, zip_local, loft_meta = build_controlled_contour_loft(
            dense_hole_idx=hole_idx_np,
            dense_hole_pts=hole_pts,
            contour=contour,
            base_height=float(base_height),
            loft_samples=int(loft_samples),
            **loft_kwargs,
        )
    except DentalBaseError:
        raise
    except Exception as exc:
        raise DentalBaseError(f"R14.2_CONTROLLED_CONTOUR_LOFT_FAILED ({exc})") from exc

    loft_off = int(len(cut_v))
    share_cut_boundary = bool(loft_kwargs.get("share_cut_boundary", False))
    if share_cut_boundary:
        # Experimental exact shared-index top ring. It is kept opt-in until a
        # candidate passes the real collision and clearance gates.
        top_ring_count = int(len(hole_idx_np))
        out_v = np.vstack([cut_v, loft_v[top_ring_count:]])
    else:
        out_v = np.vstack([cut_v, loft_v])
    out_faces: list[list[int]] = [list(map(int, t)) for t in cut_f.tolist()]
    if share_cut_boundary:
        for tri in loft_faces:
            mapped_face = []
            for local_id in tri:
                local_id = int(local_id)
                if local_id < top_ring_count:
                    mapped_face.append(int(hole_idx_np[local_id]))
                else:
                    mapped_face.append(loft_off + local_id - top_ring_count)
            out_faces.append(mapped_face)
    else:
        out_faces.extend(_zip_dense_to_sparse(hole_idx_np, hole_pts, loft_off, ring0))
        out_faces.extend([[loft_off + int(x) for x in tri] for tri in loft_faces])
    out_f = np.asarray(out_faces, dtype=np.int64)

    # Drop micro components from zip debris; keep dominant prepared body.
    import trimesh

    tm = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
    comps = tm.split(only_watertight=False)
    residual_filled = 0
    tiny_loops_capped = 0
    if len(comps) > 1:
        kept = max(comps, key=lambda c: len(c.faces))
        if len(kept.faces) >= 0.5 * len(out_f):
            out_v = np.asarray(kept.vertices, dtype=np.float64)
            out_f = np.asarray(kept.faces, dtype=np.int64)

    # Cap microscopic residual loops without MeshLib round-trip (avoids phantoms).
    try:
        check = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
        be = check.edges[trimesh.grouping.group_rows(check.edges_sorted, require_count=1)]
        if 0 < len(be) <= 64:
            out_v, out_f, tiny_loops_capped = _cap_tiny_boundary_loops(
                out_v, out_f, max_edges=8
            )
            check = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
            be = check.edges[
                trimesh.grouping.group_rows(check.edges_sorted, require_count=1)
            ]
            # Collapse near-coincident boundary digons (duplicate verts ~0.04mm).
            if len(be) > 0:
                bverts = np.unique(be.reshape(-1))
                # Pairwise snap within 0.05mm among boundary verts only.
                from scipy.spatial import cKDTree as _KD

                tree = _KD(out_v[bverts])
                pairs = tree.query_pairs(r=0.05)
                if pairs:
                    parent = {int(v): int(v) for v in bverts}

                    def _find(x: int) -> int:
                        while parent[x] != x:
                            parent[x] = parent[parent[x]]
                            x = parent[x]
                        return x

                    for i, j in pairs:
                        a = _find(int(bverts[i]))
                        b = _find(int(bverts[j]))
                        if a != b:
                            parent[b] = a
                    remap = np.arange(len(out_v), dtype=np.int64)
                    for v in bverts:
                        remap[int(v)] = _find(int(v))
                    out_f = remap[out_f]
                    # Drop degenerate faces and unreferenced verts via trimesh.
                    tm_s = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
                    tm_s.update_faces(tm_s.nondegenerate_faces())
                    tm_s.remove_unreferenced_vertices()
                    out_v = np.asarray(tm_s.vertices, dtype=np.float64)
                    out_f = np.asarray(tm_s.faces, dtype=np.int64)
                    check = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
                    be = check.edges[
                        trimesh.grouping.group_rows(check.edges_sorted, require_count=1)
                    ]
        if len(be) > 64:
            raise DentalBaseError(
                "R14.2_CONTROLLED_CONTOUR_LOFT_FAILED "
                f"(boundary_edges={len(be)})"
            )
    except DentalBaseError:
        raise
    except Exception as exc:
        loft_meta["residual_pass_warning"] = str(exc)

    # R14.3: replace earcut floor only AFTER seal (Ring2 becomes the sole hole).
    try:
        out_v, out_f, floor_replace_meta = replace_base_floor_triangulation(
            out_v,
            out_f,
            method=str(floor_fill_method),
        )
        loft_meta["floor_method"] = floor_replace_meta.get(
            "floor_method", loft_meta.get("floor_method")
        )
        loft_meta.update(
            {k: v for k, v in floor_replace_meta.items() if k != "build_bottom_used"}
        )
    except DentalBaseError:
        raise
    except Exception as exc:
        raise DentalBaseError(f"R14.3_FLOOR_FILL_FAILED ({exc})") from exc

    meta = {
        "strategy": "r14_3_controlled_surface_cut_contour_loft_floor_fill",
        "cut_method": "cutMeshByContour",
        "base_generation_method": "controlled_contour_loft",
        "build_bottom_used": False,
        "base_height": float(base_height),
        "contour_offset_mm": 0.0,
        "deleted_side": deleted_side,
        "new_boundary_perimeter_mm": float(best_peri),
        "post_cut_hole_inventory": hole_inv,
        "prefilled_micro_holes": prefilled,
        "residual_holes_filled": int(residual_filled),
        "tiny_boundary_loops_capped": int(tiny_loops_capped),
        "contour_hash": contour.contour_hash,
        "contour_sample_count": int(len(driver)),
        "used_raw_source_vertex_indices_for_walls": False,
        **proj_meta,
        **loft_meta,
        "base_height": float(loft_meta.get("base_depth_mm", base_height)),
    }
    return out_v, out_f, meta


def _drop_disconnected_specks(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_fraction: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop tiny disconnected fragments from the derived mesh before the cut.

    A scan speck of a few dozen faces is a separate surface. The cut path
    cannot cross from the arch onto that speck. Fragments that together are
    more than a small share of the arch are left in place.
    """
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    parts = mesh.split(only_watertight=False)
    if len(parts) < 2:
        return vertices, faces, 0
    largest = max(parts, key=lambda part: len(part.faces))
    extra = int(len(mesh.faces) - len(largest.faces))
    if extra <= 0 or len(largest.faces) < 0.5 * len(mesh.faces):
        return vertices, faces, 0
    if extra > max_fraction * len(largest.faces):
        return vertices, faces, 0
    return (
        np.asarray(largest.vertices, dtype=np.float64),
        np.asarray(largest.faces, dtype=np.int64),
        extra,
    )


def _weld_mesh(
    vertices: np.ndarray, faces: np.ndarray, *, digits: int = 5
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Merge duplicate STL vertices so boundary loops are topologically real."""
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    before_v = int(len(mesh.vertices))
    mesh.merge_vertices(merge_tex=False, merge_norm=False, digits_vertex=digits)
    after_v = int(len(mesh.vertices))
    meta = {
        "weld_digits": int(digits),
        "vertices_before_weld": before_v,
        "vertices_after_weld": after_v,
        "faces_after_weld": int(len(mesh.faces)),
    }
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
        meta,
    )


def prepare_dental_model_base(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    arch: str,
    case_id: str = "",
    source_scan_hash: str = "",
    base_height: float = 8.0,
    contour_offset_mm: float = 0.0,
    attach_to_scan: bool = True,
    sample_count: int = CUT_SAMPLE_COUNT,
    contour_smooth_passes: int = 6,
    max_projection_mm: float = MAX_PROJECTION_MM,
    floor_fill_method: str = FLOOR_FILL_METHOD,
    loft_options: dict[str, Any] | None = None,
) -> PreparedDentalBaseResult:
    """
    Build PREPARED dental model from DentalBaseContour (R14.3 floor-quality loft).

    Fail closed with REQUIRES_REVIEW: BASE_CONTOUR when contour is ambiguous.
    Fail closed with R14.1/R14.2/R14.3 errors on cut/loft/floor failure.
    Source file bytes remain immutable; welding applies only to the derived copy.
    """
    if arch not in {"upper", "lower"}:
        raise DentalBaseError("arch must be upper or lower")
    t0 = time.perf_counter()
    raw_v = np.asarray(vertices, dtype=np.float64)
    raw_f = np.asarray(faces, dtype=np.int64)
    parent_hash = geometry_hash(raw_v, raw_f)
    warnings: list[str] = []

    src_v, src_f, weld_meta = _weld_mesh(raw_v, raw_f)
    if weld_meta["vertices_after_weld"] < 8:
        raise DentalBaseError("REQUIRES_REVIEW: BASE_CONTOUR (weld emptied mesh)")
    if weld_meta["vertices_before_weld"] != weld_meta["vertices_after_weld"]:
        warnings.append(
            f"welded_duplicate_vertices:{weld_meta['vertices_before_weld']}->{weld_meta['vertices_after_weld']}"
        )
    src_v, src_f, dropped_specks = _drop_disconnected_specks(src_v, src_f)
    if dropped_specks:
        warnings.append(f"dropped_disconnected_faces:{dropped_specks}")

    # 128 samples sometimes lands a cut path across itself. The next two
    # densities stay on the same surface and are tried only after that failure.
    sample_counts = [int(sample_count)]
    if int(sample_count) == CUT_SAMPLE_COUNT:
        sample_counts.extend((CUT_SAMPLE_COUNT + 32, CUT_SAMPLE_COUNT + 64))
    contour = None
    loops = None
    out_v = out_f = base_meta = None
    for count in sample_counts:
        try:
            contour, loops = build_dental_base_contour(
                src_v,
                src_f,
                case_id=case_id,
                source_scan_hash=source_scan_hash,
                arch=arch,
                sample_count=count,
                smooth_passes=contour_smooth_passes,
            )
            if not attach_to_scan:
                break
            out_v, out_f, base_meta = prepare_base_via_controlled_surface_cut(
                src_v,
                src_f,
                contour,
                base_height=float(base_height),
                contour_offset_mm=float(contour_offset_mm),
                max_projection_mm=float(max_projection_mm),
                floor_fill_method=str(floor_fill_method),
                loft_options=loft_options,
            )
            if count != sample_counts[0]:
                warnings.append(f"cut_resampled:{count}")
            break
        except DentalBaseError as exc:
            if "self intersections" not in str(exc) or count == sample_counts[-1]:
                raise
    assert contour is not None and loops is not None
    if attach_to_scan:
        n_added_v = int(len(out_v) - len(src_v))
        n_added_f = int(len(out_f) - len(src_f))
    else:
        base_v, base_f, base_meta = generate_solid_base_from_contour(
            contour,
            base_height=float(base_height),
            contour_offset_mm=float(contour_offset_mm) if contour_offset_mm else 0.8,
        )
        # The standalone base generator has separate top/bottom rim and plate vertex arrays.
        # Weld exact duplicate coordinates before component inspection so the caps connect to
        # their walls instead of being mistaken for detached islands and discarded below.
        out_v, inverse = np.unique(np.asarray(base_v, dtype=np.float64), axis=0, return_inverse=True)
        out_f = inverse[np.asarray(base_f, dtype=np.int64)]
        n_added_v = int(len(out_v))
        n_added_f = int(len(out_f))

    try:
        import trimesh

        tm = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
        comps = tm.split(only_watertight=False)
        if len(comps) > 1:
            kept = max(comps, key=lambda c: len(c.faces))
            if len(kept.faces) >= 0.5 * len(out_f):
                dropped = int(len(out_f) - len(kept.faces))
                warnings.append(f"dropped_small_components_faces:{dropped}")
                out_v = np.asarray(kept.vertices, dtype=np.float64)
                out_f = np.asarray(kept.faces, dtype=np.int64)
                tm = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
                comps = [tm]
        check = tm
        watertight = bool(check.is_watertight)
        try:
            volume = float(abs(check.volume)) if watertight else None
        except Exception:
            volume = None
        try:
            be = check.edges[trimesh.grouping.group_rows(check.edges_sorted, require_count=1)]
            boundary_edge_count = int(len(be))
        except Exception:
            boundary_edge_count = -1
        try:
            self_intersections = (
                bool(check.is_self_intersecting)
                if hasattr(check, "is_self_intersecting")
                else None
            )
        except Exception:
            self_intersections = None
        components = len(comps)
    except Exception:
        watertight = False
        volume = None
        boundary_edge_count = -1
        self_intersections = None
        components = -1

    inventory = [
        {
            "index": L.index,
            "perimeter_mm": L.perimeter_mm,
            "projected_area": L.projected_area,
            "planar_deviation_mm": L.planar_deviation_mm,
            "centroid_dist_mm": L.centroid_dist_mm,
            "mean_radius_mm": L.mean_radius_mm,
            "uv_extent_u": L.uv_extent_u,
            "uv_extent_v": L.uv_extent_v,
            "aspect_ratio": L.aspect_ratio,
            "contour_type": L.contour_type.value,
            "score": L.score,
            "score_components": dict(L.score_components),
            "discovery": L.discovery,
            "vertex_count": int(len(L.vertex_indices)),
            "selected": L.index == contour.source_loop_index,
        }
        for L in loops
    ]
    provenance = {
        "source_case_id": case_id,
        "source_scan_hash": source_scan_hash,
        "source_arch": arch,
        "parent_geometry_hash": parent_hash,
        "geometry_hash": geometry_hash(out_v, out_f),
        "contour_hash": contour.contour_hash,
        "weld": weld_meta,
        "operation_sequence": [
            "weld_duplicate_vertices",
            "boundary_loop_classify",
            "outer_contour_select",
            "contour_smooth",
            "project_contour_to_surface",
            "cutMeshByContour",
            "delete_fringe",
            "prefill_micro_holes",
            (
                "reuse_exact_cut_boundary_vertex_indices"
                if base_meta.get("loft_top_ring_shared_with_cut")
                else "resample_and_zip_cut_boundary_to_top_ring"
            ),
            "controlled_contour_loft",
            "drop_micro_components",
            "fillHoles_residual_micro",
            "replace_base_floor_triangulation",
        ]
        if attach_to_scan
        else [
            "weld_duplicate_vertices",
            "boundary_loop_classify",
            "outer_contour_select",
            "contour_smooth",
            "standalone_solid_base",
        ],
        "operation_parameters": {
            "base_height": float(base_height),
            "contour_offset_mm": float(contour_offset_mm),
            "sample_count": int(sample_count),
            "max_projection_mm": float(max_projection_mm),
            "floor_fill_method": str(floor_fill_method),
            "loft_options": dict(_validated_loft_options(loft_options)),
            **base_meta,
            "contour": contour.to_dict(),
        },
        "presentation_derived_classification": GEOMETRY_CLASS,
        "method": METHOD,
        "method_version": METHOD_VERSION,
        "library": LIBRARY,
        "clinical_source_unchanged": True,
        "observed_anatomy": False,
        "for_segmentation_input": False,
        "r13_extend_hole_used": False,
        "r14_1_controlled_surface_cut": bool(attach_to_scan),
        "r14_2_controlled_contour_loft": bool(attach_to_scan),
        "r14_3_floor_quality": bool(attach_to_scan)
        and str(floor_fill_method) not in {"earcut", "mapbox_earcut", "none", ""},
        "build_bottom_used": bool(base_meta.get("build_bottom_used", False))
        if attach_to_scan
        else False,
    }
    metrics = {
        "source_vertices": int(len(raw_v)),
        "source_faces": int(len(raw_f)),
        "welded_vertices": int(len(src_v)),
        "welded_faces": int(len(src_f)),
        "prepared_vertices": int(len(out_v)),
        "prepared_faces": int(len(out_f)),
        "added_vertices": n_added_v,
        "added_faces": n_added_f,
        "watertight": bool(watertight),
        "volume": volume,
        "boundary_edge_count": boundary_edge_count,
        "self_intersecting": self_intersections,
        "connected_components": int(components),
        "boundary_loops_found": len(loops),
        "projection_mean_mm": base_meta.get("projection_mean_mm"),
        "projection_max_mm": base_meta.get("projection_max_mm"),
        "new_boundary_perimeter_mm": base_meta.get("new_boundary_perimeter_mm"),
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return PreparedDentalBaseResult(
        vertices=out_v,
        faces=out_f,
        contour=contour,
        loop_inventory=inventory,
        metrics=metrics,
        warnings=warnings,
        provenance=provenance,
    )
