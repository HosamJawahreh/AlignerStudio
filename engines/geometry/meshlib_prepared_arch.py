"""
R13 — MeshLib prepared dental arch (DERIVED / PREPARED_SCAN).

Pipeline:
  REAL SOURCE SCAN (immutable)
    → ORIENT
    → TRIM (optional, caller)
    → MeshLib extendAllHoles + fillHoles  (Extrude Base equivalent)
    → PREPARED_SCAN

Clinical source bytes are never overwritten.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

METHOD = "meshlib_extend_holes_prepared_arch"
METHOD_VERSION = "r13_1.0.0"
LIBRARY = "MeshLib"
TRUTH_CLASS = "DERIVED_GEOMETRY"
GEOMETRY_CLASS = "PREPARED_SCAN"


class MeshLibPreparedArchError(RuntimeError):
    """Prepared-arch construction failures."""


@dataclass
class PreparedArchProvenance:
    case_id: str
    source_arch: str
    source_scan_hash: str
    parent_geometry_hash: str
    geometry_hash: str
    operation_sequence: list[str]
    operation_parameters: dict[str, Any]
    presentation_derived_classification: str
    method: str
    method_version: str
    library: str
    library_version: str
    timestamp_unix: float
    deterministic: bool
    for_segmentation_input: bool
    clinical_source_unchanged: bool = True
    observed_anatomy: bool = False
    clinical_surface: bool = False
    fabricated_roots: bool = False
    fabricated_fdi: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreparedArchResult:
    vertices: np.ndarray
    faces: np.ndarray
    provenance: PreparedArchProvenance
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def meshlib_available() -> bool:
    try:
        import meshlib.mrmeshpy as mr  # noqa: F401

        return True
    except Exception:
        return False


def meshlib_version() -> str:
    try:
        from importlib.metadata import version

        return version("meshlib")
    except Exception:
        return "unavailable"


def _require_mr():
    try:
        import meshlib.mrmeshpy as mr

        return mr
    except Exception as error:  # pragma: no cover
        raise MeshLibPreparedArchError(f"MeshLib unavailable: {error}") from error


def geometry_hash(vertices: np.ndarray, faces: np.ndarray) -> str:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1).round(4)
    f = np.asarray(faces, dtype=np.int64).reshape(-1)
    return hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()


def _numpy_to_mesh(mr: Any, vertices: np.ndarray, faces: np.ndarray) -> Any:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        raise MeshLibPreparedArchError("Cannot build MeshLib mesh from empty faces")
    Arr = mr.std_array_Vector3f_3
    vec = mr.std_vector_std_array_Vector3f_3()
    vec.resize(len(tris))
    for index, face in enumerate(tris):
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        vec[index] = Arr(
            [
                mr.Vector3f(float(verts[a, 0]), float(verts[a, 1]), float(verts[a, 2])),
                mr.Vector3f(float(verts[b, 0]), float(verts[b, 1]), float(verts[b, 2])),
                mr.Vector3f(float(verts[c, 0]), float(verts[c, 1]), float(verts[c, 2])),
            ]
        )
    return mr.MeshBuilder.fromPointTriples(vec)


def _mesh_to_numpy(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    points = mesh.points.vec
    vertices = np.asarray([[p.x, p.y, p.z] for p in points], dtype=np.float64)
    tri = mesh.topology.getAllTriVerts()
    faces = np.asarray([[int(t[0]), int(t[1]), int(t[2])] for t in tri], dtype=np.int64)
    return vertices, faces


def _infer_up_axis(vertices: np.ndarray) -> int:
    """Return axis index with smallest AABB extent (typical scan thickness)."""
    verts = np.asarray(vertices, dtype=np.float64)
    extents = verts.max(axis=0) - verts.min(axis=0)
    return int(np.argmin(extents))


def _extrusion_plane(
    mr: Any,
    vertices: np.ndarray,
    *,
    arch: str,
    base_height: float,
    up_axis: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Build a MeshLib Plane3f for hole extension.

    Plane sits base_height beyond the open side of the arch (away from crowns).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    axis = int(up_axis) if up_axis is not None else _infer_up_axis(verts)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    centroid = verts.mean(axis=0)

    # Unit up vector in +axis.
    n = [0.0, 0.0, 0.0]
    n[axis] = 1.0

    # Crowns tend to sit toward the side of the centroid relative to the open base.
    # Extend holes away from the crown side.
    # Prefer: if more mass is above mid-plane, extend toward min (negative axis).
    mid = 0.5 * (vmin[axis] + vmax[axis])
    above = float(np.mean(verts[:, axis] >= mid))
    # Dental convention: lower arches often open toward -Z after orientation; upper toward +Z.
    # Heuristic: extend toward the side with FEWER vertices near the extreme (open fringe).
    low_band = float(np.mean(verts[:, axis] <= vmin[axis] + 0.15 * (vmax[axis] - vmin[axis])))
    high_band = float(np.mean(verts[:, axis] >= vmax[axis] - 0.15 * (vmax[axis] - vmin[axis])))

    extend_negative = high_band >= low_band  # more solid near max → open near min
    if arch == "upper" and high_band < 0.02 and low_band < 0.02:
        extend_negative = True
    if arch == "lower" and high_band < 0.02 and low_band < 0.02:
        extend_negative = False

    if extend_negative:
        plane_coord = float(vmin[axis] - float(base_height))
        # Plane: n·x - d = 0 with n = +axis ⇒ d = plane_coord
        d = plane_coord
        direction = "negative_axis"
    else:
        plane_coord = float(vmax[axis] + float(base_height))
        d = plane_coord
        direction = "positive_axis"

    plane = mr.Plane3f(mr.Vector3f(n[0], n[1], n[2]), float(d))
    meta = {
        "up_axis_index": axis,
        "plane_coordinate": plane_coord,
        "plane_d": float(d),
        "extend_direction": direction,
        "base_height": float(base_height),
        "arch": arch,
        "vertex_fraction_above_mid": above,
        "low_band_fraction": low_band,
        "high_band_fraction": high_band,
    }
    return plane, meta


def _cull_long_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_edge_mm: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0:
        return verts, tris, 0
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e01 = np.linalg.norm(a - b, axis=1)
    e12 = np.linalg.norm(b - c, axis=1)
    e20 = np.linalg.norm(c - a, axis=1)
    keep = (e01 <= max_edge_mm) & (e12 <= max_edge_mm) & (e20 <= max_edge_mm)
    dropped = int(np.count_nonzero(~keep))
    if not np.any(keep):
        return verts, tris[:0], dropped
    sel = tris[keep]
    used = np.unique(sel.reshape(-1))
    lookup = {int(v): i for i, v in enumerate(used.tolist())}
    local_f = np.asarray(
        [[lookup[int(x)], lookup[int(y)], lookup[int(z)]] for x, y, z in sel.tolist()],
        dtype=np.int64,
    )
    return verts[used], local_f, dropped


def prepare_arch_meshlib(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    arch: str,
    case_id: str = "",
    source_scan_hash: str = "",
    base_height: float = 8.0,
    operation_sequence: list[str] | None = None,
    prior_parameters: dict[str, Any] | None = None,
    for_segmentation_input: bool = True,
    extend_largest_hole_only: bool = True,
) -> PreparedArchResult:
    """
    Extrude/cap open dental arch holes using MeshLib extendHole(s) + fillHoles.

    Input should already be oriented (and preferably trimmed). This stage does not
    invent gingiva/roots/FDI — it creates a DERIVED prepared body only.
    """
    if arch not in {"upper", "lower"}:
        raise MeshLibPreparedArchError("arch must be upper or lower")
    if not np.isfinite(base_height) or base_height <= 0:
        raise MeshLibPreparedArchError("base_height must be a positive finite number")

    mr = _require_mr()
    src_v = np.asarray(vertices, dtype=np.float64)
    src_f = np.asarray(faces, dtype=np.int64)
    if len(src_f) < 20:
        raise MeshLibPreparedArchError("too few faces for prepared arch")

    parent_hash = geometry_hash(src_v, src_f)
    warnings: list[str] = []
    t0 = time.perf_counter()

    mesh = _numpy_to_mesh(mr, src_v, src_f)
    holes_before = mr.findRightBoundary(mesh.topology)
    hole_edges = []
    hole_sizes = []
    for hole in list(holes_before):
        try:
            size = int(hole.size())
        except Exception:
            size = -1
        hole_sizes.append(size)
        if size >= 12:
            hole_edges.append(hole[0])

    plane, plane_meta = _extrusion_plane(mr, src_v, arch=arch, base_height=float(base_height))

    new_edges = None
    if extend_largest_hole_only and hole_edges:
        # Prefer the largest open perimeter (dental base), ignore tiny noise holes.
        best_i = int(np.argmax(hole_sizes)) if hole_sizes else 0
        try:
            best_edge = list(holes_before)[best_i][0]
            extended = mr.extendHole(mesh, best_edge, plane)
            Arr = mr.std_vector_EdgeId if hasattr(mr, "std_vector_EdgeId") else None
            if Arr is not None:
                new_edges = Arr()
                new_edges.resize(1)
                new_edges[0] = extended
            else:
                new_edges = [extended]
            plane_meta["extend_mode"] = "largest_hole_only"
            plane_meta["largest_hole_size"] = hole_sizes[best_i]
        except Exception as error:
            warnings.append(f"largest_hole_extend_failed:{error}")
            new_edges = mr.extendAllHoles(mesh, plane)
            plane_meta["extend_mode"] = "all_holes_fallback"
    else:
        new_edges = mr.extendAllHoles(mesh, plane)
        plane_meta["extend_mode"] = "all_holes"

    filled = False
    try:
        mr.fillHoles(mesh, new_edges)
        filled = True
    except Exception as error:
        warnings.append(f"fillHoles_batch_failed:{error}")
        for edge in list(new_edges):
            try:
                mr.fillHole(mesh, edge)
                filled = True
            except Exception:
                pass

    out_v, out_f = _mesh_to_numpy(mesh)
    out_v, out_f, long_dropped = _cull_long_faces(out_v, out_f, max_edge_mm=15.0)
    if long_dropped:
        warnings.append(f"culled_long_edge_faces:{long_dropped}")

    # Keep largest component only when it remains the dominant body (≥80% faces).
    try:
        import trimesh

        tm = trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)
        components = tm.split(only_watertight=False)
        if len(components) > 1:
            kept = max(components, key=lambda c: len(c.faces))
            if len(kept.faces) >= 0.8 * len(out_f):
                dropped = int(len(out_f) - len(kept.faces))
                if dropped > 0:
                    warnings.append(f"dropped_small_components_faces:{dropped}")
                out_v = np.asarray(kept.vertices, dtype=np.float64)
                out_f = np.asarray(kept.faces, dtype=np.int64)
                watertight = bool(kept.is_watertight)
            else:
                warnings.append("skipped_component_drop_largest_too_small")
                watertight = bool(tm.is_watertight)
        else:
            watertight = bool(tm.is_watertight)
    except Exception:
        watertight = False

    seq = list(operation_sequence or [])
    if "meshlib_extend_holes" not in seq:
        seq.append("meshlib_extend_holes")
    if filled and "meshlib_fill_holes" not in seq:
        seq.append("meshlib_fill_holes")

    params = {
        **(prior_parameters or {}),
        "base_height": float(base_height),
        "arch": arch,
        "plane": plane_meta,
        "holes_before": hole_sizes,
        "holes_extended": 1
        if plane_meta.get("extend_mode") == "largest_hole_only"
        else int(len(list(new_edges))),
        "extend_largest_hole_only": bool(extend_largest_hole_only),
    }

    out_hash = geometry_hash(out_v, out_f)
    lib_ver = meshlib_version()
    try:
        lib_ver = f"{lib_ver}/{mr.GetMRVersionString()}"
    except Exception:
        pass

    provenance = PreparedArchProvenance(
        case_id=case_id or "unknown",
        source_arch=arch,
        source_scan_hash=source_scan_hash or "",
        parent_geometry_hash=parent_hash,
        geometry_hash=out_hash,
        operation_sequence=seq,
        operation_parameters=params,
        presentation_derived_classification=GEOMETRY_CLASS,
        method=METHOD,
        method_version=METHOD_VERSION,
        library=LIBRARY,
        library_version=lib_ver,
        timestamp_unix=time.time(),
        deterministic=True,
        for_segmentation_input=bool(for_segmentation_input),
    )
    metrics = {
        "source_vertices": int(len(src_v)),
        "source_faces": int(len(src_f)),
        "prepared_vertices": int(len(out_v)),
        "prepared_faces": int(len(out_f)),
        "watertight": bool(watertight),
        "filled": bool(filled),
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
        "holes_before_count": len(hole_sizes),
        "holes_before_sizes": hole_sizes[:8],
        "long_edge_faces_culled": int(long_dropped),
        "z_min": float(out_v[:, 2].min()) if len(out_v) else None,
        "z_max": float(out_v[:, 2].max()) if len(out_v) else None,
    }
    if not filled:
        warnings.append("hole_fill_incomplete")
    if not watertight:
        warnings.append("not_watertight_after_prep")

    return PreparedArchResult(
        vertices=out_v,
        faces=out_f,
        provenance=provenance,
        metrics=metrics,
        warnings=warnings,
    )
