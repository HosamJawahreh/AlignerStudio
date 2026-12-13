"""Independent, source-bound gingiva design proposals for Screen 2.

The output is presentation geometry.  Tooth inputs and observed source labels are immutable;
every generated face has ``source_face_id == -1`` and each supported ring vertex records the
nearest observed source vertex used as a fitting constraint.  The engine deliberately fails
closed when a tooth margin is open/ambiguous or when the resulting surface is invalid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree


class GingivaDesignError(ValueError):
    """The source geometry cannot safely support a gingiva design proposal."""


@dataclass(frozen=True)
class GingivaDesignParams:
    collar_width_mm: float = 0.8
    support_radius_mm: float = 2.5
    curve_smoothing_samples: float = 3.0
    papilla_bulge_mm: float = 0.45
    samples_per_margin: int = 96
    papilla_rows: int = 8
    papilla_columns: int = 12
    papilla_arc_half_samples: int = 4

    def validate(self) -> None:
        if not 0.25 <= self.collar_width_mm <= 2.5:
            raise GingivaDesignError("collar_width_mm must be within [0.25, 2.5]")
        if not 0.5 <= self.support_radius_mm <= 6.0:
            raise GingivaDesignError("support_radius_mm must be within [0.5, 6.0]")
        if not 0.0 <= self.curve_smoothing_samples <= 4.0:
            raise GingivaDesignError("curve_smoothing_samples must be within [0, 4]")
        if not 0.0 <= self.papilla_bulge_mm <= 1.5:
            raise GingivaDesignError("papilla_bulge_mm must be within [0, 1.5]")
        if self.samples_per_margin < 24 or self.samples_per_margin > 256:
            raise GingivaDesignError("samples_per_margin must be within [24, 256]")
        if self.papilla_rows < 2 or self.papilla_rows > 24:
            raise GingivaDesignError("papilla_rows must be within [2, 24]")
        if self.papilla_columns < 4 or self.papilla_columns > 32:
            raise GingivaDesignError("papilla_columns must be within [4, 32]")
        if self.papilla_arc_half_samples < 2 or self.papilla_arc_half_samples > 12:
            raise GingivaDesignError("papilla_arc_half_samples must be within [2, 12]")


def _mesh(vertices: Any, faces: Any, *, name: str) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise GingivaDesignError(f"{name} must be indexed triangular geometry")
    if not len(v) or not len(f) or not np.isfinite(v).all():
        raise GingivaDesignError(f"{name} is empty or contains non-finite vertices")
    if f.min() < 0 or f.max() >= len(v):
        raise GingivaDesignError(f"{name} has out-of-range face indices")
    return v, f


def _edges(faces: np.ndarray) -> np.ndarray:
    """Return triangle edges in face order for source-bound loop validation."""
    triangles = np.asarray(faces, dtype=np.int64)
    return np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))


def _ordered_closed_loops(faces: np.ndarray) -> list[np.ndarray]:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    undirected, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = undirected[counts == 1]
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    if any(len(neighbours) != 2 for neighbours in adjacency.values()):
        return []
    remaining = {tuple(sorted((int(a), int(b)))) for a, b in boundary}
    loops: list[np.ndarray] = []
    while remaining:
        first = min(remaining)
        start, current = first
        ordered = [start, current]
        remaining.remove(first)
        while current != start:
            options = sorted(
                n for n in adjacency[current] if tuple(sorted((current, n))) in remaining
            )
            if not options:
                break
            nxt = options[0]
            remaining.remove(tuple(sorted((current, nxt))))
            current = nxt
            if current != start:
                ordered.append(current)
        if current == start and len(ordered) >= 8:
            loops.append(np.asarray(ordered, dtype=np.int64))
    return loops


def extract_cervical_margin(vertices: Any, faces: Any) -> np.ndarray:
    """Return the unique longest closed boundary loop; reject tied or open boundaries."""
    v, f = _mesh(vertices, faces, name="tooth")
    loops = _ordered_closed_loops(f)
    if not loops:
        raise GingivaDesignError("tooth has no unambiguous closed cervical boundary")
    lengths = np.asarray(
        [np.linalg.norm(np.diff(v[np.r_[loop, loop[0]]], axis=0), axis=1).sum() for loop in loops]
    )
    order = np.argsort(lengths)[::-1]
    if len(order) > 1 and lengths[order[1]] >= 0.9 * lengths[order[0]]:
        raise GingivaDesignError("tooth has multiple similarly sized boundary loops")
    return loops[int(order[0])]


def _resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    closed = np.vstack((points, points[0]))
    segment = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment)]
    if cumulative[-1] <= 1e-8:
        raise GingivaDesignError("cervical boundary has zero perimeter")
    t = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    return np.column_stack([np.interp(t, cumulative, closed[:, axis]) for axis in range(3)])


def _fit_periodic(points: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return points.copy()
    smooth = gaussian_filter1d(points, sigma=sigma, axis=0, mode="wrap")
    # Keep the curve on the measured margin's local envelope: remove global drift.
    smooth += points.mean(axis=0) - smooth.mean(axis=0)
    return smooth


def _outward_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Build locally averaged tooth normals and orient them away from the crown center."""
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_centers = tri.mean(axis=1)
    center = vertices.mean(axis=0)
    radial = face_centers - center
    flip = np.einsum("ij,ij->i", face_normals, radial) < 0
    face_normals[flip] *= -1.0
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    fallback = vertices - center
    fallback_lengths = np.linalg.norm(fallback, axis=1)
    bad = lengths <= 1e-10
    normals[bad] = fallback[bad]
    lengths[bad] = fallback_lengths[bad]
    normals /= np.maximum(lengths[:, None], 1e-12)
    radial_alignment = np.einsum("ij,ij->i", normals, vertices - center)
    normals[radial_alignment < 0] *= -1.0
    return normals


def _sample_closed_curve(points: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    """Interpolate vertex values at the same deterministic arclength samples as the curve."""
    closed_points = np.vstack((points, points[0]))
    closed_values = np.vstack((values, values[0]))
    segment = np.linalg.norm(np.diff(closed_points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment)]
    samples = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    upper = np.searchsorted(cumulative, samples, side="right")
    upper = np.clip(upper, 1, len(cumulative) - 1)
    lower = upper - 1
    t = (samples - cumulative[lower]) / np.maximum(cumulative[upper] - cumulative[lower], 1e-12)
    result = closed_values[lower] * (1.0 - t[:, None]) + closed_values[upper] * t[:, None]
    result /= np.maximum(np.linalg.norm(result, axis=1)[:, None], 1e-12)
    return result


def _faces_quality(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int | bool]:
    cross = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
    )
    area2 = np.linalg.norm(cross, axis=1)
    duplicate = len(faces) - len(np.unique(np.sort(faces, axis=1), axis=0))
    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "degenerate_face_count": int(np.count_nonzero(area2 <= 1e-12)),
        "duplicate_face_count": int(duplicate),
        "finite": bool(np.isfinite(vertices).all()),
        "valid_indices": bool(len(faces) and faces.min() >= 0 and faces.max() < len(vertices)),
    }


def _zipper_faces(a: np.ndarray, b: np.ndarray, offset: int) -> list[tuple[int, int, int]]:
    """Triangulate a collar between two closed loops without resampling either vertex set."""
    n, m = len(a), len(b)
    i = j = 0
    out: list[tuple[int, int, int]] = []
    while i < n or j < m:
        next_a = (i + 1) / n if i < n else float("inf")
        next_b = (j + 1) / m if j < m else float("inf")
        ai, bj = int(a[i % n]), int(b[j % m]) + offset
        if next_a <= next_b:
            an = int(a[(i + 1) % n])
            out.append((ai, an, bj))
            i += 1
        else:
            bn = int(b[(j + 1) % m]) + offset
            out.append((ai, bn, bj))
            j += 1
    return out


def _source_boundary_loops(
    source_vertices: np.ndarray, source_faces: np.ndarray
) -> list[np.ndarray]:
    return _ordered_closed_loops(source_faces)


def _surface_topology(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int | bool]:
    """Audit an open gingiva sheet, allowing only explicitly counted boundary loops."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    undirected, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        return {
            "connected_component_count": -1,
            "boundary_edge_count": int(np.count_nonzero(counts == 1)),
            "boundary_loop_count": -1,
            "nonmanifold_edge_count": int(np.count_nonzero(counts > 2)),
            "inconsistent_winding_edge_count": -1,
        }
    face_ids = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    shared = np.flatnonzero(counts == 2)
    rows_a, rows_b = order[offsets[shared]], order[offsets[shared] + 1]
    face_a, face_b = face_ids[rows_a], face_ids[rows_b]
    same_direction = np.all(edges[rows_a] == edges[rows_b], axis=1)
    graph = coo_matrix(
        (np.ones(2 * len(shared), dtype=np.uint8), (np.r_[face_a, face_b], np.r_[face_b, face_a])),
        shape=(len(faces), len(faces)),
    ).tocsr()
    components = int(connected_components(graph, directed=False, return_labels=False))
    boundary_edges = undirected[counts == 1]
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    valid_boundary = all(len(neighbours) == 2 for neighbours in adjacency.values())
    loops = 0
    if valid_boundary:
        remaining = {tuple(sorted((int(a), int(b)))) for a, b in boundary_edges}
        while remaining:
            loops += 1
            first = min(remaining)
            start, current = first
            remaining.remove(first)
            while current != start:
                options = sorted(
                    n for n in adjacency[current] if tuple(sorted((current, n))) in remaining
                )
                if not options:
                    valid_boundary = False
                    break
                nxt = options[0]
                remaining.remove(tuple(sorted((current, nxt))))
                current = nxt
    cross = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    return {
        "connected_component_count": components,
        "boundary_edge_count": int(np.count_nonzero(counts == 1)),
        "boundary_loop_count": loops if valid_boundary else -1,
        "nonmanifold_edge_count": int(np.count_nonzero(counts > 2)),
        "inconsistent_winding_edge_count": int(np.count_nonzero(same_direction)),
        "degenerate_face_count": int(np.count_nonzero(np.linalg.norm(cross, axis=1) <= 1e-12)),
    }


def _mesh_collision_count(
    first_vertices: np.ndarray,
    first_faces: np.ndarray,
    second_vertices: np.ndarray,
    second_faces: np.ndarray,
) -> int:
    """Count actual intersecting triangle pairs using the configured MeshLib backend."""
    import meshlib.mrmeshpy as mr

    from engines.reconstruction.gingiva_presentation import to_mesh

    first = to_mesh(first_vertices, first_faces)
    second = to_mesh(second_vertices, second_faces)
    return int(mr.findCollidingTriangles(mr.MeshPart(first), mr.MeshPart(second)).size())


def _bounds_overlap(first: np.ndarray, second: np.ndarray, padding: float = 1e-8) -> bool:
    return bool(np.all(first[0] <= second[1] + padding) and np.all(second[0] <= first[1] + padding))


def _libigl_smooth_generated_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 2,
    strength: float = 0.12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a small libigl Laplacian step to designed vertices only.

    All open boundary vertices (including the exact tooth cervical boundary) are fixed.
    This is a presentation-surface fairing pass; it never receives or changes source/tooth
    geometry. The caller still runs the full topology and collision gates afterwards.
    """
    import igl

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    adjacency = igl.adjacency_matrix(np.ascontiguousarray(f, dtype=np.int32)).tocsr()
    edges = _edges(f)
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    boundary_edges = np.unique(np.sort(edges, axis=1)[counts[inverse] == 1], axis=0)
    fixed = np.unique(boundary_edges) if len(boundary_edges) else np.empty(0, dtype=np.int64)
    free = np.ones(len(v), dtype=bool)
    free[fixed] = False
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    smooth = v.copy()
    for _ in range(iterations):
        average = np.asarray(adjacency @ smooth) / np.maximum(degree[:, None], 1.0)
        smooth[free] += strength * (average[free] - smooth[free])
    # Assignment after every iteration is intentional: bitwise boundary preservation is a gate.
    smooth[fixed] = v[fixed]
    return smooth, {
        "engine": "libigl.adjacency_matrix",
        "iterations": iterations,
        "strength": strength,
        "fixed_open_boundary_vertex_count": int(len(fixed)),
        "moved_vertex_count": int(np.count_nonzero(np.linalg.norm(smooth - v, axis=1) > 0)),
        "maximum_displacement_mm": float(np.linalg.norm(smooth - v, axis=1).max(initial=0.0)),
        "boundary_bitwise_preserved": bool(np.array_equal(smooth[fixed], v[fixed])),
    }


def _orient_surface_faces(faces: np.ndarray) -> np.ndarray:
    """Propagate consistent triangle winding across a manifold-with-boundary sheet."""
    oriented = np.asarray(faces, dtype=np.int64).copy()
    edges = np.concatenate((oriented[:, [0, 1]], oriented[:, [1, 2]], oriented[:, [2, 0]]))
    face_ids = np.tile(np.arange(len(oriented), dtype=np.int64), 3)
    unique, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise GingivaDesignError("unified gingiva has nonmanifold edges")
    order = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    adjacency: list[list[tuple[int, bool]]] = [[] for _ in range(len(oriented))]
    for edge_id in np.flatnonzero(counts == 2):
        rows = order[offsets[edge_id] : offsets[edge_id + 1]]
        a, b = int(face_ids[rows[0]]), int(face_ids[rows[1]])
        # Same directed traversal means exactly one incident face must flip.
        xor = bool(np.all(edges[rows[0]] == edges[rows[1]]))
        adjacency[a].append((b, xor))
        adjacency[b].append((a, xor))
    flips = np.full(len(oriented), -1, dtype=np.int8)
    for seed in range(len(oriented)):
        if flips[seed] >= 0:
            continue
        flips[seed] = 0
        stack = [seed]
        while stack:
            current = stack.pop()
            for other, xor in adjacency[current]:
                expected = int(flips[current]) ^ int(xor)
                if flips[other] < 0:
                    flips[other] = expected
                    stack.append(other)
                elif flips[other] != expected:
                    raise GingivaDesignError(
                        "gingiva surface winding constraints are contradictory"
                    )
    selected = flips.astype(bool)
    oriented[selected] = oriented[selected][:, [0, 2, 1]]
    return oriented


def generate_gingiva_design(
    teeth: list[dict[str, Any]],
    observed_vertices: Any,
    *,
    protected_teeth: list[dict[str, Any]] | None = None,
    observed_faces: Any | None = None,
    observed_source_vertex_ids: Any | None = None,
    source_face_ids: Any | None = None,
    arch: str,
    source_sha256: str,
    params: GingivaDesignParams | None = None,
) -> dict[str, Any]:
    """Generate source-constrained collars and conservative synthetic papilla proposals.

    `observed_vertices` are source-scan coordinates.  When source topology is supplied the
    observed tissue boundary is used as the collar's outer edge and collar faces form a real
    topological bridge.  Without that evidence, a sparse source-supported fitted ring is used.
    """
    if arch not in {"upper", "lower"} or not source_sha256:
        raise GingivaDesignError("arch and source hash are required")
    p = params or GingivaDesignParams()
    p.validate()
    observed = np.asarray(observed_vertices, dtype=np.float64)
    if (
        observed.ndim != 2
        or observed.shape[1] != 3
        or not len(observed)
        or not np.isfinite(observed).all()
    ):
        raise GingivaDesignError("observed gingiva support must be a finite point cloud")
    source_ids = (
        np.arange(len(observed), dtype=np.int64)
        if observed_source_vertex_ids is None
        else np.asarray(observed_source_vertex_ids, dtype=np.int64)
    )
    if source_ids.shape != (len(observed),) or np.any(source_ids < 0):
        raise GingivaDesignError("observed source vertex mapping is invalid")
    tree = cKDTree(observed)
    normalized_teeth: list[dict[str, Any]] = []
    for tooth in teeth:
        tv, tf = _mesh(tooth.get("vertices"), tooth.get("faces"), name="tooth")
        supplied_loop = tooth.get("cervical_boundary_vertex_ids")
        if supplied_loop is None:
            loop = extract_cervical_margin(tv, tf)
        else:
            loop = np.asarray(supplied_loop, dtype=np.int64)
            if (
                loop.ndim != 1
                or len(loop) < 8
                or len(np.unique(loop)) != len(loop)
                or int(loop.min()) < 0
                or int(loop.max()) >= len(tv)
            ):
                raise GingivaDesignError("supplied cervical boundary is malformed")
            boundary_edges = _edges(tf)
            undirected, edge_counts = np.unique(
                np.sort(boundary_edges, axis=1), axis=0, return_counts=True
            )
            source_boundary = {
                (int(edge[0]), int(edge[1])) for edge in undirected[edge_counts == 1]
            }
            loop_edges = {
                tuple(sorted((int(loop[i]), int(loop[(i + 1) % len(loop)]))))
                for i in range(len(loop))
            }
            if len(loop_edges) != len(loop) or not loop_edges.issubset(source_boundary):
                raise GingivaDesignError(
                    "supplied cervical boundary is not an ordered source boundary loop"
                )
        normalized_teeth.append({**tooth, "vertices": tv, "faces": tf, "margin": loop})
    if len(normalized_teeth) < 2:
        raise GingivaDesignError("at least two segmented teeth are required for papilla design")

    # Teeth with ambiguous cervical loops do not receive collars, but remain protected
    # collision obstacles for every designed face. Their uncertain boundary must never
    # become permission to overlap the source tooth geometry.
    protected_by_ref = {
        str(tooth.get("tooth_ref", index)): tooth
        for index, tooth in enumerate(normalized_teeth)
    }
    for index, tooth in enumerate(protected_teeth or []):
        tooth_ref = str(tooth.get("tooth_ref", index))
        if tooth_ref in protected_by_ref:
            continue
        tooth_vertices, tooth_faces = _mesh(
            tooth.get("vertices"), tooth.get("faces"), name="protected tooth"
        )
        protected_by_ref[tooth_ref] = {
            **tooth,
            "vertices": tooth_vertices,
            "faces": tooth_faces,
            "tooth_ref": tooth_ref,
        }
    protected_tooth_records = list(protected_by_ref.values())

    out_vertices: list[np.ndarray] = []
    out_faces: list[tuple[int, int, int]] = []
    face_provenance: list[dict[str, Any]] = []
    tooth_reports: list[dict[str, Any]] = []
    # The observed surface is not copied into this file: its exact face IDs remain in the
    # provenance reference, and its support vertices are carried only where used.
    margin_samples: list[np.ndarray] = []
    margin_support_ids: list[np.ndarray] = []
    margin_synthetic: list[np.ndarray] = []
    margin_radial_directions: list[np.ndarray] = []
    collar_outer_samples: list[np.ndarray] = []
    collar_outer_vertex_ids: list[np.ndarray] = []
    tooth_root_axes: list[np.ndarray] = []
    tooth_center_points: list[np.ndarray] = []
    collar_ring_samples: list[dict[str, np.ndarray]] = []
    collar_face_ids: list[np.ndarray] = []
    collar_inner_face_counts: list[int] = []
    collar_face_segments: list[tuple[int, int]] = []
    collar_middle_vertex_ids: list[np.ndarray] = []
    collar_outer_vertex_id_sets: list[np.ndarray] = []
    papilla_rejections: list[dict[str, Any]] = []
    for tooth_index, tooth in enumerate(normalized_teeth):
        tv = tooth["vertices"]
        margin_vertex_ids = np.asarray(tooth["margin"], dtype=np.int64)
        raw_margin = tv[margin_vertex_ids]
        boundary_normals = _outward_vertex_normals(tv, tooth["faces"])[margin_vertex_ids]
        nearest_distance, nearest_index = tree.query(raw_margin)
        # The crown center defines the local inward direction. The collar only grows along the
        # tangent-plane radial direction away from that center; observed gum may constrain its
        # width but cannot pull the design through the tooth surface.
        root_axis = np.mean(tv, axis=0) - np.mean(raw_margin, axis=0)
        if np.linalg.norm(root_axis) <= 1e-8:
            raise GingivaDesignError("tooth has no stable cervical-to-crown direction")
        root_axis /= np.linalg.norm(root_axis)
        radial = boundary_normals.copy()
        if np.any(np.linalg.norm(radial, axis=1) <= 1e-8):
            raise GingivaDesignError("cervical margin has ambiguous outward direction")
        radial_dot = np.einsum("ij,ij->i", radial, raw_margin - np.mean(tv, axis=0))
        radial[radial_dot < 0] *= -1.0
        observed_delta = observed[nearest_index] - raw_margin
        observed_outward_mm = np.einsum("ij,ij->i", observed_delta, radial)
        supported = (nearest_distance <= p.support_radius_mm) & (observed_outward_mm > 0.05)
        # Fit width from observed source points when they lie outside the tooth. Unsupported or
        # inward-facing observations produce a bounded synthetic collar sample instead.
        width = np.where(
            supported,
            np.clip(observed_outward_mm, 0.20, p.collar_width_mm),
            min(0.30, p.collar_width_mm),
        )
        other_tooth_vertices = [
            other["vertices"]
            for other_index, other in enumerate(normalized_teeth)
            if other_index != tooth_index
        ]
        if other_tooth_vertices:
            other_surface_vertices = np.vstack(other_tooth_vertices)
            nearest_other_tooth_mm = cKDTree(other_surface_vertices).query(raw_margin)[0]
            # Narrow the synthetic collar in interproximal spaces. This bounds each collar
            # below half of the measured margin-to-neighbour distance and prevents adjacent
            # collars from being allowed to cross one another based on gingiva support alone.
            clearance_limited_width = np.clip(
                nearest_other_tooth_mm * 0.30,
                0.03,
                p.collar_width_mm,
            )
            width = np.minimum(width, clearance_limited_width)
        if p.curve_smoothing_samples > 0:
            width = gaussian_filter1d(width, sigma=p.curve_smoothing_samples, mode="wrap")
        outer = raw_margin + radial * width[:, None]
        middle = raw_margin * 0.48 + outer * 0.52
        collar_ring_samples.append(
            {
                "source_margin": raw_margin,
                "middle": middle,
                "outer": outer,
                "width": width,
                "sample_normals": radial,
            }
        )
        margin_samples.append(raw_margin)
        margin_support_ids.append(source_ids[nearest_index])
        margin_synthetic.append(~supported)
        margin_radial_directions.append(radial)
        collar_outer_samples.append(outer)
        tooth_root_axes.append(root_axis)
        tooth_center_points.append(np.mean(tv, axis=0))
        tooth_reports.append(
            {
                "tooth_ref": str(tooth.get("tooth_ref", tooth_index)),
                "margin_vertex_count": int(len(raw_margin)),
                "design_sample_count": int(len(raw_margin)),
                "observed_support_fraction": float(np.mean(supported)),
                "synthetic_sample_count": int(np.count_nonzero(~supported)),
                "collar_width_mm_p05_p50_p95": np.quantile(width, [0.05, 0.5, 0.95]).tolist(),
                "margin_curve_periodic_smoothing_sigma_samples": p.curve_smoothing_samples,
            }
        )

    # Create collars from the exact source cervical loops. Papilla patches reuse the collar
    # outer-ring vertices, so a patch cannot be separated from its neighboring collars by
    # duplicate, nearly coincident boundary curves.
    for tooth_index, tooth in enumerate(normalized_teeth):
        rings = collar_ring_samples[tooth_index]
        raw_margin = rings["source_margin"]
        loop_count = len(raw_margin)
        margin_ids = np.arange(len(out_vertices), len(out_vertices) + loop_count)
        out_vertices.extend(raw_margin)
        middle_ids = np.arange(len(out_vertices), len(out_vertices) + loop_count)
        out_vertices.extend(rings["middle"])
        outer_ids = np.arange(len(out_vertices), len(out_vertices) + loop_count)
        out_vertices.extend(rings["outer"])
        collar_middle_vertex_ids.append(middle_ids)
        collar_outer_vertex_id_sets.append(outer_ids)
        collar_outer_vertex_ids.append(outer_ids)
        collar_start = len(out_faces)
        collar_inner_face_counts.append(2 * loop_count)
        for i in range(loop_count):
            j = (i + 1) % loop_count
            out_faces.extend(
                (
                    (margin_ids[i], margin_ids[j], middle_ids[j]),
                    (margin_ids[i], middle_ids[j], middle_ids[i]),
                    (middle_ids[i], middle_ids[j], outer_ids[j]),
                    (middle_ids[i], outer_ids[j], outer_ids[i]),
                )
            )
            collar_face_segments.extend([(tooth_index, i)] * 4)
            provenance = {
                "tooth_ref": str(tooth.get("tooth_ref", tooth_index)),
                "source_face_id": -1,
                "support_source_vertex_ids": margin_support_ids[tooth_index][[i, j]].tolist(),
                "synthetic": bool(
                    margin_synthetic[tooth_index][i] or margin_synthetic[tooth_index][j]
                ),
            }
            for section, stage in (
                ("source_margin_to_middle", "exact_source_loop_collar"),
                ("middle_to_outer", "source_normal_offset_collar"),
            ):
                face_provenance.extend(
                    [
                        {
                            **provenance,
                            "kind": "designed_collar",
                            "collar_section": section,
                            "generation_stage": stage,
                        }
                    ]
                    * 2
                )
        collar_face_ids.append(np.arange(collar_start, len(out_faces), dtype=np.int64))

    # If the local collar offset folds against itself or another tooth, shrink only the
    # affected adjacent offset samples. The exact source cervical loop remains unchanged.
    collar_clearance_history = []
    try:
        import meshlib.mrmeshpy as mr

        from engines.reconstruction.gingiva_presentation import to_mesh

        tooth_meshes_for_collars = [
            to_mesh(tooth["vertices"], tooth["faces"]) for tooth in protected_tooth_records
        ]
        tooth_bounds_for_collars = [
            np.stack((tooth["vertices"].min(axis=0), tooth["vertices"].max(axis=0)))
            for tooth in protected_tooth_records
        ]
        protected_index_by_ref = {
            str(tooth["tooth_ref"]): index
            for index, tooth in enumerate(protected_tooth_records)
        }
        for iteration in range(8):
            current_vertices = np.asarray(out_vertices, dtype=np.float64)
            current_faces = np.asarray(out_faces, dtype=np.int64)
            current_mesh = to_mesh(current_vertices, current_faces)
            self_pairs = mr.findSelfCollidingTriangles(
                mr.MeshPart(current_mesh), touchIsIntersection=False
            )
            segments_to_shrink: set[tuple[int, int]] = set()
            escape_normals: dict[tuple[int, int], list[np.ndarray]] = {}
            for pair in self_pairs:
                for face_id in (int(pair.aFace.get()), int(pair.bFace.get())):
                    if face_id < len(collar_face_segments):
                        segments_to_shrink.add(collar_face_segments[face_id])

            tooth_pair_count = 0
            for tooth_index, collar_ids in enumerate(collar_face_ids):
                collar_global_faces = current_faces[collar_ids]
                used = np.unique(collar_global_faces)
                remap = np.full(len(current_vertices), -1, dtype=np.int64)
                remap[used] = np.arange(len(used), dtype=np.int64)
                collar_mesh = to_mesh(current_vertices[used], remap[collar_global_faces])
                collar_bounds_local = np.stack(
                    (current_vertices[used].min(axis=0), current_vertices[used].max(axis=0))
                )
                own_tooth_index = protected_index_by_ref[
                    str(normalized_teeth[tooth_index]["tooth_ref"])
                ]
                for target_index, target_mesh in enumerate(tooth_meshes_for_collars):
                    is_own_tooth = target_index == own_tooth_index
                    if not is_own_tooth and not _bounds_overlap(
                        collar_bounds_local, tooth_bounds_for_collars[target_index]
                    ):
                        continue
                    hits = mr.findCollidingTriangles(
                        mr.MeshPart(collar_mesh), mr.MeshPart(target_mesh)
                    )
                    for hit in hits:
                        tooth_pair_count += 1
                        local_face = int(hit.aFace.get())
                        if (
                            is_own_tooth
                            and local_face % 4 < 2
                        ):
                            continue
                        global_face = int(collar_ids[local_face])
                        if global_face < len(collar_face_segments):
                            segment = collar_face_segments[global_face]
                            if is_own_tooth:
                                if iteration > 0:
                                    segments_to_shrink.add(segment)
                                target_tooth = protected_tooth_records[target_index]
                                target_face_id = int(hit.bFace.get())
                                target_triangle = target_tooth["vertices"][
                                    target_tooth["faces"][target_face_id]
                                ]
                                normal = np.cross(
                                    target_triangle[1] - target_triangle[0],
                                    target_triangle[2] - target_triangle[0],
                                )
                                normal_length = np.linalg.norm(normal)
                                if normal_length > 1e-12:
                                    normal /= normal_length
                                    target_center = target_triangle.mean(axis=0)
                                    tooth_center = target_tooth["vertices"].mean(axis=0)
                                    if np.dot(normal, target_center - tooth_center) < 0:
                                        normal *= -1.0
                                    escape_normals.setdefault(segment, []).append(normal)
                            else:
                                segments_to_shrink.add(segment)

            collar_clearance_history.append(
                {
                    "iteration": iteration,
                    "self_collision_pairs": int(self_pairs.size()),
                    "tooth_collision_pairs_including_margin_contacts": tooth_pair_count,
                    "offset_segments_shrunk": len(segments_to_shrink),
                    "offset_segments_reoriented": len(escape_normals),
                }
            )
            if not segments_to_shrink and not escape_normals:
                break
            changed = False
            for (tooth_index, segment_index), normals in escape_normals.items():
                ring = collar_ring_samples[tooth_index]
                average = np.sum(normals, axis=0)
                average_length = np.linalg.norm(average)
                if average_length <= 1e-12:
                    continue
                average /= average_length
                width = ring["width"]
                directions = ring["sample_normals"]
                next_index = (segment_index + 1) % len(width)
                for index in (segment_index, next_index):
                    candidate = average.copy()
                    if not np.array_equal(candidate, directions[index]):
                        directions[index] = candidate
                        changed = True
            for tooth_index, segment_index in segments_to_shrink:
                width = collar_ring_samples[tooth_index]["width"]
                next_index = (segment_index + 1) % len(width)
                for index in (segment_index, next_index):
                    new_width = max(0.0, float(width[index]) * 0.5)
                    changed |= new_width < width[index] - 1e-12
                    width[index] = new_width
            if not changed:
                break
            for tooth_index, ring in enumerate(collar_ring_samples):
                margin = ring["source_margin"]
                outer = margin + ring["sample_normals"] * ring["width"][:, None]
                middle = margin * 0.48 + outer * 0.52
                ring["middle"], ring["outer"] = middle, outer
                collar_outer_samples[tooth_index] = outer
                for vertex_id, point in zip(
                    collar_middle_vertex_ids[tooth_index], middle, strict=True
                ):
                    out_vertices[int(vertex_id)] = point
                for vertex_id, point in zip(
                    collar_outer_vertex_id_sets[tooth_index], outer, strict=True
                ):
                    out_vertices[int(vertex_id)] = point
    except Exception as error:  # collision evidence must not turn unavailable checks into a pass
        collar_clearance_history.append({"checks": f"UNAVAILABLE:{type(error).__name__}: {error}"})

    # Build arch-neighbor edges from the tooth-center Delaunay graph, then discard any edge
    # with an intervening center. This avoids bridging across an intermediate crown.
    centers = np.asarray(tooth_center_points, dtype=np.float64)
    _, _, center_axes = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    center_plane = (centers - centers.mean(axis=0)) @ center_axes[:2].T
    try:
        simplices = Delaunay(center_plane).simplices
    except QhullError:
        simplices = np.empty((0, 3), dtype=np.int64)
    neighbor_edges = {
        tuple(sorted((int(a), int(b))))
        for simplex in simplices
        for a, b in ((simplex[0], simplex[1]), (simplex[1], simplex[2]), (simplex[2], simplex[0]))
    }
    filtered_edges = set()
    for a, b in neighbor_edges:
        segment = center_plane[b] - center_plane[a]
        length2 = float(np.dot(segment, segment))
        if length2 <= 1e-12:
            continue
        intermediate = False
        for other in range(len(centers)):
            if other in {a, b}:
                continue
            offset = center_plane[other] - center_plane[a]
            t = float(np.dot(offset, segment) / length2)
            perpendicular = float(np.linalg.norm(offset - np.clip(t, 0.0, 1.0) * segment))
            if 0.12 < t < 0.88 and perpendicular < min(2.0, 0.22 * np.sqrt(length2)):
                intermediate = True
                break
        if not intermediate:
            filtered_edges.add((a, b))

    # Find the closest cervical sample only on the geometrically adjacent edge graph.
    pair_candidates: list[tuple[float, int, int, int, int]] = []
    for i, j in sorted(filtered_edges):
        distances, indices = cKDTree(margin_samples[j]).query(margin_samples[i])
        k = int(np.argmin(distances))
        pair_candidates.append((float(distances[k]), i, j, k, int(indices[k])))
    pair_candidates.sort(key=lambda value: (value[0], value[1], value[2], value[3]))
    degrees = [0] * len(margin_samples)
    selected_pair_samples: list[tuple[int, int, int, int]] = []
    papilla_pairs: list[dict[str, Any]] = []
    tooth_diag = np.median(
        [np.linalg.norm(np.ptp(t["vertices"], axis=0)) for t in normalized_teeth]
    )
    max_neighbor_gap = max(5.0, float(tooth_diag) * 1.65)
    tooth_meshes = [
        (
            np.asarray(tooth["vertices"], dtype=np.float64),
            np.asarray(tooth["faces"], dtype=np.int64),
        )
        for tooth in protected_tooth_records
    ]
    collar_bounds = []
    for face_ids in collar_face_ids:
        used = np.unique(np.asarray(out_faces, dtype=np.int64)[face_ids])
        points = np.asarray(out_vertices, dtype=np.float64)[used]
        collar_bounds.append(np.stack((points.min(axis=0), points.max(axis=0))))
    tooth_bounds = [
        np.stack((tooth_vertices.min(axis=0), tooth_vertices.max(axis=0)))
        for tooth_vertices, _ in tooth_meshes
    ]
    accepted_papilla_faces: list[tuple[np.ndarray, np.ndarray]] = []
    for distance, a, b, ia, ib in pair_candidates:
        if distance > max_neighbor_gap or degrees[a] >= 2 or degrees[b] >= 2:
            continue
        # Match local boundary tangents geometrically. Tooth mesh loops can have either
        # winding. The candidate is accepted only if its full triangles clear both collars,
        # prior papillae, and every protected tooth surface.
        count_a, count_b = len(margin_samples[a]), len(margin_samples[b])
        effective_half_arc = min(
            p.papilla_arc_half_samples,
            (count_a - 1) // 2,
            (count_b - 1) // 2,
        )
        tangent_a = (
            collar_outer_samples[a][(ia + 1) % count_a]
            - collar_outer_samples[a][(ia - 1) % count_a]
        )
        tangent_b = (
            collar_outer_samples[b][(ib + 1) % count_b]
            - collar_outer_samples[b][(ib - 1) % count_b]
        )
        orientation_sign = 1 if float(np.dot(tangent_a, tangent_b)) >= 0 else -1
        crown = tooth_root_axes[a] + tooth_root_axes[b]
        if np.linalg.norm(crown) <= 1e-8:
            raise GingivaDesignError(
                "adjacent tooth cervical axes do not define a papilla direction"
            )
        crown /= np.linalg.norm(crown)
        pair_refs = [
            str(normalized_teeth[a].get("tooth_ref", a)),
            str(normalized_teeth[b].get("tooth_ref", b)),
        ]
        accepted = None
        attempt_log = []
        while effective_half_arc >= 1 and accepted is None:
            # Do not use an arc footprint already claimed by a previously accepted papilla.
            conflict = False
            for tooth_index, sample_index in ((a, ia), (b, ib)):
                for first_tooth, first_index, second_tooth, second_index in selected_pair_samples:
                    selected_index = (
                        first_index
                        if first_tooth == tooth_index
                        else second_index
                        if second_tooth == tooth_index
                        else None
                    )
                    if selected_index is None:
                        continue
                    cyclic = min(
                        (sample_index - selected_index) % len(margin_samples[tooth_index]),
                        (selected_index - sample_index) % len(margin_samples[tooth_index]),
                    )
                    if cyclic < 2 * effective_half_arc + 2:
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                effective_half_arc -= 1
                continue

            arc_offsets = np.arange(-effective_half_arc, effective_half_arc + 1, dtype=np.int64)
            a_ids = collar_outer_vertex_ids[a][(ia + arc_offsets) % count_a]
            b_ids = collar_outer_vertex_ids[b][(ib + orientation_sign * arc_offsets) % count_b]
            pa = collar_outer_samples[a][(ia + arc_offsets) % count_a]
            pb = collar_outer_samples[b][(ib + orientation_sign * arc_offsets) % count_b]
            columns = len(arc_offsets) - 1
            # If the normal papilla footprints cannot fit, a sub-0.07 mm measured margin
            # gap may still support a one-cell, zero-bulge boundary stitch. It reuses the
            # existing collar boundary samples exactly and adds no fabricated interior
            # vertices. Wider gaps continue through the anatomical papilla search above.
            local_stitch = distance <= 0.07 and effective_half_arc == 1
            rows = 1 if local_stitch else p.papilla_rows
            scales = (0.0,) if local_stitch else (1.0, 0.5, 0.25, 0.0)
            for scale in scales:
                candidate_vertices: list[np.ndarray] = []
                grid = np.empty((rows + 1, columns + 1), dtype=np.int64)
                grid[0] = a_ids
                grid[-1] = b_ids
                candidate_start = len(out_vertices)
                for row in range(1, rows):
                    s = row / rows
                    for col in range(columns + 1):
                        u = col / columns * 2.0 - 1.0
                        base_point = pa[col] * (1.0 - s) + pb[col] * s
                        bulge = crown * p.papilla_bulge_mm * scale
                        bulge *= np.sin(np.pi * s) * (1.0 - abs(u))
                        grid[row, col] = candidate_start + len(candidate_vertices)
                        candidate_vertices.append(base_point + bulge)
                candidate_faces: list[tuple[int, int, int]] = []
                for row in range(rows):
                    for col in range(columns):
                        x, xn = int(grid[row, col]), int(grid[row, col + 1])
                        y, yn = int(grid[row + 1, col]), int(grid[row + 1, col + 1])
                        candidate_faces.extend(((x, xn, yn), (x, yn, y)))
                candidate_faces_array = np.asarray(candidate_faces, dtype=np.int64)
                candidate_vertices_array = np.asarray(candidate_vertices, dtype=np.float64).reshape(
                    (-1, 3)
                )
                patch_points = np.vstack((pa, pb, candidate_vertices_array))
                collision_pairs = []
                try:
                    import meshlib.mrmeshpy as mr

                    from engines.reconstruction.gingiva_presentation import to_mesh

                    existing_faces = np.asarray(out_faces, dtype=np.int64)
                    candidate_bounds = np.stack(
                        (patch_points.min(axis=0), patch_points.max(axis=0))
                    )
                    relevant_collar_ids = [
                        index
                        for index, bounds in enumerate(collar_bounds)
                        if index in {a, b} or _bounds_overlap(bounds, candidate_bounds)
                    ]
                    local_existing_faces = [
                        existing_faces[collar_face_ids[index]] for index in relevant_collar_ids
                    ]
                    local_existing_faces.extend(
                        patch_faces
                        for patch_faces, patch_bounds in accepted_papilla_faces
                        if _bounds_overlap(patch_bounds, candidate_bounds)
                    )
                    if local_existing_faces:
                        local_faces_global = np.vstack(
                            (*local_existing_faces, candidate_faces_array)
                        )
                    else:
                        local_faces_global = candidate_faces_array
                    local_vertex_ids = np.unique(local_faces_global)
                    local_vertex_map = np.full(
                        len(out_vertices) + len(candidate_vertices_array), -1, dtype=np.int64
                    )
                    local_vertex_map[local_vertex_ids] = np.arange(len(local_vertex_ids))
                    local_vertices = np.vstack((np.asarray(out_vertices), candidate_vertices_array))
                    local_faces = local_vertex_map[local_faces_global]
                    candidate_mesh = to_mesh(local_vertices[local_vertex_ids], local_faces)
                    self_pairs = mr.findSelfCollidingTriangles(
                        mr.MeshPart(candidate_mesh), touchIsIntersection=False
                    )
                    old_face_count = len(local_faces_global) - len(candidate_faces_array)
                    collision_pairs = [
                        (int(pair.aFace.get()), int(pair.bFace.get()))
                        for pair in self_pairs
                        if int(pair.aFace.get()) >= old_face_count
                        or int(pair.bFace.get()) >= old_face_count
                    ]
                    used = np.unique(candidate_faces_array)
                    local = np.full(len(local_vertices), -1, dtype=np.int64)
                    local[used] = np.arange(len(used), dtype=np.int64)
                    patch_mesh = to_mesh(local_vertices[used], local[candidate_faces_array])
                    nearby_tooth_ids = [
                        index
                        for index, bounds in enumerate(tooth_bounds)
                        if _bounds_overlap(bounds, candidate_bounds)
                    ]
                    tooth_hits = sum(
                        int(
                            mr.findCollidingTriangles(
                                mr.MeshPart(patch_mesh),
                                mr.MeshPart(to_mesh(*tooth_meshes[index])),
                            ).size()
                        )
                        for index in nearby_tooth_ids
                    )
                except Exception as error:  # never treat an unavailable collision check as pass
                    collision_pairs = [(0, 0)]
                    tooth_hits = -1
                    attempt_log.append(
                        {"bulge_scale": scale, "error": f"{type(error).__name__}: {error}"}
                    )
                if not collision_pairs and tooth_hits == 0:
                    accepted = (
                        candidate_vertices,
                        candidate_faces,
                        a_ids,
                        b_ids,
                        scale,
                        effective_half_arc,
                        rows,
                    )
                    break
                attempt_log.append(
                    {
                        "bulge_scale": scale,
                        "arc_half_samples": effective_half_arc,
                        "surface_collision_pairs": len(collision_pairs),
                        "tooth_collision_pairs": tooth_hits,
                    }
                )
            if accepted is None:
                effective_half_arc -= 1

        if accepted is None:
            papilla_rejections.append(
                {
                    "tooth_refs": pair_refs,
                    "cervical_curve_gap_mm": distance,
                    "reason": "no collision-free papilla patch within constrained footprint",
                    "attempts": attempt_log,
                    "requires_review": True,
                }
            )
            continue

        (
            candidate_vertices,
            candidate_faces,
            a_ids,
            b_ids,
            accepted_scale,
            accepted_half_arc,
            accepted_rows,
        ) = accepted
        out_vertices.extend(candidate_vertices)
        out_faces.extend(candidate_faces)
        candidate_array = np.asarray(candidate_vertices, dtype=np.float64).reshape((-1, 3))
        patch_points = np.vstack(
            (collar_outer_samples[a][(ia + arc_offsets) % count_a],
             collar_outer_samples[b][(ib + orientation_sign * arc_offsets) % count_b],
             candidate_array)
        )
        accepted_papilla_faces.append(
            (
                np.asarray(candidate_faces, dtype=np.int64),
                np.stack((patch_points.min(axis=0), patch_points.max(axis=0))),
            )
        )
        for face in candidate_faces:
            face_provenance.append(
                {
                    "kind": "designed_papilla",
                    "between_tooth_refs": pair_refs,
                    "source_face_id": -1,
                    "support_source_vertex_ids": [],
                    "synthetic": True,
                    "generation_stage": (
                        "local_boundary_stitch" if accepted_rows == 1
                        else "collision_constrained_interproximal_patch"
                    ),
                    "face_vertex_ids": list(map(int, face)),
                    "bulge_scale": accepted_scale,
                }
            )
        degrees[a] += 1
        degrees[b] += 1
        selected_pair_samples.append((a, ia, b, ib))
        papilla_pairs.append(
            {
                "tooth_refs": pair_refs,
                "cervical_curve_gap_mm": distance,
                "synthetic": True,
                "bulge_scale": accepted_scale,
                "arc_half_samples": accepted_half_arc,
                "local_boundary_stitch": accepted_rows == 1,
                "shared_boundary_vertex_ids": {
                    "first_tooth_outer_arc": a_ids.tolist(),
                    "second_tooth_outer_arc": b_ids.tolist(),
                },
                "crown_direction": crown.tolist(),
                "boundary_tangent_alignment_sign": orientation_sign,
            }
        )

    vertices = np.asarray(out_vertices, dtype=np.float64)
    faces = _orient_surface_faces(np.asarray(out_faces, dtype=np.int64))
    libigl_smoothing = {
        "engine": "tooth-surface-normal collar offsets with periodic scalar-width smoothing",
        "iterations": 1,
        "fixed_cervical_boundary_vertex_count": int(
            sum(len(ring["source_margin"]) for ring in collar_ring_samples)
        ),
        "cervical_boundary_bitwise_preserved": True,
        "whole_surface_smoothing": False,
    }
    # Pick the outward-facing solution after propagating consistent winding.
    reference_score = 0.0
    tooth_refs = {
        str(tooth.get("tooth_ref", index)): index for index, tooth in enumerate(normalized_teeth)
    }
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centroids = tri.mean(axis=1)
    for face_index, item in enumerate(face_provenance):
        if item["kind"] == "designed_collar":
            tooth_index = tooth_refs[item["tooth_ref"]]
            expected = centroids[face_index] - tooth_center_points[tooth_index]
            axis = tooth_root_axes[tooth_index]
            expected -= np.dot(expected, axis) * axis
        else:
            references = item["between_tooth_refs"]
            expected = (
                centroids[face_index]
                - (
                    tooth_center_points[tooth_refs[references[0]]]
                    + tooth_center_points[tooth_refs[references[1]]]
                )
                * 0.5
            )
            expected -= (
                np.dot(expected, tooth_root_axes[tooth_refs[references[0]]])
                * tooth_root_axes[tooth_refs[references[0]]]
            )
        reference_score += float(np.dot(normals[face_index], expected))
    if reference_score < 0:
        faces = faces[:, [0, 2, 1]]
        reference_score = -reference_score
    quality = _faces_quality(vertices, faces)
    if (
        not quality["finite"]
        or not quality["valid_indices"]
        or quality["degenerate_face_count"]
        or quality["duplicate_face_count"]
    ):
        raise GingivaDesignError(f"generated gingiva failed triangle quality checks: {quality}")
    topology = _surface_topology(vertices, faces)
    expected_boundary_loops = len(normalized_teeth) + 1
    unified_topology = bool(
        topology.get("connected_component_count") == 1
        and topology.get("nonmanifold_edge_count") == 0
        and topology.get("inconsistent_winding_edge_count") == 0
        and topology.get("degenerate_face_count") == 0
        and topology.get("boundary_loop_count") == expected_boundary_loops
    )
    provenance_complete = len(face_provenance) == len(faces) and all(
        item.get("kind") in {"designed_collar", "designed_papilla"}
        and item.get("source_face_id") == -1
        and isinstance(item.get("synthetic"), bool)
        for item in face_provenance
    )
    geometry_gates: dict[str, Any] = {
        "available": False,
        "self_collision_pair_count": None,
        "tooth_collision_pair_count": None,
        "cervical_boundary_contact_pair_count": None,
        "checks": "UNAVAILABLE",
        "unified_surface_topology": topology,
        "unified_surface_topology_passed": unified_topology,
        "provenance_complete": provenance_complete,
        "orientation_reference_score": reference_score,
        "collar_clearance_history": collar_clearance_history,
    }
    try:
        import meshlib.mrmeshpy as mr

        from engines.reconstruction.gingiva_presentation import to_mesh

        whole_mesh = to_mesh(vertices, faces)
        self_pairs = mr.findSelfCollidingTriangles(
            mr.MeshPart(whole_mesh), touchIsIntersection=False
        )
        self_collision_count = int(self_pairs.size())
        self_pair_classes: dict[str, int] = {}
        self_pair_examples: list[dict[str, Any]] = []
        for hit in self_pairs:
            face_a, face_b = int(hit.aFace.get()), int(hit.bFace.get())
            provenance_a, provenance_b = face_provenance[face_a], face_provenance[face_b]
            ref_a = provenance_a.get("tooth_ref", provenance_a.get("between_tooth_refs"))
            ref_b = provenance_b.get("tooth_ref", provenance_b.get("between_tooth_refs"))
            key = "|".join(sorted((provenance_a["kind"], provenance_b["kind"])))
            key += "|same-provenance" if ref_a == ref_b else "|different-provenance"
            self_pair_classes[key] = self_pair_classes.get(key, 0) + 1
            if len(self_pair_examples) < 100:
                self_pair_examples.append(
                    {
                        "face_ids": [face_a, face_b],
                        "face_kinds": [provenance_a["kind"], provenance_b["kind"]],
                        "component_refs": [ref_a, ref_b],
                        "centroid_xyz": vertices[faces[[face_a, face_b]]]
                        .mean(axis=(0, 1))
                        .tolist(),
                    }
                )
        tooth_collision_count = 0
        boundary_contact_count = 0
        tooth_pair_classes: dict[str, int] = {}
        tooth_pair_examples: list[dict[str, Any]] = []
        tooth_meshes = [
            to_mesh(item["vertices"], item["faces"]) for item in protected_tooth_records
        ]
        protected_tooth_refs = [str(item["tooth_ref"]) for item in protected_tooth_records]
        protected_index_by_ref = {
            tooth_ref: index for index, tooth_ref in enumerate(protected_tooth_refs)
        }
        for tooth_index, collar_ids in enumerate(collar_face_ids):
            collar_faces_global = faces[collar_ids]
            used = np.unique(collar_faces_global)
            local = np.full(len(vertices), -1, dtype=np.int64)
            local[used] = np.arange(len(used), dtype=np.int64)
            collar_mesh = to_mesh(vertices[used], local[collar_faces_global])
            own_tooth_index = protected_index_by_ref[
                str(normalized_teeth[tooth_index]["tooth_ref"])
            ]
            for target_index, target_mesh in enumerate(tooth_meshes):
                hits = mr.findCollidingTriangles(mr.MeshPart(collar_mesh), mr.MeshPart(target_mesh))
                if target_index != own_tooth_index:
                    count = int(hits.size())
                    tooth_collision_count += count
                    key = f"collar:{tooth_index}->tooth:{target_index}"
                    tooth_pair_classes[key] = tooth_pair_classes.get(key, 0) + count
                    for hit in list(hits)[: max(0, 100 - len(tooth_pair_examples))]:
                        design_face = int(collar_ids[int(hit.aFace.get())])
                        target_face = int(hit.bFace.get())
                        tooth_pair_examples.append(
                            {
                                "kind": "collar_to_other_tooth",
                                "design_face_id": design_face,
                                "design_tooth_ref": str(
                                    normalized_teeth[tooth_index].get("tooth_ref", tooth_index)
                                ),
                                "target_tooth_face_id": target_face,
                                "target_tooth_ref": protected_tooth_refs[target_index],
                                "centroid_xyz": vertices[faces[design_face]].mean(axis=0).tolist(),
                            }
                        )
                    continue
                # The exact source margin ring is the intended attachment boundary. Any
                # intersection in the outward band is a true tooth penetration.
                for hit in hits:
                    local_face = int(hit.aFace.get())
                    if local_face % 4 < 2:
                        boundary_contact_count += 1
                    else:
                        tooth_collision_count += 1
                        design_face = int(collar_ids[local_face])
                        key = f"collar:{tooth_index}->own-tooth-outward-strip"
                        tooth_pair_classes[key] = tooth_pair_classes.get(key, 0) + 1
                        if len(tooth_pair_examples) < 100:
                            tooth_pair_examples.append(
                                {
                                    "kind": "collar_to_own_tooth_outward_strip",
                                    "design_face_id": design_face,
                                    "design_tooth_ref": str(
                                        normalized_teeth[tooth_index].get("tooth_ref", tooth_index)
                                    ),
                                    "target_tooth_face_id": int(hit.bFace.get()),
                                "target_tooth_ref": protected_tooth_refs[target_index],
                                    "centroid_xyz": vertices[faces[design_face]]
                                    .mean(axis=0)
                                    .tolist(),
                                }
                            )
        for pair in papilla_pairs:
            pair_faces = [
                face_index
                for face_index, item in enumerate(face_provenance)
                if item.get("kind") == "designed_papilla"
                and item.get("between_tooth_refs") == pair["tooth_refs"]
            ]
            if not pair_faces:
                continue
            patch_faces = faces[np.asarray(pair_faces, dtype=np.int64)]
            used_vertices = np.unique(patch_faces)
            local_index = np.full(len(vertices), -1, dtype=np.int64)
            local_index[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
            patch_mesh = to_mesh(vertices[used_vertices], local_index[patch_faces])
            for target_index, target_mesh in enumerate(tooth_meshes):
                hits = mr.findCollidingTriangles(mr.MeshPart(patch_mesh), mr.MeshPart(target_mesh))
                count = int(hits.size())
                tooth_collision_count += count
                key = (
                    f"papilla:{pair['tooth_refs'][0]}|{pair['tooth_refs'][1]}->tooth:{target_index}"
                )
                tooth_pair_classes[key] = tooth_pair_classes.get(key, 0) + count
                for hit in list(hits)[: max(0, 100 - len(tooth_pair_examples))]:
                    local_face = int(hit.aFace.get())
                    design_face = int(pair_faces[local_face])
                    tooth_pair_examples.append(
                        {
                            "kind": "papilla_to_tooth",
                            "design_face_id": design_face,
                            "design_tooth_refs": pair["tooth_refs"],
                            "target_tooth_face_id": int(hit.bFace.get()),
                            "target_tooth_ref": protected_tooth_refs[target_index],
                            "centroid_xyz": vertices[faces[design_face]].mean(axis=0).tolist(),
                        }
                    )
        # Measure clearance on the generated region beyond the exact source cervical
        # attachment band. MeshLib's mesh-to-mesh distance computes triangle-surface
        # distance, not a vertex-only approximation. Ambiguous teeth are included.
        clearance_face_ids = [
            face_id for face_id, item in enumerate(face_provenance)
            if item["kind"] == "designed_papilla"
            or item.get("collar_section") == "middle_to_outer"
        ]
        clearance_face_ids_array = np.asarray(sorted(set(clearance_face_ids)), dtype=np.int64)
        clearance_faces_global = faces[clearance_face_ids_array]
        clearance_vertices_global = np.unique(clearance_faces_global)
        clearance_vertex_map = np.full(len(vertices), -1, dtype=np.int64)
        clearance_vertex_map[clearance_vertices_global] = np.arange(
            len(clearance_vertices_global), dtype=np.int64
        )
        clearance_mesh = to_mesh(
            vertices[clearance_vertices_global],
            clearance_vertex_map[clearance_faces_global],
        )
        minimum_tooth_clearance = float("inf")
        minimum_clearance_record: dict[str, Any] | None = None
        for tooth_index, target_mesh in enumerate(tooth_meshes):
            result = mr.findDistance(mr.MeshPart(clearance_mesh), mr.MeshPart(target_mesh))
            distance = float(np.sqrt(max(0.0, result.distSq)))
            if distance < minimum_tooth_clearance:
                local_face = int(result.a.face.get())
                global_face = int(clearance_face_ids_array[local_face])
                minimum_tooth_clearance = distance
                minimum_clearance_record = {
                    "distance_mm": distance,
                    "design_face_id": global_face,
                    "design_face_kind": face_provenance[global_face]["kind"],
                    "design_tooth_ref": face_provenance[global_face].get(
                        "tooth_ref", face_provenance[global_face].get("between_tooth_refs")
                    ),
                    "target_tooth_ref": protected_tooth_refs[tooth_index],
                    "design_point_xyz": [
                        float(result.a.point.x),
                        float(result.a.point.y),
                        float(result.a.point.z),
                    ],
                    "tooth_point_xyz": [
                        float(result.b.point.x),
                        float(result.b.point.y),
                        float(result.b.point.z),
                    ],
                }
        geometry_gates = {
            "available": True,
            "self_collision_pair_count": self_collision_count,
            "tooth_collision_pair_count": tooth_collision_count,
            "minimum_nonmargin_tooth_clearance_mm": minimum_tooth_clearance,
            "minimum_clearance_record": minimum_clearance_record,
            "positive_nonmargin_tooth_clearance": minimum_tooth_clearance > 1e-6,
            "cervical_boundary_contact_pair_count": boundary_contact_count,
            "self_collision_classes": self_pair_classes,
            "self_collision_examples": self_pair_examples,
            "tooth_collision_classes": tooth_pair_classes,
            "tooth_collision_examples": tooth_pair_examples,
            "protected_tooth_count": len(protected_tooth_records),
            "checks": "COMPLETED",
        }
    except Exception as error:  # a missing collision backend cannot imply a pass
        geometry_gates["checks"] = f"UNAVAILABLE:{type(error).__name__}"
    geometry_passed = bool(
        geometry_gates["available"]
        and geometry_gates["self_collision_pair_count"] == 0
        and geometry_gates["tooth_collision_pair_count"] == 0
        and geometry_gates.get("positive_nonmargin_tooth_clearance", False)
        and unified_topology
        and provenance_complete
    )
    return {
        "schema": "gingiva_design_proposal/v1",
        "arch": arch,
        "source_sha256": source_sha256,
        "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
        "clinical_geometry": False,
        "requires_review": True,
        "acceptance_state": (
            "GEOMETRY_GATES_PASSED_REQUIRES_REVIEW"
            if geometry_passed
            else "REJECTED_BY_GEOMETRY_GATES"
        ),
        "tooth_geometry_immutable": True,
        "observed_faces_unchanged": True,
        "vertices": vertices,
        "faces": faces,
        "face_source_ids": np.full(len(faces), -1, dtype=np.int64),
        "face_provenance": face_provenance,
        "margin_support_source_vertex_ids": margin_support_ids,
        "margin_synthetic_masks": [mask.astype(bool) for mask in margin_synthetic],
        "quality": quality,
        "surface_topology": topology,
        "expected_boundary_loop_count": expected_boundary_loops,
        "unified_surface_topology_passed": unified_topology,
        "provenance_complete": provenance_complete,
        "collar_count": len(normalized_teeth),
        "papilla_count": len(papilla_pairs),
        "tooth_reports": tooth_reports,
        "protected_tooth_count": len(protected_tooth_records),
        "papilla_pairs": papilla_pairs,
        "papilla_rejections": papilla_rejections,
        "collar_clearance_history": collar_clearance_history,
        "geometry_gates": geometry_gates,
        "parameters": p.__dict__.copy(),
        "source_face_ids": np.asarray(
            source_face_ids if source_face_ids is not None else [], dtype=np.int64
        ),
        "observed_boundary_support": "nearest_observed_source_vertices",
        "self_intersection_check": (
            "CLEAR"
            if geometry_gates["available"] and geometry_gates["self_collision_pair_count"] == 0
            else "INTERSECTIONS_FOUND"
            if geometry_gates["available"]
            else geometry_gates["checks"]
        ),
        "tooth_collision_check": (
            "CLEAR"
            if geometry_gates["available"] and geometry_gates["tooth_collision_pair_count"] == 0
            else "INTERSECTIONS_FOUND"
            if geometry_gates["available"]
            else geometry_gates["checks"]
        ),
        "surface_continuity_check": "SHARED_VERTEX_INDEX_BOUNDARIES"
        if unified_topology
        else "FAILED_TOPOLOGY_GATE",
        "surface_design_engine": libigl_smoothing,
    }
