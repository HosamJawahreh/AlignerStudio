"""HARMONIC_CERVICAL_FIELD — PRESENTATION_DERIVED_REFINEMENT (UX-2R v8).

Local libigl harmonic scalar field → 0.5 isoline → optional feature-line
refinement. Never mutates source geometry, labels, or model predictions.
Not a probability / confidence field.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from engines.segmentation.face_masks import BACKGROUND_LABEL

HARMONIC_FIELD_VERSION = "harmonicCervicalField_v1"
ALGORITHM_VERSION = "ux2r_harmonic_cervical_v8"
TRUTH_STATE = "PRESENTATION_DERIVED_REFINEMENT"
ARTIFACT_LAYER = "PRESENTATION_ONLY"

_SEED_CORE_RINGS = 4
_SEED_GING_MIN = 3
_SEED_GING_MAX = 10
_ROI_RINGS = 14
_MIN_CORE = 24
_MIN_GING = 24
_ISOLINE_LEVEL = 0.5
_RESAMPLE_MM = 0.40
_FEATURE_SNAP_MM = 0.55
_FILL_BAND_MM = 0.55
_MIN_CHAIN_PTS = 8
_MAX_GAP_BRIDGE_MM = 1.25


class HarmonicCervicalMethod(str, Enum):
    V7_D_FALLBACK = "A_v7_d_fallback"
    BINARY_ISOLINE = "B_binary_label_isoline"
    HARMONIC_ISOLINE = "C_harmonic_isoline"
    HARMONIC_FEATURE = "D_harmonic_feature_line"


@dataclass(frozen=True)
class SeedRecord:
    tooth_id: int
    tooth_core: tuple[int, ...]
    gingiva_seeds: tuple[int, ...]
    roi_vertices: tuple[int, ...]
    rejected: bool
    reject_reason: str | None


@dataclass(frozen=True)
class ContourMetrics:
    closed: bool
    n_loops: int
    length: float
    turning_variance: float
    mean_turning: float
    source_displacement: float
    self_intersections: int
    mean_concavity: float
    generation_ms: float


@dataclass
class ToothContourResult:
    tooth_id: int
    method: str
    closed: bool
    points: list[tuple[float, float, float]]
    rejected: bool
    reject_reason: str | None
    metrics: dict[str, float] = field(default_factory=dict)
    seed: SeedRecord | None = None


@dataclass(frozen=True)
class HarmonicCervicalPackage:
    arch: str
    method: str
    version: str
    truth_state: str
    artifact_layer: str
    source_sha: str
    label_hash: str
    parent_v6_hash: str
    seed_method: str
    seed_parameters: dict[str, Any]
    chains: tuple[ToothContourResult, ...]
    boundary_field: np.ndarray
    metrics: dict[str, float]
    timings_ms: dict[str, float]
    generation_ms: float


def _sha_i64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_igl():
    try:
        import igl  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "libigl Python bindings required for HARMONIC_CERVICAL_FIELD "
            "(pip install libigl)."
        ) from exc
    return __import__("igl")


def build_vertex_adjacency(
    faces: np.ndarray, keep_faces: np.ndarray | None = None
) -> list[set[int]]:
    faces = np.asarray(faces, dtype=np.int64)
    n = int(faces.max()) + 1 if len(faces) else 0
    adj: list[set[int]] = [set() for _ in range(n)]
    keep = (
        np.ones(len(faces), dtype=bool)
        if keep_faces is None
        else np.asarray(keep_faces, dtype=bool)
    )
    for fi, tri in enumerate(faces):
        if not keep[fi]:
            continue
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if max(a, b, c) >= n:
            # grow if needed (rare)
            while len(adj) <= max(a, b, c):
                adj.append(set())
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    return adj


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _turning_stats(pts: np.ndarray) -> tuple[float, float]:
    if len(pts) < 3:
        return 0.0, 0.0
    v1 = pts[1:-1] - pts[:-2]
    v2 = pts[2:] - pts[1:-1]
    n1 = np.linalg.norm(v1, axis=1) + 1e-12
    n2 = np.linalg.norm(v2, axis=1) + 1e-12
    cosang = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
    ang = np.arccos(cosang)
    return float(np.mean(ang)), float(np.var(ang))


def _resample_polyline(pts: np.ndarray, spacing: float) -> np.ndarray:
    if len(pts) < 2:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < 1e-9:
        return pts[:1].copy()
    n = max(2, int(np.ceil(total / max(spacing, 1e-6))) + 1)
    targets = np.linspace(0.0, total, n)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    j = 0
    for t in targets:
        while j + 1 < len(cum) and cum[j + 1] < t:
            j += 1
        if j + 1 >= len(pts):
            out.append(pts[-1])
            continue
        span = cum[j + 1] - cum[j]
        alpha = 0.0 if span < 1e-12 else (t - cum[j]) / span
        out.append((1.0 - alpha) * pts[j] + alpha * pts[j + 1])
    return np.asarray(out, dtype=np.float64)


def _count_self_intersections_2d(pts: np.ndarray) -> int:
    """Cheap XY projection segment-intersection count (diagnostic only)."""
    if len(pts) < 4:
        return 0
    p = pts[:, :2]
    n = len(p) - 1
    count = 0

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersects(a, b, c, d) -> bool:
        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
            return False
        return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if intersects(p[i], p[i + 1], p[j], p[j + 1]):
                count += 1
    return count


def stitch_isolines(iso_v: np.ndarray, iso_e: np.ndarray) -> list[np.ndarray]:
    """Connect isoline edge soup into polylines (open or closed)."""
    if len(iso_e) == 0:
        return []
    nbr: dict[int, list[int]] = defaultdict(list)
    for e in iso_e:
        a, b = int(e[0]), int(e[1])
        nbr[a].append(b)
        nbr[b].append(a)
    used: set[tuple[int, int]] = set()
    chains: list[list[int]] = []

    def mark(u: int, v: int) -> None:
        used.add((u, v) if u < v else (v, u))

    def is_used(u: int, v: int) -> bool:
        return ((u, v) if u < v else (v, u)) in used

    starts = [k for k, vs in nbr.items() if len(vs) == 1]
    starts.extend(k for k in nbr if k not in starts)

    for start in starts:
        if all(is_used(start, n) for n in nbr[start]):
            continue
        path = [start]
        prev = -1
        cur = start
        while True:
            nxts = [n for n in nbr[cur] if n != prev and not is_used(cur, n)]
            if not nxts:
                break
            nxt = nxts[0]
            mark(cur, nxt)
            path.append(nxt)
            prev, cur = cur, nxt
            if cur == start:
                break
        if len(path) >= 2:
            chains.append(path)

    out: list[np.ndarray] = []
    for path in chains:
        pts = iso_v[np.asarray(path, dtype=np.int64)]
        out.append(np.asarray(pts, dtype=np.float64))
    out.sort(key=lambda p: -_polyline_length(p))
    return out


def derive_seeds_for_tooth(
    *,
    tooth_id: int,
    labels: np.ndarray,
    adj: list[set[int]],
    keep_vertex: np.ndarray | None = None,
    core_rings: int = _SEED_CORE_RINGS,
    ging_min: int = _SEED_GING_MIN,
    ging_max: int = _SEED_GING_MAX,
    roi_rings: int = _ROI_RINGS,
) -> SeedRecord:
    """Deterministic TOOTH_CORE / GINGIVA seeds away from noisy TG boundary."""
    labs = np.asarray(labels, dtype=np.int64)
    n = len(labs)
    keep_v = (
        np.ones(n, dtype=bool)
        if keep_vertex is None
        else np.asarray(keep_vertex, dtype=bool)
    )

    tooth_verts = [int(i) for i in np.flatnonzero((labs == tooth_id) & keep_v)]
    if len(tooth_verts) < _MIN_CORE:
        return SeedRecord(tooth_id, (), (), (), True, "tooth_region_too_small")

    boundary: list[int] = []
    for u in tooth_verts:
        for v in adj[u]:
            if not keep_v[v]:
                continue
            if int(labs[v]) == BACKGROUND_LABEL:
                boundary.append(u)
                break
    if len(boundary) < 6:
        return SeedRecord(tooth_id, (), (), (), True, "insufficient_tg_boundary")

    dist: dict[int, int] = {}
    q: deque[int] = deque()
    for b in boundary:
        if b not in dist:
            dist[b] = 0
            q.append(b)
    while q:
        u = q.popleft()
        if dist[u] >= roi_rings:
            continue
        for v in adj[u]:
            if not keep_v[v]:
                continue
            lab = int(labs[v])
            if lab != tooth_id and lab != BACKGROUND_LABEL:
                continue
            if v in dist:
                continue
            dist[v] = dist[u] + 1
            q.append(v)

    core: list[int] = []
    ging: list[int] = []
    # Reject ambiguous seeds: require strong local label consistency.
    for u, d in dist.items():
        lab = int(labs[u])
        neigh = [int(labs[v]) for v in adj[u] if keep_v[v]]
        if not neigh:
            continue
        same = sum(1 for x in neigh if x == lab)
        if same / len(neigh) < 0.66:
            continue
        if lab == tooth_id and d >= core_rings:
            core.append(u)
        elif lab == BACKGROUND_LABEL and ging_min <= d <= ging_max:
            ging.append(u)

    roi = tuple(sorted(dist.keys()))
    if len(core) < _MIN_CORE:
        return SeedRecord(tooth_id, tuple(core), tuple(ging), roi, True, "core_seeds_too_small")
    if len(ging) < _MIN_GING:
        return SeedRecord(tooth_id, tuple(core), tuple(ging), roi, True, "gingiva_seeds_too_small")
    return SeedRecord(
        tooth_id,
        tuple(sorted(core)),
        tuple(sorted(ging)),
        roi,
        False,
        None,
    )


def _extract_submesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    roi: set[int],
    keep_faces: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, int]]:
    idx = np.array(sorted(roi), dtype=np.int64)
    remap = {int(g): i for i, g in enumerate(idx)}
    vs = np.ascontiguousarray(vertices[idx], dtype=np.float64)
    keep = (
        np.ones(len(faces), dtype=bool)
        if keep_faces is None
        else np.asarray(keep_faces, dtype=bool)
    )
    fs_list: list[list[int]] = []
    for fi, tri in enumerate(faces):
        if not keep[fi]:
            continue
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if a in remap and b in remap and c in remap:
            fs_list.append([remap[a], remap[b], remap[c]])
    fs = np.ascontiguousarray(fs_list, dtype=np.int64)
    return vs, fs, idx, remap


def _thin_dirichlet_seeds(
    core_local: np.ndarray,
    ging_local: np.ndarray,
    n_verts: int,
    *,
    max_each: int = 64,
    min_free_fraction: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep harmonic solvable: leave enough free vertices in the ROI."""
    core = np.unique(np.asarray(core_local, dtype=np.int64))
    ging = np.unique(np.asarray(ging_local, dtype=np.int64))
    # Drop overlaps (prefer gingiva constraint off contested verts).
    overlap = np.intersect1d(core, ging)
    if len(overlap):
        core = np.setdiff1d(core, overlap)
    max_constrained = int(max(8, (1.0 - min_free_fraction) * max(1, n_verts)))
    budget = max(8, min(max_each, max_constrained // 2))

    def _take(arr: np.ndarray, n: int) -> np.ndarray:
        if len(arr) <= n:
            return arr
        # Deterministic stride subsample (stable across runs).
        idx = np.linspace(0, len(arr) - 1, n).astype(np.int64)
        return np.unique(arr[idx])

    core_t = _take(core, budget)
    ging_t = _take(ging, budget)
    # Ensure at least one of each.
    if len(core_t) == 0 and len(core):
        core_t = core[:1]
    if len(ging_t) == 0 and len(ging):
        ging_t = ging[:1]
    return core_t, ging_t


def solve_local_harmonic(
    vs: np.ndarray,
    fs: np.ndarray,
    core_local: np.ndarray,
    ging_local: np.ndarray,
    *,
    k: int = 1,
) -> np.ndarray:
    igl = _require_igl()
    core_t, ging_t = _thin_dirichlet_seeds(core_local, ging_local, len(vs))
    b = np.concatenate([core_t, ging_t]).astype(np.int64)
    bc = np.concatenate(
        [
            np.ones((len(core_t), 1), dtype=np.float64),
            np.zeros((len(ging_t), 1), dtype=np.float64),
        ]
    )
    # Deduplicate constraints (prefer first occurrence = tooth core).
    _, uniq = np.unique(b, return_index=True)
    b = b[np.sort(uniq)]
    bc = bc[np.sort(uniq)]
    try:
        w = igl.harmonic(vs, fs, b, bc, int(k))
    except RuntimeError:
        # Second chance: more aggressive thinning.
        core_t, ging_t = _thin_dirichlet_seeds(
            core_local, ging_local, len(vs), max_each=24, min_free_fraction=0.55
        )
        b = np.concatenate([core_t, ging_t]).astype(np.int64)
        bc = np.concatenate(
            [
                np.ones((len(core_t), 1), dtype=np.float64),
                np.zeros((len(ging_t), 1), dtype=np.float64),
            ]
        )
        _, uniq = np.unique(b, return_index=True)
        b = b[np.sort(uniq)]
        bc = bc[np.sort(uniq)]
        w = igl.harmonic(vs, fs, b, bc, int(k))
    return np.ascontiguousarray(w.ravel(), dtype=np.float64)


def extract_isoline_0_5(vs: np.ndarray, fs: np.ndarray, field: np.ndarray) -> list[np.ndarray]:
    igl = _require_igl()
    s = np.ascontiguousarray(field.ravel(), dtype=np.float64)
    vals = np.array([_ISOLINE_LEVEL], dtype=np.float64)
    iso_v, iso_e, _iso_j = igl.isolines(vs, fs, s, vals)
    return stitch_isolines(iso_v, iso_e)


def _mean_curvature_proxy(vs: np.ndarray, fs: np.ndarray) -> np.ndarray:
    """Signed-ish concavity proxy: negative gaussian-like deficit → concave."""
    igl = _require_igl()
    try:
        k = igl.gaussian_curvature(vs, fs)
        return np.ascontiguousarray(k.ravel(), dtype=np.float64)
    except Exception:
        return np.zeros(len(vs), dtype=np.float64)


def feature_line_refine(
    *,
    vs: np.ndarray,
    fs: np.ndarray,
    contour: np.ndarray,
    field: np.ndarray,
    labels_local: np.ndarray,
    tooth_id: int,
    adj_local: list[set[int]],
) -> np.ndarray:
    """Heuristic feature-line snap toward concave TG transition (C2F-inspired)."""
    if len(contour) < 3:
        return contour.copy()
    samples = _resample_polyline(contour, _RESAMPLE_MM)
    curv = _mean_curvature_proxy(vs, fs)
    # Prefer concave (more negative curvature) near field≈0.5 and TG labels.
    tree_pts = vs
    refined = []
    for p in samples:
        d = np.linalg.norm(tree_pts - p, axis=1)
        near = np.flatnonzero(d <= _FEATURE_SNAP_MM)
        if len(near) == 0:
            near = np.array([int(np.argmin(d))], dtype=np.int64)
        best_i = int(near[0])
        best_cost = 1e30
        for i in near:
            i = int(i)
            lab = int(labels_local[i])
            # Allow tooth/gingiva only; foreign heavily penalized.
            if lab != tooth_id and lab != BACKGROUND_LABEL:
                lab_pen = 8.0
            else:
                lab_pen = 0.0
            # Concavity: more negative curv is better → lower cost.
            c_pen = float(curv[i])  # concave negative reduces cost
            f_pen = abs(float(field[i]) - _ISOLINE_LEVEL) * 2.5
            dist_pen = float(d[i]) / max(_FEATURE_SNAP_MM, 1e-6)
            # Direction continuity vs previous refined point.
            dir_pen = 0.0
            if refined:
                dir_pen = float(np.linalg.norm(vs[i] - refined[-1])) * 0.15
            cost = dist_pen + f_pen + c_pen + lab_pen + dir_pen
            if cost < best_cost:
                best_cost = cost
                best_i = i
        refined.append(vs[best_i].copy())

    pts = np.asarray(refined, dtype=np.float64)
    # Light Laplacian-on-polyline smooth (still presentation-only).
    for _ in range(2):
        if len(pts) < 3:
            break
        sm = pts.copy()
        sm[1:-1] = 0.65 * pts[1:-1] + 0.175 * pts[:-2] + 0.175 * pts[2:]
        pts = sm

    # Optional tiny geodesic bridge for near-closed loops (secondary).
    if len(pts) >= _MIN_CHAIN_PTS:
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if 1e-3 < gap <= _MAX_GAP_BRIDGE_MM:
            # Accept natural closure only when gap is tiny; do not fabricate cast edge.
            pts = np.vstack([pts, pts[:1]])
    return pts


def _contour_crosses_foreign(
    pts: np.ndarray, vertices: np.ndarray, labels: np.ndarray, tooth_id: int
) -> bool:
    if len(pts) == 0:
        return False
    # Sample nearest vertex labels along contour.
    step = max(1, len(pts) // 40)
    foreign = 0
    total = 0
    for i in range(0, len(pts), step):
        d = np.linalg.norm(vertices - pts[i], axis=1)
        j = int(np.argmin(d))
        lab = int(labels[j])
        total += 1
        if lab >= 0 and lab != tooth_id:
            foreign += 1
    return total > 0 and foreign / total > 0.12


def _select_best_contour(
    contours: list[np.ndarray],
    *,
    vs: np.ndarray,
    field: np.ndarray,
    curv: np.ndarray,
    vertices: np.ndarray,
    labels: np.ndarray,
    tooth_id: int,
) -> np.ndarray | None:
    best = None
    best_score = 1e30
    for c in contours:
        if len(c) < _MIN_CHAIN_PTS:
            continue
        if _contour_crosses_foreign(c, vertices, labels, tooth_id):
            continue
        length = _polyline_length(c)
        if length < 2.0:
            continue
        mean_t, var_t = _turning_stats(c)
        # Concavity along nearest verts.
        conc = []
        fvals = []
        for p in c[:: max(1, len(c) // 32)]:
            j = int(np.argmin(np.linalg.norm(vs - p, axis=1)))
            conc.append(float(curv[j]))
            fvals.append(abs(float(field[j]) - _ISOLINE_LEVEL))
        mean_conc = float(np.mean(conc)) if conc else 0.0
        field_fit = float(np.mean(fvals)) if fvals else 1.0
        closed = bool(len(c) >= 3 and np.linalg.norm(c[0] - c[-1]) < 1e-4)
        # Prefer longer, smoother, more concave, field-aligned; bonus for closed.
        score = (
            var_t * 2.0
            + mean_t * 0.35
            + field_fit * 1.5
            + mean_conc * 0.8  # negative concave helps
            - length * 0.01
            - (0.4 if closed else 0.0)
        )
        if score < best_score:
            best_score = score
            best = c
    return best


def presentation_fill_field(
    vertices: np.ndarray,
    labels: np.ndarray,
    chains: list[ToothContourResult],
    *,
    band_mm: float = _FILL_BAND_MM,
) -> np.ndarray:
    """Narrow unsigned distance field to FINAL curves (presentation blend only)."""
    field = np.zeros(len(vertices), dtype=np.float64)
    if not chains:
        return field
    verts = np.asarray(vertices, dtype=np.float64)
    labs = np.asarray(labels, dtype=np.int64)
    for ch in chains:
        if ch.rejected or len(ch.points) < 2:
            continue
        pts = np.asarray(ch.points, dtype=np.float64)
        tid = ch.tooth_id
        # Coarse: for each vertex of tid or gingiva, distance to polyline samples.
        mask = (labs == tid) | (labs == BACKGROUND_LABEL)
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        samples = _resample_polyline(pts, max(band_mm * 0.5, 0.25))
        # Chunked distance to avoid huge memory.
        chunk = 4000
        for s in range(0, len(idxs), chunk):
            batch = idxs[s : s + chunk]
            dmin = np.full(len(batch), 1e30, dtype=np.float64)
            for p in samples:
                d = np.linalg.norm(verts[batch] - p, axis=1)
                dmin = np.minimum(dmin, d)
            w = np.clip(1.0 - dmin / band_mm, 0.0, 1.0)
            # No tooth-to-tooth blend: only update tid/gingiva verts.
            field[batch] = np.maximum(field[batch], w)
    return field


def build_harmonic_cervical(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    source_sha: str,
    method: HarmonicCervicalMethod = HarmonicCervicalMethod.HARMONIC_FEATURE,
    keep_faces: np.ndarray | None = None,
    parent_v6_hash: str = "",
    harmonic_k: int = 1,
) -> HarmonicCervicalPackage:
    """Build presentation cervical contours from labels via local harmonic fields."""
    t_all = time.perf_counter()
    timings = {
        "seed_generation": 0.0,
        "harmonic_solve": 0.0,
        "isoline_extraction": 0.0,
        "feature_line_refinement": 0.0,
        "renderer_preparation": 0.0,
    }
    _require_igl()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labs = np.asarray(vertex_labels, dtype=np.int64)
    label_hash = _sha_i64(labs)
    keep = (
        np.ones(len(tris), dtype=bool)
        if keep_faces is None
        else np.asarray(keep_faces, dtype=bool)
    )

    # Vertex keep = incident to any kept face.
    keep_vertex = np.zeros(len(verts), dtype=bool)
    for fi, tri in enumerate(tris):
        if keep[fi]:
            keep_vertex[tri] = True

    t0 = time.perf_counter()
    adj = build_vertex_adjacency(tris, keep)
    # Ensure adj covers all verts.
    while len(adj) < len(verts):
        adj.append(set())
    timings["seed_generation"] += (time.perf_counter() - t0) * 1000.0

    instances = sorted({int(x) for x in np.unique(labs) if int(x) >= 0})
    results: list[ToothContourResult] = []
    seed_params = {
        "core_rings": _SEED_CORE_RINGS,
        "ging_min": _SEED_GING_MIN,
        "ging_max": _SEED_GING_MAX,
        "roi_rings": _ROI_RINGS,
        "isoline": _ISOLINE_LEVEL,
        "harmonic_k": int(harmonic_k),
        "seed_method": "label_erosion_rings_v1",
    }

    for tid in instances:
        t_seed = time.perf_counter()
        seed = derive_seeds_for_tooth(
            tooth_id=tid, labels=labs, adj=adj, keep_vertex=keep_vertex
        )
        timings["seed_generation"] += (time.perf_counter() - t_seed) * 1000.0
        if seed.rejected:
            results.append(
                ToothContourResult(
                    tooth_id=tid,
                    method=method.value,
                    closed=False,
                    points=[],
                    rejected=True,
                    reject_reason=seed.reject_reason,
                    seed=seed,
                )
            )
            continue

        roi = set(seed.roi_vertices)
        vs, fs, idx, remap = _extract_submesh(verts, tris, roi, keep)
        if len(fs) < 8:
            results.append(
                ToothContourResult(
                    tooth_id=tid,
                    method=method.value,
                    closed=False,
                    points=[],
                    rejected=True,
                    reject_reason="roi_mesh_too_small",
                    seed=seed,
                )
            )
            continue

        labels_local = labs[idx]
        core_local = np.asarray([remap[i] for i in seed.tooth_core], dtype=np.int64)
        ging_local = np.asarray([remap[i] for i in seed.gingiva_seeds], dtype=np.int64)

        t_h = time.perf_counter()
        if method == HarmonicCervicalMethod.BINARY_ISOLINE:
            field = (labels_local == tid).astype(np.float64)
        else:
            field = solve_local_harmonic(vs, fs, core_local, ging_local, k=harmonic_k)
        timings["harmonic_solve"] += (time.perf_counter() - t_h) * 1000.0

        t_iso = time.perf_counter()
        contours = extract_isoline_0_5(vs, fs, field)
        timings["isoline_extraction"] += (time.perf_counter() - t_iso) * 1000.0

        curv = _mean_curvature_proxy(vs, fs)
        chosen = _select_best_contour(
            contours,
            vs=vs,
            field=field,
            curv=curv,
            vertices=verts,
            labels=labs,
            tooth_id=tid,
        )
        if chosen is None:
            results.append(
                ToothContourResult(
                    tooth_id=tid,
                    method=method.value,
                    closed=False,
                    points=[],
                    rejected=True,
                    reject_reason="no_safe_isoline",
                    seed=seed,
                )
            )
            continue

        t_f = time.perf_counter()
        if method == HarmonicCervicalMethod.HARMONIC_FEATURE:
            # Local adjacency on submesh for continuity costs (unused graph path kept light).
            adj_local = build_vertex_adjacency(fs, None)
            chosen = feature_line_refine(
                vs=vs,
                fs=fs,
                contour=chosen,
                field=field,
                labels_local=labels_local,
                tooth_id=tid,
                adj_local=adj_local,
            )
        timings["feature_line_refinement"] += (time.perf_counter() - t_f) * 1000.0

        closed = bool(len(chosen) >= 3 and np.linalg.norm(chosen[0] - chosen[-1]) < 1e-4)
        # Drop fabricated duplicate endpoint for storage if closed.
        store = chosen[:-1] if closed and len(chosen) > 1 else chosen
        mean_t, var_t = _turning_stats(store)
        # Displacement vs categorical mid-edge boundary (nearest tooth/gingiva transition).
        # Approximate: distance of samples to nearest TG vertex pair midpoint.
        tg_mids = []
        for u in seed.roi_vertices:
            if int(labs[u]) != tid:
                continue
            for v in adj[u]:
                if int(labs[v]) == BACKGROUND_LABEL:
                    tg_mids.append(0.5 * (verts[u] + verts[v]))
        disp = 0.0
        if tg_mids and len(store):
            mids = np.asarray(tg_mids, dtype=np.float64)
            ds = []
            for p in store[:: max(1, len(store) // 24)]:
                ds.append(float(np.min(np.linalg.norm(mids - p, axis=1))))
            disp = float(np.mean(ds)) if ds else 0.0

        mean_conc = 0.0
        if len(store):
            conc = []
            for p in store[:: max(1, len(store) // 24)]:
                j = int(np.argmin(np.linalg.norm(vs - p, axis=1)))
                conc.append(float(curv[j]))
            mean_conc = float(np.mean(conc)) if conc else 0.0

        results.append(
            ToothContourResult(
                tooth_id=tid,
                method=method.value,
                closed=closed,
                points=[(float(p[0]), float(p[1]), float(p[2])) for p in store],
                rejected=False,
                reject_reason=None,
                metrics={
                    "length": _polyline_length(store),
                    "turning_variance": var_t,
                    "mean_turning": mean_t,
                    "source_displacement": disp,
                    "self_intersections": float(_count_self_intersections_2d(store)),
                    "mean_concavity": mean_conc,
                    "n_loops": 1.0,
                    "closed": 1.0 if closed else 0.0,
                },
                seed=seed,
            )
        )

    t_fill = time.perf_counter()
    accepted = [r for r in results if not r.rejected and r.points]
    boundary_field = presentation_fill_field(verts, labs, accepted)
    timings["renderer_preparation"] += (time.perf_counter() - t_fill) * 1000.0

    closed_n = sum(1 for r in accepted if r.closed)
    metrics = {
        "boundary_length": float(sum(r.metrics.get("length", 0.0) for r in accepted)),
        "mean_turning_angle": float(
            np.mean([r.metrics.get("mean_turning", 0.0) for r in accepted]) if accepted else 0.0
        ),
        "turning_angle_variance": float(
            np.mean([r.metrics.get("turning_variance", 0.0) for r in accepted])
            if accepted
            else 0.0
        ),
        "mean_source_boundary_displacement": float(
            np.mean([r.metrics.get("source_displacement", 0.0) for r in accepted])
            if accepted
            else 0.0
        ),
        "closed_loops": float(closed_n),
        "open_chains": float(len(accepted) - closed_n),
        "boundary_components": float(len(accepted)),
        "rejected_components": float(sum(1 for r in results if r.rejected)),
        "self_intersections": float(
            sum(r.metrics.get("self_intersections", 0.0) for r in accepted)
        ),
        "mean_concavity": float(
            np.mean([r.metrics.get("mean_concavity", 0.0) for r in accepted]) if accepted else 0.0
        ),
        "geometry_delta": 0.0,
        "source_sha_unchanged": 1.0,
        "label_hash_unchanged": 1.0,
        "clinical_verification": 0.0,
    }

    return HarmonicCervicalPackage(
        arch=arch,
        method=method.value,
        version=HARMONIC_FIELD_VERSION,
        truth_state=TRUTH_STATE,
        artifact_layer=ARTIFACT_LAYER,
        source_sha=source_sha,
        label_hash=label_hash,
        parent_v6_hash=parent_v6_hash,
        seed_method="label_erosion_rings_v1",
        seed_parameters=seed_params,
        chains=tuple(results),
        boundary_field=boundary_field,
        metrics=metrics,
        timings_ms=timings,
        generation_ms=(time.perf_counter() - t_all) * 1000.0,
    )


def package_to_presentation_dict(pkg: HarmonicCervicalPackage) -> dict[str, Any]:
    chains = []
    for c in pkg.chains:
        if c.rejected or not c.points:
            continue
        chains.append(
            {
                "instanceId": c.tooth_id,
                "kind": "tooth_gingiva",
                "closed": c.closed,
                "points": [list(p) for p in c.points],
            }
        )
    return {
        "segmentationBoundaryCurveVersion": pkg.version,
        "harmonicCervicalFieldVersion": pkg.version,
        "truthState": pkg.truth_state,
        "artifactLayer": pkg.artifact_layer,
        "method": pkg.method,
        "sourceSha": pkg.source_sha,
        "labelHash": pkg.label_hash,
        "parentV6Hash": pkg.parent_v6_hash,
        "seedMethod": pkg.seed_method,
        "seedParameters": pkg.seed_parameters,
        "rendererStyle": "cad_line",
        "metrics": pkg.metrics,
        "timingsMs": pkg.timings_ms,
        "generationMs": pkg.generation_ms,
        "chains": chains,
    }


def library_audit() -> dict[str, Any]:
    """Phase 0 — library availability for research/production primitives."""
    out: dict[str, Any] = {
        "preferred": "libigl",
        "scipy": False,
        "libigl": False,
        "libigl_version": None,
        "primitives": {},
        "geometry3sharp": "external_worker_not_queried_here",
        "existing_project_laplace": [
            "engines/segmentation/cervical_boundary_reconstruction.py (face-graph harmonic)",
            "engines/segmentation/segmentation_boundary_curve.py (V7 categorical chains)",
        ],
        "cgal": "not_added",
    }
    try:
        import scipy  # noqa: F401

        out["scipy"] = True
        out["scipy_version"] = __import__("scipy").__version__
    except ImportError:
        pass
    try:
        import igl

        out["libigl"] = True
        out["libigl_version"] = getattr(igl, "__version__", "2.x")
        for name in (
            "harmonic",
            "cotmatrix",
            "isolines",
            "isolines_intrinsic",
            "heat_geodesics_precompute",
            "heat_geodesics_solve",
            "gaussian_curvature",
            "principal_curvature",
        ):
            out["primitives"][name] = hasattr(igl, name)
    except ImportError:
        pass
    return out
