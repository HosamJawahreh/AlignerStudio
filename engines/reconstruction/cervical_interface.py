"""Source-constrained cervical presentation interface (PRESENTATION_ONLY / DERIVED_GEOMETRY).

Real segmented tooth instances are *face-level cuts* of the intraoral scan, so the tooth/
gingiva boundary is a stair-stepped chain of source triangles. This module rebuilds ONLY a
narrow band around that boundary:

1. map each tooth instance back onto the immutable source scan (exact vertex identity);
2. extract the open cervical loop (outer boundary of the tooth's face set);
3. fit a smooth, closed margin curve (Gaussian low-pass of the loop in arclength, projected
   back onto the source surface, bounded shift, pinned where teeth touch);
4. re-cut the *source surface itself* along that curve (exact iso-line of a signed distance
   field), so the new tooth boundary is smooth, closed, deterministic and lies on observed
   geometry. Tooth surface away from the collar is bit-identical to the segmented tooth.

Nothing is invented: every output vertex lies on a source triangle. The result is
PRESENTATION_ONLY derived geometry; the segmented tooth instance stays the clinical geometry.
"""

from __future__ import annotations

import hashlib
import math
import time
import tracemalloc
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ALGORITHM = "cervical_interface_margin_isoline_cut"
ALGORITHM_VERSION = "1.1.0"
TRUTH_CLASS = "PRESENTATION_ONLY_DERIVED_GEOMETRY"
IDENTITY_TOL = 1e-6
ZERO_SNAP_MM = 1e-4


@dataclass(frozen=True)
class CervicalParams:
    """All tunables are recorded in provenance."""

    spacing_mm: float = 0.08  # arclength resampling of the margin
    sigma_mm: float = 0.7  # Gaussian low-pass scale along the margin
    max_shift_mm: float = 0.6  # hard bound on margin displacement from the segmented loop
    pin_ramp_mm: float = 0.8  # displacement ramps to zero this far from tooth/tooth contact
    band_mm: float = 1.6  # collar half-width in which the cut may act
    pin_contacts: bool = False  # contacts are handled by neighbour-interior blocking instead
    block_neighbour_interior: bool = True
    # Secondary loops stay open unless independently reviewed evidence supports closure.
    small_hole_mm: float = 0.0
    min_component_faces: int = 40


# ---- source index ------------------------------------------------------------------
class SourceIndex:
    """Immutable source scan + lookups. Never modified."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        self.tree = cKDTree(self.vertices)
        n = np.int64(len(self.vertices))
        keys = self._face_keys(self.faces, n)
        self._order = np.argsort(keys)
        self._sorted_keys = keys[self._order]
        self._n = n
        adj = self.mesh.face_adjacency
        self.adjacency = adj
        self.adjacency_edges = self.mesh.face_adjacency_edges
        self.vertex_normals = self.mesh.vertex_normals
        # edges owned by a single face = the scan's own open border (e.g. trimmed distal molars)
        e = np.sort(
            np.vstack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]), axis=1
        )
        uniq, first, counts = np.unique(e, axis=0, return_index=True, return_counts=True)
        once = counts == 1
        self.open_edges = uniq[once]
        self.open_edge_face = first[once] % len(self.faces)
        self.open_vertices = np.zeros(len(self.vertices), dtype=bool)
        self.open_vertices[self.open_edges.ravel()] = True


    @staticmethod
    def _face_keys(faces: np.ndarray, n: np.int64) -> np.ndarray:
        s = np.sort(faces, axis=1).astype(np.int64)
        return (s[:, 0] * n + s[:, 1]) * n + s[:, 2]

    def source_face_ids(
        self, vertex_ids: np.ndarray, faces: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """(source face ids of matching tooth faces, boolean mask of tooth faces that matched).

        Unmatched faces are segmentation hole-fill triangles (not source faces).
        """
        mapped = vertex_ids[np.asarray(faces, dtype=np.int64)]
        keys = self._face_keys(mapped, self._n)
        pos = np.searchsorted(self._sorted_keys, keys)
        pos = np.clip(pos, 0, len(self._sorted_keys) - 1)
        ok = self._sorted_keys[pos] == keys
        return self._order[pos[ok]], ok

    def map_vertices(self, points: np.ndarray) -> np.ndarray | None:
        dist, idx = self.tree.query(points)
        if float(dist.max()) > IDENTITY_TOL:
            return None
        return idx


def weld_source_triangle_soup(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident STL corners without changing source face order or identity.

    STL parsers expose one vertex triplet per face. The unique vertex IDs are a derived
    topology; the face rows remain in the exact parser/input order so every source face ID
    continues to mean the same original STL triangle index.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("source triangle indices are outside the source vertex array")
    welded, inverse = np.unique(v, axis=0, return_inverse=True)
    return welded, inverse[f]


# ---- mask / loop utilities --------------------------------------------------------
def _components(n: int, a: np.ndarray, b: np.ndarray) -> tuple[int, np.ndarray]:
    if len(a) == 0:
        return n, np.arange(n)
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)


def clean_mask(src: SourceIndex, mask: np.ndarray, params: CervicalParams) -> np.ndarray:
    """Keep the largest connected tooth component (stray fragments are dropped)."""
    adj = src.adjacency
    n = len(mask)
    both = mask[adj[:, 0]] & mask[adj[:, 1]]
    _, lab = _components(n, adj[both, 0], adj[both, 1])
    ids = np.nonzero(mask)[0]
    if len(ids) == 0:
        return mask
    counts = np.bincount(lab[ids])
    keep_label = int(np.argmax(counts))
    out = mask & (lab == keep_label)
    # enclosed non-tooth islands are covered by the segmentation's own hole-fill triangles
    # (carried through unchanged), so they are not absorbed here.
    return out


def chain_loops(edges: np.ndarray) -> list[list[int]]:
    """Chain undirected edges into closed vertex loops."""
    graph: dict[int, list[int]] = defaultdict(list)
    for u, v in edges:
        graph[int(u)].append(int(v))
        graph[int(v)].append(int(u))
    used: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for start in list(graph):
        for nxt in graph[start]:
            key = (min(start, nxt), max(start, nxt))
            if key in used:
                continue
            loop = [start]
            cur = nxt
            used.add(key)
            while cur != start:
                loop.append(cur)
                options = [w for w in graph[cur] if (min(cur, w), max(cur, w)) not in used]
                if not options:
                    break
                w = options[0]
                used.add((min(cur, w), max(cur, w)))
                cur = w
            if cur == start and len(loop) >= 6:
                loops.append(loop)
    return loops


def boundary_loops(src: SourceIndex, mask: np.ndarray) -> list[np.ndarray]:
    """Closed vertex loops of the face set (ordered source vertex ids), longest first."""
    adj = src.adjacency
    cross = mask[adj[:, 0]] != mask[adj[:, 1]]
    edges = src.adjacency_edges[cross]
    border = src.open_edges[mask[src.open_edge_face]]  # scan border closes margins that run off the scan
    if len(border):
        edges = np.vstack([edges, border])
    loops = chain_loops(edges)
    lengths = [_polyline_length(src.vertices[l]) for l in loops]
    order = np.argsort(lengths)[::-1]
    return [np.asarray(loops[i], dtype=np.int64) for i in order]


# ---- curve utilities --------------------------------------------------------------
def _polyline_length(p: np.ndarray, closed: bool = True) -> float:
    q = np.vstack([p, p[:1]]) if closed else p
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def resample_closed(p: np.ndarray, spacing: float) -> np.ndarray:
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    m = max(24, int(round(total / spacing)))
    t = np.linspace(0, total, m, endpoint=False)
    return np.stack([np.interp(t, cum, q[:, k]) for k in range(3)], axis=1)


def gaussian_lowpass_closed(p: np.ndarray, sigma: float, spacing: float) -> np.ndarray:
    m = len(p)
    total = m * spacing
    freq = np.fft.fftfreq(m, d=1.0 / m)  # integer cycles per perimeter
    w = 2.0 * math.pi * freq / total
    h = np.exp(-0.5 * (w * sigma) ** 2)
    out = np.empty_like(p)
    for k in range(3):
        out[:, k] = np.fft.ifft(np.fft.fft(p[:, k]) * h).real
    return out


def turning_roughness(p: np.ndarray, spacing: float = 0.1) -> float:
    """Mean absolute turning angle (deg) per mm along a closed polyline resampled uniformly."""
    r = resample_closed(p, spacing)
    d = np.roll(r, -1, axis=0) - r
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    cos = np.clip((d * np.roll(d, -1, axis=0)).sum(1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    return float(ang.sum() / _polyline_length(r))


def _closest_on_segments(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    t = ((pts - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18)
    t = np.clip(t, 0.0, 1.0)
    c = a + ab * t[:, None]
    return c, np.linalg.norm(pts - c, axis=1)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---- margin fitting ---------------------------------------------------------------
def fit_margin(
    src: SourceIndex,
    loop: np.ndarray,
    pinned_vertices: np.ndarray,
    params: CervicalParams,
) -> dict[str, Any]:
    """Smooth closed margin on the source surface. Returns the curve and shift statistics."""
    raw = src.vertices[loop]
    base = resample_closed(raw, params.spacing_mm)
    smooth = gaussian_lowpass_closed(base, params.sigma_mm, _polyline_length(base) / len(base))
    proj, _, _ = trimesh.proximity.closest_point(src.mesh, smooth)
    shift = proj - base
    mag = np.linalg.norm(shift, axis=1)
    scale = np.minimum(1.0, params.max_shift_mm / np.maximum(mag, 1e-12))
    shift = shift * scale[:, None]
    if len(pinned_vertices):
        ptree = cKDTree(src.vertices[pinned_vertices])
        dpin, _ = ptree.query(base)
        weight = _smoothstep(dpin / params.pin_ramp_mm)
    else:
        weight = np.ones(len(base))
    curve = base + shift * weight[:, None]
    curve, _, _ = trimesh.proximity.closest_point(src.mesh, curve)
    return {
        "curve": curve,
        "resampled_loop": base,
        "shift_mm": np.linalg.norm(curve - base, axis=1),
        "pin_weight": weight,
    }


# ---- signed field + exact iso-line cut -------------------------------------------
def signed_field(
    src: SourceIndex,
    curve: np.ndarray,
    mask: np.ndarray,
    band: float,
    trust_mm: float,
    blocked_vertices: np.ndarray | None = None,
) -> np.ndarray:
    n = len(src.vertices)
    # vertex label from faces: inside only if every incident face is tooth
    face_in = mask[src.faces]
    count_in = np.zeros(n, dtype=np.int64)
    count_all = np.zeros(n, dtype=np.int64)
    for k in range(3):
        np.add.at(count_in, src.faces[:, k], mask.astype(np.int64))
        np.add.at(count_all, src.faces[:, k], 1)
    base_sign = np.where(count_in == count_all, 1.0, np.where(count_in == 0, -1.0, 0.0))
    ctree = cKDTree(curve)
    dist0, near = ctree.query(src.vertices)
    cand = np.nonzero(dist0 < band + 0.3)[0]
    pts = src.vertices[cand]
    j = near[cand]
    m = len(curve)
    best_c = np.empty_like(pts)
    best_d = np.full(len(pts), np.inf)
    best_t = np.zeros_like(pts)
    for off in (-1, 0):
        a = curve[(j + off) % m]
        b = curve[(j + off + 1) % m]
        c, d = _closest_on_segments(pts, a, b)
        better = d < best_d
        best_c[better], best_d[better] = c[better], d[better]
        tv = (b - a)[better]
        best_t[better] = tv / (np.linalg.norm(tv, axis=1, keepdims=True) + 1e-12)
    normal = src.vertex_normals[src.tree.query(best_c)[1]]
    n_out = np.cross(best_t, normal)
    n_out /= np.linalg.norm(n_out, axis=1, keepdims=True) + 1e-12
    side = np.sign(((pts - best_c) * n_out).sum(1))
    side[side == 0] = 1.0
    # Orientation: pick the handedness that agrees with the segmented labels near the margin.
    labeled = base_sign[cand] != 0
    handed = 1.0 if float((side[labeled] * base_sign[cand][labeled]).sum()) >= 0 else -1.0
    lab_sign = np.where(count_in > 0, 1.0, -1.0)  # mixed vertices far from the margin = hole rims, keep
    f = lab_sign * (band * 2.0)
    geometric = handed * side * best_d
    # Far from the margin the segmentation label is authoritative (sign from a nearest-segment
    # test is unreliable around concave corners); only the narrow zone around the original
    # margin is decided geometrically.
    use_label = best_d > trust_mm
    f[cand] = np.where(use_label, lab_sign[cand] * np.maximum(best_d, 1e-3), geometric)
    # Exact zeros (pinned contact vertices lie on the margin) would create coincident duplicate
    # cut vertices; resolve the tie deterministically to the tooth side.
    f[np.abs(f) < ZERO_SNAP_MM] = ZERO_SNAP_MM
    if blocked_vertices is not None and blocked_vertices.any():
        # never claim the interior of a neighbouring tooth (exclusive ownership of faces)
        f[blocked_vertices] = -np.maximum(np.abs(f[blocked_vertices]), ZERO_SNAP_MM)
    return f


def cut_by_field(
    src: SourceIndex, f: np.ndarray, face_domain: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact iso-line cut of the source faces in ``face_domain`` at f=0 keeping f>0.

    Returns (vertices, faces, source_face_id_per_face). New vertices lie on source edges.
    """
    V = src.vertices
    F = src.faces
    ids = np.nonzero(face_domain)[0]
    fv = f[F[ids]]
    inside = fv > 0.0
    n_in = inside.sum(1)
    new_vertices: list[np.ndarray] = []
    edge_vertex: dict[tuple[int, int], int] = {}
    nv = len(V)

    def cut_vertex(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        got = edge_vertex.get(key)
        if got is not None:
            return got
        fa, fb = f[a], f[b]
        t = fa / (fa - fb)
        p = V[a] + (V[b] - V[a]) * t
        idx = nv + len(new_vertices)
        new_vertices.append(p)
        edge_vertex[key] = idx
        return idx

    out_faces: list[tuple[int, int, int]] = []
    out_src: list[int] = []
    full = ids[n_in == 3]
    out_faces.extend(map(tuple, F[full].tolist()))
    out_src.extend(full.tolist())
    for fid in ids[(n_in == 1) | (n_in == 2)]:
        tri = F[fid]
        ins = f[tri] > 0.0
        if ins.sum() == 1:
            k = int(np.nonzero(ins)[0][0])
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            out_faces.append((int(a), cut_vertex(int(a), int(b)), cut_vertex(int(a), int(c))))
            out_src.append(int(fid))
        else:
            k = int(np.nonzero(~ins)[0][0])
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]  # a outside; b, c inside
            pab, pac = cut_vertex(int(a), int(b)), cut_vertex(int(a), int(c))
            out_faces.append((int(b), int(c), pac))
            out_faces.append((int(b), pac, pab))
            out_src.extend([int(fid), int(fid)])
    verts = np.vstack([V, np.asarray(new_vertices)]) if new_vertices else V.copy()
    faces = np.asarray(out_faces, dtype=np.int64).reshape(-1, 3)
    return verts, faces, np.asarray(out_src, dtype=np.int64)


def _compact(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    used, inv = np.unique(faces, return_inverse=True)
    return verts[used], inv.reshape(-1, 3), used


def _largest_component(faces: np.ndarray, n_verts: int) -> np.ndarray:
    a = np.concatenate([faces[:, 0], faces[:, 1]])
    b = np.concatenate([faces[:, 1], faces[:, 2]])
    _, lab = _components(n_verts, a, b)
    face_lab = lab[faces[:, 0]]
    counts = np.bincount(face_lab)
    return face_lab == int(np.argmax(counts))


def fill_small_holes(
    vertices: np.ndarray, faces: np.ndarray, max_length_mm: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Optionally close short secondary loops; disabled by default for scan-derived crowns.

    A centroid fan can create intersections on a concave or non-planar loop. With a non-positive
    limit, every secondary boundary is preserved explicitly instead of inventing closure faces.
    """
    if max_length_mm <= 0:
        return vertices, faces, 0
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    uniq, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    loops = chain_loops(uniq[counts == 1])
    if len(loops) <= 1:
        return vertices, faces, 0
    directed = {(int(a), int(b)) for tri in faces for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    longest = max(range(len(loops)), key=lambda i: _polyline_length(vertices[loops[i]]))
    new_v: list[np.ndarray] = []
    new_f: list[tuple[int, int, int]] = []
    filled = 0
    for i, loop in enumerate(loops):
        if i == longest or _polyline_length(vertices[loop]) > max_length_mm:
            continue
        # orient so that loop edges run opposite to the incident faces' directed edges
        fwd = sum((loop[k], loop[(k + 1) % len(loop)]) in directed for k in range(len(loop)))
        ring = loop if fwd < len(loop) / 2 else loop[::-1]
        c = vertices[ring].mean(0)
        ci_ = len(vertices) + len(new_v)
        new_v.append(c)
        for k in range(len(ring)):
            new_f.append((ci_, ring[k], ring[(k + 1) % len(ring)]))
        filled += 1
    if not filled:
        return vertices, faces, 0
    return np.vstack([vertices, np.asarray(new_v)]), np.vstack([faces, np.asarray(new_f, dtype=np.int64)]), filled


# ---- per-tooth driver -------------------------------------------------------------
def rebuild_tooth_interface(
    src: SourceIndex,
    tooth_mask: np.ndarray,
    other_owner: np.ndarray,
    params: CervicalParams,
    extra_faces: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Rebuild one tooth's cervical interface. ``other_owner`` is True where another tooth lives."""
    mask = clean_mask(src, tooth_mask, params)
    loops = boundary_loops(src, mask)
    if not loops:
        return None
    loop = loops[0]
    # pinned loop vertices: touch a face owned by another tooth (interdental contact)
    vf = src.mesh.vertex_faces[loop]
    touch = np.zeros(len(loop), dtype=bool)
    for k in range(vf.shape[1]):
        col = vf[:, k]
        valid = col >= 0
        touch[valid] |= other_owner[col[valid]]
    pinned = loop[touch] if params.pin_contacts else loop[:0]
    # where the margin runs along the scan's own border it cannot move (nothing beyond it)
    pinned = np.unique(np.concatenate([pinned, loop[src.open_vertices[loop]]]))
    margin = fit_margin(src, loop, pinned, params)
    count_other = np.zeros(len(src.vertices), dtype=np.int64)
    count_all = np.zeros(len(src.vertices), dtype=np.int64)
    for k in range(3):
        np.add.at(count_other, src.faces[:, k], other_owner.astype(np.int64))
        np.add.at(count_all, src.faces[:, k], 1)
    blocked = count_other == count_all
    f = signed_field(src, margin["curve"], mask, params.band_mm, params.max_shift_mm + 0.2,
                     blocked if params.block_neighbour_interior else None)
    # domain: tooth-mask faces plus faces in the collar band
    near_band = np.abs(f) < params.band_mm
    band_faces = near_band[src.faces].any(1)
    domain = mask | band_faces
    verts, faces, face_src = cut_by_field(src, f, domain)
    if extra_faces is not None and len(extra_faces):
        # segmentation hole-fill triangles: kept unchanged when fully inside the tooth side
        inside = (f[extra_faces] > 0.0).all(1)
        # an extra that now overlaps real source faces (edge already shared by two) is redundant
        e_all = np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        )
        ekeys, ecount = np.unique(e_all[:, 0] * (len(verts) + 1) + e_all[:, 1], return_counts=True)
        for i in np.nonzero(inside)[0]:
            tri = extra_faces[i]
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                u_, v_ = sorted((int(tri[a_]), int(tri[b_])))
                k = np.searchsorted(ekeys, u_ * (len(verts) + 1) + v_)
                if k < len(ekeys) and ekeys[k] == u_ * (len(verts) + 1) + v_ and ecount[k] >= 2:
                    inside[i] = False
                    break
        faces = np.vstack([faces, extra_faces[inside]])
        face_src = np.concatenate([face_src, np.full(int(inside.sum()), -1, dtype=np.int64)])
    keep = _largest_component(faces, len(verts)) if len(faces) else np.zeros(0, bool)
    faces, face_src = faces[keep], face_src[keep]
    verts, faces, holes_filled = fill_small_holes(verts, faces, params.small_hole_mm)
    face_src = np.concatenate([face_src, np.full(len(faces) - len(face_src), -2, dtype=np.int64)])
    v2, f2, used = _compact(verts, faces)
    return {
        "vertices": v2,
        "faces": f2,
        "source_face_ids": face_src,
        "source_vertex_ids": used,
        "original_mask": tooth_mask,
        "clean_mask": mask,
        "loop": loop,
        "pinned_count": int(touch.sum()),
        "margin": margin,
        "field": f,
        "mask_edits": {
            "absorbed_island_faces": int(mask.sum() - (mask & tooth_mask).sum()),
            "small_holes_filled": holes_filled,
            "dropped_fragment_faces": int((tooth_mask & ~mask).sum()),
        },
    }


# ---- metrics ----------------------------------------------------------------------
def _boundary_polyline(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, int]:
    edges = trimesh.Trimesh(vertices, faces, process=False).edges_sorted
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    loops = chain_loops(uniq[counts == 1])
    if not loops:
        return np.zeros((0, 3)), 0
    longest = max(loops, key=lambda l: _polyline_length(vertices[l]))
    return vertices[longest], len(loops)


def tooth_metrics(
    src: SourceIndex,
    original_vertices: np.ndarray,
    original_faces: np.ndarray,
    result: dict[str, Any],
    params: CervicalParams,
) -> dict[str, Any]:
    nv, nf = result["vertices"], result["faces"]
    mesh = trimesh.Trimesh(nv, nf, process=False)
    old_loop = src.vertices[result["loop"]]
    new_loop, n_boundary_loops = _boundary_polyline(nv, nf)
    # boundary displacement: original margin vertices -> new margin polyline
    dense = resample_closed(new_loop, 0.02) if len(new_loop) >= 3 else new_loop
    disp = cKDTree(dense).query(old_loop)[0] if len(dense) else np.zeros(1)
    # collar: vertices whose tooth membership changed
    f = result["field"]
    band = params.band_mm
    outside = np.abs(f[result["source_vertex_ids"][result["source_vertex_ids"] < len(src.vertices)]]) >= band
    # tooth-surface deviation outside the collar: original vertices far from the margin
    margin_tree = cKDTree(result["margin"]["curve"])
    ov_far = original_vertices[margin_tree.query(original_vertices)[0] >= band]
    dev_far = cKDTree(nv).query(ov_far)[0] if len(ov_far) else np.zeros(1)
    # new vertices must lie on the source surface
    on_src = trimesh.proximity.closest_point(src.mesh, nv[:: max(1, len(nv) // 800)])[1]
    old_area = trimesh.Trimesh(original_vertices, original_faces, process=False).area
    changed_area = abs(mesh.area - old_area)
    collar_len = max(_polyline_length(new_loop), 1e-9)
    nonmanifold = int((np.unique(mesh.edges_sorted, axis=0, return_counts=True)[1] > 2).sum())
    comps = len(trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(nf))))
    return {
        "faces_before": int(len(original_faces)),
        "faces_after": int(len(nf)),
        "margin_length_mm_before": round(_polyline_length(old_loop), 3),
        "margin_length_mm_after": round(_polyline_length(new_loop), 3),
        "margin_roughness_deg_per_mm_before": round(turning_roughness(old_loop), 2),
        "margin_roughness_deg_per_mm_after": round(turning_roughness(new_loop), 2),
        "boundary_displacement_mean_mm": round(float(disp.mean()), 4),
        "boundary_displacement_max_mm": round(float(disp.max()), 4),
        "collar_width_mean_mm": round(float(changed_area / collar_len), 4),
        "tooth_deviation_outside_collar_max_mm": round(float(dev_far.max()), 8),
        "tooth_deviation_outside_collar_mean_mm": round(float(dev_far.mean()), 8),
        "new_vertex_distance_to_source_max_mm": round(float(on_src.max()), 8),
        "boundary_loops": int(n_boundary_loops),
        "connected_components": int(comps),
        "non_manifold_edges": nonmanifold,
        "pinned_margin_vertices": int(result["pinned_count"]),
        "mask_edits": result["mask_edits"],
    }


# ---- whole-arch driver ------------------------------------------------------------
def sha256_array(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def rebuild_arch(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    teeth: list[dict[str, Any]],
    *,
    source_sha256: str,
    parent_artifact: str,
    params: CervicalParams | None = None,
) -> dict[str, Any]:
    """Rebuild the cervical interface of every tooth instance of an arch.

    ``teeth`` items: {tooth_ref, vertices, faces}. Instances that cannot be mapped exactly onto
    the source scan are skipped (fail closed), never approximated.
    """
    params = params or CervicalParams()
    tracemalloc.start()
    t0 = time.perf_counter()
    src = SourceIndex(source_vertices, source_faces)
    masks: dict[str, np.ndarray] = {}
    owner = np.full(len(src.faces), -1, dtype=np.int64)
    skipped: list[dict[str, str]] = []
    extras: dict[str, np.ndarray] = {}
    owner_of: dict[str, int] = {}
    for i, tooth in enumerate(teeth):
        tv = np.asarray(tooth["vertices"], dtype=np.float64)
        tf = np.asarray(tooth["faces"], dtype=np.int64)
        vid = src.map_vertices(tv)
        if vid is None:
            skipped.append({"tooth_ref": tooth["tooth_ref"], "reason": "vertices_not_on_source"})
            continue
        fid, matched = src.source_face_ids(vid, tf)
        if (~matched).sum() > max(8, int(0.01 * len(tf))):
            skipped.append({"tooth_ref": tooth["tooth_ref"], "reason": "not_exact_source_subset"})
            continue
        extras[tooth["tooth_ref"]] = vid[tf[~matched]]
        m = np.zeros(len(src.faces), dtype=bool)
        m[fid] = True
        masks[tooth["tooth_ref"]] = m
        owner[fid] = i
        owner_of[tooth["tooth_ref"]] = i
    results: dict[str, Any] = {}
    for i, tooth in enumerate(teeth):
        ref = tooth["tooth_ref"]
        if ref not in masks:
            continue
        other = (owner >= 0) & (owner != i)
        res = rebuild_tooth_interface(src, masks[ref], other, params, extras.get(ref))
        if res is None:
            skipped.append({"tooth_ref": ref, "reason": "no_gingival_neighbour_in_source_scan"})
            continue
        res["metrics"] = tooth_metrics(
            src, np.asarray(tooth["vertices"], float), np.asarray(tooth["faces"], np.int64), res, params
        )
        results[ref] = res
    for ref, res in results.items():
        fs = res["source_face_ids"]
        fs = fs[fs >= 0]
        res["metrics"]["neighbour_faces_straddled"] = int(((owner[fs] >= 0) & (owner[fs] != owner_of[ref])).sum())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime = time.perf_counter() - t0
    provenance = {
        "algorithm": ALGORITHM,
        "algorithm_version": ALGORITHM_VERSION,
        "truth_class": TRUTH_CLASS,
        "presentation_only": True,
        "clinical_geometry": False,
        "source_sha256": source_sha256,
        "parent_artifact": parent_artifact,
        "parameters": asdict(params),
        "deterministic": True,
        "libraries": {"numpy": np.__version__, "trimesh": trimesh.__version__},
        "skipped": skipped,
        "runtime_s": round(runtime, 3),
        "peak_python_alloc_mb": round(peak / 1e6, 1),
    }
    for ref, res in results.items():
        provenance.setdefault("output_sha256", {})[ref] = sha256_array(res["vertices"], res["faces"])
    return {"teeth": results, "provenance": provenance, "source_index": src}
