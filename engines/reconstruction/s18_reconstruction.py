"""S18 multi-approach dental reconstruction benchmark (experimental).

Genuinely different geometric ideas — not gingival-wall parameter variants.
Does not modify originals or Screen 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull, Delaunay, cKDTree

METHOD = "s18_multi_approach_benchmark"
METHOD_VERSION = "1.0.0"


class S18Error(ValueError):
    """Raised when an S18 approach cannot produce a usable mesh."""


@dataclass
class MeshResult:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    status: str
    metrics: dict[str, Any]
    estimated: bool = False
    note: str = ""


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise S18Error("degenerate vector")
    return v / n


def arch_frame(points: np.ndarray) -> dict[str, np.ndarray]:
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    occlusal = axes[2].copy()
    tangent = _unit(axes[0] - occlusal * float(np.dot(axes[0], occlusal)))
    across = _unit(np.cross(occlusal, tangent))
    return {"center": center, "occlusal": occlusal, "apical": -occlusal, "tangent": tangent, "across": across}


def subsample(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(points) <= n:
        return np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    return np.asarray(points[rng.choice(len(points), size=n, replace=False)], dtype=np.float64)


def holdout_split(points: np.ndarray, hold_frac: float = 0.2, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = rng.random(len(points)) < hold_frac
    if not np.any(mask) or not np.any(~mask):
        mask[::5] = True
        mask[0] = False
    return points[~mask], points[mask]


def estimate_normals(points: np.ndarray, k: int = 30) -> np.ndarray:
    tree = cKDTree(points)
    normals = np.zeros_like(points)
    for i, p in enumerate(points):
        _, idx = tree.query(p, k=min(k, len(points)))
        nbr = points[idx] - p
        _, _, vt = np.linalg.svd(nbr, full_matrices=False)
        normals[i] = vt[-1]
    # Orient roughly toward centroid of sample.
    center = points.mean(axis=0)
    flip = np.sum(normals * (center - points), axis=1) > 0
    normals[flip] *= -1
    return normals


def mesh_metrics(vertices: np.ndarray, faces: np.ndarray, held_out: np.ndarray | None = None, fit: np.ndarray | None = None) -> dict[str, Any]:
    edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    areas = 0.5 * np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    degen = int(np.count_nonzero(areas < 1e-10))
    out: dict[str, Any] = {
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "degenerate_triangles": degen,
        "connected_components": _component_count(faces, len(vertices)),
    }
    if held_out is not None and len(held_out) and len(vertices):
        d, _ = cKDTree(vertices).query(held_out, k=1)
        out["held_out_vertex_distance_mm"] = {
            "rmse": float(np.sqrt(np.mean(d**2))),
            "p95": float(np.percentile(d, 95)),
            "max": float(np.max(d)),
        }
    if fit is not None and len(fit) and len(vertices):
        d, _ = cKDTree(vertices).query(fit, k=1)
        out["fit_vertex_distance_mm"] = float(np.sqrt(np.mean(d**2)))
    try:
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.array(vertices, copy=True)),
            o3d.utility.Vector3iVector(np.array(faces, dtype=np.int32, copy=True)),
        )
        inter = np.asarray(mesh.get_self_intersecting_triangles())
        out["self_intersection_triangle_pairs"] = int(len(inter))
    except Exception:
        out["self_intersection_triangle_pairs"] = None
    return out


def _component_count(faces: np.ndarray, n_vertices: int) -> int:
    if len(faces) == 0:
        return 0
    parent = np.arange(n_vertices)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        parent[rb] = ra
        parent[rc] = ra
    used = np.unique(faces)
    return int(len({find(int(i)) for i in used}))


def _o3d_mesh_to_numpy(mesh) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)


def poisson_from_points(points: np.ndarray, depth: int = 8, density_q: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    normals = estimate_normals(points)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.array(points, copy=True))
    cloud.normals = o3d.utility.Vector3dVector(np.array(normals, copy=True))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, density_q))
    v, f = _o3d_mesh_to_numpy(mesh)
    if len(f) < 20:
        raise S18Error("poisson collapsed")
    return v, f


def ball_pivot_from_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    normals = estimate_normals(points)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.array(points, copy=True))
    cloud.normals = o3d.utility.Vector3dVector(np.array(normals, copy=True))
    dists = cloud.compute_nearest_neighbor_distance()
    mean = float(np.mean(dists)) if len(dists) else 0.5
    radii = o3d.utility.DoubleVector([mean * r for r in (0.8, 1.2, 1.8, 2.5)])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(cloud, radii)
    v, f = _o3d_mesh_to_numpy(mesh)
    if len(f) < 20:
        raise S18Error("ball pivoting collapsed")
    return v, f


def alpha_shape_from_points(points: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.array(points, copy=True))
    if alpha is None:
        tree = cKDTree(points)
        nn = tree.query(points, k=2)[0][:, 1]
        alpha = float(np.percentile(nn, 80) * 8.0)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(cloud, alpha)
    v, f = _o3d_mesh_to_numpy(mesh)
    if len(f) < 20:
        raise S18Error("alpha shape collapsed")
    return v, f


def vtk_implicit_from_points(points: np.ndarray, sample_spacing: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """VTK Gaussian splatter + Flying Edges (requires a working vtkmodules import)."""
    try:
        import vtk
        from vtk.util import numpy_support
    except Exception as exc:  # noqa: BLE001
        raise S18Error(f"vtk unavailable in this interpreter: {exc}") from exc

    pts = vtk.vtkPoints()
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True)
    arr.SetNumberOfComponents(3)
    pts.SetData(arr)
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    splat = vtk.vtkGaussianSplatter()
    splat.SetInputData(poly)
    splat.SetSampleDimensions(96, 96, 64)
    splat.SetRadius(0.045)
    splat.ScalarWarpingOff()
    splat.Update()
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputConnection(splat.GetOutputPort())
    contour.SetValue(0, 0.12)
    contour.Update()
    out = contour.GetOutput()
    if out.GetNumberOfPoints() < 50 or out.GetNumberOfCells() < 20:
        raise S18Error("vtk implicit empty")
    v = numpy_support.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    faces = []
    cells = out.GetPolys()
    cells.InitTraversal()
    id_list = vtk.vtkIdList()
    while cells.GetNextCell(id_list):
        if id_list.GetNumberOfIds() == 3:
            faces.append((id_list.GetId(0), id_list.GetId(1), id_list.GetId(2)))
    f = np.asarray(faces, dtype=np.int64)
    if len(f) < 20:
        raise S18Error("vtk implicit no triangles")
    return v, f


def voxel_sdf_from_points(points: np.ndarray, pitch: float = 0.7, band: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    from skimage.measure import marching_cubes

    lo = points.min(axis=0) - 2.0
    hi = points.max(axis=0) + 2.0
    dims = np.maximum(((hi - lo) / pitch).astype(int) + 1, 8)
    # Cap resolution for memory.
    while int(np.prod(dims)) > 2_500_000:
        pitch *= 1.15
        dims = np.maximum(((hi - lo) / pitch).astype(int) + 1, 8)
    xs = lo[0] + np.arange(dims[0]) * pitch
    ys = lo[1] + np.arange(dims[1]) * pitch
    zs = lo[2] + np.arange(dims[2]) * pitch
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    tree = cKDTree(points)
    dist, _ = tree.query(grid, k=1, workers=-1)
    vol = (band - dist.reshape(dims)).astype(np.float32)
    try:
        verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(pitch, pitch, pitch))
    except Exception as exc:
        raise S18Error(f"marching cubes failed: {exc}") from exc
    verts = verts + lo
    if len(faces) < 20:
        raise S18Error("voxel field empty")
    return verts.astype(np.float64), faces.astype(np.int64)


def ocp_nurbs_gingiva(
    gingiva_points: np.ndarray,
    cervical_points: np.ndarray,
    frame: dict[str, np.ndarray],
    nu: int = 48,
    nv: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Approach B: anatomical parametric B-spline surface (Open CASCADE / OCP)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TopLoc import TopLoc_Location

    samples = np.vstack((subsample(gingiva_points, 8000, 3), subsample(cervical_points, 2000, 4)))
    rel = samples - frame["center"]
    u = np.arctan2(rel @ frame["across"], rel @ frame["tangent"])
    # Across: signed distance in across/occlusal plane projected radially.
    radial = rel - frame["occlusal"] * (rel @ frame["occlusal"])[:, None]
    rlen = np.linalg.norm(radial, axis=1)
    rhat = radial / np.maximum(rlen, 1e-8)[:, None]
    v = rlen  # radial extent
    # Fit positions with nearest measured samples on a regular (u,v) grid.
    u_edges = np.linspace(-np.pi, np.pi, nu + 1)
    v_min, v_max = float(np.percentile(v, 5)), float(np.percentile(v, 95))
    v_vals = np.linspace(v_min, v_max, nv)
    # Apical offset grows toward outer radius so the surface is a real 2D sheet.
    arr = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        umid = 0.5 * (u_edges[i] + u_edges[i + 1])
        for j, vv in enumerate(v_vals):
            # Seed from polar construction then snap to nearest measured points.
            direction = np.cos(umid) * frame["tangent"] + np.sin(umid) * frame["across"]
            seed = frame["center"] + direction * vv + frame["apical"] * (0.4 + 1.8 * (j / max(nv - 1, 1)))
            # Local measured neighborhood in angle/radius.
            ang_diff = np.abs(((u - umid + np.pi) % (2 * np.pi)) - np.pi)
            mask = (ang_diff < (2 * np.pi / nu) * 1.8) & (np.abs(v - vv) < (v_max - v_min) / nv * 2.5)
            if np.count_nonzero(mask) >= 4:
                pt = np.median(samples[mask], axis=0)
            else:
                d = ang_diff * 8.0 + np.abs(v - vv)
                pt = samples[int(np.argmin(d))]
                pt = 0.65 * pt + 0.35 * seed
            arr.SetValue(i + 1, j + 1, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))
    builder = GeomAPI_PointsToBSplineSurface(arr, 3, 8, GeomAbs_Shape.GeomAbs_C2, 1e-2)
    surf = builder.Surface()
    face = BRepBuilderAPI_MakeFace(surf, 1e-6).Face()
    BRepMesh_IncrementalMesh(face, 0.45)
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or tri.NbTriangles() < 20:
        raise S18Error("OCP NURBS tessellation empty")
    trsf = loc.Transformation()
    verts = []
    for i in range(1, tri.NbNodes() + 1):
        p = tri.Node(i).Transformed(trsf)
        verts.append((p.X(), p.Y(), p.Z()))
    faces = []
    for i in range(1, tri.NbTriangles() + 1):
        a, b, c = tri.Triangle(i).Get()
        faces.append((a - 1, b - 1, c - 1))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def constrained_param_triangulation(
    gingiva_points: np.ndarray,
    cervical_points: np.ndarray,
    frame: dict[str, np.ndarray],
    n_fit: int = 7000,
) -> tuple[np.ndarray, np.ndarray]:
    """Approach D: UV-parameter constrained Delaunay + measured height lift."""
    fit = subsample(gingiva_points, n_fit, 5)
    cerv = subsample(cervical_points, min(2500, len(cervical_points)), 6) if len(cervical_points) else np.empty((0, 3))
    samples = np.vstack((fit, cerv)) if len(cerv) else fit
    rel = samples - frame["center"]
    u = np.arctan2(rel @ frame["across"], rel @ frame["tangent"])
    radial = rel - frame["occlusal"] * (rel @ frame["occlusal"])[:, None]
    r = np.linalg.norm(radial, axis=1)
    # Flatten to (u,r) then triangulate; reject huge triangles.
    uv = np.column_stack((u, r / max(float(r.max()), 1e-6)))
    delaunay = Delaunay(uv)
    simplices = delaunay.simplices
    # Cull long edges in UV.
    keep = []
    for tri in simplices:
        pts = uv[tri]
        edges = np.linalg.norm(pts[[1, 2, 0]] - pts, axis=1)
        if float(edges.max()) < 0.35:
            keep.append(tri)
    if len(keep) < 30:
        keep = list(simplices)
    faces = np.asarray(keep, dtype=np.int64)
    return samples.astype(np.float64), faces


def laplacian_fairing(
    vertices: np.ndarray,
    faces: np.ndarray,
    pin_points: np.ndarray,
    iterations: int = 25,
    lam: float = 0.35,
    pin_radius: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Approach E: fair a reconstructed surface while pinning cervical constraints."""
    v = np.array(vertices, dtype=np.float64, copy=True)
    # Build adjacency.
    adj: list[set[int]] = [set() for _ in range(len(v))]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    pin = np.zeros(len(v), dtype=bool)
    if len(pin_points):
        d, _ = cKDTree(pin_points).query(v, k=1)
        pin = d < pin_radius
    free = np.flatnonzero(~pin)
    for _ in range(iterations):
        nxt = v.copy()
        for i in free:
            nbrs = list(adj[i])
            if not nbrs:
                continue
            mean = v[nbrs].mean(axis=0)
            nxt[i] = (1.0 - lam) * v[i] + lam * mean
        v = nxt
    return v, faces


def hybrid_poisson_fair(
    gingiva_points: np.ndarray,
    cervical_points: np.ndarray,
    depth: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Approach F1: Poisson gingiva + cervical-pinned Laplacian fairing."""
    v, f = poisson_from_points(subsample(gingiva_points, 12000, 7), depth=depth)
    return laplacian_fairing(v, f, cervical_points, iterations=18, lam=0.28)


def hybrid_ocp_poisson_teeth_note() -> str:
    return "Poisson teeth + OCP NURBS gingiva (combined at assembly)"


def poisson_tooth(vertices: np.ndarray, faces: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d
    import trimesh

    source = np.asarray(vertices, dtype=np.float64)
    if faces is not None and len(faces):
        normals = np.asarray(trimesh.Trimesh(source, faces, process=False).vertex_normals, dtype=np.float64)
    else:
        normals = estimate_normals(source)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.array(source, copy=True))
    cloud.normals = o3d.utility.Vector3dVector(np.array(normals, copy=True))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.08))
    out_v, out_f = _o3d_mesh_to_numpy(mesh)
    low = source.min(0) - 0.6
    high = source.max(0) + 0.6
    keep = np.all((out_v >= low) & (out_v <= high), axis=1)
    if int(np.count_nonzero(keep)) > 100:
        index = -np.ones(len(out_v), dtype=np.int64)
        index[keep] = np.arange(int(np.count_nonzero(keep)))
        faces_kept = index[out_f]
        valid = np.all(faces_kept >= 0, axis=1)
        out_v = out_v[keep]
        out_f = faces_kept[valid]
    if len(out_f) < 20:
        raise S18Error("poisson tooth collapsed")
    return out_v, out_f


def closed_cervical(tooth_vertices: np.ndarray, gingiva_vertices: np.ndarray, bins: int = 72) -> np.ndarray:
    distances, _ = cKDTree(gingiva_vertices).query(tooth_vertices, k=1)
    cutoff = max(0.55, float(np.percentile(distances, 18)))
    points = tooth_vertices[distances <= cutoff]
    if len(points) < 36:
        points = tooth_vertices[np.argsort(distances)[: max(36, len(tooth_vertices) // 6)]]
    center = points.mean(0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    axis = axes[2].copy()
    if float(np.dot(axis, tooth_vertices.mean(0) - center)) < 0:
        axis = -axis
    helper = np.array((1.0, 0.0, 0.0) if abs(float(axis[0])) < 0.85 else (0.0, 1.0, 0.0))
    x_axis = _unit(np.cross(axis, helper))
    y_axis = np.cross(axis, x_axis)
    local = np.column_stack(((points - center) @ x_axis, (points - center) @ y_axis))
    angles = np.arctan2(local[:, 1], local[:, 0])
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    samples = np.empty((bins, 3), dtype=np.float64)
    filled = np.zeros(bins, dtype=bool)
    for i in range(bins):
        chosen = points[(angles >= edges[i]) & (angles < edges[i + 1])]
        if len(chosen):
            samples[i] = chosen.mean(0)
            filled[i] = True
    if not np.all(filled):
        known = np.flatnonzero(filled)
        if len(known) < 8:
            raise S18Error("cervical too sparse")
        for i in np.flatnonzero(~filled):
            prev = known[known <= i]
            nxt = known[known >= i]
            left = int(prev[-1] if len(prev) else known[-1])
            right = int(nxt[0] if len(nxt) else known[0])
            samples[i] = 0.5 * (samples[left] + samples[right])
    spectrum = np.fft.rfft(samples, axis=0)
    spectrum[5:] = 0
    curve = np.fft.irfft(spectrum, n=bins, axis=0)
    return curve


def run_gingiva_approach(
    name: str,
    fn: Callable[[], tuple[np.ndarray, np.ndarray]],
    fit: np.ndarray,
    held: np.ndarray,
    estimated: bool = False,
    note: str = "",
) -> MeshResult:
    import resource
    import time

    t0 = time.perf_counter()
    try:
        v, f = fn()
        status = "ok"
        err = ""
    except Exception as exc:  # noqa: BLE001 — benchmark must record failures
        status = "failed"
        err = f"{type(exc).__name__}: {exc}"
        v = np.zeros((0, 3), dtype=np.float64)
        f = np.zeros((0, 3), dtype=np.int64)
    runtime = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    metrics: dict[str, Any] = {"runtime_s": runtime, "peak_process_rss_mb": peak, "error": err}
    if status == "ok":
        metrics.update(mesh_metrics(v, f, held_out=held, fit=fit))
    else:
        metrics.update({"vertices": 0, "triangles": 0})
    return MeshResult(name=name, vertices=v, faces=f, status=status, metrics=metrics, estimated=estimated, note=note or err)


def reconstruct_gingiva_suite(
    gingiva_vertices: np.ndarray,
    cervical_points: np.ndarray,
    frame: dict[str, np.ndarray],
) -> list[MeshResult]:
    fit, held = holdout_split(subsample(gingiva_vertices, 12000, 0), 0.2, seed=11)
    results: list[MeshResult] = []

    results.append(
        run_gingiva_approach(
            "poisson",
            lambda: poisson_from_points(fit, depth=8),
            fit,
            held,
            note="Approach A: Screened Poisson implicit from measured gingiva samples",
        )
    )
    results.append(
        run_gingiva_approach(
            "ball_pivot",
            lambda: ball_pivot_from_points(fit),
            fit,
            held,
            note="Approach A variant: Ball Pivoting",
        )
    )
    results.append(
        run_gingiva_approach(
            "alpha_shape",
            lambda: alpha_shape_from_points(fit),
            fit,
            held,
            note="Approach A variant: Alpha shapes",
        )
    )
    results.append(
        run_gingiva_approach(
            "vtk_implicit",
            lambda: vtk_implicit_from_points(fit),
            fit,
            held,
            note="Approach C/VTK: Gaussian splat + Flying Edges",
        )
    )
    results.append(
        run_gingiva_approach(
            "voxel_field",
            lambda: voxel_sdf_from_points(fit, pitch=0.75, band=1.35),
            fit,
            held,
            note="Approach C: voxel band SDF + marching cubes",
        )
    )
    results.append(
        run_gingiva_approach(
            "ocp_nurbs",
            lambda: ocp_nurbs_gingiva(fit, cervical_points, frame),
            fit,
            held,
            estimated=True,
            note="Approach B: OCP B-spline surface from cervical+gingiva grid",
        )
    )
    results.append(
        run_gingiva_approach(
            "constrained_delaunay",
            lambda: constrained_param_triangulation(fit, cervical_points, frame),
            fit,
            held,
            note="Approach D: UV Delaunay with measured samples",
        )
    )
    # Fairing needs a base mesh — use poisson if available.
    poisson = next((r for r in results if r.name == "poisson" and r.status == "ok"), None)

    def _fair() -> tuple[np.ndarray, np.ndarray]:
        if poisson is None:
            v0, f0 = poisson_from_points(fit, depth=8)
        else:
            v0, f0 = poisson.vertices, poisson.faces
        return laplacian_fairing(v0, f0, cervical_points)

    results.append(
        run_gingiva_approach(
            "laplacian_fairing",
            _fair,
            fit,
            held,
            note="Approach E: Poisson base + cervical-pinned Laplacian fairing",
        )
    )
    results.append(
        run_gingiva_approach(
            "hybrid",
            lambda: hybrid_poisson_fair(fit, cervical_points),
            fit,
            held,
            note="Approach F: Poisson + cervical-pinned fairing hybrid",
        )
    )
    # Second hybrid: OCP gingiva already separate; record combination marker.
    return results


def posterior_gap_diagnosis(
    tooth_centroids: np.ndarray,
    gingiva_vertices: np.ndarray,
    frame: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Investigate the posterior open span from measured data (not from wall algorithms)."""
    rel = tooth_centroids - frame["center"]
    u = np.arctan2(rel @ frame["across"], rel @ frame["tangent"])
    i, j = int(np.argmin(u)), int(np.argmax(u))
    gap = float(np.linalg.norm(tooth_centroids[i] - tooth_centroids[j]))
    # Mid-posterior probe: opposite anterior direction at molar radius.
    anterior = frame["tangent"]  # caller may replace
    mid = frame["center"] - anterior * float(np.percentile(np.linalg.norm(rel, axis=1), 70))
    d, _ = cKDTree(gingiva_vertices).query(mid[None, :], k=1)
    # Count measured gingiva behind molar line.
    molar_line = 0.5 * (tooth_centroids[i] + tooth_centroids[j])
    behind = gingiva_vertices[((gingiva_vertices - molar_line) @ (-anterior)) > 0]
    return {
        "end_tooth_pair_indices": [i, j],
        "end_to_end_distance_mm": gap,
        "measured_gingiva_near_mid_posterior_mm": float(d[0]),
        "measured_gingiva_vertices_behind_molar_line": int(len(behind)),
        "interpretation": (
            "scan_coverage_limited_or_missing_tissue"
            if float(d[0]) > 4.0 and len(behind) < 200
            else "measured_tissue_present_near_posterior"
        ),
    }
