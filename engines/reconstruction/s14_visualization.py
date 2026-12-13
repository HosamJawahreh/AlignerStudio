"""Identical-angle visual evidence for S14 source and fitted surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from engines.reconstruction.s14_models import S14ArchInput, S14ArchResult, S14Surface

_TOOTH_COLOR = "#e7dfca"
_GINGIVA_COLOR = "#d96f80"
_UNCERTAIN_COLOR = "#8f969c"


def _sample_faces(faces: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if len(faces) <= limit:
        return faces
    ids = np.random.default_rng(seed).choice(len(faces), limit, replace=False)
    return faces[np.sort(ids)]


def _draw(
    axis: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    color: str,
    seed: int,
    face_limit: int = 18000,
    alpha: float = 1.0,
) -> None:
    if not len(faces):
        return
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    sample = _sample_faces(np.asarray(faces, dtype=np.int64), face_limit, seed)
    triangles = np.asarray(vertices, dtype=np.float64)[sample]
    collection = Poly3DCollection(
        triangles,
        facecolor=color,
        edgecolor="none",
        linewidth=0.0,
        alpha=alpha,
        antialiased=False,
    )
    axis.add_collection3d(collection)


def _draw_surface(
    axis: Any,
    surface: S14Surface,
    *,
    color: str,
    seed: int,
    face_limit: int = 18000,
) -> None:
    _draw(
        axis,
        surface.vertices,
        surface.faces,
        color=color,
        seed=seed,
        face_limit=face_limit,
    )


def _configure_axis(
    axis: Any,
    bounds: np.ndarray,
    *,
    elevation: float,
    azimuth: float,
) -> None:
    low, high = bounds
    center = (low + high) * 0.5
    half_span = max(float(np.max(high - low)) * 0.55, 1.0)
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(center[2] - half_span, center[2] + half_span)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_axis_off()


def _render(
    destination: Path,
    draw_fn: Any,
    bounds: np.ndarray,
    *,
    title: str,
    elevation: float,
    azimuth: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 8), facecolor="#5c5c5c")
    axis = figure.add_subplot(111, projection="3d", facecolor="#5c5c5c")
    draw_fn(axis)
    _configure_axis(axis, bounds, elevation=elevation, azimuth=azimuth)
    figure.suptitle(title, color="white", fontsize=12)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=120, facecolor=figure.get_facecolor())
    plt.close(figure)


def _combined_bounds(original_paths: dict[str, Path]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    bounds: dict[str, np.ndarray] = {}
    all_bounds: list[np.ndarray] = []
    for arch, path in original_paths.items():
        mesh = trimesh.load(str(path), force="mesh", process=False)
        arch_bounds = np.asarray(mesh.bounds, dtype=np.float64)
        bounds[arch] = arch_bounds
        all_bounds.append(arch_bounds)
    return bounds, np.stack(
        (np.min(np.stack(all_bounds)[:, 0], axis=0), np.max(np.stack(all_bounds)[:, 1], axis=0))
    )


def render_s14_comparisons(
    *,
    run_root: Path,
    arches: dict[str, S14ArchInput],
    results: dict[str, S14ArchResult],
    original_paths: dict[str, Path],
) -> dict[str, Any]:
    """Render source, S13, S14, region, combined, and cervical-boundary views."""
    renders = Path(run_root) / "renders"
    arch_bounds, combined_bounds = _combined_bounds(original_paths)
    elevation = 16.0
    azimuth = -90.0
    paths: list[Path] = []

    def original_scene(axis: Any) -> None:
        for index, arch in enumerate(("upper", "lower")):
            mesh = trimesh.load(str(original_paths[arch]), force="mesh", process=False)
            _draw(
                axis,
                np.asarray(mesh.vertices),
                np.asarray(mesh.faces),
                color="#d5d3cf",
                seed=1700 + index,
            )

    paths.append(renders / "original_combined.png")
    _render(
        paths[-1],
        original_scene,
        combined_bounds,
        title="Original source scans — unchanged, patient coordinate frame",
        elevation=elevation,
        azimuth=azimuth,
    )

    def s13_scene(axis: Any) -> None:
        for arch_index, arch in enumerate(("upper", "lower")):
            source = arches[arch]
            for tooth_index, tooth in enumerate(source.teeth):
                _draw(
                    axis,
                    tooth.surface.vertices,
                    tooth.surface.faces,
                    color=_TOOTH_COLOR,
                    seed=1800 + arch_index * 100 + tooth_index,
                )
            _draw(
                axis,
                source.gingiva.vertices,
                source.gingiva.faces,
                color=_GINGIVA_COLOR,
                seed=1900 + arch_index,
            )
            _draw(
                axis,
                source.uncertain.vertices,
                source.uncertain.faces,
                color=_UNCERTAIN_COLOR,
                seed=2000 + arch_index,
                alpha=0.7,
            )

    paths.append(renders / "s13_extraction.png")
    _render(
        paths[-1],
        s13_scene,
        combined_bounds,
        title="S13 source-constrained extraction — measured data and unresolved regions",
        elevation=elevation,
        azimuth=azimuth,
    )

    def draw_arch(axis: Any, arch: str) -> None:
        result = results[arch]
        for index, tooth in enumerate(result.teeth):
            _draw_surface(axis, tooth.surface, color=_TOOTH_COLOR, seed=2100 + index)
        _draw_surface(axis, result.gingiva, color=_GINGIVA_COLOR, seed=2200)

    for arch in ("upper", "lower"):
        paths.append(renders / f"s14_{arch}.png")
        _render(
            paths[-1],
            lambda axis, arch=arch: draw_arch(axis, arch),
            arch_bounds[arch],
            title=f"S14 {arch} — fitted from patient measurements; experimental",
            elevation=elevation,
            azimuth=azimuth,
        )

    paths.append(renders / "s14_combined.png")
    _render(
        paths[-1],
        lambda axis: (draw_arch(axis, "upper"), draw_arch(axis, "lower")),
        combined_bounds,
        title="S14 upper + lower — same patient coordinate system; experimental",
        elevation=elevation,
        azimuth=azimuth,
    )

    paths.append(renders / "s14_gingiva_only.png")
    _render(
        paths[-1],
        lambda axis: (
            _draw_surface(axis, results["upper"].gingiva, color=_GINGIVA_COLOR, seed=2300),
            _draw_surface(axis, results["lower"].gingiva, color=_GINGIVA_COLOR, seed=2301),
        ),
        combined_bounds,
        title="S14 gingiva only — no hidden roots or unsupported anatomy",
        elevation=elevation,
        azimuth=azimuth,
    )
    paths.append(renders / "s14_teeth_only.png")

    def teeth_only(axis: Any) -> None:
        for arch_index, arch in enumerate(("upper", "lower")):
            for index, tooth in enumerate(results[arch].teeth):
                _draw_surface(
                    axis,
                    tooth.surface,
                    color=_TOOTH_COLOR,
                    seed=2400 + arch_index * 100 + index,
                )

    _render(
        paths[-1],
        teeth_only,
        combined_bounds,
        title="S14 patient-specific teeth only — original tooth identities retained",
        elevation=elevation,
        azimuth=azimuth,
    )

    for arch in ("upper", "lower"):
        result = results[arch]
        edge_points = np.concatenate(
            [
                tooth.surface.vertices[tooth.surface.cervical_boundary_edges].reshape(-1, 3)
                for tooth in result.teeth
                if len(tooth.surface.cervical_boundary_edges)
            ],
            axis=0,
        )
        low, high = edge_points.min(axis=0), edge_points.max(axis=0)
        margin = max(float(np.max(high - low)) * 0.35, 1.0)
        close_bounds = np.stack((low - margin, high + margin))

        def boundary_scene(axis: Any, arch: str = arch) -> None:
            draw_arch(axis, arch)
            for tooth in results[arch].teeth:
                edges = tooth.surface.cervical_boundary_edges
                if not len(edges):
                    continue
                segments = tooth.surface.vertices[edges]
                selected = segments[:: max(1, len(segments) // 2500)]
                for segment in selected:
                    axis.plot(
                        segment[:, 0],
                        segment[:, 1],
                        segment[:, 2],
                        color="#ffd34e",
                        linewidth=0.8,
                    )

        paths.append(renders / f"s14_boundary_{arch}.png")
        _render(
            paths[-1],
            boundary_scene,
            close_bounds,
            title=f"S14 {arch} cervical constraints — yellow curves are persisted boundaries",
            elevation=elevation,
            azimuth=azimuth,
        )

    return {
        path.name: {
            "path": f"renders/{path.name}",
            "bytes": path.stat().st_size,
            "camera": {"elevation_deg": elevation, "azimuth_deg": azimuth},
        }
        for path in paths
    }
