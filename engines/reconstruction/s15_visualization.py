"""Full-surface, identical-camera comparison renders for S15."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from engines.reconstruction.s14_models import S14ArchInput
from engines.reconstruction.s15_anatomical_surfaces import S15Arch

_TOOTH_RGB = np.asarray((0.91, 0.88, 0.78), dtype=np.float64)
_GINGIVA_RGB = np.asarray((0.78, 0.28, 0.39), dtype=np.float64)
_UNCERTAIN_RGB = np.asarray((0.50, 0.54, 0.58), dtype=np.float64)
_ELEVATION = 17.0
_AZIMUTH = -90.0


def _face_colors(
    vertices: np.ndarray,
    faces: np.ndarray,
    base_color: np.ndarray,
) -> np.ndarray:
    triangle_points = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    normals = np.cross(
        triangle_points[:, 1] - triangle_points[:, 0],
        triangle_points[:, 2] - triangle_points[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)
    light = np.asarray((-0.42, -0.55, 0.72), dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip(np.einsum("ij,j->i", normals, light), 0.0, 1.0)
    shade = 0.45 + 0.55 * diffuse
    rgb = np.clip(base_color[None, :] * shade[:, None], 0.0, 1.0)
    alpha = np.ones((len(faces), 1), dtype=np.float64)
    return np.hstack((rgb, alpha))


def _draw(
    axis: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    color: np.ndarray,
    label: str,
) -> None:
    if not len(faces):
        return
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    face_array = np.asarray(faces, dtype=np.int64)
    triangles = np.asarray(vertices, dtype=np.float64)[face_array]
    collection = Poly3DCollection(
        triangles,
        facecolors=_face_colors(vertices, face_array, color),
        edgecolors="none",
        linewidths=0.0,
        antialiased=True,
    )
    collection.set_zsort("average")
    collection.set_label(label)
    axis.add_collection3d(collection)


def _draw_s15_arch(axis: Any, result: S15Arch, *, teeth: bool = True, gingiva: bool = True) -> None:
    if teeth:
        for tooth in result.teeth:
            _draw(
                axis,
                tooth.surface.vertices,
                tooth.surface.faces,
                color=_TOOTH_RGB,
                label="Tooth",
            )
    if gingiva:
        _draw(
            axis,
            result.gingiva.vertices,
            result.gingiva.faces,
            color=_GINGIVA_RGB,
            label="Gingiva",
        )


def _draw_s13_arch(axis: Any, source: S14ArchInput) -> None:
    for tooth in source.teeth:
        _draw(axis, tooth.surface.vertices, tooth.surface.faces, color=_TOOTH_RGB, label="Tooth")
    _draw(
        axis,
        source.gingiva.vertices,
        source.gingiva.faces,
        color=_GINGIVA_RGB,
        label="Gingiva",
    )
    if len(source.uncertain.faces):
        _draw(
            axis,
            source.uncertain.vertices,
            source.uncertain.faces,
            color=_UNCERTAIN_RGB,
            label="Unresolved",
        )


def _set_axis(
    axis: Any,
    bounds: np.ndarray,
    *,
    elevation: float = _ELEVATION,
    azimuth: float = _AZIMUTH,
) -> None:
    low, high = bounds
    center = (low + high) * 0.5
    half_span = max(float(np.max(high - low)) * 0.53, 1.0)
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_zlim(center[2] - half_span, center[2] + half_span)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_axis_off()


def _render(
    path: Path,
    draw_fn: Any,
    bounds: np.ndarray,
    title: str,
    *,
    elevation: float = _ELEVATION,
    azimuth: float = _AZIMUTH,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8), facecolor="#666666")
    axis = fig.add_subplot(111, projection="3d", facecolor="#666666")
    draw_fn(axis)
    _set_axis(axis, bounds, elevation=elevation, azimuth=azimuth)
    fig.suptitle(title, color="white", fontsize=13)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def _read_stl_bounds(paths: dict[str, Path]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    bounds: dict[str, np.ndarray] = {}
    items = []
    for arch in ("upper", "lower"):
        mesh = trimesh.load(str(paths[arch]), force="mesh", process=False)
        value = np.asarray(mesh.bounds, dtype=np.float64)
        bounds[arch] = value
        items.append(value)
    array = np.stack(items)
    return bounds, np.stack((array[:, 0].min(axis=0), array[:, 1].max(axis=0)))


def _load_s14_run(
    s14_root: Path,
    case_id: str,
    source_paths: dict[str, Path],
) -> tuple[Path | None, str | None, dict[str, Any] | None]:
    pointer_path = s14_root / case_id / "latest.json"
    if not pointer_path.is_file():
        return None, None, None
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if (
        not isinstance(pointer, dict)
        or pointer.get("method") != "s14_patient_specific_local_quadratic_mls"
        or not isinstance(pointer.get("run_id"), str)
    ):
        raise ValueError("S14 latest pointer is invalid; refusing to mislabel the comparison")
    run_root = s14_root / case_id / "runs" / pointer["run_id"]
    metadata_path = run_root / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError("S14 metadata is missing; refusing to mislabel the comparison")
    digest = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if digest != pointer.get("metadata_sha256"):
        raise ValueError("S14 metadata hash is invalid; refusing to mislabel the comparison")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("run_id") != pointer.get("run_id") or metadata.get("case_id") != case_id:
        raise ValueError("S14 metadata binding is invalid; refusing the comparison")
    for arch in ("upper", "lower"):
        source_hash = hashlib.sha256(source_paths[arch].read_bytes()).hexdigest()
        record = (metadata.get("arches") or {}).get(arch) or {}
        if record.get("source_sha256") != source_hash:
            raise ValueError(f"S14 {arch} source binding is stale; refusing the comparison")
        artifact_path = (run_root / str(record.get("scan_path") or "")).resolve()
        if (
            not artifact_path.is_relative_to(run_root.resolve())
            or not artifact_path.is_file()
            or hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            != record.get("scan_sha256")
        ):
            raise ValueError(f"S14 {arch} scan artifact hash is invalid")
    return run_root, str(metadata.get("run_id")), metadata


def render_s15_comparisons(
    *,
    run_root: Path,
    case_id: str,
    source_paths: dict[str, Path],
    s13_arches: dict[str, S14ArchInput],
    s15_arches: dict[str, S15Arch],
    s14_root: Path,
    reference_image: Path | None = None,
) -> dict[str, Any]:
    """Render nine full-mesh comparison images at identical camera angles."""
    renders = run_root / "renders"
    arch_bounds, combined_bounds = _read_stl_bounds(source_paths)
    s14_run_root, s14_run_id, s14_metadata = _load_s14_run(
        s14_root,
        case_id,
        source_paths,
    )
    result: dict[str, Any] = {}

    def save(name: str, draw_fn: Any, bounds: np.ndarray, title: str) -> None:
        path = renders / name
        _render(path, draw_fn, bounds, title)
        result[name] = {
            "path": f"renders/{name}",
            "bytes": path.stat().st_size,
            "camera": {"elevation_deg": _ELEVATION, "azimuth_deg": _AZIMUTH},
            "all_triangles_rendered": True,
        }

    def original_combined(axis: Any) -> None:
        for arch in ("upper", "lower"):
            mesh = trimesh.load(str(source_paths[arch]), force="mesh", process=False)
            _draw(
                axis,
                np.asarray(mesh.vertices),
                np.asarray(mesh.faces),
                color=np.asarray((0.75, 0.74, 0.71)),
                label=f"Original {arch}",
            )

    save(
        "01_original_combined.png",
        original_combined,
        combined_bounds,
        "Original scans (unchanged)",
    )

    def s13_combined(axis: Any) -> None:
        for arch in ("upper", "lower"):
            _draw_s13_arch(axis, s13_arches[arch])

    save(
        "02_s13_extraction.png",
        s13_combined,
        combined_bounds,
        "S13 extraction (measured and unresolved)",
    )

    def s14_combined(axis: Any) -> None:
        if s14_run_root is None or s14_metadata is None:
            return
        for arch in ("upper", "lower"):
            report_record = s14_metadata["arches"][arch]
            report_path = (s14_run_root / report_record["report_path"]).resolve()
            if (
                not report_path.is_relative_to(s14_run_root.resolve())
                or not report_path.is_file()
                or hashlib.sha256(report_path.read_bytes()).hexdigest()
                != report_record["report_sha256"]
            ):
                raise ValueError(f"S14 {arch} report hash is invalid")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            artifact_records = report["artifacts"]
            for key, color, label in (
                ("teeth", _TOOTH_RGB, "S14 teeth"),
                ("gingiva_primary", _GINGIVA_RGB, "S14 gingiva"),
            ):
                record = artifact_records[key]
                artifact_path = (s14_run_root / record["path"]).resolve()
                if (
                    not artifact_path.is_relative_to(s14_run_root.resolve())
                    or not artifact_path.is_file()
                    or hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                    != record["sha256"]
                ):
                    raise ValueError(f"S14 {arch} {key} artifact hash is invalid")
                with np.load(artifact_path, allow_pickle=False) as data:
                    vertices = np.asarray(data["vertices"], dtype=np.float64)
                    faces = np.asarray(data["faces"], dtype=np.int64)
                _draw(axis, vertices, faces, color=color, label=label)

    s14_state = "present" if s14_run_root is not None else "unavailable"
    save(
        "03_s14_experimental.png",
        s14_combined,
        combined_bounds,
        f"S14 experimental comparison ({s14_state})",
    )
    result["03_s14_experimental.png"]["s14_run_id"] = s14_run_id
    result["03_s14_experimental.png"]["s14_run_root"] = (
        str(s14_run_root) if s14_run_root else None
    )

    for arch in ("upper", "lower"):
        bounds = arch_bounds[arch]
        save(
            f"{'04' if arch == 'upper' else '05'}_s15_{arch}.png",
            lambda axis, arch=arch: _draw_s15_arch(axis, s15_arches[arch]),
            bounds,
            f"S15 fitted patient-specific {arch} arch",
        )

    save(
        "06_s15_combined.png",
        lambda axis: (
            _draw_s15_arch(axis, s15_arches["upper"]),
            _draw_s15_arch(axis, s15_arches["lower"]),
        ),
        combined_bounds,
        "S15 upper and lower arches in original patient coordinates",
    )
    save(
        "07_s15_gingiva_only.png",
        lambda axis: (
            _draw_s15_arch(axis, s15_arches["upper"], teeth=False),
            _draw_s15_arch(axis, s15_arches["lower"], teeth=False),
        ),
        combined_bounds,
        "S15 fitted measured gingiva only",
    )
    save(
        "08_s15_teeth_only.png",
        lambda axis: (
            _draw_s15_arch(axis, s15_arches["upper"], gingiva=False),
            _draw_s15_arch(axis, s15_arches["lower"], gingiva=False),
        ),
        combined_bounds,
        "S15 fitted patient-specific teeth only",
    )

    anterior_edges = [
        tooth.surface.vertices[tooth.surface.cervical_boundary_edges]
        for arch in ("upper", "lower")
        for tooth in s15_arches[arch].teeth
        if tooth.fdi_label is not None
        and tooth.fdi_label % 10 in (1, 2, 3)
        and len(tooth.surface.cervical_boundary_edges)
    ]
    if not anterior_edges:
        raise ValueError("No verified anterior cervical boundaries are available to render")
    boundary_points = np.concatenate(anterior_edges, axis=0).reshape(-1, 3)
    low = boundary_points.min(axis=0)
    high = boundary_points.max(axis=0)
    span = float(np.max(high - low))
    margin = max(span * 0.9, 0.1)
    boundary_bounds = np.stack((low - margin, high + margin))

    def anterior_closeup(axis: Any) -> None:
        for arch in ("upper", "lower"):
            result_arch = s15_arches[arch]
            _draw_s15_arch(axis, result_arch)
            for tooth in result_arch.teeth:
                if tooth.fdi_label is None or tooth.fdi_label % 10 not in (1, 2, 3):
                    continue
                edges = tooth.surface.cervical_boundary_edges
                for segment in tooth.surface.vertices[edges]:
                    axis.plot(
                        segment[:, 0],
                        segment[:, 1],
                        segment[:, 2],
                        color="#fff13b",
                        linewidth=0.9,
                    )

    save(
        "09_s15_anterior_cervical_papilla.png",
        anterior_closeup,
        boundary_bounds,
        "S15 anterior cervical boundaries (yellow); papilla continuity remains under review",
    )
    result["09_s15_anterior_cervical_papilla.png"]["papilla_acceptance"] = (
        "rendered for visual inspection; not independently validated"
    )
    if reference_image is not None:
        if not reference_image.is_file():
            raise ValueError(f"OrthoLab reference image does not exist: {reference_image}")
        from PIL import Image, ImageDraw, ImageOps

        reference = Image.open(reference_image).convert("RGB")
        reconstruction = Image.open(renders / "06_s15_combined.png").convert("RGB")
        panel_width = 1000
        panel_height = 600
        canvas = Image.new("RGB", (panel_width * 2, panel_height + 52), "#555555")
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 16), "Supplied OrthoLab reference", fill="white")
        draw.text((panel_width + 16, 16), "S15 combined patient reconstruction", fill="white")
        reference_fit = ImageOps.contain(reference, (panel_width, panel_height))
        reconstruction_fit = ImageOps.contain(reconstruction, (panel_width, panel_height))
        canvas.paste(reference_fit, ((panel_width - reference_fit.width) // 2, 52))
        canvas.paste(
            reconstruction_fit,
            (panel_width + (panel_width - reconstruction_fit.width) // 2, 52),
        )
        comparison_path = renders / "10_ortholab_reference_vs_s15.png"
        canvas.save(comparison_path)
        result[comparison_path.name] = {
            "path": f"renders/{comparison_path.name}",
            "bytes": comparison_path.stat().st_size,
            "reference_sha256": hashlib.sha256(reference_image.read_bytes()).hexdigest(),
            "comparison_note": (
                "Displayed side-by-side; camera, mesh visibility, and screenshot framing "
                "are not calibrated for a quantitative similarity score."
            ),
        }
    if len(result) != (10 if reference_image is not None else 9):
        raise ValueError(f"unexpected number of S15 visual comparisons: {len(result)}")
    return result
