"""Identical-camera S16 comparison renders."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import vtk
from vtk.util import numpy_support

from engines.reconstruction.s16_reconstruction import S16Arch

_GINGIVA = (0.86, 0.45, 0.52)
_TOOTH = (0.93, 0.90, 0.84)
_BG = (0.45, 0.45, 0.45)


def _polydata(vertices: np.ndarray, faces: np.ndarray) -> vtk.vtkPolyData:
    points = vtk.vtkPoints()
    point_data = numpy_support.numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True)
    point_data.SetNumberOfComponents(3)
    points.SetData(point_data)
    cells = vtk.vtkCellArray()
    index = np.ascontiguousarray(faces, dtype=np.int64)
    packed = np.empty((len(index), 4), dtype=np.int64)
    packed[:, 0] = 3
    packed[:, 1:] = index
    cells.SetCells(
        len(packed),
        numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(packed.ravel()), deep=True),
    )
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def _actor(vertices: np.ndarray, faces: np.ndarray, color: tuple[float, float, float]) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(_polydata(vertices, faces))
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetAmbient(0.25)
    actor.GetProperty().SetDiffuse(0.75)
    actor.GetProperty().SetSpecular(0.08)
    return actor


def _camera(
    bounds: np.ndarray, view: str, axes: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low, high = bounds
    center = (low + high) * 0.5
    diagonal = float(np.linalg.norm(high - low))
    distance = diagonal * 1.15
    anterior = np.asarray(axes["anterior"], dtype=np.float64)
    occlusal = np.asarray(axes["occlusal"], dtype=np.float64)
    lateral = np.asarray(axes["lateral"], dtype=np.float64)
    views = {
        "front": center - anterior * distance + occlusal * distance * 0.18,
        "upper_front": center - anterior * distance * 0.85 + occlusal * distance * 0.05,
        "lower_front": center - anterior * distance * 0.85 + occlusal * distance * 0.05,
        "upper_occlusal": center + occlusal * distance,
        "lower_occlusal": center - occlusal * distance,
        "left": center - lateral * distance + occlusal * distance * 0.12,
        "right": center + lateral * distance + occlusal * distance * 0.12,
        "anterior_close": center - anterior * distance * 0.42 + occlusal * distance * 0.05,
        "papilla_left": center - anterior * distance * 0.38 - lateral * distance * 0.18,
        "papilla_right": center - anterior * distance * 0.38 + lateral * distance * 0.18,
    }
    up = anterior if "occlusal" in view else occlusal
    if view == "lower_occlusal":
        up = -anterior
    return views[view], center, up


def _render(
    actors: list[vtk.vtkActor],
    bounds: np.ndarray,
    view: str,
    path: Path,
    axes: dict[str, np.ndarray],
) -> None:
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(*_BG)
    for actor in actors:
        renderer.AddActor(actor)
    position, focal, up = _camera(bounds, view, axes)
    camera = renderer.GetActiveCamera()
    camera.SetPosition(*position.tolist())
    camera.SetFocalPoint(*focal.tolist())
    camera.SetViewUp(*up.tolist())
    renderer.ResetCameraClippingRange()
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)
    window.SetSize(1100, 780)
    window.Render()
    image = vtk.vtkWindowToImageFilter()
    image.SetInput(window)
    image.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(image.GetOutputPort())
    writer.Write()
    window.Finalize()


def _arch_actors(arch: S16Arch, *, teeth: bool, gingiva: bool) -> list[vtk.vtkActor]:
    actors: list[vtk.vtkActor] = []
    if gingiva:
        actors.append(_actor(arch.gingiva.vertices, arch.gingiva.faces, _GINGIVA))
    if teeth:
        for tooth in arch.teeth:
            actors.append(_actor(tooth.surface.vertices, tooth.surface.faces, _TOOTH))
    return actors


def _bounds_of(arches: dict[str, S16Arch]) -> np.ndarray:
    points = [arch.gingiva.vertices for arch in arches.values()]
    points.extend(tooth.surface.vertices for arch in arches.values() for tooth in arch.teeth)
    stacked = np.vstack(points)
    return np.vstack((stacked.min(axis=0), stacked.max(axis=0)))


def render_s16_views(
    *,
    run_root: Path,
    arches: dict[str, S16Arch],
    original_meshes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    s15_meshes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    reference_image: Path | None = None,
) -> dict[str, Any]:
    renders = run_root / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    bounds = _bounds_of(arches)
    axes = {name: np.asarray(value, dtype=np.float64) for name, value in arches["upper"].report["frame"].items()}
    saved: dict[str, Any] = {"camera_bounds": bounds.tolist(), "lighting": "vtk ambient 0.25 diffuse 0.75", "background": _BG}
    jobs: list[tuple[str, str, list[vtk.vtkActor]]] = [
        ("01_s16_combined_front.png", "front", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("02_s16_upper_front.png", "upper_front", _arch_actors(arches["upper"], teeth=True, gingiva=True)),
        ("03_s16_lower_front.png", "lower_front", _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("04_s16_upper_occlusal.png", "upper_occlusal", _arch_actors(arches["upper"], teeth=True, gingiva=True)),
        ("05_s16_lower_occlusal.png", "lower_occlusal", _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("06_s16_left.png", "left", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("07_s16_right.png", "right", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("08_s16_anterior_cervical.png", "anterior_close", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("09_s16_papilla_left.png", "papilla_left", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("10_s16_papilla_right.png", "papilla_right", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ("11_s16_gingiva_only.png", "front", _arch_actors(arches["upper"], teeth=False, gingiva=True) + _arch_actors(arches["lower"], teeth=False, gingiva=True)),
        ("12_s16_teeth_only.png", "front", _arch_actors(arches["upper"], teeth=True, gingiva=False) + _arch_actors(arches["lower"], teeth=True, gingiva=False)),
    ]
    for name, view, actors in jobs:
        path = renders / name
        _render(actors, bounds, view, path, axes)
        saved[name] = {"path": f"renders/{name}", "bytes": path.stat().st_size, "view": view}

    if original_meshes and s15_meshes:
        from PIL import Image, ImageDraw, ImageOps

        def combined(meshes: dict[str, tuple[np.ndarray, np.ndarray]], color: tuple[float, float, float]) -> list[vtk.vtkActor]:
            return [_actor(vertices, faces, color) for vertices, faces in meshes.values()]

        panels = [
            ("original", combined(original_meshes, (0.82, 0.82, 0.8))),
            ("s15", combined(s15_meshes, _GINGIVA)),
            ("s16", _arch_actors(arches["upper"], teeth=True, gingiva=True) + _arch_actors(arches["lower"], teeth=True, gingiva=True)),
        ]
        images = []
        for label, actors in panels:
            path = renders / f"_panel_{label}.png"
            _render(actors, bounds, "front", path, axes)
            images.append((label, Image.open(path).convert("RGB")))
        panel_w, panel_h = 520, 390
        width = panel_w * (3 + int(reference_image is not None))
        canvas = Image.new("RGB", (width, panel_h + 36), (90, 90, 90))
        draw = ImageDraw.Draw(canvas)
        labels = ["Original scan", "S15", "S16"]
        if reference_image is not None and reference_image.is_file():
            labels.append("OrthoLab reference")
            images.append(("ortholab", Image.open(reference_image).convert("RGB")))
        for index, ((label, image), title) in enumerate(zip(images, labels, strict=True)):
            fitted = ImageOps.contain(image, (panel_w - 8, panel_h - 8))
            canvas.paste(fitted, (index * panel_w + (panel_w - fitted.width) // 2, 34))
            draw.text((index * panel_w + 12, 8), title, fill="white")
        comparison = renders / "13_original_s15_s16_ortholab.png"
        canvas.save(comparison)
        saved[comparison.name] = {
            "path": f"renders/{comparison.name}",
            "bytes": comparison.stat().st_size,
            "reference_sha256": hashlib.sha256(reference_image.read_bytes()).hexdigest() if reference_image and reference_image.is_file() else None,
            "note": "Same S16 camera and lighting for original, S15, and S16. OrthoLab is the supplied screenshot, not a calibrated mesh render.",
        }
    return saved
