"""Identical-camera renders for the S17 reconstruction."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import vtk
from vtk.util import numpy_support

_TOOTH = (0.93, 0.90, 0.84)
_GINGIVA = (0.86, 0.45, 0.52)
_SCAN = (0.78, 0.78, 0.76)
_BG = (0.45, 0.45, 0.45)


def _poly(vertices: np.ndarray, faces: np.ndarray) -> vtk.vtkPolyData:
    points = vtk.vtkPoints()
    data = numpy_support.numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True)
    data.SetNumberOfComponents(3)
    points.SetData(data)
    packed = np.empty((len(faces), 4), dtype=np.int64)
    packed[:, 0] = 3
    packed[:, 1:] = np.asarray(faces, dtype=np.int64)
    cells = vtk.vtkCellArray()
    cells.SetCells(len(packed), numpy_support.numpy_to_vtkIdTypeArray(np.ascontiguousarray(packed.ravel()), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def _actor(vertices: np.ndarray, faces: np.ndarray, color: tuple[float, float, float]) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(_poly(vertices, faces))
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetAmbient(0.28)
    actor.GetProperty().SetDiffuse(0.72)
    return actor


def _shot(actors: list[vtk.vtkActor], center: np.ndarray, position: np.ndarray, up: np.ndarray, path: Path) -> None:
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(*_BG)
    for actor in actors:
        renderer.AddActor(actor)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*center.tolist())
    camera.SetPosition(*position.tolist())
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


def render_s17(run: Path, arches: dict[str, dict[str, np.ndarray]], frame: dict[str, np.ndarray], reference: Path | None) -> dict[str, Any]:
    renders = run / "renders"
    renders.mkdir(exist_ok=True)
    points = np.vstack([mesh["vertices"] for arch in arches.values() for mesh in (arch["teeth"], arch["gingiva"])])
    center = (points.min(0) + points.max(0)) * 0.5
    distance = float(np.linalg.norm(points.max(0) - points.min(0))) * 1.15
    anterior = np.asarray(frame["anterior"], dtype=np.float64)
    occlusal = np.asarray(frame["occlusal"], dtype=np.float64)
    lateral = np.asarray(frame["lateral"], dtype=np.float64)
    views = {
        "front": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
        "three_quarter": (center - anterior * distance * 0.75 - lateral * distance * 0.55 + occlusal * distance * 0.2, occlusal),
        "upper_occlusal": (center + occlusal * distance, anterior),
        "lower_occlusal": (center - occlusal * distance, -anterior),
        "left": (center + lateral * distance + occlusal * distance * 0.15, occlusal),
        "right": (center - lateral * distance + occlusal * distance * 0.15, occlusal),
        "lingual": (center + anterior * distance * 0.85 + occlusal * distance * 0.15, occlusal),
        "anterior_close": (center - anterior * distance * 0.38 + occlusal * distance * 0.05, occlusal),
        "papilla": (center - anterior * distance * 0.32 - lateral * distance * 0.12, occlusal),
        "posterior": (center + anterior * distance * 0.25 + lateral * distance * 0.7 + occlusal * distance * 0.35, occlusal),
    }

    def both(teeth: bool = True, gingiva: bool = True, only: str | None = None) -> list[vtk.vtkActor]:
        actors = []
        chosen = (only,) if only else ("upper", "lower")
        for name in chosen:
            if teeth:
                actors.append(_actor(arches[name]["teeth"]["vertices"], arches[name]["teeth"]["faces"], _TOOTH))
            if gingiva:
                actors.append(_actor(arches[name]["gingiva"]["vertices"], arches[name]["gingiva"]["faces"], _GINGIVA))
        return actors

    jobs = {
        "01_combined_front.png": ("front", both()),
        "02_three_quarter.png": ("three_quarter", both()),
        "03_upper_occlusal.png": ("upper_occlusal", both(only="upper")),
        "04_lower_occlusal.png": ("lower_occlusal", both(only="lower")),
        "05_upper_labial.png": ("front", both(only="upper")),
        "06_lower_labial.png": ("front", both(only="lower")),
        "07_lingual.png": ("lingual", both()),
        "08_left.png": ("left", both()),
        "09_right.png": ("right", both()),
        "10_anterior_cervical.png": ("anterior_close", both()),
        "11_papilla.png": ("papilla", both()),
        "12_posterior.png": ("posterior", both()),
        "13_teeth_only.png": ("front", both(gingiva=False)),
        "14_gingiva_only.png": ("front", both(teeth=False)),
    }
    saved: dict[str, Any] = {}
    for name, (view, actors) in jobs.items():
        position, up = views[view]
        path = renders / name
        _shot(actors, center, position, up, path)
        saved[name] = path.stat().st_size
    if reference is not None and reference.is_file():
        from PIL import Image, ImageDraw, ImageOps

        front = Image.open(renders / "01_combined_front.png").convert("RGB")
        ref = Image.open(reference).convert("RGB")
        panel_w, panel_h = 640, 420
        canvas = Image.new("RGB", (panel_w * 2, panel_h + 36), (80, 80, 80))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 8), "S17", fill="white")
        draw.text((panel_w + 16, 8), "OrthoLab Initial", fill="white")
        for index, image in enumerate((front, ref)):
            fitted = ImageOps.contain(image, (panel_w - 12, panel_h - 8))
            canvas.paste(fitted, (index * panel_w + (panel_w - fitted.width) // 2, 32))
        out = renders / "15_s17_vs_ortholab.png"
        canvas.save(out)
        saved[out.name] = {"bytes": out.stat().st_size, "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()}
    return saved
