"""Identical-camera S18 renders and contact sheets (VTK offscreen + PIL)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_TOOTH = (0.93, 0.90, 0.84)
_GINGIVA = (0.86, 0.45, 0.52)
_SCAN = (0.78, 0.78, 0.76)
_EST = (0.75, 0.55, 0.78)  # estimated anatomy tint
_BG = (0.45, 0.45, 0.45)


def _poly(vertices: np.ndarray, faces: np.ndarray):
    import vtk
    from vtk.util import numpy_support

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


def _actor(vertices: np.ndarray, faces: np.ndarray, color: tuple[float, float, float]):
    import vtk

    if len(vertices) == 0 or len(faces) == 0:
        return None
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(_poly(vertices, faces))
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetAmbient(0.28)
    actor.GetProperty().SetDiffuse(0.72)
    return actor


def _shot(actors: list, center: np.ndarray, position: np.ndarray, up: np.ndarray, path: Path) -> None:
    import vtk

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(*_BG)
    for actor in actors:
        if actor is not None:
            renderer.AddActor(actor)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*center.tolist())
    camera.SetPosition(*position.tolist())
    camera.SetViewUp(*up.tolist())
    renderer.ResetCameraClippingRange()
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)
    window.SetSize(1000, 720)
    window.Render()
    image = vtk.vtkWindowToImageFilter()
    image.SetInput(window)
    image.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(image.GetOutputPort())
    writer.Write()
    window.Finalize()


def camera_rig(points: np.ndarray, frame: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    center = (points.min(0) + points.max(0)) * 0.5
    distance = float(np.linalg.norm(points.max(0) - points.min(0))) * 1.15
    anterior = np.asarray(frame["anterior"], dtype=np.float64)
    occlusal = np.asarray(frame["occlusal"], dtype=np.float64)
    lateral = np.asarray(frame["lateral"], dtype=np.float64)
    return {
        "combined_frontal": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
        "combined_three_quarter": (center - anterior * distance * 0.75 - lateral * distance * 0.55 + occlusal * distance * 0.2, occlusal),
        "upper_occlusal": (center + occlusal * distance, anterior),
        "lower_occlusal": (center - occlusal * distance, -anterior),
        "upper_frontal": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
        "lower_frontal": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
        "upper_lateral": (center + lateral * distance + occlusal * distance * 0.15, occlusal),
        "lower_lateral": (center - lateral * distance + occlusal * distance * 0.15, occlusal),
        "anterior_cervical": (center - anterior * distance * 0.38 + occlusal * distance * 0.05, occlusal),
        "posterior_gingiva": (center + anterior * distance * 0.25 + lateral * distance * 0.7 + occlusal * distance * 0.35, occlusal),
        "tooth_only": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
        "gingiva_only": (center - anterior * distance + occlusal * distance * 0.12, occlusal),
    }


def render_method(
    out_dir: Path,
    arches: dict[str, dict[str, np.ndarray]],
    frame: dict[str, np.ndarray],
    *,
    estimated_gingiva: bool = False,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    points = []
    for arch in arches.values():
        for key in ("teeth", "gingiva"):
            if key in arch and len(arch[key]["vertices"]):
                points.append(arch[key]["vertices"])
    if not points:
        return {}
    all_pts = np.vstack(points)
    views = camera_rig(all_pts, frame)
    gingiva_color = _EST if estimated_gingiva else _GINGIVA

    def actors(view: str) -> list:
        acts = []
        if view.startswith("upper"):
            names = ("upper",)
        elif view.startswith("lower"):
            names = ("lower",)
        else:
            names = ("upper", "lower")
        want_teeth = view != "gingiva_only"
        want_gingiva = view != "tooth_only"
        for name in names:
            if name not in arches:
                continue
            if want_teeth and "teeth" in arches[name]:
                acts.append(_actor(arches[name]["teeth"]["vertices"], arches[name]["teeth"]["faces"], _TOOTH))
            if want_gingiva and "gingiva" in arches[name]:
                acts.append(_actor(arches[name]["gingiva"]["vertices"], arches[name]["gingiva"]["faces"], gingiva_color))
        return acts

    saved = {}
    for name, (pos, up) in views.items():
        path = out_dir / f"{name}.png"
        center = (all_pts.min(0) + all_pts.max(0)) * 0.5
        _shot(actors(name), center, pos, up, path)
        saved[name] = str(path)
    return saved


def contact_sheet(paths: list[tuple[str, Path]], out: Path, cols: int = 4, cell: tuple[int, int] = (420, 300)) -> None:
    from PIL import Image, ImageDraw, ImageFont

    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for idx, (label, path) in enumerate(paths):
        r, c = divmod(idx, cols)
        if path.exists():
            img = Image.open(path).convert("RGB").resize(cell, Image.Resampling.LANCZOS)
        else:
            img = Image.new("RGB", cell, (60, 30, 30))
        sheet.paste(img, (c * cell[0], r * cell[1]))
        draw.rectangle((c * cell[0], r * cell[1], c * cell[0] + 8, r * cell[1] + cell[1]), fill=(20, 20, 20))
        draw.text((c * cell[0] + 12, r * cell[1] + 8), label, fill=(255, 255, 255), font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def annotate_diagnosis(base: Path, out: Path, lines: list[str]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(base).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    y = 12
    draw.rectangle((8, 8, img.width - 8, 8 + 28 * len(lines) + 12), fill=(20, 20, 20, 180))
    for line in lines:
        draw.text((16, y), line, fill=(255, 220, 120), font=font)
        y += 28
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
