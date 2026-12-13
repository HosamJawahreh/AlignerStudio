"""Python ↔ .NET geometry3Sharp worker boundary."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKER = (
    REPO_ROOT
    / "tools"
    / "geometry_worker"
    / "AlignerStudio.GeometryWorker"
    / "bin"
    / "Release"
    / "net8.0"
    / "AlignerStudio.GeometryWorker"
)


@dataclass(frozen=True)
class WorkerResult:
    ok: bool
    algorithm: str | None
    algorithm_version: str | None
    vertices: list[list[float]]
    faces: list[list[int]]
    triangle_count: int
    vertex_count: int
    runtime_ms: float
    peak_rss_mb: float | None
    error: str | None
    raw: dict[str, Any]


def worker_binary() -> Path:
    override = os.environ.get("ALIGNERSTUDIO_GEOMETRY_WORKER")
    if override:
        return Path(override)
    return DEFAULT_WORKER


def ensure_worker_built() -> Path:
    binary = worker_binary()
    if binary.is_file():
        return binary
    project = REPO_ROOT / "tools/geometry_worker/AlignerStudio.GeometryWorker"
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.dotnet'}:{env.get('PATH', '')}"
    env["DOTNET_ROOT"] = str(Path.home() / ".dotnet")
    completed = subprocess.run(
        ["dotnet", "build", "-c", "Release"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not binary.is_file():
        raise RuntimeError(
            "geometry3Sharp worker build failed:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    return binary


def call_worker(
    *,
    op: str,
    vertices: list[list[float]] | Any,
    faces: list[list[int]] | Any | None = None,
    normals: list[list[float]] | Any | None = None,
    gingiva_vertices: list[list[float]] | Any | None = None,
    gingiva_faces: list[list[int]] | Any | None = None,
    params: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
) -> WorkerResult:
    binary = ensure_worker_built()
    payload: dict[str, Any] = {
        "op": op,
        "vertices": [[float(c) for c in row] for row in vertices],
        "params": params or {},
    }
    if faces is not None:
        payload["faces"] = [[int(c) for c in row] for row in faces]
    if normals is not None:
        payload["normals"] = [[float(c) for c in row] for row in normals]
    if gingiva_vertices is not None:
        payload["gingivaVertices"] = [[float(c) for c in row] for row in gingiva_vertices]
    if gingiva_faces is not None:
        payload["gingivaFaces"] = [[int(c) for c in row] for row in gingiva_faces]

    with tempfile.TemporaryDirectory(prefix="as-g3-") as tmp:
        tmp_path = Path(tmp)
        request_path = tmp_path / "request.json"
        response_path = tmp_path / "response.json"
        request_path.write_text(json.dumps(payload), encoding="utf-8")
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.dotnet'}:{env.get('PATH', '')}"
        env["DOTNET_ROOT"] = str(Path.home() / ".dotnet")
        completed = subprocess.run(
            [str(binary), str(request_path), str(response_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if not response_path.is_file():
            return WorkerResult(
                ok=False,
                algorithm=op,
                algorithm_version=None,
                vertices=[],
                faces=[],
                triangle_count=0,
                vertex_count=0,
                runtime_ms=0.0,
                peak_rss_mb=None,
                error=f"worker produced no response (code={completed.returncode}): {completed.stderr[-500:]}",
                raw={},
            )
        raw = json.loads(response_path.read_text(encoding="utf-8"))
        return WorkerResult(
            ok=bool(raw.get("ok")),
            algorithm=raw.get("algorithm"),
            algorithm_version=raw.get("algorithmVersion"),
            vertices=raw.get("vertices") or [],
            faces=raw.get("faces") or [],
            triangle_count=int(raw.get("triangleCount") or 0),
            vertex_count=int(raw.get("vertexCount") or 0),
            runtime_ms=float(raw.get("runtimeMs") or 0.0),
            peak_rss_mb=raw.get("peakRssMb"),
            error=raw.get("error"),
            raw=raw,
        )
