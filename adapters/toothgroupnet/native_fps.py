"""Optional deterministic OpenMP accelerator for TGNet's CPU FPS compatibility kernel."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from domain.resource_paths import resource_path


def _native_library() -> tuple[Any | None, str | None]:
    """Build/load the local CPU kernel; return None when native compilation is unavailable."""
    if platform.system() != "Linux":
        return None, "native OpenMP FPS currently builds on Linux only"
    source = Path(__file__).with_name("native_fps.cpp")
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None or not source.is_file():
        return None, "C++ compiler or native FPS source is unavailable"

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    cache_dir = resource_path("runtime", "tgnet_cpu_kernels")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"native FPS cache is not writable: {exc}"
    library_path = cache_dir / f"libtgnet_fps_{source_hash[:16]}.so"
    if not library_path.is_file():
        temporary_path = cache_dir / f"{library_path.name}.{os.getpid()}.tmp.so"
        command = [
            compiler,
            "-O3",
            "-fopenmp",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(temporary_path),
        ]
        try:
            built = subprocess.run(
                command,
                capture_output=True,
                check=False,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"native FPS compilation failed: {exc}"
        if built.returncode != 0 or not temporary_path.is_file():
            detail = built.stderr.strip()[-1000:] if built.stderr else "compiler returned no output"
            return None, f"native FPS compilation failed: {detail}"
        os.replace(temporary_path, library_path)

    try:
        library = ctypes.CDLL(str(library_path))
        kernel = library.tgnet_fps_float32
        kernel.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
        ]
        kernel.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        return None, f"native FPS load failed: {exc}"
    return kernel, None


def _sample_fps_indices(
    points: Any,
    count: int,
    kernel: Any,
    threads: int,
) -> Any:
    import numpy as np

    coordinates = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    first_indices = np.unique(coordinates, axis=0, return_index=True)[1]
    first_indices.sort()
    if len(first_indices) < count:
        first_indices = np.arange(len(coordinates), dtype=np.int64)

    candidates = np.ascontiguousarray(coordinates[first_indices])
    picked = np.empty(count, dtype=np.int64)
    status = kernel(
        candidates.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(candidates),
        count,
        picked.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        threads,
    )
    if status != 0:
        raise RuntimeError(f"Native TGNet FPS failed with status {status}.")
    return first_indices[picked]


def install_native_fps(gen_utils: Any, *, threads: int) -> dict[str, Any]:
    """Patch only the local CPU pointops FPS function; preserve its tensor contract."""
    kernel, issue = _native_library()
    if kernel is None:
        return {"backend": "numba_cpu_fallback", "threads": None, "fallback_reason": issue}

    import numpy as np
    import torch

    def furthest_sampling(xyz, offset, new_offset):
        points = xyz.detach().cpu().numpy()
        if points.ndim != 2 or points.shape[1] < 3:
            raise RuntimeError("TGNet FPS input must have shape (point_count, >=3).")
        points = np.ascontiguousarray(points[:, :3], dtype=np.float32)
        source_ends = np.asarray(offset.detach().cpu(), dtype=np.int64).reshape(-1)
        sample_ends = np.asarray(new_offset.detach().cpu(), dtype=np.int64).reshape(-1)
        if len(source_ends) != len(sample_ends):
            raise RuntimeError("TGNet FPS batch offsets do not match.")

        outputs: list[np.ndarray] = []
        source_start = 0
        sample_start = 0
        for source_end_raw, sample_end_raw in zip(source_ends, sample_ends, strict=True):
            source_end = int(source_end_raw)
            sample_end = int(sample_end_raw)
            count = sample_end - sample_start
            block = np.ascontiguousarray(points[source_start:source_end])
            if count <= 0 or count > len(block):
                raise RuntimeError("TGNet FPS requested an invalid sample count.")
            outputs.append(_sample_fps_indices(block, count, kernel, threads) + source_start)
            source_start = source_end
            sample_start = sample_end
        indices = np.concatenate(outputs)
        return torch.as_tensor(indices, dtype=torch.long, device=xyz.device)

    gen_utils.pointops.furthestsampling = furthest_sampling
    return {"backend": "native_openmp_deterministic", "threads": threads, "fallback_reason": None}
