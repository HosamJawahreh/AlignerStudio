"""Verify cervical presentation teeth (PRESENTATION_ONLY / DERIVED_GEOMETRY).

Flow: segmentation POST persists the real segmented tooth instances beside the case store
(unchanged clinical geometry) -> ``load_presentation`` derives a smooth cervical margin per
tooth with ``engines.reconstruction.cervical_interface`` and caches the result by content key.

Nothing here edits the segmentation, the source upload or any clinical field. The clinical
instances are an input only; the output is derived presentation geometry keyed by ``tooth_ref``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from app.reconstruction_store import reconstruction_root
from engines.reconstruction import cervical_interface as ci

CLINICAL_SCHEMA = "clinical_tooth_instances/v1"
_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_POOL: ProcessPoolExecutor | None = None
_POOL_GUARD = threading.Lock()
_POOL_WORKERS = 2


def store_dir(case_id: str) -> Path:
    path = reconstruction_root().parent / "cervical_presentation" / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def persist_clinical_teeth(
    case_id: str, arch: str, source_sha256: str, tooth_instances: list[dict[str, Any]]
) -> Path:
    """Persist the segmented tooth meshes (input evidence only) for later presentation derivation."""
    teeth = [
        {
            "tooth_ref": str(t["tooth_ref"]),
            "vertices": np.asarray(t["vertices"], dtype=np.float64).tolist(),
            "faces": np.asarray(t["faces"], dtype=np.int64).tolist(),
        }
        for t in tooth_instances
        if t.get("tooth_ref") and len(t.get("vertices") if t.get("vertices") is not None else []) and len(t.get("faces") if t.get("faces") is not None else [])
    ]
    payload = {
        "schema": CLINICAL_SCHEMA,
        "case_id": case_id,
        "arch": arch,
        "source_sha256": source_sha256,
        "teeth": teeth,
    }
    path = store_dir(case_id) / f"{arch}.clinical.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    return path


def _load_clinical(case_id: str, arch: str) -> dict[str, Any] | None:
    path = store_dir(case_id) / f"{arch}.clinical.json.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _cache_key(source_sha: str, clinical: dict[str, Any], params: ci.CervicalParams) -> str:
    h = hashlib.sha256()
    h.update(source_sha.encode())
    h.update(f"{ci.ALGORITHM}:{ci.ALGORITHM_VERSION}".encode())
    h.update(json.dumps(ci.asdict(params), sort_keys=True).encode())
    for tooth in clinical["teeth"]:
        h.update(tooth["tooth_ref"].encode())
        h.update(np.asarray(tooth["vertices"], dtype=np.float64).tobytes())
        h.update(np.asarray(tooth["faces"], dtype=np.int64).tobytes())
    return h.hexdigest()[:32]


def load_presentation(case_id: str, arch: str, upload_path: str | Path) -> dict[str, Any] | None:
    """Cervical presentation teeth for one arch, or ``None`` (caller falls back to clinical teeth).

    ``None`` when no segmentation evidence was persisted, when it was produced from a different
    upload, or when no tooth could be derived — never a fixture or approximate substitute.
    """
    clinical = _load_clinical(case_id, arch)
    if clinical is None or not clinical.get("teeth"):
        return None
    source_sha = sha256_file(Path(upload_path))
    if clinical.get("source_sha256") and clinical["source_sha256"] != source_sha:
        return None
    params = ci.CervicalParams()
    key = _cache_key(source_sha, clinical, params)
    cache = store_dir(case_id) / f"{arch}.{key}.presentation.json.gz"
    with _derivation_lock(case_id, arch):
        if not cache.is_file() and not _run_derivation(
            case_id, arch, str(upload_path), clinical, source_sha, params, key, str(cache)
        ):
            return None
        with gzip.open(cache, "rt", encoding="utf-8") as handle:
            return json.load(handle)


def prewarm_presentation(case_id: str, arch: str, upload_path: str | Path) -> threading.Thread:
    """Start deriving (and caching) the presentation in the background; errors are swallowed."""

    def run() -> None:
        try:
            load_presentation(case_id, arch, upload_path)
        except Exception:
            pass

    thread = threading.Thread(target=run, name=f"cervical-prewarm-{arch}", daemon=True)
    thread.start()
    return thread


def _derivation_lock(case_id: str, arch: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault((case_id, arch), threading.Lock())


def _isolation_enabled() -> bool:
    configured = os.environ.get("ALIGNERSTUDIO_CERVICAL_PROCESS_ISOLATION", "1")
    return configured.strip() not in {"0", "false", "False", "no", "NO"}


def _get_pool() -> ProcessPoolExecutor:
    global _POOL
    with _POOL_GUARD:
        if _POOL is None:
            # spawn avoids fork-from-threaded-parent deadlocks (the API serves requests on threads).
            _POOL = ProcessPoolExecutor(max_workers=_POOL_WORKERS, mp_context=mp.get_context("spawn"))
        return _POOL


def _reset_pool() -> None:
    global _POOL
    with _POOL_GUARD:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


def _run_derivation(*args: Any) -> bool:
    """Derive in a worker process so the CPU-bound rebuild never holds the API process's GIL.

    The worker runs the identical ``_derive_to_cache``; any pool failure falls back in-process.
    """
    if _isolation_enabled():
        try:
            return _get_pool().submit(_derive_to_cache, *args).result()
        except (BrokenProcessPool, OSError, pickle.PicklingError):
            _reset_pool()
    return _derive_to_cache(*args)


def _derive_to_cache(
    case_id: str,
    arch: str,
    upload_path: str,
    clinical: dict[str, Any],
    source_sha: str,
    params: ci.CervicalParams,
    key: str,
    cache_path: str,
) -> bool:
    """Top-level (picklable) derivation: writes the cache file; False when no tooth was derived."""
    # Preserve the STL parser's triangle row order. The cervical engine then welds only the
    # triangle-soup vertices, so source_face_ids remain exact original STL face indices.
    scan = trimesh.load(upload_path, force="mesh", process=False)
    source_vertices, source_faces = ci.weld_source_triangle_soup(scan.vertices, scan.faces)
    out = ci.rebuild_arch(
        source_vertices,
        source_faces,
        clinical["teeth"],
        source_sha256=source_sha,
        parent_artifact=f"clinical_tooth_instances:{case_id}:{arch}",
        params=params,
    )
    teeth = [
        {
            "tooth_ref": ref,
            "vertices": np.asarray(res["vertices"]).round(5).tolist(),
            "faces": np.asarray(res["faces"], dtype=np.int64).tolist(),
            "source_face_ids": np.asarray(res["source_face_ids"], dtype=np.int64).tolist(),
            "output_sha256": out["provenance"]["output_sha256"][ref],
        }
        for ref, res in out["teeth"].items()
    ]
    if not teeth:
        return False
    provenance = out["provenance"]
    payload = {
        "case_id": case_id,
        "arch": arch,
        "frame": "SOURCE_COORDINATES",
        "geometry_class": ci.TRUTH_CLASS,
        "presentation_only": True,
        "clinical_geometry": False,
        "source_immutable": True,
        "source_face_id_space": "original_input_mesh_triangle_order",
        "source_face_count": int(len(source_faces)),
        "cache_key": key,
        "provenance": {k: v for k, v in provenance.items() if k != "output_sha256"},
        "metrics": {ref: res["metrics"] for ref, res in out["teeth"].items()},
        "teeth": teeth,
    }
    cache = Path(cache_path)
    tmp = cache.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"), default=str)
    tmp.replace(cache)
    return True
