"""Verify global gingiva presentation (PRESENTATION_ONLY / DERIVED_GEOMETRY), MeshLib M7.

Flow: the active R14.3 Product Extrude base is served in SOURCE_COORDINATES as an STL
(``…/preparation/active-mesh?frame=source``). ``load_presentation`` welds those exact float32
triangle corners into the base's vertex/face topology, protects the teeth (clinical instances +
cervical presentation teeth), runs ``engines.reconstruction.gingiva_presentation`` (M7) and
persists only the moved vertex positions, bound to the served base by fingerprint.

The accepted base, the source upload, the segmented teeth and the cervical presentation are
inputs only and are never written. Any failed guard returns ``None``: Verify shows the raw base.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from engines.reconstruction import gingiva_presentation as gp
from scipy.spatial import cKDTree

from app import cervical_presentation as cp
from app.reconstruction_store import reconstruction_root

SCHEMA = "gingiva_presentation/v1"
FRAME = "SOURCE_COORDINATES"


def store_dir(case_id: str) -> Path:
    path = reconstruction_root().parent / "gingiva_presentation" / case_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _b64(array: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def _unb64(text: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text.encode("ascii"), validate=True), dtype=dtype)


def decode_positions(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(moved vertex indices uint32, new positions (k,3) float32) of a payload."""
    indices = _unb64(payload["moved_indices_b64"], "<u4")
    positions = _unb64(payload["positions_b64"], "<f4").reshape(-1, 3)
    return indices, positions


def served_base(artifact: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Float32 triangle corners of the served R14.3 base, or ``None`` when there is no such base."""
    from engines.geometry.scan_preparation import (
        PreparationError,
        active_prepared_in_source_frame,
    )

    try:
        mesh, info = active_prepared_in_source_frame(artifact)
    except PreparationError:
        return None
    if info.get("frame") != FRAME or not info.get("r14_product_base"):
        return None
    return gp.served_corners(mesh.triangles), info


def _teeth_digest(clinical: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for tooth in clinical["teeth"]:
        h.update(str(tooth["tooth_ref"]).encode())
        h.update(np.asarray(tooth["vertices"], dtype=np.float64).tobytes())
        h.update(np.asarray(tooth["faces"], dtype=np.int64).tobytes())
    return h.hexdigest()


def _tooth_sets(clinical: dict[str, Any], cervical: dict[str, Any]) -> list[np.ndarray]:
    """Per tooth: clinical vertices plus its cervical presentation vertices (as in the bake-off)."""
    cerv = {t["tooth_ref"]: t for t in cervical["teeth"]}
    sets = []
    for tooth in clinical["teeth"]:
        v = np.asarray(tooth["vertices"], dtype=np.float64).reshape(-1, 3)
        if tooth["tooth_ref"] in cerv:
            v = np.vstack([v, np.asarray(cerv[tooth["tooth_ref"]]["vertices"], dtype=np.float64)])
        if len(v):
            sets.append(v)
    return sets


def _library_version() -> str:
    try:
        return f"meshlib {metadata.version('meshlib')}"
    except metadata.PackageNotFoundError:
        return "meshlib unknown"


def _cache_key(expected: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"{gp.ALGORITHM}:{gp.ALGORITHM_VERSION}".encode())
    h.update(json.dumps(expected, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]


def _self_collisions(vertices: np.ndarray, faces: np.ndarray) -> int:
    import meshlib.mrmeshpy as mr

    return int(mr.findSelfCollidingTriangles(gp.to_mesh(vertices, faces)).size())


def validate(
    payload: dict[str, Any],
    base_v: np.ndarray,
    faces: np.ndarray,
    expected: dict[str, Any],
    tooth_points: np.ndarray,
) -> str | None:
    """Reason the payload must not be shown, or ``None`` when every guard holds."""
    flags = {
        "schema": SCHEMA,
        "frame": FRAME,
        "geometry_class": gp.TRUTH_CLASS,
        "presentation_only": True,
        "clinical_geometry": False,
        "source_immutable": True,
        "base_immutable": True,
    }
    for key, value in flags.items():
        if payload.get(key) != value:
            return f"flag:{key}"
    binding = payload.get("binding") or {}
    provenance = payload.get("provenance") or {}
    for key in ("base_fingerprint", "base_vertex_count", "base_face_count", "topology_sha256"):
        if binding.get(key) != expected[key]:
            return f"binding:{key}"
    if provenance.get("source_sha256") != expected["source_sha256"]:
        return "source_sha256"
    if provenance.get("parent_artifact") != expected["parent_artifact"]:
        return "stale_parent_artifact"
    if (
        provenance.get("algorithm") != gp.ALGORITHM
        or provenance.get("algorithm_version") != gp.ALGORITHM_VERSION
        or provenance.get("parameters") != expected["parameters"]
    ):
        return "algorithm"
    if payload.get("gates_all_pass") is not True:
        return "gates"
    if len(base_v) != expected["base_vertex_count"] or len(faces) != expected["base_face_count"]:
        return "vertex_count"
    try:
        indices, positions = decode_positions(payload)
    except (KeyError, ValueError, TypeError):
        return "encoding"
    if len(indices) != len(positions) or len(indices) != payload.get("moved_count"):
        return "encoding"
    if len(indices) and (
        int(indices.max()) >= len(base_v) or np.any(np.diff(indices.astype(np.int64)) <= 0)
    ):
        return "indices"
    if not np.isfinite(positions).all():
        return "non_finite"
    if (
        provenance.get("output_sha256")
        != hashlib.sha256(indices.tobytes() + positions.tobytes()).hexdigest()
    ):
        return "output_sha256"
    original = base_v[indices]
    mag = np.linalg.norm(positions.astype(np.float64) - original, axis=1)
    limit = expected["parameters"]["max_move_mm"]
    if len(mag) and mag.max() > limit:
        return "displacement"
    if len(indices) and len(tooth_points):
        near_tooth = cKDTree(tooth_points).query(original)[0]
        if near_tooth.min() < expected["parameters"]["cervical_pin_mm"]:
            return "tooth_or_cervical_pin_moved"
    out = base_v.copy()
    out[indices] = positions
    if _self_collisions(out, faces) > _self_collisions(base_v, faces):
        return "self_intersection_regression"
    return None


def presentation_for_base(
    case_id: str,
    arch: str,
    upload_path: str | Path,
    corners: np.ndarray,
    base_info: dict[str, Any],
) -> dict[str, Any] | None:
    """M7 presentation positions for one served base, cached by content; ``None`` = raw base."""
    clinical = cp._load_clinical(case_id, arch)
    if clinical is None or not clinical.get("teeth"):
        return None
    source_sha = cp.sha256_file(Path(upload_path))
    if clinical.get("source_sha256") and clinical["source_sha256"] != source_sha:
        return None
    cervical = cp.load_presentation(case_id, arch, upload_path)
    if cervical is None or not cervical.get("teeth"):
        return None
    sets = _tooth_sets(clinical, cervical)
    if not sets:
        return None

    params = gp.DEFAULT_PARAMS
    base_v, faces = gp.weld_corners(corners)
    expected = {
        "base_fingerprint": gp.base_fingerprint(corners),
        "base_vertex_count": int(len(base_v)),
        "base_face_count": int(len(faces)),
        "topology_sha256": gp.topology_sha256(faces),
        "source_sha256": source_sha,
        "parent_artifact": {
            "prepared_base": f"prepared_active:{base_info.get('output_sha256')}",
            "base_algorithm": base_info.get("base_algorithm"),
            "clinical_teeth": f"clinical_tooth_instances:{case_id}:{arch}",
            "clinical_teeth_sha256": _teeth_digest(clinical),
            "cervical_presentation": f"cervical_presentation:{cervical.get('cache_key')}",
        },
        "parameters": asdict(params),
    }
    key = _cache_key(expected)
    cache = store_dir(case_id) / f"{arch}.{key}.gingiva.json.gz"
    rejected = store_dir(case_id) / f"{arch}.{key}.rejected.json"
    tooth_points = np.vstack(sets)
    if rejected.is_file():
        return None
    if cache.is_file():
        try:
            with gzip.open(cache, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return None
        return payload if validate(payload, base_v, faces, expected, tooth_points) is None else None

    source = trimesh.load(str(upload_path), force="mesh")
    try:
        result = gp.derive(corners, sets, source, params)
    except Exception:  # noqa: BLE001 - any engine failure means "show the raw base"
        return None
    if not result["gates_all_pass"]:
        rejected.write_text(json.dumps({"cache_key": key, "gates": result["gates"]}, indent=2))
        return None

    indices = result["moved_indices"].astype("<u4")
    positions = result["positions"][indices].astype("<f4")
    payload = {
        "schema": SCHEMA,
        "case_id": case_id,
        "arch": arch,
        "frame": FRAME,
        "geometry_class": gp.TRUTH_CLASS,
        "presentation_only": True,
        "clinical_geometry": False,
        "source_immutable": True,
        "base_immutable": True,
        "cache_key": key,
        "binding": {
            "base_fingerprint": expected["base_fingerprint"],
            "fingerprint_method": gp.FINGERPRINT_METHOD,
            "welding": gp.WELDING,
            "base_vertex_count": expected["base_vertex_count"],
            "base_face_count": expected["base_face_count"],
            "topology_sha256": expected["topology_sha256"],
        },
        "provenance": {
            "algorithm": gp.ALGORITHM,
            "algorithm_version": gp.ALGORITHM_VERSION,
            "library": _library_version(),
            "parameters": expected["parameters"],
            "source_sha256": source_sha,
            "parent_artifact": expected["parent_artifact"],
            "output_sha256": hashlib.sha256(indices.tobytes() + positions.tobytes()).hexdigest(),
            "runtime_seconds": result["runtime_seconds"],
        },
        "displacement": result["displacement"],
        "gates": result["gates"],
        "gates_all_pass": True,
        "context": result["context"],
        "metrics": result["metrics"],
        "orientation_frozen_vertices": result["orientation_frozen_vertices"],
        "moved_count": int(len(indices)),
        "moved_indices_b64": _b64(indices, "<u4"),
        "positions_b64": _b64(positions, "<f4"),
    }
    if validate(payload, base_v, faces, expected, tooth_points) is not None:
        return None
    with gzip.open(cache, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"), default=str)
    return payload


def load_presentation(
    case_id: str, arch: str, upload_path: str | Path, artifact: dict[str, Any]
) -> dict[str, Any] | None:
    """Global gingiva presentation for the arch's active R14.3 base, or ``None`` (raw base)."""
    base = served_base(artifact)
    if base is None:
        return None
    corners, info = base
    return presentation_for_base(case_id, arch, upload_path, corners, info)
