"""Derived FDI tooth identity for a persisted Screen 2 segmentation run (``fdi-resolver-v1``).

The segmentation run (``tooth_instances`` with ``tooth_ref`` such as ``upper:instance:4``) is read
and never modified; its ``fdi_number`` fields stay ``None``. The derived identity is a separate
artifact bound to the uploaded mesh SHA and the resolver version, cached next to the run record.
A candidate FDI is display-eligible only when its ``identity_state`` is ``verified``.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engines.identity.fdi_resolver import (
    RESOLVER_VERSION,
    IdentityProvenance,
    observations_from_tooth_instances,
    resolve_arch,
)

from app.segmentation_runs import load_run, store_dir

IDENTITY_SCHEMA = "derived_tooth_identity/v1"
MISSING_CANDIDATES_VERSION = "alignment-alternatives/v3"


def _cache_path(case_id: str, arch: str) -> Path:
    return store_dir(case_id) / f"{arch}.identity.json.gz"


def identity_artifact_sha256(case_id: str, arch: str) -> str | None:
    """SHA-256 of the persisted identity artifact bytes, or ``None`` when none is persisted."""
    import hashlib

    path = _cache_path(case_id, arch)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scan_centroid(mesh_path: Path) -> list[float] | None:
    try:
        import trimesh

        mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
        return [float(v) for v in mesh.vertices.mean(axis=0)]
    except Exception:
        return None  # optional evidence; the cervical-boundary vote still orients the arch


def derive_identity(
    case_id: str,
    arch: str,
    mesh_path: Path | None,
    source_sha256: str | None,
    *,
    run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = {"schema": IDENTITY_SCHEMA, "arch": arch, "resolver_version": RESOLVER_VERSION}
    run = run if run is not None else load_run(case_id, arch, source_sha256)
    if run["state"] != "ready":
        return {
            **base,
            "state": "not_available",
            "reason": f"segmentation_run_{run['state']}",
            "records": [],
        }

    result = run["result"] or {}
    path = _cache_path(case_id, arch)
    if path.is_file():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                cached = json.load(handle)
            cache_matches = (
                cached.get("schema") == IDENTITY_SCHEMA
                and cached.get("source_mesh_sha256") == source_sha256
                and cached.get("resolver_version") == RESOLVER_VERSION
                and cached.get("segmentation_completed_at") == run.get("completed_at")
                and cached.get("missing_candidates_version") == MISSING_CANDIDATES_VERSION
            )
            # An earlier import stored "no number" and must not hide the resolver result.
            withheld = (cached.get("provenance") or {}).get("method") == "fdi_not_inferred"
            if cache_matches and not withheld:
                return cached
        except (OSError, ValueError):
            pass

    observations = observations_from_tooth_instances(result.get("tooth_instances") or [], arch)
    provenance = IdentityProvenance(
        source_artifact=f"segmentation_run:{case_id}:{arch}",
        source_sha256=source_sha256,
        derived_from_segmentation_version=f"{result.get('model_name')}:{result.get('model_version')}",
        resolved_at=datetime.now(UTC).isoformat(),
    )
    resolved = resolve_arch(
        observations,
        arch,
        provenance=provenance,
        scan_centroid=_scan_centroid(mesh_path) if mesh_path is not None else None,
    )
    payload = {
        **base,
        "state": "derived",
        "missing_candidates_version": MISSING_CANDIDATES_VERSION,
        "source_mesh_sha256": source_sha256,
        "segmentation_completed_at": run.get("completed_at"),
        "display_rule": "show fdi_candidate only when identity_state == 'verified'",
        "identity_score_meaning": (
            "engineering evidence margin score; not a probability or clinical accuracy"
        ),
        **resolved.payload(),
    }
    _write_identity(path, payload)
    return payload


def _write_identity(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    tmp.replace(path)
