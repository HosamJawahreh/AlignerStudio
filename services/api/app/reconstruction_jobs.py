"""Case binding for UX-2R reconstruction rebuild jobs.

R10: reconstruction source is materialized from CURRENT case uploads + labels.
The global fixture STL directory is never opened as mesh input for live Create Case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engines.reconstruction.case_source import CaseSourceError, materialize_case_reconstruction_source
from engines.reconstruction.jobs import (
    ReconstructionInputError,
    ReconstructionJobConflict,
    get_active_reconstruction_job,
    get_reconstruction_job,
    submit_reconstruction_job,
)

from app.reconstruction_store import case_reconstruction_dir, fixture_root, save_latest
from app.store import case_store


def _case_arch_uploads(case_id: str) -> dict[str, Path]:
    case = case_store.get(case_id)
    if case is None:
        raise ReconstructionInputError(f"Case not found: {case_id}")
    uploads: dict[str, Path] = {}
    for asset in case.meshes:
        arch = str(getattr(asset, "arch", "") or "")
        path = Path(str(getattr(asset, "file_path", "") or ""))
        if arch in {"upper", "lower"} and path.is_file():
            uploads[arch] = path
    if not uploads:
        raise ReconstructionInputError(f"Case {case_id} has no uploaded meshes for reconstruction.")
    return uploads


def _persisted_label_paths(case_id: str) -> dict[str, Path]:
    root = case_reconstruction_dir(case_id) / "segmentation_labels"
    out: dict[str, Path] = {}
    for arch in ("upper", "lower"):
        path = root / f"{arch}.json"
        if path.is_file():
            out[arch] = path
    return out


def _tooth_meshes_from_segmentation_record(case_id: str) -> dict[str, list[dict[str, Any]]]:
    case = case_store.get(case_id)
    if case is None:
        return {}
    record = getattr(case, "segmentation_results", None)
    if not isinstance(record, dict):
        return {}
    by_arch: dict[str, list[dict[str, Any]]] = {"upper": [], "lower": []}
    arches = record.get("arches") if isinstance(record.get("arches"), dict) else {}
    for arch, payload in arches.items():
        if arch not in by_arch or not isinstance(payload, dict):
            continue
        teeth = payload.get("tooth_instances") or []
        if isinstance(teeth, (list, tuple)):
            by_arch[arch] = [dict(item) for item in teeth if isinstance(item, dict)]
    return by_arch


def persist_arch_vertex_labels(
    case_id: str,
    arch: str,
    instances: list[int] | tuple[int, ...],
    *,
    source_mesh_sha256: str | None = None,
    label_source: str,
) -> Path:
    """Persist per-vertex instance labels for later case-sourced reconstruction."""
    root = case_reconstruction_dir(case_id) / "segmentation_labels"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{arch}.json"
    payload = {
        "case_id": case_id,
        "arch": arch,
        "instances": [int(v) for v in instances],
        "source_mesh_sha256": source_mesh_sha256,
        "label_source": label_source,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path


def _write_doctor_boundaries(
    source_root: Path,
    case_id: str,
    arches: list[str],
    boundary_snapshot: dict[str, Any] | None,
) -> None:
    """Remesh input: accepted review polylines when a snapshot is given, else edit overrides."""
    from app.boundary_store import load_doctor_boundary_overrides

    for arch in arches:
        if boundary_snapshot is not None:
            teeth = [
                {
                    "tooth_instance_id": int(item["tooth_instance_id"]),
                    "boundary_vertices": item["boundary_vertices"],
                    "fingerprint": item["fingerprint"],
                    "accepted_at": item.get("accepted_at"),
                    "edited": bool(item.get("edited")),
                    "provenance": "doctor_acceptance",
                }
                for item in (boundary_snapshot.get("arches") or {}).get(arch) or []
                if item.get("boundary_vertices")
            ]
        else:
            teeth = [
                {"tooth_instance_id": tid, "boundary_vertices": poly}
                for tid, poly in load_doctor_boundary_overrides(case_id, arch).items()
            ]
        if not teeth:
            continue
        (source_root / f"{arch}_doctor_boundaries.json").write_text(
            json.dumps({"case_id": case_id, "arch": arch, "teeth": teeth}),
            encoding="utf-8",
        )


def submit_case_reconstruction_job(
    case_id: str, *, boundary_snapshot: dict[str, Any] | None = None
) -> dict[str, Any]:
    uploads = _case_arch_uploads(case_id)
    source_root = case_reconstruction_dir(case_id) / "reconstruction_source"
    try:
        materialization = materialize_case_reconstruction_source(
            case_id=case_id,
            output_root=source_root,
            arch_uploads=uploads,
            tooth_meshes_by_arch=_tooth_meshes_from_segmentation_record(case_id),
            persisted_labels_by_arch=_persisted_label_paths(case_id),
            # Labels may bind by SHA to the verified artifact JSON — never the fixture STL.
            artifact_label_root=fixture_root(),
        )
    except CaseSourceError as error:
        raise ReconstructionInputError(str(error)) from error

    if materialization.fixture_stl_used:
        raise ReconstructionInputError("Refusing reconstruction that used fixture STL bytes.")

    _write_doctor_boundaries(
        Path(materialization.source_root), case_id, sorted(uploads.keys()), boundary_snapshot
    )
    boundary_provenance = (
        None
        if boundary_snapshot is None
        else {
            "version": boundary_snapshot.get("version"),
            "provenance": "doctor_acceptance",
            "source_scan_sha256": boundary_snapshot.get("source_scan_sha256"),
            "teeth": {
                arch: [
                    {k: item.get(k) for k in ("tooth_instance_id", "fingerprint", "accepted_at", "via", "edited")}
                    for item in items
                ]
                for arch, items in (boundary_snapshot.get("arches") or {}).items()
            },
        }
    )

    def persist(job: dict[str, Any]) -> None:
        result = job.get("result")
        if isinstance(result, dict) and result.get("validation_ok"):
            enriched = {
                **result,
                "case_source": materialization.to_dict(),
                "fixture_stl_substituted": False,
                "boundary_review": boundary_provenance,
            }
            save_latest(case_id, enriched)

    job = submit_reconstruction_job(
        case_id=case_id,
        output_root=case_reconstruction_dir(case_id).parent,
        # Case-materialized source root — NOT the global fixture STL directory.
        fixture_root=Path(materialization.source_root),
        arches=tuple(sorted(uploads.keys())),  # type: ignore[arg-type]
        expected_segmentation_snapshot_id=None,
        on_complete=persist,
    )
    return {**job, "boundary_review": boundary_provenance}


def reconstruction_job_for_case(case_id: str, job_id: str) -> dict[str, Any] | None:
    job = get_reconstruction_job(job_id)
    if job is None or job.get("case_id") != case_id:
        return None
    return job


def active_reconstruction_job_for_case(case_id: str) -> dict[str, Any] | None:
    return get_active_reconstruction_job(case_id)


__all__ = [
    "ReconstructionInputError",
    "ReconstructionJobConflict",
    "submit_case_reconstruction_job",
    "reconstruction_job_for_case",
    "active_reconstruction_job_for_case",
    "persist_arch_vertex_labels",
]
