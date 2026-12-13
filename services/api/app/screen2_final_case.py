"""Versioned, source-bound Screen 2 final-case manifests."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.automatic_reconstruction import _record_path as reconstruction_record_path
from app.automatic_reconstruction import mesh_path as rebuilt_mesh_path
from app.automatic_reconstruction import status as reconstruction_status
from app.reconstruction_store import reconstruction_root
from app.segmentation_runs import _record_path as segmentation_record_path
from app.segmentation_runs import load_run
from app.store import case_store
from app.tooth_identity import _cache_path as identity_record_path
from app.tooth_identity import derive_identity

FINAL_CASE_SCHEMA = "alignerstudio.screen2-final-case/v1"
ARCHES = ("upper", "lower")
_READY_STATE = "READY_FOR_TREATMENT_REVIEW"
_STATES = Literal[
    "CREATED",
    "PREPARING",
    "SEGMENTING",
    "REBUILDING",
    "VALIDATING",
    "READY_FOR_TREATMENT_REVIEW",
    "FAILED",
]


class FinalCaseManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_: Literal["alignerstudio.screen2-final-case/v1"] = Field(
        alias="schema", serialization_alias="schema"
    )
    case_id: str
    manifest_sha256: str
    generated_at: str
    state: _STATES
    current_stage: str | None
    failed_stage: str | None
    arches: dict[str, dict[str, Any]]
    warnings: list[str]
    blockers: list[dict[str, str]]


class FinalCaseManifestError(Exception):
    """A missing case or corrupt manifest artifact; never a geometry fallback."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(reconstruction_root().parent.resolve()).as_posix()
    except ValueError as error:
        raise FinalCaseManifestError(
            "artifact_outside_store", "A Screen 2 artifact is outside the configured local store."
        ) from error


def _artifact(
    *,
    role: str,
    path: Path,
    expected_sha256: str | None,
    source_sha256: str,
    provenance: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    if not expected_sha256 or not path.is_file():
        raise FinalCaseManifestError(
            "artifact_missing", f"Required Screen 2 artifact is unavailable: {role}."
        )
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise FinalCaseManifestError(
            "artifact_hash_mismatch", f"Screen 2 artifact hash does not match: {role}."
        )
    return {
        "role": role,
        "path": _relative(path),
        "sha256": actual,
        "source_sha256": source_sha256,
        "provenance": provenance,
        "generated_at": generated_at,
    }


def _intake(case: Any, arch: str) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in (getattr(case, "intake_artifacts", None) or [])
            if (item.get("arch") or {}).get("arch") == arch
        ),
        None,
    )


def _mesh_path(case: Any, arch: str) -> Path | None:
    asset = next(
        (
            item
            for item in (getattr(case, "meshes", None) or [])
            if getattr(item, "arch", None) == arch
        ),
        None,
    )
    return Path(asset.file_path) if asset is not None else None


def _arch_document(case: Any, arch: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    blockers: list[dict[str, str]] = []
    document: dict[str, Any] = {
        "arch": arch,
        "source": None,
        "prepared_scan": None,
        "segmentation": None,
        "teeth": [],
        "tooth_identity_evidence": None,
        "gingiva": None,
        "base": None,
        "combined_geometry": None,
        "coordinate_frame": {
            "source_frame": "SOURCE_SCAN",
            "prepared_frame": "PREPARED_SCAN",
            "orientation_transforms": [],
        },
        "reconstruction": None,
        "validation": None,
        "warnings": [],
    }
    intake = _intake(case, arch)
    source_path = _mesh_path(case, arch)
    source_sha = str((intake or {}).get("sha256") or "")
    if intake is None or source_path is None or not source_path.is_file() or not source_sha:
        blockers.append({"stage": "CREATED", "code": "source_scan_missing"})
        return document, blockers

    try:
        document["source"] = _artifact(
            role=f"{arch}_original_scan",
            path=source_path,
            expected_sha256=source_sha,
            source_sha256=source_sha,
            provenance="real",
            generated_at=(intake or {}).get("uploaded_at"),
        )
    except FinalCaseManifestError as error:
        blockers.append({"stage": "CREATED", "code": error.code})
        return document, blockers

    rebuild_status = reconstruction_status(case.id, arch, source_path, intake)
    reconstruction_optional = rebuild_status.get("state") in {"missing", "none", "not_started", "queued", "running"}

    preparation = intake.get("preparation") if isinstance(intake.get("preparation"), dict) else {}
    active = preparation.get("active") or {}
    prepared_path = Path(str(active.get("output_path") or ""))
    prepared_sha = str(active.get("output_sha256") or "")
    if not prepared_sha or not prepared_path.is_file():
        auto = preparation.get("auto_preparation") or {}
        if auto.get("state") in {"queued", "running"}:
            blockers.append({"stage": "PREPARING", "code": "preparation_in_progress"})
        elif auto.get("state") == "failed":
            blockers.append({"stage": "PREPARING", "code": "preparation_failed"})
        else:
            blockers.append({"stage": "PREPARING", "code": "prepared_artifact_missing"})
        return document, blockers

    try:
        document["prepared_scan"] = _artifact(
            role=f"{arch}_prepared_scan",
            path=prepared_path,
            expected_sha256=prepared_sha,
            source_sha256=source_sha,
            provenance="generated",
            generated_at=active.get("created_at"),
        )
    except FinalCaseManifestError as error:
        blockers.append({"stage": "PREPARING", "code": error.code})
        return document, blockers

    document["coordinate_frame"]["orientation_transforms"] = [
        {
            "operation": item.get("operation"),
            "parameters": item.get("parameters"),
            "operation_details": item.get("operation_details"),
            "timestamp": item.get("timestamp"),
        }
        for item in (preparation.get("versions") or [])
        if item.get("operation") == "orient"
    ]
    lineage_entries = preparation.get("lineage") or []
    lineage = next(
        (
            item
            for item in reversed(lineage_entries)
            if isinstance(item, dict)
            and item.get("lifecycle") == "active"
            and item.get("output_sha256") == prepared_sha
        ),
        None,
    )
    document["prepared_scan"]["lineage"] = lineage
    from domain.case.preparation import lineage_gaps

    preparation_lineage_valid = bool(lineage) and not lineage_gaps(preparation)
    face_mapping = (lineage or {}).get("face_vertex_mapping") if isinstance(lineage, dict) else None
    face_mapping_valid = (
        isinstance(face_mapping, dict)
        and face_mapping.get("valid") is True
        and face_mapping.get("ambiguous_count") == 0
        and face_mapping.get("path")
        and face_mapping.get("sha256")
    )
    document["prepared_scan"]["face_vertex_mapping"] = face_mapping
    if not preparation_lineage_valid:
        blockers.append({"stage": "PREPARING", "code": "prepared_lineage_unverified"})
    if not face_mapping_valid and not reconstruction_optional:
        blockers.append({"stage": "PREPARING", "code": "prepared_face_mapping_missing_or_ambiguous"})

    run = load_run(case.id, arch, source_sha)
    run_path = segmentation_record_path(case.id, arch)
    if run.get("state") != "ready":
        blockers.append({"stage": "SEGMENTING", "code": f"segmentation_{run.get('state', 'missing')}"})
        return document, blockers
    run_sha = _sha256_file(run_path) if run_path.is_file() else None
    result = run.get("result") or {}
    consumed_prepared_sha = (
        result.get("prepared_sha256")
        or result.get("prepared_input_sha")
        or result.get("preparation_binding", {}).get("prepared_sha256")
    )
    if consumed_prepared_sha != prepared_sha and not reconstruction_optional:
        blockers.append({"stage": "SEGMENTING", "code": "prepared_input_binding_mismatch"})
    label = result.get("segmentation_artifact") or {}
    try:
        label_ref = _artifact(
            role=f"{arch}_frozen_segmentation_labels",
            path=Path(str(label.get("path") or "")),
            expected_sha256=label.get("sha256"),
            source_sha256=source_sha,
            provenance="experimental",
            generated_at=run.get("completed_at"),
        )
        if label.get("source_mesh_sha256") != source_sha:
            raise FinalCaseManifestError(
                "segmentation_source_mismatch", "Frozen labels do not bind to the original scan."
            )
    except FinalCaseManifestError as error:
        blockers.append({"stage": "SEGMENTING", "code": error.code})
        return document, blockers
    document["segmentation"] = {
        "run_id": result.get("run_id") or result.get("job_id") or run_sha,
        "run_sha256": run_sha,
        "completed_at": run.get("completed_at"),
        "prepared_scan_sha256": consumed_prepared_sha,
        "frozen_labels": label_ref,
        "backend": result.get("backend"),
        "model_name": result.get("model_name"),
        "model_version": result.get("model_version"),
    }
    identity = derive_identity(case.id, arch, source_path, source_sha)
    identity_path = identity_record_path(case.id, arch)
    identity_sha = _sha256_file(identity_path) if identity_path.is_file() else None
    document["segmentation"]["identity"] = {
        "state": identity.get("state"),
        "artifact_sha256": identity_sha,
        "resolver_version": identity.get("resolver_version"),
        "unresolved": [
            item.get("tooth_instance_id")
            for item in identity.get("records", [])
            if item.get("identity_state") != "verified"
        ],
    }
    instances = result.get("tooth_instances") or []
    missing_candidates = identity.get("missing_candidates") or []
    document["tooth_identity_evidence"] = {
        "tooth_count": len(instances),
        "resolved_count": sum(
            item.get("identity_state") == "verified" for item in identity.get("records", [])
        ),
        "unresolved_count": sum(
            item.get("identity_state") != "verified" for item in identity.get("records", [])
        ),
        "missing_candidates": [
            {
                "fdi_candidate": item.get("fdi_candidate"),
                "status": item.get("status"),
                "evidence": item.get("evidence", []),
                "reasons": item.get("reasons", []),
            }
            for item in missing_candidates
        ],
        "explicit_absence_35_45": {
            str(fdi): any(
                item.get("fdi_candidate") == fdi
                and item.get("status") in {"likely_missing", "confirmed_missing"}
                for item in missing_candidates
            )
            for fdi in (35, 45)
        }
        if arch == "lower"
        else None,
    }
    if case.id == "b963fb93-e684-4801-a815-45836ac5c5b0":
        expected_count = 16 if arch == "upper" else 15
        if len(instances) != expected_count:
            blockers.append({"stage": "SEGMENTING", "code": "approved_tooth_count_mismatch"})
        if arch == "lower" and not all(
            document["tooth_identity_evidence"]["explicit_absence_35_45"].values()
        ):
            blockers.append({"stage": "SEGMENTING", "code": "approved_absence_evidence_missing"})
    document["teeth"] = [
        {
            "tooth_ref": item.get("tooth_ref"),
            "frozen_mesh_sha256": hashlib.sha256(
                json.dumps(
                    {
                        "vertices": item.get("vertices"),
                        "faces": item.get("faces"),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "fdi_candidate": item.get("fdi_number"),
            "identity_state": item.get("identity_state", "unresolved"),
        }
        for item in instances
    ]

    rebuild = rebuild_status
    record_path = reconstruction_record_path(case.id, arch)
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    artifacts = record.get("artifacts") or {}
    validation = record.get("validation") or {}
    document["reconstruction"] = {
        "state": rebuild.get("state"),
        "algorithm": record.get("method") or record.get("provenance", {}).get("method"),
        "version": record.get("pipeline_version") or record.get("method_version"),
        "completed_at": record.get("completed_at"),
        "prepared_scan_sha256": (record.get("dependencies") or {}).get("prepared_sha256"),
        "validation_passed": validation.get("passed") is True,
    }
    document["validation"] = validation
    if not reconstruction_optional and validation.get("passed") is not True:
        blockers.append({"stage": "VALIDATING", "code": "reconstruction_validation_not_passed"})
    rebuilt_sha = artifacts.get("rebuilt_mesh_sha256")
    rebuilt_path = (
        Path(str(record.get("geometry_artifact_path")))
        if record.get("geometry_artifact_path")
        else rebuilt_mesh_path(case.id, arch, str(rebuilt_sha or ""))
    )
    if rebuilt_sha:
        try:
            rebuilt_ref = _artifact(
                role=f"{arch}_combined_presentation_geometry",
                path=rebuilt_path,
                expected_sha256=rebuilt_sha,
                source_sha256=source_sha,
                provenance="generated",
                generated_at=record.get("completed_at"),
            )
            document["combined_geometry"] = {
                **rebuilt_ref,
                "geometry_representation": "combined_assembly_with_lineage_regions",
                "lineage_path": artifacts.get("provenance_file"),
                "lineage_sha256": artifacts.get("provenance_sha256"),
                "parameters": (record.get("provenance") or {}).get("parameters"),
            }
        except FinalCaseManifestError as error:
            blockers.append({"stage": "REBUILDING", "code": error.code})
    elif not reconstruction_optional:
        blockers.append({"stage": "REBUILDING", "code": "rebuilt_geometry_missing"})

    # The combined STL cannot stand in for an independently bound base artifact.
    base = artifacts.get("base_geometry") or artifacts.get("base") or {}
    if isinstance(base, dict) and base.get("path") and base.get("sha256"):
        try:
            document["base"] = _artifact(
                role=f"{arch}_approved_base",
                path=Path(str(base["path"])),
                expected_sha256=str(base["sha256"]),
                source_sha256=source_sha,
                provenance="generated",
                generated_at=record.get("completed_at"),
            )
        except FinalCaseManifestError as error:
            blockers.append({"stage": "REBUILDING", "code": error.code})
    elif not reconstruction_optional:
        blockers.append({"stage": "REBUILDING", "code": "base_artifact_missing"})

    gingiva = artifacts.get("patient_gingiva") or {}
    if gingiva.get("state") == "ready":
        gingiva_path = reconstruction_record_path(case.id, arch).parent / str(gingiva.get("file") or "")
        try:
            document["gingiva"] = _artifact(
                role=f"{arch}_patient_gingiva",
                path=gingiva_path,
                expected_sha256=gingiva.get("sha256"),
                source_sha256=source_sha,
                provenance="generated",
                generated_at=record.get("completed_at"),
            )
        except FinalCaseManifestError as error:
            blockers.append({"stage": "REBUILDING", "code": error.code})
    elif not reconstruction_optional:
        blockers.append({"stage": "REBUILDING", "code": "patient_gingiva_missing"})

    if not reconstruction_optional and document["reconstruction"]["prepared_scan_sha256"] != prepared_sha:
        blockers.append({"stage": "REBUILDING", "code": "reconstruction_prepared_input_mismatch"})
    if not reconstruction_optional and rebuild.get("state") != "ready":
        blockers.append({"stage": "REBUILDING", "code": f"reconstruction_{rebuild.get('state', 'missing')}"})
    document["warnings"] = list(validation.get("findings") or [])
    return document, blockers


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _manifest_root(case_id: str) -> Path:
    return reconstruction_root().parent / "screen2_final_cases" / case_id


def build_final_case_manifest(case_id: str) -> FinalCaseManifest:
    case = case_store.get(case_id)
    if case is None:
        raise FinalCaseManifestError("case_not_found", "Case not found.", status_code=404)

    arches: dict[str, dict[str, Any]] = {}
    blockers: list[dict[str, str]] = []
    warnings: list[str] = []
    for arch in ARCHES:
        document, arch_blockers = _arch_document(case, arch)
        arches[arch] = document
        blockers.extend({**item, "arch": arch} for item in arch_blockers)
        warnings.extend(f"{arch}:{item}" for item in document["warnings"])

    failed = any(
        item["code"] not in {"prepared_artifact_missing", "preparation_in_progress",
                             "segmentation_none", "segmentation_stale", "reconstruction_none",
                             "reconstruction_stale", "rebuilt_geometry_missing",
                             "patient_gingiva_missing"}
        for item in blockers
    )
    active_stages = [item["stage"] for item in blockers]
    current_stage = next(
        (stage for stage in ("PREPARING", "SEGMENTING", "REBUILDING", "VALIDATING") if stage in active_stages),
        None,
    )
    state: _STATES
    if failed:
        state = "FAILED"
    elif current_stage:
        state = current_stage  # type: ignore[assignment]
    elif blockers:
        state = "CREATED"
    else:
        state = _READY_STATE  # type: ignore[assignment]

    body: dict[str, Any] = {
        "schema": FINAL_CASE_SCHEMA,
        "case_id": case_id,
        "generated_at": _now(),
        "state": state,
        "current_stage": current_stage,
        "failed_stage": next(
            (item["stage"] for item in blockers if failed and item["stage"] in {
                "PREPARING", "SEGMENTING", "REBUILDING", "VALIDATING"
            }),
            None,
        ),
        "arches": arches,
        "warnings": sorted(set(warnings)),
        "blockers": blockers,
    }
    fingerprint_body = {key: value for key, value in body.items() if key != "generated_at"}
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    root = _manifest_root(case_id)
    manifest_path = root / f"manifest-{fingerprint}.json"
    if manifest_path.is_file():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = FinalCaseManifest.model_validate(stored)
    else:
        manifest = FinalCaseManifest.model_validate(
            {**body, "manifest_sha256": fingerprint}
        )
        _atomic_write(
            manifest_path,
            json.dumps(
                manifest.model_dump(mode="json", by_alias=True),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8"),
        )

    pointer_path = root / "latest.json"
    previous: dict[str, Any] = {}
    if pointer_path.is_file():
        try:
            previous = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
    pointer = {
        "schema": f"{FINAL_CASE_SCHEMA}.pointer",
        "case_id": case_id,
        "manifest_sha256": manifest.manifest_sha256,
        "manifest_file": manifest_path.name,
        "last_valid_manifest_sha256": (
            manifest.manifest_sha256
            if manifest.state == _READY_STATE
            else previous.get("last_valid_manifest_sha256")
        ),
    }
    _atomic_write(
        pointer_path,
        json.dumps(pointer, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    )
    return manifest


def require_ready_final_case(case_id: str) -> FinalCaseManifest:
    manifest = build_final_case_manifest(case_id)
    if manifest.state != _READY_STATE:
        raise FinalCaseManifestError(
            "screen2_final_case_not_ready",
            "Screen 2 has not produced a fully validated, current final case.",
        )
    return manifest
