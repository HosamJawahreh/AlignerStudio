"""Screen 2 automatic scan preparation: Upper Extrude → Clean, then Lower Extrude → Clean.

Each step is an ordinary preparation job (same engine, provenance and lineage as the manual
Edit Scans tools). The per-arch record lives in ``artifact["preparation"]["auto_preparation"]``
so a refresh or restart re-derives the stage from persisted data and never claims readiness
on its own.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from domain.case.preparation import (
    AUTO_PREPARATION_ARCHES,
    AUTO_PREPARATION_RECIPE_VERSION,
    AUTO_PREPARATION_SCHEMA,
    ScanPreparationStage,
    auto_preparation_fingerprint,
    auto_preparation_recipe,
    evaluate_arch_preparation_stage,
    evaluate_case_preparation_stage,
)
from engines.geometry.dental_base_contour import (
    METHOD as EXTRUDE_METHOD,
    METHOD_VERSION as EXTRUDE_METHOD_VERSION,
)
from engines.geometry.preparation_jobs import (
    get_preparation_job,
    run_preparation_job,
    submit_preparation_job,
)
from engines.geometry.scan_preparation import (
    PreparationError,
    clear_auto_preparation_mesh_cache,
    reset_preparation,
)

from app.store import case_store

_lock = threading.RLock()
_runs: dict[str, dict[str, Any]] = {}
_verified_outputs: dict[tuple[str, int, int], str] = {}
# Test seam: replaces the background thread start (receives the run callable).
_spawn: Callable[[Callable[[], None]], None] | None = None


class AutoPreparationActive(PreparationError):
    """Manual preparation is refused while the automatic preparation runs."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _intake(case: Any, arch: str) -> dict[str, Any] | None:
    return next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )


def _session(artifact: dict[str, Any]) -> dict[str, Any]:
    from engines.geometry.scan_preparation import _session as engine_session

    return engine_session(artifact)


def is_auto_preparation_active(case_id: str) -> bool:
    with _lock:
        run = _runs.get(case_id)
        return bool(run and run.get("active"))


def guard_manual_preparation(case_id: str) -> None:
    if is_auto_preparation_active(case_id):
        raise AutoPreparationActive(
            "Automatic scan preparation is running. Editing is available when it finishes."
        )


def _active_output_verified(session: dict[str, Any]) -> bool | None:
    active = session.get("active") or {}
    path = active.get("output_path")
    expected = active.get("output_sha256")
    if not path or not expected:
        return None
    file = Path(str(path))
    if not file.is_file():
        return False
    stat = file.stat()
    key = (str(file), int(stat.st_size), int(stat.st_mtime_ns))
    digest = _verified_outputs.get(key)
    if digest is None:
        hasher = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        _verified_outputs[key] = digest
    return digest == expected


def _arch_stage(case: Any, arch: str, *, run_active: bool) -> dict[str, Any] | None:
    artifact = _intake(case, arch)
    if artifact is None:
        return None
    session = artifact.get("preparation") if isinstance(artifact.get("preparation"), dict) else {}
    verified = None
    record = (session or {}).get("auto_preparation")
    if isinstance(record, dict) and record.get("state") == "ready":
        verified = _active_output_verified(session)
    return evaluate_arch_preparation_stage(
        session,
        artifact.get("sha256"),
        arch=arch,
        extrude_method_version=EXTRUDE_METHOD_VERSION,
        run_active=run_active,
        active_output_verified=verified,
    )


def _public_record(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None
    return {key: value for key, value in record.items() if key != "history"}


def auto_preparation_status(case: Any) -> dict[str, Any]:
    with _lock:
        run = dict(_runs.get(case.id) or {})
    run_active = bool(run.get("active"))
    arches: dict[str, dict[str, Any] | None] = {}
    for arch in AUTO_PREPARATION_ARCHES:
        arches[arch] = _arch_stage(case, arch, run_active=run_active and arch in run.get("arches", ()))
    summary = evaluate_case_preparation_stage(arches)
    if run_active and summary["stage"] != ScanPreparationStage.PREPARING_SCAN.value:
        summary["stage"] = ScanPreparationStage.PREPARING_SCAN.value
    return {
        "schema": AUTO_PREPARATION_SCHEMA,
        "case_id": case.id,
        "stage": summary["stage"],
        "reasons": summary["reasons"],
        "manual_in_progress": [] if run_active else _manual_in_progress(case, arches),
        "recipe_version": AUTO_PREPARATION_RECIPE_VERSION,
        "run": {
            "run_id": run.get("run_id"),
            "active": run_active,
            "current_arch": run.get("current_arch"),
            "current_step": run.get("current_step"),
            "current_step_progress": _current_step_progress(run),
            "started_at": run.get("started_at"),
            "ended_at": run.get("ended_at"),
        }
        if run
        else None,
        "arches": {
            arch: None
            if item is None
            else {
                "stage": item["stage"],
                "origin": item["origin"],
                "manually_modified": item["manually_modified"],
                "reasons": item["reasons"],
                "source_sha256": item["source_sha256"],
                "record": _public_record(item.get("record")),
            }
            for arch, item in arches.items()
        },
        "fixture_used": False,
    }


def _new_record(case: Any, artifact: dict[str, Any], arch: str, run_id: str) -> dict[str, Any]:
    session = _session(artifact)
    previous = session.get("auto_preparation")
    history = []
    if isinstance(previous, dict):
        history = list(previous.get("history") or [])
        history.append(_public_record(previous))
    return {
        "schema": AUTO_PREPARATION_SCHEMA,
        "recipe_version": AUTO_PREPARATION_RECIPE_VERSION,
        "recipe_fingerprint": auto_preparation_fingerprint(
            arch, extrude_method_version=EXTRUDE_METHOD_VERSION
        ),
        "case_id": case.id,
        "arch": arch,
        "run_id": run_id,
        "state": "queued",
        "source_artifact_id": artifact.get("artifact_id"),
        "source_sha256": artifact.get("sha256"),
        "parent_artifact": {
            "role": "SOURCE_UPLOAD",
            "artifact_id": artifact.get("artifact_id"),
            "sha256": artifact.get("sha256"),
        },
        "steps": [
            {
                "operation": step["operation"],
                "parameters": step["parameters"],
                "state": "pending",
                "job_id": None,
                "output_sha256": None,
                "started_at": None,
                "ended_at": None,
            }
            for step in auto_preparation_recipe(arch)
        ],
        "extrude": None,
        "clean": None,
        "prepared_sha256": None,
        "prepared_artifact_id": None,
        "queued_at": _now(),
        "started_at": None,
        "ended_at": None,
        "error": None,
        "fixture_used": False,
        "synthetic_anatomy": False,
        "history": history[-10:],
    }


def _owned_partial(session: dict[str, Any], arch: str) -> bool:
    """True when every recorded operation came from an earlier automatic attempt."""
    operations = list(session.get("operations") or [])
    recipe = auto_preparation_recipe(arch)
    if len(operations) > len(recipe):
        return False
    for item, step in zip(operations, recipe, strict=False):
        if item.get("operation") != step["operation"]:
            return False
    return True


def _manual_in_progress(case: Any, arches: dict[str, dict[str, Any] | None]) -> list[str]:
    """Arches not ready whose recorded edits are the doctor's own; automatic runs never overwrite them."""
    manual: list[str] = []
    for arch, entry in arches.items():
        if entry is None or entry["stage"] == ScanPreparationStage.READY_FOR_MARKERS.value:
            continue
        artifact = _intake(case, arch) or {}
        session = artifact.get("preparation") if isinstance(artifact.get("preparation"), dict) else {}
        if session.get("operations") and not (
            _owned_partial(session, arch) and isinstance(session.get("auto_preparation"), dict)
        ):
            manual.append(arch)
    return manual


def start_auto_preparation(case: Any, *, retry: bool = False) -> dict[str, Any]:
    """Start (or retry) the automatic preparation. Idempotent while a run is active."""
    with _lock:
        if is_auto_preparation_active(case.id):
            return auto_preparation_status(case)
        status = auto_preparation_status(case)
        stage = status["stage"]
        if stage == ScanPreparationStage.READY_FOR_MARKERS.value:
            return status
        if stage == ScanPreparationStage.PREPARATION_FAILED.value and not retry:
            return status
        missing = [arch for arch in AUTO_PREPARATION_ARCHES if _intake(case, arch) is None]
        if missing:
            return status
        plan: list[str] = []
        for arch in AUTO_PREPARATION_ARCHES:
            entry = status["arches"][arch] or {}
            if entry.get("stage") == ScanPreparationStage.READY_FOR_MARKERS.value:
                continue
            artifact = _intake(case, arch)
            session = _session(artifact)
            if session.get("operations"):
                if not _owned_partial(session, arch) or not isinstance(
                    session.get("auto_preparation"), dict
                ):
                    raise PreparationError(
                        "This scan has manual edits. Reset them before automatic preparation."
                    )
            plan.append(arch)
        if not plan:
            return status
        run_id = str(uuid4())
        for arch in plan:
            artifact = _intake(case, arch)
            session = _session(artifact)
            session["auto_preparation"] = _new_record(case, artifact, arch, run_id)
        _runs[case.id] = {
            "run_id": run_id,
            "active": True,
            "arches": tuple(plan),
            "current_arch": None,
            "current_step": None,
            "started_at": _now(),
            "ended_at": None,
        }
        case_store.update(case)

    def work() -> None:
        try:
            _run(case, run_id, plan)
        finally:
            with _lock:
                run = _runs.get(case.id)
                if run and run.get("run_id") == run_id:
                    run["active"] = False
                    run["current_arch"] = None
                    run["current_step"] = None
                    run["ended_at"] = _now()

    if _spawn is not None:
        _spawn(work)
    else:
        threading.Thread(target=work, name=f"auto-prep-{case.id[:8]}", daemon=True).start()
    return auto_preparation_status(case)


def _persist(case: Any) -> None:
    case_store.update(case)


def _fail_record(case: Any, record: dict[str, Any], code: str, message: str) -> None:
    record["state"] = "failed"
    record["ended_at"] = _now()
    record["error"] = {"code": code, "message": message}
    for step in record["steps"]:
        if step["state"] in {"pending", "running"}:
            step["state"] = "skipped" if step["state"] == "pending" else "failed"
            step["ended_at"] = step["ended_at"] or record["ended_at"]
    _persist(case)


def _set_progress(case_id: str, arch: str | None, step: str | None, job_id: str | None = None) -> None:
    with _lock:
        run = _runs.get(case_id)
        if run is not None:
            run["current_arch"] = arch
            run["current_step"] = step
            run["current_job_id"] = job_id


def _current_step_progress(run: dict[str, Any]) -> float | None:
    """Real checkpoint progress (0–1) of the job executing the current step, if any."""
    job_id = run.get("current_job_id")
    if not run.get("active") or not job_id:
        return None
    job = get_preparation_job(str(job_id)) or {}
    value = job.get("progress")
    if not isinstance(value, (int, float)):
        return None
    return max(0.0, min(1.0, float(value)))


def _run(case: Any, run_id: str, plan: list[str]) -> None:
    for index, arch in enumerate(plan):
        artifact = _intake(case, arch)
        session = _session(artifact) if artifact is not None else {}
        record = session.get("auto_preparation") if artifact is not None else None
        if artifact is None or not isinstance(record, dict) or record.get("run_id") != run_id:
            return
        if not _run_arch(case, artifact, record, arch):
            for later in plan[index + 1 :]:
                other = _intake(case, later)
                other_record = _session(other).get("auto_preparation") if other else None
                if isinstance(other_record, dict) and other_record.get("run_id") == run_id:
                    _fail_record(
                        case,
                        other_record,
                        "NOT_STARTED",
                        f"Not started because {arch} preparation failed.",
                    )
            return


def _run_arch(case: Any, artifact: dict[str, Any], record: dict[str, Any], arch: str) -> bool:
    session = _session(artifact)
    source_sha = str(artifact.get("sha256") or "")
    record["state"] = "running"
    record["started_at"] = _now()
    _persist(case)
    try:
        if session.get("operations"):
            reset_preparation(artifact)
            _persist(case)
        for step in record["steps"]:
            if _intake(case, arch) is not artifact:
                _fail_record(case, record, "SUPERSEDED", "The scan was replaced during preparation.")
                return False
            _set_progress(case.id, arch, step["operation"])
            step["state"] = "running"
            step["started_at"] = _now()
            _persist(case)
            job = submit_preparation_job(
                artifact,
                case_id=case.id,
                arch=arch,
                operation=step["operation"],
                parameters=dict(step["parameters"]),
                mode="apply",
                on_persist=lambda: _persist(case),
                schedule=False,
                retain_auto_preparation_mesh=step["operation"] == "extrude_base",
                reuse_auto_preparation_mesh=step["operation"] == "cleanup",
            )
            step["job_id"] = job["job_id"]
            _set_progress(case.id, arch, step["operation"], job["job_id"])
            finished = run_preparation_job(job["job_id"]) or {}
            step["ended_at"] = _now()
            if finished.get("state") != "completed":
                error = finished.get("error") or {}
                step["state"] = "failed"
                _fail_record(
                    case,
                    record,
                    str(error.get("code") or "PREPARATION_FAILED"),
                    str(error.get("message") or "Preparation step failed."),
                )
                return False
            step["state"] = "completed"
            step["output_sha256"] = finished.get("output_artifact_hash")
            version = (session.get("versions") or [{}])[-1]
            details = version.get("operation_details") or {}
            if step["operation"] == "extrude_base":
                record["extrude"] = {
                    "method": version.get("algorithm") or EXTRUDE_METHOD,
                    "method_version": version.get("method_version") or EXTRUDE_METHOD_VERSION,
                    "parameterization": details.get("base_parameterization"),
                    "resolved_base_depth_mm": details.get("base_height"),
                    "loft": details.get("loft"),
                    "fail_closed": details.get("fail_closed"),
                    "floor_fill_method": details.get("floor_fill_method"),
                    "input_parameters": version.get("parameters"),
                    "job_id": job["job_id"],
                    "output_sha256": step["output_sha256"],
                }
            else:
                record["clean"] = {
                    "method": version.get("algorithm"),
                    "method_version": version.get("library_version"),
                    "library": version.get("library"),
                    "parameters": version.get("parameters"),
                    "job_id": job["job_id"],
                    "output_sha256": step["output_sha256"],
                }
            _persist(case)
        active = session.get("active") or {}
        record["state"] = "ready"
        record["prepared_sha256"] = active.get("output_sha256")
        record["prepared_artifact_id"] = active.get("artifact_id")
        record["ended_at"] = _now()
        record["error"] = None
        _persist(case)
        return True
    except Exception as exc:  # noqa: BLE001 - the failure must be recorded, not raised
        message = str(exc) if isinstance(exc, PreparationError) else exc.__class__.__name__
        _fail_record(case, record, "PREPARATION_FAILED", message)
        return False
    finally:
        clear_auto_preparation_mesh_cache(source_sha)
        _set_progress(case.id, None, None)


def reset_auto_preparation_runs() -> None:
    """Test helper: forget in-memory runs (persisted records stay on the case)."""
    with _lock:
        _runs.clear()
        _verified_outputs.clear()
