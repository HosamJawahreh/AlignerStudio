"""Process-local boundary compute jobs for Adjust Boundaries.

Same contract as the reconstruction / preparation jobs (job_id, state, phase,
progress, message; poll by GET). Arches run concurrently and report per-arch state so
the UI can show "Computing boundaries… Upper ✓ Lower …" honestly.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, Callable

from app.boundary_review_service import (
    DEFAULT_VARIANT,
    BoundaryReviewError,
    case_arches,
    compute_arch_boundaries,
    package_is_current,
)

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_CASE_ACTIVE: dict[str, str] = {}
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="boundary-compute")

ArchComputer = Callable[..., dict[str, Any]]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _message(arches: dict[str, dict[str, Any]], state: str) -> str:
    marks = {"completed": "✓", "failed": "✗", "processing": "…", "queued": "…"}
    parts = " ".join(
        f"{arch.capitalize()} {marks.get(info['state'], '…')}" for arch, info in arches.items()
    )
    if state == "completed":
        return f"Boundaries computed. {parts}"
    if state == "failed":
        return f"Boundary computation failed. {parts}"
    return f"Computing boundaries… {parts}"


def _public(job: dict[str, Any]) -> dict[str, Any]:
    arches = {arch: dict(info) for arch, info in job["arches"].items()}
    done = sum(1 for info in arches.values() if info["state"] in {"completed", "failed"})
    return {
        "job_id": job["job_id"],
        "case_id": job["case_id"],
        "kind": "boundary_compute",
        "state": job["state"],
        "phase": job["phase"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "ended_at": job.get("ended_at"),
        "error": job.get("error"),
        "result": job.get("result"),
        "progress_mode": "determinate",
        "progress": round(done / max(1, len(arches)), 3),
        "message": _message(arches, job["state"]),
        "variant": job["variant"],
        "arches": arches,
    }


def get_boundary_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return _public(job) if job else None


def get_active_boundary_job(case_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job_id = _CASE_ACTIVE.get(case_id)
        job = _JOBS.get(job_id) if job_id else None
        return _public(job) if job else None


def reset_boundary_jobs() -> None:
    with _LOCK:
        _JOBS.clear()
        _CASE_ACTIVE.clear()


def submit_boundary_job(
    case_id: str,
    *,
    variant: str = DEFAULT_VARIANT,
    markers_by_arch: dict[str, list[list[float]] | None] | None = None,
    force: bool = False,
    computer: ArchComputer = compute_arch_boundaries,
) -> dict[str, Any]:
    """Start (or join) the boundary job for a case.

    A running job for the case is returned instead of starting a second one. Arches
    whose persisted package already matches the current upload are reused unless
    ``force`` is set, so re-entering Adjust keeps doctor edits and acceptances.
    """
    arches = case_arches(case_id)
    if not arches:
        raise BoundaryReviewError("Case has no uploaded arches")
    with _LOCK:
        active_id = _CASE_ACTIVE.get(case_id)
        active = _JOBS.get(active_id) if active_id else None
        if active and active["state"] == "processing":
            return _public(active)
    reuse = {arch: (not force) and package_is_current(case_id, arch) for arch in arches}
    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "job_id": job_id,
        "case_id": case_id,
        "state": "processing",
        "phase": "COMPUTING_BOUNDARIES",
        "created_at": _now(),
        "started_at": _now(),
        "ended_at": None,
        "error": None,
        "result": None,
        "variant": variant,
        "arches": {
            arch: {
                "state": "completed" if reuse[arch] else "queued",
                "reused": reuse[arch],
                "started_at": None,
                "ended_at": _now() if reuse[arch] else None,
                "runtime_ms": 0.0 if reuse[arch] else None,
                "error": None,
            }
            for arch in arches
        },
    }
    with _LOCK:
        _JOBS[job_id] = job
        _CASE_ACTIVE[case_id] = job_id

    pending = [arch for arch in arches if not reuse[arch]]
    if not pending:
        _finish(job_id)
        return get_boundary_job(job_id) or _public(job)

    def _run(arch: str) -> None:
        with _LOCK:
            info = _JOBS[job_id]["arches"][arch]
            info["state"] = "processing"
            info["started_at"] = _now()
        t0 = time.perf_counter()
        try:
            computer(
                case_id,
                arch,
                variant=variant,
                markers=(markers_by_arch or {}).get(arch),
            )
            outcome: dict[str, Any] = {"state": "completed", "error": None}
        except Exception as error:  # noqa: BLE001 - job boundary, surfaced to UI
            outcome = {
                "state": "failed",
                "error": {
                    "code": "BOUNDARY_COMPUTE_FAILED",
                    "message": str(error),
                    "technical": traceback.format_exc()[-1500:],
                },
            }
        with _LOCK:
            info = _JOBS[job_id]["arches"][arch]
            info.update(outcome)
            info["ended_at"] = _now()
            info["runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        _finish(job_id)

    for arch in pending:
        _EXECUTOR.submit(_run, arch)
    return get_boundary_job(job_id) or _public(job)


def _finish(job_id: str) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        states = [info["state"] for info in job["arches"].values()]
        if any(state in {"queued", "processing"} for state in states):
            return
        failed = [arch for arch, info in job["arches"].items() if info["state"] == "failed"]
        job["state"] = "failed" if failed else "completed"
        job["phase"] = "FAILED" if failed else "COMPUTED"
        job["ended_at"] = _now()
        if failed:
            job["error"] = {
                "code": "BOUNDARY_COMPUTE_FAILED",
                "message": "; ".join(
                    f"{arch}: {job['arches'][arch]['error']['message']}" for arch in failed
                ),
            }


__all__ = [
    "get_active_boundary_job",
    "get_boundary_job",
    "reset_boundary_jobs",
    "submit_boundary_job",
]
