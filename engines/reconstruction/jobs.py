"""Process-local reconstruction rebuild jobs (UX-2R)."""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from adapters.toothinstancenet.fixture import ARTIFACT_ID
from engines.reconstruction.pipeline import DEFAULT_FIXTURE, run_product_reconstruction
from engines.reconstruction.status import ReconstructionPhase

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_CASE_ACTIVE: dict[str, str] = {}
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ux2r-rebuild")


class ReconstructionJobConflict(RuntimeError):
    pass


class ReconstructionInputError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _public(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "case_id": job["case_id"],
        "state": job["state"],
        "phase": job["phase"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "ended_at": job.get("ended_at"),
        "error": job.get("error"),
        "result": job.get("result"),
        "progress_mode": job.get("progress_mode", "indeterminate"),
        "message": job.get("message"),
    }


def get_reconstruction_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return _public(job) if job else None


def get_active_reconstruction_job(case_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job_id = _CASE_ACTIVE.get(case_id)
        if not job_id:
            return None
        job = _JOBS.get(job_id)
        return _public(job) if job else None


def submit_reconstruction_job(
    *,
    case_id: str,
    output_root: Path,
    fixture_root: Path | None = None,
    arches: tuple[str, ...] = ("upper", "lower"),
    expected_segmentation_snapshot_id: str | None = None,
    on_complete: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    fixture = Path(fixture_root or DEFAULT_FIXTURE)
    if not fixture.is_dir():
        raise ReconstructionInputError(f"Reconstruction source unavailable: {fixture}")
    # Live Create Case passes None. Fixture-locked callers may still assert ARTIFACT_ID.
    if (
        expected_segmentation_snapshot_id is not None
        and expected_segmentation_snapshot_id != ARTIFACT_ID
    ):
        raise ReconstructionInputError(
            f"stale segmentation snapshot: expected {ARTIFACT_ID}, got {expected_segmentation_snapshot_id}"
        )

    with _LOCK:
        active_id = _CASE_ACTIVE.get(case_id)
        if active_id and _JOBS.get(active_id, {}).get("state") == "processing":
            raise ReconstructionJobConflict(
                f"Reconstruction already running for case {case_id} as job {active_id}"
            )
        job_id = str(uuid.uuid4())
        job: dict[str, Any] = {
            "job_id": job_id,
            "case_id": case_id,
            "state": "processing",
            "phase": ReconstructionPhase.REBUILDING.value,
            "created_at": _now(),
            "started_at": _now(),
            "ended_at": None,
            "error": None,
            "result": None,
            "progress_mode": "determinate",
            "progress": 0.05,
            "message": "REBUILDING — Preparing case source…",
            "rebuild_stage": "preparing_segmentation",
            "fixture_root": str(fixture),
            "source_root": str(fixture),
            "output_root": str(output_root),
            "arches": list(arches),
        }
        _JOBS[job_id] = job
        _CASE_ACTIVE[case_id] = job_id

    def _set_stage(stage: str, message: str, progress: float) -> None:
        with _LOCK:
            current = _JOBS.get(job_id)
            if not current or current.get("state") != "processing":
                return
            current["rebuild_stage"] = stage
            current["message"] = message
            current["progress"] = float(progress)

    def _run() -> None:
        try:
            _set_stage(
                "building_tooth_surfaces",
                "REBUILDING — Building tooth surfaces…",
                0.25,
            )
            _set_stage(
                "refining_cervical_boundaries",
                "REBUILDING — Refining cervical boundaries…",
                0.45,
            )
            product = run_product_reconstruction(
                case_id=case_id,
                arches=arches,
                fixture_root=fixture,
                output_dir=Path(output_root) / case_id,
                use_cache=True,
                include_presentation_base=True,
            )
            _set_stage(
                "reconstructing_gingiva",
                "REBUILDING — Reconstructing gingiva presentation…",
                0.7,
            )
            _set_stage(
                "validating_geometry",
                "REBUILDING — Validating geometry…",
                0.85,
            )
            _set_stage(
                "preparing_cad_view",
                "REBUILDING — Preparing CAD view…",
                0.95,
            )
            with _LOCK:
                current = _JOBS[job_id]
                if product.validation_ok:
                    current["state"] = "completed"
                    current["phase"] = ReconstructionPhase.REBUILT.value
                    current["message"] = "REBUILT — Reconstruction complete."
                    current["progress"] = 1.0
                    current["rebuild_stage"] = "complete"
                    current["error"] = None
                else:
                    current["state"] = "failed"
                    current["phase"] = ReconstructionPhase.FAILED.value
                    current["message"] = "Reconstruction failed validation."
                    current["error"] = {
                        "code": "REBUILD_FAILED",
                        "message": (
                            "; ".join(product.validation_findings[:8])
                            or "validation failed"
                        ),
                    }
                current["result"] = product.to_dict()
                current["ended_at"] = _now()
            if on_complete is not None:
                on_complete(_public(_JOBS[job_id]))
        except Exception as error:  # noqa: BLE001 - job boundary
            with _LOCK:
                current = _JOBS[job_id]
                current["state"] = "failed"
                current["phase"] = ReconstructionPhase.FAILED.value
                current["message"] = "Reconstruction failed."
                current["error"] = {
                    "code": "REBUILD_FAILED",
                    "message": str(error),
                    "technical": traceback.format_exc()[-2000:],
                }
                current["ended_at"] = _now()
            if on_complete is not None:
                on_complete(_public(_JOBS[job_id]))
        finally:
            with _LOCK:
                if _CASE_ACTIVE.get(case_id) == job_id and _JOBS[job_id]["state"] != "processing":
                    # Keep pointer to latest finished job for GET convenience.
                    pass

    future: Future[None] = _EXECUTOR.submit(_run)
    with _LOCK:
        _JOBS[job_id]["future"] = future
    return _public(job)
