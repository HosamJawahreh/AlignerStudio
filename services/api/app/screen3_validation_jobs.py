"""Background geometric validation for format-2 Screen 3 stagings.

One job per ``staging_id`` (``job_id`` = hash of the staging ID and the validator
configuration), run on a thread pool; the edit/commit path never waits for it. Terminal
results (COMPLETE / FAILED) are persisted as ``<sessions>/validations/<job_id>.json.gz``
and survive restarts; PENDING / RUNNING live in memory (a job lost in a restart reads as
NONE and can be submitted again). A result is presented as current only while its
``staging_id`` is the head staging of the session; otherwise the state is STALE.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import traceback
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from domain.tooth_pose.canonical import sha256_hex
from engines.planning.rigid_stage_materializer import (
    ENGINEERING_THRESHOLDS,
    MATERIALIZER_VERSION,
    CrownGeometry,
    validate_staging_record,
)

from app.pose_treatment_session import (
    ACTIVE,
    CurrentSource,
    PoseSessionStore,
    SessionError,
    decode_session,
    stage_version,
)
from app.screen3_handoff import REGRESSION_FIXTURE_NOT_ACCEPTED

JOB_SCHEMA = "screen3-validation-job/1"
NONE = "NONE"
PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETE = "COMPLETE"
FAILED = "FAILED"
STALE = "STALE"
TERMINAL = (COMPLETE, FAILED)
BUDGET_FLOOR_MS = 60_000.0
BUDGET_PER_STAGE_MS = 2_000.0

Validator = Callable[..., dict[str, Any]]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def job_id_for(staging_id: str) -> str:
    """Deterministic job identity: the staging plus the exact validator configuration."""
    config = ENGINEERING_THRESHOLDS
    return sha256_hex(
        {
            "schema": JOB_SCHEMA,
            "staging_id": staging_id,
            "engine_version": config.engine_version,
            "thresholds_mm": [
                config.proximity_threshold,
                config.contact_tolerance,
                config.collision_tolerance,
            ],
            "materializer": MATERIALIZER_VERSION,
        }
    )


def budget_ms(stage_count: int) -> float:
    return max(BUDGET_FLOOR_MS, BUDGET_PER_STAGE_MS * stage_count)


class ValidationJobs:
    """Thread-pool validation jobs over a ``PoseSessionStore``."""

    def __init__(
        self,
        store: PoseSessionStore | None = None,
        *,
        max_workers: int = 1,
        validator: Validator = validate_staging_record,
    ) -> None:
        self.store = store or PoseSessionStore()
        self._validator = validator
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._futures: dict[str, Future] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="screen3-validation"
        )

    @property
    def root(self) -> Path:
        return self.store.root / "validations"

    def result_path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json.gz"

    def _persisted(self, job_id: str) -> dict[str, Any] | None:
        path = self.result_path(job_id)
        if not path.is_file():
            return None
        try:
            record = json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, EOFError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("job_id") != job_id:
            return None
        return record

    def _persist(self, record: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.result_path(record["job_id"])
        temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        temporary.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
        temporary.replace(path)

    def _head(self, case_id: str, current_source: CurrentSource | None) -> tuple[Any, Any]:
        read = self.store._loaded(case_id, current_source)
        session = read.session
        assert session is not None
        return read, session

    def submit(
        self,
        case_id: str,
        staging_id: str | None = None,
        *,
        retry_failed: bool = False,
        current_source: CurrentSource | None = None,
    ) -> dict[str, Any]:
        """Start (or join) validation of the head staging; returns the job status at once."""
        read, session = self._head(case_id, current_source)
        if read.status != ACTIVE:
            raise SessionError("screen2_acceptance_changed", reasons=list(read.reasons))
        head = session.head_staging
        if head is None:
            raise SessionError("staging_missing")
        if staging_id is not None and staging_id != head["staging_id"]:
            raise SessionError("staging_not_current", head_staging_id=head["staging_id"])
        job_id = job_id_for(head["staging_id"])
        with self._lock:
            active = self._jobs.get(job_id)
            if active is not None and active["state"] in (PENDING, RUNNING):
                return self._public(active, session, read.status)
            persisted = self._persisted(job_id)
            if persisted is not None and not (retry_failed and persisted["state"] == FAILED):
                return self._public(persisted, session, read.status)
            job = {
                "schema": JOB_SCHEMA,
                "job_id": job_id,
                "case_id": case_id,
                "session_id": session.session_id,
                "version_id": head["version_id"],
                "staging_id": head["staging_id"],
                "stage_count": head["stage_count"],
                "state": PENDING,
                "submitted_at": _now(),
                "started_at": None,
                "ended_at": None,
                "runtime_ms": None,
                "budget_ms": budget_ms(head["stage_count"]),
                "slow": None,
                "error": None,
                "result": None,
            }
            self._jobs[job_id] = job
            self._futures[job_id] = self._executor.submit(self._run, job_id)
            return self._public(job, session, read.status)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["state"] = RUNNING
            job["started_at"] = _now()
        started = datetime.now(UTC)
        try:
            session = decode_session(self.store.path(job["case_id"]).read_bytes())
            if session.session_id != job["session_id"]:
                raise SessionError("session_changed")
            version = session.versions[job["version_id"]]
            record = stage_version(
                session,
                version,
                self.store._crown_vertices(session),
                stage_cap=self.store.stage_cap,
            )
            if record.staging_id != job["staging_id"]:
                raise SessionError("staging_mismatch")
            crowns = {}
            for ref in record.tooth_order:
                digest = session.crowns[ref]["crown_binding_sha256"]
                snapshot = self.store.crowns.load(digest)
                crowns[ref] = CrownGeometry(ref, digest, snapshot.vertices, snapshot.faces)
            fixture = session.acceptance_kind == REGRESSION_FIXTURE_NOT_ACCEPTED
            result = self._validator(record, crowns, session.tooth_frames, fixture=fixture)
            outcome: dict[str, Any] = {"state": COMPLETE, "result": result, "error": None}
        except Exception as error:  # noqa: BLE001 - job boundary, surfaced as FAILED
            outcome = {
                "state": FAILED,
                "result": None,
                "error": {
                    "code": getattr(error, "code", "VALIDATION_FAILED"),
                    "message": str(error),
                    "technical": traceback.format_exc()[-1500:],
                },
            }
        runtime = (datetime.now(UTC) - started).total_seconds() * 1000.0
        with self._lock:
            job = self._jobs[job_id]
            job.update(outcome)
            job["ended_at"] = _now()
            job["runtime_ms"] = round(runtime, 1)
            job["slow"] = runtime > job["budget_ms"]
            self._persist(dict(job))

    def _public(
        self, job: Mapping[str, Any], session: Any, session_status: str | None
    ) -> dict[str, Any]:
        head = session.head_staging
        current = (
            session_status == ACTIVE
            and head is not None
            and head["staging_id"] == job["staging_id"]
        )
        state = job["state"] if current else STALE
        return {
            "job_id": job["job_id"],
            "state": state,
            "job_state": job["state"],
            "current": current,
            "case_id": job["case_id"],
            "session_id": job["session_id"],
            "version_id": job["version_id"],
            "staging_id": job["staging_id"],
            "head_version_id": session.head_version_id,
            "head_staging_id": head["staging_id"] if head else None,
            "session_status": session_status,
            "stage_count": job["stage_count"],
            "submitted_at": job["submitted_at"],
            "started_at": job["started_at"],
            "ended_at": job["ended_at"],
            "runtime_ms": job["runtime_ms"],
            "budget_ms": job["budget_ms"],
            "slow": job["slow"],
            "error": job["error"],
            "result": job["result"] if job["state"] == COMPLETE else None,
            "clinical_limit": False,
        }

    def status(
        self,
        case_id: str,
        staging_id: str | None = None,
        *,
        current_source: CurrentSource | None = None,
    ) -> dict[str, Any]:
        """Job state for a staging (head by default); non-head stagings read as STALE."""
        read, session = self._head(case_id, current_source)
        head = session.head_staging
        target = staging_id or (head["staging_id"] if head else None)
        if target is None:
            raise SessionError("staging_missing")
        job_id = job_id_for(target)
        with self._lock:
            job = self._jobs.get(job_id) or self._persisted(job_id)
        if job is None or job.get("case_id") != case_id:
            current = read.status == ACTIVE and head is not None and head["staging_id"] == target
            return {
                "job_id": job_id,
                "state": NONE if current else STALE,
                "job_state": NONE,
                "current": current,
                "staging_id": target,
                "head_version_id": session.head_version_id,
                "head_staging_id": head["staging_id"] if head else None,
                "session_status": read.status,
                "result": None,
                "clinical_limit": False,
            }
        return self._public(job, session, read.status)

    def wait(self, job_id: str, timeout: float | None = None) -> None:
        """Block until a submitted job finishes (tests and tooling only)."""
        future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
