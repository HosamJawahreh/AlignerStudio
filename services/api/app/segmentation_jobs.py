"""Case-store binding for process-local segmentation jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from engines.geometry.scan_preparation import PreparationError
from engines.segmentation.fv03_pipeline import (
    SegmentationInputError,
    SegmentationJobConflict,
    cancel_segmentation_job,
    get_segmentation_job,
    import_external_segmentation_evidence,
    review_segmentation,
    submit_segmentation_job,
)

from app.processing_modes import selected_screen2_backend
from app.store import case_store


def _artifact(case: Any, arch: str) -> dict[str, Any]:
    source = next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )
    if source is None:
        raise PreparationError(f"No intake artifact for arch '{arch}'")
    return source


def submit_case_segmentation_job(case: Any, arch: str) -> dict[str, Any]:
    artifact = _artifact(case, arch)

    backend = None
    if selected_screen2_backend() == "toothgroupnet":
        from adapters.toothgroupnet.screen2_backend import ToothGroupNetworkScreen2Backend

        from app.segmentation_runs import store_dir

        backend = ToothGroupNetworkScreen2Backend(
            arch=arch,
            source_path=str(artifact.get("source_path") or ""),
            output_dir=store_dir(case.id) / "toothgroupnet",
        )

    def persist() -> None:
        case_store.update(case)

    return submit_segmentation_job(
        artifact,
        case_id=case.id,
        arch=arch,
        backend=backend,
        on_persist=persist,
    )


def segmentation_job_for_case(case: Any, arch: str, job_id: str) -> dict[str, Any] | None:
    live = get_segmentation_job(job_id)
    if live is not None and live.get("case_id") == case.id and live.get("arch") == arch:
        return live
    artifact = _artifact(case, arch)
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    for job in session.get("jobs") or []:
        if job.get("job_id") != job_id:
            continue
        if job.get("state") not in {"completed", "failed", "cancelled"}:
            job["state"] = "failed"
            job["blocked"] = True
            job["error"] = {
                "code": "JOB_LOST",
                "message": "The segmentation job is not running in this process.",
                "availability": "NOT_AVAILABLE",
            }
            job["ended_at"] = datetime.now(UTC).isoformat()
            job["real_inference"] = False
            job["fixture"] = False
            case_store.update(case)
        return job
    return None


def cancel_case_segmentation_job(case: Any, arch: str, job_id: str) -> dict[str, Any] | None:
    live = get_segmentation_job(job_id)
    if live is not None and live.get("case_id") == case.id:
        return cancel_segmentation_job(job_id)
    return segmentation_job_for_case(case, arch, job_id)


def review_case_segmentation(case: Any, arch: str, action: str, payload: dict[str, Any]) -> Any:
    artifact = _artifact(case, arch)
    review_segmentation(artifact, action, payload)
    case_store.update(case)
    return case


def cad_interaction_for_case(case: Any, arch: str) -> dict[str, Any]:
    from domain.tooth.cad_interaction import build_cad_interaction

    return build_cad_interaction(_artifact(case, arch))


def update_case_cad_interaction(
    case: Any, arch: str, action: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    from domain.tooth.cad_interaction import apply_cad_presentation

    document = apply_cad_presentation(_artifact(case, arch), action, payload)
    case_store.update(case)
    return document


def import_case_external_segmentation_evidence(
    case: Any,
    arch: str,
    payload: dict[str, Any] | None = None,
    *,
    bundle: bytes | None = None,
) -> dict[str, Any]:
    """Server-side seal. A client verified or sealed flag is not authority."""
    artifact = _artifact(case, arch)
    decision = import_external_segmentation_evidence(
        artifact,
        payload,
        case_id=case.id,
        bundle=bundle,
        arch=arch,
    )
    if decision.get("persisted"):
        case_store.update(case)
    return decision


__all__ = [
    "SegmentationInputError",
    "SegmentationJobConflict",
    "cad_interaction_for_case",
    "cancel_case_segmentation_job",
    "import_case_external_segmentation_evidence",
    "update_case_cad_interaction",
    "review_case_segmentation",
    "segmentation_job_for_case",
    "submit_case_segmentation_job",
]
