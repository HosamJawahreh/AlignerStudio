"""Presentation geometry is display-only.

It must not enter validation, setup, staging, manufacturing, export,
clinical data, treatment truth, observed anatomy, or provenance for anatomy.
"""

from __future__ import annotations

PIPELINE_CONSUMERS = (
    "validation",
    "setup",
    "staging",
    "manufacturing",
    "export",
)

# Product-truth boundary from V1-Final-Plan-0. These names are refused in
# addition to the pipeline consumers. They are not a second geometry class.
TRUTH_BOUNDARY_CONSUMERS = (
    "clinical_data",
    "treatment_truth",
    "observed_anatomy",
    "provenance_for_anatomy",
)

_PRESENTATION_CONSUMERS = PIPELINE_CONSUMERS + TRUTH_BOUNDARY_CONSUMERS


class PresentationIsolationError(ValueError):
    """A presentation-only object was offered to a clinical pipeline."""


def object_is_presentation(record: object) -> bool:
    if isinstance(record, dict):
        if record.get("presentation_only") is True or record.get("presentationOnly") is True:
            return True
        for key in ("truth_class", "truth_state", "role", "geometryClass", "geometry_class"):
            if record.get(key) == "PRESENTATION_ONLY":
                return True
        notes = str(record.get("notes") or "")
        return "PRESENTATION_ONLY" in notes
    if getattr(record, "presentation_only", False) is True:
        return True
    notes = str(getattr(record, "notes", "") or "")
    return "PRESENTATION_ONLY" in notes


def refuse_presentation(consumer: str, *records: object) -> None:
    """Refuse presentation-only geometry for a named pipeline or truth consumer."""
    if consumer not in _PRESENTATION_CONSUMERS:
        raise PresentationIsolationError(f"Unknown pipeline consumer {consumer}.")
    for record in records:
        if object_is_presentation(record):
            raise PresentationIsolationError(
                f"Presentation-only geometry cannot enter {consumer}."
            )


def refuse_proposal(consumer: str, proposal: object) -> None:
    setup = getattr(proposal, "setup", None)
    if setup is None:
        return
    states = list(getattr(setup, "source_states", ()) or ()) + list(
        getattr(setup, "target_states", ()) or ()
    )
    refuse_presentation(consumer, *states)


def refuse_staging(consumer: str, staging: object) -> None:
    for stage in getattr(staging, "stages", ()) or ():
        refuse_presentation(consumer, *(getattr(stage, "tooth_states", ()) or ()))


def segmentation_for_consumer(review: dict, consumer: str) -> dict:
    """Working segmentation for a pipeline. The presentation layer is omitted."""
    if consumer not in PIPELINE_CONSUMERS:
        raise PresentationIsolationError(f"Unknown pipeline consumer {consumer}.")
    instances = [
        item
        for item in list((review or {}).get("instances") or [])
        if not object_is_presentation(item)
    ]
    derivative = (review or {}).get("doctor_modified_result") or {}
    return {
        "consumer": consumer,
        "instances": instances,
        "presentation_included": False,
        "clinical_verification": False,
        "source": "doctor_modified" if derivative.get("modified") else "model_prediction",
    }
