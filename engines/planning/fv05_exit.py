"""FV-05 exit: one commit for every doctor target edit.

The commit appends an immutable setup version, links it to the previous setup
version, runs GeometricValidationEngine, and marks the previous staging plan
stale. It does not add IPR, attachments, occlusion, manufacturing, or a new
staging system. The existing staging engine is used only as the geometric
engine's input.
"""

from __future__ import annotations

from dataclasses import dataclass

from domain.treatment_plan.setup import TreatmentPlanProposal
from domain.treatment_plan.staging import StagingConfiguration, StagingResult
from domain.treatment_plan.validation import TreatmentValidationReport
from engines.planning.editing import TreatmentEditingApplication, TreatmentEditingError
from engines.planning.setup_versioning import (
    TreatmentSetupVersionSnapshot,
    append_immutable_version,
    snapshot_from_session_parts,
)
from engines.planning.smart_staging_engine import with_freshness
from engines.validation.geometric_engine import (
    GeometricValidationConfiguration,
    GeometricValidationEngine,
)


@dataclass(frozen=True)
class DoctorTargetEditCommit:
    """New setup version plus the geometric validation of that version."""

    proposal: TreatmentPlanProposal
    staging: StagingResult
    validation: TreatmentValidationReport
    parent_version_id: str
    version_history: tuple[TreatmentSetupVersionSnapshot, ...]
    smart_staging: object | None


def commit_doctor_target_edit(
    editing: TreatmentEditingApplication,
    *,
    edited_proposal: TreatmentPlanProposal,
    parent_version_id: str,
    version_history: tuple[TreatmentSetupVersionSnapshot, ...],
    smart_staging: object | None,
    staging_configuration: StagingConfiguration,
    validation_configuration: GeometricValidationConfiguration,
    reason: str,
) -> DoctorTargetEditCommit:
    """Version, validate, and stale the previous stage. No engine bypass."""
    if not isinstance(editing.validation_engine, GeometricValidationEngine):
        raise TreatmentEditingError("GeometricValidationEngine is required")
    result = editing.recalculate(
        edited_proposal,
        staging_configuration,
        validation_configuration,
    )
    author = "system_restore" if reason == "system_restore" else "doctor"
    description = (
        f"Target edit {reason}; parent setup {parent_version_id}; "
        f"validation {result.validation.report_id}"
    )
    snapshot = snapshot_from_session_parts(
        proposal=result.proposal,
        staging=result.staging,
        validation=result.validation,
        parent_version_id=parent_version_id,
        description=description,
        author_source=author,
    )
    history = append_immutable_version(tuple(version_history), snapshot)
    stale_plan = smart_staging
    if stale_plan is not None:
        stale_plan = with_freshness(stale_plan, result.proposal.version_id)
    return DoctorTargetEditCommit(
        proposal=result.proposal,
        staging=result.staging,
        validation=result.validation,
        parent_version_id=parent_version_id,
        version_history=history,
        smart_staging=stale_plan,
    )
