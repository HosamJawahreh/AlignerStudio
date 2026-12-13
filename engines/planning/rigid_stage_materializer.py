"""Materialize rigid pose-only stages for the unchanged ``GeometricValidationEngine``.

A ``StagingRecord`` (poses) becomes a legacy ``StagingResult`` (vertex tuples) by applying
each stage pose to the immutable Stage-0 crown with ``apply_pose``; nothing is
interpolated per vertex. Vertex tuples are cached by ``(crown_binding_sha256, exact pose)``
so a tooth that does not move between stages is the *same* tuple object at every stage,
which is what the validator's pair and mesh caches key on.

Thresholds are the existing engineering values (1.0, 0.001, 0.0) mm, passed explicitly
and labelled ``clinical_limit: false``. Collision scope stays intra-arch (the validator's
rule); EXCLUDED teeth are absent from the stages and listed in the report.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from domain.case.provenance import DataProvenance
from domain.tooth.identification import ToothCoordinateSystem
from domain.tooth_pose.canonical import sha256_hex
from domain.tooth_pose.model import ToothFrame, ToothPose
from domain.tooth_pose.rigid_pose import apply_pose
from domain.treatment_plan.setup import ToothMovement
from domain.treatment_plan.staging import (
    StageMovement,
    StageToothState,
    StagingResult,
    TreatmentStage,
)
from domain.treatment_plan.validation import TreatmentValidationReport, ValidationStatus
from engines.planning.rigid_staging import StagingRecord
from engines.validation.geometric_engine import (
    GeometricValidationConfiguration,
    GeometricValidationEngine,
)

MATERIALIZER_VERSION = "rigid-stage-materializer/1"
VALIDATION_RECORD_SCHEMA = "screen3-validation-record/1"
ENGINEERING_THRESHOLDS = GeometricValidationConfiguration(
    proximity_threshold=1.0, contact_tolerance=0.001, collision_tolerance=0.0
)
NOTE = "Format-2 rigid stage: pose applied to the Stage-0 crown; no vertex interpolation."

Vertices = tuple[tuple[float, float, float], ...]
Faces = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class CrownGeometry:
    tooth_ref: str
    crown_binding_sha256: str
    vertices: np.ndarray
    faces: np.ndarray


def _as_tuple(points: np.ndarray) -> Vertices:
    return tuple((float(x), float(y), float(z)) for x, y, z in points.tolist())


class VertexCache:
    """LRU of materialized vertex tuples keyed by crown hash and exact pose values."""

    def __init__(self, max_entries: int = 4096) -> None:
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0
        self._entries: OrderedDict[tuple, Vertices] = OrderedDict()
        self._faces: dict[str, Faces] = {}

    def faces(self, crown: CrownGeometry) -> Faces:
        cached = self._faces.get(crown.crown_binding_sha256)
        if cached is None:
            cached = tuple((int(a), int(b), int(c)) for a, b, c in crown.faces.tolist())
            self._faces[crown.crown_binding_sha256] = cached
        return cached

    def vertices(self, crown: CrownGeometry, pose: ToothPose) -> Vertices:
        key = (crown.crown_binding_sha256, pose.pivot_mm, pose.rotation_wxyz, pose.translation_mm)
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            return cached
        self.misses += 1
        if pose.is_identity():
            points = np.asarray(crown.vertices, dtype=np.float64)
        else:
            points = apply_pose(
                crown.vertices, pose.pivot_mm, pose.rotation_wxyz, pose.translation_mm
            )
        value = _as_tuple(points)
        self._entries[key] = value
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return value


def _coordinate_system(frame: ToothFrame) -> ToothCoordinateSystem:
    x, y, z = frame.axes
    return ToothCoordinateSystem(
        origin=frame.origin_mm, lateral_axis=x, anterior_axis=y, vertical_axis=z
    )


def materialize_staging(
    record: StagingRecord,
    crowns: Mapping[str, CrownGeometry],
    frames: Mapping[str, ToothFrame],
    *,
    fixture: bool = False,
    cache: VertexCache | None = None,
) -> StagingResult:
    """Legacy ``StagingResult`` for a rigid staging record (validation input only)."""
    cache = cache or VertexCache()
    provenance = DataProvenance.FIXTURE if fixture else DataProvenance.GENERATED
    last = record.stages[-1]
    stages = []
    for stage in record.stages:
        states = []
        for index, ref in enumerate(record.tooth_order):
            crown = crowns[ref]
            if crown.crown_binding_sha256 != stage.poses[index].crown_binding_sha256:
                raise ValueError(f"crown binding mismatch for {ref}")
            faces = cache.faces(crown)
            source = cache.vertices(crown, record.stages[0].poses[index])
            target = cache.vertices(crown, last.poses[index])
            role = record.roles[index]
            states.append(
                StageToothState(
                    tooth_number=None,
                    source_instance_id=int(ref.rsplit(":", 1)[1]),
                    source_vertices=source,
                    source_faces=faces,
                    final_target_vertices=target,
                    final_target_faces=faces,
                    vertices=cache.vertices(crown, stage.poses[index]),
                    coordinate_system=_coordinate_system(frames[ref]),
                    movement=StageMovement(
                        tooth_number=ref,
                        movement=ToothMovement(locked=role == "LOCKED"),
                        progress=stage.factors[index],
                    ),
                    provenance=provenance,
                    fixture=fixture,
                    notes=NOTE,
                    tooth_ref=ref,
                    arch=ref.split(":", 1)[0],
                    planning_mode="screen3_pose_v2",
                )
            )
        stages.append(
            TreatmentStage(
                stage_index=stage.index,
                stage_id=stage.stage_id,
                tooth_states=tuple(states),
                provenance=provenance,
                fixture=fixture,
                stage_hash=sha256_hex({"stage_id": stage.stage_id, "poses": stage.pose_vectors()}),
                notes=NOTE,
                label=f"Stage {stage.index}",
                stage_type="initial"
                if stage.index == 0
                else ("final" if stage is last else "intermediate"),
            )
        )
    return StagingResult(
        plan_id=record.version_id,
        staging_id=record.staging_id,
        stages=tuple(stages),
        provenance=provenance,
        fixture=fixture,
        assumptions=(NOTE, "Per-stage limits are engineering defaults (clinical_limit: false)."),
        warnings=(),
        limitations=("Collision scope is intra-arch; EXCLUDED teeth are not validated.",),
    )


def _pair(item: Any) -> dict[str, Any]:
    return {"tooth_a": str(item.tooth_a), "tooth_b": str(item.tooth_b)}


def report_document(
    report: TreatmentValidationReport,
    record: StagingRecord,
    configuration: GeometricValidationConfiguration = ENGINEERING_THRESHOLDS,
) -> dict[str, Any]:
    """Validation result linked to the session version and stage IDs (engineering only)."""
    findings = []
    for stage in report.stage_results:
        findings.append(
            {
                "stage_id": stage.stage_id,
                "stage_index": stage.stage_index,
                "status": stage.status.value,
                "pairs_evaluated": len(stage.collision_results),
                "collisions": [
                    {**_pair(item), "measured_depth": item.measured_depth}
                    for item in stage.collision_results
                    if item.intersects
                ],
                "contacts": [
                    {**_pair(item), "measured_distance": item.measured_distance}
                    for item in stage.contact_results
                    if item.is_contact
                ],
                "proximity_warnings": [
                    {**_pair(item), "measured_distance": item.measured_distance}
                    for item in stage.proximity_results
                    if item.status is ValidationStatus.WARNING
                ],
                "errors": list(stage.errors),
            }
        )
    return {
        "schema": VALIDATION_RECORD_SCHEMA,
        "session_id": record.session_id,
        "version_id": record.version_id,
        "staging_id": record.staging_id,
        "stage_ids": list(record.stage_ids),
        "report_id": report.report_id,
        "status": report.status.value,
        "engine": "GeometricValidationEngine",
        "engine_version": configuration.engine_version,
        "materializer": MATERIALIZER_VERSION,
        "thresholds_mm": {
            "proximity": configuration.proximity_threshold,
            "contact": configuration.contact_tolerance,
            "collision": configuration.collision_tolerance,
        },
        "thresholds_label": "ENGINEERING",
        "clinical_limit": False,
        "clinically_verified": False,
        "truth_label": "COMPUTED",
        "scope": "intra_arch",
        "excluded_tooth_refs": list(record.excluded),
        "findings_by_stage": findings,
    }


def validate_staging_record(
    record: StagingRecord,
    crowns: Mapping[str, CrownGeometry],
    frames: Mapping[str, ToothFrame],
    *,
    fixture: bool = False,
    engine: GeometricValidationEngine | None = None,
    configuration: GeometricValidationConfiguration = ENGINEERING_THRESHOLDS,
    cache: VertexCache | None = None,
) -> dict[str, Any]:
    """Materialize, run the unchanged validator and return the linked result document."""
    started = perf_counter()
    cache = cache or VertexCache()
    staging = materialize_staging(record, crowns, frames, fixture=fixture, cache=cache)
    report = (engine or GeometricValidationEngine()).validate(staging, configuration)
    document = report_document(report, record, configuration)
    document["materializer_cache"] = {"hits": cache.hits, "misses": cache.misses}
    document["runtime_ms"] = round((perf_counter() - started) * 1000.0, 1)
    return document
