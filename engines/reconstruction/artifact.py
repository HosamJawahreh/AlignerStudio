"""Immutable reconstruction artifact contract (UX-2R)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


ALGORITHM_VERSION = "ux2r-1.0.0"


@dataclass(frozen=True)
class ReconstructionToothMesh:
    tooth_ref: str
    instance_id: int
    arch: str
    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]
    source_vertex_count: int
    source_triangle_count: int
    algorithm: str


@dataclass(frozen=True)
class ReconstructionMetrics:
    triangle_count: int
    vertex_count: int
    connected_components: int
    nonfinite_count: int
    boundary_edge_count: int
    source_to_output_mean_distance: float | None
    source_to_output_p95_distance: float | None
    hausdorff_approx: float | None
    runtime_ms: float
    peak_rss_mb: float | None
    memory_note: str


@dataclass(frozen=True)
class ReconstructionArtifact:
    case_id: str
    source_prepared_sha: str | None
    segmentation_run_id: str | None
    segmentation_snapshot_id: str | None
    reconstruction_run_id: str
    algorithm: str
    algorithm_version: str
    parameters: dict[str, Any]
    input_geometry_hash: str
    output_geometry_hash: str
    tooth_instance_refs: tuple[str, ...]
    output_triangle_counts: dict[str, int]
    runtime_ms: float
    memory_mb: float | None
    truth_state: str
    presentation_classification: str
    clinical_segmentation_unchanged: bool
    source_geometry_unchanged: bool
    validation_findings: tuple[str, ...]
    metrics_by_tooth: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def geometry_hash(
    vertices: tuple[tuple[float, float, float], ...] | list,
    faces: tuple[tuple[int, int, int], ...] | list,
) -> str:
    digest = hashlib.sha256()
    for vertex in vertices:
        digest.update(f"{vertex[0]:.6f},{vertex[1]:.6f},{vertex[2]:.6f};".encode())
    for face in faces:
        digest.update(f"{face[0]},{face[1]},{face[2]};".encode())
    return digest.hexdigest()


def build_artifact(
    *,
    case_id: str,
    algorithm: str,
    parameters: dict[str, Any],
    teeth: list[ReconstructionToothMesh],
    metrics_by_tooth: dict[str, ReconstructionMetrics],
    source_prepared_sha: str | None = None,
    segmentation_run_id: str | None = None,
    segmentation_snapshot_id: str | None = None,
    reconstruction_run_id: str,
    runtime_ms: float,
    memory_mb: float | None,
    validation_findings: tuple[str, ...] = (),
    input_geometry_hash: str,
) -> ReconstructionArtifact:
    output_counts = {tooth.tooth_ref: len(tooth.faces) for tooth in teeth}
    out_hash = hashlib.sha256()
    for tooth in sorted(teeth, key=lambda item: item.tooth_ref):
        out_hash.update(geometry_hash(tooth.vertices, tooth.faces).encode())
        out_hash.update(tooth.tooth_ref.encode())
    return ReconstructionArtifact(
        case_id=case_id,
        source_prepared_sha=source_prepared_sha,
        segmentation_run_id=segmentation_run_id,
        segmentation_snapshot_id=segmentation_snapshot_id,
        reconstruction_run_id=reconstruction_run_id,
        algorithm=algorithm,
        algorithm_version=ALGORITHM_VERSION,
        parameters=parameters,
        input_geometry_hash=input_geometry_hash,
        output_geometry_hash=out_hash.hexdigest(),
        tooth_instance_refs=tuple(tooth.tooth_ref for tooth in teeth),
        output_triangle_counts=output_counts,
        runtime_ms=runtime_ms,
        memory_mb=memory_mb,
        truth_state="PRESENTATION_ONLY",
        presentation_classification="PRESENTATION_ONLY",
        clinical_segmentation_unchanged=True,
        source_geometry_unchanged=True,
        validation_findings=validation_findings,
        metrics_by_tooth={
            key: asdict(value) for key, value in metrics_by_tooth.items()
        },
    )


def write_artifact(path: str, artifact: ReconstructionArtifact) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(artifact.to_dict(), handle, indent=2, sort_keys=True)
