"""Arch frame (``arch-frame/1``) built from Screen 2 resolver evidence and bound crowns.

Directions come only from the resolver evidence (occlusal signed by its votes, the
symmetry-refined anterior); no world axis is consulted. The arch curve is a parametric
least-squares cubic through the area-weighted crown centroids of the planned teeth,
in sequence order (patient right -> left), with a normalised chord-length parameter.
Every gate is recorded; a failing gate refuses the frame. Thresholds are engineering
values, not clinical limits.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from domain.tooth_pose.canonical import (
    canonical_json,
    crown_binding_sha256,
    sha256_hex,
    tooth_sort_key,
)
from domain.tooth_pose.model import ARCH_FRAME_METHOD, ArchFrame, CubicCurve, Gate
from engines.identity.fdi_resolver import RESOLVER_VERSION, ArchFrameEvidence

PLANARITY_MAX = 0.35
ARCH_OPENING_MIN_DEG = 60.0
MIDLINE_SPAN_MM = 2.0
INCISOR_MOLAR_SEPARATION_MIN_MM = 5.0
OCCLUSAL_DROP_ONE_MAX_DEG = 5.0
UPPER_LOWER_SUPERIOR_MAX_DEG = 10.0
UPPER_LOWER_ANTERIOR_MAX_DEG = 15.0
MIN_PLANNED_TEETH = 4

_QUADRANTS = {"upper": (1, 2), "lower": (4, 3)}  # (patient right, patient left)
_HEX64 = frozenset("0123456789abcdef")

Status = Literal["ESTABLISHED", "REFUSED"]
Crown = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class ArchFrameInputs:
    """Immutable Stage-0 inputs for one arch.

    ``crowns`` holds every bound crown of the arch (planned and excluded); excluded crowns
    are context only. ``accepted_fdi`` maps planned tooth refs to accepted FDI numbers,
    or is empty when no accepted identity exists (regression fixtures).
    """

    arch: str
    crowns: Mapping[str, Crown]
    excluded: frozenset[str]
    persisted_arch_checks: Mapping[str, Any]
    evidence: ArchFrameEvidence
    source_scan_sha256: str
    segmentation_artifact_sha256: str
    identity_artifact_sha256: str
    declared_units: str
    accepted_fdi: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ArchFrameOutcome:
    status: Status
    frame: ArchFrame | None
    gates: tuple[Gate, ...]
    refusal_code: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class ArchPairOutcome:
    status: Status
    gates: tuple[Gate, ...]
    refusal_code: str | None = None


class ArchFrameRefused(ValueError):
    def __init__(self, outcome: ArchFrameOutcome | ArchPairOutcome) -> None:
        super().__init__(outcome.refusal_code)
        self.code = outcome.refusal_code
        self.outcome = outcome


def area_weighted_centroid(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, float, float]:
    """Surface centroid: triangle centroids weighted by triangle area (exactly summed)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.sqrt(
        cross[:, 0] * cross[:, 0] + cross[:, 1] * cross[:, 1] + cross[:, 2] * cross[:, 2]
    )
    total = math.fsum(area.tolist())
    if not total > 0.0:
        raise ValueError("crown has no surface area")
    centres = (a + b + c) / 3.0
    x, y, z = (math.fsum((area * centres[:, i]).tolist()) / total for i in range(3))
    return (x, y, z)


def chord_parameters(points: np.ndarray) -> np.ndarray:
    """Normalised cumulative chord length of ordered points, from 0 to 1."""
    steps = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    if not cumulative[-1] > 0.0:
        raise ValueError("arch points are coincident")
    return cumulative / cumulative[-1]


def fit_cubic(s: np.ndarray, values: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares cubic ``c0 + c1 s + c2 s² + c3 s³`` (ascending coefficients)."""
    design = np.stack([np.ones_like(s), s, s * s, s * s * s], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    c0, c1, c2, c3 = (float(item) for item in coefficients)
    return (c0, c1, c2, c3)


def fit_arch_curve(points_2d: np.ndarray) -> tuple[CubicCurve, np.ndarray]:
    s = chord_parameters(points_2d)
    curve = CubicCurve(fit_cubic(s, points_2d[:, 0]), fit_cubic(s, points_2d[:, 1]), (0.0, 1.0))
    return curve, s


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / float(np.linalg.norm(vector))


def _angle_deg(a: Any, b: Any) -> float:
    cosine = float(np.dot(_unit(np.asarray(a, float)), _unit(np.asarray(b, float))))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX64


def _refuse(code: str, gates: tuple[Gate, ...] = (), detail: str | None = None) -> ArchFrameOutcome:
    return ArchFrameOutcome("REFUSED", None, gates, code, detail)


def _occlusal_drop_one_deg(crowns: Mapping[str, Crown], refs: list[str]) -> float:
    """Largest change of the smallest-eigenvalue normal when one vertex-mean centroid is dropped."""
    points = np.array([np.asarray(crowns[r][0], np.float64).mean(axis=0) for r in refs])

    def normal(subset: np.ndarray) -> np.ndarray:
        centred = subset - subset.mean(axis=0)
        return np.linalg.eigh(centred.T @ centred)[1][:, 0]

    full = normal(points)
    worst = 0.0
    for index in range(len(points)):
        reduced = normal(np.delete(points, index, axis=0))
        cosine = min(1.0, abs(float(full @ reduced)))
        worst = max(worst, math.degrees(math.acos(cosine)))
    return worst


def _accepted_midline(
    arch: str, planned: list[str], accepted_fdi: Mapping[str, int]
) -> tuple[int | None, str | None]:
    if not accepted_fdi:
        return None, None
    if set(accepted_fdi) != set(planned):
        return None, "accepted_fdi_incomplete"
    right_q, left_q = _QUADRANTS[arch]
    values = [accepted_fdi[r] for r in planned]
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return None, "accepted_fdi_invalid"
        if value // 10 not in (right_q, left_q) or not 1 <= value % 10 <= 8:
            return None, "accepted_fdi_invalid"
    if len(set(values)) != len(values):
        return None, "accepted_fdi_invalid"
    sides = [value // 10 == right_q for value in values]
    index = sum(sides)
    if sides != [True] * index + [False] * (len(sides) - index):
        return None, "accepted_fdi_sequence_conflict"
    return index, None


def _lateral_midline(planned: list[str], lateral: Mapping[str, float]) -> int | None:
    signs = [lateral[r] for r in planned]
    if any(value == 0.0 for value in signs):
        return None
    index = sum(value > 0.0 for value in signs)
    if [value > 0.0 for value in signs] != [True] * index + [False] * (len(signs) - index):
        return None
    return index


def arch_frame_id(
    inputs: ArchFrameInputs, planned: list[str], crown_hashes: Mapping[str, str]
) -> str:
    return sha256_hex(
        {
            "method": ARCH_FRAME_METHOD,
            "arch": inputs.arch,
            "source_scan_sha256": inputs.source_scan_sha256,
            "segmentation_artifact_sha256": inputs.segmentation_artifact_sha256,
            "identity_artifact_sha256": inputs.identity_artifact_sha256,
            "crowns": [[ref, crown_hashes[ref]] for ref in planned],
            "excluded": sorted(inputs.excluded, key=tooth_sort_key),
            "accepted_fdi": {ref: inputs.accepted_fdi.get(ref) for ref in planned},
            "resolver_version": inputs.evidence.resolver_version,
            "declared_units": inputs.declared_units,
        }
    )


def evaluate_arch_frame(inputs: ArchFrameInputs) -> ArchFrameOutcome:
    arch = inputs.arch
    if arch not in _QUADRANTS:
        return _refuse("arch_invalid")
    if inputs.declared_units != "mm":
        return _refuse("units_not_declared")
    for binding in (
        inputs.source_scan_sha256,
        inputs.segmentation_artifact_sha256,
        inputs.identity_artifact_sha256,
    ):
        if not _is_sha(binding):
            return _refuse("binding_invalid")

    evidence = inputs.evidence
    if (
        evidence.arch != arch
        or not evidence.available
        or evidence.resolver_version != RESOLVER_VERSION
    ):
        return _refuse("resolver_evidence_unavailable")
    persisted = dict(inputs.persisted_arch_checks)
    sequence = list(persisted.pop("sequence", []))
    persisted.pop("spacing_scale", None)
    # These fields are resolver decisions derived from the measured checks, rather
    # than measurements produced by arch_frame_evidence. Validate their semantics
    # separately below instead of treating them as missing measurements.
    frame_state = persisted.pop("frame", None)
    frame_issues = persisted.pop("frame_issues", None)
    persisted.pop("midline_offset_mm", None)
    omission_alternatives = persisted.pop("slot_omission_alternatives", None)
    if frame_state is not None and frame_state != "established":
        return _refuse("resolver_evidence_mismatch", detail="frame_status")
    if frame_issues is not None and frame_issues != []:
        return _refuse("resolver_evidence_mismatch", detail="frame_status")
    if omission_alternatives is not None and not isinstance(omission_alternatives, list):
        return _refuse("resolver_evidence_mismatch", detail="omission_evidence")
    measured = dict(evidence.checks)
    measured.pop("midline_offset_mm", None)
    measured.pop("frame_issues", None)
    measured.pop("frame", None)
    if canonical_json(measured) != canonical_json(persisted):
        return _refuse("resolver_evidence_mismatch", detail="checks")
    if list(evidence.order_refs) != sequence:
        return _refuse("resolver_evidence_mismatch", detail="sequence")

    if set(inputs.crowns) != set(sequence) or not set(inputs.excluded) <= set(sequence):
        return _refuse("crown_sequence_mismatch")
    planned = [ref for ref in sequence if ref not in inputs.excluded]
    if len(planned) < MIN_PLANNED_TEETH:
        return _refuse("too_few_planned_teeth")

    occlusal = np.asarray(evidence.occlusal, dtype=np.float64)
    superior = -occlusal if arch == "upper" else occlusal.copy()
    if np.abs(superior - np.asarray(evidence.superior)).max() > 1e-12:
        return _refuse("resolver_evidence_mismatch", detail="superior")
    right = _unit(np.cross(np.asarray(evidence.anterior, dtype=np.float64), superior))
    anterior = _unit(np.cross(superior, right))

    lateral = {ref: float(evidence.lateral_by_ref[ref]) for ref in planned}
    votes = dict(evidence.checks.get("occlusal_votes") or {})
    separation = evidence.checks.get("incisor_molar_separation_mm")
    planarity = float(evidence.checks["planarity_ratio"])
    opening = float(evidence.checks["arch_opening_deg"])
    drop_one = _occlusal_drop_one_deg(inputs.crowns, sequence)
    spans = any(v > MIDLINE_SPAN_MM for v in lateral.values()) and any(
        v < -MIDLINE_SPAN_MM for v in lateral.values()
    )
    gates = (
        Gate(
            "occlusal_votes_agree",
            bool(votes) and len(set(votes.values())) == 1,
            True,
            bool(votes) and len(set(votes.values())) == 1,
            "refuse",
        ),
        Gate("planarity_ratio", planarity, PLANARITY_MAX, planarity <= PLANARITY_MAX, "refuse"),
        Gate(
            "arch_opening_deg",
            opening,
            ARCH_OPENING_MIN_DEG,
            opening >= ARCH_OPENING_MIN_DEG,
            "refuse",
        ),
        Gate("spans_midline_mm", spans, MIDLINE_SPAN_MM, spans, "refuse"),
        Gate(
            "incisor_molar_separation_mm",
            None if separation is None else float(separation),
            INCISOR_MOLAR_SEPARATION_MIN_MM,
            separation is not None and float(separation) >= INCISOR_MOLAR_SEPARATION_MIN_MM,
            "refuse",
        ),
        Gate(
            "occlusal_drop_one_deg",
            drop_one,
            OCCLUSAL_DROP_ONE_MAX_DEG,
            drop_one <= OCCLUSAL_DROP_ONE_MAX_DEG,
            "refuse",
        ),
    )
    if not all(gate.passed for gate in gates):
        failed = ",".join(gate.name for gate in gates if not gate.passed)
        return _refuse("arch_frame_gate_failed", gates, failed)

    fdi_index, fdi_problem = _accepted_midline(arch, planned, inputs.accepted_fdi)
    if fdi_problem is not None:
        return _refuse(fdi_problem, gates)
    lateral_index = _lateral_midline(planned, lateral)
    if fdi_index is not None and lateral_index is not None and fdi_index != lateral_index:
        return _refuse("midline_conflict", gates)
    midline_index = fdi_index if fdi_index is not None else lateral_index
    if midline_index is None or not 0 < midline_index < len(planned):
        return _refuse("midline_unclear", gates)
    source = "+".join(
        name
        for name, index in (("accepted_fdi", fdi_index), ("resolver_lateral", lateral_index))
        if index is not None
    )

    crown_hashes = {
        ref: crown_binding_sha256(ref, inputs.crowns[ref][0], inputs.crowns[ref][1])
        for ref in sequence
    }
    pivots = {ref: area_weighted_centroid(*inputs.crowns[ref]) for ref in planned}
    points = np.array([pivots[ref] for ref in planned])
    projected = np.stack([points @ right, points @ anterior], axis=1)
    curve, s = fit_arch_curve(projected)
    fitted = np.array([curve.point(float(value)) for value in s])
    rms = float(np.sqrt(np.mean(np.sum((fitted - projected) ** 2, axis=1))))

    frame = ArchFrame(
        arch_frame_id=arch_frame_id(inputs, planned, crown_hashes),
        arch=arch,
        occlusal=tuple(occlusal.tolist()),
        superior=tuple(superior.tolist()),
        anterior=tuple(anterior.tolist()),
        right=tuple(right.tolist()),
        midline_offset_mm=float(evidence.midline_offset_mm),
        sequence=tuple(planned),
        curve=curve,
        gates=gates,
        evidence={
            "resolver_version": evidence.resolver_version,
            "resolver_checks": dict(evidence.checks),
            "bindings": {
                "source_scan_sha256": inputs.source_scan_sha256,
                "segmentation_artifact_sha256": inputs.segmentation_artifact_sha256,
                "identity_artifact_sha256": inputs.identity_artifact_sha256,
            },
            "declared_units": inputs.declared_units,
            "excluded": sorted(inputs.excluded, key=tooth_sort_key),
            "midline_sequence_index": midline_index,
            "midline_source": source,
            "curve_points_mm": "area_weighted_crown_centroids",
            "curve_rms_mm": rms,
            "teeth": [
                {
                    "tooth_ref": ref,
                    "crown_binding_sha256": crown_hashes[ref],
                    "pivot_mm": list(pivots[ref]),
                    "chord_parameter": float(value),
                    "accepted_fdi": inputs.accepted_fdi.get(ref),
                }
                for ref, value in zip(planned, s, strict=True)
            ],
        },
    )
    return ArchFrameOutcome("ESTABLISHED", frame, gates)


def build_arch_frame(inputs: ArchFrameInputs) -> ArchFrame:
    outcome = evaluate_arch_frame(inputs)
    if outcome.frame is None:
        raise ArchFrameRefused(outcome)
    return outcome.frame


def evaluate_arch_pair(upper: ArchFrame, lower: ArchFrame) -> ArchPairOutcome:
    """Upper and lower frames must agree on superior (≤ 10°) and anterior (≤ 15°)."""
    if upper.arch != "upper" or lower.arch != "lower":
        return ArchPairOutcome("REFUSED", (), "arch_invalid")
    superior = _angle_deg(upper.superior, lower.superior)
    anterior = _angle_deg(upper.anterior, lower.anterior)
    gates = (
        Gate(
            "upper_lower_superior_deg",
            superior,
            UPPER_LOWER_SUPERIOR_MAX_DEG,
            superior <= UPPER_LOWER_SUPERIOR_MAX_DEG,
            "refuse",
        ),
        Gate(
            "upper_lower_anterior_deg",
            anterior,
            UPPER_LOWER_ANTERIOR_MAX_DEG,
            anterior <= UPPER_LOWER_ANTERIOR_MAX_DEG,
            "refuse",
        ),
    )
    if all(gate.passed for gate in gates):
        return ArchPairOutcome("ESTABLISHED", gates)
    return ArchPairOutcome("REFUSED", gates, "arch_frame_gate_failed")
