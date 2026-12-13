"""FDI identity resolver (``fdi-resolver-v1``): derived tooth identity per segmentation instance.

The segmentation instance (``upper:instance:4``) stays the immutable identity. This module derives
an FDI *candidate* for it from evidence and decides whether the candidate is VERIFIED, needs doctor
review, or is not available. The instance id or the input order is never used as evidence.

Evidence combined per arch:

* declared arch (the upload slot): quadrants 1/2 (upper) or 4/3 (lower);
* model tooth type: ToothInstanceNet 7-class output (central incisor .. second molar; third molars
  are folded into the second-molar class and left/right is NOT distinguished), either as class
  logits or as a hard label;
* arch geometry in the scan's own frame: occlusal normal, occlusal side (crown cervical boundary
  and scan body), anterior direction, mirror-symmetry midline and the order along the arch;
* spacing prior: literature mean mesiodistal crown widths (a fixed prior, not a learned model).

The ordered tooth sequence (patient right -> left) is assigned to the 16-position FDI template by
a minimum-cost dynamic program that allows missing teeth, closed extraction spaces and instances
with no consistent position (fragments, duplicates). Min-marginal costs give each tooth a margin
against its best alternative; deterministic checks then decide the state. Patient right is
``anterior x superior`` (right-handed anatomical frame); screen/camera left-right is never used.

The identity score is an engineering evidence score (monotone in the margin, 0..1). It is not a
probability, clinical accuracy, diagnostic confidence or model accuracy.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

RESOLVER_VERSION = "fdi-resolver-v1"
METHOD = "arch_sequence_min_cost_assignment_with_model_tooth_type"

TOOTH_TYPES: tuple[str, ...] = (
    "central_incisor",
    "lateral_incisor",
    "canine",
    "first_premolar",
    "second_premolar",
    "first_molar",
    "second_molar_or_third_molar",
)
N_TYPES = len(TOOTH_TYPES)

# Mean mesiodistal crown widths (mm) by position from the midline (1..8), permanent dentition
# (textbook dental-anatomy norms). Used only as a relative spacing prior.
_WIDTH_MM = {
    "upper": (8.5, 6.5, 7.5, 7.0, 6.5, 10.0, 9.0, 8.5),
    "lower": (5.0, 5.5, 7.0, 7.0, 7.0, 11.0, 10.5, 10.0),
}
_QUADRANTS = {"upper": (1, 2), "lower": (4, 3)}  # (patient right, patient left)

HARD_LABEL_PROBABILITY = 0.85
_SIDE_TAU_MM = 1.5
_SIDE_WEIGHT = 1.0
_SPACING_SIGMA = 0.25
_CLOSED_SPACE_PENALTY = 1.0
_UNASSIGNED_COST = 6.0
_VERIFY_MARGIN = 2.0
_SCORE_SCALE = 3.0
_CENTRAL_SIDE_TOLERANCE_MM = 2.5
_OPEN_GAP_RATIO = 0.75
_MIN_TEETH_FOR_FRAME = 4


class IdentityState(StrEnum):
    VERIFIED = "verified"
    REQUIRES_REVIEW = "requires_review"
    NOT_AVAILABLE = "not_available"


class MissingToothState(StrEnum):
    LIKELY_MISSING = "likely_missing"
    UNCERTAIN = "uncertain"
    DUPLICATE_OR_AMBIGUOUS = "duplicate_or_ambiguous"


@dataclass(frozen=True)
class MissingToothCandidate:
    fdi_candidate: int
    status: MissingToothState
    evidence: tuple[str, ...]
    reasons: tuple[str, ...]
    alignment_cost_delta: float | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "fdi_candidate": self.fdi_candidate,
            "status": self.status.value,
            "evidence": list(self.evidence),
            "reasons": list(self.reasons),
            "alignment_cost_delta": self.alignment_cost_delta,
        }


@dataclass(frozen=True)
class ToothObservation:
    """Geometry and model evidence for one segmentation instance (read-only input)."""

    tooth_ref: str
    centroid: tuple[float, float, float]
    cervical_centroid: tuple[float, float, float] | None = None
    type_probabilities: tuple[float, ...] | None = None
    type_source: str | None = None  # "model_logits" | "model_label"


@dataclass(frozen=True)
class ToothIdentityRecord:
    """Derived identity for one instance. ``fdi_candidate`` is shown only when VERIFIED."""

    tooth_instance_id: str
    arch: str
    fdi_candidate: int | None
    identity_state: IdentityState
    identity_score: float
    evidence_sources: tuple[str, ...]
    evidence: tuple[str, ...]
    reasons: tuple[str, ...]
    model_tooth_type: str | None
    assigned_tooth_type: str | None

    @property
    def displayable_fdi(self) -> int | None:
        return self.fdi_candidate if self.identity_state is IdentityState.VERIFIED else None

    def payload(self) -> dict[str, Any]:
        return {
            "tooth_instance_id": self.tooth_instance_id,
            "arch": self.arch,
            "fdi_candidate": self.fdi_candidate,
            "identity_state": self.identity_state.value,
            "identity_score": self.identity_score,
            "evidence_sources": list(self.evidence_sources),
            "evidence": list(self.evidence),
            "reasons": list(self.reasons),
            "model_tooth_type": self.model_tooth_type,
            "assigned_tooth_type": self.assigned_tooth_type,
        }


@dataclass(frozen=True)
class IdentityProvenance:
    source_artifact: str
    source_sha256: str | None
    derived_from_segmentation_version: str | None
    resolver_version: str = RESOLVER_VERSION
    method: str = METHOD
    resolved_at: str | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "source_artifact": self.source_artifact,
            "source_sha256": self.source_sha256,
            "derived_from_segmentation_version": self.derived_from_segmentation_version,
            "resolver_version": self.resolver_version,
            "method": self.method,
            "resolved_at": self.resolved_at,
        }


@dataclass(frozen=True)
class ArchIdentityResult:
    arch: str
    records: tuple[ToothIdentityRecord, ...]
    provenance: IdentityProvenance
    arch_checks: Mapping[str, Any] = field(default_factory=dict)
    inferred_missing_fdi: tuple[int, ...] = ()
    missing_candidates: tuple[MissingToothCandidate, ...] = ()
    presentation_only: bool = False
    clinical_validation: str = "NOT_ESTABLISHED"

    def by_ref(self) -> dict[str, ToothIdentityRecord]:
        return {record.tooth_instance_id: record for record in self.records}

    def payload(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "records": [record.payload() for record in self.records],
            "provenance": self.provenance.payload(),
            "arch_checks": dict(self.arch_checks),
            "inferred_missing_fdi": list(self.inferred_missing_fdi),
            "missing_candidates": [candidate.payload() for candidate in self.missing_candidates],
            "clinical_validation": self.clinical_validation,
        }


# --------------------------------------------------------------------------------------------
# Evidence adapters
# --------------------------------------------------------------------------------------------


def type_probabilities_from_logits(logits: Sequence[float]) -> tuple[float, ...]:
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (N_TYPES,) or not np.all(np.isfinite(values)):
        raise ValueError("class logits must be 7 finite values")
    shifted = np.exp(values - values.max())
    return tuple(float(v) for v in shifted / shifted.sum())


def model_type_index(label: int, arch: str) -> int | None:
    """Model class index 0..6 from either encoding the pipeline uses.

    Live engine: class index 0..6. Validated artifact: FDI-coded type 11..17 / 31..37 (side not
    distinguished). A type code from the other arch is a contradiction and yields ``None``.
    """
    value = int(label)
    if 0 <= value < N_TYPES:
        return value
    quadrant, position = divmod(value, 10)
    allowed = (1, 2) if arch == "upper" else (3, 4)
    if quadrant in allowed and 1 <= position <= N_TYPES:
        return position - 1
    return None


def type_probabilities_from_label(label: int, arch: str) -> tuple[float, ...] | None:
    index = model_type_index(label, arch)
    if index is None:
        return None
    rest = (1.0 - HARD_LABEL_PROBABILITY) / (N_TYPES - 1)
    return tuple(HARD_LABEL_PROBABILITY if k == index else rest for k in range(N_TYPES))


def cervical_boundary_centroid(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """Length-weighted centroid of the crown's open boundary (its cervical margin side)."""
    if len(faces) == 0:
        return None
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary) == 0:
        return None
    a, b = vertices[boundary[:, 0]], vertices[boundary[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    if length.sum() <= 0:
        return None
    return ((a + b) * 0.5 * length[:, None]).sum(axis=0) / length.sum()


def observations_from_tooth_instances(
    instances: Iterable[Mapping[str, Any]], arch: str
) -> tuple[ToothObservation, ...]:
    """Build observations from pipeline ``tooth_instances`` (vertices, faces, semantic_label...)."""
    observations: list[ToothObservation] = []
    for item in instances:
        ref = item.get("tooth_ref")
        vertices = np.asarray(item.get("vertices") or [], dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(item.get("faces") or [], dtype=np.int64).reshape(-1, 3)
        if not ref or len(vertices) == 0:
            continue
        centroid = vertices.mean(axis=0)
        cervical = cervical_boundary_centroid(vertices, faces)
        probabilities: tuple[float, ...] | None = None
        source: str | None = None
        if item.get("class_logits") is not None:
            probabilities, source = (
                type_probabilities_from_logits(item["class_logits"]),
                "model_logits",
            )
        elif item.get("semantic_label") is not None:
            probabilities = type_probabilities_from_label(int(item["semantic_label"]), arch)
            source = "model_label" if probabilities is not None else None
        observations.append(
            ToothObservation(
                tooth_ref=str(ref),
                centroid=tuple(float(v) for v in centroid),
                cervical_centroid=None if cervical is None else tuple(float(v) for v in cervical),
                type_probabilities=probabilities,
                type_source=source,
            )
        )
    return tuple(observations)


# --------------------------------------------------------------------------------------------
# Template
# --------------------------------------------------------------------------------------------


def _template(arch: str) -> list[tuple[int, int, int]]:
    """16 positions patient right -> left: (fdi, position_from_midline, side) with side +1 right."""
    right_q, left_q = _QUADRANTS[arch]
    right = [(right_q * 10 + k, k, +1) for k in range(8, 0, -1)]
    left = [(left_q * 10 + k, k, -1) for k in range(1, 9)]
    return right + left


def _type_of_position(k: int) -> int:
    return min(k, N_TYPES) - 1


def _skip_cost(k: int) -> float:
    if k == 8:
        return 0.3  # third molars are commonly absent / unerupted
    if k == 7:
        return 2.5
    return 3.0


# --------------------------------------------------------------------------------------------
# Arch frame
# --------------------------------------------------------------------------------------------


@dataclass
class _Frame:
    ok: bool
    available: bool
    checks: dict[str, Any]
    order: list[int] = field(default_factory=list)
    lateral: np.ndarray | None = None  # signed distance to the midline, + = patient right
    occlusal: np.ndarray | None = None
    superior: np.ndarray | None = None
    anterior: np.ndarray | None = None
    right: np.ndarray | None = None  # anterior x superior (patient right)


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else None


def _arch_frame(
    points: np.ndarray,
    cervical: list[np.ndarray | None],
    probabilities: list[tuple[float, ...] | None],
    arch: str,
    scan_centroid: np.ndarray | None,
) -> _Frame:
    checks: dict[str, Any] = {}
    n = len(points)
    if n < _MIN_TEETH_FOR_FRAME:
        checks["frame"] = f"too_few_teeth:{n}"
        return _Frame(ok=False, available=False, checks=checks)

    center = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh((points - center).T @ (points - center))
    normal = eigenvectors[:, 0]
    planarity = float(eigenvalues[0] / max(eigenvalues[1], 1e-9))
    checks["planarity_ratio"] = round(planarity, 4)

    votes: dict[str, int] = {}
    apical = [c - p for c, p in zip(cervical, points, strict=True) if c is not None]
    if apical:
        projection = float(np.mean([v @ normal for v in apical]))
        if abs(projection) > 1e-6:
            votes["cervical_boundary"] = -1 if projection > 0 else 1
    if scan_centroid is not None:
        projection = float((center - scan_centroid) @ normal)
        if abs(projection) > 1e-6:
            votes["scan_body"] = 1 if projection > 0 else -1
    checks["occlusal_votes"] = dict(sorted(votes.items()))
    if not votes:
        checks["frame"] = "occlusal_direction_unknown"
        return _Frame(ok=False, available=False, checks=checks)
    conflict = len(set(votes.values())) > 1
    occlusal = normal * (votes.get("cervical_boundary") or votes["scan_body"])
    superior = -occlusal if arch == "upper" else occlusal

    basis_u = eigenvectors[:, 2]
    basis_v = np.cross(occlusal, basis_u)
    flat = np.stack([(points - center) @ basis_u, (points - center) @ basis_v], axis=1)
    angles = np.arctan2(flat[:, 1] - flat[:, 1].mean(), flat[:, 0] - flat[:, 0].mean())
    by_angle = sorted(range(n), key=lambda i: (float(angles[i]), i))
    sorted_angles = [float(angles[i]) for i in by_angle]
    gaps = [
        (sorted_angles[(k + 1) % n] - sorted_angles[k]) % (2 * math.pi) if n > 1 else 2 * math.pi
        for k in range(n)
    ]
    widest = int(np.argmax(gaps))
    order = by_angle[widest + 1 :] + by_angle[: widest + 1]
    opening_deg = math.degrees(gaps[widest])
    checks["arch_opening_deg"] = round(opening_deg, 1)

    endpoints_mid = (points[order[0]] + points[order[-1]]) / 2
    anterior0 = _unit((center - endpoints_mid) - ((center - endpoints_mid) @ occlusal) * occlusal)
    if anterior0 is None:
        checks["frame"] = "anterior_direction_unknown"
        return _Frame(ok=False, available=False, checks=checks)

    # Mirror-symmetry refinement of the anterior axis and the midline offset (grid, deterministic).
    rel = points - center
    best: tuple[float, float, float] | None = None
    offsets = np.arange(-15.0, 15.0 + 1e-9, 0.25)
    for degrees in sorted(np.arange(-20, 21, 1), key=lambda d: (abs(d), d)):
        theta = math.radians(float(degrees))
        anterior = anterior0 * math.cos(theta) + np.cross(occlusal, anterior0) * math.sin(theta)
        right_axis = np.cross(anterior, superior)
        x = rel @ right_axis
        y = rel @ anterior
        mirrored = 2 * offsets[:, None] - x[None, :]
        dist = np.sqrt(
            (mirrored[:, :, None] - x[None, None, :]) ** 2
            + (y[None, :, None] - y[None, None, :]) ** 2
        )
        cost = dist.min(axis=2).mean(axis=1)
        k = int(np.argmin(cost))
        candidate = (float(cost[k]), float(degrees), float(offsets[k]))
        if best is None or candidate[0] < best[0] - 1e-9:
            best = candidate
    assert best is not None
    residual, degrees, midline = best
    theta = math.radians(degrees)
    anterior = anterior0 * math.cos(theta) + np.cross(occlusal, anterior0) * math.sin(theta)
    right_axis = np.cross(anterior, superior)
    lateral = rel @ right_axis - midline
    forward = rel @ anterior
    checks["symmetry_residual_mm"] = round(residual, 3)
    checks["symmetry_rotation_deg"] = degrees
    checks["midline_offset_mm"] = round(midline, 3)

    if lateral[order[0]] < lateral[order[-1]]:
        order = order[::-1]

    issues: list[str] = []
    if conflict:
        issues.append("occlusal_direction_evidence_conflict")
    if planarity > 0.35:
        issues.append("arch_not_planar")
    if opening_deg < 60.0:
        issues.append("arch_opening_unclear")
    if not (np.any(lateral > 2.0) and np.any(lateral < -2.0)):
        issues.append("arch_does_not_span_midline")
    typed = [(int(np.argmax(p)), i) for i, p in enumerate(probabilities) if p is not None]
    incisors = [forward[i] for t, i in typed if t <= 1]
    molars = [forward[i] for t, i in typed if t >= 5]
    if incisors and molars:
        separation = float(np.mean(incisors) - np.mean(molars))
        checks["incisor_molar_separation_mm"] = round(separation, 2)
        if separation < 5.0:
            issues.append("anterior_direction_conflicts_with_tooth_types")
    checks["frame_issues"] = issues
    checks["frame"] = "established" if not issues else "requires_review"
    return _Frame(
        ok=not issues,
        available=True,
        checks=checks,
        order=order,
        lateral=lateral,
        occlusal=occlusal,
        superior=superior,
        anterior=anterior,
        right=right_axis,
    )


# --------------------------------------------------------------------------------------------
# Sequence assignment
# --------------------------------------------------------------------------------------------


def _huber_array(z: np.ndarray) -> np.ndarray:
    z = np.abs(z)
    return np.where(z < 2.0, 0.5 * z * z, 2.0 * z - 2.0)


class _Assignment:
    def __init__(
        self,
        seq_points: np.ndarray,
        seq_probs: list[tuple[float, ...] | None],
        seq_lateral: np.ndarray,
        arch: str,
    ) -> None:
        self.n = len(seq_points)
        self.template = _template(arch)
        self.J = len(self.template)
        widths = _WIDTH_MM[arch]
        self.width = np.array([widths[k - 1] for _, k, _ in self.template])
        self.skip = np.array([_skip_cost(k) for _, k, _ in self.template])
        self.points = seq_points
        self.unary = np.zeros((self.n, self.J))
        for i in range(self.n):
            for j, (_, k, side) in enumerate(self.template):
                cost = 0.0
                if seq_probs[i] is not None:
                    cost += -math.log(max(seq_probs[i][_type_of_position(k)], 1e-6))
                z = -side * float(seq_lateral[i]) / _SIDE_TAU_MM
                cost += _SIDE_WEIGHT * (
                    z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
                )
                self.unary[i, j] = cost
        self.prefix_skip = np.concatenate([[0.0], np.cumsum(self.skip)])

    def skip_between(self, j0: int, j1: int) -> float:
        return float(self.prefix_skip[j1] - self.prefix_skip[j0 + 1]) if j1 > j0 + 1 else 0.0

    def expected(self, j0: int, j1: int) -> tuple[float, float]:
        closed = self.width[j0] / 2 + self.width[j1] / 2
        return closed + float(self.width[j0 + 1 : j1].sum()), closed

    def pair_costs(self, scale: float) -> np.ndarray:
        J = self.J
        open_d = np.full((J, J), np.nan)
        closed_d = np.full((J, J), np.nan)
        skips = np.zeros((J, J))
        for j0 in range(J):
            for j1 in range(j0 + 1, J):
                open_d[j0, j1], closed_d[j0, j1] = self.expected(j0, j1)
                skips[j0, j1] = self.skip_between(j0, j1)
        upper = np.triu(np.ones((J, J), dtype=bool), k=1)
        interior = np.triu(np.ones((J, J), dtype=bool), k=2)
        cost = np.full((self.n, self.n, J, J), np.inf)
        for a in range(self.n):
            for b in range(a + 1, self.n):
                d = max(float(np.linalg.norm(self.points[b] - self.points[a])), 1e-3)
                with np.errstate(invalid="ignore"):
                    spacing = _huber_array(np.log(d / (scale * open_d)) / _SPACING_SIGMA)
                    closed = (
                        _huber_array(np.log(d / (scale * closed_d)) / _SPACING_SIGMA)
                        + _CLOSED_SPACE_PENALTY
                    )
                spacing = np.where(interior, np.minimum(spacing, closed), spacing)
                cost[a, b] = np.where(upper, spacing + skips, np.inf)
        return cost

    def solve(
        self, pair: np.ndarray, forbid: tuple[int, int] | None = None, force_none: int | None = None
    ):
        """Min-cost monotone assignment. Returns (total, assignment list with -1 = unassigned)."""
        n, J = self.n, self.J
        none_prefix = np.arange(n + 1) * _UNASSIGNED_COST
        unary = self.unary.copy()
        if forbid is not None:
            unary[forbid] = np.inf
        if force_none is not None:
            unary[force_none, :] = np.inf
        f = np.full((n, J), np.inf)
        back: dict[tuple[int, int], tuple[int, int] | None] = {}
        for i in range(n):
            # predecessor table: f[a, j0] + unassigned teeth between a and i
            between = (none_prefix[i - np.arange(i) - 1])[:, None] if i else None
            for j in range(J):
                if not np.isfinite(unary[i, j]):
                    continue
                best = none_prefix[i] + float(self.prefix_skip[j])
                arg: tuple[int, int] | None = None
                if i and j:
                    candidates = f[:i, :j] + between + pair[:i, i, :j, j]
                    flat = int(np.argmin(candidates))
                    value = float(candidates.flat[flat])
                    if value < best - 1e-12:
                        best, arg = value, divmod(flat, j)
                f[i, j] = best + unary[i, j]
                back[(i, j)] = arg
        total = none_prefix[n] + float(self.prefix_skip[J])
        end: tuple[int, int] | None = None
        closing = (
            f
            + none_prefix[n - 1 - np.arange(n)][:, None]
            + (self.prefix_skip[J] - self.prefix_skip[1 : J + 1])[None, :]
        )
        flat = int(np.argmin(closing))
        if float(closing.flat[flat]) < total - 1e-12:
            total, end = float(closing.flat[flat]), divmod(flat, J)
        assignment = [-1] * n
        node = end
        while node is not None:
            assignment[node[0]] = node[1]
            node = back[node]
        return float(total), assignment


# --------------------------------------------------------------------------------------------
# Resolver
# --------------------------------------------------------------------------------------------


def resolve_arch(
    observations: Sequence[ToothObservation],
    arch: str,
    *,
    provenance: IdentityProvenance,
    scan_centroid: Sequence[float] | None = None,
) -> ArchIdentityResult:
    """Derive FDI identities for one arch. Inputs are never modified."""
    if arch not in _QUADRANTS:
        raise ValueError(f"arch must be 'upper' or 'lower', got {arch!r}")
    obs = sorted(observations, key=lambda o: o.tooth_ref)
    refs = [o.tooth_ref for o in obs]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate tooth_ref in observations")
    points = np.array([o.centroid for o in obs], dtype=np.float64).reshape(-1, 3)
    cervical = [
        None if o.cervical_centroid is None else np.asarray(o.cervical_centroid, float) for o in obs
    ]
    probabilities = [o.type_probabilities for o in obs]
    scan = None if scan_centroid is None else np.asarray(scan_centroid, dtype=np.float64)

    frame = _arch_frame(points, cervical, probabilities, arch, scan)
    if not frame.available:
        records = tuple(
            _record(
                o,
                arch,
                None,
                IdentityState.NOT_AVAILABLE,
                0.0,
                ("declared_arch",),
                (),
                (frame.checks["frame"],),
            )
            for o in obs
        )
        return ArchIdentityResult(
            arch, _in_input_order(records, observations), provenance, frame.checks
        )

    order = frame.order
    seq_points = points[order]
    seq_probs = [probabilities[i] for i in order]
    seq_lateral = frame.lateral[order]
    solver = _Assignment(seq_points, seq_probs, seq_lateral, arch)

    # Global size: start from contiguous spacing, refine once from the first solution.
    path = (
        float(np.linalg.norm(np.diff(seq_points, axis=0), axis=1).sum()) if len(order) > 1 else 0.0
    )
    contiguous = float(np.sort(solver.width)[::-1][: len(order)].mean()) * max(len(order) - 1, 1)
    scale = path / contiguous if contiguous > 0 else 1.0
    pair = solver.pair_costs(scale)
    total, assignment = solver.solve(pair)
    ratios = []
    previous = None
    for i, j in enumerate(assignment):
        if j < 0:
            continue
        if previous is not None and j == assignment[previous] + 1 and i == previous + 1:
            d = float(np.linalg.norm(seq_points[i] - seq_points[previous]))
            ratios.append(d / solver.expected(assignment[previous], j)[0])
        previous = i
    if ratios:
        scale = float(np.median(ratios))
        pair = solver.pair_costs(scale)
        total, assignment = solver.solve(pair)

    template = solver.template
    slot_omissions: dict[int, tuple[float, list[int]]] = {}
    for position in range(solver.J):
        saved = solver.unary[:, position].copy()
        solver.unary[:, position] = np.inf
        try:
            alternative_cost, alternative_assignment = solver.solve(pair)
        finally:
            solver.unary[:, position] = saved
        slot_omissions[position] = (
            max(0.0, alternative_cost - total),
            alternative_assignment,
        )
    assigned_positions = {j for j in assignment if j >= 0}
    lo, hi = (min(assigned_positions), max(assigned_positions)) if assigned_positions else (0, -1)
    inferred_missing = tuple(
        template[j][0] for j in range(lo + 1, hi) if j not in assigned_positions
    )
    sequence_by_position = {
        position: sequence_index
        for sequence_index, position in enumerate(assignment)
        if position >= 0
    }
    missing_candidates: list[MissingToothCandidate] = []
    for position, (fdi, _, _) in enumerate(template):
        if position in assigned_positions:
            continue
        lower_positions = [candidate for candidate in sequence_by_position if candidate < position]
        upper_positions = [candidate for candidate in sequence_by_position if candidate > position]
        if lower_positions and upper_positions:
            left_position = max(lower_positions)
            right_position = min(upper_positions)
            left_sequence = sequence_by_position[left_position]
            right_sequence = sequence_by_position[right_position]
            left_type = _type_of_position(template[left_position][1])
            right_type = _type_of_position(template[right_position][1])
            left_probabilities = seq_probs[left_sequence]
            right_probabilities = seq_probs[right_sequence]
            type_evidence = (
                left_probabilities is not None
                and right_probabilities is not None
                and int(np.argmax(left_probabilities)) == left_type
                and int(np.argmax(right_probabilities)) == right_type
            )
            observed_spacing = float(
                np.linalg.norm(seq_points[right_sequence] - seq_points[left_sequence])
            )
            expected_spacing = scale * solver.expected(left_position, right_position)[0]
            open_gap = observed_spacing >= _OPEN_GAP_RATIO * expected_spacing
            if open_gap and type_evidence:
                status = MissingToothState.LIKELY_MISSING
                reasons = ("open_gap_with_adjacent_model_type_agreement",)
            else:
                status = MissingToothState.UNCERTAIN
                reasons = ("gap_evidence_incomplete",)
            evidence = (
                f"left_tooth_ref:{refs[order[left_sequence]]}",
                f"right_tooth_ref:{refs[order[right_sequence]]}",
                f"adjacent_model_type_agreement:{str(type_evidence).lower()}",
                f"open_spacing_evidence:{str(open_gap).lower()}",
            )
        else:
            status = MissingToothState.UNCERTAIN
            reasons = ("outside_observed_tooth_span",)
            evidence = (
                "no segmented instance assigned to this FDI position",
                "scan coverage and residual-root/restoration evidence not assessed",
            )
        missing_candidates.append(
            MissingToothCandidate(
                fdi,
                status,
                evidence,
                reasons,
                alignment_cost_delta=0.0,
            )
        )
    checks = dict(frame.checks)
    checks["spacing_scale"] = round(scale, 4)
    checks["sequence"] = [refs[i] for i in order]
    checks["slot_omission_alternatives"] = [
        {
            "fdi_candidate": template[position][0],
            "alignment_cost_delta": round(delta, 4),
            "unassigned_tooth_refs": [
                refs[order[sequence_index]]
                for sequence_index, alternative_position in enumerate(alternative_assignment)
                if alternative_position < 0
            ],
        }
        for position, (delta, alternative_assignment) in slot_omissions.items()
        if delta < _VERIFY_MARGIN and position in assigned_positions
    ]

    records: list[ToothIdentityRecord] = []
    for s, i in enumerate(order):
        o = obs[i]
        j = assignment[s]
        alternatives = [solver.solve(pair, force_none=s)[0]] if j >= 0 else []
        alternatives += [_forced(solver, pair, s, alt) for alt in range(solver.J) if alt != j]
        margin = max(0.0, min(alternatives) - total) if alternatives else 0.0
        score = round(1.0 - math.exp(-margin / _SCORE_SCALE), 4)
        model_type = (
            int(np.argmax(o.type_probabilities)) if o.type_probabilities is not None else None
        )
        evidence_sources = [
            "declared_arch",
            "arch_sequence",
            "patient_side_geometry",
            "spacing_prior",
        ]
        evidence = [f"declared_arch:{arch}", f"sequence_index:{s + 1}/{len(order)}"]
        reasons: list[str] = []
        if model_type is not None:
            evidence_sources.insert(1, f"model_tooth_type:{o.type_source}")
            evidence.append(f"model_tooth_type:{TOOTH_TYPES[model_type]}")
        lateral = float(seq_lateral[s])
        evidence.append(f"lateral_from_midline_mm:{lateral:+.1f}")
        if j < 0:
            reasons.append("no_consistent_fdi_position")
            records.append(
                _record(
                    o,
                    arch,
                    None,
                    IdentityState.REQUIRES_REVIEW,
                    score,
                    tuple(evidence_sources),
                    tuple(evidence),
                    tuple(reasons),
                    model_type,
                    None,
                )
            )
            continue
        fdi, k, side = template[j]
        assigned_type = _type_of_position(k)
        evidence.append(f"margin:{margin:.2f}")
        if not frame.ok:
            reasons.extend(frame.checks.get("frame_issues", []))
        if model_type is None:
            reasons.append("no_model_tooth_type")
        elif model_type != assigned_type:
            reasons.append("model_tooth_type_disagrees")
        if side * lateral < 0 and not (k == 1 and abs(lateral) <= _CENTRAL_SIDE_TOLERANCE_MM):
            reasons.append("patient_side_conflict")
        if margin < _VERIFY_MARGIN:
            reasons.append("ambiguous_alternative_position")
        for neighbour in (s - 1, s + 1):
            if not 0 <= neighbour < len(order) or assignment[neighbour] < 0:
                continue
            a, b = sorted((assignment[neighbour], j))
            if b - a <= 1:
                continue
            p, q = sorted((neighbour, s))
            observed = float(np.linalg.norm(seq_points[q] - seq_points[p]))
            neighbour_type = seq_probs[neighbour]
            neighbour_agrees = neighbour_type is not None and int(
                np.argmax(neighbour_type)
            ) == _type_of_position(template[assignment[neighbour]][1])
            open_gap = observed >= _OPEN_GAP_RATIO * scale * solver.expected(a, b)[0]
            if not (open_gap and neighbour_agrees and model_type == assigned_type):
                reasons.append("adjacent_inferred_missing_tooth_unconfirmed")
        state = IdentityState.VERIFIED if not reasons else IdentityState.REQUIRES_REVIEW
        records.append(
            _record(
                o,
                arch,
                fdi,
                state,
                score,
                tuple(evidence_sources),
                tuple(evidence),
                tuple(dict.fromkeys(reasons)),
                model_type,
                assigned_type,
            )
        )
    validated = validate_identity_assignment(records, arch, sequence=[refs[i] for i in order])
    validated_by_ref = {record.tooth_instance_id: record for record in validated}
    for sequence_index, position in enumerate(assignment):
        if position < 0:
            continue
        record = validated_by_ref[refs[order[sequence_index]]]
        if record.identity_state is not IdentityState.REQUIRES_REVIEW:
            continue
        fdi = template[position][0]
        omission_delta, alternative_assignment = slot_omissions[position]
        if omission_delta < _VERIFY_MARGIN:
            unassigned_refs = [
                refs[order[sequence_index]]
                for sequence_index, alternative_position in enumerate(alternative_assignment)
                if alternative_position < 0
            ]
            missing_candidates.append(
                MissingToothCandidate(
                    fdi,
                    MissingToothState.UNCERTAIN,
                    (
                        f"best_alignment_assigns_tooth_ref:{record.tooth_instance_id}",
                        f"alternative_alignment_omission_cost_delta:{omission_delta:.4f}",
                        *(
                            f"alternative_alignment_unassigned_tooth_ref:{ref}"
                            for ref in unassigned_refs
                        ),
                    ),
                    ("near_optimal_alignment_omits_fdi_position",),
                    alignment_cost_delta=round(omission_delta, 4),
                )
            )
            continue
        missing_candidates.append(
            MissingToothCandidate(
                fdi,
                MissingToothState.DUPLICATE_OR_AMBIGUOUS,
                (
                    f"assigned_tooth_ref:{record.tooth_instance_id}",
                    f"identity_review_reasons:{','.join(record.reasons)}",
                ),
                ("assigned_identity_requires_review",),
                alignment_cost_delta=round(omission_delta, 4),
            )
        )
    position_by_fdi = {fdi: position for position, (fdi, _, _) in enumerate(template)}
    missing_candidates.sort(key=lambda candidate: position_by_fdi[candidate.fdi_candidate])
    return ArchIdentityResult(
        arch,
        _in_input_order(tuple(validated), observations),
        provenance,
        checks,
        inferred_missing,
        tuple(missing_candidates),
    )


def validate_identity_assignment(
    records: Sequence[ToothIdentityRecord],
    arch: str,
    *,
    sequence: Sequence[str] | None = None,
) -> list[ToothIdentityRecord]:
    """Deterministic gate over candidate identities; failing records are downgraded, not rewritten.

    Checks: FDI number valid and in the declared arch's quadrants, no duplicate FDI, and FDI order
    monotone along the arch sequence (patient right -> left). The candidate number is kept so the
    doctor sees what was proposed.
    """
    rank = {fdi: index for index, (fdi, _, _) in enumerate(_template(arch))}
    failures: dict[str, list[str]] = {r.tooth_instance_id: [] for r in records}
    counts: dict[int, int] = {}
    for record in records:
        if record.fdi_candidate is not None:
            counts[record.fdi_candidate] = counts.get(record.fdi_candidate, 0) + 1
    for record in records:
        fdi = record.fdi_candidate
        if fdi is None:
            continue
        if fdi not in rank:
            quadrant = fdi // 10
            failures[record.tooth_instance_id].append(
                "fdi_outside_declared_arch" if quadrant in (1, 2, 3, 4) else "invalid_fdi_number"
            )
        if counts[fdi] > 1:
            failures[record.tooth_instance_id].append("duplicate_fdi_candidate")
    if sequence is not None:
        by_ref = {r.tooth_instance_id: r for r in records}
        ranked = [
            (ref, rank[by_ref[ref].fdi_candidate])
            for ref in sequence
            if ref in by_ref and by_ref[ref].fdi_candidate in rank
        ]
        for (ref_a, rank_a), (ref_b, rank_b) in zip(ranked, ranked[1:], strict=False):
            if rank_b <= rank_a:
                failures[ref_a].append("fdi_order_violates_arch_sequence")
                failures[ref_b].append("fdi_order_violates_arch_sequence")
    out: list[ToothIdentityRecord] = []
    for record in records:
        extra = failures[record.tooth_instance_id]
        if not extra:
            out.append(record)
            continue
        out.append(
            ToothIdentityRecord(
                tooth_instance_id=record.tooth_instance_id,
                arch=record.arch,
                fdi_candidate=record.fdi_candidate,
                identity_state=IdentityState.REQUIRES_REVIEW,
                identity_score=record.identity_score,
                evidence_sources=record.evidence_sources,
                evidence=record.evidence,
                reasons=tuple(dict.fromkeys((*record.reasons, *extra))),
                model_tooth_type=record.model_tooth_type,
                assigned_tooth_type=record.assigned_tooth_type,
            )
        )
    return out


def _forced(solver: _Assignment, pair: np.ndarray, s: int, alt: int) -> float:
    """Best total with sequence tooth ``s`` forced to template position ``alt``."""
    saved = solver.unary[s].copy()
    solver.unary[s, :] = np.inf
    solver.unary[s, alt] = saved[alt]
    try:
        return solver.solve(pair)[0]
    finally:
        solver.unary[s] = saved


def _record(
    o: ToothObservation,
    arch: str,
    fdi: int | None,
    state: IdentityState,
    score: float,
    sources: tuple[str, ...],
    evidence: tuple[str, ...],
    reasons: tuple[str, ...],
    model_type: int | None = None,
    assigned_type: int | None = None,
) -> ToothIdentityRecord:
    return ToothIdentityRecord(
        tooth_instance_id=o.tooth_ref,
        arch=arch,
        fdi_candidate=fdi,
        identity_state=state,
        identity_score=score,
        evidence_sources=sources,
        evidence=evidence,
        reasons=reasons,
        model_tooth_type=None if model_type is None else TOOTH_TYPES[model_type],
        assigned_tooth_type=None if assigned_type is None else TOOTH_TYPES[assigned_type],
    )


def _in_input_order(
    records: tuple[ToothIdentityRecord, ...], observations: Sequence[ToothObservation]
) -> tuple[ToothIdentityRecord, ...]:
    by_ref = {r.tooth_instance_id: r for r in records}
    return tuple(by_ref[o.tooth_ref] for o in observations)


# --------------------------------------------------------------------------------------------
# Arch-frame evidence (read-only export for downstream planning frames)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchFrameEvidence:
    """The arch frame ``resolve_arch`` computes, as unit vectors in the scan's own frame.

    Pure and in memory: nothing here is persisted, and identity results are unaffected.
    """

    arch: str
    available: bool
    occlusal: tuple[float, float, float] | None
    superior: tuple[float, float, float] | None
    anterior: tuple[float, float, float] | None
    right: tuple[float, float, float] | None
    midline_offset_mm: float | None
    lateral_by_ref: Mapping[str, float]
    order_refs: tuple[str, ...]
    checks: Mapping[str, Any]
    resolver_version: str = RESOLVER_VERSION


def _vector(value: np.ndarray | None) -> tuple[float, float, float] | None:
    if value is None:
        return None
    x, y, z = (float(item) for item in value)
    return (x, y, z)


def arch_frame_evidence(
    observations: Sequence[ToothObservation],
    arch: str,
    *,
    scan_centroid: Sequence[float] | None,
) -> ArchFrameEvidence:
    """Run ``_arch_frame`` exactly as ``resolve_arch`` does and return its frame vectors."""
    if arch not in _QUADRANTS:
        raise ValueError(f"arch must be 'upper' or 'lower', got {arch!r}")
    obs = sorted(observations, key=lambda o: o.tooth_ref)
    refs = [o.tooth_ref for o in obs]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate tooth_ref in observations")
    points = np.array([o.centroid for o in obs], dtype=np.float64).reshape(-1, 3)
    cervical = [
        None if o.cervical_centroid is None else np.asarray(o.cervical_centroid, float) for o in obs
    ]
    probabilities = [o.type_probabilities for o in obs]
    scan = None if scan_centroid is None else np.asarray(scan_centroid, dtype=np.float64)
    frame = _arch_frame(points, cervical, probabilities, arch, scan)
    checks: dict[str, Any] = {}
    for key, value in frame.checks.items():
        if isinstance(value, dict):
            value = dict(value)
        elif isinstance(value, list):
            value = list(value)
        checks[key] = value
    available = frame.available and frame.lateral is not None
    return ArchFrameEvidence(
        arch=arch,
        available=available,
        occlusal=_vector(frame.occlusal),
        superior=_vector(frame.superior),
        anterior=_vector(frame.anterior),
        right=_vector(frame.right),
        midline_offset_mm=checks.get("midline_offset_mm") if available else None,
        lateral_by_ref=(
            {refs[i]: float(frame.lateral[i]) for i in range(len(refs))} if available else {}
        ),
        order_refs=tuple(refs[i] for i in frame.order) if available else (),
        checks=checks,
    )
