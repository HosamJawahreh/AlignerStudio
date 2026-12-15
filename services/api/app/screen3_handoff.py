"""Screen 2 state -> Screen 3 planning input (Stage 0).

This is the only code that reads Screen 2 artifacts for planning, and it only reads.
It prefers ``verify_review.accepted_state`` when available. Automatic mode may instead
consume the current segmentation-bound planning draft without requiring rebuild or
doctor acceptance. Both paths re-hash bound artifacts and read crowns from the bound
run file (no re-segmentation or geometry change). Any inconsistency refuses explicitly.

Case ``5e68ca3b`` is not accepted. Tests may build ``HandoffInputs`` for it with
``acceptance_kind = "REGRESSION_FIXTURE_NOT_ACCEPTED"`` and no FDI.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from domain.tooth_pose.canonical import sha256_hex, tooth_sort_key
from domain.tooth_pose.conventions import DEFAULT_CONVENTION, ConventionConfig
from domain.tooth_pose.model import (
    ArchFrame,
    CubicCurve,
    Gate,
    PlanTooth,
    ToothFrame,
    ToothPose,
)
from engines.identity.fdi_resolver import (
    RESOLVER_VERSION,
    arch_frame_evidence,
    observations_from_tooth_instances,
)
from engines.tooth_frame.arch_frame import (
    ArchFrameInputs,
    area_weighted_centroid,
    evaluate_arch_frame,
    fit_arch_curve,
    evaluate_arch_pair,
)
from engines.tooth_frame.tooth_frame_l0 import evaluate_tooth_frames, forced_role

from app.screen3_crowns import (
    CrownError,
    CrownSnapshot,
    planning_tooth_ref,
    read_bound_run,
    sha256_file,
)

SCREEN2_ACCEPTED = "SCREEN2_ACCEPTED"
SCREEN2_AUTOMATIC_DRAFT = "SCREEN2_AUTOMATIC_DRAFT"
REGRESSION_FIXTURE_NOT_ACCEPTED = "REGRESSION_FIXTURE_NOT_ACCEPTED"
ACCEPTANCE_KINDS = (SCREEN2_ACCEPTED, SCREEN2_AUTOMATIC_DRAFT, REGRESSION_FIXTURE_NOT_ACCEPTED)
ARCH_ORDER = ("upper", "lower")
BINDING_KEYS = (
    "source_scan_sha256",
    "segmentation_artifact_sha256",
    "identity_artifact_sha256",
    "rebuilt_mesh_sha256",
)
PLANNED_STATUSES = ("verified", "doctor_confirmed", "doctor_override")
MISSING_STATUS = "missing"
FIXTURE_STATUS = "not_accepted"
QUADRANTS = {"upper": (1, 2), "lower": (4, 3)}
IDENTITY_SCHEMA = "derived_tooth_identity/v1"
EXCLUDED_CONTEXT_METHOD = "excluded-context/1"
PLAUSIBILITY_METHOD = "screen3-units-plausibility/1"
ARCH_WIDTH_BOUNDS_MM = (35.0, 75.0)
CROWN_EXTENT_BOUNDS_MM = (4.0, 16.0)


class HandoffError(Exception):
    """A refusal with an API-ready code and status; never a partial result."""

    def __init__(self, code: str, status: int = 409, detail: str = "", **extra: Any) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.status = status
        self.detail = detail
        self.extra = extra


@dataclass(frozen=True)
class ArchSources:
    run_path: Path
    identity_path: Path
    upload_path: Path


@dataclass(frozen=True)
class UnitsDeclaration:
    declared_units: str
    units_declared_by: str
    units_declared_at: str


@dataclass(frozen=True)
class HandoffInputs:
    """Everything the handoff reads, as handed over; ``teeth`` mirror ``accepted_state``."""

    case_id: str
    acceptance_kind: str
    review_sha256: str | None
    accepted_at: str | None
    bindings: Mapping[str, Mapping[str, str]]
    teeth: tuple[Mapping[str, Any], ...]
    sources: Mapping[str, ArchSources]
    absent_fdi: Mapping[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class HandoffResult:
    case_id: str
    source: Mapping[str, Any]
    crowns: Mapping[str, Mapping[str, Any]]
    crown_geometry: Mapping[str, CrownSnapshot] = field(repr=False)
    arch_frames: Mapping[str, ArchFrame]
    tooth_frames: Mapping[str, ToothFrame]
    initial_teeth: tuple[PlanTooth, ...]
    convention: ConventionConfig

    @property
    def acceptance_kind(self) -> str:
        return str(self.source["acceptance_kind"])

    @property
    def teeth_requiring_review(self) -> tuple[str, ...]:
        return tuple(
            ref for ref, frame in self.tooth_frames.items() if frame.status == "REQUIRES_REVIEW"
        )


def excluded_context_id(arch_frame_id: str, tooth_ref: str, crown_hash: str) -> str:
    """Pose reference of an EXCLUDED (Screen 2 missing) crown, which has no tooth frame."""
    return sha256_hex(
        {
            "method": EXCLUDED_CONTEXT_METHOD,
            "arch_frame_id": arch_frame_id,
            "tooth_ref": tooth_ref,
            "crown_binding_sha256": crown_hash,
        }
    )


def _gate_documents(gates: Any) -> list[dict[str, Any]]:
    return [gate.to_document() for gate in gates]


def _check_units(units: UnitsDeclaration) -> None:
    if units.declared_units != "mm":
        raise HandoffError("units_not_declared", detail="declared_units must be 'mm'")
    if units.units_declared_by not in ("doctor", "system"):
        raise HandoffError("units_not_declared", detail="units_declared_by must be doctor or system")
    if not isinstance(units.units_declared_at, str) or not units.units_declared_at:
        raise HandoffError("units_not_declared", detail="units_declared_at missing")


def _check_bindings(inputs: HandoffInputs) -> list[str]:
    arches = [arch for arch in ARCH_ORDER if arch in inputs.bindings]
    if not arches or set(inputs.bindings) != set(arches):
        raise HandoffError("binding_missing", detail="no valid arch bindings")
    if set(inputs.sources) != set(arches):
        raise HandoffError("binding_missing", detail="sources do not match bound arches")
    for arch in arches:
        binding = inputs.bindings[arch]
        keys = (
            BINDING_KEYS[:3]
            if inputs.acceptance_kind == SCREEN2_AUTOMATIC_DRAFT
            else BINDING_KEYS
        )
        for key in keys:
            value = binding.get(key) if isinstance(binding, Mapping) else None
            if not isinstance(value, str) or len(value) != 64:
                raise HandoffError("binding_missing", arch=arch, key=key)
        sources = inputs.sources[arch]
        run_path = Path(sources.run_path)
        try:
            record = json.loads(gzip.decompress(run_path.read_bytes()))
            artifact_sha = (record.get("result") or {}).get("segmentation_artifact", {}).get("sha256")
        except (OSError, ValueError, AttributeError):
            artifact_sha = None
        if not (
            artifact_sha == binding["segmentation_artifact_sha256"]
            or (run_path.is_file() and sha256_file(run_path) == binding["segmentation_artifact_sha256"])
        ):
            raise HandoffError("binding_mismatch", arch=arch, key="segmentation_artifact_sha256")
        for key, path in (
            ("identity_artifact_sha256", sources.identity_path),
            ("source_scan_sha256", sources.upload_path),
        ):
            if not Path(path).is_file() or sha256_file(Path(path)) != binding[key]:
                raise HandoffError("binding_mismatch", arch=arch, key=key)
    return arches


def _read_identity(path: Path, arch: str, source_scan_sha256: str) -> dict[str, Any]:
    try:
        identity = json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, ValueError) as exc:
        raise HandoffError("identity_mismatch", detail="identity unreadable", arch=arch) from exc
    if not isinstance(identity, dict) or identity.get("schema") != IDENTITY_SCHEMA:
        raise HandoffError("identity_mismatch", detail="identity schema", arch=arch)
    if identity.get("resolver_version") != RESOLVER_VERSION:
        raise HandoffError("identity_resolver_changed", arch=arch)
    if identity.get("source_mesh_sha256") != source_scan_sha256:
        raise HandoffError("binding_mismatch", arch=arch, key="identity_source_scan")
    return identity


def _scan_centroid(path: Path) -> tuple[float, float, float]:
    """Vertex mean of the bound upload, as the resolver's identity derivation computes it."""
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    x, y, z = (float(v) for v in mesh.vertices.mean(axis=0))
    return (x, y, z)


def _arch_teeth(
    inputs: HandoffInputs, arch: str, crowns: Mapping[str, CrownSnapshot], sequence: list[str]
) -> tuple[list[str], dict[str, int]]:
    """Validate identity for one arch; return (excluded refs, accepted FDI of planned teeth)."""
    teeth = [
        {
            **t,
            "tooth_instance_id": planning_tooth_ref(t.get("tooth_instance_id"), arch),
        }
        for t in inputs.teeth
        if t.get("arch") == arch
    ]
    refs = [str(t.get("tooth_instance_id")) for t in teeth]
    sequence = [planning_tooth_ref(ref, arch) for ref in sequence]
    if len(set(refs)) != len(refs) or set(refs) != set(crowns):
        raise HandoffError("identity_mismatch", detail="teeth do not match bound crowns", arch=arch)
    if len(set(sequence)) != len(sequence) or set(sequence) != set(refs):
        raise HandoffError("identity_mismatch", detail="sequence", arch=arch)
    indexed = {str(t["tooth_instance_id"]): t.get("sequence_index") for t in teeth}
    if [indexed[ref] for ref in sequence] != list(range(len(sequence))):
        raise HandoffError("identity_mismatch", detail="sequence_index", arch=arch)
    excluded: list[str] = []
    accepted: dict[str, int] = {}
    fixture = inputs.acceptance_kind == REGRESSION_FIXTURE_NOT_ACCEPTED
    automatic_draft = inputs.acceptance_kind == SCREEN2_AUTOMATIC_DRAFT
    for tooth in teeth:
        ref, status, fdi = str(tooth["tooth_instance_id"]), tooth.get("status"), tooth.get("fdi")
        if fixture:
            if status != FIXTURE_STATUS or fdi is not None:
                raise HandoffError("unexpected_tooth_status", tooth_ref=ref, status=status)
        elif status == "excluded_fragment":
            if fdi is not None or not automatic_draft:
                raise HandoffError("identity_mismatch", detail="invalid excluded fragment", tooth_ref=ref)
            excluded.append(ref)
        elif status == MISSING_STATUS:
            if fdi is not None:
                raise HandoffError(
                    "identity_mismatch", detail="missing tooth with FDI", tooth_ref=ref
                )
            excluded.append(ref)
        elif automatic_draft and status in ("requires_review", "not_available", "missing"):
            if status == MISSING_STATUS:
                excluded.append(ref)
        elif status in PLANNED_STATUSES:
            valid = (
                isinstance(fdi, int)
                and not isinstance(fdi, bool)
                and fdi // 10 in QUADRANTS[arch]
                and 1 <= fdi % 10 <= 8
            )
            if not valid:
                raise HandoffError("identity_mismatch", detail="invalid FDI", tooth_ref=ref)
            accepted[ref] = int(fdi)
        else:
            raise HandoffError("unexpected_tooth_status", tooth_ref=ref, status=status)
    if len(set(accepted.values())) != len(accepted):
        raise HandoffError("identity_mismatch", detail="duplicate FDI", arch=arch)
    return sorted(excluded, key=tooth_sort_key), accepted


def _plausibility(
    arch_frames: Mapping[str, ArchFrame],
    tooth_frames: Mapping[str, ToothFrame],
    crowns: Mapping[str, CrownSnapshot],
) -> dict[str, Any]:
    widths: dict[str, float] = {}
    for arch, frame in arch_frames.items():
        vertices = np.vstack([crowns[ref].vertices for ref in frame.sequence])
        widths[arch] = float(np.ptp(vertices @ np.asarray(frame.right)))
    extents = {
        ref: float(np.ptp(crowns[ref].vertices @ frame.matrix(), axis=0).max())
        for ref, frame in tooth_frames.items()
    }
    low_w, high_w = ARCH_WIDTH_BOUNDS_MM
    low_c, high_c = CROWN_EXTENT_BOUNDS_MM
    failures = [f"arch_width:{arch}" for arch, w in widths.items() if not low_w <= w <= high_w]
    failures += [f"crown_extent:{ref}" for ref, e in extents.items() if not low_c <= e <= high_c]
    return {
        "method": PLAUSIBILITY_METHOD,
        "arch_width_mm": widths,
        "arch_width_definition": "extent of planned crown vertices along the arch right axis",
        "crown_extent_mm": {"min": min(extents.values()), "max": max(extents.values())},
        "crown_extent_definition": "largest extent of a crown along its L0 tooth-frame axes",
        "bounds_mm": {
            "arch_width": list(ARCH_WIDTH_BOUNDS_MM),
            "crown_extent": list(CROWN_EXTENT_BOUNDS_MM),
        },
        "bounds_label": "ENGINEERING",
        "bounds_status": "requires_review",
        "passed": not failures,
        "failures": failures,
    }


def _planning_fallback(arch: str, crowns: Mapping[str, CrownSnapshot], sequence: list[str]) -> tuple[ArchFrame, dict[str, ToothFrame]]:
    """Build movable patient-crown planning frames without requiring full-arch reconstruction."""
    planned = [ref for ref in sequence if ref in crowns]
    if not planned:
        planned = sorted(crowns, key=tooth_sort_key)
    if len(planned) < 2:
        raise HandoffError("planning_crowns_insufficient", arch=arch)
    points = np.asarray([area_weighted_centroid(crowns[ref].vertices, crowns[ref].faces) for ref in planned])
    centered = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    right = np.asarray(vectors[:, 2], dtype=np.float64)
    right /= np.maximum(np.linalg.norm(right), 1e-12)
    normal = np.asarray(vectors[:, 0], dtype=np.float64)
    normal /= np.maximum(np.linalg.norm(normal), 1e-12)
    if arch == "upper":
        superior = -normal
        occlusal = normal
    else:
        superior = normal
        occlusal = normal
    anterior = np.cross(normal, right)
    anterior /= np.maximum(np.linalg.norm(anterior), 1e-12)
    if arch == "upper":
        anterior = -anterior
    right = np.cross(anterior, superior)
    right /= np.maximum(np.linalg.norm(right), 1e-12)
    points_2d = np.stack([points @ right, points @ anterior], axis=1)
    curve, parameters = fit_arch_curve(points_2d)
    arch_id = sha256_hex({"method": "planning-fallback/1", "arch": arch, "sequence": planned, "source": [crowns[ref].crown_binding_sha256 for ref in planned]})
    frame = ArchFrame(
        arch_frame_id=arch_id,
        arch=arch,
        occlusal=tuple(float(v) for v in occlusal),
        superior=tuple(float(v) for v in superior),
        anterior=tuple(float(v) for v in anterior),
        right=tuple(float(v) for v in right),
        midline_offset_mm=0.0,
        sequence=tuple(planned),
        curve=curve,
        gates=(),
        evidence={"method": "planning-fallback/1", "teeth": []},
    )
    tooth_frames: dict[str, ToothFrame] = {}
    for index, ref in enumerate(planned):
        pivot = tuple(float(v) for v in area_weighted_centroid(crowns[ref].vertices, crowns[ref].faces))
        tooth_id = sha256_hex({"method": "planning-tooth-fallback/1", "arch_frame_id": arch_id, "tooth_ref": ref, "crown_binding_sha256": crowns[ref].crown_binding_sha256})
        tooth_anterior = -np.asarray(anterior) if arch == "upper" else np.asarray(anterior)
        midline_index = len(planned) // 2
        quadrant = (1 if index < midline_index else 2) if arch == "upper" else (4 if index < midline_index else 3)
        mesial_sign = 1 if quadrant in (1, 3) else -1
        tooth_frames[ref] = ToothFrame(
            frame_id=tooth_id,
            tooth_ref=ref,
            arch_frame_id=arch_id,
            level="L0_ARCH_CURVE",
            origin_mm=pivot,
            axes=(tuple(float(v) for v in right), tuple(float(v) for v in tooth_anterior), tuple(float(v) for v in occlusal)),
            mesial_sign=mesial_sign,
            quadrant=quadrant,
            status="ESTABLISHED",
            gates=(),
            crown_binding_sha256=crowns[ref].crown_binding_sha256,
        )
    return frame, tooth_frames


def build_handoff(
    inputs: HandoffInputs,
    units: UnitsDeclaration,
    *,
    expected_review_sha256: str | None,
    convention: ConventionConfig = DEFAULT_CONVENTION,
) -> HandoffResult:
    """Verify every input and build Stage 0; raises ``HandoffError`` on any refusal."""
    if inputs.acceptance_kind not in ACCEPTANCE_KINDS:
        raise HandoffError("screen2_not_accepted", detail="unknown acceptance kind")
    if inputs.acceptance_kind == SCREEN2_ACCEPTED:
        if not inputs.review_sha256 or not inputs.accepted_at:
            raise HandoffError("screen2_not_accepted")
        if expected_review_sha256 != inputs.review_sha256:
            raise HandoffError("screen2_review_changed")
    elif inputs.acceptance_kind == SCREEN2_AUTOMATIC_DRAFT:
        if not inputs.review_sha256:
            raise HandoffError("screen2_not_ready")
        if expected_review_sha256 != inputs.review_sha256:
            raise HandoffError("screen2_review_changed")
    elif inputs.review_sha256 is not None or inputs.accepted_at is not None:
        raise HandoffError("screen2_not_accepted", detail="regression fixture claims acceptance")
    elif expected_review_sha256 is not None:
        raise HandoffError("screen2_review_changed")
    _check_units(units)
    arches = _check_bindings(inputs)

    crowns: dict[str, CrownSnapshot] = {}
    arch_frames: dict[str, ArchFrame] = {}
    tooth_frames: dict[str, ToothFrame] = {}
    excluded_by_arch: dict[str, list[str]] = {}
    accepted_fdi: dict[str, int] = {}
    tooth_ref_mapping: dict[str, dict[str, str]] = {}
    missing_candidates: dict[str, list[dict[str, Any]]] = {}
    identity_review_warnings: dict[str, list[dict[str, Any]]] = {}
    for arch in arches:
        binding = inputs.bindings[arch]
        sources = inputs.sources[arch]
        try:
            run = read_bound_run(
                Path(sources.run_path),
                arch=arch,
                segmentation_artifact_sha256=sha256_file(Path(sources.run_path)),
                source_scan_sha256=binding["source_scan_sha256"],
            )
        except CrownError as error:
            raise HandoffError(error.code, detail=error.detail, **error.extra) from error
        arch_crowns = run.crowns
        tooth_ref_mapping[arch] = {
            str(item["source_tooth_ref"]): str(item["tooth_ref"])
            for item in run.instances
        }
        identity = _read_identity(Path(sources.identity_path), arch, binding["source_scan_sha256"])
        missing_candidates[arch] = list(identity.get("missing_candidates") or [])
        identity_review_warnings[arch] = [
            dict(candidate)
            for candidate in identity.get("missing_candidates") or []
            if candidate.get("status") in ("uncertain", "duplicate_or_ambiguous")
        ]
        arch_checks = dict(identity.get("arch_checks") or {})
        sequence = [
            planning_tooth_ref(ref, arch) for ref in arch_checks.get("sequence") or []
        ]
        # The resolver artifact retains its source IDs. The pose/frame layer uses
        # Screen 3's canonical IDs, so normalize this derived in-memory view only.
        if "sequence" in arch_checks:
            arch_checks["sequence"] = sequence
        excluded, fdi = _arch_teeth(inputs, arch, arch_crowns, sequence)
        excluded_by_arch[arch] = excluded
        accepted_fdi.update(fdi)
        crowns.update(arch_crowns)

        evidence = arch_frame_evidence(
            observations_from_tooth_instances(run.instances, arch),
            arch,
            scan_centroid=_scan_centroid(Path(sources.upload_path)),
        )
        if inputs.acceptance_kind == SCREEN2_AUTOMATIC_DRAFT:
            planned_crowns = {ref: crown for ref, crown in arch_crowns.items() if ref not in excluded}
            planned_sequence = [ref for ref in sequence if ref not in excluded]
            fallback_frame, fallback_frames = _planning_fallback(arch, planned_crowns, planned_sequence)
            arch_frames[arch] = fallback_frame
            tooth_frames.update(fallback_frames)
        else:
            outcome = evaluate_arch_frame(
                ArchFrameInputs(
                    arch=arch,
                    crowns={ref: (s.vertices, s.faces) for ref, s in arch_crowns.items()},
                    excluded=frozenset(excluded),
                    persisted_arch_checks=arch_checks,
                    evidence=evidence,
                    source_scan_sha256=binding["source_scan_sha256"],
                    segmentation_artifact_sha256=binding["segmentation_artifact_sha256"],
                    identity_artifact_sha256=binding["identity_artifact_sha256"],
                    declared_units=units.declared_units,
                    accepted_fdi=fdi,
                )
            )
            if outcome.frame is None:
                raise HandoffError(
                    outcome.refusal_code or "arch_frame_refused",
                    detail=outcome.detail or "",
                    arch=arch,
                    gates=_gate_documents(outcome.gates),
                )
            arch_frames[arch] = outcome.frame
            frames = evaluate_tooth_frames(
                outcome.frame, {ref: (s.vertices, s.faces) for ref, s in arch_crowns.items()}, fdi
            )
            if frames.status != "ESTABLISHED":
                raise HandoffError(
                    frames.refusal_code or "tooth_frame_refused",
                    arch=arch,
                    tooth_refs=list(frames.refused_tooth_refs),
                )
            tooth_frames.update({frame.tooth_ref: frame for frame in frames.frames})

    if len(arch_frames) == 2 and inputs.acceptance_kind != SCREEN2_AUTOMATIC_DRAFT:
        pair = evaluate_arch_pair(arch_frames["upper"], arch_frames["lower"])
        if pair.status != "ESTABLISHED":
            raise HandoffError(
                pair.refusal_code or "arch_frame_gate_failed", gates=_gate_documents(pair.gates)
            )

    plausibility = _plausibility(arch_frames, tooth_frames, crowns)
    if not plausibility["passed"]:
        raise HandoffError("units_implausible", failures=plausibility["failures"])

    excluded_all = {ref for refs in excluded_by_arch.values() for ref in refs}
    initial: list[PlanTooth] = []
    for ref in sorted(crowns, key=tooth_sort_key):
        snapshot = crowns[ref]
        if ref in excluded_all:
            arch_frame = arch_frames[snapshot.arch]
            pose = ToothPose(
                tooth_ref=ref,
                crown_binding_sha256=snapshot.crown_binding_sha256,
                frame_id=excluded_context_id(
                    arch_frame.arch_frame_id, ref, snapshot.crown_binding_sha256
                ),
                pivot_mm=area_weighted_centroid(snapshot.vertices, snapshot.faces),
                rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
                translation_mm=(0.0, 0.0, 0.0),
            )
            initial.append(PlanTooth(pose, "EXCLUDED", "screen2_missing"))
            continue
        frame = tooth_frames[ref]
        role, role_source = forced_role(frame) or ("PASSIVE", "default")
        initial.append(PlanTooth(ToothPose.identity(frame), role, role_source))

    source = {
        "acceptance_kind": inputs.acceptance_kind,
        "case_id": inputs.case_id,
        "review_sha256": inputs.review_sha256,
        "accepted_at": inputs.accepted_at,
        "bindings": {arch: {k: inputs.bindings[arch][k] for k in BINDING_KEYS} for arch in arches},
        "identity_resolver_version": RESOLVER_VERSION,
        "tooth_ref_mapping": tooth_ref_mapping,
        "declared_units": units.declared_units,
        "units_declared_by": units.units_declared_by,
        "units_declared_at": units.units_declared_at,
        "plausibility": plausibility,
        "clinically_verified": False,
        "clinical_validation": "NOT_ESTABLISHED",
        "planning_ready": inputs.acceptance_kind == SCREEN2_AUTOMATIC_DRAFT,
        "missing_candidates": missing_candidates,
        "identity_review_warnings": identity_review_warnings,
        "confirmed_absent_fdi": {arch: sorted(set(numbers)) for arch, numbers in inputs.absent_fdi.items()},
        "geometry_warning": {
            "full_arch_reconstruction": "review_required",
            "planning_geometry": "segmentation_crown_geometry",
            "manufacturing_export": "unavailable_until_validated",
        },
    }
    crown_records = {
        ref: {
            "tooth_ref": ref,
            "arch": snapshot.arch,
            "crown_binding_sha256": snapshot.crown_binding_sha256,
            "vertex_count": snapshot.vertex_count,
            "face_count": snapshot.face_count,
            "units": snapshot.units,
            "role_at_stage0": "EXCLUDED" if ref in excluded_all else "PLANNED",
            "exclusion_source": "screen2_missing" if ref in excluded_all else None,
            "accepted_fdi": accepted_fdi.get(ref),
            "source": {
                "artifact": "segmentation_run",
                "segmentation_artifact_sha256": inputs.bindings[snapshot.arch][
                    "segmentation_artifact_sha256"
                ],
                "source_scan_sha256": inputs.bindings[snapshot.arch]["source_scan_sha256"],
            },
        }
        for ref, snapshot in sorted(crowns.items(), key=lambda pair: tooth_sort_key(pair[0]))
    }
    return HandoffResult(
        case_id=inputs.case_id,
        source=source,
        crowns=crown_records,
        crown_geometry=crowns,
        arch_frames=arch_frames,
        tooth_frames=dict(sorted(tooth_frames.items(), key=lambda p: tooth_sort_key(p[0]))),
        initial_teeth=tuple(initial),
        convention=convention,
    )


def inputs_from_accepted_state(
    case_id: str, accepted: Mapping[str, Any], sources: Mapping[str, ArchSources]
) -> HandoffInputs:
    """Map ``verify_review.accepted_state`` (read only) to handoff inputs."""
    acceptance = accepted.get("acceptance") or {}
    review_sha = accepted.get("review_sha256")
    if acceptance.get("review_sha256") != review_sha or accepted.get("case_id") != case_id:
        raise HandoffError("screen2_not_accepted", detail="acceptance does not match review")
    if acceptance.get("bindings") != accepted.get("bindings"):
        raise HandoffError("binding_mismatch", detail="acceptance bindings differ")
    teeth = tuple(
        {
            "tooth_instance_id": t.get("tooth_instance_id"),
            "arch": t.get("arch"),
            "status": t.get("status"),
            "fdi": t.get("fdi"),
            "sequence_index": t.get("sequence_index"),
        }
        for t in accepted.get("teeth") or []
    )
    return HandoffInputs(
        case_id=case_id,
        acceptance_kind=SCREEN2_ACCEPTED,
        review_sha256=review_sha,
        accepted_at=acceptance.get("accepted_at"),
        bindings=dict(accepted.get("bindings") or {}),
        teeth=teeth,
        sources=sources,
        absent_fdi=dict(accepted.get("absent_fdi") or {}),
    )


def inputs_from_automatic_review(
    case_id: str, review: Mapping[str, Any], sources: Mapping[str, ArchSources]
) -> HandoffInputs:
    """Map a current but unaccepted Screen 2 review to a non-clinical planning draft."""
    if review.get("case_id") != case_id:
        raise HandoffError("screen2_not_ready", detail="review does not match case")
    if review.get("state") not in ("open", "accepted"):
        raise HandoffError("screen2_not_ready", detail="Screen 2 review is unavailable")
    review_sha = review.get("review_sha256")
    if not isinstance(review_sha, str) or len(review_sha) != 64:
        raise HandoffError("screen2_not_ready", detail="review hash missing")
    teeth = tuple(
        {
            "tooth_instance_id": t.get("tooth_instance_id"),
            "arch": t.get("arch"),
            "status": t.get("status"),
            "fdi": t.get("fdi"),
            "sequence_index": t.get("sequence_index"),
        }
        for t in review.get("teeth") or []
    )
    return HandoffInputs(
        case_id=case_id,
        acceptance_kind=SCREEN2_AUTOMATIC_DRAFT,
        review_sha256=review_sha,
        accepted_at=None,
        bindings=dict(review.get("bindings") or {}),
        teeth=teeth,
        sources=sources,
        absent_fdi=dict(review.get("absent_fdi") or {}),
    )


def case_sources(case_id: str, arches: list[str]) -> dict[str, ArchSources]:
    """Paths of the bound Screen 2 artifacts of a case (read only)."""
    from app.reconstruction_store import reconstruction_root
    from app.store import case_store

    case = case_store.get(case_id)
    if case is None:
        raise HandoffError("case_not_found", 404)
    runs = reconstruction_root().parent / "segmentation_runs" / case_id
    sources: dict[str, ArchSources] = {}
    for arch in arches:
        mesh = next((asset for asset in case.meshes if asset.arch == arch), None)
        if mesh is None:
            raise HandoffError("binding_missing", arch=arch, key="source_scan_sha256")
        sources[arch] = ArchSources(
            run_path=runs / f"{arch}.run.json.gz",
            identity_path=runs / f"{arch}.identity.json.gz",
            upload_path=Path(mesh.file_path),
        )
    return sources


def handoff_for_case(
    case_id: str,
    units: UnitsDeclaration,
    *,
    expected_review_sha256: str | None,
    planning_only: bool = False,
    contexts: Mapping[str, Any] | None = None,
    sources: Callable[[str, list[str]], Mapping[str, ArchSources]] | None = None,
) -> HandoffResult:
    """Handoff from the current accepted state or a persisted automatic-review draft."""
    from app.verify_review import ReviewError, accepted_state, automatic_draft_state

    if planning_only or units.units_declared_by == "system":
        if contexts is None:
            from app.routers.cases import _automatic_draft_review_contexts

            contexts = _automatic_draft_review_contexts(case_id)
        try:
            review = automatic_draft_state(case_id, dict(contexts))
        except ReviewError as error:
            raise HandoffError("screen2_not_ready", detail=error.detail) from error
        review_sha = review.get("review_sha256")
        if expected_review_sha256 is not None and expected_review_sha256 != review_sha:
            raise HandoffError("screen2_review_changed")
        arches = [arch for arch in ARCH_ORDER if arch in (review.get("bindings") or {})]
        resolved = (sources or case_sources)(case_id, arches)
        inputs = inputs_from_automatic_review(case_id, review, resolved)
        return build_handoff(
            inputs,
            units,
            expected_review_sha256=expected_review_sha256 or review_sha,
        )

    if contexts is None:
        from app.routers.cases import _verify_review_contexts

        contexts = _verify_review_contexts(case_id)
    review_contexts = dict(contexts)
    try:
        accepted = accepted_state(case_id, review_contexts)
    except ReviewError as error:
        raise HandoffError(f"screen2_{error.code}", detail=error.detail) from error
    arches = [arch for arch in ARCH_ORDER if arch in (accepted.get("bindings") or {})]
    resolved = (sources or case_sources)(case_id, arches)
    inputs = inputs_from_accepted_state(case_id, accepted, resolved)
    return build_handoff(inputs, units, expected_review_sha256=expected_review_sha256)
