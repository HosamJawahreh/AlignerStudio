"""Format-2 treatment session (``PoseTreatmentSession``): the sole Screen 3 planning authority.

Authority is the immutable version history of ``ToothPose`` sets bound to frozen Stage-0
frames and content-addressed crown snapshots. Clinical DOFs are always derived from poses;
no Euler angle or display yaw is stored. Persistence is gzip JSON
(``<case>.session2.json.gz``) with exact float repr, written atomically under a file lock.
A legacy pickle (``<case>.session.gz``) is never opened by this module: it is reported,
refused, and archived only on an explicit replace. ``status`` is computed on every read
and never trusted from disk.
"""

from __future__ import annotations

import contextlib
import fcntl
import gzip
import json
import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from domain.case.provenance import DataProvenance
from domain.tooth import (
    AbsentToothConfirmation,
    ToothStatus,
    ToothStatusChange,
    require_accepted_fdi_identity,
)
from domain.tooth_pose import history
from domain.tooth_pose.canonical import sha256_hex, tooth_sort_key
from domain.tooth_pose.conventions import ConventionConfig, ConventionError
from domain.tooth_pose.history import Author, PlanVersion, create_version, next_logs
from domain.tooth_pose.model import (
    ArchFrame,
    DomainModelError,
    ToothFrame,
    check_plan_tooth_frame,
)
from engines.planning.rigid_staging import StagingError, StagingRecord, generate_rigid_staging

from app.screen3_crowns import CrownStore
from app.screen3_handoff import (
    ACCEPTANCE_KINDS,
    REGRESSION_FIXTURE_NOT_ACCEPTED,
    SCREEN2_ACCEPTED,
    HandoffResult,
    excluded_context_id,
)

FORMAT_VERSION = 2
SESSION_SUFFIX = ".session2.json.gz"
LEGACY_SUFFIX = ".session.gz"

ACTIVE = "ACTIVE"
STALE_SOURCE = "STALE_SOURCE"
SUPERSEDED = "SUPERSEDED"

NONE = "NONE"
LOADED = "LOADED"
UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
UNREADABLE = "UNREADABLE"

CurrentSource = Callable[[str], Mapping[str, Any] | None]


class SessionError(Exception):
    def __init__(self, code: str, status: int = 409, detail: str = "", **extra: Any) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.status = status
        self.detail = detail
        self.extra = extra


class VersionConflict(SessionError):
    def __init__(self, head_version_id: str) -> None:
        super().__init__("version_conflict", head_version_id=head_version_id)
        self.head_version_id = head_version_id


def _safe_case(case_id: str) -> str:
    safe = "".join(character for character in case_id if character.isalnum() or character in "-_")
    if not safe:
        raise SessionError("case_id_invalid", 400)
    return safe


def _default_root() -> Path:
    from app.config import TREATMENT_SESSION_DIR

    return Path(TREATMENT_SESSION_DIR)


def session2_path(case_id: str, root: Path | None = None) -> Path:
    return (root or _default_root()) / f"{_safe_case(case_id)}{SESSION_SUFFIX}"


def format2_session_present(case_id: str, root: Path | None = None) -> bool:
    return session2_path(case_id, root).is_file()


def _json_safe(value: Any, code: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SessionError(code)
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise SessionError(code) from exc


def session_id_for(
    case_id: str, source: Mapping[str, Any], arch_frame_ids: Mapping[str, str]
) -> str:
    return sha256_hex(
        {
            "case_id": case_id,
            "review_sha256": source.get("review_sha256"),
            "arch_frame_ids": dict(sorted(arch_frame_ids.items())),
            "created_from": source.get("acceptance_kind"),
        }
    )


@dataclass(frozen=True)
class PoseTreatmentSession:
    case_id: str
    session_id: str
    created_at: str
    source: Mapping[str, Any]
    crowns: Mapping[str, Mapping[str, Any]]
    arch_frames: Mapping[str, ArchFrame]
    tooth_frames: Mapping[str, ToothFrame]
    conventions: Mapping[str, ConventionConfig]
    versions: Mapping[str, PlanVersion]
    head_version_id: str
    undo_log: tuple[str, ...] = ()
    redo_log: tuple[str, ...] = ()
    stagings: Mapping[str, Any] = field(default_factory=dict)
    validations: Mapping[str, Any] = field(default_factory=dict)
    clinical_reviews: tuple[Mapping[str, Any], ...] = ()
    format_version: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.format_version != FORMAT_VERSION:
            raise SessionError("unsupported_format")
        _safe_case(self.case_id)
        if not isinstance(self.created_at, str) or not self.created_at:
            raise SessionError("session_invalid", detail="created_at")
        source = _json_safe(self.source, "session_source_invalid")
        if source.get("acceptance_kind") not in ACCEPTANCE_KINDS:
            raise SessionError("session_source_invalid", detail="acceptance_kind")
        if source.get("clinically_verified") is not False or source.get("case_id") != self.case_id:
            raise SessionError("session_source_invalid")
        if source.get("declared_units") != "mm":
            raise SessionError("session_source_invalid", detail="units")
        object.__setattr__(self, "source", source)

        arch_frames = dict(self.arch_frames)
        if not arch_frames or any(
            not isinstance(frame, ArchFrame) or frame.arch != arch
            for arch, frame in arch_frames.items()
        ):
            raise SessionError("session_invalid", detail="arch_frames")
        object.__setattr__(self, "arch_frames", arch_frames)
        expected_id = session_id_for(
            self.case_id, source, {arch: f.arch_frame_id for arch, f in arch_frames.items()}
        )
        if self.session_id != expected_id:
            raise SessionError("session_invalid", detail="session_id")

        crowns = {
            ref: _json_safe(record, "session_crowns_invalid")
            for ref, record in sorted(self.crowns.items(), key=lambda pair: tooth_sort_key(pair[0]))
        }
        for ref, record in crowns.items():
            if record.get("tooth_ref") != ref or record.get("arch") not in arch_frames:
                raise SessionError("session_crowns_invalid", tooth_ref=ref)
            if record.get("units") != "mm":
                raise SessionError("session_crowns_invalid", tooth_ref=ref, detail="units")
            fdi_number = record.get("accepted_fdi")
            if fdi_number is not None:
                try:
                    require_accepted_fdi_identity(fdi_number, (fdi_number,))
                except ValueError as exc:
                    raise SessionError(
                        "session_crowns_invalid", tooth_ref=ref, detail="accepted_fdi"
                    ) from exc
                quadrant = fdi_number // 10
                if (record["arch"] == "upper" and quadrant not in (1, 2)) or (
                    record["arch"] == "lower" and quadrant not in (3, 4)
                ):
                    raise SessionError(
                        "session_crowns_invalid", tooth_ref=ref, detail="accepted_fdi"
                    )
        accepted_fdi = [
            record["accepted_fdi"]
            for record in crowns.values()
            if record.get("accepted_fdi") is not None
        ]
        if len(accepted_fdi) != len(set(accepted_fdi)):
            raise SessionError("session_crowns_invalid", detail="duplicate_accepted_fdi")
        object.__setattr__(self, "crowns", crowns)

        tooth_frames = dict(sorted(self.tooth_frames.items(), key=lambda p: tooth_sort_key(p[0])))
        planned = {
            ref for ref, record in crowns.items() if record.get("role_at_stage0") == "PLANNED"
        }
        if set(tooth_frames) != planned:
            raise SessionError("session_invalid", detail="tooth_frames")
        for ref, frame in tooth_frames.items():
            arch_frame = arch_frames[crowns[ref]["arch"]]
            if (
                not isinstance(frame, ToothFrame)
                or frame.tooth_ref != ref
                or frame.arch_frame_id != arch_frame.arch_frame_id
                or ref not in arch_frame.sequence
                or frame.crown_binding_sha256 != crowns[ref]["crown_binding_sha256"]
            ):
                raise SessionError("session_invalid", detail="tooth_frame", tooth_ref=ref)
        object.__setattr__(self, "tooth_frames", tooth_frames)

        conventions = dict(self.conventions)
        if not conventions or any(
            not isinstance(c, ConventionConfig) or c.config_id != key
            for key, c in conventions.items()
        ):
            raise SessionError("session_invalid", detail="conventions")
        object.__setattr__(self, "conventions", conventions)

        versions = dict(self.versions)
        roots = [v for v in versions.values() if v.parent_version_id is None]
        if len(roots) != 1 or self.head_version_id not in versions:
            raise SessionError("session_invalid", detail="versions")
        for key, version in versions.items():
            if not isinstance(version, PlanVersion) or version.version_id != key:
                raise SessionError("session_invalid", detail="version_id")
            if version.parent_version_id is not None and version.parent_version_id not in versions:
                raise SessionError("session_invalid", detail="version_parent")
            self._check_teeth(version)
            if version.operation in ("tooth_status_change", "absent_tooth_confirmation"):
                try:
                    history.check_transition(
                        versions[version.parent_version_id or ""], version, versions
                    )
                except DomainModelError as exc:
                    raise SessionError("session_invalid", detail=exc.code) from exc
        object.__setattr__(self, "versions", versions)
        for log in (self.undo_log, self.redo_log):
            if any(item not in versions for item in log):
                raise SessionError("session_invalid", detail="history_log")
        object.__setattr__(self, "undo_log", tuple(self.undo_log))
        object.__setattr__(self, "redo_log", tuple(self.redo_log))
        for version_id in versions:
            self.tooth_statuses(version_id)
            self.absent_teeth(version_id)
        stagings = _json_safe(self.stagings, "session_invalid")
        for key, summary in stagings.items():
            if (
                not isinstance(summary, dict)
                or summary.get("staging_id") != key
                or summary.get("version_id") not in versions
                or summary.get("session_id") != self.session_id
            ):
                raise SessionError("session_invalid", detail="stagings")
        object.__setattr__(self, "stagings", stagings)
        object.__setattr__(self, "validations", _json_safe(self.validations, "session_invalid"))
        reviews: list[dict[str, Any]] = []
        seen_review_ids: set[str] = set()
        for value in self.clinical_reviews:
            review = _json_safe(value, "clinical_review_invalid")
            review_id = review.get("review_id")
            version_id = review.get("version_id")
            state = review.get("state")
            if (
                not isinstance(review_id, str)
                or not review_id
                or review_id in seen_review_ids
                or version_id not in versions
                or state not in {"IN_PROGRESS", "COMPLETED"}
                or not isinstance(review.get("started_at"), str)
                or not isinstance(review.get("reviewed_finding_ids"), list)
            ):
                raise SessionError("clinical_review_invalid")
            if state == "COMPLETED":
                acceptance = review.get("acceptance")
                if (
                    not isinstance(review.get("completed_at"), str)
                    or not isinstance(acceptance, dict)
                    or acceptance.get("accepted_by") != "doctor"
                    or acceptance.get("reviewed_version_id") != version_id
                    or acceptance.get("accepted_at") != review.get("completed_at")
                ):
                    raise SessionError("clinical_review_invalid")
            seen_review_ids.add(review_id)
            reviews.append(review)
        object.__setattr__(self, "clinical_reviews", tuple(reviews))

    def _check_teeth(self, version: PlanVersion) -> None:
        if version.convention_config_id not in self.conventions:
            raise SessionError("session_invalid", detail="version_convention")
        if {tooth.tooth_ref for tooth in version.teeth} != set(self.crowns):
            raise SessionError("session_invalid", detail="version_teeth")
        for tooth in version.teeth:
            record = self.crowns[tooth.tooth_ref]
            if tooth.pose.crown_binding_sha256 != record["crown_binding_sha256"]:
                raise SessionError(
                    "session_invalid", detail="pose_crown", tooth_ref=tooth.tooth_ref
                )
            if record["role_at_stage0"] == "EXCLUDED":
                context = excluded_context_id(
                    self.arch_frames[record["arch"]].arch_frame_id,
                    tooth.tooth_ref,
                    record["crown_binding_sha256"],
                )
                if (
                    tooth.role != "EXCLUDED"
                    or tooth.role_source != "screen2_missing"
                    or tooth.pose.frame_id != context
                ):
                    raise SessionError(
                        "session_invalid", detail="excluded_tooth", tooth_ref=tooth.tooth_ref
                    )
                continue
            try:
                check_plan_tooth_frame(tooth, self.tooth_frames[tooth.tooth_ref])
            except DomainModelError as exc:
                raise SessionError(
                    "session_invalid", detail=exc.code, tooth_ref=tooth.tooth_ref
                ) from exc

    @property
    def acceptance_kind(self) -> str:
        return str(self.source["acceptance_kind"])

    @property
    def head(self) -> PlanVersion:
        return self.versions[self.head_version_id]

    @property
    def teeth_requiring_review(self) -> tuple[str, ...]:
        return tuple(r for r, f in self.tooth_frames.items() if f.status == "REQUIRES_REVIEW")

    @property
    def head_staging(self) -> Mapping[str, Any] | None:
        """The staging summary of the head version, if present (the only freshness test)."""
        for summary in self.stagings.values():
            if summary["version_id"] == self.head_version_id:
                return summary
        return None

    def lineage(self) -> list[PlanVersion]:
        """Versions from the root to the head (the history is one append-only chain)."""
        chain = []
        current: str | None = self.head_version_id
        while current is not None:
            version = self.versions[current]
            chain.append(version)
            current = version.parent_version_id
        return list(reversed(chain))

    def tooth_statuses(self, version_id: str) -> dict[int, dict[str, Any]]:
        """Resolve explicit status edits for one immutable plan revision."""
        if version_id not in self.versions:
            raise SessionError("version_not_found", version_id=version_id)

        def resolve(
            current_id: str, seen: frozenset[str] = frozenset()
        ) -> dict[int, dict[str, Any]]:
            if current_id in seen:
                raise SessionError("session_invalid", detail="version_cycle")
            version = self.versions[current_id]
            if version.parent_version_id is None:
                return {
                    record["accepted_fdi"]: {
                        "fdi_number": record["accepted_fdi"],
                        "status": ToothStatus.EXISTING.value,
                        "provenance": DataProvenance.REAL.value,
                        "author": None,
                        "revision_id": version.version_id,
                        "updated_at": version.created_at,
                        "identity_source": "accepted_verify_teeth",
                        "geometry_present": True,
                    }
                    for record in self.crowns.values()
                    if record.get("accepted_fdi") is not None
                }

            next_seen = seen | {current_id}
            if version.operation in ("undo", "redo", "restore"):
                target_id = version.payload.get("target_version_id")
                if not isinstance(target_id, str) or target_id not in self.versions:
                    raise SessionError("session_invalid", detail="tooth_status_history_target")
                restored = resolve(target_id, next_seen)
                previous = resolve(version.parent_version_id, next_seen)
                for fdi_number, value in restored.items():
                    if previous.get(fdi_number, {}).get("status") != value["status"]:
                        restored[fdi_number] = {
                            **value,
                            "provenance": DataProvenance.CLINICALLY_REVIEWED.value,
                            "author": version.author.to_document(),
                            "revision_id": version.version_id,
                            "updated_at": version.created_at,
                        }
                return restored

            statuses = resolve(version.parent_version_id, next_seen)
            if version.operation == "tooth_status_change":
                try:
                    change = ToothStatusChange.from_document(version.payload)
                    accepted = [record.get("accepted_fdi") for record in self.crowns.values()]
                    require_accepted_fdi_identity(change.fdi_number, accepted)
                except ValueError as exc:
                    raise SessionError("session_invalid", detail="tooth_status_change") from exc
                current = statuses.get(change.fdi_number)
                if current is None or current["status"] != change.from_status.value:
                    raise SessionError("session_invalid", detail="tooth_status_transition")
                statuses[change.fdi_number] = {
                    **current,
                    "status": change.to_status.value,
                    "provenance": change.provenance.value,
                    "author": version.author.to_document(),
                    "revision_id": version.version_id,
                    "updated_at": version.created_at,
                }
            return statuses

        return resolve(version_id)

    def absent_teeth(self, version_id: str) -> list[dict[str, Any]]:
        """Resolve doctor-confirmed absent-tooth records, separate from scan identities."""
        if version_id not in self.versions:
            raise SessionError("version_not_found", version_id=version_id)
        accepted_fdi = {
            record["accepted_fdi"]
            for record in self.crowns.values()
            if record.get("accepted_fdi") is not None
        }

        def resolve(
            current_id: str, seen: frozenset[str] = frozenset()
        ) -> dict[int, dict[str, Any]]:
            if current_id in seen:
                raise SessionError("session_invalid", detail="version_cycle")
            version = self.versions[current_id]
            if version.parent_version_id is None:
                baseline: dict[int, dict[str, Any]] = {}
                for numbers in (self.source.get("confirmed_absent_fdi") or {}).values():
                    for fdi_number in numbers:
                        if fdi_number in accepted_fdi:
                            raise SessionError("session_invalid", detail="absent_tooth_is_scan_identity")
                        baseline[fdi_number] = {
                            "fdi_number": fdi_number,
                            "status": ToothStatus.MISSING.value,
                            "provenance": DataProvenance.CLINICALLY_REVIEWED.value,
                            "doctor_confirmed": True,
                            "author": Author("doctor").to_document(),
                            "revision_id": version.version_id,
                            "updated_at": version.created_at,
                            "identity_source": "doctor_confirmed_absent",
                            "geometry_present": False,
                        }
                return baseline

            next_seen = seen | {current_id}
            if version.operation in ("undo", "redo", "restore"):
                target_id = version.payload.get("target_version_id")
                if not isinstance(target_id, str) or target_id not in self.versions:
                    raise SessionError("session_invalid", detail="absent_tooth_history_target")
                restored = resolve(target_id, next_seen)
                previous = resolve(version.parent_version_id, next_seen)
                for fdi_number, record in restored.items():
                    if previous.get(fdi_number) != record:
                        restored[fdi_number] = {
                            **record,
                            "author": version.author.to_document(),
                            "revision_id": version.version_id,
                            "updated_at": version.created_at,
                        }
                return restored

            records = resolve(version.parent_version_id, next_seen)
            if version.operation != "absent_tooth_confirmation":
                return records
            try:
                confirmation = AbsentToothConfirmation.from_document(version.payload)
            except ValueError as exc:
                raise SessionError("session_invalid", detail="absent_tooth_confirmation") from exc
            if confirmation.fdi_number in accepted_fdi:
                raise SessionError("session_invalid", detail="absent_tooth_is_scan_identity")
            if confirmation.fdi_number in records:
                raise SessionError("session_invalid", detail="absent_tooth_duplicate")
            records[confirmation.fdi_number] = {
                "fdi_number": confirmation.fdi_number,
                "status": ToothStatus.MISSING.value,
                "provenance": confirmation.provenance.value,
                "doctor_confirmed": confirmation.doctor_confirmed,
                "author": version.author.to_document(),
                "revision_id": version.version_id,
                "updated_at": version.created_at,
                "identity_source": "doctor_confirmed_absent",
                "geometry_present": False,
            }
            return records

        resolved = resolve(version_id)
        return [resolved[fdi] for fdi in sorted(resolved)]

    def _replace(self, **changes: Any) -> PoseTreatmentSession:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        values.update(changes)
        return PoseTreatmentSession(**values)

    def with_version(
        self,
        version: PlanVersion,
        *,
        base_version_id: str,
        convention: ConventionConfig | None = None,
    ) -> PoseTreatmentSession:
        """Append ``version`` on top of ``base_version_id`` (optimistic concurrency).

        Every version passes ``history.check_transition`` (no LOCKED/EXCLUDED move; undo,
        redo and restore equal their target). The undo/redo stacks follow from the operation
        (``history.next_logs``); the
        previous head's staging summary is dropped because it is no longer current.
        """
        if version.version_id in self.versions:
            if (
                self.head_version_id == version.version_id
                and version.parent_version_id == base_version_id
            ):
                return self
            raise SessionError("version_exists", version_id=version.version_id)
        if base_version_id != self.head_version_id:
            raise VersionConflict(self.head_version_id)
        if version.parent_version_id != self.head_version_id:
            raise SessionError("version_parent_mismatch", head_version_id=self.head_version_id)
        try:
            if {tooth.tooth_ref for tooth in version.teeth} == set(self.crowns):
                history.check_transition(self.head, version, self.versions)
            undo_log, redo_log = next_logs(
                self.undo_log, self.redo_log, self.head_version_id, version
            )
        except DomainModelError as exc:
            raise SessionError(exc.code, head_version_id=self.head_version_id) from exc
        conventions = dict(self.conventions)
        if convention is not None:
            conventions[convention.config_id] = convention
        return self._replace(
            conventions=conventions,
            versions={**self.versions, version.version_id: version},
            head_version_id=version.version_id,
            undo_log=undo_log,
            redo_log=redo_log,
            stagings={},
        )

    def with_staging(self, staging: StagingRecord) -> PoseTreatmentSession:
        if staging.version_id != self.head_version_id or staging.session_id != self.session_id:
            raise SessionError("staging_not_current")
        return self._replace(stagings={staging.staging_id: staging.summary()})

    def to_document(self) -> dict[str, Any]:
        order = sorted(self.versions.values(), key=lambda v: (v.created_at, v.version_id))
        return {
            "format_version": self.format_version,
            "case_id": self.case_id,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "source": self.source,
            "crowns": dict(self.crowns),
            "arch_frames": {arch: f.to_document() for arch, f in sorted(self.arch_frames.items())},
            "tooth_frames": {ref: f.to_document() for ref, f in self.tooth_frames.items()},
            "conventions": {k: c.to_document() for k, c in sorted(self.conventions.items())},
            "versions": {v.version_id: v.to_document() for v in order},
            "head_version_id": self.head_version_id,
            "undo_log": list(self.undo_log),
            "redo_log": list(self.redo_log),
            "stagings": dict(self.stagings),
            "validations": dict(self.validations),
            "clinical_reviews": list(self.clinical_reviews),
        }

    @classmethod
    def from_document(cls, document: Any) -> PoseTreatmentSession:
        if not isinstance(document, dict) or document.get("format_version") != FORMAT_VERSION:
            raise SessionError("unsupported_format")
        expected_keys = {item.name for item in fields(cls)}
        if set(document) not in (expected_keys, expected_keys - {"clinical_reviews"}):
            raise SessionError("session_invalid", detail="document_keys")
        try:
            return cls(
                case_id=document["case_id"],
                session_id=document["session_id"],
                created_at=document["created_at"],
                source=document["source"],
                crowns=document["crowns"],
                arch_frames={
                    a: ArchFrame.from_document(d) for a, d in document["arch_frames"].items()
                },
                tooth_frames={
                    r: ToothFrame.from_document(d) for r, d in document["tooth_frames"].items()
                },
                conventions={
                    k: ConventionConfig.from_document(d) for k, d in document["conventions"].items()
                },
                versions={k: PlanVersion.from_document(d) for k, d in document["versions"].items()},
                head_version_id=document["head_version_id"],
                undo_log=tuple(document["undo_log"]),
                redo_log=tuple(document["redo_log"]),
                stagings=document["stagings"],
                validations=document["validations"],
                clinical_reviews=tuple(document.get("clinical_reviews") or ()),
            )
        except (
            DomainModelError,
            ConventionError,
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
        ) as exc:
            raise SessionError("session_invalid", detail=type(exc).__name__) from exc


def session_from_handoff(handoff: HandoffResult, *, created_at: str) -> PoseTreatmentSession:
    """Deterministic session for a handoff: same accepted state -> same ``session_id``."""
    convention = handoff.convention
    arch_frame_ids = {arch: f.arch_frame_id for arch, f in handoff.arch_frames.items()}
    version = create_version(
        handoff.initial_teeth,
        convention_config_id=convention.config_id,
        payload={
            "review_sha256": handoff.source.get("review_sha256"),
            "acceptance_kind": handoff.acceptance_kind,
            "arch_frame_ids": dict(sorted(arch_frame_ids.items())),
        },
        created_at=created_at,
    )
    session = PoseTreatmentSession(
        case_id=handoff.case_id,
        session_id=session_id_for(handoff.case_id, handoff.source, arch_frame_ids),
        created_at=created_at,
        source=handoff.source,
        crowns=handoff.crowns,
        arch_frames=handoff.arch_frames,
        tooth_frames=handoff.tooth_frames,
        conventions={convention.config_id: convention},
        versions={version.version_id: version},
        head_version_id=version.version_id,
    )
    vertices = {ref: snapshot.vertices for ref, snapshot in handoff.crown_geometry.items()}
    return session.with_staging(stage_version(session, version, lambda: vertices))


def stage_version(
    session: PoseTreatmentSession,
    version: PlanVersion,
    crown_vertices: Callable[[], Mapping[str, Any]] | None = None,
    *,
    stage_cap: int | None = None,
) -> StagingRecord:
    """Rigid staging of one version; crowns are loaded only when a vertex limit is set."""
    config = session.conventions[version.convention_config_id]
    crowns = None
    if config.stage_limit_vertex_mm is not None and crown_vertices is not None:
        crowns = crown_vertices()
    try:
        return generate_rigid_staging(
            version,
            session.tooth_frames,
            crowns,
            config,
            session_id=session.session_id,
            stage_cap=stage_cap,
        )
    except StagingError as exc:
        raise SessionError(exc.code, **exc.extra) from exc


def encode_session(session: PoseTreatmentSession) -> bytes:
    """Deterministic bytes: sorted keys, exact float repr, gzip without a timestamp."""
    text = json.dumps(session.to_document(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)


def decode_session(data: bytes) -> PoseTreatmentSession:
    try:
        document = json.loads(gzip.decompress(data))
    except (OSError, EOFError, ValueError) as exc:
        raise SessionError("session_unreadable") from exc
    return PoseTreatmentSession.from_document(document)


@dataclass(frozen=True)
class SessionRead:
    state: str
    session: PoseTreatmentSession | None
    status: str | None
    reasons: tuple[str, ...]
    legacy_session_present: bool


@dataclass(frozen=True)
class CommitResult:
    """One committed version and its synchronously regenerated staging."""

    session: PoseTreatmentSession
    version: PlanVersion
    staging: StagingRecord
    idempotent: bool = False


Builder = Callable[[PoseTreatmentSession, PlanVersion], PlanVersion]


def screen2_currency(case_id: str) -> Mapping[str, Any] | None:
    """Current Screen 2 review hash and bindings, including persisted automatic drafts."""
    from app.routers.cases import _verify_review_contexts
    from app.verify_review import get_review

    review = get_review(case_id, _verify_review_contexts(case_id))
    if review.get("state") not in ("open", "accepted"):
        return None
    return {"review_sha256": review["review_sha256"], "bindings": review["bindings"]}


class PoseSessionStore:
    """Format-2 sessions on disk; reads always come from the file, so restarts lose nothing."""

    def __init__(self, root: Path | None = None, *, stage_cap: int | None = None) -> None:
        self._root = Path(root) if root is not None else None
        self.stage_cap = stage_cap

    @property
    def root(self) -> Path:
        return self._root if self._root is not None else _default_root()

    @property
    def crowns(self) -> CrownStore:
        return CrownStore(self.root / "crowns")

    def path(self, case_id: str) -> Path:
        return session2_path(case_id, self.root)

    def legacy_path(self, case_id: str) -> Path:
        return self.root / f"{_safe_case(case_id)}{LEGACY_SUFFIX}"

    def legacy_session_present(self, case_id: str) -> bool:
        return self.legacy_path(case_id).is_file()

    def _is_production_root(self) -> bool:
        return self.root.resolve() == _default_root().resolve()

    @contextlib.contextmanager
    def _locked(self, case_id: str) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / f"{_safe_case(case_id)}.session2.lock"
        with lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @staticmethod
    def _stamp() -> str:
        return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    def _write(self, session: PoseTreatmentSession) -> None:
        path = self.path(session.case_id)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(encode_session(session))
        temporary.replace(path)

    def status(
        self, session: PoseTreatmentSession, current_source: CurrentSource | None
    ) -> tuple[str, tuple[str, ...]]:
        reasons: list[str] = []
        crowns = self.crowns
        for ref, record in session.crowns.items():
            if not crowns.verify(record["crown_binding_sha256"], ref):
                reasons.append(f"crown_snapshot_invalid:{ref}")
        if session.acceptance_kind == SCREEN2_ACCEPTED:
            try:
                current = (current_source or screen2_currency)(session.case_id)
            except Exception:  # noqa: BLE001 - any failure means the source is not current
                current = None
            if current is None:
                reasons.append("screen2_not_accepted")
            else:
                if current.get("review_sha256") != session.source.get("review_sha256"):
                    reasons.append("screen2_review_changed")
                if current.get("bindings") != session.source.get("bindings"):
                    reasons.append("screen2_bindings_changed")
        return (STALE_SOURCE if reasons else ACTIVE), tuple(reasons)

    def _read_file(
        self, case_id: str, path: Path, current_source: CurrentSource | None, archived: bool
    ) -> SessionRead:
        legacy = self.legacy_session_present(case_id)
        if not path.is_file():
            return SessionRead(NONE, None, None, (), legacy)
        try:
            session = decode_session(path.read_bytes())
        except SessionError as error:
            state = UNSUPPORTED_FORMAT if error.code == "unsupported_format" else UNREADABLE
            return SessionRead(state, None, state, (error.code,), legacy)
        if session.case_id != case_id:
            return SessionRead(UNREADABLE, None, UNREADABLE, ("case_mismatch",), legacy)
        if archived:
            return SessionRead(LOADED, session, SUPERSEDED, ("archived",), legacy)
        status, reasons = self.status(session, current_source)
        return SessionRead(LOADED, session, status, reasons, legacy)

    def read(self, case_id: str, *, current_source: CurrentSource | None = None) -> SessionRead:
        """Never raises for file content and never opens a legacy session file."""
        return self._read_file(case_id, self.path(case_id), current_source, archived=False)

    def read_archive(self, case_id: str, path: Path) -> SessionRead:
        return self._read_file(case_id, path, None, archived=True)

    def archives(self, case_id: str) -> list[Path]:
        return sorted(self.root.glob(f"{_safe_case(case_id)}.session2.superseded.*.json.gz"))

    def create(
        self,
        handoff: HandoffResult,
        *,
        created_at: str,
        replace_existing: bool = False,
    ) -> PoseTreatmentSession:
        """Persist the session for a handoff, or reopen the identical existing one."""
        if (
            handoff.acceptance_kind == REGRESSION_FIXTURE_NOT_ACCEPTED
            and self._is_production_root()
        ):
            raise SessionError("regression_fixture_not_persistable")
        case_id = handoff.case_id
        new = session_from_handoff(handoff, created_at=created_at)
        with self._locked(case_id):
            legacy = self.legacy_path(case_id)
            if legacy.is_file() and not replace_existing:
                raise SessionError("legacy_session_present")
            path = self.path(case_id)
            existing = self._read_file(case_id, path, None, archived=True)
            if existing.state == LOADED and existing.session is not None and not replace_existing:
                if existing.session.session_id == new.session_id:
                    self.crowns.put_all(handoff.crown_geometry)
                    return existing.session
                raise SessionError("session_exists", session_id=existing.session.session_id)
            if existing.state in (UNSUPPORTED_FORMAT, UNREADABLE) and not replace_existing:
                raise SessionError("session_unreadable", state=existing.state)
            stamp = self._stamp()
            if legacy.is_file():
                legacy.rename(self.root / f"{_safe_case(case_id)}.session.legacy.{stamp}.gz")
            if existing.state != NONE:
                path.rename(
                    self.root / f"{_safe_case(case_id)}.session2.superseded.{stamp}.json.gz"
                )
            self.crowns.put_all(handoff.crown_geometry)
            self._write(new)
        return new

    def _crown_vertices(self, session: PoseTreatmentSession) -> Callable[[], dict[str, Any]]:
        def load() -> dict[str, Any]:
            return {
                ref: self.crowns.load(record["crown_binding_sha256"]).vertices
                for ref, record in session.crowns.items()
            }

        return load

    def _loaded(self, case_id: str, current_source: CurrentSource | None) -> SessionRead:
        read = self.read(case_id, current_source=current_source)
        if read.state == NONE:
            raise SessionError("session_not_found", 404)
        if read.session is None:
            raise SessionError(read.state.lower())
        return read

    def commit(
        self,
        case_id: str,
        build: Builder,
        *,
        base_version_id: str,
        operation: str | None = None,
        convention: ConventionConfig | None = None,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        """Build one version from ``base_version_id``, append it and regenerate staging.

        Optimistic concurrency: the base must be the head. A re-send whose result is
        already the head (same request from the same base) returns it unchanged. Staging
        runs synchronously; validation never runs here.
        """
        with self._locked(case_id):
            read = self._loaded(case_id, current_source)
            session = read.session
            assert session is not None
            if read.status != ACTIVE:
                raise SessionError("screen2_acceptance_changed", reasons=list(read.reasons))
            base = session.versions.get(base_version_id)
            if base is None:
                raise VersionConflict(session.head_version_id)
            if base_version_id != session.head_version_id:
                head = session.head
                if head.parent_version_id == base_version_id:
                    if operation in history.HISTORY_OPERATIONS:
                        same = head.operation == operation
                    else:
                        try:
                            same = build(session, base).version_id == head.version_id
                        except (DomainModelError, SessionError):
                            same = False
                    if same:
                        staging = stage_version(
                            session, head, self._crown_vertices(session), stage_cap=self.stage_cap
                        )
                        return CommitResult(session, head, staging, idempotent=True)
                raise VersionConflict(session.head_version_id)
            try:
                version = build(session, base)
            except DomainModelError as exc:
                raise SessionError(exc.code) from exc
            updated = session.with_version(
                version, base_version_id=base_version_id, convention=convention
            )
            if updated is session:
                staging = stage_version(
                    session, version, self._crown_vertices(session), stage_cap=self.stage_cap
                )
                return CommitResult(session, version, staging, idempotent=True)
            staging = stage_version(
                updated, version, self._crown_vertices(updated), stage_cap=self.stage_cap
            )
            updated = updated.with_staging(staging)
            self._write(updated)
            return CommitResult(updated, version, staging)

    def change_tooth_status(
        self,
        case_id: str,
        *,
        base_version_id: str,
        fdi_number: int,
        status: ToothStatus,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        """Append a doctor-authored status change without changing any pose or crown."""
        try:
            target_status = ToothStatus(status)
        except ValueError as exc:
            raise SessionError("tooth_status_invalid", 400) from exc

        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            accepted = [record.get("accepted_fdi") for record in session.crowns.values()]
            try:
                require_accepted_fdi_identity(fdi_number, accepted)
            except ValueError as exc:
                raise SessionError(str(exc), 422) from exc
            if target_status is ToothStatus.MISSING:
                raise SessionError("missing_requires_absent_confirmation", 422)
            current = session.tooth_statuses(base.version_id).get(fdi_number)
            if current is None:
                raise SessionError("fdi_identity_not_accepted", 422)
            try:
                change = ToothStatusChange(
                    fdi_number=fdi_number,
                    from_status=ToothStatus(current["status"]),
                    to_status=target_status,
                    provenance=DataProvenance.CLINICALLY_REVIEWED,
                )
            except ValueError as exc:
                raise SessionError(str(exc), 422) from exc
            return PlanVersion(
                parent_version_id=base.version_id,
                created_at=created_at,
                author=author,
                operation="tooth_status_change",
                payload=change.to_document(),
                teeth=base.teeth,
                convention_config_id=base.convention_config_id,
                description=f"Set FDI {fdi_number} status to {target_status.value}",
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="tooth_status_change",
            current_source=current_source,
        )

    def confirm_absent_tooth(
        self,
        case_id: str,
        *,
        base_version_id: str,
        fdi_number: int,
        doctor_confirmed: bool,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        """Append a distinct doctor-confirmed absent-tooth record; never adds scan geometry."""

        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            accepted = [record.get("accepted_fdi") for record in session.crowns.values()]
            if fdi_number in accepted:
                raise SessionError("absent_fdi_is_scan_identity", 409)
            if fdi_number in {item["fdi_number"] for item in session.absent_teeth(base.version_id)}:
                raise SessionError("absent_fdi_already_confirmed", 409)
            try:
                confirmation = AbsentToothConfirmation(
                    fdi_number=fdi_number,
                    provenance=DataProvenance.CLINICALLY_REVIEWED,
                    doctor_confirmed=doctor_confirmed,
                )
            except ValueError as exc:
                raise SessionError(str(exc), 422) from exc
            return PlanVersion(
                parent_version_id=base.version_id,
                created_at=created_at,
                author=author,
                operation="absent_tooth_confirmation",
                payload=confirmation.to_document(),
                teeth=base.teeth,
                convention_config_id=base.convention_config_id,
                description=f"Confirm FDI {fdi_number} as absent",
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="absent_tooth_confirmation",
            current_source=current_source,
        )

    def append_version(
        self,
        case_id: str,
        version: PlanVersion,
        *,
        base_version_id: str,
        convention: ConventionConfig | None = None,
        current_source: CurrentSource | None = None,
    ) -> PoseTreatmentSession:
        """Append one prepared immutable version if ``base_version_id`` is still the head."""
        return self.commit(
            case_id,
            lambda _session, _base: version,
            base_version_id=base_version_id,
            convention=convention,
            current_source=current_source,
        ).session

    def clinical_review_action(
        self,
        case_id: str,
        *,
        action: str,
        expected_version_id: str,
        now: str,
        finding_ids: tuple[str, ...] = (),
        available_finding_ids: tuple[str, ...] = (),
        current_source: CurrentSource | None = None,
    ) -> PoseTreatmentSession:
        """Persist doctor review events against the exact current plan revision."""
        if action not in {"start", "findings_reviewed", "complete"}:
            raise SessionError("review_action_invalid", 400)
        with self._locked(case_id):
            read = self._loaded(case_id, current_source)
            session = read.session
            assert session is not None
            if read.status != ACTIVE:
                raise SessionError("review_blocked", reasons=list(read.reasons))
            if expected_version_id != session.head_version_id:
                raise VersionConflict(session.head_version_id)
            reviews = list(session.clinical_reviews)
            current_reviews = [r for r in reviews if r["version_id"] == session.head_version_id]
            if any(r["state"] == "COMPLETED" for r in current_reviews):
                if action == "start":
                    return session
                raise SessionError("review_already_completed")
            active = next(
                (r for r in reversed(current_reviews) if r["state"] == "IN_PROGRESS"), None
            )
            if action == "start":
                if active is not None:
                    return session
                review_id = sha256_hex(
                    {
                        "case_id": case_id,
                        "version_id": session.head_version_id,
                        "started_at": now,
                        "review_index": len(reviews),
                    }
                )
                reviews.append(
                    {
                        "review_id": review_id,
                        "version_id": session.head_version_id,
                        "state": "IN_PROGRESS",
                        "started_at": now,
                        "reviewed_at": None,
                        "reviewed_finding_ids": [],
                        "completed_at": None,
                        "acceptance": None,
                    }
                )
            else:
                if active is None:
                    raise SessionError("review_not_in_progress")
                allowed = set(available_finding_ids)
                submitted = set(finding_ids)
                if len(submitted) != len(finding_ids) or not submitted <= allowed:
                    raise SessionError("review_findings_changed")
                index = reviews.index(active)
                if action == "findings_reviewed":
                    reviews[index] = {
                        **active,
                        "reviewed_at": now,
                        "reviewed_finding_ids": sorted(submitted),
                    }
                else:
                    reviewed = set(active.get("reviewed_finding_ids") or [])
                    if active.get("reviewed_at") is None or reviewed != allowed:
                        raise SessionError(
                            "review_findings_incomplete",
                            missing_finding_ids=sorted(allowed - reviewed),
                        )
                    reviews[index] = {
                        **active,
                        "state": "COMPLETED",
                        "completed_at": now,
                        "acceptance": {
                            "accepted_by": "doctor",
                            "accepted_at": now,
                            "reviewed_version_id": session.head_version_id,
                            "statement": (
                                "Doctor reviewed the automated findings for this revision."
                            ),
                        },
                    }
            updated = session._replace(clinical_reviews=tuple(reviews))
            self._write(updated)
            return updated

    def numeric_edit(
        self,
        case_id: str,
        *,
        base_version_id: str,
        tooth_ref: str,
        dofs: Any,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            config = session.conventions[base.convention_config_id]
            return history.numeric_edit(
                base,
                session.tooth_frames,
                config,
                tooth_ref=tooth_ref,
                dofs=dofs,
                author=author,
                created_at=created_at,
            )

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def increment_edit(
        self,
        case_id: str,
        *,
        base_version_id: str,
        tooth_ref: str,
        rotation_wxyz: Any,
        translation_mm: Any,
        source: str,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.increment_edit(
                base,
                session.tooth_frames,
                tooth_ref=tooth_ref,
                rotation_wxyz=rotation_wxyz,
                translation_mm=translation_mm,
                source=source,
                author=author,
                created_at=created_at,
            )

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def batch_edit(
        self,
        case_id: str,
        *,
        base_version_id: str,
        items: Any,
        author: Author,
        created_at: str,
        description: str = "Batch edit",
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            config = session.conventions[base.convention_config_id]
            return history.batch_edit(
                base,
                session.tooth_frames,
                config,
                items=items,
                author=author,
                created_at=created_at,
                description=description,
            )

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def reset(
        self,
        case_id: str,
        *,
        base_version_id: str,
        tooth_refs: Any,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.reset_edit(
                base,
                session.tooth_frames,
                tooth_refs=tooth_refs,
                author=author,
                created_at=created_at,
            )

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def role_change(
        self,
        case_id: str,
        *,
        base_version_id: str,
        tooth_ref: str,
        role: str,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.role_edit(
                base,
                session.tooth_frames,
                tooth_ref=tooth_ref,
                role=role,
                author=author,
                created_at=created_at,
            )

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def timing_windows_edit(
        self,
        case_id: str,
        *,
        base_version_id: str,
        windows: Any,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.timing_windows_edit(
                base,
                windows,
                author=author,
                created_at=created_at,
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="timing_window_change",
            current_source=current_source,
        )

    def update_staging_limits(
        self,
        case_id: str,
        *,
        base_version_id: str,
        translation_mm: float,
        rotation_deg: float,
        vertex_mm: float | None,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        """Append a revision-bound engineering staging configuration and restage it."""
        read = self._loaded(case_id, current_source)
        session = read.session
        assert session is not None
        base = session.versions.get(base_version_id)
        if base is None or base_version_id != session.head_version_id:
            raise VersionConflict(session.head_version_id)
        previous = session.conventions[base.convention_config_id]
        if (
            previous.stage_limit_translation_mm == translation_mm
            and previous.stage_limit_rotation_deg == rotation_deg
            and previous.stage_limit_vertex_mm == vertex_mm
        ):
            raise SessionError("edit_no_change", 409)
        config = replace(
            previous,
            config_id="",
            stage_limit_translation_mm=translation_mm,
            stage_limit_rotation_deg=rotation_deg,
            stage_limit_vertex_mm=vertex_mm,
            source="doctor_configured_engineering_limits",
        )

        def build(_session: PoseTreatmentSession, current_base: PlanVersion) -> PlanVersion:
            if current_base.version_id != base.version_id:
                raise VersionConflict(current_base.version_id)
            return PlanVersion(
                parent_version_id=current_base.version_id,
                created_at=created_at,
                author=author,
                operation="convention_change",
                payload={"config_id": config.config_id},
                teeth=current_base.teeth,
                convention_config_id=config.config_id,
                description="Update engineering staging limits",
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="convention_change",
            convention=config,
            current_source=current_source,
        )

    def restore(
        self,
        case_id: str,
        *,
        base_version_id: str,
        target_version_id: str,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            target = session.versions.get(target_version_id)
            if target is None:
                raise SessionError("version_not_found", 404, version_id=target_version_id)
            return history.restore_version(base, target, author=author, created_at=created_at)

        return self.commit(
            case_id, build, base_version_id=base_version_id, current_source=current_source
        )

    def undo(
        self,
        case_id: str,
        *,
        base_version_id: str,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.undo_version(
                base, session.undo_log, session.versions, author=author, created_at=created_at
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="undo",
            current_source=current_source,
        )

    def redo(
        self,
        case_id: str,
        *,
        base_version_id: str,
        author: Author,
        created_at: str,
        current_source: CurrentSource | None = None,
    ) -> CommitResult:
        def build(session: PoseTreatmentSession, base: PlanVersion) -> PlanVersion:
            return history.redo_version(
                base, session.redo_log, session.versions, author=author, created_at=created_at
            )

        return self.commit(
            case_id,
            build,
            base_version_id=base_version_id,
            operation="redo",
            current_source=current_source,
        )

    def history(
        self, case_id: str, *, current_source: CurrentSource | None = None
    ) -> list[dict[str, Any]]:
        """Audit trail, root to head (``GET /history`` shape)."""
        session = self._loaded(case_id, current_source).session
        assert session is not None
        return [
            {
                "version_id": version.version_id,
                "parent_version_id": version.parent_version_id,
                "created_at": version.created_at,
                "author": version.author.to_document(),
                "operation": version.operation,
                "description": version.description,
                "pose_set_hash": version.pose_set_hash,
                "convention_config_id": version.convention_config_id,
                "is_head": version.version_id == session.head_version_id,
            }
            for version in session.lineage()
        ]

    def version(
        self, case_id: str, version_id: str, *, current_source: CurrentSource | None = None
    ) -> PlanVersion:
        session = self._loaded(case_id, current_source).session
        assert session is not None
        found = session.versions.get(version_id)
        if found is None:
            raise SessionError("version_not_found", 404, version_id=version_id)
        return found

    def compare(
        self,
        case_id: str,
        version_a: str,
        version_b: str,
        *,
        current_source: CurrentSource | None = None,
    ) -> dict[str, Any]:
        session = self._loaded(case_id, current_source).session
        assert session is not None
        a = self.version(case_id, version_a, current_source=current_source)
        b = self.version(case_id, version_b, current_source=current_source)
        config = session.conventions[b.convention_config_id]
        return history.compare_versions(a, b, session.tooth_frames, config)

    def staging(
        self,
        case_id: str,
        version_id: str | None = None,
        *,
        current_source: CurrentSource | None = None,
    ) -> StagingRecord:
        """Full staging of a version (head by default), regenerated deterministically."""
        session = self._loaded(case_id, current_source).session
        assert session is not None
        version = session.versions.get(version_id or session.head_version_id)
        if version is None:
            raise SessionError("version_not_found", 404, version_id=version_id)
        return stage_version(
            session, version, self._crown_vertices(session), stage_cap=self.stage_cap
        )
