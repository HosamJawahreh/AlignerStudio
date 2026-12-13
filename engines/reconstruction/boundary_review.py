"""Doctor boundary review: the single authoritative acceptance rule for Adjust Boundaries.

Pure functions only. Boundaries stay PRESENTATION_ONLY; acceptance records a doctor
decision about a specific polyline (by fingerprint) and never alters geometry.

Identity is always ``(arch, tooth_instance_id)`` where ``tooth_instance_id`` is the
per-arch segmentation label. Upper and Lower share label values, so the arch is part
of every key and every lookup.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from engines.segmentation.face_masks import BACKGROUND_LABEL

BOUNDARY_REVIEW_VERSION = "screen2_boundary_review_v1"
MIN_BOUNDARY_POINTS = 8
# A cervical loop must span at least half of the crown's median principal extent.
TOOTH_SCALE_RATIO = 0.5


class BoundaryStatus(str, Enum):
    COMPUTED = "COMPUTED"
    VALID = "VALID"
    INVALID = "INVALID"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    DOCTOR_ACCEPTED = "DOCTOR_ACCEPTED"
    DOCTOR_EDITED = "DOCTOR_EDITED"
    STALE = "STALE"


ACCEPTABLE_INDIVIDUALLY = frozenset(
    {BoundaryStatus.VALID, BoundaryStatus.NEEDS_REVIEW, BoundaryStatus.DOCTOR_EDITED}
)

ISSUE_MESSAGES: dict[str, str] = {
    "BOUNDARY_MISSING": "No boundary was computed for this tooth.",
    "NOT_CLOSED": "The boundary is not a closed loop.",
    "TOO_FEW_POINTS": "The boundary has fewer than 8 points.",
    "NON_FINITE": "The boundary contains invalid coordinates.",
    "SELF_INTERSECTING": "The boundary crosses itself.",
    "BOUNDARY_TOO_SMALL": "The boundary is far smaller than the tooth crown; it does not trace the cervical margin.",
    "REFERENCE_UNAVAILABLE": "The tooth crown size could not be measured from the segmentation.",
    "SOURCE_CHANGED": "The scan changed after these boundaries were computed. Recompute boundaries.",
    "ACCEPTED_BOUNDARY_CHANGED": "The boundary changed after it was accepted. Review it again.",
    "EXTRACTOR_FLAGGED": "Automatic extraction flagged this boundary. Inspect it before accepting.",
}


def tooth_key(arch: str, tooth_instance_id: int) -> str:
    return f"{arch}:{int(tooth_instance_id)}"


def tooth_display_label(arch: str, tooth_instance_id: int) -> str:
    """Neutral doctor label. Segmentation instance numbers are not FDI numbers."""
    return f"{'Upper' if arch == 'upper' else 'Lower'} {int(tooth_instance_id)}"


def boundary_fingerprint(points: Sequence[Sequence[float]]) -> str:
    """Fingerprint of the exact polyline the doctor reviewed (rounded to 0.1 µm)."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1)
    if arr.size and not np.all(np.isfinite(arr)):
        return "non-finite"
    return hashlib.sha256(np.round(arr, 4).tobytes()).hexdigest()


def tooth_reference_extents(
    vertices: np.ndarray, vertex_instances: Sequence[int] | np.ndarray
) -> dict[int, float]:
    """Median principal extent (mm) of each labelled crown, measured on source vertices."""
    verts = np.asarray(vertices, dtype=np.float64)
    labels = np.asarray(vertex_instances, dtype=np.int64)
    out: dict[int, float] = {}
    if len(labels) != len(verts):
        return out
    for tid in np.unique(labels):
        if int(tid) == BACKGROUND_LABEL or int(tid) < 0:
            continue
        pts = verts[labels == tid]
        if len(pts) < 4:
            continue
        centered = pts - pts.mean(axis=0)
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt.T
        extents = proj.max(axis=0) - proj.min(axis=0)
        out[int(tid)] = float(np.median(extents))
    return out


def _segments_cross(p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    def orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (
            c[..., 0] - a[..., 0]
        )

    o1 = orient(p, q, r)
    o2 = orient(p, q, s)
    o3 = orient(r, s, p)
    o4 = orient(r, s, q)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def loop_plane_metrics(points: Sequence[Sequence[float]]) -> dict[str, Any]:
    """In-plane extent and self-crossings measured in the loop's own best-fit plane."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3) if len(points) else np.zeros((0, 3))
    finite = bool(np.all(np.isfinite(pts))) if len(pts) else True
    if len(pts) < 3 or not finite:
        return {"point_count": len(pts), "finite": finite, "in_plane_extent_mm": 0.0, "plane_crossings": 0}
    centered = pts - pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    uv = centered @ vt[:2].T
    extent = float((uv.max(axis=0) - uv.min(axis=0)).max())
    n = len(uv)
    a = uv
    b = np.roll(uv, -1, axis=0)
    i_idx, j_idx = np.triu_indices(n, k=2)
    keep = ~((i_idx == 0) & (j_idx == n - 1))
    i_idx, j_idx = i_idx[keep], j_idx[keep]
    crossings = int(_segments_cross(a[i_idx], b[i_idx], a[j_idx], b[j_idx]).sum()) if len(i_idx) else 0
    return {
        "point_count": n,
        "finite": True,
        "in_plane_extent_mm": round(extent, 4),
        "plane_crossings": crossings,
    }


def geometry_issues(
    artifact: Mapping[str, Any], *, reference_extent_mm: float | None
) -> tuple[list[str], dict[str, Any]]:
    """Apply the one acceptance rule to a boundary polyline. Returns (issue codes, metrics)."""
    points = list(artifact.get("boundary_vertices") or [])
    metrics = loop_plane_metrics(points)
    issues: list[str] = []
    if not bool(artifact.get("closed", False)):
        issues.append("NOT_CLOSED")
    if metrics["point_count"] < MIN_BOUNDARY_POINTS:
        issues.append("TOO_FEW_POINTS")
    if not metrics["finite"]:
        issues.append("NON_FINITE")
    if metrics["plane_crossings"] > 0:
        issues.append("SELF_INTERSECTING")
    if reference_extent_mm is None or not np.isfinite(reference_extent_mm) or reference_extent_mm <= 0:
        issues.append("REFERENCE_UNAVAILABLE")
        metrics["required_extent_mm"] = None
    else:
        required = TOOTH_SCALE_RATIO * float(reference_extent_mm)
        metrics["required_extent_mm"] = round(required, 4)
        if metrics["in_plane_extent_mm"] < required:
            issues.append("BOUNDARY_TOO_SMALL")
    metrics["reference_extent_mm"] = (
        None if reference_extent_mm is None else round(float(reference_extent_mm), 4)
    )
    return issues, metrics


def evaluate_tooth(
    *,
    arch: str,
    tooth_instance_id: int,
    artifact: Mapping[str, Any] | None,
    reference_extent_mm: float | None,
    package_source_sha256: str | None,
    current_source_sha256: str | None,
    acceptance: Mapping[str, Any] | None,
    edit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Status of one tooth boundary under the authoritative rule."""
    entry: dict[str, Any] = {
        "key": tooth_key(arch, tooth_instance_id),
        "arch": arch,
        "tooth_instance_id": int(tooth_instance_id),
        "label": tooth_display_label(arch, tooth_instance_id),
        "fingerprint": None,
        "issues": [],
        "metrics": {},
        "accepted": None,
        "edited": False,
        "point_count": 0,
    }
    if artifact is None:
        entry["status"] = BoundaryStatus.INVALID.value
        entry["issues"] = ["BOUNDARY_MISSING"]
        return _with_messages(entry)

    points = list(artifact.get("boundary_vertices") or [])
    fingerprint = boundary_fingerprint(points)
    entry["fingerprint"] = fingerprint
    entry["point_count"] = len(points)
    entry["edited"] = bool(edit and edit.get("fingerprint") == fingerprint)

    if current_source_sha256 and package_source_sha256 and package_source_sha256 != current_source_sha256:
        entry["status"] = BoundaryStatus.STALE.value
        entry["issues"] = ["SOURCE_CHANGED"]
        return _with_messages(entry)

    issues, metrics = geometry_issues(artifact, reference_extent_mm=reference_extent_mm)
    entry["metrics"] = metrics
    if issues:
        entry["status"] = BoundaryStatus.INVALID.value
        entry["issues"] = issues
        return _with_messages(entry)

    if acceptance:
        if acceptance.get("fingerprint") == fingerprint:
            entry["status"] = BoundaryStatus.DOCTOR_ACCEPTED.value
            entry["accepted"] = {
                "accepted_at": acceptance.get("accepted_at"),
                "via": acceptance.get("via"),
                "edited": bool(acceptance.get("edited", False)),
            }
            return _with_messages(entry)
        entry["status"] = BoundaryStatus.STALE.value
        entry["issues"] = ["ACCEPTED_BOUNDARY_CHANGED"]
        return _with_messages(entry)

    if entry["edited"]:
        entry["status"] = BoundaryStatus.DOCTOR_EDITED.value
    elif artifact.get("accepted") is False:
        entry["status"] = BoundaryStatus.NEEDS_REVIEW.value
        entry["issues"] = ["EXTRACTOR_FLAGGED"]
        entry["extractor_reason"] = str(artifact.get("reject_reason") or "")
    else:
        entry["status"] = BoundaryStatus.VALID.value
    return _with_messages(entry)


def _with_messages(entry: dict[str, Any]) -> dict[str, Any]:
    entry["messages"] = [ISSUE_MESSAGES.get(code, code) for code in entry["issues"]]
    return entry


def build_arch_review(
    *,
    arch: str,
    expected_ids: Iterable[int],
    package: Mapping[str, Any] | None,
    review_state: Mapping[str, Any] | None,
    current_source_sha256: str | None,
) -> dict[str, Any]:
    """Per-tooth statuses for one arch. ``expected_ids`` come from the persisted labels."""
    state = review_state or {}
    references = {int(k): float(v) for k, v in (state.get("reference_extents_mm") or {}).items()}
    acceptances = {int(k): v for k, v in (state.get("acceptances") or {}).items()}
    edits = {int(k): v for k, v in (state.get("edits") or {}).items()}
    artifacts: dict[int, Mapping[str, Any]] = {}
    package_sha: str | None = None
    for item in (package or {}).get("artifacts") or []:
        tid = int(item.get("tooth_instance_id", -1))
        if str(item.get("arch") or arch) != arch:
            continue
        artifacts[tid] = item
        package_sha = package_sha or str(item.get("source_scan_sha256") or "") or None
    def _artifact_sha(tid: int) -> str | None:
        if tid not in artifacts:
            return package_sha
        return str(artifacts[tid].get("source_scan_sha256") or "") or None

    teeth = [
        evaluate_tooth(
            arch=arch,
            tooth_instance_id=tid,
            artifact=artifacts.get(tid),
            reference_extent_mm=references.get(tid),
            package_source_sha256=_artifact_sha(tid),
            current_source_sha256=current_source_sha256,
            acceptance=acceptances.get(tid),
            edit=edits.get(tid),
        )
        for tid in sorted({int(t) for t in expected_ids if int(t) != BACKGROUND_LABEL and int(t) >= 0})
    ]
    return {
        "arch": arch,
        "computed": package is not None,
        "teeth": teeth,
        "counts": count_statuses(teeth),
    }


def count_statuses(teeth: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {status.value: 0 for status in BoundaryStatus}
    for tooth in teeth:
        counts[str(tooth["status"])] = counts.get(str(tooth["status"]), 0) + 1
    counts["total"] = len(teeth)
    return counts


def review_gate(arch_reviews: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Next is allowed only when every expected tooth in every arch is DOCTOR_ACCEPTED."""
    teeth = [tooth for review in arch_reviews for tooth in review.get("teeth") or []]
    blocking = [tooth for tooth in teeth if tooth["status"] != BoundaryStatus.DOCTOR_ACCEPTED.value]
    not_computed = [str(review.get("arch")) for review in arch_reviews if not review.get("computed")]
    return {
        "ready": bool(teeth) and not blocking and not not_computed,
        "not_computed_arches": not_computed,
        "blocking": [
            {
                "key": tooth["key"],
                "label": tooth["label"],
                "status": tooth["status"],
                "messages": tooth.get("messages") or [],
            }
            for tooth in blocking
        ],
        "counts": count_statuses(teeth),
    }


def apply_acceptance(
    review_state: Mapping[str, Any],
    arch_review: Mapping[str, Any],
    *,
    scope: str,
    items: Sequence[Mapping[str, Any]] = (),
    via: str = "accept_tooth",
    now: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Record doctor acceptance. Never changes geometry; never accepts INVALID or STALE.

    scope="valid": every VALID boundary (bulk). NEEDS_REVIEW and DOCTOR_EDITED need an
    individual decision. scope="items": the listed teeth, each pinned to the fingerprint
    the doctor reviewed.
    """
    stamp = now or datetime.now(UTC).isoformat()
    state = {**dict(review_state)}
    acceptances = {str(k): dict(v) for k, v in (state.get("acceptances") or {}).items()}
    by_id = {int(t["tooth_instance_id"]): t for t in arch_review.get("teeth") or []}
    accepted: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []

    def _accept(tooth: Mapping[str, Any]) -> None:
        acceptances[str(tooth["tooth_instance_id"])] = {
            "fingerprint": tooth["fingerprint"],
            "accepted_at": stamp,
            "via": via,
            "actor": "doctor",
            "edited": bool(tooth.get("edited")),
            "status_at_acceptance": tooth["status"],
            "provenance": "doctor_acceptance",
        }
        accepted.append({"key": tooth["key"], "label": tooth["label"]})

    if scope == "valid":
        for tooth in by_id.values():
            if tooth["status"] == BoundaryStatus.VALID.value:
                _accept(tooth)
    elif scope == "items":
        for item in items:
            tid = int(item.get("tooth_instance_id", -1))
            tooth = by_id.get(tid)
            if tooth is None:
                refused.append({"key": tooth_key(str(arch_review.get("arch")), tid), "reason": "UNKNOWN_TOOTH", "message": "This tooth is not part of the segmentation."})
                continue
            status = BoundaryStatus(tooth["status"])
            if status == BoundaryStatus.DOCTOR_ACCEPTED:
                continue
            if status not in ACCEPTABLE_INDIVIDUALLY:
                refused.append(
                    {
                        "key": tooth["key"],
                        "label": tooth["label"],
                        "reason": status.value,
                        "issues": list(tooth.get("issues") or []),
                        "message": " ".join(tooth.get("messages") or []) or status.value,
                    }
                )
                continue
            expected = item.get("fingerprint")
            if not expected or expected != tooth["fingerprint"]:
                refused.append(
                    {
                        "key": tooth["key"],
                        "label": tooth["label"],
                        "reason": "FINGERPRINT_MISMATCH",
                        "message": "The boundary changed since it was displayed. Review it again.",
                    }
                )
                continue
            _accept(tooth)
    else:
        raise ValueError(f"Unsupported acceptance scope: {scope}")
    state["acceptances"] = acceptances
    state["version"] = BOUNDARY_REVIEW_VERSION
    return state, accepted, refused


def record_edit(
    review_state: Mapping[str, Any], *, tooth_instance_id: int, fingerprint: str, operation: str, now: str | None = None
) -> dict[str, Any]:
    """A doctor edit supersedes any earlier acceptance of that tooth."""
    stamp = now or datetime.now(UTC).isoformat()
    state = {**dict(review_state)}
    acceptances = {str(k): dict(v) for k, v in (state.get("acceptances") or {}).items()}
    acceptances.pop(str(int(tooth_instance_id)), None)
    edits = {str(k): dict(v) for k, v in (state.get("edits") or {}).items()}
    previous = edits.get(str(int(tooth_instance_id))) or {}
    edits[str(int(tooth_instance_id))] = {
        "fingerprint": fingerprint,
        "count": int(previous.get("count", 0)) + 1,
        "last_operation": operation,
        "last_at": stamp,
    }
    state["acceptances"] = acceptances
    state["edits"] = edits
    state["version"] = BOUNDARY_REVIEW_VERSION
    return state


__all__ = [
    "BOUNDARY_REVIEW_VERSION",
    "BoundaryStatus",
    "MIN_BOUNDARY_POINTS",
    "TOOTH_SCALE_RATIO",
    "apply_acceptance",
    "boundary_fingerprint",
    "build_arch_review",
    "count_statuses",
    "evaluate_tooth",
    "geometry_issues",
    "loop_plane_metrics",
    "record_edit",
    "review_gate",
    "tooth_display_label",
    "tooth_key",
    "tooth_reference_extents",
]
