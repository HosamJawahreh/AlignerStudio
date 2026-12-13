"""Tooth intelligence on a reviewed segmentation.

Crown measurements run only on a face partition with finite vertices.
Point-only instances stay NOT_AVAILABLE. Model output is not rewritten.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np

CONTRACT_VERSION = "v1-tooth-intelligence-1"
AXIS_ALGORITHM = "crown_vertex_pca"
AXIS_ALGORITHM_VERSION = "1"
_LANDMARKS = (
    "cusp_tips",
    "incisal_edges",
    "gingival_landmarks",
    "roots",
    "cej",
    "clinical_centers",
    "anatomical_planes",
)
_ACTOR_ROLES = frozenset({"doctor", "technician", "reviewer"})


class ToothIntelligenceError(ValueError):
    """An anatomy value is missing, stale, or not a valid doctor adjustment."""


def _unavailable(reason: str, *, kind: str = "NOT_AVAILABLE") -> dict[str, Any]:
    return {
        "kind": kind,
        "state": "NOT_AVAILABLE",
        "truth_state": "NOT_AVAILABLE",
        "value": None,
        "reason": reason,
        "clinical": False,
        "clinically_verified": False,
        "final": False,
    }


def _actor(value: Any) -> str:
    role = str(value or "doctor").strip().lower()
    if role not in _ACTOR_ROLES:
        raise ToothIntelligenceError("Actor role must be doctor, technician, or reviewer.")
    return role


def _unit(direction: Any) -> list[float]:
    if not isinstance(direction, list | tuple) or len(direction) != 3:
        raise ToothIntelligenceError("An axis direction must be three numbers.")
    try:
        vector = np.asarray(direction, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ToothIntelligenceError("An axis direction must be finite.") from exc
    if vector.shape != (3,) or not bool(np.isfinite(vector).all()):
        raise ToothIntelligenceError("An axis direction must be finite.")
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        raise ToothIntelligenceError("An axis direction has zero length.")
    if abs(length - 1.0) > 1e-6:
        raise ToothIntelligenceError("An axis direction must already be unit length.")
    return [float(item) for item in vector]


def _geometry_ref(instance: dict[str, Any]) -> dict[str, Any]:
    geometry = instance.get("geometry_ref")
    return geometry if isinstance(geometry, dict) else {}


def _membership(instance: dict[str, Any]) -> tuple[list[int], list[int], str]:
    geometry = _geometry_ref(instance)
    role = str(geometry.get("role") or "")
    if role == "PRESENTATION_ONLY" or instance.get("truth_state") == "PRESENTATION_ONLY":
        return [], [], "PRESENTATION_ONLY"
    faces = [int(index) for index in (geometry.get("face_indices") or [])]
    points = [int(index) for index in (geometry.get("point_indices") or [])]
    if faces:
        return faces, points, "FACE_INDEX_PARTITION"
    if points:
        return faces, points, "POINT_PARTITION"
    return [], [], "NOT_AVAILABLE"


def _provisional(review_state: str) -> dict[str, Any]:
    return {
        "review_state": review_state or "MODEL_PREDICTION",
        "final": False,
        "clinically_verified": False,
        "requires_review": review_state != "DOCTOR_ACCEPTED",
    }


def _crown_descriptors(
    vertices: np.ndarray,
    face_indices: list[int],
    mesh_faces: np.ndarray | None,
) -> dict[str, Any] | None:
    if mesh_faces is None or len(face_indices) == 0:
        return None
    chosen = [index for index in face_indices if 0 <= index < len(mesh_faces)]
    if len(chosen) != len(face_indices):
        raise ToothIntelligenceError("A face index does not reference the prepared mesh.")
    triangles = mesh_faces[np.asarray(chosen, dtype=np.int64)]
    if int(triangles.min()) < 0 or int(triangles.max()) >= len(vertices):
        raise ToothIntelligenceError("A face references a vertex outside the prepared mesh.")
    used = vertices[np.unique(triangles.reshape(-1))]
    if used.shape[0] < 3 or not bool(np.isfinite(used).all()):
        raise ToothIntelligenceError("Crown vertices are missing or non-finite.")
    centroid = used.mean(axis=0)
    centered = used - centroid
    covariance = centered.T @ centered / float(len(used))
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    for column in range(3):
        pivot = int(np.argmax(np.abs(axes[:, column])))
        if axes[pivot, column] < 0:
            axes[:, column] *= -1
    long_axis = axes[:, 0]
    length = float(np.linalg.norm(long_axis))
    if length == 0.0:
        raise ToothIntelligenceError("The crown axis has zero length.")
    long_axis = long_axis / length
    minimum = used.min(axis=0)
    maximum = used.max(axis=0)
    extents = maximum - minimum
    return {
        "centroid": [float(item) for item in centroid],
        "principal_directions": [[float(item) for item in axes[:, column]] for column in range(3)],
        "bounding_box_min": [float(item) for item in minimum],
        "bounding_box_max": [float(item) for item in maximum],
        "dimensions": [float(item) for item in extents],
        "long_axis": [float(item) for item in long_axis],
        "vertex_count": int(used.shape[0]),
        "face_count": len(chosen),
        "method": AXIS_ALGORITHM,
        "algorithm_version": AXIS_ALGORITHM_VERSION,
        "clinical": False,
    }


def _axis_from_crown(
    descriptors: dict[str, Any],
    *,
    review_state: str,
    geometry_hash: str,
) -> dict[str, Any]:
    provisional = _provisional(review_state)
    return {
        "kind": "CROWN_COMPUTED",
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "value": descriptors["long_axis"],
        "method": AXIS_ALGORITHM,
        "algorithm_version": AXIS_ALGORITHM_VERSION,
        "parameters": {"sign": "largest_component_positive"},
        "source_geometry_hash": geometry_hash,
        "clinical_root_axis": False,
        "clinical": False,
        "clinically_verified": False,
        "final": False,
        "requires_review": True,
        "review_state": provisional["review_state"],
        "timestamp": datetime.now(UTC).isoformat(),
    }


def _geometry_hash(instance: dict[str, Any]) -> str:
    geometry = _geometry_ref(instance)
    prepared = str(geometry.get("prepared_sha256") or "")
    faces, points, kind = _membership(instance)
    return f"{kind}:{prepared}:{len(faces)}:{len(points)}"


def build_tooth_intelligence(
    artifact: dict[str, Any],
    *,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build tooth intelligence from the reviewed derivative, not the model snapshot."""
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else None
    arch = artifact.get("arch") if isinstance(artifact.get("arch"), dict) else {}
    if not arch and isinstance(session.get("arch_assignment"), dict):
        arch = session["arch_assignment"]
    source_sha = str(artifact.get("sha256") or "")
    prepared = ""
    run_id = ""
    if review is not None:
        run_id = str(review.get("run_id") or "")
        active = next(
            (
                item
                for item in session.get("runs") or []
                if isinstance(item, dict) and item.get("run_id") == run_id
            ),
            {},
        )
        prepared = str(active.get("prepared_sha256") or "")
        source_sha = str(active.get("source_sha256") or source_sha)
    if review is None or not review.get("instances"):
        return _empty_report(source_sha, prepared, run_id, arch, "reviewed_segmentation_missing")
    vertex_array = None if vertices is None else np.asarray(vertices, dtype=np.float64)
    face_array = None if mesh_faces is None else np.asarray(mesh_faces, dtype=np.int64)
    adjustments = [
        item for item in review.get("anatomy_adjustments") or [] if isinstance(item, dict)
    ]
    teeth = [
        _tooth(
            instance,
            source_sha=source_sha,
            prepared_sha=prepared,
            run_id=run_id,
            arch=arch,
            vertices=vertex_array,
            mesh_faces=face_array,
            adjustments=[
                item
                for item in adjustments
                if item.get("instance_id") == instance.get("instance_id")
            ],
            parent_version=len(adjustments),
        )
        for instance in review.get("instances") or []
        if isinstance(instance, dict)
    ]
    return _report(
        teeth,
        source_sha=source_sha,
        prepared_sha=prepared,
        run_id=run_id,
        arch=arch,
        review=review,
        snapshot=str(review.get("model_snapshot_hash") or ""),
    )


def _empty_report(
    source_sha: str,
    prepared_sha: str,
    run_id: str,
    arch: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    return _report(
        [],
        source_sha=source_sha,
        prepared_sha=prepared_sha,
        run_id=run_id,
        arch=arch,
        review={},
        snapshot="",
        reason=reason,
    )


def _tooth(
    instance: dict[str, Any],
    *,
    source_sha: str,
    prepared_sha: str,
    run_id: str,
    arch: dict[str, Any],
    vertices: np.ndarray | None,
    mesh_faces: np.ndarray | None,
    adjustments: list[dict[str, Any]],
    parent_version: int,
) -> dict[str, Any]:
    faces, _points, surface = _membership(instance)
    review_state = str(instance.get("review_state") or "MODEL_PREDICTION")
    authored = instance.get("doctor_authored_identity")
    identity = None
    authored_label = isinstance(authored, dict) and authored.get("label")
    if authored_label and authored.get("inferred") is not True:
        identity = {
            "label": authored.get("label"),
            "actor_role": authored.get("actor_role"),
            "truth_state": "DOCTOR_AUTHORED",
            "inferred": False,
            "clinical_verification": False,
        }
    geometry_ref = _geometry_ref(instance)
    reference_ok = geometry_ref.get("prepared_sha256") == prepared_sha if prepared_sha else False
    descriptors = None
    if surface == "FACE_INDEX_PARTITION" and vertices is not None and reference_ok:
        descriptors = _crown_descriptors(vertices, faces, mesh_faces)
    geometry_hash = _geometry_hash(instance)
    axis = _unavailable("No crown surface is available for an axis.")
    if descriptors is not None:
        axis = _axis_from_crown(
            descriptors,
            review_state=review_state,
            geometry_hash=geometry_hash,
        )
        axis["parent_version"] = parent_version
    axis_adjustments = [item for item in adjustments if item.get("kind") == "axis"]
    latest = axis_adjustments[-1] if axis_adjustments else None
    if latest is not None:
        axis = {
            "kind": "DOCTOR_ADJUSTED",
            "state": "PROPOSED",
            "truth_state": "PROPOSED",
            "value": latest.get("direction"),
            "previous": latest.get("previous"),
            "method": "doctor_axis_adjustment",
            "algorithm_version": AXIS_ALGORITHM_VERSION,
            "actor_role": latest.get("actor_role"),
            "timestamp": latest.get("timestamp"),
            "comment": latest.get("comment") or "",
            "parent_version": latest.get("parent_version"),
            "source_geometry_hash": latest.get("source_geometry_hash"),
            "clinical_root_axis": False,
            "clinical": False,
            "clinically_verified": False,
            "final": False,
            "requires_review": True,
            "review_state": review_state,
            "rewrites_model_output": False,
        }
    root_axis = _unavailable("No reviewed root geometry is on this scan.", kind="ROOT_DERIVED")
    root_axis["kind"] = "NOT_AVAILABLE"
    landmarks = {
        name: _unavailable(f"{name} has no source or method.")
        for name in _LANDMARKS
    }
    for item in adjustments:
        if item.get("kind") == "landmark" and item.get("name") in landmarks:
            landmarks[str(item["name"])] = {
                "kind": "DOCTOR_AUTHORED",
                "state": "DOCTOR_AUTHORED",
                "truth_state": "DOCTOR_AUTHORED",
                "value": item.get("point"),
                "method": "doctor_landmark",
                "actor_role": item.get("actor_role"),
                "timestamp": item.get("timestamp"),
                "comment": item.get("comment") or "",
                "parent_version": item.get("parent_version"),
                "clinical": False,
                "clinically_verified": False,
                "final": False,
                "inferred": False,
            }
    explicit_arch = arch.get("arch") if arch.get("truth") == "USER_PROVIDED" else None
    observed = "NOT_AVAILABLE" if surface == "PRESENTATION_ONLY" else surface
    return {
        "instance_id": instance.get("instance_id"),
        "reviewed_result_id": run_id,
        "source_sha256": source_sha,
        "prepared_sha256": prepared_sha,
        "model_class": instance.get("raw_model_class"),
        "model_class_is_identity": False,
        "doctor_authored_identity": identity,
        "arch": explicit_arch,
        "arch_truth": arch.get("truth") if explicit_arch else "NOT_AVAILABLE",
        "geometry_hash": geometry_hash,
        "geometry_availability": observed,
        "surface_availability": surface if surface == "FACE_INDEX_PARTITION" else "NOT_AVAILABLE",
        "excluded_presentation": surface == "PRESENTATION_ONLY",
        "truth_state": instance.get("truth_state") or "PREDICTED",
        "review_state": review_state,
        "validation_state": "REQUIRES_REVIEW" if review_state != "DOCTOR_ACCEPTED" else "COMPUTED",
        "clinically_verified": False,
        "geometry_reference_ok": reference_ok,
        "descriptors": descriptors
        if descriptors is None
        else {**descriptors, "clinical_interpretation": False},
        "axis": axis,
        "root_axis": root_axis,
        "landmarks": landmarks,
        "fdi_inferred": False,
    }


def _report(
    teeth: list[dict[str, Any]],
    *,
    source_sha: str,
    prepared_sha: str,
    run_id: str,
    arch: dict[str, Any],
    review: dict[str, Any],
    snapshot: str,
    reason: str | None = None,
) -> dict[str, Any]:
    explicit_arch = arch.get("arch") if arch.get("truth") == "USER_PROVIDED" else None
    centroids = [
        tooth["descriptors"]["centroid"]
        for tooth in teeth
        if isinstance(tooth.get("descriptors"), dict)
    ]
    centerline = _unavailable(
        "A geometric centerline needs crown centroids. A clinical midline was not claimed."
    )
    centerline["clinical_midline"] = False
    if len(centroids) >= 2:
        points = np.asarray(centroids, dtype=np.float64)
        origin = points.mean(axis=0)
        centered = points - origin
        _values, vectors = np.linalg.eigh(centered.T @ centered / float(len(points)))
        direction = vectors[:, -1]
        pivot = int(np.argmax(np.abs(direction)))
        if direction[pivot] < 0:
            direction = -direction
        centerline = {
            "kind": "COMPUTED",
            "state": "COMPUTED",
            "truth_state": "COMPUTED",
            "value": {
                "origin": [float(item) for item in origin],
                "direction": [float(item) for item in direction],
            },
            "method": "centroid_principal_direction",
            "algorithm_version": AXIS_ALGORITHM_VERSION,
            "clinical_midline": False,
            "clinical": False,
            "clinically_verified": False,
            "final": False,
            "reason": "Geometric centerline of crown centroids. Not an orthodontic midline.",
        }
    relationships = _relationships(teeth)
    return {
        "contract_version": CONTRACT_VERSION,
        "reviewed_result_id": run_id,
        "source_sha256": source_sha,
        "prepared_sha256": prepared_sha,
        "parent_snapshot_hash": snapshot,
        "parent_version": len(review.get("anatomy_adjustments") or []),
        "timestamp": datetime.now(UTC).isoformat(),
        "reason": reason,
        "clinically_verified": False,
        "fdi_inferred": False,
        "arch": {
            "arch": explicit_arch,
            "truth": arch.get("truth") if explicit_arch else "NOT_AVAILABLE",
            "filename_used": bool(arch.get("filename_used")),
            "clinical_midline": _unavailable("No validated clinical midline is available."),
            "geometric_centerline": centerline,
        },
        "teeth": teeth,
        "relationships": relationships,
        "space": _space(relationships),
        "roots": _unavailable("Root geometry was not reviewed on this scan."),
        "presentation_used_as_anatomy": False,
    }


def _relationships(teeth: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [tooth for tooth in teeth if isinstance(tooth.get("descriptors"), dict)]
    if len(usable) < 2:
        return _unavailable(
            "Tooth relationships need crown surfaces. Point partitions were not measured."
        )
    rows = []
    for left in usable:
        left_centroid = np.asarray(left["descriptors"]["centroid"], dtype=np.float64)
        nearest = None
        nearest_distance = None
        for right in usable:
            if right["instance_id"] == left["instance_id"]:
                continue
            right_centroid = np.asarray(right["descriptors"]["centroid"], dtype=np.float64)
            distance = float(np.linalg.norm(left_centroid - right_centroid))
            if nearest_distance is None or distance < nearest_distance:
                nearest = right["instance_id"]
                nearest_distance = distance
        if nearest is not None:
            rows.append(
                {
                    "instance_id": left["instance_id"],
                    "nearest_instance_id": nearest,
                    "separation": nearest_distance,
                    "basis": "crown_centroid",
                    "identity": "geometry_derived",
                    "fdi": None,
                }
            )
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "kind": "GEOMETRY_DERIVED",
        "clinical": False,
        "fdi_inferred": False,
        "pairs": rows,
        "method": "centroid_separation",
        "algorithm_version": AXIS_ALGORITHM_VERSION,
    }


def _space(relationships: dict[str, Any]) -> dict[str, Any]:
    if relationships.get("state") != "COMPUTED":
        body = _unavailable("Spacing candidates need crown surfaces and a geometric frame.")
        body["clinical_crowding"] = False
        body["clinical_spacing"] = False
        return body
    return {
        "state": "COMPUTED",
        "truth_state": "COMPUTED",
        "clinical_crowding": False,
        "clinical_spacing": False,
        "clinical_diagnosis": False,
        "separations": relationships.get("pairs"),
        "tooth_widths": _unavailable("Tooth width is not a clinical measurement on this frame."),
        "method": "centroid_separation",
        "algorithm_version": AXIS_ALGORITHM_VERSION,
    }


def adjust_crown_axis(
    artifact: dict[str, Any],
    payload: dict[str, Any],
    *,
    vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any]:
    """Record a doctor axis. The model snapshot is not rewritten."""
    report = build_tooth_intelligence(artifact, vertices=vertices, mesh_faces=mesh_faces)
    instance_id = str(payload.get("instance_id") or "")
    tooth = next((item for item in report["teeth"] if item.get("instance_id") == instance_id), None)
    if tooth is None:
        raise ToothIntelligenceError("The reviewed instance was not found.")
    if tooth["axis"]["kind"] not in {"CROWN_COMPUTED", "DOCTOR_ADJUSTED"}:
        raise ToothIntelligenceError("No crown axis is available to adjust.")
    direction = _unit(payload.get("direction"))
    review = artifact["segmentation"]["review"]
    before = [dict(item) for item in review.get("model_instances") or []]
    review.setdefault("anatomy_adjustments", []).append(
        {
            "kind": "axis",
            "instance_id": instance_id,
            "previous": tooth["axis"].get("value"),
            "direction": direction,
            "actor_role": _actor(payload.get("actor_role")),
            "timestamp": datetime.now(UTC).isoformat(),
            "comment": str(payload.get("comment") or ""),
            "parent_version": report["parent_version"],
            "parent_snapshot_hash": report["parent_snapshot_hash"],
            "source_review_id": report["reviewed_result_id"],
            "source_geometry_hash": tooth["axis"].get("source_geometry_hash"),
            "clinical_verification": False,
        }
    )
    if review.get("model_instances") != before:
        raise ToothIntelligenceError("The model snapshot changed.")
    updated = build_tooth_intelligence(artifact, vertices=vertices, mesh_faces=mesh_faces)
    review["anatomy"] = updated
    return updated


def require_current(report: dict[str, Any], artifact: dict[str, Any]) -> None:
    session = artifact.get("segmentation") if isinstance(artifact.get("segmentation"), dict) else {}
    review = session.get("review") if isinstance(session.get("review"), dict) else {}
    if report.get("parent_snapshot_hash") != str(review.get("model_snapshot_hash") or ""):
        raise ToothIntelligenceError("The anatomy parent snapshot is stale.")
    if report.get("source_sha256") and artifact.get("sha256"):
        active = next(
            (
                item
                for item in session.get("runs") or []
                if isinstance(item, dict) and item.get("run_id") == review.get("run_id")
            ),
            {},
        )
        if active.get("source_sha256") and report["source_sha256"] != active.get("source_sha256"):
            raise ToothIntelligenceError("The anatomy source hash does not match the review.")


def author_landmark(artifact: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Record an explicit doctor landmark. Extrema are not promoted to landmarks."""
    name = str(payload.get("name") or "")
    if name not in _LANDMARKS:
        raise ToothIntelligenceError("That landmark has no supported contract.")
    point = payload.get("point")
    if not isinstance(point, list | tuple) or len(point) != 3:
        raise ToothIntelligenceError("A landmark point must be three numbers.")
    try:
        vector = np.asarray(point, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ToothIntelligenceError("A landmark point must be finite.") from exc
    if vector.shape != (3,) or not bool(np.isfinite(vector).all()):
        raise ToothIntelligenceError("A landmark point must be finite.")
    session = artifact.get("segmentation")
    review = session.get("review") if isinstance(session, dict) else None
    if not isinstance(review, dict):
        raise ToothIntelligenceError("The reviewed instance was not found.")
    instance_id = str(payload.get("instance_id") or "")
    known = {item.get("instance_id") for item in review.get("instances") or []}
    if instance_id not in known:
        raise ToothIntelligenceError("The reviewed instance was not found.")
    before = [dict(item) for item in review.get("model_instances") or []]
    review.setdefault("anatomy_adjustments", []).append(
        {
            "kind": "landmark",
            "name": name,
            "instance_id": instance_id,
            "point": [float(item) for item in vector],
            "actor_role": _actor(payload.get("actor_role")),
            "timestamp": datetime.now(UTC).isoformat(),
            "comment": str(payload.get("comment") or ""),
            "parent_version": len(review.get("anatomy_adjustments") or []),
            "parent_snapshot_hash": str(review.get("model_snapshot_hash") or ""),
            "source_review_id": str(review.get("run_id") or ""),
            "method": "doctor_landmark",
            "inferred": False,
            "clinical_verification": False,
        }
    )
    if review.get("model_instances") != before:
        raise ToothIntelligenceError("The model snapshot changed.")
    updated = build_tooth_intelligence(artifact)
    review["anatomy"] = updated
    return updated


def validate_anatomy_report(
    report: dict[str, Any],
    *,
    artifact: dict[str, Any] | None = None,
) -> list[str]:
    """Return validation failures. Invalid values are not repaired."""
    reasons: list[str] = []
    if report.get("clinically_verified") is True or report.get("fdi_inferred") is True:
        reasons.append("clinical_claim")
    if report.get("presentation_used_as_anatomy") is True:
        reasons.append("presentation_geometry")
    if artifact is not None:
        try:
            require_current(report, artifact)
        except ToothIntelligenceError:
            reasons.append("stale_parent")
    for tooth in report.get("teeth") or []:
        if tooth.get("fdi_inferred") is True or tooth.get("model_class_is_identity") is True:
            reasons.append("fdi_inferred")
        if tooth.get("excluded_presentation") and tooth.get("descriptors") is not None:
            reasons.append("presentation_geometry")
        if tooth.get("geometry_availability") == "PRESENTATION_ONLY":
            reasons.append("presentation_geometry")
        axis = tooth.get("axis") or {}
        if axis.get("kind") in {"CROWN_COMPUTED", "DOCTOR_ADJUSTED"}:
            try:
                _unit(axis.get("value"))
            except ToothIntelligenceError:
                reasons.append("invalid_axis")
            required = (
                "method",
                "source_geometry_hash",
                "truth_state",
                "timestamp",
                "parent_version",
            )
            if any(axis.get(name) in (None, "") for name in required):
                reasons.append("provenance_incomplete")
            if axis.get("source_geometry_hash") != tooth.get("geometry_hash"):
                reasons.append("source_hash_mismatch")
        descriptors = tooth.get("descriptors")
        if isinstance(descriptors, dict):
            numbers = descriptors.get("centroid") or []
            if not numbers or not all(isinstance(item, int | float) for item in numbers):
                reasons.append("invalid_geometry")
            elif not bool(np.isfinite(np.asarray(numbers, dtype=np.float64)).all()):
                reasons.append("invalid_geometry")
        root = tooth.get("root_axis") or {}
        if root.get("state") != "NOT_AVAILABLE":
            reasons.append("fabricated_root")
    return list(dict.fromkeys(reasons))
