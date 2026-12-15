"""Deterministic tooth-mesh isolation and quality report.

This module reads segmentation labels or already-extracted tooth meshes and
builds an independent mesh per tooth. It does not rewrite the source scan,
the segmentation artifact, the Screen 2 review, or the crown meshes Screen 3
reads.

``extract_tooth_face_masks`` remains the extractor ToothInstanceNet stores on
the segmentation run. Those stored meshes are what Screen 3 copies. This
module does not call that extractor and does not drop a connected component.

Thresholds below are engineering heuristics. None of them is a clinical limit.
Clinical validation of tooth size, fragment size, or interproximal gaps is
``NOT_ESTABLISHED``.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import trimesh

from engines.segmentation.face_masks import (
    BACKGROUND_LABEL,
    FaceMapPolicy,
    _extract_submesh,
    assign_faces,
)

ALGORITHM_ID = "tooth_isolation"
ALGORITHM_VERSION = "1.1.0"

# A face whose area is at or below this (model units squared) is degenerate.
# Engineering numerical tolerance, not a clinical surface-area limit.
DEGENERATE_AREA_EPSILON = 1e-12

# Bounding-box extent window used only to flag an extracted mesh that cannot
# plausibly be a single tooth surface in a millimetre scan. Outside the window
# the tooth is marked for review. This is not a clinical tooth-size limit.
ENGINEERING_EXTENT_MM_MIN = 0.2
ENGINEERING_EXTENT_MM_MAX = 80.0

# Replay of a stored crown onto the source scan rounds coordinates to this
# many decimal places before matching a triangle. It identifies equal vertices
# after JSON round-trip. It is not a clinical distance.
SOURCE_MATCH_DECIMALS = 6

# Two stored triangles are treated as the same surface when their corners
# match after rounding to this many decimal places. Engineering identity
# tolerance, not a clinical contact threshold.
OVERLAP_DECIMALS = 4

# Within-arch outlier prompt only. A small crown can be genuine; no mesh is removed.
RELATIVE_FRAGMENT_FACE_RATIO = 0.20
RELATIVE_FRAGMENT_EXTENT_RATIO = 0.65

_HARD = "technical"
_ENGINEERING = "engineering_heuristic"
_UNCALIBRATED = "uncalibrated"


def threshold_classification() -> dict[str, Any]:
    """Every numeric cutoff this module uses, and what kind of cutoff it is."""
    return {
        "degenerate_area_epsilon": {
            "value": DEGENERATE_AREA_EPSILON,
            "units": "model_units_squared",
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": (
                "A face at or below this area is counted as degenerate. "
                "Some degenerate faces mark the tooth for review. "
                "A mesh whose every face is degenerate is invalid."
            ),
        },
        "engineering_extent_mm": {
            "min": ENGINEERING_EXTENT_MM_MIN,
            "max": ENGINEERING_EXTENT_MM_MAX,
            "units": "millimetres_assuming_scan_units",
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": "Outside this window the tooth is marked for review. Acceptance is not blocked.",
        },
        "source_match_decimals": {
            "value": SOURCE_MATCH_DECIMALS,
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": "Coordinate identity for replaying a stored crown onto its source scan.",
        },
        "overlap_decimals": {
            "value": OVERLAP_DECIMALS,
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": "Identical triangles across two teeth are an invalid overlap.",
        },
        "disconnected_components": {
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": (
                "More than one connected component marks the tooth for review. "
                "No component is discarded. There is no minimum fragment size."
            ),
        },
        "relative_small_instance": {
            "face_ratio_max": RELATIVE_FRAGMENT_FACE_RATIO,
            "max_extent_ratio_max": RELATIVE_FRAGMENT_EXTENT_RATIO,
            "classification": _ENGINEERING,
            "clinical_validation": "NOT_ESTABLISHED",
            "effect": "A severe size outlier within one arch is marked for review; no mesh is removed.",
        },
    }


def flag_relative_small_instances(teeth: list[dict[str, Any]]) -> None:
    """Prompt review of a severe within-arch fragment without changing segmentation."""
    valid = [tooth for tooth in teeth if tooth["face_count"] > 0 and tooth["bbox_extents_mm"]]
    if len(valid) < 4:
        return
    median_faces = float(np.median([tooth["face_count"] for tooth in valid]))
    median_extent = float(np.median([max(tooth["bbox_extents_mm"]) for tooth in valid]))
    if median_faces <= 0 or median_extent <= 0:
        return
    for tooth in valid:
        face_ratio = tooth["face_count"] / median_faces
        extent_ratio = max(tooth["bbox_extents_mm"]) / median_extent
        if face_ratio >= RELATIVE_FRAGMENT_FACE_RATIO or extent_ratio >= RELATIVE_FRAGMENT_EXTENT_RATIO:
            continue
        tooth["review_findings"].append({
            "code": "relative_small_instance",
            "classification": _ENGINEERING,
            "tooth_ref": tooth["tooth_ref"],
            "face_ratio_to_arch_median": round(face_ratio, 4),
            "max_extent_ratio_to_arch_median": round(extent_ratio, 4),
            "detail": "Severe within-arch size outlier; inspect the source scan before assigning FDI. No faces were removed.",
        })
        if tooth["status"] == "valid":
            tooth["status"] = "requires_review"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def derived_mesh_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Hash of one extracted mesh in extraction order.

    The same source faces, sorted the same way, always produce the same hash.
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris = np.ascontiguousarray(faces, dtype=np.int64)
    header = f"{ALGORITHM_ID}/{ALGORITHM_VERSION}/mesh".encode()
    return _sha256_bytes(header + b"\0" + verts.tobytes() + b"\0" + tris.tobytes())


def membership_sha256(source_face_indices: np.ndarray) -> str:
    """Hash of the exact source-face membership, independent of mesh order."""
    idx = np.ascontiguousarray(np.sort(np.asarray(source_face_indices, dtype=np.int64)), dtype=np.int64)
    header = f"{ALGORITHM_ID}/{ALGORITHM_VERSION}/faces".encode()
    return _sha256_bytes(header + b"\0" + idx.tobytes())


def _cyclic_key(points: Sequence[Sequence[float]]) -> tuple:
    pts = tuple(tuple(float(v) for v in point) for point in points)
    start = min(range(3), key=lambda index: pts[index])
    return pts[start:] + pts[:start]


def canonical_surface_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Winding-preserving hash that does not depend on vertex or face order."""
    if len(faces) == 0:
        return _sha256_bytes(f"{ALGORITHM_ID}/{ALGORITHM_VERSION}/surface/empty".encode())
    rounded = np.round(np.asarray(vertices, dtype=np.float64), SOURCE_MATCH_DECIMALS)
    keys = [
        _cyclic_key((rounded[int(a)], rounded[int(b)], rounded[int(c)]))
        for a, b, c in np.asarray(faces, dtype=np.int64)
    ]
    keys.sort()
    raw = repr(keys).encode()
    return _sha256_bytes(f"{ALGORITHM_ID}/{ALGORITHM_VERSION}/surface".encode() + b"\0" + raw)


def component_face_counts(faces: np.ndarray, vertex_count: int) -> list[int]:
    """Face counts of edge-connected components, largest first.

    Uses the same face adjacency as ``extract_tooth_face_masks``. Every
    component is counted. Nothing is dropped.
    """
    tris = np.asarray(faces, dtype=np.int64)
    if len(tris) == 0 or vertex_count <= 0:
        return []
    mesh = trimesh.Trimesh(vertices=np.zeros((vertex_count, 3), dtype=np.float64), faces=tris, process=False)
    parts = mesh.split(only_watertight=False)
    return sorted((int(len(part.faces)) for part in parts), reverse=True)


def _as_vertices(value: Any) -> np.ndarray:
    verts = np.asarray(value if value is not None else [], dtype=np.float64)
    if verts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    return verts


def _as_faces(value: Any) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    if value is None:
        return np.zeros((0, 3), dtype=np.int64), None
    faces = np.asarray(value)
    if faces.size == 0:
        return np.zeros((0, 3), dtype=np.int64), None
    if faces.ndim != 2 or faces.shape[1] != 3:
        return None, {"code": "invalid_face_index", "classification": _HARD, "detail": "faces must have shape (M, 3)"}
    if not np.issubdtype(faces.dtype, np.number):
        return None, {"code": "invalid_face_index", "classification": _HARD, "detail": "face indices are not numeric"}
    return np.asarray(faces, dtype=np.int64), None


def _surface_keys(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Order-independent identity of each triangle after engineering rounding."""
    pts = np.round(vertices[np.asarray(faces, dtype=np.int64)], OVERLAP_DECIMALS)
    order = np.lexsort((pts[:, :, 2], pts[:, :, 1], pts[:, :, 0]), axis=1)
    ordered = np.ascontiguousarray(pts[np.arange(len(pts))[:, None], order], dtype=np.float64)
    flat = ordered.reshape(len(ordered), -1)
    void = np.dtype((np.void, flat.shape[1] * flat.dtype.itemsize))
    return np.ascontiguousarray(flat).view(void).ravel()


def _face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return 0.5 * np.linalg.norm(cross, axis=1)


def assess_tooth_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    tooth_ref: str,
    instance_id: int | None,
    fdi: int | None = None,
    semantic_label: int | None = None,
    source_face_indices: np.ndarray | None = None,
    include_source_faces: bool = False,
) -> dict[str, Any]:
    """Technical and engineering quality of one extracted tooth mesh.

    Hard failures are technical. Review findings are engineering heuristics.
    Area and bounding-box numbers are always reported and are not thresholds.
    """
    hard: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    verts = vertices
    tris = faces
    if len(verts) == 0 or len(tris) == 0:
        hard.append(
            {
                "code": "empty_label",
                "classification": _HARD,
                "tooth_ref": tooth_ref,
                "detail": "The tooth has no vertices or no faces.",
            }
        )
    elif not np.isfinite(verts).all():
        hard.append(
            {
                "code": "non_finite_coordinates",
                "classification": _HARD,
                "tooth_ref": tooth_ref,
                "detail": "A coordinate is not finite.",
            }
        )
    if tris is not None and len(tris) and len(verts):
        if int(tris.min()) < 0 or int(tris.max()) >= len(verts):
            hard.append(
                {
                    "code": "invalid_face_index",
                    "classification": _HARD,
                    "tooth_ref": tooth_ref,
                    "detail": "A face index is outside the vertex array.",
                }
            )
    invalid = any(item["code"] in {"empty_label", "non_finite_coordinates", "invalid_face_index"} for item in hard)
    areas = np.zeros((0,), dtype=np.float64)
    degenerate = 0
    duplicate = 0
    components: list[int] = []
    extents = [0.0, 0.0, 0.0]
    area_sum = 0.0
    if not invalid and len(tris):
        areas = _face_areas(verts, tris)
        repeated = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0])
        degenerate = int(np.count_nonzero((areas <= DEGENERATE_AREA_EPSILON) | repeated))
        ordered = np.sort(tris, axis=1)
        order = np.lexsort((ordered[:, 2], ordered[:, 1], ordered[:, 0]))
        sorted_faces = ordered[order]
        if len(sorted_faces) > 1:
            duplicate = int(np.count_nonzero(np.all(sorted_faces[1:] == sorted_faces[:-1], axis=1)))
        components = component_face_counts(tris, len(verts))
        extents = [float(value) for value in np.ptp(verts, axis=0)]
        area_sum = float(areas.sum())
        if degenerate == len(tris):
            hard.append(
                {
                    "code": "all_faces_degenerate",
                    "classification": _HARD,
                    "tooth_ref": tooth_ref,
                    "detail": "Every face is degenerate.",
                }
            )
        elif degenerate:
            review.append(
                {
                    "code": "degenerate_faces",
                    "classification": _ENGINEERING,
                    "tooth_ref": tooth_ref,
                    "count": degenerate,
                    "detail": "One or more faces have near-zero area. This is not a clinical limit.",
                }
            )
        if duplicate:
            review.append(
                {
                    "code": "duplicate_faces",
                    "classification": _ENGINEERING,
                    "tooth_ref": tooth_ref,
                    "count": duplicate,
                    "detail": "Repeated triangles inside one tooth. This is not a clinical limit.",
                }
            )
        if len(components) > 1:
            review.append(
                {
                    "code": "disconnected_components",
                    "classification": _ENGINEERING,
                    "tooth_ref": tooth_ref,
                    "component_face_counts": components,
                    "detail": "The tooth mesh has more than one component. Every component is kept.",
                }
            )
        longest = max(extents)
        if longest < ENGINEERING_EXTENT_MM_MIN or longest > ENGINEERING_EXTENT_MM_MAX:
            review.append(
                {
                    "code": "extent_outside_engineering_range",
                    "classification": _ENGINEERING,
                    "tooth_ref": tooth_ref,
                    "max_extent_mm": longest,
                    "detail": (
                        f"Max bounding-box extent is outside {ENGINEERING_EXTENT_MM_MIN}–"
                        f"{ENGINEERING_EXTENT_MM_MAX} mm. Engineering heuristic, not a clinical limit."
                    ),
                }
            )
    if hard:
        status = "invalid"
    elif review:
        status = "requires_review"
    else:
        status = "valid"
    membership = None
    if source_face_indices is not None:
        membership = membership_sha256(source_face_indices)
    record: dict[str, Any] = {
        "tooth_ref": tooth_ref,
        "instance_id": instance_id,
        "fdi": fdi,
        "semantic_label": semantic_label,
        "vertex_count": int(len(verts)),
        "face_count": int(len(tris)) if tris is not None else 0,
        "source_face_count": None if source_face_indices is None else int(len(source_face_indices)),
        "source_face_membership_sha256": membership,
        "derived_mesh_sha256": derived_mesh_sha256(verts, tris if tris is not None else np.zeros((0, 3), dtype=np.int64)),
        "component_count": int(len(components)),
        "component_face_counts": components,
        "surface_area_mm2": area_sum,
        "bbox_extents_mm": extents,
        "degenerate_face_count": degenerate,
        "duplicate_face_count": duplicate,
        "status": status,
        "hard_failures": hard,
        "review_findings": review,
        "uncalibrated_metrics": {
            "classification": _UNCALIBRATED,
            "clinical_validation": "NOT_ESTABLISHED",
            "surface_area_mm2": area_sum,
            "bbox_extents_mm": extents,
            "component_face_counts": components,
        },
    }
    if include_source_faces and source_face_indices is not None:
        record["source_face_indices"] = [int(index) for index in np.asarray(source_face_indices, dtype=np.int64)]
    return record


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _worst(statuses: Sequence[str]) -> str:
    if "invalid" in statuses:
        return "invalid"
    if "requires_review" in statuses:
        return "requires_review"
    return "valid"


def _arch_report(
    *,
    arch: str,
    source_upload_sha256: str,
    segmentation_artifact_sha256: str,
    membership: str,
    teeth: list[dict[str, Any]],
    hard: list[dict[str, Any]],
    review: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    rolled_hard = list(hard)
    rolled_review = list(review)
    for tooth in teeth:
        rolled_hard.extend(tooth["hard_failures"])
        rolled_review.extend(tooth["review_findings"])
    status = _worst([tooth["status"] for tooth in teeth] + ["invalid" if rolled_hard else "valid"])
    if rolled_review and status == "valid":
        status = "requires_review"
    hard = rolled_hard
    review = rolled_review
    return {
        "algorithm": ALGORITHM_ID,
        "algorithm_version": ALGORITHM_VERSION,
        "arch": arch,
        "source_upload_sha256": source_upload_sha256,
        "segmentation_artifact_sha256": segmentation_artifact_sha256,
        "status": status,
        "hard_failures": hard,
        "review_findings": review,
        "metrics": metrics,
        "teeth": teeth,
        "thresholds": threshold_classification(),
        "provenance": {
            "algorithm": ALGORITHM_ID,
            "algorithm_version": ALGORITHM_VERSION,
            "source_upload_sha256": source_upload_sha256,
            "segmentation_artifact_sha256": segmentation_artifact_sha256,
            "membership": membership,
            "clinical_validation": "NOT_ESTABLISHED",
        },
    }


def _identity_failure(tooth_ref: str, detail: str) -> dict[str, Any]:
    return {
        "code": "identity_unreadable",
        "classification": _HARD,
        "tooth_ref": tooth_ref,
        "detail": detail,
    }


def validate_stored_instances(
    instances: Sequence[Mapping[str, Any]],
    *,
    arch: str,
    source_upload_sha256: str,
    segmentation_artifact_sha256: str,
    expected_tooth_refs: Sequence[str] | None = None,
    excluded_fragment_count: int | None = None,
) -> dict[str, Any]:
    """Quality of the tooth meshes already stored on a segmentation run.

    Those meshes are the crowns Screen 3 reads. This function only reads them.
    Persisted runs do not store per-vertex labels, so gingiva membership is
    reported as not available rather than claimed to be clean.
    """
    if arch not in {"upper", "lower"}:
        raise ValueError("arch must be upper or lower")
    teeth: list[dict[str, Any]] = []
    hard: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    seen_refs: dict[str, int] = {}
    overlap_keys: list[np.ndarray] = []
    overlap_refs: list[str] = []
    for item in instances:
        ref = item.get("tooth_ref")
        instance_id = _optional_int(item.get("instance_id"))
        if not isinstance(ref, str) or not ref:
            failure = _identity_failure("", "A stored tooth has no tooth_ref.")
            hard.append(failure)
            continue
        if ref in seen_refs:
            hard.append(
                {
                    "code": "duplicate_label",
                    "classification": _HARD,
                    "tooth_ref": ref,
                    "detail": "The same tooth_ref appears more than once.",
                }
            )
        seen_refs[ref] = seen_refs.get(ref, 0) + 1
        fdi_raw = item.get("fdi_number", item.get("fdi"))
        fdi = _optional_int(fdi_raw)
        if fdi_raw is not None and fdi is None:
            hard.append(_identity_failure(ref, "FDI is present but is not an integer."))
        semantic = _optional_int(item.get("semantic_label"))
        try:
            verts = _as_vertices(item.get("vertices", item.get("mesh_vertices")))
        except ValueError as exc:
            hard.append(
                {
                    "code": "invalid_face_index",
                    "classification": _HARD,
                    "tooth_ref": ref,
                    "detail": str(exc),
                }
            )
            continue
        tris, face_error = _as_faces(item.get("faces", item.get("mesh_faces")))
        if face_error is not None:
            face_error = {**face_error, "tooth_ref": ref}
            record = assess_tooth_mesh(
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int64),
                tooth_ref=ref,
                instance_id=instance_id,
                fdi=fdi,
                semantic_label=semantic,
            )
            record["hard_failures"] = [face_error]
            record["status"] = "invalid"
            teeth.append(record)
            continue
        assert tris is not None
        record = assess_tooth_mesh(
            verts,
            tris,
            tooth_ref=ref,
            instance_id=instance_id,
            fdi=fdi,
            semantic_label=semantic,
        )
        teeth.append(record)
        if record["status"] != "invalid" and len(tris):
            overlap_keys.append(_surface_keys(verts, tris))
            overlap_refs.append(ref)
    if overlap_keys:
        keys = np.concatenate(overlap_keys)
        owners = np.concatenate(
            [np.full(len(batch), index, dtype=np.int32) for index, batch in enumerate(overlap_keys)]
        )
        order = np.argsort(keys, kind="mergesort")
        keys = keys[order]
        owners = owners[order]
        cross = (keys[1:] == keys[:-1]) & (owners[1:] != owners[:-1])
        if np.any(cross):
            position = int(np.flatnonzero(cross)[0]) + 1
            hard.append(
                {
                    "code": "overlapping_geometry",
                    "classification": _HARD,
                    "tooth_ref": overlap_refs[int(owners[position])],
                    "other_tooth_ref": overlap_refs[int(owners[position - 1])],
                    "detail": "The same triangle appears in two extracted teeth.",
                }
            )
    expected = [ref for ref in (expected_tooth_refs or []) if ref]
    for ref in expected:
        if ref not in seen_refs:
            hard.append(
                {
                    "code": "missing_label",
                    "classification": _HARD,
                    "tooth_ref": ref,
                    "detail": "The case identity lists this tooth and the segmentation run has no mesh for it.",
                }
            )
    if excluded_fragment_count is not None and excluded_fragment_count > 0:
        review.append(
            {
                "code": "excluded_fragments_recorded",
                "classification": _ENGINEERING,
                "count": int(excluded_fragment_count),
                "detail": (
                    "The segmentation run recorded fragments excluded by the existing face-mask "
                    "extractor. Those faces are not in the stored crown. This module does not drop "
                    "them again and does not invent replacements."
                ),
            }
        )
    flag_relative_small_instances(teeth)
    teeth.sort(key=lambda tooth: (tooth["instance_id"] is None, tooth["instance_id"] or 0, tooth["tooth_ref"]))
    metrics = {
        "tooth_count": len(teeth),
        "gingiva_membership": "not_available_on_stored_mesh",
        "interproximal_bridge": "not_inferred",
        "excluded_fragment_count": excluded_fragment_count,
        "clinical_validation": "NOT_ESTABLISHED",
    }
    return _arch_report(
        arch=arch,
        source_upload_sha256=source_upload_sha256,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        membership="stored_crown_mesh",
        teeth=teeth,
        hard=hard,
        review=review,
        metrics=metrics,
    )


def isolate_source_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    tooth_faces: Mapping[int, np.ndarray],
    *,
    arch: str,
    source_upload_sha256: str,
    segmentation_artifact_sha256: str,
    tooth_refs: Mapping[int, str] | None = None,
    fdi_by_instance: Mapping[int, int | None] | None = None,
    semantic_by_instance: Mapping[int, int | None] | None = None,
    assignment_face_instance: np.ndarray | None = None,
    include_source_faces: bool = False,
    include_meshes: bool = False,
) -> dict[str, Any]:
    """Extract one mesh per tooth from exact source-face membership.

    Face index lists are sorted before extraction so the mesh and its hash are
    deterministic. Winding of each source triangle is preserved. Unused source
    vertices are omitted from the tooth mesh. The source arrays are not written.
    """
    if arch not in {"upper", "lower"}:
        raise ValueError("arch must be upper or lower")
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    teeth: list[dict[str, Any]] = []
    hard: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    claimed: dict[int, int] = {}
    refs_seen: dict[str, int] = {}
    labels = None if assignment_face_instance is None else np.asarray(assignment_face_instance, dtype=np.int64)
    for instance_id in sorted(int(key) for key in tooth_faces):
        raw_index = np.asarray(tooth_faces[instance_id], dtype=np.int64).reshape(-1)
        face_index = np.unique(raw_index) if len(raw_index) else raw_index
        ref = (tooth_refs or {}).get(instance_id) or f"{arch}:instance:{instance_id}"
        if ref in refs_seen:
            hard.append(
                {
                    "code": "duplicate_label",
                    "classification": _HARD,
                    "tooth_ref": ref,
                    "detail": "Two instance ids share one tooth_ref.",
                }
            )
        refs_seen[ref] = instance_id
        fdi = None if fdi_by_instance is None else fdi_by_instance.get(instance_id)
        semantic = None if semantic_by_instance is None else semantic_by_instance.get(instance_id)
        index_error = None
        if len(face_index) and (int(face_index.min()) < 0 or int(face_index.max()) >= len(tris)):
            index_error = {
                "code": "invalid_face_index",
                "classification": _HARD,
                "tooth_ref": ref,
                "detail": "A source face index is outside the source mesh.",
            }
            local_v = np.zeros((0, 3), dtype=np.float64)
            local_f = np.zeros((0, 3), dtype=np.int64)
            face_index = np.zeros((0,), dtype=np.int64)
        else:
            if labels is not None and len(face_index):
                selected = labels[face_index]
                if np.any(selected == BACKGROUND_LABEL):
                    hard.append(
                        {
                            "code": "gingiva_face_included",
                            "classification": _HARD,
                            "tooth_ref": ref,
                            "detail": "A gingiva face was included in the tooth membership.",
                        }
                    )
                foreign = (selected >= 0) & (selected != instance_id)
                if np.any(foreign):
                    hard.append(
                        {
                            "code": "foreign_label_face",
                            "classification": _HARD,
                            "tooth_ref": ref,
                            "detail": "A face assigned to another tooth was included in this membership.",
                        }
                    )
            for index in face_index.tolist():
                previous = claimed.get(int(index))
                if previous is not None and previous != instance_id:
                    hard.append(
                        {
                            "code": "duplicate_source_face",
                            "classification": _HARD,
                            "tooth_ref": ref,
                            "other_instance_id": previous,
                            "detail": "The same source face is claimed by two teeth.",
                        }
                    )
                    break
                claimed[int(index)] = instance_id
            local_v, local_f, _ = _extract_submesh(verts, tris, face_index)
        record = assess_tooth_mesh(
            local_v,
            local_f,
            tooth_ref=ref,
            instance_id=instance_id,
            fdi=fdi,
            semantic_label=semantic,
            source_face_indices=face_index,
            include_source_faces=include_source_faces,
        )
        if index_error is not None:
            record["hard_failures"] = [index_error]
            record["status"] = "invalid"
        elif include_meshes:
            record["vertices"] = local_v.tolist()
            record["faces"] = local_f.tolist()
        teeth.append(record)
    gingiva_count = 0
    unassigned_count = 0
    if labels is not None and len(labels) == len(tris):
        gingiva_count = int(np.count_nonzero(labels == BACKGROUND_LABEL))
        unassigned_count = int(np.count_nonzero(labels == -2))
    metrics = {
        "tooth_count": len(teeth),
        "gingiva_face_count": gingiva_count,
        "unassigned_face_count": unassigned_count,
        "claimed_source_face_count": len(claimed),
        "source_face_count": int(len(tris)),
        "interproximal_bridge": "not_inferred",
        "clinical_validation": "NOT_ESTABLISHED",
    }
    return _arch_report(
        arch=arch,
        source_upload_sha256=source_upload_sha256,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        membership="source_face_indices",
        teeth=teeth,
        hard=hard,
        review=review,
        metrics=metrics,
    )


def isolate_labeled_teeth(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_labels: np.ndarray,
    *,
    arch: str,
    source_upload_sha256: str,
    segmentation_artifact_sha256: str,
    tooth_refs: Mapping[int, str] | None = None,
    fdi_by_instance: Mapping[int, int | None] | None = None,
    semantic_by_instance: Mapping[int, int | None] | None = None,
    expected_instance_ids: Sequence[int] | None = None,
    include_source_faces: bool = False,
    include_meshes: bool = False,
    policy: FaceMapPolicy | str = FaceMapPolicy.MAJORITY,
) -> dict[str, Any]:
    """Keep every face the existing face-assignment policy gives to a tooth.

    Uses the same ``assign_faces`` policy as ToothInstanceNet. Does not call
    ``extract_tooth_face_masks``, so small components are kept and reported.
    Ambiguous faces stay unassigned. Gingiva faces stay out of every tooth.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labels = np.asarray(vertex_labels, dtype=np.int64)
    assignment = assign_faces(verts, tris, labels, policy=policy)
    labeled_ids = {int(value) for value in labels.tolist() if int(value) >= 0}
    assigned_ids = {int(value) for value in assignment.face_instance.tolist() if int(value) >= 0}
    expected = {int(value) for value in (expected_instance_ids or [])}
    tooth_faces = {
        instance_id: np.flatnonzero(assignment.face_instance == instance_id)
        for instance_id in sorted(labeled_ids | assigned_ids)
    }
    hard_extra: list[dict[str, Any]] = []
    for instance_id in sorted(expected - labeled_ids - assigned_ids):
        ref = (tooth_refs or {}).get(instance_id) or f"{arch}:instance:{instance_id}"
        hard_extra.append(
            {
                "code": "missing_label",
                "classification": _HARD,
                "tooth_ref": ref,
                "detail": "The expected tooth label is absent from the vertex labels.",
            }
        )
    report = isolate_source_faces(
        verts,
        tris,
        tooth_faces,
        arch=arch,
        source_upload_sha256=source_upload_sha256,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        tooth_refs=tooth_refs,
        fdi_by_instance=fdi_by_instance,
        semantic_by_instance=semantic_by_instance,
        assignment_face_instance=assignment.face_instance,
        include_source_faces=include_source_faces,
        include_meshes=include_meshes,
    )
    report["hard_failures"] = hard_extra + list(report["hard_failures"])
    if hard_extra:
        report["status"] = "invalid"
    report["metrics"]["face_map_policy"] = assignment.policy
    report["metrics"]["face_map_version"] = assignment.policy_version
    report["metrics"]["boundary_faces_included"] = int(assignment.mixed_assigned)
    report["metrics"]["boundary_faces_unassigned"] = int(assignment.mixed_rejected)
    gingiva = np.flatnonzero(assignment.face_instance == BACKGROUND_LABEL)
    unassigned = np.flatnonzero(assignment.face_instance == -2)
    report["separated_labels"] = {
        "gingiva": {
            "label": BACKGROUND_LABEL,
            "face_count": int(len(gingiva)),
            "membership_sha256": membership_sha256(gingiva),
        },
        "unassigned": {
            "label": -2,
            "face_count": int(len(unassigned)),
            "membership_sha256": membership_sha256(unassigned),
        },
    }
    report["provenance"]["face_map_policy"] = assignment.policy
    report["provenance"]["face_map_version"] = assignment.policy_version
    return report


def build_source_face_index(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    *,
    decimals: int = SOURCE_MATCH_DECIMALS,
) -> dict[tuple, list[int]]:
    """Winding-preserving lookup from a rounded triangle to source face ids."""
    src_v = np.round(np.asarray(source_vertices, dtype=np.float64), decimals)
    src_f = np.asarray(source_faces, dtype=np.int64)
    index: dict[tuple, list[int]] = {}
    for face_id, (a, b, c) in enumerate(src_f.tolist()):
        key = _cyclic_key((src_v[int(a)], src_v[int(b)], src_v[int(c)]))
        index.setdefault(key, []).append(face_id)
    return index


def recover_source_face_indices(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    tooth_vertices: np.ndarray,
    tooth_faces: np.ndarray,
    *,
    decimals: int = SOURCE_MATCH_DECIMALS,
    index: dict[tuple, list[int]] | None = None,
) -> dict[str, Any]:
    """Match a stored crown back onto source triangles.

    Read-only. A match is a winding-preserving identity of the three corners
    after rounding. Unmatched triangles are counted and not invented.
    """
    if index is None:
        index = build_source_face_index(source_vertices, source_faces, decimals=decimals)
    tooth_v = np.round(np.asarray(tooth_vertices, dtype=np.float64), decimals)
    tooth_f = np.asarray(tooth_faces, dtype=np.int64)
    matched: list[int] = []
    matched_local: list[int] = []
    unmatched = 0
    ambiguous = 0
    for local_id, (a, b, c) in enumerate(tooth_f.tolist()):
        key = _cyclic_key((tooth_v[int(a)], tooth_v[int(b)], tooth_v[int(c)]))
        hits = index.get(key) or []
        if not hits:
            unmatched += 1
            continue
        if len(hits) > 1:
            ambiguous += 1
        matched.append(hits[0])
        matched_local.append(local_id)
    return {
        "source_face_indices": np.asarray(sorted(set(matched)), dtype=np.int64),
        "matched_tooth_face_indices": np.asarray(matched_local, dtype=np.int64),
        "matched_face_count": len(matched),
        "unmatched_face_count": unmatched,
        "ambiguous_source_face_count": ambiguous,
        "decimals": decimals,
        "classification": _ENGINEERING,
        "clinical_validation": "NOT_ESTABLISHED",
    }
