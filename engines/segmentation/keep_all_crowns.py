"""Versioned keep-all crown representation for new segmentation runs.

Schema ``tooth_isolation_keep_all/1.0.0`` is an explicit discriminator.
Readers must not decide the representation from a filename or from whether an
optional mesh field happens to be present.

The segmentation-file SHA-256 is not stored inside the file. The file hash is
the Screen 2 binding ``segmentation_artifact_sha256``, computed after the
bytes are written. Embedding that hash in the file would be circular.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from engines.segmentation.tooth_isolation import (
    ALGORITHM_ID,
    ALGORITHM_VERSION,
    derived_mesh_sha256,
    membership_sha256,
)

REPRESENTATION_SCHEMA = "tooth_isolation_keep_all/1.0.0"


class KeepAllCrownError(ValueError):
    """The keep-all representation is missing or does not match its meshes."""


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _catalog(rows: Sequence[Mapping[str, Any]], field: str) -> str:
    lines = [f"{row['tooth_ref']} {row[field]}" for row in sorted(rows, key=lambda item: item["tooth_ref"])]
    return hashlib.sha256(("\n".join(lines)).encode()).hexdigest()


def persisted_mesh_hash(vertices: Any, faces: Any) -> str:
    """Hash the arrays as they survive a JSON round-trip."""
    points = np.asarray(vertices if vertices is not None else [], dtype=np.float64)
    triangles = np.asarray(faces if faces is not None else [], dtype=np.int64)
    if points.size == 0:
        points = np.zeros((0, 3), dtype=np.float64)
    if triangles.size == 0:
        triangles = np.zeros((0, 3), dtype=np.int64)
    return derived_mesh_sha256(points, triangles)


def build_crown_representation(
    teeth: Sequence[Mapping[str, Any]],
    isolation: Mapping[str, Any],
    *,
    source_upload_sha256: str,
) -> dict[str, Any]:
    """Build the required v2 block from keep-all meshes and the isolation report.

    ``teeth`` already use the tooth_ref Screen 3 will read. Mesh arrays are not
    copied into this block; they stay on the tooth instances.
    """
    stored: list[dict[str, Any]] = []
    for tooth in teeth:
        indices = np.asarray(tooth.get("source_face_indices") or [], dtype=np.int64)
        ref = str(tooth["tooth_ref"])
        stored.append(
            {
                "tooth_ref": ref,
                "instance_id": tooth.get("instance_id"),
                "source_instance_id": tooth.get("source_instance_id"),
                "fdi": tooth.get("fdi"),
                "semantic_label": tooth.get("semantic_label"),
                "source_face_indices": [int(index) for index in indices.tolist()],
                "source_face_membership_sha256": membership_sha256(indices),
                "derived_mesh_sha256": persisted_mesh_hash(tooth.get("vertices"), tooth.get("faces")),
                "vertex_count": int(len(tooth.get("vertices") or [])),
                "face_count": int(len(tooth.get("faces") or [])),
            }
        )
    stored.sort(key=lambda item: item["tooth_ref"])
    quality = {
        "status": isolation.get("status"),
        "hard_failures": list(isolation.get("hard_failures") or []),
        "review_findings": list(isolation.get("review_findings") or []),
        "clinical_validation": "NOT_ESTABLISHED",
    }
    separated = isolation.get("separated_labels") or {}
    return {
        "schema": REPRESENTATION_SCHEMA,
        "algorithm": ALGORITHM_ID,
        "algorithm_version": ALGORITHM_VERSION,
        "source_upload_sha256": source_upload_sha256,
        "face_map_policy": (isolation.get("metrics") or {}).get("face_map_policy"),
        "face_map_version": (isolation.get("metrics") or {}).get("face_map_version"),
        "membership_catalog_sha256": _catalog(stored, "source_face_membership_sha256"),
        "derived_mesh_catalog_sha256": _catalog(stored, "derived_mesh_sha256"),
        "quality_report_sha256": _sha256_json(quality),
        "separated_labels": separated,
        "teeth": stored,
        "quality": quality,
    }


def representation_errors(
    instances: Sequence[Mapping[str, Any]],
    representation: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Technical mismatches. Empty means the persisted meshes are the declared keep-all crowns."""
    if not isinstance(representation, dict) or representation.get("schema") != REPRESENTATION_SCHEMA:
        return [
            {
                "code": "corrupt_crown_representation",
                "classification": "technical",
                "detail": "The run schema requires tooth_isolation_keep_all/1.0.0.",
            }
        ]
    declared = representation.get("teeth")
    if not isinstance(declared, list):
        return [
            {
                "code": "corrupt_crown_representation",
                "classification": "technical",
                "detail": "Keep-all tooth membership is missing.",
            }
        ]
    by_ref = {}
    for item in instances:
        if isinstance(item, dict) and isinstance(item.get("tooth_ref"), str):
            by_ref[item["tooth_ref"]] = item
    declared_refs = []
    errors: list[dict[str, Any]] = []
    for tooth in declared:
        if not isinstance(tooth, dict) or not isinstance(tooth.get("tooth_ref"), str):
            errors.append(
                {
                    "code": "corrupt_crown_representation",
                    "classification": "technical",
                    "detail": "A keep-all tooth has no tooth_ref.",
                }
            )
            continue
        ref = tooth["tooth_ref"]
        declared_refs.append(ref)
        instance = by_ref.get(ref)
        if instance is None:
            errors.append(
                {
                    "code": "corrupt_crown_representation",
                    "classification": "technical",
                    "tooth_ref": ref,
                    "detail": "The keep-all membership names a tooth the run does not store.",
                }
            )
            continue
        mesh_hash = persisted_mesh_hash(instance.get("vertices"), instance.get("faces"))
        if mesh_hash != tooth.get("derived_mesh_sha256"):
            errors.append(
                {
                    "code": "corrupt_crown_mesh",
                    "classification": "technical",
                    "tooth_ref": ref,
                    "detail": "The stored crown does not match the keep-all mesh hash.",
                }
            )
        indices = np.asarray(tooth.get("source_face_indices") or [], dtype=np.int64)
        if membership_sha256(indices) != tooth.get("source_face_membership_sha256"):
            errors.append(
                {
                    "code": "corrupt_crown_membership",
                    "classification": "technical",
                    "tooth_ref": ref,
                    "detail": "The stored source-face membership does not match its hash.",
                }
            )
    quality = representation.get("quality")
    if not isinstance(quality, dict) or _sha256_json(
        {
            "status": quality.get("status") if isinstance(quality, dict) else None,
            "hard_failures": list(quality.get("hard_failures") or []) if isinstance(quality, dict) else [],
            "review_findings": list(quality.get("review_findings") or []) if isinstance(quality, dict) else [],
            "clinical_validation": "NOT_ESTABLISHED",
        }
    ) != representation.get("quality_report_sha256"):
        errors.append(
            {
                "code": "corrupt_quality_report",
                "classification": "technical",
                "detail": "The quality report does not match its hash.",
            }
        )
    extra = sorted(set(by_ref) - set(declared_refs))
    for ref in extra:
        errors.append(
            {
                "code": "corrupt_crown_representation",
                "classification": "technical",
                "tooth_ref": ref,
                "detail": "A stored tooth is not in the keep-all representation.",
            }
        )
    if declared and all(
        isinstance(tooth, dict) and tooth.get("tooth_ref") and tooth.get("derived_mesh_sha256")
        for tooth in declared
    ):
        if _catalog(declared, "derived_mesh_sha256") != representation.get("derived_mesh_catalog_sha256"):
            errors.append(
                {
                    "code": "corrupt_crown_mesh",
                    "classification": "technical",
                    "detail": "The derived-mesh catalog does not match the tooth hashes.",
                }
            )
    return errors


def crown_binding(representation: Mapping[str, Any], segmentation_artifact_sha256: str) -> dict[str, Any]:
    """The v2 review-integrity fields. Historical reviews do not include this object."""
    return {
        "review_integrity": "verify_review_crown_binding/v2",
        "crown_representation_schema": REPRESENTATION_SCHEMA,
        "algorithm": representation.get("algorithm"),
        "algorithm_version": representation.get("algorithm_version"),
        "source_upload_sha256": representation.get("source_upload_sha256"),
        "segmentation_artifact_sha256": segmentation_artifact_sha256,
        "membership_catalog_sha256": representation.get("membership_catalog_sha256"),
        "derived_mesh_catalog_sha256": representation.get("derived_mesh_catalog_sha256"),
        "quality_report_sha256": representation.get("quality_report_sha256"),
    }
