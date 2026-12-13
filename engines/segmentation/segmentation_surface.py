"""SEGMENTED-state surface package: source-backed tooth masks + observed gingiva.

Never marks reconstructed presentation as cleaner than the segmentation surface.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from engines.segmentation.face_masks import (
    FACE_MAP_VERSION,
    FaceMapPolicy,
    assign_faces,
    extract_cervical_boundaries,
    extract_gingiva_face_mask,
    extract_tooth_face_masks,
)

SURFACE_VERSION = "ux2r_segmentation_surface_v1"


def build_segmentation_surface(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    policy: FaceMapPolicy | str = FaceMapPolicy.MAJORITY,
) -> dict[str, Any]:
    assignment = assign_faces(vertices, faces, vertex_instances, policy=policy)
    masks = extract_tooth_face_masks(vertices, faces, assignment, arch=arch)
    ging_v, ging_f, ging_stats = extract_gingiva_face_mask(vertices, faces, assignment)
    boundaries = []
    for mask in masks:
        br = extract_cervical_boundaries(
            vertices, faces, assignment, arch=arch, instance_id=mask.instance_id
        )
        boundaries.append(
            {
                "instance_id": mask.instance_id,
                "tooth_ref": f"{arch}:instance:{mask.instance_id}",
                "loop_count": br.loop_count,
                "readiness": br.readiness,
                "ambiguity": br.ambiguity,
                "rejected_outer_boundary_edges": br.rejected_outer_boundary_edges,
                "loops": [
                    {
                        "closed": loop.closed,
                        "perimeter": loop.perimeter,
                        "mean_edge_length": loop.mean_edge_length,
                        "points": np.asarray(loop.points).tolist(),
                        "kind": loop.kind,
                        "readiness": loop.readiness,
                    }
                    for loop in br.loops
                ],
            }
        )
    teeth = []
    for mask in masks:
        teeth.append(
            {
                "tooth_ref": f"{arch}:instance:{mask.instance_id}",
                "instance_id": mask.instance_id,
                "arch": arch,
                "role": "tooth",
                "vertices": mask.vertices.tolist(),
                "faces": mask.faces.tolist(),
                "geometry_classification": "OBSERVED_SEGMENTED",
                "source_face_count": int(len(mask.source_face_indices)),
                "connected_components": mask.connected_components,
            }
        )
    gingiva = None
    if len(ging_f):
        gingiva = {
            "tooth_ref": f"{arch}:gingiva:observed",
            "instance_id": -1,
            "arch": arch,
            "role": "gingiva",
            "vertices": ging_v.tolist(),
            "faces": ging_f.tolist(),
            "geometry_classification": "OBSERVED_SEGMENTED_GINGIVA",
            "stats": ging_stats,
        }
    return {
        "arch": arch,
        "surface_version": SURFACE_VERSION,
        "face_map_policy": assignment.policy,
        "face_map_version": FACE_MAP_VERSION,
        "teeth": teeth,
        "gingiva": gingiva,
        "boundaries": boundaries,
        "fdi_fabricated": False,
        "boundary_editing": "NOT_AVAILABLE",
        "boundary_editing_reason": "Face-level edit map not yet safe for freeform clinical editing.",
    }


def write_case_segmentation_surface(case_dir: Path, arches: dict[str, dict[str, Any]]) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    meshes = []
    for arch, payload in arches.items():
        for tooth in payload.get("teeth") or []:
            meshes.append(tooth)
        if payload.get("gingiva"):
            meshes.append(payload["gingiva"])
    latest = {
        "phase": "SEGMENTED",
        "validation_ok": True,
        "algorithm": "ux2r_segmentation_surface",
        "algorithm_version": SURFACE_VERSION,
        "truth_state": "OBSERVED_SEGMENTED",
        "clinical_segmentation_unchanged": True,
        "presentation_only_reconstruction": False,
        "meshes": meshes,
        "arches": {
            arch: {
                "face_map_policy": payload["face_map_policy"],
                "face_map_version": payload["face_map_version"],
                "boundaries": payload.get("boundaries") or [],
                "boundary_editing": payload.get("boundary_editing") or "NOT_AVAILABLE",
                "model_snapshot_sha256": payload.get("model_snapshot_sha256"),
                "refined_snapshot_sha256": payload.get("refined_snapshot_sha256"),
            }
            for arch, payload in arches.items()
        },
    }
    raw = json.dumps(latest, sort_keys=True).encode("utf-8")
    latest["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    path = case_dir / "latest.json"
    path.write_text(json.dumps(latest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
