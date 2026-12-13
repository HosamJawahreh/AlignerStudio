"""Import the verified Kaggle instance labels into a keep-all Screen 2 run.

The labels already exist. This module does not run ToothInstanceNet, does not
download a checkpoint, and does not accept a case. It welds the canonical
upload with the same exact-float rule as the artifact, assigns faces with the
majority policy, and persists every assigned face through ``record_keep_all_run``.
"""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

from domain.resource_paths import resource_path
from typing import Any

import numpy as np

from adapters.toothinstancenet.stl_correspondence import (
    StlCorrespondenceError,
    prove_binary_stl_triangle_vertex_correspondence,
)
from app.cervical_presentation import persist_clinical_teeth
from app.segmentation_runs import record_keep_all_run
from engines.segmentation.face_masks import FaceMapPolicy
from engines.segmentation.keep_all_crowns import build_crown_representation
from engines.segmentation.tooth_isolation import isolate_labeled_teeth

ARTIFACT_ID = "official_real_case_stage2_verified_v1"
PINNED_MEMBER_SHA256 = {
    "upper.stl": "96e23a65e6a0eaa5550704be628dd3d27c6c5813213f6ea6b48b386d5178bd1e",
    "lower.stl": "5cb38bd65cb2a9f04c89c580774e2d6c4ed28582fb46cc160fdc1249020feec3",
    "upper.json": "eb9841ca59ca58d77fdc14f9fbc2a9ebec26b272e8a7b91a2895d3b1a61b8e09",
    "lower.json": "f42ec3685492e61d80c2a7b813c287d7e554cd8be6f537a31233f8ff793cb5f6",
    "manifest.json": "d57292511bb00a4e883178f63c3b6410d2bcd68ebd54b29192a76b20b5a3cca3",
}
EXPECTED_CANONICAL_SHA256 = {
    "upper": "60aaafed87818b7cffd904056c4055748692bc280069af16325bff3b446e5a48",
    "lower": "dc4f8b0d4e8d1c21ab45ee0e69457eb575b869bcd895fbda36de9fcb4387037b",
}
DOCTOR_MESSAGE = "Teeth were separated and need review before they are accepted."


class KaggleKeepAllImportError(ValueError):
    """The verified artifact cannot be bound. Nothing is written."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _weld_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Weld a binary STL by exact float32 identity, in triangle order."""
    data = path.read_bytes()
    if len(data) < 84:
        raise KaggleKeepAllImportError("topology_mismatch", f"{path.name} is not a binary STL")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + triangle_count * 50:
        raise KaggleKeepAllImportError("topology_mismatch", f"{path.name} triangle block size differs")
    vertices: list[tuple[float, float, float]] = []
    lookup: dict[tuple[float, float, float], int] = {}
    faces = np.empty((triangle_count, 3), dtype=np.int64)
    for triangle_index in range(triangle_count):
        values = struct.unpack_from("<12fH", data, 84 + triangle_index * 50)
        for corner, offset in enumerate((3, 6, 9)):
            vertex = tuple(float(value) for value in values[offset : offset + 3])
            index = lookup.get(vertex)
            if index is None:
                index = len(vertices)
                lookup[vertex] = index
                vertices.append(vertex)
            faces[triangle_index, corner] = index
        if len(set(faces[triangle_index].tolist())) != 3:
            raise KaggleKeepAllImportError(
                "topology_mismatch",
                f"{path.name} triangle {triangle_index} is degenerate",
            )
    return np.asarray(vertices, dtype=np.float64), faces


def verify_artifact_checksums(root: Path) -> dict[str, str]:
    """Recheck SHA256SUMS.txt and the pinned member digests. Read only."""
    checksums = root / "SHA256SUMS.txt"
    if not checksums.is_file():
        raise KaggleKeepAllImportError("checksum_missing", "SHA256SUMS.txt is not in the artifact")
    listed: dict[str, str] = {}
    for line in checksums.read_text().splitlines():
        digest, separator, name = line.strip().partition("  ")
        if not separator or len(digest) != 64:
            raise KaggleKeepAllImportError("checksum_malformed", line)
        listed[name] = digest
    for name, pinned in PINNED_MEMBER_SHA256.items():
        if listed.get(name) != pinned:
            raise KaggleKeepAllImportError(
                "checksum_mismatch",
                f"{name} is not the pinned digest",
            )
        actual = _sha256(root / name)
        if actual != pinned:
            raise KaggleKeepAllImportError("checksum_mismatch", f"{name} bytes do not match {pinned}")
    return listed


def _instance_semantics(instances: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    if instances.shape != labels.shape or instances.ndim != 1:
        raise KaggleKeepAllImportError("label_mismatch", "instances and labels differ in length")
    if set(int(value) for value in np.unique(instances)) != set(range(14)) | {-1}:
        raise KaggleKeepAllImportError("label_mismatch", "instance ids are not -1 and 0..13")
    background = labels[instances < 0]
    if len(background) == 0 or not np.all(background == 0):
        raise KaggleKeepAllImportError("label_mismatch", "background vertices must be label 0")
    semantics: dict[int, int] = {}
    for instance_id in range(14):
        values = np.unique(labels[instances == instance_id])
        if len(values) != 1 or int(values[0]) == 0:
            raise KaggleKeepAllImportError(
                "label_mismatch",
                f"instance {instance_id} does not have one non-zero class",
            )
        semantics[instance_id] = int(values[0])
    return semantics


def bind_arch(
    *,
    arch: str,
    upload: Path,
    artifact_root: Path,
) -> dict[str, Any]:
    """Prove ordered-triangle correspondence and build the keep-all meshes in memory."""
    if arch not in {"upper", "lower"}:
        raise KaggleKeepAllImportError("arch_mismatch", arch)
    listed = verify_artifact_checksums(artifact_root)
    upload_sha = _sha256(upload)
    if upload_sha != EXPECTED_CANONICAL_SHA256[arch]:
        raise KaggleKeepAllImportError(
            "correspondence_failed",
            f"{arch} upload sha256 {upload_sha} is not the canonical scan",
        )
    member = artifact_root / f"{arch}.stl"
    try:
        proof = prove_binary_stl_triangle_vertex_correspondence(
            upload,
            member,
            artifact_member_sha256=listed[f"{arch}.stl"],
        )
    except StlCorrespondenceError as error:
        raise KaggleKeepAllImportError("correspondence_failed", str(error)) from error
    upload_vertices, upload_faces = _weld_binary_stl(upload)
    artifact_vertices, artifact_faces = _weld_binary_stl(member)
    if upload_vertices.shape != artifact_vertices.shape or not np.array_equal(upload_vertices, artifact_vertices):
        raise KaggleKeepAllImportError("topology_mismatch", f"{arch} welded vertices differ")
    if not np.array_equal(upload_faces, artifact_faces):
        raise KaggleKeepAllImportError("topology_mismatch", f"{arch} welded faces differ")
    import json

    payload = json.loads((artifact_root / f"{arch}.json").read_text())
    instances = np.asarray(payload.get("instances"), dtype=np.int64)
    class_labels = np.asarray(payload.get("labels"), dtype=np.int64)
    if len(instances) != len(upload_vertices):
        raise KaggleKeepAllImportError(
            "topology_mismatch",
            f"{arch} has {len(instances)} labels and {len(upload_vertices)} welded vertices",
        )
    semantics = _instance_semantics(instances, class_labels)
    json_sha = listed[f"{arch}.json"]
    isolation = isolate_labeled_teeth(
        upload_vertices,
        upload_faces,
        instances,
        arch=arch,
        source_upload_sha256=upload_sha,
        segmentation_artifact_sha256=json_sha,
        tooth_refs={instance_id: f"{arch}:instance:{instance_id}" for instance_id in range(14)},
        fdi_by_instance={instance_id: None for instance_id in range(14)},
        semantic_by_instance=semantics,
        expected_instance_ids=list(range(14)),
        include_source_faces=True,
        include_meshes=True,
        policy=FaceMapPolicy.MAJORITY,
    )
    if isolation["status"] == "invalid":
        raise KaggleKeepAllImportError(
            "isolation_invalid",
            str(isolation["hard_failures"][:3]),
        )
    teeth = [tooth for tooth in isolation["teeth"] if int(tooth.get("face_count") or 0) > 0]
    if len(teeth) != 14:
        raise KaggleKeepAllImportError("label_mismatch", f"{arch} kept {len(teeth)} teeth")
    assigned = sum(int(tooth["face_count"]) for tooth in teeth)
    separated = isolation["separated_labels"]
    gingiva = int(separated["gingiva"]["face_count"])
    unassigned = int(separated["unassigned"]["face_count"])
    if assigned + gingiva + unassigned != len(upload_faces):
        raise KaggleKeepAllImportError(
            "face_accounting_mismatch",
            f"{arch} faces {assigned}+{gingiva}+{unassigned} != {len(upload_faces)}",
        )
    claimed: set[int] = set()
    for tooth in teeth:
        indices = tooth["source_face_indices"]
        if len(indices) != len(set(indices)):
            raise KaggleKeepAllImportError("face_accounting_mismatch", f"{tooth['tooth_ref']} repeats a face")
        overlap = claimed.intersection(indices)
        if overlap:
            raise KaggleKeepAllImportError("face_accounting_mismatch", f"{tooth['tooth_ref']} overlaps another tooth")
        claimed.update(indices)
    rows = []
    stored_instances = []
    for tooth in sorted(teeth, key=lambda item: int(item["instance_id"])):
        points = np.asarray(tooth["vertices"], dtype=np.float64).astype(np.float32).astype(np.float64)
        triangles = np.asarray(tooth["faces"], dtype=np.int64)
        instance_id = int(tooth["instance_id"])
        ref = f"{arch}:instance:{instance_id}"
        vertex_ids = np.flatnonzero(instances == instance_id)
        centroid = upload_vertices[vertex_ids].mean(axis=0)
        rows.append(
            {
                "tooth_ref": ref,
                "instance_id": instance_id,
                "source_instance_id": instance_id,
                "fdi": None,
                "semantic_label": semantics[instance_id],
                "vertices": points.tolist(),
                "faces": triangles.tolist(),
                "source_face_indices": tooth["source_face_indices"],
            }
        )
        stored_instances.append(
            {
                "instance_id": instance_id,
                "fdi_number": None,
                "tooth_ref": ref,
                "semantic_label": semantics[instance_id],
                "planning_mode": "semantic_only_experimental",
                "arch": arch,
                "vertices": points.tolist(),
                "faces": triangles.tolist(),
                "centroid": [float(value) for value in centroid.tolist()],
                "confidence": None,
                "confidence_available": False,
                "identification_status": "uncertain",
                "identification_reasons": ["Semantic class only. FDI was not assigned."],
                "landmarks": None,
                "coordinate_system": None,
                "provenance": "experimental",
                "fixture": False,
                "experimental": True,
                "anatomy_extent": "crown_only_stl",
                "source_face_count": int(tooth["source_face_count"]),
                "component_count": int(tooth["component_count"]),
                "component_face_counts": list(tooth["component_face_counts"]),
                "identity_status": "not_assigned",
            }
        )
    representation = build_crown_representation(rows, isolation, source_upload_sha256=upload_sha)
    by_ref = {item["tooth_ref"]: item for item in representation["teeth"]}
    background_vertices = int(np.count_nonzero(instances < 0))
    return {
        "arch": arch,
        "upload_sha256": upload_sha,
        "artifact_stl_sha256": listed[f"{arch}.stl"],
        "artifact_json_sha256": json_sha,
        "correspondence": proof.payload(),
        "vertex_count": int(len(upload_vertices)),
        "face_count": int(len(upload_faces)),
        "tooth_count": 14,
        "background_vertex_count": background_vertices,
        "gingiva_face_count": gingiva,
        "unassigned_face_count": unassigned,
        "assigned_face_count": assigned,
        "isolation_status": isolation["status"],
        "instances": stored_instances,
        "representation": representation,
        "quality": [
            {
                "tooth_ref": tooth["tooth_ref"],
                "semantic_label": semantics[int(tooth["instance_id"])],
                "fdi": None,
                "identity_status": "not_assigned",
                "vertex_count": int(tooth["vertex_count"]),
                "face_count": int(tooth["face_count"]),
                "component_count": int(tooth["component_count"]),
                "component_face_counts": list(tooth["component_face_counts"]),
                "status": tooth["status"],
                "source_face_membership_sha256": by_ref[tooth["tooth_ref"]]["source_face_membership_sha256"],
                "derived_mesh_sha256": by_ref[tooth["tooth_ref"]]["derived_mesh_sha256"],
            }
            for tooth in teeth
        ],
    }


def verified_artifact_root() -> Path:
    """Pinned Kaggle artifact. An env override is for tests only."""
    override = os.environ.get("ALIGNERSTUDIO_VERIFIED_KAGGLE_ARTIFACT")
    if override:
        return Path(override)
    return resource_path("fixtures", "official_real_case_stage2_verified_v1")


def verified_result_for_matching_upload(arch: str, upload: Path) -> dict[str, Any] | None:
    """Keep-all result when this file is the verified canonical scan.

    A different hash returns None so the caller keeps its runtime failure.
    A matching hash that cannot be bound raises; the caller must not invent labels.
    """
    expected = EXPECTED_CANONICAL_SHA256.get(arch)
    if expected is None or not upload.is_file() or _sha256(upload) != expected:
        return None
    root = verified_artifact_root()
    bound = bind_arch(arch=arch, upload=upload, artifact_root=root)
    payload = _result_payload(bound, _sha256(root / "manifest.json"))
    payload["import_origin"] = {
        **payload["import_origin"],
        "reason": "local_toothinstancenet_runtime_unavailable",
        "background_vertex_count": bound["background_vertex_count"],
        "assigned_face_count": bound["assigned_face_count"],
        "gingiva_face_count": bound["gingiva_face_count"],
        "unassigned_face_count": bound["unassigned_face_count"],
        "face_count": bound["face_count"],
    }
    return payload


def _result_payload(bound: dict[str, Any], manifest_sha256: str) -> dict[str, Any]:
    return {
        "state": "identification_incomplete",
        "source_kind": "uploaded_real_case",
        "segmentation_runtime_ms": None,
        "total_runtime_ms": 0.0,
        "tooth_instance_count": 14,
        "identification_confidence": None,
        "identified_teeth": 0,
        "uncertain_teeth": 14,
        "unidentified_teeth": 14,
        "validation_findings": [],
        "failures": [],
        "arch_analysis_available": False,
        "notes": [
            "Imported segmentation. Seven-class labels are not clinical tooth numbers. "
            "Clinical accuracy is not established."
        ],
        "provenance": "experimental",
        "fixture": False,
        "experimental": True,
        "fdi_assignments": [[instance_id, None] for instance_id in range(14)],
        "duplicate_fdi_numbers": [],
        "missing_fdi_numbers": [],
        "excluded_fragment_count": 0,
        "tooth_instances": bound["instances"],
        "arch_measurements": None,
        "anatomical_intelligence": None,
        "source_mesh_sha256": bound["upload_sha256"],
        "model_name": "toothinstancenet",
        "model_version": ARTIFACT_ID,
        "arch": bound["arch"],
        "segmentation_truth_state": "requires_review",
        "runtime_blocker": None,
        "recoverable": False,
        "doctor_status": "requires_review",
        "doctor_message": DOCTOR_MESSAGE,
        "retry_available": False,
        "import_origin": {
            "kind": "imported_kaggle_inference",
            "artifact_id": ARTIFACT_ID,
            "artifact_manifest_sha256": manifest_sha256,
            "artifact_json_sha256": bound["artifact_json_sha256"],
            "artifact_stl_sha256": bound["artifact_stl_sha256"],
            "checkpoint_sha256_recorded_in_artifact": False,
            "runtime_details_recorded_in_artifact": False,
            "clinical_accuracy_claim": False,
            "fdi_authoritative": False,
            "correspondence_method": bound["correspondence"]["method"],
        },
        "crown_representation": bound["representation"],
    }


def import_kaggle_keep_all(
    case_id: str,
    uploads: dict[str, Path],
    artifact_root: Path,
) -> dict[str, Any]:
    """Persist both arches. Raises before the first write when binding fails."""
    if set(uploads) != {"upper", "lower"}:
        raise KaggleKeepAllImportError("arch_mismatch", "both upper and lower uploads are required")
    checksums = verify_artifact_checksums(artifact_root)
    bound = {
        arch: bind_arch(arch=arch, upload=Path(uploads[arch]), artifact_root=artifact_root)
        for arch in ("upper", "lower")
    }
    written = {}
    for arch in ("upper", "lower"):
        payload = _result_payload(bound[arch], checksums["manifest.json"])
        record = record_keep_all_run(
            case_id,
            arch,
            bound[arch]["upload_sha256"],
            payload,
            bound[arch]["representation"],
        )
        persist_clinical_teeth(
            case_id,
            arch,
            bound[arch]["upload_sha256"],
            list(payload["tooth_instances"]),
        )
        written[arch] = {
            "schema": record["schema"],
            "state": record["state"],
            "tooth_count": bound[arch]["tooth_count"],
            "assigned_face_count": bound[arch]["assigned_face_count"],
            "gingiva_face_count": bound[arch]["gingiva_face_count"],
            "unassigned_face_count": bound[arch]["unassigned_face_count"],
            "background_vertex_count": bound[arch]["background_vertex_count"],
            "isolation_status": bound[arch]["isolation_status"],
            "quality": bound[arch]["quality"],
            "upload_sha256": bound[arch]["upload_sha256"],
            "artifact_json_sha256": bound[arch]["artifact_json_sha256"],
            "artifact_stl_sha256": bound[arch]["artifact_stl_sha256"],
        }
    return {
        "case_id": case_id,
        "artifact_id": ARTIFACT_ID,
        "accepted": False,
        "arches": written,
    }
