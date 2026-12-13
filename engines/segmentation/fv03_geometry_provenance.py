"""Prepared-mesh vertex and face provenance for segmentation correction.

Sealed FV-03.2 evidence stores a preprocessed point partition. It does not
store an index from those points onto the prepared mesh. This module reads
that evidence and refuses to invent the missing map. Boundary, split, and
brush edits stay unavailable until a real map is stored.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from typing import Any

SCHEMA = "fv03-prepared-mesh-provenance-1"
NOT_AVAILABLE = "NOT_AVAILABLE"
AVAILABLE = "AVAILABLE_AND_VALID"
UNAVAILABLE = "UNAVAILABLE"
PREPARED_VERTEX_SPACE = "prepared_mesh_vertices_process_false"
DATASET_ROW_SPACE = "teethseg_dataset_input_points"

_RAW_TENSOR_KEYS = (
    "coordinates",
    "offsets",
    "sigmas",
    "seeds",
    "instance_features",
    "instance_ids",
)

_MINIMUM_ARTIFACT = {
    "name": "source_to_prepared_vertex_face_map",
    "required": (
        "An integer index for every preprocessed downsample point into the "
        "prepared mesh vertices loaded with trimesh process=False.",
        "sha256 of that index array.",
        "prepared_mesh_sha256 equal to the sealed prepared scan.",
        "source_sha256, run_id, and the prepared mesh face set owned unanimously "
        "by those vertices.",
    ),
    "insufficient": (
        "ud_downsample_idxs, when a future run stores it, indexes TeethSegDataset "
        "rows after pymeshlab Mesh.compact. It is not a prepared-mesh vertex map.",
        "fv032_exact_repository_preprocessing_reproducibility.json records that an "
        "index comparison was exact. It does not store the index array.",
        "raw_instance_outputs.pt stores preprocessed coordinates, offsets, sigmas, "
        "seeds, instance features, and instance ids. It does not store vertex or "
        "face indices.",
    ),
}


def assess_prepared_mesh_provenance(evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Read stored evidence. A missing prepared-mesh map stays NOT_AVAILABLE."""
    if not isinstance(evidence, dict):
        return _unavailable("evidence_absent")
    recorded = evidence.get("source_to_prepared_vertex_face_map")
    if not isinstance(recorded, dict):
        return _unavailable_from_evidence(evidence)
    return _validate_recorded_map(evidence, recorded)


def assess_sealed_bundle(path: str) -> dict[str, Any]:
    """Read a sealed zip without writing it. The raw tensor names are recorded."""
    with zipfile.ZipFile(path) as bundle:
        names = set(bundle.namelist())
        evidence_name = next(
            (name for name in names if name.endswith("fv032_real_a100_evidence.json")),
            None,
        )
        if evidence_name is None:
            return _unavailable("sealed_evidence_json_absent")
        evidence = json.loads(bundle.read(evidence_name))
        tensor_keys = _tensor_keys(bundle, names)
    assessment = assess_prepared_mesh_provenance(evidence)
    assessment["sealed_members"] = sorted(names)
    assessment["raw_tensor_keys"] = tensor_keys
    assessment["evidence_unchanged"] = True
    return assessment


def _unavailable_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    preprocessing = evidence.get("preprocessing")
    if not isinstance(preprocessing, dict):
        preprocessing = {}
    reasons = ["prepared_mesh_vertex_map_absent", "prepared_mesh_face_map_absent"]
    if "ud_downsample_idxs" not in preprocessing and "ud_downsample_idxs" not in evidence:
        reasons.insert(0, "ud_downsample_idxs_absent")
    else:
        reasons.insert(0, "ud_downsample_idxs_is_not_prepared_mesh_vertex_map")
    result = _unavailable(*reasons)
    result["stored"] = {
        "geometry_kind": evidence.get("geometry_kind") or "preprocessed_points",
        "input_points": preprocessing.get("input_points"),
        "downsample_points": preprocessing.get("downsample_points"),
        "prepared_scan_sha256": (evidence.get("case") or {}).get("prepared_scan_sha256")
        if isinstance(evidence.get("case"), dict)
        else evidence.get("prepared_input_sha256"),
        "point_partition_only": True,
    }
    return result


def _validate_recorded_map(evidence: dict[str, Any], recorded: dict[str, Any]) -> dict[str, Any]:
    """Accept only an explicitly stored prepared-mesh map. Do not remap other indices."""
    reasons: list[str] = []
    if recorded.get("index_space") != PREPARED_VERTEX_SPACE:
        reasons.append("index_space_is_not_prepared_mesh_vertices")
    if recorded.get("indexes_prepared_mesh_process_false_vertices") is not True:
        reasons.append("prepared_mesh_vertex_space_not_asserted")
    indices = recorded.get("vertex_indices")
    if (
        not isinstance(indices, list)
        or not indices
        or any(isinstance(value, bool) or not isinstance(value, int) for value in indices)
    ):
        reasons.append("vertex_indices_absent")
        indices = []
    digest = recorded.get("vertex_indices_sha256")
    if indices and digest != _sha256(indices):
        reasons.append("vertex_index_sha_mismatch")
    prepared = _prepared_sha(evidence)
    if not prepared or recorded.get("prepared_mesh_sha256") != prepared:
        reasons.append("prepared_sha_mismatch")
    faces = recorded.get("face_indices_by_instance")
    if not isinstance(faces, dict) or not faces:
        reasons.append("face_indices_absent")
    if reasons:
        result = _unavailable(*reasons)
        result["stored_map_rejected"] = True
        return result
    result = _base(AVAILABLE, [])
    result["boundary_edit"] = "TRACEABLE_FACES_ONLY"
    result["split"] = "TRACEABLE_FACES_ONLY"
    result["brush"] = UNAVAILABLE
    result["vertex_indices_sha256"] = digest
    result["prepared_mesh_sha256"] = prepared
    return result


def _prepared_sha(evidence: dict[str, Any]) -> str | None:
    case = evidence.get("case")
    if isinstance(case, dict) and isinstance(case.get("prepared_scan_sha256"), str):
        return case["prepared_scan_sha256"]
    value = evidence.get("prepared_input_sha256") or evidence.get("prepared_sha256")
    return value if isinstance(value, str) else None


def _tensor_keys(bundle: zipfile.ZipFile, names: set[str]) -> list[str]:
    tensor_name = next((name for name in names if name.endswith("raw_instance_outputs.pt")), None)
    if tensor_name is None:
        return []
    payload = bundle.read(tensor_name)
    import io

    if not zipfile.is_zipfile(io.BytesIO(payload)):
        return []
    with zipfile.ZipFile(io.BytesIO(payload)) as tensors:
        pickle_name = next(
            (name for name in tensors.namelist() if name.endswith("data.pkl")),
            None,
        )
        if pickle_name is None:
            return []
        raw = tensors.read(pickle_name)
    return [key for key in _RAW_TENSOR_KEYS if key.encode() in raw]


def _unavailable(*reasons: str) -> dict[str, Any]:
    result = _base(NOT_AVAILABLE, list(reasons))
    result["boundary_edit"] = UNAVAILABLE
    result["split"] = UNAVAILABLE
    result["brush"] = UNAVAILABLE
    return result


def _base(status: str, reasons: list[str]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": status,
        "reasons": reasons,
        "boundary_edit": UNAVAILABLE,
        "split": UNAVAILABLE,
        "brush": UNAVAILABLE,
        "minimum_artifact": _MINIMUM_ARTIFACT,
        "dataset_row_space": DATASET_ROW_SPACE,
        "prepared_vertex_space": PREPARED_VERTEX_SPACE,
    }


def _sha256(indices: list[int]) -> str:
    payload = json.dumps(indices, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
