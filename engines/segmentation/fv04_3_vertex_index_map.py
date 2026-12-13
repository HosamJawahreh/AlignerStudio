"""FV-04.3 downsample index contract for future real segmentation runs.

`ud_downsample_idxs` is the `argmin` from
`teethland.data.transforms.UniformDensityDownsample(voxel_size=0.025, inplace=False)`
at 3dteethland revision 424252e3d94a1565c8c2090eb5bb456b76386b93.

That array indexes rows of the TeethSegDataset point tensor:
`pymeshlab.Mesh.vertex_matrix()` after `Mesh.compact()`, then
`ZScoreNormalize` and `PoseNormalize`, which rewrite coordinates and do not
reorder or drop rows. `InstanceCentroids` is a no-op on a prediction item
that has no labels. The indices are not prepared-mesh vertices loaded by
trimesh with `process=False`.

This module does not reconstruct a map for the sealed FV-03.2 bundle and
does not derive a tooth surface.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA = "fv04.3-vertex-index-map-1"
SOURCE_REVISION = "424252e3d94a1565c8c2090eb5bb456b76386b93"
INDEX_SPACE = "teethseg_dataset_input_points"
INDEX_SPACE_SOURCE = "pymeshlab.Mesh.vertex_matrix after Mesh.compact"
COORDINATE_SPACE = "teethseg_dataset_input_point_rows"
POINT_COORDINATE_SPACE = "zscore_std_17.3281_then_pose_normalize"
PREPARED_MESH_PROCESS_FALSE = "prepared_mesh_vertices_process_false"
UNAVAILABLE = "NOT_AVAILABLE"
VALID = "AVAILABLE_AND_VALID"
INVALID = "INVALID"
ABSENT_REASON = "downsample_to_prepared_vertex_map_absent"
PIPELINE = (
    "ZScoreNormalize(norm=True)",
    "PoseNormalize(clean=True)",
    "InstanceCentroids",
    "UniformDensityDownsample(0.025)",
    "XYZAsFeatures",
    "NormalAsFeatures",
    "ToTensor",
)


def vertex_index_map_reference(record: dict[str, Any]) -> dict[str, Any]:
    """Metadata for preprocessing.json. The index array stays in evidence.json."""
    return {
        "vertex_index_map_status": record.get("status"),
        "vertex_index_map_sha256": record.get("ud_downsample_idxs_sha256"),
        "vertex_index_map_index_space": record.get("index_space"),
        "vertex_index_map_mapping_target": record.get("mapping_target"),
        "vertex_index_map_coordinate_space": record.get("coordinate_space"),
        "vertex_index_map_indexes_prepared_mesh_process_false_vertices": False,
        "vertex_index_map_stored_in": "evidence.json",
    }


def absent_vertex_index_map() -> dict[str, Any]:
    """Status for evidence that did not persist the official index array."""
    return {
        "schema": SCHEMA,
        "status": UNAVAILABLE,
        "reasons": [ABSENT_REASON],
        "index_space": INDEX_SPACE,
        "mapping_target": INDEX_SPACE,
        "coordinate_space": COORDINATE_SPACE,
        "indexes_prepared_mesh_process_false_vertices": False,
        "ud_downsample_idxs": None,
    }


def build_vertex_index_map(
    *,
    source_sha256: str | None,
    prepared_sha256: str,
    run_id: str,
    input_point_count: int,
    ud_downsample_idxs: list[int],
    rng_seed: int | None,
    checkpoint_sha256: str,
    model_identifier: str = "instseg_full.ckpt",
    model_version: str = f"3dteethland-{SOURCE_REVISION}",
) -> dict[str, Any]:
    """One copy of the index array plus the metadata needed to validate it."""
    indices = _stored_indices(ud_downsample_idxs)
    record = {
        "schema": SCHEMA,
        "source_sha256": source_sha256,
        "prepared_sha256": prepared_sha256,
        "run_id": run_id,
        "input_point_count": int(input_point_count),
        "downsample_point_count": len(indices),
        "ud_downsample_idxs": indices,
        "ud_downsample_idxs_sha256": _sha256(indices),
        "index_space": INDEX_SPACE,
        "index_space_source": INDEX_SPACE_SOURCE,
        "mapping_target": INDEX_SPACE,
        "coordinate_space": COORDINATE_SPACE,
        "point_coordinate_space": POINT_COORDINATE_SPACE,
        "indexes_prepared_mesh_process_false_vertices": False,
        "uniform_density_inplace": False,
        "uniform_density_voxel_size": 0.025,
        "preprocessing_implementation": "teethland.data.datasets.TeethSegDataset",
        "preprocessing_version": SOURCE_REVISION,
        "preprocessing_pipeline": list(PIPELINE),
        "dataset_flags": {"norm": True, "clean": True, "with_color": False},
        "rng_seed": rng_seed,
        "model_identifier": model_identifier,
        "model_version": model_version,
        "checkpoint_sha256": checkpoint_sha256,
    }
    checked = validate_vertex_index_map(
        record,
        prepared_sha256=prepared_sha256,
        source_sha256=source_sha256,
        checkpoint_sha256=checkpoint_sha256,
        replay_idxs=indices,
    )
    record["status"] = checked["status"]
    record["reasons"] = checked["reasons"]
    return record


def validate_vertex_index_map(
    record: dict[str, Any] | None,
    *,
    prepared_sha256: str | None,
    source_sha256: str | None,
    checkpoint_sha256: str | None = None,
    replay_idxs: list[int] | None = None,
) -> dict[str, Any]:
    """Check a persisted map. Does not remap indices into another vertex space."""
    if not isinstance(record, dict):
        return _result(UNAVAILABLE, [ABSENT_REASON])
    reasons: list[str] = []
    if record.get("schema") != SCHEMA:
        reasons.append("schema")
    if record.get("mapping_target") != INDEX_SPACE or record.get("index_space") != INDEX_SPACE:
        reasons.append("false_prepared_mesh_vertex_map")
    if record.get("indexes_prepared_mesh_process_false_vertices") is True:
        reasons.append("false_prepared_mesh_vertex_map")
    if record.get("mapping_target") == PREPARED_MESH_PROCESS_FALSE:
        reasons.append("false_prepared_mesh_vertex_map")
    if record.get("coordinate_space") != COORDINATE_SPACE:
        reasons.append("coordinate_space_conversion")
    if record.get("point_coordinate_space") != POINT_COORDINATE_SPACE:
        reasons.append("coordinate_space_conversion")
    if record.get("uniform_density_voxel_size") != 0.025:
        reasons.append("preprocessing_parameters_mismatch")
    if record.get("preprocessing_version") != SOURCE_REVISION:
        reasons.append("preprocessing_version_mismatch")
    if not isinstance(record.get("run_id"), str) or not record["run_id"]:
        reasons.append("run_id_missing")
    if record.get("uniform_density_inplace") is True:
        reasons.append("inplace_downsample_changes_index_space")
    if record.get("prepared_sha256") != prepared_sha256 or not _sha_text(prepared_sha256):
        reasons.append("prepared_sha_mismatch")
    recorded_source = record.get("source_sha256")
    if not _sha_text(recorded_source) or recorded_source != source_sha256:
        reasons.append("source_sha_unrecorded" if not recorded_source else "source_sha_mismatch")
    if checkpoint_sha256 is not None and record.get("checkpoint_sha256") != checkpoint_sha256:
        reasons.append("checkpoint_sha_mismatch")
    if not isinstance(record.get("rng_seed"), int) or isinstance(record.get("rng_seed"), bool):
        reasons.append("rng_seed_unrecorded")
    input_count = record.get("input_point_count")
    downsample_count = record.get("downsample_point_count")
    raw = record.get("ud_downsample_idxs")
    if not isinstance(input_count, int) or isinstance(input_count, bool) or input_count <= 0:
        reasons.append("input_point_count_invalid")
        input_count = None
    if not isinstance(raw, list) or not raw:
        reasons.append("ud_downsample_idxs_missing")
        indices: list[int] = []
    else:
        indices = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, int):
                reasons.append("ud_downsample_idxs_not_integer")
                break
            indices.append(int(value))
        else:
            if isinstance(downsample_count, int) and len(indices) != downsample_count:
                reasons.append("downsample_count_mismatch")
            if len(indices) != len(set(indices)):
                reasons.append("downsample_index_duplicated")
            out_of_range = input_count is not None and any(
                index < 0 or index >= input_count for index in indices
            )
            if out_of_range:
                reasons.append("downsample_index_out_of_range")
            if record.get("ud_downsample_idxs_sha256") != _sha256(indices):
                reasons.append("index_sha_mismatch")
            if replay_idxs is not None and list(replay_idxs) != indices:
                reasons.append("replay_mismatch")
    unique = list(dict.fromkeys(reasons))
    return _result(INVALID if unique else VALID, unique)


def assess_payload_vertex_index_map(
    payload: dict[str, Any] | None,
    *,
    prepared_sha256: str | None,
    source_sha256: str | None,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Read a future payload. A missing key stays NOT_AVAILABLE and is not remapped."""
    if not isinstance(payload, dict) or "vertex_index_map" not in payload:
        return absent_vertex_index_map()
    record = payload.get("vertex_index_map")
    if not isinstance(record, dict):
        return _result(INVALID, ["vertex_index_map_invalid"])
    checked = validate_vertex_index_map(
        record,
        prepared_sha256=prepared_sha256,
        source_sha256=source_sha256,
        checkpoint_sha256=checkpoint_sha256,
        replay_idxs=record.get("ud_downsample_idxs")
        if isinstance(record.get("ud_downsample_idxs"), list)
        else None,
    )
    if checked["status"] != VALID:
        return checked
    stored = dict(record)
    stored["status"] = VALID
    stored["reasons"] = []
    return stored


def _result(status: str, reasons: list[str]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": status,
        "reasons": reasons,
        "index_space": INDEX_SPACE,
        "indexes_prepared_mesh_process_false_vertices": False,
    }


def _stored_indices(values: list[Any]) -> list[Any]:
    stored: list[Any] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            stored.append(value)
        else:
            stored.append(int(value))
    return stored


def _sha256(indices: list[Any]) -> str:
    encoded = json.dumps(indices, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha_text(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(char in "0123456789abcdef" for char in value)
