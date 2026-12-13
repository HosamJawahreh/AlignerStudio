"""Model-independent segmentation contract, schema alignerstudio.segmentation_contract/1.

One document describes one arch. It records geometric instance labels on the
original faces. It does not assign FDI identities and it does not accept a case.
A valid document stays REVIEW_REQUIRED. Any failed check becomes BLOCKED.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

SCHEMA = "alignerstudio.segmentation_contract/1"
GINGIVA = 0
UNASSIGNED = -1
UNCERTAIN = -2
EXACT_MAPPING_KINDS = frozenset({"identity", "exact_face_index"})
JSON_SCALARS = (str, int, float, bool, type(None))


class ContractState(str, Enum):
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class SourceRef:
    case_id: str
    arch: str
    storage_path: str


@dataclass(frozen=True)
class ModelProvenance:
    engine_name: str
    model_name: str
    model_version: str
    weight_sha256: str
    contract_version: str


@dataclass(frozen=True)
class PreprocessingRecord:
    """How the engine saw the mesh. Only an exact original-face index list is accepted."""

    name: str
    parameters: tuple[tuple[str, Any], ...]
    mapping_kind: str
    face_index_map: tuple[int, ...]


@dataclass(frozen=True)
class SegmentationContract:
    """One arch. ``clinical_acceptance`` is always false; a doctor review lives elsewhere."""

    schema: str
    source_ref: SourceRef
    source_sha256: str
    vertex_count: int
    face_count: int
    face_instance: tuple[int, ...]
    face_confidence: tuple[float, ...] | None
    provenance: ModelProvenance
    preprocessing: PreprocessingRecord
    state: ContractState
    reasons: tuple[str, ...]

    @property
    def clinical_acceptance(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "source_ref": {
                "case_id": self.source_ref.case_id,
                "arch": self.source_ref.arch,
                "storage_path": self.source_ref.storage_path,
            },
            "source_sha256": self.source_sha256,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "face_instance": list(self.face_instance),
            "face_confidence": None if self.face_confidence is None else list(self.face_confidence),
            "provenance": {
                "engine_name": self.provenance.engine_name,
                "model_name": self.provenance.model_name,
                "model_version": self.provenance.model_version,
                "weight_sha256": self.provenance.weight_sha256,
                "contract_version": self.provenance.contract_version,
            },
            "preprocessing": {
                "name": self.preprocessing.name,
                "parameters": _parameters_to_dict(self.preprocessing.parameters),
                "mapping_kind": self.preprocessing.mapping_kind,
                "face_index_map": list(self.preprocessing.face_index_map),
            },
            "background_policy": {
                "gingiva": GINGIVA,
                "unassigned": UNASSIGNED,
                "uncertain": UNCERTAIN,
            },
            "state": self.state.value,
            "reasons": list(self.reasons),
            "clinical_acceptance": False,
        }
        return payload


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_segmentation_contract(
    document: SegmentationContract,
    *,
    source_bytes: bytes | None = None,
) -> SegmentationContract:
    """Return a new document whose state is computed. The source bytes are only read."""

    reasons: set[str] = set()
    if document.schema != SCHEMA:
        reasons.add("schema_mismatch")
    if document.state not in {ContractState.REVIEW_REQUIRED, ContractState.BLOCKED}:
        reasons.add("state_invalid")
    _check_source(document, source_bytes, reasons)
    _check_counts_and_labels(document, source_bytes, reasons)
    _check_confidence(document, reasons)
    _check_provenance(document, reasons)
    _check_preprocessing(document, reasons)
    state = ContractState.BLOCKED if reasons else ContractState.REVIEW_REQUIRED
    return SegmentationContract(
        schema=document.schema,
        source_ref=document.source_ref,
        source_sha256=document.source_sha256,
        vertex_count=document.vertex_count,
        face_count=document.face_count,
        face_instance=document.face_instance,
        face_confidence=document.face_confidence,
        provenance=document.provenance,
        preprocessing=document.preprocessing,
        state=state,
        reasons=tuple(sorted(reasons)),
    )


def contract_without_weights(
    *,
    case_id: str,
    arch: str,
    storage_path: str,
    source_bytes: bytes,
    vertex_count: int,
    face_instance: tuple[int, ...],
) -> SegmentationContract:
    """A missing weight cannot become REVIEW_REQUIRED."""

    draft = _draft(
        case_id=case_id,
        arch=arch,
        storage_path=storage_path,
        source_sha256=sha256_bytes(source_bytes),
        vertex_count=vertex_count,
        face_instance=face_instance,
        face_confidence=None,
        weight_sha256="",
        mapping_kind="identity",
        face_index_map=tuple(range(len(face_instance))),
        parameters=(),
        name="identity",
    )
    return validate_segmentation_contract(draft, source_bytes=source_bytes)


def draft_contract(
    *,
    case_id: str,
    arch: str,
    storage_path: str,
    source_sha256: str,
    vertex_count: int,
    face_instance: tuple[int, ...],
    face_confidence: tuple[float, ...] | None = None,
    weight_sha256: str = "ab" * 32,
    engine_name: str = "contract-test",
    model_name: str = "synthetic",
    model_version: str = "0",
    mapping_kind: str = "identity",
    face_index_map: tuple[int, ...] | None = None,
    preprocessing_name: str = "identity",
    parameters: tuple[tuple[str, Any], ...] = (),
    schema: str = SCHEMA,
    state: ContractState = ContractState.REVIEW_REQUIRED,
) -> SegmentationContract:
    """Unchecked draft. Call ``validate_segmentation_contract`` before using it."""

    index_map = tuple(range(len(face_instance))) if face_index_map is None else face_index_map
    return _draft(
        case_id=case_id,
        arch=arch,
        storage_path=storage_path,
        source_sha256=source_sha256,
        vertex_count=vertex_count,
        face_instance=face_instance,
        face_confidence=face_confidence,
        weight_sha256=weight_sha256,
        mapping_kind=mapping_kind,
        face_index_map=index_map,
        parameters=parameters,
        name=preprocessing_name,
        engine_name=engine_name,
        model_name=model_name,
        model_version=model_version,
        schema=schema,
        state=state,
    )


def read_source_unchanged(path: Path) -> tuple[bytes, str]:
    """Read a scan and prove this function did not write it."""

    before = path.read_bytes()
    digest = sha256_bytes(before)
    after = path.read_bytes()
    if after != before:
        raise RuntimeError("source bytes changed while hashing")
    return after, digest


def _draft(
    *,
    case_id: str,
    arch: str,
    storage_path: str,
    source_sha256: str,
    vertex_count: int,
    face_instance: tuple[int, ...],
    face_confidence: tuple[float, ...] | None,
    weight_sha256: str,
    mapping_kind: str,
    face_index_map: tuple[int, ...],
    parameters: tuple[tuple[str, Any], ...],
    name: str,
    engine_name: str = "contract-test",
    model_name: str = "synthetic",
    model_version: str = "0",
    schema: str = SCHEMA,
    state: ContractState = ContractState.REVIEW_REQUIRED,
) -> SegmentationContract:
    return SegmentationContract(
        schema=schema,
        source_ref=SourceRef(case_id=case_id, arch=arch, storage_path=storage_path),
        source_sha256=source_sha256,
        vertex_count=vertex_count,
        face_count=len(face_instance),
        face_instance=face_instance,
        face_confidence=face_confidence,
        provenance=ModelProvenance(
            engine_name=engine_name,
            model_name=model_name,
            model_version=model_version,
            weight_sha256=weight_sha256,
            contract_version=SCHEMA,
        ),
        preprocessing=PreprocessingRecord(
            name=name,
            parameters=tuple(sorted(parameters, key=lambda item: item[0])),
            mapping_kind=mapping_kind,
            face_index_map=face_index_map,
        ),
        state=state,
        reasons=(),
    )


def _check_source(
    document: SegmentationContract, source_bytes: bytes | None, reasons: set[str]
) -> None:
    ref = document.source_ref
    if ref.arch not in {"upper", "lower"} or not ref.case_id or not ref.storage_path:
        reasons.add("source_ref_invalid")
    if len(document.source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in document.source_sha256
    ):
        reasons.add("source_hash_malformed")
    elif source_bytes is not None and sha256_bytes(source_bytes) != document.source_sha256:
        reasons.add("source_hash_mismatch")


def _check_counts_and_labels(
    document: SegmentationContract, source_bytes: bytes | None, reasons: set[str]
) -> None:
    if document.vertex_count < 3 or document.face_count < 1:
        reasons.add("vertex_count_invalid")
    if document.face_count != len(document.face_instance):
        reasons.add("face_count_mismatch")
    if source_bytes is not None:
        stl_faces = _binary_stl_face_count(source_bytes)
        if stl_faces is not None and stl_faces != document.face_count:
            reasons.add("stl_face_count_mismatch")
    for label in document.face_instance:
        if isinstance(label, bool) or not isinstance(label, int) or label < UNCERTAIN:
            reasons.add("label_invalid")
        elif label not in {GINGIVA, UNASSIGNED, UNCERTAIN} and label < 1:
            reasons.add("label_invalid")
    positives = sorted(
        {
            label
            for label in document.face_instance
            if isinstance(label, int) and not isinstance(label, bool) and label > 0
        }
    )
    if positives and positives != list(range(1, positives[-1] + 1)):
        reasons.add("instance_id_gap")


def _check_confidence(document: SegmentationContract, reasons: set[str]) -> None:
    if document.face_confidence is None:
        return
    if len(document.face_confidence) != document.face_count:
        reasons.add("confidence_length_mismatch")
        return
    for value in document.face_confidence:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            reasons.add("confidence_invalid")
        elif not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            reasons.add("confidence_invalid")


def _check_provenance(document: SegmentationContract, reasons: set[str]) -> None:
    provenance = document.provenance
    if (
        not provenance.engine_name
        or not provenance.model_name
        or not provenance.model_version
        or provenance.contract_version != SCHEMA
    ):
        reasons.add("provenance_incomplete")
    weight = provenance.weight_sha256
    if not weight:
        reasons.add("model_weight_missing")
    elif len(weight) != 64 or any(character not in "0123456789abcdef" for character in weight):
        reasons.add("model_weight_missing")


def _check_preprocessing(document: SegmentationContract, reasons: set[str]) -> None:
    record = document.preprocessing
    if not record.name or not _parameters_are_json(record.parameters):
        reasons.add("preprocessing_malformed")
    if record.mapping_kind not in EXACT_MAPPING_KINDS:
        reasons.add("mapping_not_exact")
        return
    index_map = record.face_index_map
    if record.mapping_kind == "identity" and index_map != tuple(range(document.face_count)):
        reasons.add("mapping_not_exact")
        return
    if record.mapping_kind == "exact_face_index" and not index_map:
        reasons.add("face_index_map_missing")
    seen: set[int] = set()
    for index in index_map:
        if isinstance(index, bool) or not isinstance(index, int):
            reasons.add("face_index_out_of_range")
            continue
        if index < 0 or index >= document.face_count:
            reasons.add("face_index_out_of_range")
        elif index in seen:
            reasons.add("duplicate_face_index")
        else:
            seen.add(index)
    if "face_index_out_of_range" in reasons or "duplicate_face_index" in reasons:
        return
    for face_index, label in enumerate(document.face_instance):
        if face_index not in seen and label != UNASSIGNED:
            reasons.add("unmapped_face_labeled")
            break


def _parameters_are_json(parameters: tuple[tuple[str, Any], ...]) -> bool:
    keys = [key for key, _ in parameters]
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        return False
    try:
        json.dumps(_parameters_to_dict(parameters), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return all(isinstance(key, str) and key for key, _ in parameters)


def _parameters_to_dict(parameters: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    return {key: value for key, value in parameters}


def _binary_stl_face_count(data: bytes) -> int | None:
    if len(data) < 84:
        return None
    count = int.from_bytes(data[80:84], "little")
    if 84 + count * 50 == len(data):
        return count
    return None


def assert_payload_has_no_fdi(payload: Mapping[str, Any]) -> None:
    """Serialization must not grow an FDI field under any name."""

    blob = json.dumps(payload, sort_keys=True).lower()
    if "fdi" in blob:
        raise ValueError("segmentation contract payload contains an FDI field")
