"""Screen 3 crown geometry: the bound Screen 2 run read and a content-addressed snapshot store.

Crowns come only from the segmentation run artifact Screen 2 acceptance is bound to
(``<arch>.run.json.gz``); its bytes must hash to the binding before anything is read.
Nothing is re-segmented or modified: vertices are the run's float32-exact values and
faces its indices. Each crown is snapshotted once as
``<root>/<crown_binding_sha256>.bin`` and re-verified by hash on every load, so Stage 0
stays immutable even if Screen 2 artifacts are later superseded.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from domain.tooth_pose.canonical import (
    CanonicalError,
    canonical_json,
    crown_binding_sha256,
    tooth_sort_key,
)

SNAPSHOT_MAGIC = b"ASCROWN1"
SNAPSHOT_SCHEMA = "screen3-crown-snapshot/1"
RUN_SCHEMA = "screen2_segmentation_run/v1"
RUN_SCHEMA_V2 = "screen2_segmentation_run/v2"
UNITS = "mm"


class CrownError(Exception):
    def __init__(self, code: str, detail: str = "", **extra: Any) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
        self.extra = extra


@dataclass(frozen=True)
class CrownSnapshot:
    """Immutable crown geometry in case source space S (mm), with its binding hash."""

    tooth_ref: str
    crown_binding_sha256: str
    vertices: np.ndarray
    faces: np.ndarray
    units: str = UNITS

    @property
    def arch(self) -> str:
        return self.tooth_ref.split(":", 1)[0]

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _frozen(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def crown_arrays(tooth_ref: str, vertices: Any, faces: Any) -> tuple[np.ndarray, np.ndarray, str]:
    """Validate one crown exactly as given and return read-only arrays and its binding hash."""
    try:
        points = np.array(vertices, dtype=np.float64)
        triangles = np.array(faces, dtype=np.int64)
        digest = crown_binding_sha256(tooth_ref, points, triangles)
    except (CanonicalError, TypeError, ValueError) as exc:
        code = exc.args[0] if isinstance(exc, CanonicalError) else "crown_invalid"
        raise CrownError("crown_invalid", str(code), tooth_ref=tooth_ref) from exc
    return _frozen(points), _frozen(triangles), digest


def planning_tooth_ref(tooth_ref: Any, arch: str) -> str:
    """Translate persisted Screen 2 IDs into Screen 3's canonical ref format.

    Screen 2 model records may use ``tgnet:upper:instance:4``; older pipeline
    records already use ``upper:instance:4``. The original run remains untouched.
    """
    if not isinstance(tooth_ref, str):
        raise CrownError("run_artifact_unreadable", "tooth_ref", arch=arch)
    prefix = f"tgnet:{arch}:instance:"
    plain_prefix = f"{arch}:instance:"
    if tooth_ref.startswith(prefix):
        instance = tooth_ref[len(prefix) :]
    elif tooth_ref.startswith(plain_prefix):
        instance = tooth_ref[len(plain_prefix) :]
    else:
        raise CrownError("run_artifact_unreadable", "tooth_ref", arch=arch)
    if not instance.isdigit() or (len(instance) > 1 and instance.startswith("0")):
        raise CrownError("run_artifact_unreadable", "tooth_ref", arch=arch)
    return f"{arch}:instance:{instance}"


@dataclass(frozen=True)
class BoundRun:
    """Verified run artifact of one arch: crowns plus the raw instances (read only)."""

    arch: str
    segmentation_artifact_sha256: str
    crowns: Mapping[str, CrownSnapshot]
    instances: tuple[Mapping[str, Any], ...]
    source_scan_sha256: str


def bind_run_bytes(
    raw: bytes, *, arch: str, segmentation_artifact_sha256: str, source_scan_sha256: str | None
) -> BoundRun:
    """Verify one run's bytes once, then its crowns. The source check is enforced when given."""
    if hashlib.sha256(raw).hexdigest() != segmentation_artifact_sha256:
        raise CrownError(
            "binding_mismatch",
            "run artifact changed",
            arch=arch,
            key="segmentation_artifact_sha256",
        )
    try:
        record = json.loads(gzip.decompress(raw))
    except (OSError, ValueError) as exc:
        raise CrownError("run_artifact_unreadable", arch=arch) from exc
    if not isinstance(record, dict):
        raise CrownError("run_artifact_unreadable", "schema", arch=arch)
    recorded = record.get("source_mesh_sha256")
    if not isinstance(recorded, str) or (source_scan_sha256 is not None and recorded != source_scan_sha256):
        raise CrownError("binding_mismatch", "run source scan", arch=arch, key="source_scan_sha256")
    return _crowns_from_record(
        record,
        arch=arch,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        source_scan_sha256=recorded,
    )


def read_bound_run(
    path: Path, *, arch: str, segmentation_artifact_sha256: str, source_scan_sha256: str
) -> BoundRun:
    """Crowns of one arch from the bound run artifact, after verifying its bytes and source."""
    if not path.is_file():
        raise CrownError(
            "binding_mismatch",
            "run artifact missing",
            arch=arch,
            key="segmentation_artifact_sha256",
        )
    return bind_run_bytes(
        path.read_bytes(),
        arch=arch,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        source_scan_sha256=source_scan_sha256,
    )


def _crowns_from_record(
    record: Any, *, arch: str, segmentation_artifact_sha256: str, source_scan_sha256: str
) -> BoundRun:
    if not isinstance(record, dict) or record.get("schema") not in {RUN_SCHEMA, RUN_SCHEMA_V2}:
        raise CrownError("run_artifact_unreadable", "schema", arch=arch)
    if record.get("arch") != arch or record.get("state") != "ready":
        raise CrownError("run_artifact_unreadable", "arch or state", arch=arch)
    instances = (record.get("result") or {}).get("tooth_instances") or []
    if record.get("schema") == RUN_SCHEMA_V2:
        from engines.segmentation.keep_all_crowns import representation_errors

        mismatches = representation_errors(instances, record.get("crown_representation"))
        if mismatches:
            raise CrownError(
                "run_artifact_unreadable",
                mismatches[0]["code"],
                arch=arch,
                crown_representation=RUN_SCHEMA_V2,
            )
    crowns: dict[str, CrownSnapshot] = {}
    normalized_instances: list[Mapping[str, Any]] = []
    for item in instances:
        source_ref = item.get("tooth_ref") if isinstance(item, dict) else None
        ref = planning_tooth_ref(source_ref, arch)
        if ref in crowns:
            raise CrownError("run_artifact_unreadable", "tooth_ref", arch=arch)
        vertices, faces, digest = crown_arrays(ref, item.get("vertices"), item.get("faces"))
        crowns[ref] = CrownSnapshot(ref, digest, vertices, faces)
        normalized_instances.append({**item, "source_tooth_ref": source_ref, "tooth_ref": ref})
    if not crowns:
        raise CrownError("run_artifact_unreadable", "no crowns", arch=arch)
    return BoundRun(
        arch=arch,
        segmentation_artifact_sha256=segmentation_artifact_sha256,
        crowns=dict(sorted(crowns.items(), key=lambda pair: tooth_sort_key(pair[0]))),
        instances=tuple(normalized_instances),
        source_scan_sha256=source_scan_sha256,
    )


def _encode(snapshot: CrownSnapshot) -> bytes:
    header = canonical_json(
        {
            "schema": SNAPSHOT_SCHEMA,
            "tooth_ref": snapshot.tooth_ref,
            "crown_binding_sha256": snapshot.crown_binding_sha256,
            "units": snapshot.units,
            "vertex_count": snapshot.vertex_count,
            "face_count": snapshot.face_count,
        }
    )
    return b"".join(
        (
            SNAPSHOT_MAGIC,
            struct.pack("<I", len(header)),
            header,
            np.ascontiguousarray(snapshot.vertices.astype("<f4")).tobytes(),
            np.ascontiguousarray(snapshot.faces.astype("<u4")).tobytes(),
        )
    )


def _decode(data: bytes, expected_sha256: str) -> CrownSnapshot:
    if data[:8] != SNAPSHOT_MAGIC or len(data) < 12:
        raise CrownError("crown_snapshot_invalid", "magic", crown_binding_sha256=expected_sha256)
    (size,) = struct.unpack("<I", data[8:12])
    try:
        header = json.loads(data[12 : 12 + size])
    except ValueError as exc:
        raise CrownError(
            "crown_snapshot_invalid", "header", crown_binding_sha256=expected_sha256
        ) from exc
    if (
        not isinstance(header, dict)
        or header.get("schema") != SNAPSHOT_SCHEMA
        or header.get("units") != UNITS
        or header.get("crown_binding_sha256") != expected_sha256
    ):
        raise CrownError("crown_snapshot_invalid", "header", crown_binding_sha256=expected_sha256)
    n, m = int(header["vertex_count"]), int(header["face_count"])
    body = data[12 + size :]
    if len(body) != 12 * n + 12 * m:
        raise CrownError("crown_snapshot_invalid", "size", crown_binding_sha256=expected_sha256)
    vertices = np.frombuffer(body[: 12 * n], dtype="<f4").reshape(n, 3).astype(np.float64)
    faces = np.frombuffer(body[12 * n :], dtype="<u4").reshape(m, 3).astype(np.int64)
    ref = header["tooth_ref"]
    try:
        digest = crown_binding_sha256(ref, vertices, faces)
    except CanonicalError as exc:
        raise CrownError(
            "crown_snapshot_invalid", "geometry", crown_binding_sha256=expected_sha256
        ) from exc
    if digest != expected_sha256:
        raise CrownError("crown_snapshot_invalid", "hash", crown_binding_sha256=expected_sha256)
    return CrownSnapshot(ref, digest, _frozen(vertices), _frozen(faces))


class CrownStore:
    """Content-addressed, write-once crown snapshots under one directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, crown_sha256: str) -> Path:
        if len(crown_sha256) != 64 or not set(crown_sha256) <= set("0123456789abcdef"):
            raise CrownError("crown_snapshot_invalid", "hash", crown_binding_sha256=crown_sha256)
        return self.root / f"{crown_sha256}.bin"

    def put(self, snapshot: CrownSnapshot) -> str:
        """Write the snapshot once; an existing file must be exactly the expected bytes."""
        _, _, digest = crown_arrays(snapshot.tooth_ref, snapshot.vertices, snapshot.faces)
        if digest != snapshot.crown_binding_sha256:
            raise CrownError("crown_invalid", "hash", tooth_ref=snapshot.tooth_ref)
        data = _encode(snapshot)
        path = self.path(digest)
        if path.is_file():
            if path.read_bytes() != data:
                raise CrownError(
                    "crown_snapshot_invalid",
                    "existing snapshot differs",
                    crown_binding_sha256=digest,
                )
            return digest
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        return digest

    def put_all(self, snapshots: Mapping[str, CrownSnapshot]) -> dict[str, str]:
        ordered = sorted(snapshots.items(), key=lambda pair: tooth_sort_key(pair[0]))
        return {ref: self.put(snapshot) for ref, snapshot in ordered}

    def load(self, crown_sha256: str) -> CrownSnapshot:
        path = self.path(crown_sha256)
        if not path.is_file():
            raise CrownError("crown_snapshot_missing", crown_binding_sha256=crown_sha256)
        return _decode(path.read_bytes(), crown_sha256)

    def verify(self, crown_sha256: str, tooth_ref: str | None = None) -> bool:
        try:
            snapshot = self.load(crown_sha256)
        except CrownError:
            return False
        return tooth_ref is None or snapshot.tooth_ref == tooth_ref
