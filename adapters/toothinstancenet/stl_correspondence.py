"""Deterministic STL geometry correspondence for verified-artifact binding.

This module proves that an uploaded binary STL and a verified artifact-member STL
share identical triangle-vertex geometry (float32, ordered). It does not accept
"similar" meshes, resampled meshes, or re-indexed topology without an exact proof.

Proven correspondence method
----------------------------
Name: binary_stl_triangle_vertices_f32_ordered_exact
Version: v1

Proof:
1. Parse both files as binary STL (80-byte header + uint32 triangle count + 50-byte records).
2. Extract per-triangle vertex coordinates as float32 (9 floats / triangle).
3. Require identical triangle counts and bit-exact equality of the ordered vertex arrays.

Ignored by design (serialization-only fields):
- 80-byte STL header text
- per-triangle normals
Normals are not geometry identity; MeshMixer and other exporters routinely rewrite them
while leaving triangle vertices unchanged.

Fail closed on any parse error, count mismatch, or vertex-bit mismatch.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CORRESPONDENCE_METHOD = "binary_stl_triangle_vertices_f32_ordered_exact"
CORRESPONDENCE_VERSION = "v1"


class StlCorrespondenceError(ValueError):
    """Raised when binary-STL geometry correspondence cannot be proven."""


@dataclass(frozen=True)
class StlCorrespondenceProof:
    method: str
    version: str
    source_sha256: str
    artifact_member_sha256: str
    triangle_count: int
    vertices_f32_ordered_sha256: str
    byte_identical: bool

    def payload(self) -> dict:
        return asdict(self)

    def note(self) -> str:
        return (
            f"correspondence_method={self.method}; correspondence_version={self.version}; "
            f"source_sha256={self.source_sha256}; "
            f"artifact_member_sha256={self.artifact_member_sha256}; "
            f"triangle_count={self.triangle_count}; "
            f"vertices_f32_ordered_sha256={self.vertices_f32_ordered_sha256}; "
            f"byte_identical={str(self.byte_identical).lower()}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_stl_triangle_vertices_f32(path: Path) -> np.ndarray:
    """Return (n_triangles, 3, 3) float32 vertex array from a binary STL."""
    data = path.read_bytes()
    if len(data) < 84:
        raise StlCorrespondenceError(f"STL too small for binary header: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + triangle_count * 50
    if len(data) < expected:
        raise StlCorrespondenceError(
            f"STL truncated for declared triangle count {triangle_count}: {path}"
        )
    if triangle_count == 0:
        raise StlCorrespondenceError(f"STL has zero triangles: {path}")
    raw = np.frombuffer(data, dtype=np.uint8, count=triangle_count * 50, offset=84).reshape(
        triangle_count, 50
    )
    # 12 bytes normal + 36 bytes vertices; copy before view to satisfy alignment.
    floats = raw[:, :48].copy().view("<f4").reshape(triangle_count, 12)
    return np.ascontiguousarray(floats[:, 3:12].reshape(triangle_count, 3, 3))


def vertices_f32_ordered_sha256(vertices: np.ndarray) -> str:
    payload = np.ascontiguousarray(vertices, dtype=np.float32).tobytes()
    return hashlib.sha256(payload).hexdigest()


def prove_binary_stl_triangle_vertex_correspondence(
    source_mesh_path: str | Path,
    artifact_member_path: str | Path,
    *,
    artifact_member_sha256: str | None = None,
) -> StlCorrespondenceProof:
    """Prove ordered float32 triangle-vertex identity between upload and artifact member.

    Records both SHAs. Never mutates either file. Never substitutes geometry.
    """
    source = Path(source_mesh_path)
    artifact = Path(artifact_member_path)
    if not source.is_file():
        raise StlCorrespondenceError(f"Source mesh missing: {source}")
    if not artifact.is_file():
        raise StlCorrespondenceError(f"Artifact member mesh missing: {artifact}")

    source_sha = _sha256_file(source)
    artifact_sha = artifact_member_sha256 or _sha256_file(artifact)
    if artifact_member_sha256 is not None and _sha256_file(artifact) != artifact_member_sha256:
        raise StlCorrespondenceError(
            f"Artifact member SHA-256 mismatch for {artifact.name}: "
            f"on_disk={_sha256_file(artifact)} expected={artifact_member_sha256}"
        )

    if source_sha == artifact_sha:
        vertices = binary_stl_triangle_vertices_f32(artifact)
        return StlCorrespondenceProof(
            method=CORRESPONDENCE_METHOD,
            version=CORRESPONDENCE_VERSION,
            source_sha256=source_sha,
            artifact_member_sha256=artifact_sha,
            triangle_count=int(vertices.shape[0]),
            vertices_f32_ordered_sha256=vertices_f32_ordered_sha256(vertices),
            byte_identical=True,
        )

    source_vertices = binary_stl_triangle_vertices_f32(source)
    artifact_vertices = binary_stl_triangle_vertices_f32(artifact)
    if source_vertices.shape != artifact_vertices.shape:
        raise StlCorrespondenceError(
            f"Triangle/vertex shape mismatch for {artifact.name}: "
            f"source={source_vertices.shape} artifact={artifact_vertices.shape}. "
            f"source_sha256={source_sha} artifact_member_sha256={artifact_sha}."
        )
    if not np.array_equal(source_vertices, artifact_vertices):
        raise StlCorrespondenceError(
            f"Ordered float32 triangle vertices are not bit-identical for {artifact.name}. "
            f"source_sha256={source_sha} artifact_member_sha256={artifact_sha}. "
            "Fail closed: serialization-different meshes are accepted only when "
            f"{CORRESPONDENCE_METHOD} {CORRESPONDENCE_VERSION} proves exact vertex identity."
        )
    return StlCorrespondenceProof(
        method=CORRESPONDENCE_METHOD,
        version=CORRESPONDENCE_VERSION,
        source_sha256=source_sha,
        artifact_member_sha256=artifact_sha,
        triangle_count=int(source_vertices.shape[0]),
        vertices_f32_ordered_sha256=vertices_f32_ordered_sha256(source_vertices),
        byte_identical=False,
    )
