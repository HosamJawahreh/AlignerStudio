"""Deterministic source-triangle to TGNet corner-stream preprocessing."""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class ToothGroupNetworkInputError(ValueError):
    """The input mesh cannot be converted while preserving its triangle order."""


@dataclass(frozen=True)
class TriangleSourceMesh:
    path: Path
    source_sha256: str
    corners: np.ndarray  # (source_face_count, 3 corners, xyz), source coordinates
    mapping_method: str

    @property
    def face_count(self) -> int:
        return int(self.corners.shape[0])


def load_triangle_source_mesh(path: Path) -> TriangleSourceMesh:
    """Load triangles without welding/reordering and bind each to source face order.

    Binary and ASCII STL use their serialized triangle order directly. OBJ/PLY use
    trimesh with processing disabled; one input triangle becomes one model triangle.
    Polygonal formats rejected by the loader cannot claim an exact triangle mapping.
    """
    path = Path(path)
    if not path.is_file():
        raise ToothGroupNetworkInputError(f"Source mesh is missing: {path}")
    raw = path.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    if path.suffix.lower() == ".stl":
        corners, method = _load_stl_triangles(raw)
    else:
        corners, method = _load_indexed_triangles(path)
    if corners.ndim != 3 or corners.shape[1:] != (3, 3) or len(corners) == 0:
        raise ToothGroupNetworkInputError("Source mesh does not contain ordered triangles.")
    if not np.isfinite(corners).all():
        raise ToothGroupNetworkInputError("Source mesh contains non-finite coordinates.")
    return TriangleSourceMesh(path, source_sha, np.asarray(corners, dtype=np.float32), method)


def exact_source_face_subset_indices(
    source_corners: np.ndarray,
    prepared_corners: np.ndarray,
) -> np.ndarray:
    """Map unchanged prepared triangles; reject generated or ambiguous source faces."""
    source = np.asarray(source_corners, dtype=np.float32)
    prepared = np.asarray(prepared_corners, dtype=np.float32)
    if (
        source.ndim != 3
        or prepared.ndim != 3
        or source.shape[1:] != (3, 3)
        or prepared.shape[1:] != (3, 3)
        or not len(source)
        or not len(prepared)
        or len(prepared) > len(source)
        or not np.isfinite(source).all()
        or not np.isfinite(prepared).all()
    ):
        raise ToothGroupNetworkInputError("Prepared mesh is not a valid source-face subset.")
    if source.shape == prepared.shape and np.array_equal(source, prepared):
        return np.arange(len(source), dtype=np.int64)

    def key(triangle: np.ndarray) -> tuple[tuple[float, float, float], ...]:
        return tuple(sorted(tuple(float(value) for value in point) for point in triangle))

    source_ids: dict[tuple[tuple[float, float, float], ...], int] = {}
    ambiguous: set[tuple[tuple[float, float, float], ...]] = set()
    for face_id, triangle in enumerate(source):
        triangle_key = key(triangle)
        if triangle_key in source_ids:
            ambiguous.add(triangle_key)
        else:
            source_ids[triangle_key] = face_id

    mapped: list[int] = []
    seen: set[int] = set()
    for triangle in prepared:
        triangle_key = key(triangle)
        face_id = source_ids.get(triangle_key)
        if triangle_key in ambiguous or face_id is None or face_id in seen:
            raise ToothGroupNetworkInputError(
                "Prepared mesh contains generated, duplicated, or ambiguous source faces."
            )
        mapped.append(face_id)
        seen.add(face_id)
    return np.asarray(mapped, dtype=np.int64)


def _load_stl_triangles(raw: bytes) -> tuple[np.ndarray, str]:
    if len(raw) >= 84:
        count = struct.unpack_from("<I", raw, 80)[0]
        expected_bytes = 84 + 50 * count
        if count > 0 and expected_bytes == len(raw):
            record_dtype = np.dtype(
                [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
            )
            records = np.frombuffer(raw, dtype=record_dtype, count=count, offset=84)
            return records["vertices"].copy(), "binary_stl_triangle_record_order_corner_i_to_face_i"

    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ToothGroupNetworkInputError(
            "STL is neither a valid binary STL nor UTF-8 ASCII STL."
        ) from error
    vertex_rows: list[tuple[float, float, float]] = []
    for line in decoded.splitlines():
        match = re.match(r"\s*vertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s*$", line, re.IGNORECASE)
        if match:
            try:
                vertex_rows.append(tuple(float(value) for value in match.groups()))
            except ValueError as error:
                raise ToothGroupNetworkInputError("ASCII STL contains an invalid vertex.") from error
    if not vertex_rows or len(vertex_rows) % 3:
        raise ToothGroupNetworkInputError("ASCII STL triangle vertices are incomplete.")
    return np.asarray(vertex_rows, dtype=np.float32).reshape(-1, 3, 3), "ascii_stl_vertex_record_order_corner_i_to_face_i"


def _load_indexed_triangles(path: Path) -> tuple[np.ndarray, str]:
    try:
        import trimesh

        mesh = trimesh.load(path, force="mesh", process=False)
    except Exception as error:  # noqa: BLE001 - convert loader errors to a closed contract
        raise ToothGroupNetworkInputError(f"Could not read triangular source mesh: {error}") from error
    vertices = np.asarray(getattr(mesh, "vertices", ()), dtype=np.float32)
    faces = np.asarray(getattr(mesh, "faces", ()), dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or faces.ndim != 2 or faces.shape[1:] != (3,):
        raise ToothGroupNetworkInputError(
            "Source must load as a triangle mesh; ambiguous polygon triangulation is rejected."
        )
    if len(faces) == 0 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ToothGroupNetworkInputError("Source mesh has invalid triangle indices.")
    return vertices[faces], "trimesh_process_false_triangle_face_order_corner_i_to_face_i"


def canonicalize_corner_geometry(corners: np.ndarray) -> tuple[np.ndarray, dict]:
    """Use the verified challenge-frame construction without changing face order."""
    corners = np.asarray(corners, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] != (3, 3) or len(corners) < 100:
        raise ToothGroupNetworkInputError("Scan is too small or malformed for TGNet preprocessing.")
    centroids = corners.mean(axis=1)
    center = np.median(centroids, axis=0)
    _, _, axes = np.linalg.svd(centroids - center, full_matrices=False)
    gingival = axes[-1].copy()
    height = (centroids - center) @ gingival
    median = np.median(height)
    if (np.percentile(height, 97) - median) < (median - np.percentile(height, 3)):
        gingival *= -1.0
    x_axis = axes[0]
    y_axis = np.cross(gingival, x_axis)
    y_norm = np.linalg.norm(y_axis)
    if not np.isfinite(y_norm) or y_norm < 1e-10:
        raise ToothGroupNetworkInputError("Could not establish a stable dental arch orientation.")
    y_axis /= y_norm
    crown = -gingival
    local = centroids - center
    crown_height = local @ crown
    radius = np.hypot(local @ x_axis, local @ y_axis)
    high = crown_height >= np.percentile(crown_height, 70)
    high_radii = radius[high]
    if not len(high_radii):
        raise ToothGroupNetworkInputError("Could not locate crown-side points for model orientation.")
    anterior = high & (radius <= np.percentile(high_radii, 25))
    if int(anterior.sum()) < 3:
        raise ToothGroupNetworkInputError("Could not establish anterior direction for model orientation.")
    front = centroids[anterior].mean(axis=0) - center
    front -= crown * float(front @ crown)
    front_norm = np.linalg.norm(front)
    if not np.isfinite(front_norm) or front_norm < 1e-10:
        raise ToothGroupNetworkInputError("Could not establish a stable anterior direction.")
    front /= front_norm
    back = -front
    right = np.cross(back, crown)
    right_norm = np.linalg.norm(right)
    if not np.isfinite(right_norm) or right_norm < 1e-10:
        raise ToothGroupNetworkInputError("Could not establish a stable right direction.")
    right /= right_norm
    back = np.cross(crown, right)
    flat_corners = corners.reshape(-1, 3)
    positioned = np.column_stack((flat_corners @ right, flat_corners @ back, flat_corners @ crown))
    if not np.isfinite(positioned).all():
        raise ToothGroupNetworkInputError("TGNet pose transformation produced invalid coordinates.")
    # Keep float64 through the six-decimal OBJ write. This reproduces the verified
    # challenge preparation bytes exactly and avoids rounding-boundary drift.
    return positioned, {
        "method": "verified_tgnet_challenge_frame_pca_crown_front_v1",
        "center": center.tolist(),
        "right": right.tolist(),
        "back": back.tolist(),
        "crown": crown.tolist(),
        "coordinate_unit": "input_mesh_unit_unverified; model normalization follows official pipeline",
        "preserves_source_triangle_order": True,
    }


def write_corner_obj(path: Path, positioned_corners: np.ndarray, face_count: int) -> None:
    """Write one OBJ vertex per original triangle corner in immutable face order."""
    positioned_corners = np.asarray(positioned_corners)
    if positioned_corners.shape != (face_count * 3, 3):
        raise ToothGroupNetworkInputError("Prepared corner count does not match source triangles.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for point in positioned_corners:
            # The challenge preparation used six decimals; preserve that exact input contract.
            handle.write(f"v {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
        for face_index in range(face_count):
            base = face_index * 3 + 1
            handle.write(f"f {base} {base + 1} {base + 2}\n")

