"""
Materialize current-case reconstruction source from uploads + segmentation labels.

Never opens the global fixture STL directory as the reconstruction mesh input.
Fixture JSON labels may be used ONLY when upload correspondence is proven
(byte-identical or ordered triangle-vertex correspondence to a known artifact member).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh

from adapters.toothinstancenet.fixture import ARTIFACT_ID, ToothInstanceNetFixtureError, _load_indexed_stl


class CaseSourceError(ValueError):
    """Fail-closed case reconstruction source errors."""


def _load_case_stl_vertices_faces(
    path: Path,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Load indexed STL vertices/faces; binary preferred, ASCII via trimesh fallback."""
    try:
        return _load_indexed_stl(path)
    except ToothInstanceNetFixtureError:
        mesh = trimesh.load(path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise CaseSourceError(f"Unreadable case STL: {path.name}") from None
        verts = [tuple(map(float, row)) for row in mesh.vertices.tolist()]
        faces = [tuple(map(int, row)) for row in mesh.faces.tolist()]
        return verts, faces


@dataclass(frozen=True)
class CaseSourceArch:
    arch: str
    stl_path: str
    labels_path: str
    source_mesh_sha256: str
    label_source: str
    vertex_count: int
    tooth_label_count: int
    gingiva_label_count: int


@dataclass(frozen=True)
class CaseSourceMaterialization:
    case_id: str
    source_root: str
    arches: tuple[CaseSourceArch, ...]
    clinical_truth_unchanged: bool = True
    truth_class: str = "DERIVED_GEOMETRY_INPUT"
    fixture_stl_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_instances_json(path: Path, instances: np.ndarray) -> None:
    labels = instances.astype(np.int64).tolist()
    path.write_text(
        json.dumps({"instances": labels, "labels": labels}, separators=(",", ":")),
        encoding="utf-8",
    )


def _paint_labels_from_tooth_meshes(
    source_vertices: np.ndarray,
    tooth_meshes: list[dict[str, Any]],
    *,
    max_distance: float = 0.75,
) -> np.ndarray:
    """Nearest-vertex paint of instance ids onto the immutable source mesh."""
    from scipy.spatial import cKDTree

    labels = np.full(len(source_vertices), -1, dtype=np.int64)
    if not tooth_meshes:
        raise CaseSourceError("No tooth meshes available to paint segmentation labels.")
    tree = cKDTree(source_vertices)
    for tooth in tooth_meshes:
        instance_id = tooth.get("instance_id")
        if instance_id is None:
            instance_id = tooth.get("instanceId")
        verts = tooth.get("vertices") or tooth.get("mesh_vertices")
        if instance_id is None or not verts:
            continue
        points = np.asarray(verts, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            continue
        distances, indices = tree.query(points, k=1)
        keep = np.asarray(distances, dtype=np.float64) <= float(max_distance)
        if not np.any(keep):
            continue
        labels[np.asarray(indices, dtype=np.int64)[keep]] = int(instance_id)
    if not np.any(labels >= 0):
        raise CaseSourceError("Painted segmentation labels covered zero source vertices.")
    return labels


def _labels_from_artifact_member(
    *,
    artifact_root: Path,
    arch: str,
    source_sha: str,
) -> np.ndarray | None:
    """Return fixture labels only when the case STL SHA matches the artifact member."""
    sums = artifact_root / "SHA256SUMS.txt"
    if not sums.is_file():
        return None
    expected: str | None = None
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].endswith(f"{arch}.stl"):
            expected = parts[0]
            break
    if expected is None or expected != source_sha:
        return None
    payload = json.loads((artifact_root / f"{arch}.json").read_text(encoding="utf-8"))
    instances = np.asarray(payload["instances"], dtype=np.int64)
    return instances


def materialize_case_reconstruction_source(
    *,
    case_id: str,
    output_root: Path,
    arch_uploads: dict[str, Path],
    tooth_meshes_by_arch: dict[str, list[dict[str, Any]]] | None = None,
    persisted_labels_by_arch: dict[str, Path] | None = None,
    artifact_label_root: Path | None = None,
) -> CaseSourceMaterialization:
    """
    Build a reconstruction source directory from CURRENT case uploads.

    The output root contains:
      {arch}.stl   — bytes copied from the case upload (never from fixture STL)
      {arch}.json  — per-vertex instance labels for source-face reconstruction
      provenance.json
    """
    if not arch_uploads:
        raise CaseSourceError("No arch uploads provided for reconstruction source.")
    source_root = Path(output_root)
    source_root.mkdir(parents=True, exist_ok=True)
    tooth_meshes_by_arch = tooth_meshes_by_arch or {}
    persisted_labels_by_arch = persisted_labels_by_arch or {}
    arches: list[CaseSourceArch] = []

    for arch, upload_path in sorted(arch_uploads.items()):
        upload = Path(upload_path)
        if not upload.is_file():
            raise CaseSourceError(f"Missing uploaded mesh for arch '{arch}': {upload}")
        vertices, faces = _load_case_stl_vertices_faces(upload)
        verts = np.asarray(vertices, dtype=np.float64)
        source_sha = _sha256_file(upload)
        dest_stl = source_root / f"{arch}.stl"
        shutil.copy2(upload, dest_stl)
        # Re-hash destination to prove fixture STL was not used.
        dest_sha = _sha256_file(dest_stl)
        if dest_sha != source_sha:
            raise CaseSourceError(f"Case STL copy integrity failed for arch '{arch}'.")

        labels: np.ndarray | None = None
        label_source = ""
        persisted = persisted_labels_by_arch.get(arch)
        if persisted and Path(persisted).is_file():
            payload = json.loads(Path(persisted).read_text(encoding="utf-8"))
            labels = np.asarray(payload["instances"], dtype=np.int64)
            label_source = "case_persisted_vertex_labels"
        if labels is None and artifact_label_root is not None:
            labels = _labels_from_artifact_member(
                artifact_root=Path(artifact_label_root),
                arch=arch,
                source_sha=source_sha,
            )
            if labels is not None:
                label_source = f"artifact_labels_bound_by_sha:{ARTIFACT_ID}"
        if labels is None:
            meshes = tooth_meshes_by_arch.get(arch) or []
            labels = _paint_labels_from_tooth_meshes(verts, meshes)
            label_source = "painted_from_tooth_instance_meshes"
        if len(labels) != len(verts):
            raise CaseSourceError(
                f"Label/vertex mismatch for arch '{arch}': labels={len(labels)} verts={len(verts)}"
            )

        labels_path = source_root / f"{arch}.json"
        _write_instances_json(labels_path, labels)
        arches.append(
            CaseSourceArch(
                arch=arch,
                stl_path=str(dest_stl),
                labels_path=str(labels_path),
                source_mesh_sha256=source_sha,
                label_source=label_source,
                vertex_count=int(len(verts)),
                tooth_label_count=int(np.count_nonzero(labels >= 0)),
                gingiva_label_count=int(np.count_nonzero(labels < 0)),
            )
        )

    materialization = CaseSourceMaterialization(
        case_id=case_id,
        source_root=str(source_root),
        arches=tuple(arches),
        fixture_stl_used=False,
    )
    (source_root / "provenance.json").write_text(
        json.dumps(materialization.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return materialization


def labels_from_artifact_member_if_sha_matches(
    *,
    artifact_root: Path,
    arch: str,
    source_sha: str,
) -> np.ndarray | None:
    """Public wrapper: fixture labels only when upload SHA matches artifact member."""
    return _labels_from_artifact_member(
        artifact_root=artifact_root,
        arch=arch,
        source_sha=source_sha,
    )


def sha256_file(path: Path) -> str:
    return _sha256_file(path)


def fingerprint_mesh(
    vertices: Sequence[tuple[float, float, float]] | np.ndarray,
    faces: Sequence[tuple[int, int, int]] | np.ndarray,
) -> str:
    """Stable fingerprint for proving presentation geometry ≠ raw source."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1)
    blob = np.concatenate([verts.round(4), tris.astype(np.float64)]).tobytes()
    return hashlib.sha256(blob).hexdigest()


def load_source_mesh_fingerprint(stl_path: Path) -> str:
    vertices, faces = _load_indexed_stl(stl_path)
    return fingerprint_mesh(vertices, faces)
