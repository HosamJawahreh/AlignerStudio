"""
Candidate A — source-face extraction with explicit triangle classification.

PRESERVES patient scan triangles (unanimous + optional mixed handling).
PRESENTATION_ONLY cleanup does not mutate clinical segmentation records.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import trimesh


class FaceClass(str, Enum):
    TOOTH = "tooth"
    GINGIVA = "gingiva"
    MIXED = "mixed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ClassifiedArch:
    vertices: np.ndarray
    faces: np.ndarray
    vertex_instances: np.ndarray
    face_classes: np.ndarray
    face_instance: np.ndarray  # -2 mixed/unknown, -1 gingiva, >=0 tooth instance


@dataclass(frozen=True)
class SourceFaceTooth:
    instance_id: int
    tooth_ref: str
    arch: str
    vertices: np.ndarray
    faces: np.ndarray
    source_vertex_indices: np.ndarray
    source_face_indices: np.ndarray
    mixed_face_count: int
    removed_component_triangles: int


def classify_source_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
) -> ClassifiedArch:
    """Classify every source triangle: tooth / gingiva / mixed / unknown."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    labels = np.asarray(vertex_instances, dtype=np.int64)
    if len(labels) != len(verts):
        raise ValueError("vertex_instances length must match vertices")

    corner = labels[tris]
    face_classes = np.empty(len(tris), dtype=object)
    face_instance = np.full(len(tris), -2, dtype=np.int64)

    for index, trio in enumerate(corner):
        unique = {int(value) for value in trio.tolist()}
        if len(unique) == 1:
            value = next(iter(unique))
            if value == -1:
                face_classes[index] = FaceClass.GINGIVA.value
                face_instance[index] = -1
            elif value >= 0:
                face_classes[index] = FaceClass.TOOTH.value
                face_instance[index] = value
            else:
                face_classes[index] = FaceClass.UNKNOWN.value
        else:
            # Mixed labels: tooth/tooth or tooth/gingiva boundary.
            face_classes[index] = FaceClass.MIXED.value

    return ClassifiedArch(
        vertices=verts,
        faces=tris,
        vertex_instances=labels,
        face_classes=face_classes,
        face_instance=face_instance,
    )


def _extract_submesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(face_indices) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    selected = faces[face_indices]
    used = np.unique(selected.reshape(-1))
    lookup = {int(vertex): local for local, vertex in enumerate(used.tolist())}
    local_faces = np.asarray(
        [[lookup[int(a)], lookup[int(b)], lookup[int(c)]] for a, b, c in selected],
        dtype=np.int64,
    )
    return vertices[used], local_faces, used


def _drop_tiny_components(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_triangles: int = 40,
) -> tuple[np.ndarray, np.ndarray, int]:
    if len(faces) == 0:
        return vertices, faces, 0
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return vertices, faces, 0
    parts = sorted(parts, key=lambda part: len(part.faces), reverse=True)
    keep = [parts[0]]
    removed = 0
    for part in parts[1:]:
        if len(part.faces) >= min_triangles and len(part.faces) >= len(parts[0].faces) // 20:
            keep.append(part)
        else:
            removed += int(len(part.faces))
    if len(keep) == 1:
        return np.asarray(keep[0].vertices), np.asarray(keep[0].faces, dtype=np.int64), removed
    merged = trimesh.util.concatenate(keep)
    return np.asarray(merged.vertices), np.asarray(merged.faces, dtype=np.int64), removed


def reconstruct_source_faces(
    *,
    arch: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_instances: np.ndarray,
    include_mixed_as_nearest: bool = True,
    min_component_triangles: int = 40,
) -> tuple[list[SourceFaceTooth], ClassifiedArch]:
    """
    Candidate A: retain high-confidence same-instance source faces.

    Mixed faces: optionally assign to the majority tooth label among the three
    corners when two corners agree; otherwise drop (explicit boundary handling).
    """
    classified = classify_source_faces(vertices, faces, vertex_instances)
    instance_ids = sorted({int(value) for value in vertex_instances.tolist() if value >= 0})
    teeth: list[SourceFaceTooth] = []

    for instance_id in instance_ids:
        face_indices = np.flatnonzero(classified.face_instance == instance_id).tolist()
        mixed_kept = 0
        if include_mixed_as_nearest:
            for face_index, face_class in enumerate(classified.face_classes):
                if face_class != FaceClass.MIXED.value:
                    continue
                trio = classified.vertex_instances[classified.faces[face_index]]
                values, counts = np.unique(trio, return_counts=True)
                # Majority tooth label with count >= 2.
                ranked = sorted(
                    ((int(value), int(count)) for value, count in zip(values, counts, strict=True)),
                    key=lambda item: item[1],
                    reverse=True,
                )
                for value_i, count in ranked:
                    if value_i == instance_id and count >= 2:
                        face_indices.append(face_index)
                        mixed_kept += 1
                        break
        face_indices_arr = np.unique(np.asarray(face_indices, dtype=np.int64))
        local_vertices, local_faces, source_vertex_indices = _extract_submesh(
            classified.vertices,
            classified.faces,
            face_indices_arr,
        )
        cleaned_v, cleaned_f, removed = _drop_tiny_components(
            local_vertices,
            local_faces,
            min_triangles=min_component_triangles,
        )
        teeth.append(
            SourceFaceTooth(
                instance_id=instance_id,
                tooth_ref=f"{arch}:instance:{instance_id}",
                arch=arch,
                vertices=cleaned_v,
                faces=cleaned_f,
                source_vertex_indices=source_vertex_indices,
                source_face_indices=face_indices_arr,
                mixed_face_count=mixed_kept,
                removed_component_triangles=removed,
            )
        )
    return teeth, classified


def extract_source_gingiva(
    classified: ClassifiedArch,
    *,
    min_component_triangles: int = 80,
    mode: str = "non_tooth_source",
    tooth_claimed_face_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | str | float]]:
    """
    Recover observed gingiva from source triangles.

    Modes:
      - unanimous: only faces with all corners labeled gingiva (-1)
      - non_tooth_source: remove unanimous tooth faces; keep gingiva + mixed source faces
        (preferred — restores connectivity lost when mixed faces were tooth-only)
      - remainder_after_tooth: faces not claimed by tooth extraction (no overlap)

    Never invents gum tissue. All retained triangles are source scan triangles.
    """
    face_classes = classified.face_classes
    unanimous_gingiva = classified.face_instance == -1
    unanimous_tooth = face_classes == FaceClass.TOOTH.value
    mixed = face_classes == FaceClass.MIXED.value
    corner = classified.vertex_instances[classified.faces]
    mixed_has_gingiva = np.zeros(len(classified.faces), dtype=bool)
    for index in np.flatnonzero(mixed):
        if -1 in set(int(value) for value in corner[index].tolist()):
            mixed_has_gingiva[index] = True

    if mode == "unanimous":
        keep = unanimous_gingiva
        classification = "OBSERVED_SOURCE_GINGIVA"
    elif mode == "remainder_after_tooth":
        claimed = np.zeros(len(classified.faces), dtype=bool)
        if tooth_claimed_face_indices is not None and len(tooth_claimed_face_indices):
            claimed[np.asarray(tooth_claimed_face_indices, dtype=np.int64)] = True
        keep = ~claimed
        classification = "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA"
    else:
        # non_tooth_source — remove unanimous tooth regions; keep all other source faces.
        keep = ~unanimous_tooth
        classification = "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA"

    face_indices = np.flatnonzero(keep)
    stats: dict[str, int | str | float] = {
        "mode": mode,
        "classification": classification,
        "gingiva_faces_unanimous": int(np.count_nonzero(unanimous_gingiva)),
        "mixed_faces": int(np.count_nonzero(mixed)),
        "mixed_has_gingiva": int(np.count_nonzero(mixed_has_gingiva)),
        "tooth_faces": int(np.count_nonzero(unanimous_tooth)),
        "kept_faces_before_cleanup": int(len(face_indices)),
    }
    vertices, faces, _ = _extract_submesh(classified.vertices, classified.faces, face_indices)
    before_area = float(trimesh.Trimesh(vertices=vertices, faces=faces, process=False).area) if len(faces) else 0.0
    # Keep the dominant shell + substantial secondary islands (papillae / islands).
    vertices, faces, removed = _drop_tiny_components(
        vertices,
        faces,
        min_triangles=min_component_triangles,
    )
    after_area = float(trimesh.Trimesh(vertices=vertices, faces=faces, process=False).area) if len(faces) else 0.0
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False) if len(faces) else None
    parts = mesh.split(only_watertight=False) if mesh is not None else []
    stats.update(
        {
            "kept_faces_after_cleanup": int(len(faces)),
            "removed_component_triangles": int(removed),
            "connected_components": int(len(parts)),
            "surface_area_before": before_area,
            "surface_area_after": after_area,
        }
    )
    return vertices, faces, stats
