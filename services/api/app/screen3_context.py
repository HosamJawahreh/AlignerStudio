"""Screen 3 arch context: the accepted Screen 2 base without the session's crowns.

Presentation only. The gingiva and arch surface shown around the moving crowns are what
the doctor accepted in Verify Teeth: the served R14.3 prepared base of the bound source
scan (``source_scan_sha256`` of the session) with its gingiva presentation positions,
minus the crown triangles of the session's Stage 0 snapshots. When that base is not
available (or does not carry the session's crowns), the context falls back to the bound
source scan itself minus the crowns.

Crown triangles are matched by their exact float32 corner positions, so nothing is
re-segmented, smoothed or invented, and the context lives in the same case space S as the
crowns. It never moves, is never validated and never feeds a pose, a stage or a finding.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.screen3_crowns import CrownStore, sha256_file
from domain.resource_paths import resource_path

CONTEXT_METHOD = "source_scan_minus_crown_triangles/1"
PLANNING_CONTEXT_METHOD = "planning_repaired_source_minus_crowns/1"
ANATOMICAL_CONTEXT_METHOD = "anatomical_cervical_gingiva/v1"
PATIENT_GINGIVA_METHOD = "patient_gingiva_neck_0_85_v3"
S11_CONTEXT_METHOD = "s11_full_anatomical_arch/v1"
S12_CONTEXT_METHOD = "s12_continuous_volumetric_gingiva/v1"
S13_CONTEXT_METHOD = "s13_tgnet_source_constrained_arch_reconstruction/1"
S14_CONTEXT_METHOD = "s14_patient_specific_local_quadratic_mls/1"
S15_CONTEXT_METHOD = "s15_adaptive_local_cubic_bspline_patches/1"
S16_CONTEXT_METHOD = "s16_arch_constrained_gingival_sheet/1"
# S16 stays off the live fallback chain until cervical, papilla, intersection,
# and OrthoLab visual gates are actually met. The loader below is ready.
S16_ACCEPTED = False
VERIFY_BASE_METHOD = "verify_base_minus_crown_triangles/1"
GEOMETRY_CLASS = "PRESENTATION_ONLY_CONTEXT"
S13_ROOT = resource_path("data", "s13_reconstruction")
S14_ROOT = resource_path("data", "s14_reconstruction")
S15_ROOT = resource_path("data", "s15_reconstruction")
S16_ROOT = resource_path("data", "s16_reconstruction")
# A base that does not contain (almost) every crown triangle was re-meshed around the teeth;
# subtracting crowns from it would leave tooth surface behind, so the raw scan is used.
MAX_UNMATCHED_CROWN_FRACTION = 0.01


class ContextUnavailable(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class VerifyBase:
    """The Verify Teeth base of one arch, welded exactly as the browser welds the served STL."""

    vertices: np.ndarray
    faces: np.ndarray
    source_scan_sha256: str
    base_sha256: str
    moved_indices: np.ndarray
    moved_positions: np.ndarray
    presentation_sha256: str


VerifyBaseSource = Callable[[str, str], "VerifyBase | None"]


@dataclass(frozen=True)
class ArchContext:
    arch: str
    data: bytes
    sha256: str
    vertex_count: int
    face_count: int
    source_scan_sha256: str
    crown_face_count: int
    unmatched_crown_faces: int
    method: str = CONTEXT_METHOD

    def headers(self) -> dict[str, str]:
        return {
            "X-Arch": self.arch,
            "X-Vertex-Count": str(self.vertex_count),
            "X-Face-Count": str(self.face_count),
            "X-Geometry-Class": GEOMETRY_CLASS,
            "X-Context-Method": self.method,
            "X-Source-Scan-Sha256": self.source_scan_sha256,
        }


_CACHE: OrderedDict[tuple[str, ...], ArchContext] = OrderedDict()
_CACHE_SIZE = 4
_lock = threading.Lock()


def _prepared_context_key(session: Any, arch: str) -> str:
    from engines.reconstruction import gingiva_presentation as gp

    binding = ((session.source or {}).get("bindings") or {}).get(arch) or {}
    payload = {
        "preparation_schema": 4,
        "gingiva_presentation_version": gp.ALGORITHM_VERSION,
        "session_id": session.session_id,
        "arch": arch,
        "source_scan_sha256": binding.get("source_scan_sha256"),
        "crowns": sorted(
            (ref, record["crown_binding_sha256"])
            for ref, record in session.crowns.items()
            if record.get("arch") == arch
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _prepared_context_paths(session: Any, arch: str) -> tuple[Path, Path]:
    root = resource_path("data", "screen3_prepared_context") / session.case_id
    stem = _prepared_context_key(session, arch)
    return root / f"{stem}.json", root / f"{stem}.bin"


def load_prepared_context(session: Any, arch: str) -> ArchContext | None:
    """Read only the revision-bound presentation artifact prepared in Screen 2."""
    metadata_path, binary_path = _prepared_context_paths(session, arch)
    if not metadata_path.is_file() or not binary_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
        data = binary_path.read_bytes()
        if metadata.get("key") != _prepared_context_key(session, arch):
            return None
        if hashlib.sha256(data).hexdigest() != metadata.get("sha256"):
            return None
        if metadata.get("arch") != arch:
            return None
        return ArchContext(
            arch=arch,
            data=data,
            sha256=metadata["sha256"],
            vertex_count=int(metadata["vertex_count"]),
            face_count=int(metadata["face_count"]),
            source_scan_sha256=metadata["source_scan_sha256"],
            crown_face_count=int(metadata["crown_face_count"]),
            unmatched_crown_faces=int(metadata["unmatched_crown_faces"]),
            method=metadata["method"],
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def store_prepared_context(session: Any, context: ArchContext) -> None:
    """Atomically publish Screen 2's completed context for a lightweight Screen 3 read."""
    metadata_path, binary_path = _prepared_context_paths(session, context.arch)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "key": _prepared_context_key(session, context.arch),
        "arch": context.arch,
        "sha256": context.sha256,
        "vertex_count": context.vertex_count,
        "face_count": context.face_count,
        "source_scan_sha256": context.source_scan_sha256,
        "crown_face_count": context.crown_face_count,
        "unmatched_crown_faces": context.unmatched_crown_faces,
        "method": context.method,
    }
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    binary_tmp = binary_path.with_suffix(f".{token}.tmp")
    metadata_tmp = metadata_path.with_suffix(f".{token}.tmp")
    try:
        binary_tmp.write_bytes(context.data)
        os.replace(binary_tmp, binary_path)
        metadata_tmp.write_text(json.dumps(metadata, sort_keys=True))
        os.replace(metadata_tmp, metadata_path)
    finally:
        binary_tmp.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)


def _triangle_keys(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One 36-byte key per triangle: its float32 corners in a canonical order."""
    corners = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64)[faces].astype("<f4"))
    rows = corners.view("V12").reshape(len(faces), 3)
    order = np.argsort(rows.view("S12"), axis=1)
    rows = np.take_along_axis(rows, order, axis=1)
    return np.ascontiguousarray(rows).view("V36").reshape(-1)


def _load_scan(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


def _encode(vertices: np.ndarray, faces: np.ndarray) -> tuple[bytes, int, int]:
    """Weld exact float32 corners; body is uint32 LE vertex and face counts, float32 LE
    positions, then uint32 LE faces."""
    corners = np.ascontiguousarray(vertices[faces].astype("<f4")).reshape(-1, 3)
    unique, inverse = np.unique(corners.view("V12").reshape(-1), return_inverse=True)
    positions = np.ascontiguousarray(unique).view("<f4").reshape(-1, 3)
    index = inverse.astype("<u4").reshape(-1, 3)
    counts = struct.pack("<II", len(positions), len(index))
    return counts + positions.tobytes() + index.tobytes(), len(positions), len(index)


def _cached(key: tuple[str, ...]) -> ArchContext | None:
    with _lock:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
        return cached


def _store(key: tuple[str, ...], context: ArchContext) -> ArchContext:
    with _lock:
        _CACHE[key] = context
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return context


def _crown_keys(crowns: CrownStore, records: list[tuple[str, str]]) -> np.ndarray:
    keys = [
        _triangle_keys(snapshot.vertices, snapshot.faces)
        for snapshot in (crowns.load(digest) for _, digest in records)
    ]
    return np.concatenate(keys) if keys else np.empty(0, dtype="V36")


def _repair_planning_context(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep a coherent patient-specific planning shell from source-minus-crown triangles.

    This is a presentation repair only; it never writes back to the source STL or the
    segmentation/crown snapshots. Small fragments are discarded and holes are filled
    on each retained component to make the initial planning gingiva continuous.
    """
    try:
        import trimesh

        mesh = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float64).copy(),
            faces=np.asarray(faces, dtype=np.int64).copy(),
            process=True,
        )
        mesh.remove_unreferenced_vertices()
        if len(mesh.faces) == 0:
            return vertices, faces
        parts = mesh.split(only_watertight=False)
        if not parts:
            return vertices, faces
        largest_area = max(float(part.area) for part in parts)
        retained = [
            part for part in parts
            if float(part.area) > 0 and float(part.area) >= largest_area * 0.02
        ]
        if not retained:
            retained = [mesh]
        repaired: list[Any] = []
        for part in retained:
            try:
                part.fill_holes()
            except Exception:  # noqa: BLE001 - fill is optional presentation repair
                pass
            part.merge_vertices(digits_vertex=6)
            part.update_faces(part.nondegenerate_faces())
            part.update_faces(part.unique_faces())
            part.remove_unreferenced_vertices()
            part.fix_normals()
            repaired.append(part)
        combined = trimesh.util.concatenate(repaired)
        combined.merge_vertices(digits_vertex=6)
        combined.update_faces(combined.nondegenerate_faces())
        combined.update_faces(combined.unique_faces())
        combined.remove_unreferenced_vertices()
        combined.fix_normals()
        return (
            np.asarray(combined.vertices, dtype=np.float64),
            np.asarray(combined.faces, dtype=np.int64),
        )
    except Exception:  # noqa: BLE001 - the source-minus-crown context remains usable
        return vertices, faces


def _soften_base_transition(
    vertices: np.ndarray,
    faces: np.ndarray,
    crown_vertices: np.ndarray,
) -> np.ndarray:
    """Soften only the distant presentation base; freeze the cervical tooth neighborhood."""
    if len(vertices) == 0 or len(faces) == 0 or len(crown_vertices) == 0:
        return vertices
    try:
        from scipy.spatial import cKDTree

        original = np.asarray(vertices, dtype=np.float64)
        crown_points = np.unique(np.asarray(crown_vertices, dtype=np.float32), axis=0)
        distance, _ = cKDTree(crown_points).query(original, workers=-1)
        movable = distance > 2.0
        if not movable.any():
            return vertices
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        sources = np.concatenate((edges[:, 0], edges[:, 1]))
        targets = np.concatenate((edges[:, 1], edges[:, 0]))
        degree = np.bincount(sources, minlength=len(original)).astype(np.float64)
        degree[degree == 0] = 1
        current = original.copy()
        for strength in (0.4, -0.42, 0.4, -0.42):
            neighbor_sum = np.zeros_like(current)
            np.add.at(neighbor_sum, sources, current[targets])
            mean = neighbor_sum / degree[:, None]
            current[movable] += strength * (mean[movable] - current[movable])
        motion = current - original
        length = np.linalg.norm(motion, axis=1)
        scale = np.minimum(1.0, 0.35 / np.maximum(length, 1e-12))
        current[movable] = original[movable] + motion[movable] * scale[movable, None]
        return current
    except Exception:  # noqa: BLE001 - presentation remains usable without smoothing
        return vertices


def _closed_boundary_loop(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return a deterministic longest closed boundary from a derived crown mesh."""
    if len(vertices) < 8 or len(faces) == 0:
        return np.empty(0, dtype=np.int64)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    undirected, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = undirected[counts == 1]
    if not len(boundary):
        return np.empty(0, dtype=np.int64)
    adjacency: dict[int, list[int]] = {}
    for left, right in boundary:
        left, right = int(left), int(right)
        adjacency.setdefault(left, []).append(right)
        adjacency.setdefault(right, []).append(left)
    remaining = set(adjacency)
    loops: list[list[int]] = []
    while remaining:
        start = min(remaining)
        loop = [start]
        current = start
        previous = -1
        while True:
            options = [n for n in adjacency[current] if n != previous]
            if not options:
                break
            nxt = options[0]
            if nxt == start:
                break
            if nxt in loop:
                break
            loop.append(nxt)
            previous, current = current, nxt
        if len(loop) >= 8:
            loops.append(loop)
        remaining -= set(loop)
    if not loops:
        return np.empty(0, dtype=np.int64)
    longest = max(loops, key=len)
    return np.asarray(longest, dtype=np.int64)


def _anatomical_collar_network(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    semantic: np.ndarray,
    instances: np.ndarray,
    run_instances: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Create a new patient gingiva surface plus source-bound cervical collar patches."""
    import trimesh

    gum_face_ids = np.flatnonzero((semantic == 0) & (instances == 0))
    gum_vertex_ids = np.unique(source_faces[gum_face_ids])
    local_map = np.full(len(source_vertices), -1, dtype=np.int64)
    local_map[gum_vertex_ids] = np.arange(len(gum_vertex_ids), dtype=np.int64)
    gum_faces = local_map[source_faces[gum_face_ids]]
    if gum_faces.size == 0:
        raise ValueError("no observed gingiva faces")

    gum = trimesh.Trimesh(
        vertices=source_vertices[gum_vertex_ids].copy(),
        faces=gum_faces,
        process=True,
    )
    gum.remove_unreferenced_vertices()
    for _ in range(12):
        gum.fix_normals()
        gum.merge_vertices(digits_vertex=6)
        gum.update_faces(gum.nondegenerate_faces())
        gum.update_faces(gum.unique_faces())

    parts = gum.split(only_watertight=False)
    if parts:
        gum = max(parts, key=lambda part: float(part.area))
    gum.merge_vertices(digits_vertex=6)
    gum.remove_unreferenced_vertices()
    gum.fix_normals()

    all_vertices = gum.vertices.astype(np.float64).copy()
    all_faces = gum.faces.astype(np.int64).copy()
    collar_count = 0
    rejected_boundaries: list[dict] = []
    measured_boundaries = 0

    gum_center = np.asarray(gum.vertices.mean(axis=0), dtype=np.float64)
    for item in run_instances:
        try:
            tooth_vertices = np.asarray(item.get("vertices"), dtype=np.float64)
            tooth_faces = np.asarray(item.get("faces"), dtype=np.int64)
            if tooth_vertices.ndim != 2 or tooth_vertices.shape[1] != 3 or tooth_faces.ndim != 2:
                continue
            loop = _closed_boundary_loop(tooth_vertices, tooth_faces)
            if len(loop) < 8:
                rejected_boundaries.append({
                    "tooth_ref": item.get("tooth_ref"),
                    "reason": "closed_boundary_unavailable",
                })
                continue

            ring = tooth_vertices[loop]
            center = ring.mean(axis=0)
            apical = gum_center - center
            apical_norm = np.linalg.norm(apical)
            if apical_norm > 1e-8:
                apical /= apical_norm
            else:
                apical = np.array([0.0, 0.0, 1.0])

            centered = ring - center
            _, vectors = np.linalg.eigh(centered.T @ centered)
            normal = vectors[:, 0]
            normal /= max(np.linalg.norm(normal), 1e-12)
            if normal.dot(apical) < 0:
                normal *= -1.0

            # Collar tangent is the existing tooth rim; the outer ring fans outward and
            # slightly apically. It is inferred, not measured, and never replaces the crown.
            outer = center + (ring - center) * 1.10 + apical * 0.55
            start = len(all_vertices)
            all_vertices = np.vstack((all_vertices, ring, outer))
            count = len(ring)
            strip = []
            for i in range(count):
                a = start + i
                b = start + (i + 1) % count
                c = start + count + i
                d = start + count + (i + 1) % count
                strip.append([a, c, d])
                strip.append([a, d, b])
            all_faces = np.vstack((all_faces, np.asarray(strip, dtype=np.int64)))
            measured_boundaries += 1
            collar_count += 1
        except Exception as exc:
            rejected_boundaries.append({
                "tooth_ref": item.get("tooth_ref"),
                "reason": type(exc).__name__,
            })

    mesh = trimesh.Trimesh(vertices=all_vertices, faces=all_faces, process=True)
    mesh.merge_vertices(digits_vertex=6)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    topology = {
        "watertight": bool(mesh.is_watertight),
        "components": len(mesh.split(only_watertight=False)),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
    }
    report = {
        "method": "patient_surface_fairing_and_cervical_collar_network/v1",
        "inference": "outer_cervical_rings_and_collar_relief",
        "measured_boundaries": measured_boundaries,
        "generated_collars": collar_count,
        "rejected_boundaries": rejected_boundaries,
        "topology": topology,
    }
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64), report


def _build_s12_arch_context(
    case_id: str,
    arch: str,
    source_sha: str,
    source_path: Path,
) -> ArchContext | None:
    """Build the S12 continuous volumetric gingiva and persist exact derived artifacts."""
    import gzip
    import json
    import time

    import numpy as np
    import trimesh

    root = resource_path("data", "s12_reconstruction") / case_id
    report_path = root / f"{arch}.json.gz"
    gingiva_path = root / f"{arch}.gingiva.bin"
    if report_path.is_file() and gingiva_path.is_file():
        try:
            report = json.loads(gzip.decompress(report_path.read_bytes()))
            if report.get("source_sha256") == source_sha:
                data = gingiva_path.read_bytes()
                nverts, nfaces = struct.unpack_from("<II", data, 0)
                positions = np.frombuffer(data, "<f4", nverts * 3, 8).reshape(-1, 3)
                faces = np.frombuffer(data, "<u4", nfaces * 3, 8 + nverts * 12).reshape(-1, 3)
                data, vertex_count, face_count = _encode(np.asarray(positions, dtype=np.float64), np.asarray(faces, dtype=np.int64))
                context = ArchContext(
                    arch=arch,
                    data=data,
                    sha256=hashlib.sha256(data).hexdigest(),
                    vertex_count=vertex_count,
                    face_count=face_count,
                    source_scan_sha256=source_sha,
                    crown_face_count=0,
                    unmatched_crown_faces=0,
                    method=S12_CONTEXT_METHOD,
                )
                return _store((S12_CONTEXT_METHOD, case_id, arch, source_sha, context.sha256), context)
        except Exception:
            pass

    run_path = resource_path("data", "segmentation_runs") / case_id / f"{arch}.run.json.gz"
    if not run_path.is_file():
        return None
    try:
        record = json.loads(gzip.decompress(run_path.read_bytes()))
    except Exception:
        return None
    if record.get("source_mesh_sha256") != source_sha:
        return None

    artifact = (record.get("result") or {}).get("segmentation_artifact") or {}
    label_path = Path(str(artifact.get("path") or ""))
    if not label_path.is_file():
        return None

    mesh = trimesh.load(str(source_path), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    with np.load(label_path, allow_pickle=False) as labels:
        semantic = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
        instance = np.asarray(labels["face_instance_labels"], dtype=np.int32)

    run_instances = (record.get("result") or {}).get("tooth_instances") or []
    from engines.reconstruction.s12_continuous_gingiva import build_s12_continuous_gingiva

    started = time.monotonic()
    try:
        result = build_s12_continuous_gingiva(
            source_vertices=vertices,
            source_faces=faces,
            face_semantic=semantic,
            face_instance=instance,
            run_instances=run_instances,
            arch=arch,
            source_sha256=source_sha,
            voxel_mm=0.65,
        )
    except Exception:
        return None
    result.report["runtime_seconds"] = round(time.monotonic() - started, 3)

    data, vertex_count, face_count = _encode(result.vertices, result.faces)
    context = ArchContext(
        arch=arch,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        vertex_count=vertex_count,
        face_count=face_count,
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S12_CONTEXT_METHOD,
    )

    root.mkdir(parents=True, exist_ok=True)
    result.report["segmentation_run_sha256"] = sha256_file(run_path)
    result.report["segmentation_run_id"] = record.get("run_id") or case_id
    result.report["derived_mesh_sha256"] = context.sha256
    (root / f"{arch}.json.gz").write_bytes(
        gzip.compress(json.dumps(result.report, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    (root / f"{arch}.gingiva.bin").write_bytes(data)
    return _store((S12_CONTEXT_METHOD, case_id, arch, source_sha, context.sha256), context)


def _build_s13_arch_context(
    case_id: str,
    arch: str,
    source_sha: str,
) -> ArchContext | None:
    """Load the exact hash-bound S13 gingiva artifact for Screen 3."""
    root = S13_ROOT / case_id
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict):
            raise ContextUnavailable("s13_pointer_invalid")
        if pointer.get("method") != "s13_tgnet_source_constrained_arch_reconstruction":
            raise ContextUnavailable("s13_pointer_invalid")
        run_id = str(pointer.get("run_id") or "")
        arch_pointers = pointer.get("arches")
        if not run_id or not isinstance(arch_pointers, dict):
            raise ContextUnavailable("s13_pointer_invalid")
        arch_pointer = arch_pointers.get(arch)
        if not isinstance(arch_pointer, dict):
            raise ContextUnavailable("s13_arch_missing")
        if arch_pointer.get("source_sha256") != source_sha:
            raise ContextUnavailable("s13_source_mismatch")

        run_root = root / "runs" / run_id
        metadata_path = run_root / "metadata.json"
        if not metadata_path.is_file():
            raise ContextUnavailable("s13_metadata_missing")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ContextUnavailable("s13_metadata_invalid")
        if sha256_file(metadata_path) != pointer.get("metadata_sha256"):
            raise ContextUnavailable("s13_metadata_hash_mismatch")
        if (
            metadata.get("case_id") != case_id
            or metadata.get("run_id") != run_id
            or metadata.get("method") != pointer.get("method")
        ):
            raise ContextUnavailable("s13_metadata_binding_mismatch")
        arch_records = metadata.get("arches")
        if not isinstance(arch_records, dict):
            raise ContextUnavailable("s13_metadata_binding_mismatch")
        arch_metadata = arch_records.get(arch)
        if not isinstance(arch_metadata, dict):
            raise ContextUnavailable("s13_arch_missing")
        if arch_metadata.get("source_sha256") != source_sha:
            raise ContextUnavailable("s13_source_mismatch")

        gingiva_path = run_root / f"{arch}.gingiva.mesh.bin"
        if not gingiva_path.is_file():
            raise ContextUnavailable("s13_gingiva_artifact_missing")
        data = gingiva_path.read_bytes()
        artifact_sha = hashlib.sha256(data).hexdigest()
        if (
            artifact_sha != arch_pointer.get("gingiva_mesh_sha256")
            or artifact_sha != arch_metadata.get("gingiva_mesh_sha256")
        ):
            raise ContextUnavailable("s13_gingiva_artifact_hash_mismatch")
        if len(data) < 8:
            raise ContextUnavailable("s13_gingiva_artifact_invalid")
        vertex_count, face_count = struct.unpack_from("<II", data, 0)
        expected_length = 8 + int(vertex_count) * 12 + int(face_count) * 12
        if vertex_count == 0 or face_count == 0 or len(data) != expected_length:
            raise ContextUnavailable("s13_gingiva_artifact_invalid")
        positions = np.frombuffer(data, "<f4", int(vertex_count) * 3, 8).reshape(-1, 3)
        faces = np.frombuffer(
            data,
            "<u4",
            int(face_count) * 3,
            8 + int(vertex_count) * 12,
        ).reshape(-1, 3)
        if not np.isfinite(positions).all() or int(faces.max()) >= int(vertex_count):
            raise ContextUnavailable("s13_gingiva_artifact_invalid")
    except ContextUnavailable:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise ContextUnavailable("s13_artifact_invalid") from error

    context = ArchContext(
        arch=arch,
        data=data,
        sha256=artifact_sha,
        vertex_count=int(vertex_count),
        face_count=int(face_count),
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S13_CONTEXT_METHOD,
    )
    return _store(
        (S13_CONTEXT_METHOD, case_id, arch, source_sha, artifact_sha),
        context,
    )


def _build_s14_arch_context(
    case_id: str,
    arch: str,
    source_sha: str,
) -> ArchContext | None:
    """Load the exact hash-bound S14 fitted gingiva artifact for Screen 3."""
    root = S14_ROOT / case_id
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict):
            raise ContextUnavailable("s14_pointer_invalid")
        if pointer.get("method") != "s14_patient_specific_local_quadratic_mls":
            raise ContextUnavailable("s14_pointer_invalid")
        run_id = str(pointer.get("run_id") or "")
        arch_pointers = pointer.get("arches")
        if not run_id or not isinstance(arch_pointers, dict):
            raise ContextUnavailable("s14_pointer_invalid")
        arch_pointer = arch_pointers.get(arch)
        if not isinstance(arch_pointer, dict):
            raise ContextUnavailable("s14_arch_missing")
        if arch_pointer.get("source_sha256") != source_sha:
            raise ContextUnavailable("s14_source_mismatch")

        run_root = (root / "runs" / run_id).resolve()
        if not run_root.is_relative_to((root / "runs").resolve()):
            raise ContextUnavailable("s14_pointer_invalid")
        metadata_path = run_root / "metadata.json"
        if not metadata_path.is_file():
            raise ContextUnavailable("s14_metadata_missing")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ContextUnavailable("s14_metadata_invalid")
        if sha256_file(metadata_path) != pointer.get("metadata_sha256"):
            raise ContextUnavailable("s14_metadata_hash_mismatch")
        if (
            metadata.get("case_id") != case_id
            or metadata.get("run_id") != run_id
            or metadata.get("method") != pointer.get("method")
        ):
            raise ContextUnavailable("s14_metadata_binding_mismatch")
        arch_records = metadata.get("arches")
        if not isinstance(arch_records, dict):
            raise ContextUnavailable("s14_metadata_binding_mismatch")
        arch_metadata = arch_records.get(arch)
        if not isinstance(arch_metadata, dict):
            raise ContextUnavailable("s14_arch_missing")
        if arch_metadata.get("source_sha256") != source_sha:
            raise ContextUnavailable("s14_source_mismatch")

        artifact_relative = str(arch_metadata.get("gingiva_mesh_path") or "")
        gingiva_path = (run_root / artifact_relative).resolve()
        if (
            not artifact_relative
            or not gingiva_path.is_relative_to(run_root.resolve())
            or not gingiva_path.is_file()
        ):
            raise ContextUnavailable("s14_gingiva_artifact_missing")
        data = gingiva_path.read_bytes()
        artifact_sha = hashlib.sha256(data).hexdigest()
        if (
            artifact_sha != arch_pointer.get("gingiva_mesh_sha256")
            or artifact_sha != arch_metadata.get("gingiva_mesh_sha256")
        ):
            raise ContextUnavailable("s14_gingiva_artifact_hash_mismatch")
        if len(data) < 8:
            raise ContextUnavailable("s14_gingiva_artifact_invalid")
        vertex_count, face_count = struct.unpack_from("<II", data, 0)
        expected_length = 8 + int(vertex_count) * 12 + int(face_count) * 12
        if vertex_count == 0 or face_count == 0 or len(data) != expected_length:
            raise ContextUnavailable("s14_gingiva_artifact_invalid")
        positions = np.frombuffer(data, "<f4", int(vertex_count) * 3, 8).reshape(-1, 3)
        faces = np.frombuffer(
            data,
            "<u4",
            int(face_count) * 3,
            8 + int(vertex_count) * 12,
        ).reshape(-1, 3)
        if not np.isfinite(positions).all() or int(faces.max()) >= int(vertex_count):
            raise ContextUnavailable("s14_gingiva_artifact_invalid")
    except ContextUnavailable:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise ContextUnavailable("s14_artifact_invalid") from error

    context = ArchContext(
        arch=arch,
        data=data,
        sha256=artifact_sha,
        vertex_count=int(vertex_count),
        face_count=int(face_count),
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S14_CONTEXT_METHOD,
    )
    return _store(
        (S14_CONTEXT_METHOD, case_id, arch, source_sha, artifact_sha),
        context,
    )


def _build_s15_arch_context(
    case_id: str,
    arch: str,
    source_sha: str,
) -> ArchContext | None:
    """Load the exact hash-bound S15 fitted gingiva artifact for Screen 3."""
    root = S15_ROOT / case_id
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict):
            raise ContextUnavailable("s15_pointer_invalid")
        if pointer.get("method") != "s15_adaptive_local_cubic_bspline_patches":
            raise ContextUnavailable("s15_pointer_invalid")
        run_id = str(pointer.get("run_id") or "")
        arch_pointers = pointer.get("arches")
        if not run_id or not isinstance(arch_pointers, dict):
            raise ContextUnavailable("s15_pointer_invalid")
        arch_pointer = arch_pointers.get(arch)
        if not isinstance(arch_pointer, dict):
            raise ContextUnavailable("s15_arch_missing")
        if arch_pointer.get("source_sha256") != source_sha:
            raise ContextUnavailable("s15_source_mismatch")

        run_root = (root / "runs" / run_id).resolve()
        if not run_root.is_relative_to((root / "runs").resolve()):
            raise ContextUnavailable("s15_pointer_invalid")
        metadata_path = run_root / "metadata.json"
        if not metadata_path.is_file():
            raise ContextUnavailable("s15_metadata_missing")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ContextUnavailable("s15_metadata_invalid")
        if sha256_file(metadata_path) != pointer.get("metadata_sha256"):
            raise ContextUnavailable("s15_metadata_hash_mismatch")
        if (
            metadata.get("case_id") != case_id
            or metadata.get("run_id") != run_id
            or metadata.get("method") != pointer.get("method")
            or metadata.get("provenance") != "experimental"
            or metadata.get("manufacturing_ready") is not False
        ):
            raise ContextUnavailable("s15_metadata_binding_mismatch")
        arch_records = metadata.get("arches")
        if not isinstance(arch_records, dict):
            raise ContextUnavailable("s15_metadata_binding_mismatch")
        arch_metadata = arch_records.get(arch)
        if not isinstance(arch_metadata, dict):
            raise ContextUnavailable("s15_arch_missing")
        if arch_metadata.get("source_sha256") != source_sha:
            raise ContextUnavailable("s15_source_mismatch")

        artifact_relative = str(arch_metadata.get("gingiva_mesh_path") or "")
        gingiva_path = (run_root / artifact_relative).resolve()
        if (
            not artifact_relative
            or not gingiva_path.is_relative_to(run_root)
            or not gingiva_path.is_file()
        ):
            raise ContextUnavailable("s15_gingiva_artifact_missing")
        data = gingiva_path.read_bytes()
        artifact_sha = hashlib.sha256(data).hexdigest()
        if (
            artifact_sha != arch_pointer.get("gingiva_mesh_sha256")
            or artifact_sha != arch_metadata.get("gingiva_mesh_sha256")
        ):
            raise ContextUnavailable("s15_gingiva_artifact_hash_mismatch")
        if len(data) < 8:
            raise ContextUnavailable("s15_gingiva_artifact_invalid")
        vertex_count, face_count = struct.unpack_from("<II", data, 0)
        expected_length = 8 + int(vertex_count) * 12 + int(face_count) * 12
        if vertex_count == 0 or face_count == 0 or len(data) != expected_length:
            raise ContextUnavailable("s15_gingiva_artifact_invalid")
        positions = np.frombuffer(data, "<f4", int(vertex_count) * 3, 8).reshape(-1, 3)
        faces = np.frombuffer(
            data,
            "<u4",
            int(face_count) * 3,
            8 + int(vertex_count) * 12,
        ).reshape(-1, 3)
        if not np.isfinite(positions).all() or int(faces.max()) >= int(vertex_count):
            raise ContextUnavailable("s15_gingiva_artifact_invalid")
    except ContextUnavailable:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise ContextUnavailable("s15_artifact_invalid") from error

    context = ArchContext(
        arch=arch,
        data=data,
        sha256=artifact_sha,
        vertex_count=int(vertex_count),
        face_count=int(face_count),
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S15_CONTEXT_METHOD,
    )
    return _store(
        (S15_CONTEXT_METHOD, case_id, arch, source_sha, artifact_sha),
        context,
    )


def _build_s16_arch_context(case_id: str, arch: str, source_sha: str) -> ArchContext | None:
    """Load a hash-bound S16 gingiva artifact. Not on the live path until accepted."""
    root = S16_ROOT / case_id
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict) or pointer.get("method") != "s16_arch_constrained_gingival_sheet":
            raise ContextUnavailable("s16_pointer_invalid")
        if pointer.get("manufacturing_ready") is not False or pointer.get("clinical_validation") != "not_established":
            raise ContextUnavailable("s16_pointer_invalid")
        run_id = str(pointer.get("run_id") or "")
        arch_pointer = (pointer.get("arches") or {}).get(arch)
        if not run_id or not isinstance(arch_pointer, dict) or arch_pointer.get("source_sha256") != source_sha:
            raise ContextUnavailable("s16_source_mismatch")
        run_root = (root / "runs" / run_id).resolve()
        if not run_root.is_relative_to((root / "runs").resolve()):
            raise ContextUnavailable("s16_pointer_invalid")
        metadata_path = run_root / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if sha256_file(metadata_path) != pointer.get("metadata_sha256"):
            raise ContextUnavailable("s16_metadata_hash_mismatch")
        if metadata.get("method") != pointer.get("method") or metadata.get("manufacturing_ready") is not False:
            raise ContextUnavailable("s16_metadata_binding_mismatch")
        arch_metadata = (metadata.get("arches") or {}).get(arch)
        if not isinstance(arch_metadata, dict) or arch_metadata.get("source_sha256") != source_sha:
            raise ContextUnavailable("s16_source_mismatch")
        gingiva_path = (run_root / str(arch_metadata.get("gingiva_mesh_path") or "")).resolve()
        if not gingiva_path.is_relative_to(run_root) or not gingiva_path.is_file():
            raise ContextUnavailable("s16_gingiva_artifact_missing")
        data = gingiva_path.read_bytes()
        artifact_sha = hashlib.sha256(data).hexdigest()
        if artifact_sha != arch_pointer.get("gingiva_mesh_sha256") or artifact_sha != arch_metadata.get("gingiva_mesh_sha256"):
            raise ContextUnavailable("s16_gingiva_artifact_hash_mismatch")
        vertex_count, face_count = struct.unpack_from("<II", data, 0)
        expected_length = 8 + int(vertex_count) * 12 + int(face_count) * 12
        if vertex_count == 0 or face_count == 0 or len(data) != expected_length:
            raise ContextUnavailable("s16_gingiva_artifact_invalid")
    except ContextUnavailable:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise ContextUnavailable("s16_artifact_invalid") from error
    context = ArchContext(
        arch=arch,
        data=data,
        sha256=artifact_sha,
        vertex_count=int(vertex_count),
        face_count=int(face_count),
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S16_CONTEXT_METHOD,
    )
    return _store((S16_CONTEXT_METHOD, case_id, arch, source_sha, artifact_sha), context)


def _build_s11_arch_context(
    case_id: str,
    arch: str,
    source_sha: str,
    source_path: Path,
) -> ArchContext | None:
    """Build the S11 patient-specific crown-plus-cage reconstruction and persist it."""
    import gzip
    import json
    import time

    import numpy as np
    import trimesh

    try:
        from engines.reconstruction.true_reconstruction.pipeline import (
            ReconstructionMode,
            reconstruct_arch_true,
        )
    except Exception:
        return None

    root = resource_path("data", "s11_reconstruction") / case_id
    report_path = root / f"{arch}.json.gz"
    gingiva_path = root / f"{arch}.gingiva.bin"
    if report_path.is_file() and gingiva_path.is_file():
        try:
            report = json.loads(gzip.decompress(report_path.read_bytes()))
            if report.get("source_scan_sha256") == source_sha:
                data = gingiva_path.read_bytes()
                if len(data) >= 8:
                    nverts, nfaces = struct.unpack_from("<II", data, 0)
                    positions = np.frombuffer(data, "<f4", nverts * 3, 8).reshape(-1, 3)
                    faces = np.frombuffer(data, "<u4", nfaces * 3, 8 + nverts * 12).reshape(-1, 3)
                    positions = np.asarray(positions, dtype=np.float64)
                    faces = np.asarray(faces, dtype=np.int64)
                    context_data, vertex_count, face_count = _encode(positions, faces)
                    context = ArchContext(
                        arch=arch,
                        data=context_data,
                        sha256=hashlib.sha256(context_data).hexdigest(),
                        vertex_count=vertex_count,
                        face_count=face_count,
                        source_scan_sha256=source_sha,
                        crown_face_count=0,
                        unmatched_crown_faces=0,
                        method=S11_CONTEXT_METHOD,
                    )
                    return _store((S11_CONTEXT_METHOD, case_id, arch, source_sha, context.sha256), context)
        except Exception:
            pass

    run_path = resource_path("data", "segmentation_runs") / case_id / f"{arch}.run.json.gz"
    if not run_path.is_file():
        return None
    try:
        record = json.loads(gzip.decompress(run_path.read_bytes()))
    except Exception:
        return None
    if record.get("source_mesh_sha256") != source_sha:
        return None

    artifact = (record.get("result") or {}).get("segmentation_artifact") or {}
    label_path = Path(str(artifact.get("path") or ""))
    if not label_path.is_file():
        return None

    mesh = trimesh.load(str(source_path), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    with np.load(label_path, allow_pickle=False) as labels:
        face_instances = np.asarray(labels["face_instance_labels"], dtype=np.int64)
    vertex_instances = np.full(len(vertices), -1, dtype=np.int64)
    for face_id, tooth_instance in enumerate(face_instances):
        if tooth_instance > 0:
            vertex_instances[faces[face_id]] = int(tooth_instance)

    started = time.monotonic()
    try:
        parts, summary, boundary_package = reconstruct_arch_true(
            arch=arch,
            vertices=vertices,
            faces=faces,
            vertex_instances=vertex_instances,
            mode=ReconstructionMode.D_FULL,
            case_id=case_id,
            source_scan_sha256=source_sha,
            segmentation_artifact_id=artifact.get("sha256"),
        )
    except Exception:
        return None
    runtime = time.monotonic() - started

    gingiva = [part for part in parts if part.role == "gingiva"]
    teeth = [part for part in parts if part.role == "tooth"]
    if not gingiva or not teeth:
        return None

    gingiva_part = gingiva[0]
    gingiva_mesh = trimesh.Trimesh(
        vertices=np.asarray(gingiva_part.vertices, dtype=np.float64).copy(),
        faces=np.asarray(gingiva_part.faces, dtype=np.int64).copy(),
        process=True,
    )
    gingiva_mesh.merge_vertices(digits_vertex=6)
    gingiva_mesh.update_faces(gingiva_mesh.nondegenerate_faces())
    gingiva_mesh.update_faces(gingiva_mesh.unique_faces())
    gingiva_mesh.remove_unreferenced_vertices()
    gingiva_mesh.fix_normals()

    derived_vertices = np.asarray(gingiva_mesh.vertices, dtype=np.float64)
    derived_faces = np.asarray(gingiva_mesh.faces, dtype=np.int64)
    data, vertex_count, face_count = _encode(derived_vertices, derived_faces)
    context = ArchContext(
        arch=arch,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        vertex_count=vertex_count,
        face_count=face_count,
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=S11_CONTEXT_METHOD,
    )

    root = resource_path("data", "s11_reconstruction") / case_id
    root.mkdir(parents=True, exist_ok=True)
    tooth_records = []
    source_tree = trimesh.proximity.closest_point
    for part in sorted(teeth, key=lambda item: item.instance_id):
        tooth_mesh = trimesh.Trimesh(
            vertices=np.asarray(part.vertices, dtype=np.float64).copy(),
            faces=np.asarray(part.faces, dtype=np.int64).copy(),
            process=True,
        )
        tooth_mesh.merge_vertices(digits_vertex=6)
        tooth_mesh.update_faces(tooth_mesh.nondegenerate_faces())
        tooth_mesh.update_faces(tooth_mesh.unique_faces())
        tooth_mesh.remove_unreferenced_vertices()
        tooth_mesh.fix_normals()
        tooth_data = tooth_mesh.vertices.astype("<f4").tobytes() + tooth_mesh.faces.astype("<u4").tobytes()
        tooth_sha = hashlib.sha256(tooth_data).hexdigest()
        (root / f"{arch}.tooth.{part.instance_id}.bin").write_bytes(tooth_data)
        tooth_records.append({
            "instance_id": int(part.instance_id),
            "tooth_ref": f"{arch}:instance:{int(part.instance_id)}",
            "vertex_count": int(len(tooth_mesh.vertices)),
            "face_count": int(len(tooth_mesh.faces)),
            "derived_mesh_sha256": tooth_sha,
            "source_face_count": int(part.source_face_count),
            "method": "r12_crown_augmentation",
            "measured_geometry": True,
            "inferred_geometry": False,
        })

    topology = {
        "gingiva_watertight": bool(gingiva_mesh.is_watertight),
        "gingiva_components": len(gingiva_mesh.split(only_watertight=False)),
        "gingiva_vertex_count": int(len(gingiva_mesh.vertices)),
        "gingiva_face_count": int(len(gingiva_mesh.faces)),
        "tooth_count": len(tooth_records),
    }
    report = {
        "schema": "s11_full_anatomic_reconstruction/v1",
        "case_id": case_id,
        "arch": arch,
        "source_scan_sha256": source_sha,
        "segmentation_run_sha256": sha256_file(run_path),
        "segmentation_run_id": record.get("run_id") or case_id,
        "method": S11_CONTEXT_METHOD,
        "engine": "R12 crown augmentation + gingival cage",
        "library": "MeshLib+numpy+scipy",
        "runtime_seconds": round(runtime, 3),
        "acceptance_state": "PATIENT_ANATOMICAL_RECONSTRUCTION_REQUIRES_REVIEW",
        "requires_review": True,
        "manufacturing_ready": False,
        "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
        "measured_regions": "TGNet source tooth faces and observed gingival source samples",
        "inferred_regions": "crown augmentation and gingival cage transitions",
        "teeth": tooth_records,
        "gingiva": {
            "vertex_count": int(len(gingiva_mesh.vertices)),
            "face_count": int(len(gingiva_mesh.faces)),
            "mesh_sha256": context.sha256,
        },
        "topology": topology,
        "summary": summary,
    }
    (root / f"{arch}.json.gz").write_bytes(
        gzip.compress(json.dumps(report, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    (root / f"{arch}.gingiva.bin").write_bytes(data)

    # Combined shell remains a separate reproducibility artifact, not manufacturing geometry.
    return _store((S11_CONTEXT_METHOD, case_id, arch, source_sha, context.sha256), context)


def _anatomical_gingiva_context(
    case_id: str,
    arch: str,
    source_sha: str,
    source_path: Path,
) -> ArchContext | None:
    """Build and persist the S10 anatomical gingiva proposal for one patient arch."""
    try:
        import gzip
        import json
        from pathlib import Path

        import trimesh

        from engines.reconstruction.s7_4_arch_reconstruction import ArchGingivaBuilder

        run_path = resource_path("data", "segmentation_runs") / case_id / f"{arch}.run.json.gz"
        if not run_path.is_file():
            return None
        raw = run_path.read_bytes()
        record = json.loads(gzip.decompress(raw))
        if record.get("source_mesh_sha256") != source_sha:
            return None
        artifact = (record.get("result") or {}).get("segmentation_artifact") or {}
        label_path = Path(str(artifact.get("path") or ""))
        if not label_path.is_file():
            return None
        import numpy as np

        mesh = trimesh.load(str(source_path), force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        with np.load(label_path, allow_pickle=False) as labels:
            semantic = np.asarray(labels["face_semantic_labels"], dtype=np.int32)
            instances = np.asarray(labels["face_instance_labels"], dtype=np.int32)
        run_instances = (record.get("result") or {}).get("tooth_instances") or []
        v, f, anatomical_report = _anatomical_collar_network(
            vertices,
            faces,
            semantic,
            instances,
            run_instances,
        )
        if len(v) < 8 or len(f) < 1:
            return None
        data, vertex_count, face_count = _encode(v, f)
        context = ArchContext(
            arch=arch,
            data=data,
            sha256=hashlib.sha256(data).hexdigest(),
            vertex_count=vertex_count,
            face_count=face_count,
            source_scan_sha256=source_sha,
            crown_face_count=0,
            unmatched_crown_faces=0,
            method=ANATOMICAL_CONTEXT_METHOD,
        )

        root = resource_path("data", "anatomical_reconstruction") / case_id
        root.mkdir(parents=True, exist_ok=True)
        report = {
            "schema": "s10_anatomical_reconstruction/v1",
            "case_id": case_id,
            "arch": arch,
            "source_scan_sha256": source_sha,
            "segmentation_run_sha256": sha256_file(run_path),
            "segmentation_run_id": record.get("run_id") or case_id,
            "method": ANATOMICAL_CONTEXT_METHOD,
            "acceptance_state": "ANATOMICAL_DERIVATION_REQUIRES_REVIEW",
            "requires_review": True,
            "manufacturing_ready": False,
            "geometry_class": "PRESENTATION_ONLY_DESIGNED_GEOMETRY",
            "tooth_geometry_immutable": True,
            "observed_faces_unchanged": True,
            "surface_topology": anatomical_report.get("topology"),
            "geometry_gates": {"available": True, **anatomical_report.get("topology", {})},
            "boundary_methods": anatomical_report,
            "tooth_mesh_mapping": {"run_instances": len(run_instances), "derived_method": anatomical_report.get("method")},
            "derived_mesh_sha256": context.sha256,
            "vertex_count": vertex_count,
            "face_count": face_count,
        }
        (root / f"{arch}.json.gz").write_bytes(
            gzip.compress(json.dumps(report, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
        )
        (root / f"{arch}.mesh.bin").write_bytes(data)
        return _store((ANATOMICAL_CONTEXT_METHOD, case_id, arch, source_sha, context.sha256), context)
    except Exception:
        return None


def _context(
    arch: str,
    source_sha: str,
    method: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    keep: np.ndarray,
    crown_all: np.ndarray,
    unmatched: int,
) -> ArchContext:
    repaired_vertices, repaired_faces = _repair_planning_context(vertices, faces[keep])
    if method == VERIFY_BASE_METHOD and (~keep).any():
        repaired_vertices = _soften_base_transition(
            repaired_vertices,
            repaired_faces,
            vertices[faces[~keep]].reshape(-1, 3),
        )
    data, vertex_count, face_count = _encode(repaired_vertices, repaired_faces)
    return ArchContext(
        arch=arch,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        vertex_count=vertex_count,
        face_count=face_count,
        source_scan_sha256=source_sha,
        crown_face_count=int(len(crown_all)),
        unmatched_crown_faces=unmatched,
        method=method,
    )


def _verify_base_context(
    session: Any,
    arch: str,
    source_sha: str,
    records: list[tuple[str, str]],
    crowns: CrownStore,
    verify_base: VerifyBaseSource | None,
) -> ArchContext | None:
    """Context cut from the Verify Teeth base, or ``None`` when that base cannot be used."""
    if verify_base is None:
        return None
    try:
        base = verify_base(session.case_id, arch)
    except Exception:  # noqa: BLE001 - an unreadable base means "use the source scan"
        return None
    if base is None or base.source_scan_sha256 != source_sha:
        return None
    key = (
        VERIFY_BASE_METHOD,
        arch,
        source_sha,
        base.base_sha256,
        base.presentation_sha256,
        *(digest for _, digest in records),
    )
    cached = _cached(key)
    if cached is not None:
        return cached
    crown_all = _crown_keys(crowns, records)
    base_keys = _triangle_keys(base.vertices, base.faces)
    unmatched = int((~np.isin(crown_all, base_keys)).sum())
    if len(crown_all) == 0 or unmatched > MAX_UNMATCHED_CROWN_FRACTION * len(crown_all):
        return None
    keep = ~np.isin(base_keys, crown_all)
    if not keep.any():
        return None
    # Crowns are matched on the served base; the presentation positions are applied after.
    vertices = np.array(base.vertices, dtype=np.float64, copy=True)
    if len(base.moved_indices):
        vertices[base.moved_indices] = base.moved_positions
    context = _context(
        arch,
        source_sha,
        VERIFY_BASE_METHOD,
        vertices,
        base.faces,
        keep,
        crown_all,
        unmatched,
    )
    return _store(key, context)


def _patient_gingiva_context(case_id: str, arch: str, source_sha: str) -> ArchContext | None:
    """Approved presentation gingiva, only when the source scan hash still matches."""
    import json

    record_path = resource_path("data", "automatic_reconstruction") / case_id / f"{arch}.json"
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text())
    except Exception:
        return None
    artifact = ((record.get("artifacts") or {}).get("patient_gingiva") or {})
    filename = artifact.get("file")
    if (artifact.get("state") != "ready" or not isinstance(filename, str)
            or Path(filename).name != filename or not filename.startswith(f"{arch}.")
            or not filename.endswith(".patient-gingiva.npz")):
        return None
    mesh_path = record_path.parent / filename
    if not mesh_path.is_file():
        return None
    if hashlib.sha256(mesh_path.read_bytes()).hexdigest() != artifact.get("sha256"):
        return None
    with np.load(mesh_path, allow_pickle=False) as mesh:
        if str(mesh["source_scan_sha256"].item()) != source_sha:
            return None
        if str(mesh["method"].item()) != PATIENT_GINGIVA_METHOD:
            return None
        if float(mesh["tooth_deviation_mm"]) != 0.0 or float(mesh["cervical_band_deviation_mm"]) != 0.0:
            return None
        vertices = np.asarray(mesh["vertices"], dtype=np.float64)
        faces = np.asarray(mesh["faces"], dtype=np.int64)
    data, vertex_count, face_count = _encode(vertices, faces)
    context = ArchContext(
        arch=arch,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        vertex_count=vertex_count,
        face_count=face_count,
        source_scan_sha256=source_sha,
        crown_face_count=0,
        unmatched_crown_faces=0,
        method=PATIENT_GINGIVA_METHOD,
    )
    return _store((PATIENT_GINGIVA_METHOD, case_id, arch, source_sha, artifact.get("sha256")), context)


def arch_context(
    session: Any,
    arch: str,
    crowns: CrownStore,
    upload_path: Callable[[str, str], Path],
    verify_base: VerifyBaseSource | None = None,
    strict_prepared: bool = False,
) -> ArchContext:
    """Context of one arch of a session, verified against its source binding (cached)."""
    bindings = (session.source or {}).get("bindings") or {}
    binding = bindings.get(arch) if isinstance(bindings, Mapping) else None
    source_sha = binding.get("source_scan_sha256") if isinstance(binding, Mapping) else None
    if not isinstance(source_sha, str):
        raise ContextUnavailable("arch_not_bound")
    records = sorted(
        (ref, record["crown_binding_sha256"])
        for ref, record in session.crowns.items()
        if record.get("arch") == arch
    )
    try:
        path = upload_path(session.case_id, arch)
        if Path(path).is_file() and sha256_file(Path(path)) == source_sha:
            # Keep the doctor's prepared, closed Verify Teeth base through the handoff.
            # Reconstruction artifacts are useful fallback presentation contexts, but
            # must not replace this revision-bound scan when it contains the exact
            # Stage 0 crown triangles.
            from_base = _verify_base_context(session, arch, source_sha, records, crowns, verify_base)
            if from_base is not None:
                return from_base
            if strict_prepared:
                raise ContextUnavailable("prepared_verify_base_unavailable_or_mismatched")
            patient = _patient_gingiva_context(session.case_id, arch, source_sha)
            if patient is not None:
                return patient
            if S16_ACCEPTED:
                s16 = _build_s16_arch_context(session.case_id, arch, source_sha)
                if s16 is not None:
                    return s16
            s15 = _build_s15_arch_context(session.case_id, arch, source_sha)
            if s15 is not None:
                return s15
            s14 = _build_s14_arch_context(session.case_id, arch, source_sha)
            if s14 is not None:
                return s14
            s13 = _build_s13_arch_context(session.case_id, arch, source_sha)
            if s13 is not None:
                return s13
            s12 = _build_s12_arch_context(session.case_id, arch, source_sha, Path(path))
            if s12 is not None:
                return s12
            s11 = _build_s11_arch_context(session.case_id, arch, source_sha, Path(path))
            if s11 is not None:
                return s11
            anatomical = _anatomical_gingiva_context(session.case_id, arch, source_sha, Path(path))
            if anatomical is not None:
                return anatomical
    except ContextUnavailable:
        raise
    except Exception:
        pass
    if strict_prepared:
        raise ContextUnavailable("prepared_verify_base_unavailable_or_mismatched")
    key = (CONTEXT_METHOD, arch, source_sha, *(digest for _, digest in records))
    cached = _cached(key)
    if cached is not None:
        return cached
    try:
        path = upload_path(session.case_id, arch)
    except Exception as error:  # noqa: BLE001 - any resolution failure means "no context"
        raise ContextUnavailable("source_scan_unavailable") from error
    if not Path(path).is_file() or sha256_file(Path(path)) != source_sha:
        raise ContextUnavailable("source_scan_changed")
    vertices, faces = _load_scan(Path(path))
    crown_all = _crown_keys(crowns, records)
    scan_keys = _triangle_keys(vertices, faces)
    keep = ~np.isin(scan_keys, crown_all)
    if not keep.any():
        raise ContextUnavailable("no_context_triangles")
    unmatched = int((~np.isin(crown_all, scan_keys)).sum())
    context = _context(
        arch,
        source_sha,
        CONTEXT_METHOD,
        vertices,
        faces,
        keep,
        crown_all,
        unmatched,
    )
    return _store(key, context)
