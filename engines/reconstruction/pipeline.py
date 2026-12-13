"""
UX-2R product reconstruction pipeline.

SOURCE-FACE EXTRACTION
  → OBSERVED SOURCE GINGIVA
  → CERVICAL BOUNDARY COMPLETION (geometry3Sharp)
  → PRESENTATION_ONLY artifact

Does not mutate clinical segmentation / TreatmentSession truth.
"""

from __future__ import annotations

import hashlib
import json
import resource
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from adapters.toothinstancenet.fixture import ARTIFACT_ID, _load_indexed_stl
from engines.reconstruction.artifact import (
    ALGORITHM_VERSION,
    ReconstructionMetrics,
    ReconstructionToothMesh,
    build_artifact,
    geometry_hash,
)
from engines.reconstruction.diagnostics import diagnose_tooth
from engines.reconstruction.metrics import compute_metrics
from engines.geometry.presentation_base import PresentationGeometryError, build_horseshoe_base
from engines.reconstruction.scan_presentation import gingiva_strategy_from_labels
from engines.reconstruction.source_face import (
    extract_source_gingiva,
    reconstruct_source_faces,
)
from engines.reconstruction.status import ReconstructionPhase
from engines.reconstruction.worker_client import call_worker, ensure_worker_built
from domain.resource_paths import resource_path

try:
    from engines.reconstruction.meshlib_presentation import (
        METHOD as MESHLIB_METHOD,
        METHOD_VERSION as MESHLIB_METHOD_VERSION,
        LIBRARY as MESHLIB_LIBRARY,
        LIBRARY_VERSION as MESHLIB_LIBRARY_VERSION,
        meshlib_available,
        reconstruct_arch_presentation,
    )
except Exception:  # pragma: no cover
    MESHLIB_METHOD = "source_constrained_meshlib_remesh"
    MESHLIB_METHOD_VERSION = "1.0.0"
    MESHLIB_LIBRARY = "MeshLib"
    MESHLIB_LIBRARY_VERSION = "unavailable"
    meshlib_available = lambda: False  # type: ignore[assignment]
    reconstruct_arch_presentation = None  # type: ignore[assignment]

try:
    from engines.reconstruction.true_reconstruction import (
        METHOD as R12_METHOD,
        METHOD_VERSION as R12_METHOD_VERSION,
        ReconstructionMode,
        reconstruct_arch_true,
    )
except Exception:  # pragma: no cover
    R12_METHOD = "r12_true_dental_reconstruction"
    R12_METHOD_VERSION = "unavailable"
    ReconstructionMode = None  # type: ignore[assignment]
    reconstruct_arch_true = None  # type: ignore[assignment]

DEFAULT_FIXTURE = resource_path("fixtures", "official_real_case_stage2_verified_v1")
# Prefer R12 true reconstruction (crown + gingival cage) when MeshLib is available.
_USE_MESHLIB = False
try:
    _USE_MESHLIB = bool(meshlib_available())
except Exception:
    _USE_MESHLIB = False
# R13: R12 gingival cage is demoted from the product path (visual FAIL: ribbons /
# incomplete envelope). Prefer MeshLib remesh presentation; keep R12 importable
# for research experiments only.
_USE_R12 = False
PRODUCT_ALGORITHM = (
    MESHLIB_METHOD if _USE_MESHLIB else "source_face_plus_g3_cervical_stitch"
)
PRODUCT_ALGORITHM_VERSION = (
    f"{ALGORITHM_VERSION}+{MESHLIB_METHOD_VERSION}"
    if _USE_MESHLIB
    else f"{ALGORITHM_VERSION}+cervical_stitch_v1_3_0"
)
# Benchmark promotion: STITCH_B (equal/nearest strip) won 5/5 representative votes.
DEFAULT_STITCH_MODE = "stitch_nearest"
GEOMETRY_LIBRARY = MESHLIB_LIBRARY if _USE_MESHLIB else "geometry3Sharp"
GEOMETRY_LIBRARY_VERSION = (
    MESHLIB_LIBRARY_VERSION if _USE_MESHLIB else "1.0.324"
)


@dataclass(frozen=True)
class PresentationMesh:
    tooth_ref: str
    instance_id: int
    arch: str
    role: str  # tooth | gingiva
    vertices: list[list[float]]
    faces: list[list[int]]
    geometry_classification: str
    derived_triangle_count: int
    boundary_edges_before: int
    boundary_edges_after: int


@dataclass(frozen=True)
class ReconstructionProductResult:
    phase: str
    case_id: str
    reconstruction_run_id: str
    algorithm: str
    algorithm_version: str
    cache_hit: bool
    runtime_ms: float
    peak_rss_mb: float
    artifact_path: str
    artifact_sha256: str
    meshes: list[PresentationMesh]
    diagnostics_before: list[dict[str, Any]]
    diagnostics_after: list[dict[str, Any]]
    gingiva_strategy: dict[str, Any]
    validation_ok: bool
    validation_findings: list[str]
    truth_state: str = "PRESENTATION_ONLY"
    clinical_segmentation_unchanged: bool = True
    source_geometry_unchanged: bool = True
    runtime_profile: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def _round_mesh(vertices: list[list[float]], faces: list[list[int]], ndigits: int = 4) -> tuple[list[list[float]], list[list[int]]]:
    """Compact presentation payload for StageViewer hydration without visible quality loss."""
    return [[round(float(c), ndigits) for c in row] for row in vertices], [[int(c) for c in row] for row in faces]


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_arch(root: Path, arch: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    vertices, faces = _load_indexed_stl(root / f"{arch}.stl")
    payload = json.loads((root / f"{arch}.json").read_text(encoding="utf-8"))
    instances = np.asarray(payload["instances"], dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    stl_sha = _sha256_file(root / f"{arch}.stl")
    if len(instances) != len(verts):
        raise ValueError(f"{arch} label/vertex mismatch")
    return verts, tris, instances, stl_sha


def _load_doctor_overrides(root: Path, arch: str) -> dict[int, list[list[float]]] | None:
    path = Path(root) / f"{arch}_doctor_boundaries.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, list[list[float]]] = {}
    for item in payload.get("teeth") or []:
        tid = item.get("tooth_instance_id")
        poly = item.get("boundary_vertices")
        if tid is None or not poly:
            continue
        out[int(tid)] = [[float(c) for c in row] for row in poly]
    return out or None


def _parameter_hash(params: dict[str, Any], source_sha: str, arch: str) -> str:
    blob = json.dumps({"params": params, "source_sha": source_sha, "arch": arch, "algo": PRODUCT_ALGORITHM}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _pack_worker_mesh(result: Any, *, fallback_vertices: np.ndarray, fallback_faces: np.ndarray) -> dict[str, Any]:
    if not result.ok or not result.faces:
        return {
            "ok": False,
            "error": result.error,
            "vertices": fallback_vertices.tolist(),
            "faces": fallback_faces.tolist(),
            "derived_triangle_count": 0,
            "boundary_edges_before": -1,
            "boundary_edges_after": -1,
            "runtime_ms": result.runtime_ms,
            "stitch_mode": None,
            "pair_distance": None,
        }
    before = result.raw.get("boundaryEdgesBefore")
    after = result.raw.get("boundaryEdgesAfter")
    return {
        "ok": True,
        "error": None,
        "vertices": result.vertices,
        "faces": result.faces,
        "derived_triangle_count": int(result.raw.get("derivedTriangleCount") or 0),
        "boundary_edges_before": int(before) if before is not None else -1,
        "boundary_edges_after": int(after) if after is not None else -1,
        "runtime_ms": result.runtime_ms,
        "geometry_classification": result.raw.get("geometryClassification")
        or "PRESENTATION_ONLY_DERIVED_GEOMETRY",
        "stitch_mode": result.raw.get("stitchMode"),
        "pair_distance": result.raw.get("pairDistance"),
        "pair_ambiguity": result.raw.get("pairAmbiguity"),
        "gingiva_loop_index": result.raw.get("gingivaLoopIndex"),
        "residual_micro_cap": result.raw.get("residualMicroCapTriangles"),
    }


def _cervical_close_tooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    gingiva_vertices: np.ndarray | None = None,
    gingiva_faces: np.ndarray | None = None,
    stitch_mode: str = DEFAULT_STITCH_MODE,
) -> dict[str, Any]:
    """
    Primary: boundary-aware tooth↔gingiva stitch.
    Fallback: residual cervical_close micro-cap only when stitch rejects/fails.
    """
    ensure_worker_built()
    runtime_ms = 0.0
    if gingiva_vertices is not None and gingiva_faces is not None and len(gingiva_faces) > 0:
        stitch = call_worker(
            op="cervical_stitch",
            vertices=vertices.tolist(),
            faces=faces.tolist(),
            gingiva_vertices=gingiva_vertices.tolist(),
            gingiva_faces=gingiva_faces.tolist(),
            params={
                "mode": stitch_mode,
                "minLoopVertices": 8,
                "maxPairDistance": 2.5,
                "ambiguityRatio": 0.85,
            },
            timeout_s=180,
        )
        runtime_ms += float(stitch.runtime_ms or 0.0)
        packed = _pack_worker_mesh(stitch, fallback_vertices=vertices, fallback_faces=faces)
        if packed["ok"]:
            packed["runtime_ms"] = runtime_ms
            packed["transition"] = "boundary_stitch"
            return packed
        stitch_error = stitch.error
    else:
        stitch_error = "no gingiva"

    # Fallback — tiny residual / no-pair path only.
    cap = call_worker(
        op="cervical_close",
        vertices=vertices.tolist(),
        faces=faces.tolist(),
        gingiva_vertices=None if gingiva_vertices is None else gingiva_vertices.tolist(),
        gingiva_faces=None if gingiva_faces is None else gingiva_faces.tolist(),
        params={"minLoopVertices": 8, "maxLoops": 1, "smoothIterations": 0},
        timeout_s=180,
    )
    runtime_ms += float(cap.runtime_ms or 0.0)
    packed = _pack_worker_mesh(cap, fallback_vertices=vertices, fallback_faces=faces)
    packed["runtime_ms"] = runtime_ms
    packed["transition"] = "cap_fallback"
    packed["stitch_error"] = stitch_error
    return packed


def _polish_gingiva(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if len(faces) == 0:
        return vertices, faces, {"ok": False, "error": "empty"}
    ensure_worker_built()
    result = call_worker(
        op="gingiva_polish",
        vertices=vertices.tolist(),
        faces=faces.tolist(),
        params={"minComponentTriangles": 120},
        timeout_s=180,
    )
    if not result.ok or not result.faces:
        return vertices, faces, {"ok": False, "error": result.error, "runtime_ms": result.runtime_ms}
    return (
        np.asarray(result.vertices, dtype=np.float64),
        np.asarray(result.faces, dtype=np.int64),
        {
            "ok": True,
            "runtime_ms": result.runtime_ms,
            "boundary_edges_before": result.raw.get("boundaryEdgesBefore"),
            "boundary_edges_after": result.raw.get("boundaryEdgesAfter"),
            "geometry_classification": result.raw.get("geometryClassification"),
        },
    )


def _fail_closed(mesh: PresentationMesh) -> list[str]:
    findings: list[str] = []
    arr_v = np.asarray(mesh.vertices, dtype=np.float64)
    arr_f = np.asarray(mesh.faces, dtype=np.int64)
    if len(arr_f) == 0:
        findings.append(f"{mesh.tooth_ref}: empty faces")
    if np.count_nonzero(~np.isfinite(arr_v)):
        findings.append(f"{mesh.tooth_ref}: nonfinite vertices")
    if arr_f.size and (arr_f.min() < 0 or arr_f.max() >= len(arr_v)):
        findings.append(f"{mesh.tooth_ref}: face index out of range")
    metrics = compute_metrics(vertices=arr_v, faces=arr_f)
    if metrics.connected_components > 3:
        findings.append(f"{mesh.tooth_ref}: too many components ({metrics.connected_components})")
    return findings


def run_product_reconstruction(
    *,
    case_id: str,
    arches: tuple[str, ...] = ("upper", "lower"),
    fixture_root: Path | None = None,
    output_dir: Path,
    use_cache: bool = True,
    include_presentation_base: bool = True,
    presentation_base_height: float = 8.0,
) -> ReconstructionProductResult:
    root = Path(fixture_root or DEFAULT_FIXTURE)
    if not root.is_dir():
        raise FileNotFoundError(f"Reconstruction fixture missing: {root}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "include_mixed_as_nearest": True,
        "cervical_stitch": True,
        "cervical_stitch_mode": DEFAULT_STITCH_MODE,
        "cervical_close_fallback": True,
        "cervical_version": "1.3.0",
        "gingiva_mode": "non_tooth_source",
        "gingiva_polish": True,
        "max_pair_distance": 2.5,
        "ambiguity_ratio": 0.85,
        "offset_distance": 0.0,
        "geometry_library": GEOMETRY_LIBRARY,
        "geometry_library_version": GEOMETRY_LIBRARY_VERSION,
        # Presentation-only horseshoe base; never fed back into segmentation.
        "include_presentation_base": bool(include_presentation_base),
        "presentation_base_height": float(presentation_base_height),
        "presentation_base_segmentation_input": False,
    }

    started = time.perf_counter()
    rss0 = _rss_mb()
    profile: dict[str, float] = {
        "source_extraction_ms": 0.0,
        "gingiva_extraction_ms": 0.0,
        "gingiva_polish_ms": 0.0,
        "cervical_close_ms": 0.0,
        "artifact_serialize_ms": 0.0,
    }
    diagnostics_before: list[dict[str, Any]] = []
    diagnostics_after: list[dict[str, Any]] = []
    presentation: list[PresentationMesh] = []
    recon_teeth: list[ReconstructionToothMesh] = []
    metrics_by_tooth: dict[str, ReconstructionMetrics] = {}
    findings: list[str] = []
    source_shas: dict[str, str] = {}
    gingiva_strategy: dict[str, Any] = {}
    input_hashes: list[str] = []

    # Cache key across arches.
    cache_token_parts: list[str] = []
    for arch in arches:
        _v, _f, _i, stl_sha = _load_arch(root, arch)
        source_shas[arch] = stl_sha
        cache_token_parts.append(_parameter_hash(params, stl_sha, arch))
    cache_key = hashlib.sha256("|".join(cache_token_parts).encode()).hexdigest()[:20]
    cache_dir = output_dir / f"cache_{cache_key}"
    cached_result = cache_dir / "product_result.json"
    if use_cache and cached_result.is_file():
        payload = json.loads(cached_result.read_text(encoding="utf-8"))
        payload["cache_hit"] = True
        payload["phase"] = ReconstructionPhase.REBUILT.value
        payload.setdefault("runtime_profile", {})
        return ReconstructionProductResult(**{
            **payload,
            "meshes": [PresentationMesh(**mesh) for mesh in payload["meshes"]],
        })

    run_id = str(uuid.uuid4())
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    for arch in arches:
        verts, faces, instances, stl_sha = _load_arch(root, arch)
        input_hashes.append(geometry_hash(tuple(map(tuple, verts.tolist())), tuple(map(tuple, faces.tolist()))))

        # --- R12 true reconstruction (crown + gingival cage) when available ---
        if _USE_R12 and reconstruct_arch_true is not None:
            t_ml = time.perf_counter()
            try:
                parts, ml_summary, boundary_pkg = reconstruct_arch_true(
                    arch=arch,
                    vertices=verts,
                    faces=faces,
                    vertex_instances=instances,
                    mode=ReconstructionMode.D_FULL,
                    case_id=case_id,
                    source_scan_sha256=stl_sha,
                    segmentation_artifact_id=ARTIFACT_ID,
                    doctor_boundary_overrides=_load_doctor_overrides(root, arch),
                    boundary_variant="A_segmentation_label_boundary",
                )
            except Exception as error:
                findings.append(f"{arch}: r12 true reconstruction failed ({error})")
                raise
            profile["cervical_close_ms"] += (time.perf_counter() - t_ml) * 1000.0
            try:
                from engines.reconstruction.presentation_boundary import save_boundary_package

                bpath = run_dir / "boundaries" / f"{arch}_presentation_boundaries.json"
                save_boundary_package(bpath, boundary_pkg)
            except Exception as boundary_error:
                findings.append(f"{arch}: boundary artifact persist failed ({boundary_error})")
            gingiva_strategy[arch] = {
                "mode": "r12_true_dental_reconstruction",
                "summary": {k: v for k, v in ml_summary.items() if k != "boundary_package"},
            }
        # --- Legacy MeshLib remesh path ---
        elif _USE_MESHLIB and reconstruct_arch_presentation is not None:
            t_ml = time.perf_counter()
            try:
                parts, ml_summary, boundary_pkg = reconstruct_arch_presentation(
                    arch=arch,
                    vertices=verts,
                    faces=faces,
                    vertex_instances=instances,
                    case_id=case_id,
                    source_scan_sha256=stl_sha,
                    segmentation_artifact_id=ARTIFACT_ID,
                    doctor_boundary_overrides=_load_doctor_overrides(root, arch),
                )
            except Exception as error:
                findings.append(f"{arch}: meshlib remesh failed ({error}); falling back unavailable")
                raise
            profile["cervical_close_ms"] += (time.perf_counter() - t_ml) * 1000.0
            # Persist PresentationBoundaryArtifact package beside meshes.
            try:
                from engines.reconstruction.presentation_boundary import save_boundary_package

                bpath = run_dir / "boundaries" / f"{arch}_presentation_boundaries.json"
                save_boundary_package(bpath, boundary_pkg)
            except Exception as boundary_error:
                findings.append(f"{arch}: boundary artifact persist failed ({boundary_error})")
            gingiva_strategy[arch] = {
                "mode": "boundary_loop_plus_meshlib",
                "summary": {k: v for k, v in ml_summary.items() if k != "boundary_package"},
            }
        else:
            parts = None
            ml_summary = None

        if parts is not None and ml_summary is not None:
            for warning in ml_summary.get("warnings") or []:
                findings.append(str(warning))
            for part in parts:
                tooth_ref = (
                    f"{arch}:gingiva:observed"
                    if part.role == "gingiva"
                    else f"{arch}:instance:{part.instance_id}"
                )
                source_cloud = (
                    verts[instances == part.instance_id]
                    if part.role == "tooth"
                    else verts[instances < 0]
                )
                before = {
                    "tooth_ref": tooth_ref,
                    "boundary_edge_count": part.boundary_edges_before,
                    "triangle_count": part.source_face_count,
                    "vertex_count": part.source_vertex_count,
                }
                diagnostics_before.append(before)
                out_v = np.asarray(part.vertices, dtype=np.float64)
                out_f = np.asarray(part.faces, dtype=np.int64)
                after_metrics = compute_metrics(
                    vertices=out_v, faces=out_f, source_vertices=source_cloud
                )
                diagnostics_after.append(
                    {
                        "tooth_ref": tooth_ref,
                        "boundary_edge_count": after_metrics.boundary_edge_count,
                        "triangle_count": after_metrics.triangle_count,
                        "connected_components": after_metrics.connected_components,
                        "source_to_output_mean_distance": after_metrics.source_to_output_mean_distance,
                        "hausdorff_approx": after_metrics.hausdorff_approx,
                        "is_watertight": after_metrics.is_watertight,
                        "boundary_edges_before": part.boundary_edges_before,
                        "boundary_edges_after": part.boundary_edges_after,
                        "transition": gingiva_strategy.get(arch, {}).get("mode", "meshlib_remesh"),
                        "stats": part.stats,
                    }
                )
                out_v_list, out_f_list = _round_mesh(out_v.tolist(), out_f.tolist())
                mesh = PresentationMesh(
                    tooth_ref=tooth_ref,
                    instance_id=part.instance_id,
                    arch=arch,
                    role=part.role,
                    vertices=out_v_list,
                    faces=out_f_list,
                    geometry_classification="PRESENTATION_ONLY_DERIVED_GEOMETRY",
                    derived_triangle_count=max(0, int(len(out_f) - part.source_face_count)),
                    boundary_edges_before=part.boundary_edges_before,
                    boundary_edges_after=part.boundary_edges_after,
                )
                findings.extend(_fail_closed(mesh))
                presentation.append(mesh)
                if part.role == "tooth":
                    recon_teeth.append(
                        ReconstructionToothMesh(
                            tooth_ref=tooth_ref,
                            instance_id=part.instance_id,
                            arch=arch,
                            vertices=tuple(map(tuple, out_v_list)),
                            faces=tuple(map(tuple, out_f_list)),
                            source_vertex_count=part.source_vertex_count,
                            source_triangle_count=part.source_face_count,
                            algorithm=PRODUCT_ALGORITHM,
                        )
                    )
                metrics_by_tooth[tooth_ref] = ReconstructionMetrics(
                    triangle_count=after_metrics.triangle_count,
                    vertex_count=after_metrics.vertex_count,
                    connected_components=after_metrics.connected_components,
                    nonfinite_count=after_metrics.nonfinite_count,
                    boundary_edge_count=after_metrics.boundary_edge_count,
                    source_to_output_mean_distance=after_metrics.source_to_output_mean_distance,
                    source_to_output_p95_distance=after_metrics.source_to_output_p95_distance,
                    hausdorff_approx=after_metrics.hausdorff_approx,
                    runtime_ms=float(part.runtime_ms),
                    peak_rss_mb=_rss_mb(),
                    memory_note="process_rss_mb",
                )
                obj_path = run_dir / "meshes" / f"{tooth_ref.replace(':', '_')}.obj"
                obj_path.parent.mkdir(parents=True, exist_ok=True)
                trimesh.Trimesh(vertices=out_v, faces=out_f, process=False).export(obj_path)
                if part.role == "gingiva":
                    # Canonical name expected by presentation_base builder.
                    trimesh.Trimesh(vertices=out_v, faces=out_f, process=False).export(
                        run_dir / "meshes" / f"{arch}_gingiva_observed.obj"
                    )
            continue

        # --- Legacy source-face + geometry3Sharp cervical stitch path ---
        t_ext = time.perf_counter()
        teeth, classified = reconstruct_source_faces(
            arch=arch,
            vertices=verts,
            faces=faces,
            vertex_instances=instances,
            include_mixed_as_nearest=True,
        )
        profile["source_extraction_ms"] += (time.perf_counter() - t_ext) * 1000.0
        class_hist = {
            "tooth": int(np.count_nonzero(classified.face_classes == "tooth")),
            "gingiva": int(np.count_nonzero(classified.face_classes == "gingiva")),
            "mixed": int(np.count_nonzero(classified.face_classes == "mixed")),
        }
        gingiva_strategy[arch] = gingiva_strategy_from_labels(
            gingiva_face_count=class_hist["gingiva"],
            tooth_face_count=class_hist["tooth"],
            mixed_face_count=class_hist["mixed"],
        )

        # Recover coherent observed non-tooth gingiva BEFORE cervical close so fills can project onto it.
        t_g = time.perf_counter()
        gingiva_v, gingiva_f, gingiva_stats = extract_source_gingiva(
            classified,
            mode="non_tooth_source",
            min_component_triangles=80,
        )
        profile["gingiva_extraction_ms"] += (time.perf_counter() - t_g) * 1000.0
        t_gp = time.perf_counter()
        gingiva_v, gingiva_f, polish_stats = _polish_gingiva(gingiva_v, gingiva_f)
        profile["gingiva_polish_ms"] += (time.perf_counter() - t_gp) * 1000.0
        gingiva_strategy[arch]["export_stats"] = {**gingiva_stats, "polish": polish_stats}

        def _process_tooth(tooth: Any) -> dict[str, Any]:
            source_cloud = verts[instances == tooth.instance_id]
            before = diagnose_tooth(tooth, source_vertices=source_cloud)
            closed = _cervical_close_tooth(
                tooth.vertices,
                tooth.faces,
                gingiva_vertices=gingiva_v if len(gingiva_f) else None,
                gingiva_faces=gingiva_f if len(gingiva_f) else None,
            )
            return {"tooth": tooth, "before": before, "closed": closed, "source_cloud": source_cloud}

        t_c = time.perf_counter()
        tooth_results: list[dict[str, Any]] = []
        # Worker is process-bound; limited parallelism still helps overlapping IO/JSON.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_process_tooth, tooth) for tooth in teeth]
            for future in as_completed(futures):
                tooth_results.append(future.result())
        profile["cervical_close_ms"] += (time.perf_counter() - t_c) * 1000.0
        tooth_results.sort(key=lambda item: item["tooth"].instance_id)

        for item in tooth_results:
            tooth = item["tooth"]
            before = item["before"]
            closed = item["closed"]
            source_cloud = item["source_cloud"]
            diagnostics_before.append(before.to_dict())
            if not closed["ok"]:
                findings.append(f"{tooth.tooth_ref}: cervical_close failed ({closed.get('error')}); using source faces")
            out_v = np.asarray(closed["vertices"], dtype=np.float64)
            out_f = np.asarray(closed["faces"], dtype=np.int64)
            after_metrics = compute_metrics(vertices=out_v, faces=out_f, source_vertices=source_cloud)
            after_diag = {
                "tooth_ref": tooth.tooth_ref,
                "boundary_edge_count": after_metrics.boundary_edge_count,
                "triangle_count": after_metrics.triangle_count,
                "connected_components": after_metrics.connected_components,
                "source_to_output_mean_distance": after_metrics.source_to_output_mean_distance,
                "hausdorff_approx": after_metrics.hausdorff_approx,
                "is_watertight": after_metrics.is_watertight,
                "boundary_edges_before": closed.get("boundary_edges_before"),
                "boundary_edges_after": closed.get("boundary_edges_after"),
                "derived_triangle_count": closed.get("derived_triangle_count"),
                "transition": closed.get("transition"),
                "stitch_mode": closed.get("stitch_mode"),
                "pair_distance": closed.get("pair_distance"),
            }
            diagnostics_after.append(after_diag)
            dist = after_metrics.source_to_output_mean_distance
            if dist is not None and dist > 0.35:
                findings.append(f"{tooth.tooth_ref}: source distance {dist:.3f} exceeds fidelity gate; reverting")
                out_v, out_f = tooth.vertices, tooth.faces
                closed["derived_triangle_count"] = 0
                closed["geometry_classification"] = "PRESENTATION_ONLY_SOURCE_FACES"
            out_v_list, out_f_list = _round_mesh(out_v.tolist(), out_f.tolist())
            mesh = PresentationMesh(
                tooth_ref=tooth.tooth_ref,
                instance_id=tooth.instance_id,
                arch=arch,
                role="tooth",
                vertices=out_v_list,
                faces=out_f_list,
                geometry_classification=str(
                    closed.get("geometry_classification") or "PRESENTATION_ONLY_DERIVED_GEOMETRY"
                ),
                derived_triangle_count=int(closed.get("derived_triangle_count") or 0),
                boundary_edges_before=int(closed.get("boundary_edges_before") or before.boundary_edge_count),
                boundary_edges_after=int(
                    closed.get("boundary_edges_after")
                    if closed.get("boundary_edges_after") is not None
                    else after_metrics.boundary_edge_count
                ),
            )
            findings.extend(_fail_closed(mesh))
            presentation.append(mesh)
            recon_teeth.append(
                ReconstructionToothMesh(
                    tooth_ref=tooth.tooth_ref,
                    instance_id=tooth.instance_id,
                    arch=arch,
                    vertices=tuple(map(tuple, out_v_list)),
                    faces=tuple(map(tuple, out_f_list)),
                    source_vertex_count=int(len(tooth.source_vertex_indices)),
                    source_triangle_count=int(len(tooth.source_face_indices)),
                    algorithm=PRODUCT_ALGORITHM,
                )
            )
            metrics_by_tooth[tooth.tooth_ref] = ReconstructionMetrics(
                triangle_count=after_metrics.triangle_count,
                vertex_count=after_metrics.vertex_count,
                connected_components=after_metrics.connected_components,
                nonfinite_count=after_metrics.nonfinite_count,
                boundary_edge_count=after_metrics.boundary_edge_count,
                source_to_output_mean_distance=after_metrics.source_to_output_mean_distance,
                source_to_output_p95_distance=after_metrics.source_to_output_p95_distance,
                hausdorff_approx=after_metrics.hausdorff_approx,
                runtime_ms=float(closed.get("runtime_ms") or 0.0),
                peak_rss_mb=_rss_mb(),
                memory_note="process_rss_mb",
            )
            obj_path = run_dir / "meshes" / f"{tooth.tooth_ref.replace(':', '_')}.obj"
            obj_path.parent.mkdir(parents=True, exist_ok=True)
            trimesh.Trimesh(vertices=out_v, faces=out_f, process=False).export(obj_path)

        if len(gingiva_f):
            g_ref = f"{arch}:gingiva:observed"
            g_v_list, g_f_list = _round_mesh(gingiva_v.tolist(), gingiva_f.tolist())
            presentation.append(
                PresentationMesh(
                    tooth_ref=g_ref,
                    instance_id=-1,
                    arch=arch,
                    role="gingiva",
                    vertices=g_v_list,
                    faces=g_f_list,
                    geometry_classification=str(
                        gingiva_stats.get("classification") or "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA"
                    ),
                    derived_triangle_count=0,
                    boundary_edges_before=int(polish_stats.get("boundary_edges_before") or -1),
                    boundary_edges_after=int(polish_stats.get("boundary_edges_after") or -1),
                )
            )
            gingiva_mesh = trimesh.Trimesh(vertices=gingiva_v, faces=gingiva_f, process=False)
            gingiva_mesh.export(run_dir / "meshes" / f"{arch}_gingiva_observed.obj")
            # Base is built in a dedicated pass after both arches' observed geometry.

    rss1 = _rss_mb()
    # Hard failures only for empty/invalid tooth meshes (not worker exception text containing "out of range").
    hard = [
        item
        for item in findings
        if ": empty faces" in item or ": nonfinite vertices" in item or ": face index out of range" in item
    ]
    validation_ok = len(hard) == 0 and len(recon_teeth) > 0

    base_artifacts: dict[str, Any] = {}
    base_ok = False
    if validation_ok and include_presentation_base:
        t_base = time.perf_counter()
        for arch in arches:
            gingiva_path = run_dir / "meshes" / f"{arch}_gingiva_observed.obj"
            if not gingiva_path.is_file():
                findings.append(f"{arch}: presentation_base skipped (gingiva missing)")
                continue
            gingiva_mesh = trimesh.load(gingiva_path, process=False, force="mesh")
            if not isinstance(gingiva_mesh, trimesh.Trimesh):
                findings.append(f"{arch}: presentation_base skipped (gingiva unreadable)")
                continue
            gingiva_before = np.asarray(gingiva_mesh.vertices, dtype=np.float64).copy()
            try:
                base_mesh, base_meta = build_horseshoe_base(
                    gingiva_mesh,
                    arch=arch,
                    base_height=float(presentation_base_height),
                    allow_prototype_fallback=True,
                )
            except PresentationGeometryError as exc:
                findings.append(f"{arch}: presentation_base skipped ({exc})")
                continue
            if not np.allclose(
                np.asarray(gingiva_mesh.vertices, dtype=np.float64), gingiva_before, atol=1e-9
            ):
                findings.append(f"{arch}: presentation_base rejected (observed gingiva mutated)")
                continue
            b_v, b_f = _round_mesh(base_mesh.vertices.tolist(), base_mesh.faces.tolist())
            presentation.append(
                PresentationMesh(
                    tooth_ref=f"{arch}:base:presentation",
                    instance_id=-2,
                    arch=arch,
                    role="presentation_base",
                    vertices=b_v,
                    faces=b_f,
                    geometry_classification="PRESENTATION_ONLY",
                    derived_triangle_count=int(len(b_f)),
                    boundary_edges_before=int(base_meta.get("boundary_edges_before") or 0),
                    boundary_edges_after=int(base_meta.get("boundary_edges_after") or 0),
                )
            )
            base_obj = run_dir / "meshes" / f"{arch}_presentation_base.obj"
            base_mesh.export(base_obj)
            base_sha = hashlib.sha256(base_obj.read_bytes()).hexdigest()
            record = {
                "arch": arch,
                "role": "PRESENTATION_BASE",
                "truth_state": "PRESENTATION_ONLY",
                "geometry_classification": "PRESENTATION_ONLY",
                "for_segmentation_input": False,
                "parent_reconstruction_run_id": run_id,
                "parent_gingiva_path": str(gingiva_path),
                "artifact_sha256": base_sha,
                "method_version": base_meta.get("method_version"),
                "algorithm": base_meta.get("algorithm"),
                "g3_operations_used": base_meta.get("g3_operations_used"),
                "meta": base_meta,
            }
            (run_dir / "meshes" / f"{arch}_presentation_base.json").write_text(
                json.dumps(record, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            base_artifacts[arch] = record
            base_ok = True
        profile["presentation_base_ms"] = (time.perf_counter() - t_base) * 1000.0

    t_ser = time.perf_counter()
    artifact = build_artifact(
        case_id=case_id,
        algorithm=PRODUCT_ALGORITHM,
        parameters={**params, "source_mesh_sha": source_shas, "fixture_id": ARTIFACT_ID},
        teeth=recon_teeth,
        metrics_by_tooth=metrics_by_tooth,
        source_prepared_sha=source_shas.get("upper"),
        segmentation_run_id=ARTIFACT_ID,
        segmentation_snapshot_id=f"{ARTIFACT_ID}:{'+'.join(arches)}",
        reconstruction_run_id=run_id,
        runtime_ms=0.0,
        memory_mb=max(rss1 - rss0, rss1),
        validation_findings=tuple(findings),
        input_geometry_hash=hashlib.sha256("".join(input_hashes).encode()).hexdigest(),
    )
    artifact_dict = artifact.to_dict()
    artifact_dict.update(
        {
            "algorithm_version": PRODUCT_ALGORITHM_VERSION,
            "geometry_library": GEOMETRY_LIBRARY,
            "geometry_library_version": GEOMETRY_LIBRARY_VERSION,
            "observed_gingiva_source": "verified_fixture_non_tooth_source_faces",
            "generated_geometry_classification": "PRESENTATION_ONLY_DERIVED_GEOMETRY",
            "cervical_transition": "boundary_aware_stitch_with_cap_fallback",
            "diagnostics_before": diagnostics_before,
            "diagnostics_after": diagnostics_after,
            "gingiva_strategy": gingiva_strategy,
            "runtime_profile": profile,
            "presentation_base_artifacts": base_artifacts,
            "presentation_base_parent_run_id": run_id,
        }
    )
    artifact_path = run_dir / "artifact.json"
    artifact_path.write_text(json.dumps(artifact_dict, indent=2, sort_keys=True), encoding="utf-8")
    artifact_sha = _sha256_file(artifact_path)
    for arch, record in list(base_artifacts.items()):
        if record.get("parent_reconstruction_run_id") != run_id:
            findings.append(f"{arch}: stale presentation_base rejected")
            base_ok = False
    profile["artifact_serialize_ms"] = (time.perf_counter() - t_ser) * 1000.0
    runtime_ms = (time.perf_counter() - started) * 1000.0

    if not validation_ok:
        phase_out = ReconstructionPhase.FAILED.value
    elif include_presentation_base and not base_ok:
        phase_out = ReconstructionPhase.REBUILT_WITHOUT_BASE.value
    else:
        phase_out = ReconstructionPhase.REBUILT.value

    result = ReconstructionProductResult(
        phase=phase_out,
        case_id=case_id,
        reconstruction_run_id=run_id,
        algorithm=PRODUCT_ALGORITHM,
        algorithm_version=PRODUCT_ALGORITHM_VERSION,
        cache_hit=False,
        runtime_ms=runtime_ms,
        peak_rss_mb=rss1,
        artifact_path=str(artifact_path),
        artifact_sha256=artifact_sha,
        meshes=presentation,
        diagnostics_before=diagnostics_before,
        diagnostics_after=diagnostics_after,
        gingiva_strategy=gingiva_strategy,
        validation_ok=validation_ok,
        validation_findings=findings,
        runtime_profile=profile,
    )
    result_path = run_dir / "product_result.json"
    result_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    if use_cache and validation_ok:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_result.write_text(result_path.read_text(encoding="utf-8"), encoding="utf-8")
        (cache_dir / "artifact.json").write_text(artifact_path.read_text(encoding="utf-8"), encoding="utf-8")
    return result
