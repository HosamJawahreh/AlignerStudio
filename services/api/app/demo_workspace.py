"""Read-only Screen 3 demo for one imported Keep-All case.

The document is built from the production crown reader. Nothing here writes a review,
a TreatmentSession, a pose, or a crown. Movement and staging stay in the browser.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.reconstruction_store import reconstruction_root
from app.demo_gingiva import build_presentation_shell, measured_contacts
from app.demo_loft_base import presentation_loft
from app.demo_prepared_shell import presentation_from_prepared
from app.screen3_context import _load_scan, _triangle_keys
from app.screen3_crowns import CrownError, bind_run_bytes, sha256_file
from app.segmentation_runtime import assess_segmentation_runtime
from app.store import case_store
from domain.resource_paths import resource_path
from domain.tooth_pose.canonical import CROWN_BINDING_DOMAIN, tooth_sort_key

DEMO_CASE_ID = "8b121e5a-1e0e-494a-a4b2-f80982dcd636"
REAL_CASE_SCAN_ID = "7d3549cd_20261123185652"
REAL_CASE_SCAN_HASHES = {
    "upper": "27e179d7b1e4357b0847010b1cf3c81ac116f9a69a20147952ad397905c36b5a",
    "lower": "ca5c5a3f7dad113575caa679289d13be667e9894f81bd9f9d0e46ea45c300448",
}
REAL_CASE_SCAN_FILENAMES = {
    "upper": f"{REAL_CASE_SCAN_ID}-upperjaw.stl",
    "lower": f"{REAL_CASE_SCAN_ID}-lowerjaw.stl",
}
SCHEMA = "alignerstudio.demo_workspace/1"
SESSION_KIND = "demo_workspace_not_a_treatment_session"


class DemoWorkspaceError(Exception):
    def __init__(self, code: str, status: int = 404) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def _run_path(case_id: str, arch: str) -> Path:
    return reconstruction_root().parent / "segmentation_runs" / case_id / f"{arch}.run.json.gz"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _session_id(case_id: str) -> str:
    return _sha256_bytes(f"demo-workspace/1|{case_id}".encode())


def _frame_id(tooth_ref: str) -> str:
    return _sha256_bytes(f"demo-visual-frame/1\0{tooth_ref}".encode())


def _upload_path(case_id: str, arch: str, source_sha256: str) -> Path:
    case = case_store.get(case_id)
    if case is None:
        raise DemoWorkspaceError("case_not_found")
    for mesh in case.meshes:
        if mesh.arch != arch:
            continue
        path = Path(mesh.file_path)
        if path.is_file() and _sha256_bytes(path.read_bytes()) == source_sha256:
            return path
    raise DemoWorkspaceError("source_scan_unavailable")


def _open_arch(case_id: str, arch: str, artifact_sha: str):
    path = _run_path(case_id, arch)
    if not path.is_file():
        raise DemoWorkspaceError("keep_all_missing")
    raw = path.read_bytes()
    try:
        bound = bind_run_bytes(
            raw,
            arch=arch,
            segmentation_artifact_sha256=artifact_sha,
            source_scan_sha256=None,
        )
    except CrownError as exc:
        code = "keep_all_required" if exc.detail == "schema" else "keep_all_unreadable"
        raise DemoWorkspaceError(code) from exc
    if not bound.source_scan_sha256:
        raise DemoWorkspaceError("source_scan_unavailable")
    return bound


def _labels(refs: list[str]) -> dict[str, tuple[str, int]]:
    grouped: dict[str, list[str]] = {"upper": [], "lower": []}
    for ref in refs:
        grouped[ref.split(":", 1)[0]].append(ref)
    labels: dict[str, tuple[str, int]] = {}
    for arch, items in grouped.items():
        ordered = sorted(items, key=lambda ref: int(ref.rsplit(":", 1)[-1]))
        name = "Upper" if arch == "upper" else "Lower"
        for index, ref in enumerate(ordered, start=1):
            labels[ref] = (f"{name} {index:02d}", index)
    return labels


def _prepared_record(case_id: str, arch: str, source_sha256: str) -> tuple[Path, dict[str, Any]] | None:
    """The active prepared file when its bytes and source hash match the case record."""
    case = case_store.get(case_id)
    if case is None:
        return None
    artifact = next(
        (item for item in case.intake_artifacts if item.get("arch", {}).get("arch") == arch),
        None,
    )
    if not isinstance(artifact, dict):
        return None
    preparation = artifact.get("preparation") if isinstance(artifact.get("preparation"), dict) else {}
    active = preparation.get("active") if isinstance(preparation.get("active"), dict) else {}
    output = active.get("output_path")
    if not output or active.get("source_sha256") != source_sha256:
        return None
    path = Path(str(output))
    recorded = active.get("output_sha256")
    if not path.is_file() or not isinstance(recorded, str) or sha256_file(path) != recorded:
        return None
    return path, active


def _prepared_context(
    case_id: str,
    arch: str,
    raw_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    crowns: list[Any],
) -> tuple[bytes | None, dict[str, Any]]:
    record = _prepared_record(case_id, arch, sha256_file(raw_path))
    if record is None or len(crowns) == 0:
        return None, {"used": False, "reasons": ["prepared_artifact_unavailable"], "repaired": False}
    path, active = record
    prepared_vertices, prepared_faces = _load_scan(path)
    crown_keys = np.concatenate([_triangle_keys(crown.vertices, crown.faces) for crown in crowns])
    before_raw = sha256_file(raw_path)
    before_prepared = sha256_file(path)
    data, report = presentation_loft(vertices, faces, prepared_vertices, prepared_faces, crown_keys)
    if not data or not report.get("used"):
        declined = report
        data, report = presentation_from_prepared(vertices, faces, prepared_vertices, prepared_faces, crown_keys)
        report["loft_declined"] = declined.get("reasons", ["loft_declined"])
    report["provenance"] = {
        "raw_sha256": before_raw,
        "prepared_sha256": before_prepared,
        "prepared_artifact_id": active.get("artifact_id"),
        "prepared_path": path.name,
        "source_artifact_id": active.get("source_artifact_id"),
        "base_algorithm": "r14_dental_base_contour",
        "raw_bytes_unchanged": sha256_file(raw_path) == before_raw,
        "prepared_bytes_unchanged": sha256_file(path) == before_prepared,
    }
    if not data or not report.get("used"):
        return None, report
    return data, report


def _context_bytes(vertices: np.ndarray, faces: np.ndarray, crowns: list[Any]) -> tuple[bytes | None, dict[str, Any]]:
    if len(crowns) == 0 or len(faces) == 0:
        return None, {"status": "FAIL", "reasons": ["no_gingiva_faces"], "base_face_start": 0, "repaired": False}
    crown_keys = np.concatenate([_triangle_keys(crown.vertices, crown.faces) for crown in crowns])
    before = np.array(vertices, copy=True)
    data, report = build_presentation_shell(vertices, faces, crown_keys)
    report["source_bytes_unchanged"] = bool(np.array_equal(before, vertices))
    if not data:
        return None, report
    return data, report


_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_LOCK = threading.Lock()


def _artifact_key(case_id: str) -> tuple[str, str, str]:
    return (
        case_id,
        sha256_file(_run_path(case_id, "upper")),
        sha256_file(_run_path(case_id, "lower")),
    )


def _one_upload(case_id: str, arch: str) -> tuple[Path, str, int | None]:
    """The case's own scan file. Does not read another case's labels."""
    case = case_store.get(case_id)
    if case is None:
        raise DemoWorkspaceError("case_not_found")
    matches = [
        mesh
        for mesh in case.meshes
        if mesh.arch == arch and Path(mesh.file_path).is_file()
    ]
    if len(matches) != 1:
        raise DemoWorkspaceError("source_scan_unavailable")
    path = Path(matches[0].file_path)
    data = path.read_bytes()
    return path, _sha256_bytes(data), _binary_stl_face_count(data)


def _binary_stl_face_count(data: bytes) -> int | None:
    if len(data) < 84:
        return None
    count = int.from_bytes(data[80:84], "little")
    return count if 84 + count * 50 == len(data) else None


def _verified_real_case_source(arch: str) -> tuple[Path, str, int | None]:
    """Resolve the protected original scan and pin its hash."""
    if arch not in REAL_CASE_SCAN_FILENAMES:
        raise DemoWorkspaceError("source_scan_unavailable")
    configured = str(os.environ.get("ALIGNERSTUDIO_REAL_CASE_SCAN_DIR") or "").strip()
    if configured:
        path = Path(configured).expanduser() / REAL_CASE_SCAN_FILENAMES[arch]
    else:
        filename = "upperjaw.stl" if arch == "upper" else "lowerjaw.stl"
        path = resource_path("source_scans", filename)
    if not path.is_file():
        raise DemoWorkspaceError("source_scan_unavailable", 503)
    data = path.read_bytes()
    digest = _sha256_bytes(data)
    if digest != REAL_CASE_SCAN_HASHES[arch]:
        raise DemoWorkspaceError("source_scan_hash_mismatch", 409)
    return path, digest, _binary_stl_face_count(data)


def _segmentation_status() -> dict[str, Any]:
    """Read runtime capability only; never invoke inference while opening the scan."""
    try:
        assessment = assess_segmentation_runtime()
    except Exception as error:  # noqa: BLE001 - keep original scan viewing available
        return {
            "state": "blocked",
            "backend": None,
            "runtime_reason": "runtime_check_failed",
            "message": "Segmentation runtime status could not be checked. No inference was run.",
            "technical_blocker": str(error),
            "inference_ran": False,
            "manual_test_available": False,
        }
    detail = assessment.get("detail") if isinstance(assessment.get("detail"), dict) else {}
    reason = assessment.get("runtime_reason") or detail.get("runtime_reason")
    ready = assessment.get("capability") == "ready"
    if ready:
        message = "The segmentation runtime appears configured, but it has not been run on this case."
        state = "not_run"
    elif reason == "model_missing":
        message = "Automatic segmentation is blocked: compatible model weights are not installed and configured."
        state = "blocked"
    elif reason == "nvidia_driver_failure":
        message = "Automatic segmentation is blocked: the required NVIDIA driver is unavailable."
        state = "blocked"
    else:
        message = f"Automatic segmentation is blocked by the runtime ({reason or 'unknown'})."
        state = "blocked"
    return {
        "state": state,
        "backend": assessment.get("backend"),
        "runtime_reason": reason,
        "message": message,
        "technical_blocker": assessment.get("blocker") or detail.get("blocker"),
        "inference_ran": False,
        "manual_test_available": False,
    }


def load_original_scan_demo(case_id: str) -> dict[str, Any]:
    """Original arches only. No crowns, no FDI, and no write."""
    source = _verified_real_case_source if case_id == REAL_CASE_SCAN_ID else None
    resolve = source or (lambda arch: _one_upload(case_id, arch))
    upper_path, upper_sha, upper_faces = resolve("upper")
    lower_path, lower_sha, lower_faces = resolve("lower")
    if upper_sha == lower_sha:
        raise DemoWorkspaceError("source_scan_unavailable")
    segmentation = _segmentation_status()
    if segmentation["state"] == "blocked":
        doctor_message = (
            "Original scans are ready to inspect. Tooth segmentation is blocked: "
            f"{segmentation['runtime_reason']}. No segmentation has run."
        )
    else:
        doctor_message = (
            "Original scans are ready to inspect. Segmentation has not been run on this case."
        )
    document = {
        "schema": SCHEMA,
        "presentation": "original_scan",
        "case_id": case_id,
        "session_kind": SESSION_KIND,
        "session_id": _session_id(case_id),
        "clinical_acceptance": False,
        "treatment_session_created": False,
        "fdi_authoritative": False,
        "writes": False,
        "segmentation_available": False,
        "segmentation_status": segmentation,
        "doctor_message": doctor_message,
        "source_kind": "verified_original_source_stl",
        "source_scan_sha256": {"upper": upper_sha, "lower": lower_sha},
        "segmentation_artifact_sha256": {"upper": None, "lower": None},
        "face_count": {"upper": upper_faces, "lower": lower_faces},
        "blob_sha256": _sha256_bytes(b""),
        "blob_byte_length": 0,
        "teeth": [],
        "crowns": [],
        "contexts": {"upper": None, "lower": None},
        "contacts": [],
    }
    return {
        "document": document,
        "blob": b"",
        "scan_paths": {"upper": upper_path, "lower": lower_path},
        "contexts": {"upper": None, "lower": None},
        "context_done": {"upper": True, "lower": True},
        "shell": {"upper": None, "lower": None},
        "context_lock": threading.Lock(),
        "opened": {},
    }


def original_scan_bytes(case_id: str, arch: str) -> tuple[bytes, str]:
    """Return one original arch. Refuses the request when the file hash moved."""
    if arch not in {"upper", "lower"}:
        raise DemoWorkspaceError("source_scan_unavailable")
    if case_id == REAL_CASE_SCAN_ID:
        path, expected, _ = _verified_real_case_source(arch)
    else:
        packed = load_demo_workspace(case_id)
        if packed["document"].get("presentation") != "original_scan":
            raise DemoWorkspaceError("scan_not_in_this_demo", 404)
        path = packed["scan_paths"][arch]
        expected = packed["document"]["source_scan_sha256"][arch]
    data = path.read_bytes()
    digest = _sha256_bytes(data)
    if digest != expected:
        raise DemoWorkspaceError("source_scan_changed", 409)
    return data, digest


def load_demo_workspace(case_id: str) -> dict[str, Any]:
    """Crowns for the one Keep-All demo, otherwise the case's own scans. Never written."""
    if case_id != DEMO_CASE_ID:
        return load_original_scan_demo(case_id)
    key = _artifact_key(case_id)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        packed = _build_demo_workspace(case_id, key)
        _CACHE[key] = packed
        return packed


def ensure_demo_context(case_id: str, arch: str) -> bytes | None:
    """Gingiva for one arch. Built after the crowns so the first frame does not wait for it."""
    packed = load_demo_workspace(case_id)
    if packed["document"].get("presentation") == "original_scan":
        return None
    if packed["context_done"].get(arch):
        return packed["contexts"].get(arch)
    with packed["context_lock"]:
        if packed["context_done"].get(arch):
            return packed["contexts"].get(arch)
        bound = packed["opened"][arch]
        try:
            path = _upload_path(case_id, arch, bound.source_scan_sha256)
            vertices, faces = _load_scan(path)
            data, report = _prepared_context(case_id, arch, path, vertices, faces, list(bound.crowns.values()))
            if data is None:
                declined = report
                data, report = _context_bytes(vertices, faces, list(bound.crowns.values()))
                report["prepared_declined"] = declined.get("reasons", ["prepared_base_declined"])
                report["shell_source"] = "raw_scan_fallback"
        except (DemoWorkspaceError, OSError, ValueError):
            data, report = None, {"status": "FAIL", "reasons": ["context_failed"], "base_face_start": 0, "repaired": False}
        packed["contexts"][arch] = data
        packed["shell"][arch] = report
        packed["context_done"][arch] = True
        packed["document"]["contexts"][arch] = (
            None
            if data is None
            else {
                "sha256": _sha256_bytes(data),
                "byte_length": len(data),
                "shell_status": report.get("status"),
                "shell_source": report.get("shell_source"),
                "base_face_start": report.get("base_face_start", 0),
                "repaired": False,
            }
        )
        return data


def _build_demo_workspace(case_id: str, key: tuple[str, str, str]) -> dict[str, Any]:
    opened = {}
    for arch, artifact_sha in zip(("upper", "lower"), key[1:], strict=True):
        opened[arch] = _open_arch(case_id, arch, artifact_sha)
    teeth: list[dict[str, Any]] = []
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    artifacts: dict[str, str] = {}
    offset = 0
    for arch in ("upper", "lower"):
        bound = opened[arch]
        source_sha = bound.source_scan_sha256
        artifact_sha = key[1] if arch == "upper" else key[2]
        sources[arch] = source_sha
        artifacts[arch] = artifact_sha
        ordered = sorted(bound.crowns.values(), key=lambda snap: tooth_sort_key(snap.tooth_ref))
        for snap in ordered:
            segment = (
                np.ascontiguousarray(np.asarray(snap.vertices).astype("<f4")).tobytes()
                + np.ascontiguousarray(np.asarray(snap.faces).astype("<u4")).tobytes()
            )
            digest = hashlib.sha256(
                CROWN_BINDING_DOMAIN + snap.tooth_ref.encode("utf-8") + b"\x00" + segment
            ).hexdigest()
            if digest != snap.crown_binding_sha256:
                raise DemoWorkspaceError("crown_hash_mismatch", 409)
            vertex_bytes = 12 * snap.vertex_count
            entries.append(
                {
                    "tooth_ref": snap.tooth_ref,
                    "crown_binding_sha256": digest,
                    "vertex_count": snap.vertex_count,
                    "face_count": snap.face_count,
                    "byte_offset": offset,
                    "byte_length": len(segment),
                    "vertices_byte_offset": offset,
                    "vertices_byte_length": vertex_bytes,
                    "faces_byte_offset": offset + vertex_bytes,
                    "faces_byte_length": len(segment) - vertex_bytes,
                    "arch": arch,
                    "role_at_stage0": "ACTIVE",
                    "accepted_fdi": None,
                }
            )
            parts.append(segment)
            offset += len(segment)
            pivot = np.asarray(snap.vertices, dtype=np.float64).mean(axis=0)
            teeth.append(
                {
                    "tooth_ref": snap.tooth_ref,
                    "arch": arch,
                    "accepted_fdi": None,
                    "crown_binding_sha256": digest,
                    "pivot_mm": [float(pivot[0]), float(pivot[1]), float(pivot[2])],
                    "semantic_label_not_fdi": True,
                }
            )
    labels = _labels([tooth["tooth_ref"] for tooth in teeth])
    for tooth in teeth:
        label, chart_index = labels[tooth["tooth_ref"]]
        tooth["demo_label"] = label
        tooth["demo_chart_index"] = chart_index
    blob = b"".join(parts)
    blob_sha = _sha256_bytes(blob)
    document = {
        "schema": SCHEMA,
        "presentation": "keep_all_preview",
        "segmentation_available": True,
        "case_id": case_id,
        "session_kind": SESSION_KIND,
        "session_id": _session_id(case_id),
        "clinical_acceptance": False,
        "treatment_session_created": False,
        "fdi_authoritative": False,
        "writes": False,
        "source_scan_sha256": sources,
        "segmentation_artifact_sha256": artifacts,
        "blob_sha256": blob_sha,
        "blob_byte_length": len(blob),
        "teeth": teeth,
        "crowns": entries,
        "contexts": {"upper": None, "lower": None},
        "contacts": measured_contacts(
            [crown for arch in ("upper", "lower") for crown in opened[arch].crowns.values()]
        ),
    }
    return {
        "document": document,
        "blob": blob,
        "contexts": {"upper": None, "lower": None},
        "context_done": {"upper": False, "lower": False},
        "shell": {"upper": None, "lower": None},
        "context_lock": threading.Lock(),
        "opened": opened,
    }
