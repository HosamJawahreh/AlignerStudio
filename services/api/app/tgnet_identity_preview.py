"""Source-bound experimental identity previews beside the official Screen 2 run."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
from adapters.toothgroupnet.contract import OFFICIAL_REVISION, load_runtime, sha256_file
from adapters.toothgroupnet.inference_config import TRAINING_COORDINATE_NORMALIZATION
from adapters.toothgroupnet.phase3_identity import (
    ROOT,
    IdentityPreviewError,
    bind_face_proposals,
    checkpoint_paths,
    model_provenance,
)
from adapters.toothgroupnet.preprocessing import load_triangle_source_mesh
from domain.resource_paths import rebase_resource_references

from app.segmentation_runs import load_run, store_dir

_log = logging.getLogger(__name__)
_guard = Lock()
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tgnet-phase3")
_live: set[str] = set()


@dataclass(frozen=True)
class Binding:
    case_id: str
    arch: str
    source: Path
    source_sha: str
    model_mesh: Path
    model_mesh_sha: str
    manifest: Path
    manifest_sha: str
    manifest_data: dict

    @property
    def directory(self) -> Path:
        return store_dir(self.case_id) / "experimental-identity" / self.arch / self.manifest_sha


def _checked_file(record: dict) -> Path:
    if not isinstance(record, dict):
        raise IdentityPreviewError("The official run is missing required artifact evidence.")
    path = Path(record.get("path") or "")
    if not path.is_file() or sha256_file(path) != record.get("sha256"):
        raise IdentityPreviewError("An official run artifact is missing or its hash changed.")
    return path


def bind_case(case, arch: str) -> Binding:
    if arch not in {"upper", "lower"}:
        raise IdentityPreviewError("Select an upper or lower scan.")
    artifact = next(
        (a for a in reversed(case.intake_artifacts) if (a.get("arch") or {}).get("arch") == arch),
        None,
    )
    if artifact is None:
        raise IdentityPreviewError("This arch has no uploaded scan.")
    source = _checked_file({"path": artifact.get("source_path"), "sha256": artifact.get("sha256")})
    source_sha = artifact["sha256"]
    session = artifact.get("segmentation") or {}
    active = next(
        (r for r in session.get("runs", []) if r.get("run_id") == session.get("active_run_id")),
        None,
    )
    if active:
        if active.get("backend", {}).get("name") != "toothgroupnet" or not active.get(
            "real_inference"
        ):
            raise IdentityPreviewError("This preview requires a completed official TGNet run.")
        prep = (artifact.get("preparation") or {}).get("active") or {}
        mesh_sha = prep.get("output_sha256")
        mapping = active.get("source_face_mapping") or {}
        if (
            active.get("source_sha256") != source_sha
            or mesh_sha != active.get("prepared_sha256")
            or mapping.get("status") != "verified_identity"
        ):
            raise IdentityPreviewError(
                "The current prepared scan is not bound to the official run."
            )
        mesh = _checked_file({"path": prep.get("output_path"), "sha256": mesh_sha})
        manifest = _checked_file((active.get("segmentation_artifacts") or {}).get("manifest") or {})
        labels = (active.get("segmentation_artifacts") or {}).get("postprocessed_labels") or {}
    else:
        # The pipeline route persists its result separately from the prepared job.
        saved = load_run(case.id, arch, source_sha)
        result = saved.get("result") or {}
        if saved.get("state") != "ready" or result.get("backend") != "toothgroupnet":
            raise IdentityPreviewError(
                "Run Official TGNet on this scan before opening the experiment."
            )
        labels = result.get("segmentation_artifact") or {}
        path = _checked_file(labels)
        native_run = labels.get("run_id") or ""
        if not re.fullmatch(r"[0-9a-f]{32}", native_run):
            raise IdentityPreviewError(
                "The official result does not reference a verified native run."
            )
        manifest = path.parent / f"{arch}.{native_run}.manifest.json"
        if not manifest.is_file():
            raise IdentityPreviewError("The official result has no native TGNet manifest.")
        mesh, mesh_sha = source, source_sha

    manifest_sha = sha256_file(manifest)
    document = rebase_resource_references(json.loads(manifest.read_text(encoding="utf-8")))
    if (
        document.get("schema") != "tgnet_inference_run/v3"
        or document.get("arch") != arch
        or document.get("model_source_revision") != OFFICIAL_REVISION
        or document.get("source_mesh_sha256") != mesh_sha
        or document.get("source_mesh_sha256_after") != mesh_sha
        or document.get("artifact", {}).get("sha256") != labels.get("sha256")
        or document.get("artifact", {}).get("path") != labels.get("path")
        or document.get("execution_configuration", {}).get("input_coordinate_normalization")
        != TRAINING_COORDINATE_NORMALIZATION
        or document.get("execution_configuration", {}).get("model_eval_mode") is not True
    ):
        raise IdentityPreviewError("The saved official manifest is incompatible with this preview.")
    return Binding(
        case.id, arch, source, source_sha, mesh, mesh_sha, manifest, manifest_sha, document
    )


def _write(path: Path, value: dict) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _read(binding: Binding) -> dict | None:
    path = binding.directory / "preview.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _public(record: dict) -> dict:
    return {k: v for k, v in record.items() if k != "artifacts"}


def status(binding: Binding) -> dict:
    with _guard:
        record = _read(binding)
        if not record:
            return {"state": "available", "model": model_provenance(), "requires_review": True}
        if record["state"] == "running" and record["preview_id"] not in _live:
            return _public(
                {**record, "state": "failed", "error": "Preview was interrupted. Run it again."}
            )
        return _public(record)


def start(binding: Binding) -> dict:
    checkpoint_paths()
    with _guard:
        current = _read(binding)
        if current and (current["state"] == "ready" or current["preview_id"] in _live):
            return _public(current)
        if _live:
            raise IdentityPreviewError(
                "Another identity preview is running. Retry when it finishes."
            )
        binding.directory.mkdir(parents=True, exist_ok=True)
        record = {
            "preview_id": uuid4().hex,
            "state": "running",
            "model": model_provenance(),
            "official_run_id": binding.manifest_data["run_id"],
            "official_manifest_sha256": binding.manifest_sha,
            "source_sha256": binding.source_sha,
            "model_mesh_sha256": binding.model_mesh_sha,
            "arch": binding.arch,
            "requires_review": True,
            "decision": None,
        }
        _write(binding.directory / "preview.json", record)
        _live.add(record["preview_id"])
        _worker.submit(_execute, binding, record)
        return _public(record)


def _execute(binding: Binding, record: dict) -> None:
    try:
        result = compute_preview(binding, record["preview_id"])
        updates = {"state": "ready", **result}
    except Exception as exc:
        _log.warning("Phase 3 identity preview failed for %s: %s", binding.arch, exc)
        updates = {
            "state": "failed",
            "error": str(exc)
            if isinstance(exc, IdentityPreviewError)
            else "The Phase 3 preview could not complete. Check the local runtime and try again.",
        }
    with _guard:
        _write(binding.directory / "preview.json", {**record, **updates})
        _live.discard(record["preview_id"])


def compute_preview(binding: Binding, preview_id: str) -> dict:
    runtime = load_runtime()
    official = binding.manifest_data
    if (
        official.get("checkpoint_bundle_sha256") != runtime.checkpoint_bundle_sha256
        or official.get("checkpoint_hashes") != runtime.checkpoint_hashes
        or sha256_file(binding.manifest) != binding.manifest_sha
    ):
        raise IdentityPreviewError("The official checkpoint bundle or run manifest changed.")
    evidence = _checked_file(official.get("model_evidence_artifact") or {})
    labels = _checked_file(official["artifact"])
    source = load_triangle_source_mesh(binding.source)
    mesh = load_triangle_source_mesh(binding.model_mesh)
    if (
        source.source_sha256 != binding.source_sha
        or mesh.source_sha256 != binding.model_mesh_sha
        or not np.array_equal(source.corners, mesh.corners)
    ):
        raise IdentityPreviewError(
            "The comparison scans have no exact ordered face correspondence."
        )
    run_dir = binding.directory / preview_id
    run_dir.mkdir()
    output = run_dir / "sampled_identity.npz"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONHASHSEED": "0",
    }
    with (run_dir / "inference.log").open("xb") as log:
        command = [
            str(runtime.python),
            "-m",
            "adapters.toothgroupnet.phase3_runner",
            str(runtime.source_root),
            str(evidence),
            str(output),
            binding.arch,
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=False,
        )
    if completed.returncode or not output.is_file():
        raise IdentityPreviewError(
            "Verified Phase 3 inference failed. See the local preview inference log."
        )
    _checked_file(official["artifact"])
    _checked_file(official["model_evidence_artifact"])
    if (
        sha256_file(binding.source) != binding.source_sha
        or sha256_file(binding.model_mesh) != binding.model_mesh_sha
    ):
        raise IdentityPreviewError("The scan changed during the preview.")
    with np.load(labels, allow_pickle=False) as old, np.load(output, allow_pickle=False) as new:
        face_ids, face_instance, face_fdi = [
            old[key] for key in ("source_face_ids", "face_instance_labels", "face_semantic_labels")
        ]
        if face_ids.shape != (len(source.corners),):
            raise IdentityPreviewError("The official labels do not cover the exact source faces.")
        direct = new["fps_vertex_indices"] < len(source.corners) * 3
        proposed, rows = bind_face_proposals(
            face_ids,
            face_instance,
            face_fdi,
            new["sample_instances"],
            new["official_fdi"],
            new["proposed_fdi"],
            direct,
        )
    review_path = run_dir / "face_comparison.npz"
    with review_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            source_face_ids=face_ids,
            instance=face_instance,
            official=face_fdi,
            experimental=proposed,
        )
    return {
        "instances": rows,
        "face_count": len(face_ids),
        "changed_face_count": int(np.count_nonzero(face_fdi != proposed)),
        "uncertain_face_count": int(np.count_nonzero(face_instance == -2)),
        "unassigned_face_count": int(np.count_nonzero(face_instance == -1)),
        "artifacts": {
            "sampled_prediction": {"path": str(output), "sha256": sha256_file(output)},
            "comparison": {"path": str(review_path), "sha256": sha256_file(review_path)},
            "official_labels_sha256": official["artifact"]["sha256"],
            "official_evidence_sha256": official["model_evidence_artifact"]["sha256"],
        },
    }


def decide(binding: Binding, preview_id: str, decision: str) -> dict:
    if decision not in {"retain_official", "reject_experiment"}:
        raise IdentityPreviewError("Unsupported experimental review action.")
    with _guard:
        record = _read(binding)
        if not record or record["state"] != "ready" or record["preview_id"] != preview_id:
            raise IdentityPreviewError("The preview no longer matches the active official run.")
        if record["decision"] and record["decision"]["action"] != decision:
            raise IdentityPreviewError("This preview already has a recorded review decision.")
        if not record["decision"]:
            record["decision"] = {"action": decision, "recorded_at": datetime.now(UTC).isoformat()}
            _write(binding.directory / "preview.json", record)
        return _public(record)


def comparison_surface(binding: Binding, preview_id: str) -> bytes:
    record = _read(binding)
    if (
        not record
        or record["state"] != "ready"
        or record["preview_id"] != preview_id
        or record["decision"]
    ):
        raise IdentityPreviewError("The comparison surface is unavailable.")
    source = load_triangle_source_mesh(binding.source)
    if source.source_sha256 != binding.source_sha:
        raise IdentityPreviewError("The source changed before displaying the preview.")
    path = _checked_file(record["artifacts"]["comparison"])
    with np.load(path, allow_pickle=False) as content:
        if not np.array_equal(content["source_face_ids"], np.arange(len(source.corners))):
            raise IdentityPreviewError("The comparison surface lost original face order.")
        return source.corners.astype("<f4").tobytes() + b"".join(
            content[key].astype("<i4").tobytes() for key in ("instance", "official", "experimental")
        )
