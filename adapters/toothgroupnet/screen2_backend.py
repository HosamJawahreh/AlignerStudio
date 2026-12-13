"""Screen 2 job backend for the pinned official ToothGroupNetwork adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from adapters.toothgroupnet.adapter import ToothGroupNetworkAdapter
from adapters.toothgroupnet.contract import load_runtime, sha256_file
from adapters.toothgroupnet.gingiva_segmentation import build_gingiva_segmentation
from adapters.toothgroupnet.preprocessing import load_triangle_source_mesh


class ToothGroupNetworkScreen2Backend:
    """Bridge TGNet's source-face labels into the persisted Screen 2 job contract.

    The job viewer consumes the accepted prepared mesh. This backend permits the run only
    when that mesh has an exact, ordered triangle correspondence with the uploaded source.
    Geometry-changing preparation therefore fails closed until it can provide a face map.
    """

    name = "toothgroupnet"
    version = "official-finalmodel"
    model_id = "ToothGroupNetwork-FinalModel"
    real_inference = True

    def __init__(self, *, arch: str, source_path: str | Path, output_dir: str | Path) -> None:
        if arch not in {"upper", "lower"}:
            raise ValueError(f"Unsupported arch: {arch}")
        self.arch = arch
        self.source_path = Path(source_path)
        self.output_dir = Path(output_dir)
        self._runtime = None

    def _load_runtime(self):
        if self._runtime is None:
            self._runtime = load_runtime()
        return self._runtime

    def describe(self) -> dict[str, Any]:
        runtime = self._load_runtime()
        return {
            "capability_state": "AVAILABLE",
            "availability": "AVAILABLE",
            "executable": True,
            "real_inference": True,
            "fixture_selected": False,
            "backend_name": self.name,
            "backend_version": runtime.source_revision,
            "model_id": self.model_id,
            "model_sha256": runtime.checkpoint_bundle_sha256,
            "device": os.environ.get("ALIGNERSTUDIO_TGNET_DEVICE", "auto"),
            "clinical_accuracy_claim": False,
            "preprocessing_description": (
                "Pinned official ToothGroupNetwork FinalModel preprocessing, applied by the "
                "isolated subprocess with CUDA preference and CPU compatibility fallback after "
                "exact ordered-triangle source mapping."
            ),
        }

    def execute(self, prepared_path: Path, *, prepared_sha256: str) -> dict[str, Any]:
        source = load_triangle_source_mesh(self.source_path)
        prepared = load_triangle_source_mesh(Path(prepared_path))
        if source.face_count != prepared.face_count or not np.array_equal(
            source.corners, prepared.corners
        ):
            from engines.segmentation.fv03_pipeline import SegmentationInputError

            raise SegmentationInputError(
                "TGNet cannot map this prepared mesh to the uploaded scan: ordered source "
                "triangles differ. Reset or preserve the source mesh before segmentation."
            )
        if sha256_file(Path(prepared_path)) != prepared_sha256:
            from engines.segmentation.fv03_pipeline import SegmentationInputError

            raise SegmentationInputError("Prepared mesh hash changed before TGNet inference.")

        runtime = self._load_runtime()
        started = perf_counter()
        prediction = ToothGroupNetworkAdapter(runtime).segment(
            prepared_path, self.arch, output_dir=self.output_dir
        )
        groups: list[dict[str, Any]] = []
        for instance_id in prediction.tooth_instance_ids:
            face_ids = np.flatnonzero(prediction.face_instance_labels == instance_id)
            semantics = np.unique(prediction.face_semantic_labels[face_ids])
            groups.append(
                {
                    "face_indices": face_ids.tolist(),
                    "raw_model_class": int(semantics[0]) if len(semantics) == 1 else None,
                    "confidence": None,
                    "confidence_available": False,
                    "model_instance_id": int(instance_id),
                }
            )
        gingiva_segmentation = build_gingiva_segmentation(
            arch=self.arch,
            source_mesh_sha256=source.source_sha256,
            corners=prediction.source_mesh.corners,
            source_face_ids=prediction.source_face_ids,
            face_instance_labels=prediction.face_instance_labels,
            face_semantic_labels=prediction.face_semantic_labels,
        )
        labels_artifact = {
            "path": prediction.artifact.get("path"),
            "sha256": prediction.artifact.get("sha256"),
            "schema": prediction.artifact.get("schema"),
            "source_face_id_array": prediction.artifact.get("source_face_id_array"),
            "face_instance_array": prediction.artifact.get("face_instance_array"),
            "face_semantic_array": prediction.artifact.get("face_semantic_array"),
        }
        gingiva_segmentation["labels_artifact"] = {
            key: value for key, value in labels_artifact.items() if value is not None
        }

        manifest_path = self.output_dir / f"{self.arch}.{prediction.run_id}.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        evidence = manifest.get("model_evidence_artifact") or {}
        artifacts = {
            "original_labels": prediction.original_artifact,
            "postprocessed_labels": prediction.artifact,
            "v2_rollback_labels": prediction.postprocessing["v2_rollback_artifact"],
            "review_regions": prediction.postprocessing["review_artifact"],
            "native_model_evidence": evidence,
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
                "schema": manifest.get("schema"),
            },
        }
        capability = self.describe()
        stage_timings = dict(getattr(prediction, "stage_timings", {}) or {})
        execution_configuration = stage_timings.get("execution_configuration") or {}
        selected_device = execution_configuration.get("device")
        capability["device"] = selected_device
        stage_timings.update(
            {
                "job": {
                    "arch": self.arch,
                    "run_id": prediction.run_id,
                    "source_sha256": source.source_sha256,
                    "prepared_sha256": prepared_sha256,
                    "backend": self.name,
                },
                "duration_ms": (perf_counter() - started) * 1000.0,
            }
        )
        timings_path = self.output_dir / f"{self.arch}.{prediction.run_id}.stage_timings.json"
        timings_path.parent.mkdir(parents=True, exist_ok=True)
        timings_path.write_text(
            json.dumps(stage_timings, indent=2, sort_keys=True), encoding="utf-8"
        )
        stage_timings["path"] = str(timings_path)
        stage_timings["sha256"] = sha256_file(timings_path)
        return {
            "status": "completed",
            "blocked": False,
            "real_inference": True,
            "inference_kind": "toothgroupnet",
            "fixture": False,
            "device": selected_device,
            "duration_ms": (perf_counter() - started) * 1000.0,
            "peak_rss_bytes": prediction.peak_rss_bytes,
            "stage_timings": stage_timings,
            "model_sha256": runtime.checkpoint_bundle_sha256,
            "groups": groups,
            "gingiva_segmentation": gingiva_segmentation,
            "capability": capability,
            "tgnet_summary": prediction.summary,
            "tgnet_artifacts": artifacts,
            "tgnet_postprocessing": prediction.postprocessing,
            "instance_generation_algorithm": "official_tgnet_instance_labels",
            "limitations": [
                "TGNet output is a model prediction and requires doctor review.",
                "TGNet semantic classes are not clinical FDI identities.",
                "TGNet does not provide calibrated per-face confidence in this inference path.",
                "Only confident positive TGNet instance labels become tooth candidates; gingiva, "
                "uncertain, and unassigned face labels remain in the linked full-label artifacts.",
                "No clinical accuracy claim is made.",
            ],
            "source_face_mapping": {
                "status": "verified_identity",
                "source_mesh_sha256": source.source_sha256,
                "prepared_mesh_sha256": prepared_sha256,
                "face_count": source.face_count,
                "method": "exact_ordered_triangle_corner_equality",
            },
        }
