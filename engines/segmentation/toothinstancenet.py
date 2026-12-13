"""ToothInstanceNet orchestration without changing the existing ONNX engine."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from adapters.toothinstancenet.adapter import ToothInstanceNetAdapter
from adapters.toothinstancenet.contract import (
    ToothInstanceNetDiagnostics,
    ToothInstanceNetInferenceError,
    ToothInstanceNetRawOutput,
    ToothInstanceNetUnavailableError,
)
from adapters.toothinstancenet.preprocessing import prepare_mesh
from domain.case.provenance import DataProvenance
from domain.tooth.identification import (
    ArchType,
    IdentificationConfidence,
    IdentificationStatus,
    IdentifiedTooth,
    ToothIdentificationResult,
)
from domain.tooth.segmentation import (
    SegmentationMetadata,
    ToothInstance,
    ToothSegmentationResult,
)
import hashlib
from pathlib import Path

from engines.segmentation.face_masks import FACE_MAP_VERSION, FaceMapPolicy
from engines.segmentation.keep_all_crowns import build_crown_representation
from engines.segmentation.tooth_isolation import isolate_labeled_teeth

DEFAULT_LIVE_FACE_MAP_POLICY = FaceMapPolicy.MAJORITY


@dataclass(frozen=True)
class ToothInstanceNetInferenceResult:
    """Existing geometry segmentation plus model identity diagnostics."""

    segmentation: ToothSegmentationResult
    identification: ToothIdentificationResult
    diagnostics: ToothInstanceNetDiagnostics
    status: str
    timings_ms: dict | None = None
    crown_representation: dict | None = None


class ToothInstanceNetEngine:
    """Run only the official learned-region instance pipeline."""

    def __init__(self, adapter: ToothInstanceNetAdapter, *, arch: ArchType) -> None:
        self.adapter = adapter
        self.arch = arch

    def segment(self, mesh_file_path: str) -> ToothInstanceNetInferenceResult:
        try:
            started = perf_counter()
            prepared = prepare_mesh(mesh_file_path, self.adapter.config)
            preprocessed = perf_counter()
            raw = self.adapter.infer(prepared, lower=self.arch is ArchType.LOWER)
            inferred = perf_counter()
            mapped = self._map(raw, mesh_file_path)
            finished = perf_counter()
        except ToothInstanceNetUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - runtime boundary
            raise ToothInstanceNetInferenceError(
                f"ToothInstanceNet inference failed: {exc}"
            ) from exc
        peak_gpu = self.adapter.runtime_metadata.get("peak_gpu_memory_bytes")
        timings = {
            "preprocess_ms": (preprocessed - started) * 1000,
            "inference_ms": (inferred - preprocessed) * 1000,
            "postprocess_ms": (finished - inferred) * 1000,
            "total_ms": (finished - started) * 1000,
            "peak_gpu_memory_bytes": peak_gpu,
        }
        return ToothInstanceNetInferenceResult(
            mapped.segmentation,
            mapped.identification,
            mapped.diagnostics,
            mapped.status,
            timings,
            mapped.crown_representation,
        )

    def _map(
        self, raw: ToothInstanceNetRawOutput, source_path: str
    ) -> ToothInstanceNetInferenceResult:
        instance_labels = np.asarray(raw.instance_labels, dtype=np.int64)
        class_labels = np.asarray(raw.class_labels, dtype=np.int64)
        class_confidences = np.asarray(raw.class_confidences, dtype=np.float32)
        if instance_labels.shape != (len(raw.original_vertices),):
            raise ToothInstanceNetUnavailableError(
                "ToothInstanceNet did not return one instance label per original mesh vertex."
            )
        if len(class_labels) != len(class_confidences):
            raise ToothInstanceNetUnavailableError(
                "ToothInstanceNet class outputs have inconsistent lengths."
            )

        instances: list[ToothInstance] = []
        model_classes: list[tuple[int, int | None]] = []
        confidences: list[float | None] = []
        empty_ids: list[int] = []
        source_sha = (
            hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
            if Path(source_path).is_file()
            else ""
        )
        isolation = isolate_labeled_teeth(
            raw.original_vertices,
            raw.original_faces,
            instance_labels,
            arch=self.arch.value,
            source_upload_sha256=source_sha,
            segmentation_artifact_sha256="",
            include_source_faces=True,
            include_meshes=True,
            policy=DEFAULT_LIVE_FACE_MAP_POLICY,
        )
        kept = {
            int(tooth["instance_id"]): tooth
            for tooth in isolation["teeth"]
            if int(tooth.get("face_count") or 0) > 0 and tooth.get("vertices")
        }
        crown_rows: list[dict] = []
        for instance_id in sorted(int(value) for value in np.unique(instance_labels) if value >= 0):
            vertex_indices = np.flatnonzero(instance_labels == instance_id)
            tooth = kept.get(instance_id)
            if len(vertex_indices) == 0 or tooth is None:
                empty_ids.append(instance_id)
                continue
            source_face_indices = np.asarray(tooth["source_face_indices"], dtype=np.int64)
            triangle_indices = source_face_indices
            local_vertices = np.unique(raw.original_faces[source_face_indices].reshape(-1))
            local_faces = tuple(tuple(int(index) for index in row) for row in tooth["faces"])
            model_class = (
                int(class_labels[instance_id])
                if 0 <= instance_id < len(class_labels)
                else None
            )
            if model_class is not None and not 0 <= model_class < 7:
                model_class = None
            confidence_value = None
            if 0 <= instance_id < len(class_confidences):
                candidate = float(class_confidences[instance_id])
                if np.isfinite(candidate) and 0.0 <= candidate <= 1.0:
                    confidence_value = candidate
            model_classes.append((len(instances), model_class))
            confidences.append(confidence_value)
            crown_rows.append(
                {
                    "source_instance_id": instance_id,
                    "semantic_label": model_class,
                    "vertices": tooth["vertices"],
                    "faces": tooth["faces"],
                    "source_face_indices": tooth["source_face_indices"],
                }
            )
            instances.append(
                ToothInstance(
                    instance_id=len(instances),
                    triangle_indices=tuple(int(index) for index in triangle_indices.tolist()),
                    vertex_indices=tuple(int(index) for index in local_vertices.tolist()),
                    mesh_vertices=tuple(tuple(float(value) for value in row) for row in tooth["vertices"]),
                    mesh_faces=local_faces,
                    centroid=tuple(
                        float(value)
                        for value in raw.original_vertices[vertex_indices].mean(axis=0).tolist()
                    ),
                    confidence=confidence_value if confidence_value is not None else 0.0,
                    provenance=DataProvenance.EXPERIMENTAL,
                    notes=(
                        "ToothInstanceNet engineering output. "
                        "Seven-class label is semantic, not authoritative FDI. "
                        "crown_representation=tooth_isolation_keep_all/1.0.0. "
                        f"face_map_policy={DEFAULT_LIVE_FACE_MAP_POLICY.value}; "
                        f"face_map_version={FACE_MAP_VERSION}; "
                        f"mixed_assigned={isolation['metrics'].get('boundary_faces_included')}; "
                        f"mixed_rejected={isolation['metrics'].get('boundary_faces_unassigned')}. "
                        + (
                            "Per-instance model confidence is stored."
                            if confidence_value is not None
                            else "No per-instance model confidence was provided."
                        )
                    ),
                    semantic_label=model_class,
                    arch=self.arch.value,
                    tooth_ref=f"{self.arch.value}:instance:{instance_id}",
                )
            )

        available = [value for value in confidences if value is not None]
        segmentation = ToothSegmentationResult(
            instances=tuple(instances),
            metadata=SegmentationMetadata(
                engine_name="toothinstancenet-segmentation",
                model_name=self.adapter.model_name,
                model_version=self.adapter.model_version,
                input_triangle_count=len(raw.original_faces),
                output_instance_count=len(instances),
                confidence_min=min(available) if available else 0.0,
                confidence_mean=float(np.mean(available)) if available else 0.0,
                confidence_max=max(available) if available else 0.0,
                provenance=DataProvenance.EXPERIMENTAL,
                notes=(
                    "ENGINEERING_OUTPUT. Seven-class labels are semantic classes, "
                    "not authoritative FDI. clinical_accuracy_claim=false. "
                    "Confidence statistics use only per-instance model scores."
                ),
            ),
            source_mesh_path=source_path,
        )
        if not available:
            segmentation = ToothSegmentationResult(
                instances=segmentation.instances,
                metadata=SegmentationMetadata(
                    engine_name=segmentation.metadata.engine_name,
                    model_name=segmentation.metadata.model_name,
                    model_version=segmentation.metadata.model_version,
                    input_triangle_count=segmentation.metadata.input_triangle_count,
                    output_instance_count=segmentation.metadata.output_instance_count,
                    confidence_min=0.0,
                    confidence_mean=0.0,
                    confidence_max=0.0,
                    provenance=segmentation.metadata.provenance,
                    notes=(
                        segmentation.metadata.notes
                        + " No per-instance confidence was provided; "
                        "0.0 is not a model score."
                    ),
                ),
                source_mesh_path=source_path,
            )
        status = "identification_incomplete"
        diagnostics = ToothInstanceNetDiagnostics(
            state=status,
            fdi_by_instance=tuple((item.instance_id, None) for item in instances),
            duplicate_fdi_numbers=(),
            missing_fdi_numbers=(),
            empty_instance_ids=tuple(empty_ids),
            notes=(
                "Raw model classes are semantic labels. They are not FDI, "
                "do not distinguish left from right, and are not a clinical numbering.",
                "clinical_accuracy_claim=false.",
            ),
            model_class_by_instance=tuple(model_classes),
            label_semantics="seven_class_semantic_not_unique_fdi",
            fdi_authoritative=False,
            output_class="ENGINEERING_OUTPUT",
            clinical_accuracy_claim=False,
        )
        identified = []
        stamped_instances = []
        for instance, confidence_value in zip(instances, confidences, strict=True):
            arch_value = self.arch.value
            tooth_ref = f"{arch_value}:instance:{instance.instance_id}"
            stamped = ToothInstance(
                instance_id=instance.instance_id,
                triangle_indices=instance.triangle_indices,
                vertex_indices=instance.vertex_indices,
                mesh_vertices=instance.mesh_vertices,
                mesh_faces=instance.mesh_faces,
                centroid=instance.centroid,
                confidence=instance.confidence,
                provenance=instance.provenance,
                fixture=instance.fixture,
                notes=instance.notes,
                tooth_ref=tooth_ref,
                semantic_label=instance.semantic_label,
                arch=arch_value,
            )
            stamped_instances.append(stamped)
            identified.append(
                IdentifiedTooth(
                    instance=stamped,
                    identity=None,
                    landmarks=None,
                    coordinate_system=None,
                    confidence=IdentificationConfidence(
                        confidence_value if confidence_value is not None else 0.0,
                        IdentificationStatus.UNCERTAIN,
                        (
                            "Semantic class only. FDI was not assigned.",
                            "Confidence is the model softmax for this instance."
                            if confidence_value is not None
                            else "The model did not provide a per-instance confidence.",
                        ),
                    ),
                    provenance=DataProvenance.EXPERIMENTAL,
                    fixture=False,
                    notes="Engineering segmentation output. Not a clinical identity.",
                    tooth_ref=tooth_ref,
                    semantic_label=instance.semantic_label,
                    planning_mode="semantic_only_experimental",
                    confidence_available=confidence_value is not None,
                )
            )
        segmentation = ToothSegmentationResult(
            instances=tuple(stamped_instances),
            metadata=segmentation.metadata,
            source_mesh_path=segmentation.source_mesh_path,
        )
        identification = ToothIdentificationResult(
            arch=self.arch,
            teeth=tuple(identified),
            provenance=DataProvenance.EXPERIMENTAL,
            fixture=False,
            notes=(
                "ToothInstanceNet engineering output. Semantic classes are not FDI. "
                "clinical_accuracy_claim=false."
            ),
        )
        representation = None
        if crown_rows:
            representation = build_crown_representation(
                [
                    {
                        "tooth_ref": stamped.tooth_ref,
                        "instance_id": stamped.instance_id,
                        "source_instance_id": row["source_instance_id"],
                        "fdi": None,
                        "semantic_label": stamped.semantic_label,
                        "vertices": row["vertices"],
                        "faces": row["faces"],
                        "source_face_indices": row["source_face_indices"],
                    }
                    for row, stamped in zip(crown_rows, stamped_instances, strict=True)
                ],
                isolation,
                source_upload_sha256=source_sha,
            )
        return ToothInstanceNetInferenceResult(
            segmentation, identification, diagnostics, status, crown_representation=representation
        )
