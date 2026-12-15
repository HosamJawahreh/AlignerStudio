import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from adapters.toothgroupnet.adapter import REQUIRED_NATIVE_EVIDENCE, _reuse_exact_inference
from adapters.toothgroupnet.contract import sha256_file


def test_exact_inference_reuse_requires_hash_bound_native_evidence(tmp_path: Path) -> None:
    root = tmp_path / "segmentation_runs"
    prior = root / "previous-case" / "toothgroupnet"
    prior.mkdir(parents=True)
    labels = prior / "upper.labels.npz"
    evidence = prior / "upper.evidence.npz"
    log = prior / "upper.inference.log"
    np.savez_compressed(
        labels,
        corner_semantic_labels=np.array([1, 1, 1], dtype=np.int32),
        corner_instance_labels=np.array([2, 2, 2], dtype=np.int32),
    )
    np.savez_compressed(
        evidence,
        **{name: np.array([1], dtype=np.float32) for name in REQUIRED_NATIVE_EVIDENCE},
    )
    log.write_text('TGNET_RESULT {"inference_seconds": 12}\n', encoding="utf-8")
    manifest = {
        "schema": "tgnet_inference_run/v3",
        "run_id": "prior-run",
        "arch": "upper",
        "source_mesh_sha256": "source-hash",
        "source_mesh_sha256_after": "source-hash",
        "model_source_revision": "pinned-revision",
        "checkpoint_bundle_sha256": "checkpoint-hash",
        "checkpoint_hashes": {"model": "model-hash"},
        "preprocessing": {"prepared_obj_sha256": "obj-hash"},
        "execution_configuration": {"requested_device": "auto"},
        "prediction_summary": {"face_mapping_status": "verified"},
        "original_artifact": {
            "schema": "tgnet_original_face_labels/v1",
            "source_mesh_sha256": "source-hash",
            "path": str(labels),
            "sha256": sha256_file(labels),
        },
        "model_evidence_artifact": {
            "schema": "tgnet_native_soft_evidence/v1",
            "source_mesh_sha256": "source-hash",
            "path": str(evidence),
            "sha256": sha256_file(evidence),
        },
        "artifact": {
            "source_mesh_sha256": "source-hash",
            "inference_log": str(log),
        },
    }
    (prior / "upper.prior-run.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    runtime = SimpleNamespace(
        source_revision="pinned-revision",
        checkpoint_bundle_sha256="checkpoint-hash",
        checkpoint_hashes={"model": "model-hash"},
    )

    def reuse(source_sha: str, output: str):
        return _reuse_exact_inference(
            run_root=root / "new-case" / "toothgroupnet",
            arch="upper",
            source_sha=source_sha,
            source_face_count=1,
            obj_sha="obj-hash",
            runtime=runtime,
            requested_device="auto",
            prediction_path=tmp_path / f"{output}.npz",
            log_path=tmp_path / f"{output}.log",
        )

    assert reuse("source-hash", "match") is not None
    with np.load(tmp_path / "match.npz", allow_pickle=False) as output:
        assert output["corner_instance"].tolist() == [2, 2, 2]
        assert {key.removeprefix("evidence__") for key in output.files if key.startswith("evidence__")} == REQUIRED_NATIVE_EVIDENCE
    assert reuse("different-source", "mismatch") is None
    assert not (tmp_path / "mismatch.npz").exists()

    labels.write_bytes(labels.read_bytes() + b"tampered")
    assert reuse("source-hash", "tampered") is None
    assert not (tmp_path / "tampered.npz").exists()
