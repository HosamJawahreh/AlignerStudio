"""CPU subprocess for the optional Phase 3 identity preview."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from adapters.toothgroupnet.contract import (
    CHECKPOINTS,
    ensure_runtime_working_directory,
    sha256_file,
)
from adapters.toothgroupnet.phase3_identity import (
    HEAD,
    OFFICIAL_SEMANTIC,
    IdentityPreviewError,
    checkpoint_paths,
    load_identity_decoder,
    ordinal_labels,
)
from domain.resource_paths import resource_path


def infer_logits(torch, module, features, official_paths, candidate_paths):
    point_tensor = torch.from_numpy(features[None]).permute(0, 2, 1)
    candidate_logits = []
    official_logits = []
    captured = []
    head = module.first_ins_cent_model.cls_head.cls

    def capture(_module, args):
        captured.append(args[0])

    hook = head.register_forward_pre_hook(capture)
    try:
        for official_path, candidate_path in zip(official_paths, candidate_paths, strict=True):
            if sha256_file(official_path) != CHECKPOINTS[official_path.name]:
                raise IdentityPreviewError("The official semantic checkpoint digest changed.")
            old = torch.load(official_path, map_location="cpu", weights_only=True)
            new = torch.load(candidate_path, map_location="cpu", weights_only=True)
            if old.keys() != new.keys():
                raise IdentityPreviewError(
                    "Phase 3 state-dict keys differ from the official model."
                )
            for key, tensor in old.items():
                other = new[key]
                if (
                    tensor.shape != other.shape
                    or tensor.dtype != other.dtype
                    or (
                        key not in {HEAD + "weight", HEAD + "bias"}
                        and not torch.equal(tensor, other)
                    )
                ):
                    raise IdentityPreviewError(f"Unsupported Phase 3 checkpoint tensor: {key}")
            module.load_state_dict(old, strict=True)
            module.eval()
            if any(child.training for child in module.modules()):
                raise IdentityPreviewError("The TGNet classifier is not in evaluation mode.")

            with torch.inference_mode():
                captured.clear()
                baseline = module([point_tensor], test=True)["sem_1"][0].T
                if len(captured) != 1:
                    raise IdentityPreviewError(
                        "Expected exactly one official classifier invocation."
                    )
                experimental = torch.nn.functional.linear(
                    captured[0], new[HEAD + "weight"], new[HEAD + "bias"]
                )
                official_logits.append(baseline.numpy())
                candidate_logits.append(experimental.numpy())
    finally:
        hook.remove()
    return np.stack(official_logits), np.stack(candidate_logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arch", choices=("upper", "lower"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    source = args.source_root.resolve()
    evidence_path = args.evidence.resolve()
    output_path = args.output.resolve()
    decode = load_identity_decoder(source / "inference_pipeline_final.py")
    paths = checkpoint_paths()
    sys.path.insert(0, str(source))
    official_checkpoint_root = resource_path("models", "toothgroupnetwork", "ckpts")
    os.chdir(ensure_runtime_working_directory())
    import run_official_cpu  # noqa: F401
    import torch
    from inference_pipeline_final import InferencePipelineFinal

    torch.set_num_threads(4)
    mod = InferencePipelineFinal._get_first_tf_cbl_module(None)
    with np.load(evidence_path, allow_pickle=False) as evidence:
        x = evidence["fps_point_features"]
        masks = evidence["fps_tooth_mask_logits_sum"]
        clusters = evidence["fps_final_instance_labels"]
        old_logits = evidence["fps_semantic_logits_by_checkpoint"]
        fps = evidence["fps_vertex_indices"]
    if (
        x.shape != (24000, 6)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or fps.shape != (len(x),)
        or clusters.shape != (len(x),)
        or fps.dtype.kind not in "iu"
        or clusters.dtype.kind not in "iu"
        or np.any(fps < 0)
        or np.any(clusters < 0)
        or len(np.unique(fps)) != len(fps)
    ):
        raise IdentityPreviewError("TGNet sampled geometry and source indices are invalid.")
    official, preview = infer_logits(
        torch, mod, x, [official_checkpoint_root / n for n in OFFICIAL_SEMANTIC], paths
    )
    if official.shape != old_logits.shape or not np.allclose(
        official, old_logits, atol=2e-5, rtol=1e-5
    ):
        raise IdentityPreviewError("Official semantic logits do not match the saved evidence.")
    old_ordinal = ordinal_labels(old_logits.sum(axis=0), masks)
    preview_ordinal = ordinal_labels(preview.sum(axis=0), masks)
    baseline = decode(x[:, :3], clusters, old_ordinal, args.arch)
    candidate = decode(x[:, :3], clusters, preview_ordinal, args.arch)
    with output_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            fps_vertex_indices=fps,
            sample_instances=clusters,
            official_fdi=baseline,
            proposed_fdi=candidate,
            official_ordinal=old_ordinal,
            candidate_ordinal=preview_ordinal,
            candidate_logits=preview,
        )
    print(
        json.dumps({"official_max_abs_logit_delta": float(np.max(np.abs(official - old_logits)))}),
        flush=True,
    )


if __name__ == "__main__":
    main()
