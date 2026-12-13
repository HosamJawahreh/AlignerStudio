"""Versioned, review-only classifier replay for verified TGNet instance groups."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np

from adapters.toothgroupnet.contract import OFFICIAL_REVISION, sha256_file
from domain.resource_paths import resource_path

MODEL_VERSION = "tgnet-phase3-1.15-v1"
DECODER_SHA256 = "b6fcf6064aebc69e55d3ec0278eddb1d516f8558f3da82d88c19eccbb237b756"
ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = resource_path("models", "tgnet_phase3_identity")
PHASE3_HASHES = {
    "semantic_ensemble_member_0.pth": (
        "2e584bf9a3324a0ce6455afe7e23ade82c817359f354c8cae32901a40b5650fc"
    ),
    "semantic_ensemble_member_1.pth": (
        "531a0d3552de081dbf38192bf67d879b3bbf4f337ddd9a95fad4b34a9a70f94b"
    ),
}
OFFICIAL_SEMANTIC = (
    "0809_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5",
    "0809_reverse_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5",
)
HEAD = "first_ins_cent_model.cls_head.cls."
THIRD_MOLARS = frozenset({18, 28, 38, 48})


class IdentityPreviewError(RuntimeError):
    """Preview cannot be mapped to this official run."""


def checkpoint_paths():
    paths = tuple(WEIGHTS_DIR / name for name in PHASE3_HASHES)
    for path, expected in zip(paths, PHASE3_HASHES.values(), strict=True):
        if not path.is_file() or sha256_file(path) != expected:
            raise IdentityPreviewError(f"Verified Phase 3 checkpoint unavailable: {path.name}")
    return paths


def load_identity_decoder(path: Path):
    """Run the exact native cluster identity step on frozen TGNet inputs."""
    from sklearn.decomposition import PCA

    if sha256_file(path) != DECODER_SHA256:
        raise IdentityPreviewError("TGNet identity decoder differs from the verified source.")
    source = path.read_text(encoding="utf-8")
    node = ast.parse(source, filename=str(path))
    pipeline = next(
        n for n in node.body if isinstance(n, ast.ClassDef) and n.name == "InferencePipelineFinal"
    )
    call = next(n for n in pipeline.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    start = source[: source.index("        gin_mean = ")].count("\n") + 1
    end = (
        source[: source.index("        new_sem_labels = new_sem_labels.astype(int)")].count("\n")
        + 1
    )
    statements = [n for n in call.body if start <= n.lineno <= end]
    if not statements or statements[0].lineno != start or statements[-1].end_lineno != end:
        raise IdentityPreviewError("Cannot bind TGNet's native identity decoder.")
    step = compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")

    def decode(points, instances, ordinal, arch):
        if (
            arch not in {"upper", "lower"}
            or points.shape != (len(instances), 3)
            or instances.shape != ordinal.shape
        ):
            raise IdentityPreviewError("Invalid sampled identity evidence.")
        xyz = np.asarray(points, dtype=np.float64)
        local = {
            "first_xyz": xyz,
            "first_sem_xyz": xyz,
            "first_ps_label": instances.copy(),
            "first_sem_label": ordinal,
        }
        exec(step, {"np": np, "PCA": PCA}, local)
        result = local["new_sem_labels"].astype(np.int32)
        result[result >= 9] += 2
        result[result > 0] += 10 if arch == "upper" else 30
        valid = (
            [0, *range(11, 19), *range(21, 29)]
            if arch == "upper"
            else [0, *range(31, 39), *range(41, 49)]
        )
        if not np.isin(result, valid).all():
            raise IdentityPreviewError("Decoded labels fall outside the arch's FDI domain.")
        return result

    return decode


def ordinal_labels(logits: np.ndarray, mask_logits: np.ndarray) -> np.ndarray:
    if (
        logits.ndim != 2
        or logits.shape[1] != 10
        or mask_logits.shape != (len(logits), 2)
        or not np.isfinite(logits).all()
        or not np.isfinite(mask_logits).all()
    ):
        raise IdentityPreviewError("TGNet logit or mask evidence is invalid.")
    return np.where(mask_logits.argmax(axis=1) != 0, logits[:, 1:].argmax(axis=1) + 1, 0).astype(
        np.int32
    )


def bind_face_proposals(
    face_ids, instances, official, sample_instances, baseline, candidate, direct
):
    """Expose a proposal only when its native instance is explicitly mapped."""
    if (
        face_ids.shape != instances.shape
        or official.shape != instances.shape
        or not np.array_equal(face_ids, np.arange(len(instances)))
        or not (sample_instances.shape == baseline.shape == candidate.shape == direct.shape)
    ):
        raise IdentityPreviewError("Exact source-face correspondence is missing.")
    overlay = np.asarray(official, dtype=np.int32).copy()
    rows = []
    for group in np.unique(instances[instances > 0]):
        face_mask = instances == group
        known = face_mask & (official > 0)
        points = (sample_instances == group) & direct
        originals = np.unique(official[known])
        old_sample = np.unique(baseline[points])
        new_sample = np.unique(candidate[points])
        bound = (
            len(originals) == len(old_sample) == len(new_sample) == 1
            and int(originals[0]) == int(old_sample[0]) > 0
            and int(new_sample[0]) > 0
        )
        proposed = int(new_sample[0]) if bound else None
        previous = int(originals[0]) if len(originals) == 1 else None
        if proposed is not None:
            overlay[known] = proposed
        flags = []
        if not bound:
            flags.append("unresolved_instance_binding")
        if proposed in THIRD_MOLARS:
            flags.append("third_molar_presence_unverified")
        rows.append(
            {
                "instance_id": int(group),
                "official_fdi": previous,
                "proposed_fdi": proposed,
                "source_face_count": int(face_mask.sum()),
                "direct_sample_count": int(points.sum()),
                "requires_review": True,
                "flags": flags,
            }
        )
    # Multiple instances with the same suggested identity are visible to the doctor.
    # The evidence does not establish whether these are fragments or distinct teeth.
    counts = Counter(row["proposed_fdi"] or row["official_fdi"] for row in rows)
    for row in rows:
        identity = row["proposed_fdi"] or row["official_fdi"]
        if identity is not None and counts[identity] > 1:
            row["flags"].append("duplicate_fdi_proposal")
    if not np.array_equal(overlay[instances <= 0], official[instances <= 0]):
        raise IdentityPreviewError("A non-tooth face changed identity.")
    return overlay, rows


def model_provenance() -> dict:
    return {
        "name": "TGNet Phase 3 · 1.15",
        "version": MODEL_VERSION,
        "official_source_revision": OFFICIAL_REVISION,
        "identity_decoder_sha256": DECODER_SHA256,
        "checkpoint_sha256": dict(PHASE3_HASHES),
        "requires_review": True,
    }
