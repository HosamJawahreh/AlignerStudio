"""Pinned local runtime contract for the official ToothGroupNetwork FinalModel."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from domain.resource_paths import resource_path


OFFICIAL_REVISION = "f184332d358af44dd5f96585020a6aa1d6aeb1ca"
CHECKPOINTS = {
    "0805_bd_cbl_normal_rand_crop_4608_val.h5": "08a6a7cc70321e1caafda42d80079ee33fe06672ecf33ebd59a89ac576771a07",
    "0707_cosannealing_val.h5": "05fe167662da1cb9d41a5494eb56cc96506421a72e2272c54ead7f5fda5aa276",
    "0809_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5": "b9886d1a2f0eb93e8302805ae54ea1c1d9260d74d4c8e9f77d6a94b5c881c727",
    "0809_reverse_sched_v2_fixed_Flip(fixed)_weight0.1_val.h5": "099788fc67e6a1cecff6fa7f5470c85c988d0e01dcbe56c4f461ef991ead0c0f",
    "0805_mask_model_val.h5": "95125d86b6f9e3aaed5f8a94182691608eb83bb14b77f41a1531923b5cd10647",
    "0808_sched_fixed_tf_cbl_2.0_second_Flip_val.h5": "6845ded644fd1cae10294be39f759ee52ba784fd71d53c5d7b887d721f9510ce",
    "0809_reverse_sched_fixed_tf_cbl_2.0_second_Flip_val.h5": "29120d31ff729b8d3ce081187f49468a9e85b48861a55cb46adc002760617868",
}


class ToothGroupNetworkUnavailable(RuntimeError):
    """Raised when the pinned official runtime cannot be used safely."""


def checkpoint_root() -> Path:
    return resource_path("models", "toothgroupnetwork", "ckpts")


def ensure_runtime_working_directory() -> Path:
    checkpoints = checkpoint_root()
    if not checkpoints.is_dir():
        raise ToothGroupNetworkUnavailable(
            f"ToothGroupNetwork checkpoints are missing from the resource root: {checkpoints}"
        )
    working_directory = resource_path("runtime", "toothgroupnetwork")
    working_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_link = working_directory / "ckpts"
    if not checkpoint_link.exists() and not checkpoint_link.is_symlink():
        try:
            checkpoint_link.symlink_to(checkpoints, target_is_directory=True)
        except FileExistsError:
            pass
    if (
        not checkpoint_link.is_symlink()
        or checkpoint_link.resolve(strict=True) != checkpoints.resolve(strict=True)
    ):
        raise ToothGroupNetworkUnavailable(
            f"TGNet runtime checkpoint link is invalid: {checkpoint_link}"
        )
    return working_directory


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ToothGroupNetworkRuntime:
    source_root: Path
    python: Path
    checkpoint_hashes: dict[str, str]
    checkpoint_bundle_sha256: str
    source_revision: str
    runner_script: Path


def load_runtime() -> ToothGroupNetworkRuntime:
    repo_root = Path(__file__).resolve().parents[2]
    source_root = Path(
        os.environ.get(
            "ALIGNERSTUDIO_TGNET_ROOT",
            str(resource_path("research", "toothgroupnetwork_challenge")),
        )
    ).expanduser().resolve()
    # Keep the venv symlink path intact. Resolving it can make CPython skip
    # pyvenv.cfg and import the system interpreter without the model packages.
    python = Path(
        os.environ.get(
            "ALIGNERSTUDIO_TGNET_PYTHON", str(source_root / ".venv" / "bin" / "python")
        )
    ).expanduser()
    runner_script = repo_root / "adapters" / "toothgroupnet" / "official_cpu_runner.py"
    if not python.is_file():
        raise ToothGroupNetworkUnavailable(
            f"ToothGroupNetwork runtime environment is missing: {python}. "
            "Install the pinned challenge environment before retrying."
        )
    if not runner_script.is_file():
        raise ToothGroupNetworkUnavailable(f"ToothGroupNetwork runner is missing: {runner_script}")

    revision = _git_revision(source_root)
    if revision != OFFICIAL_REVISION:
        raise ToothGroupNetworkUnavailable(
            f"ToothGroupNetwork source revision mismatch: expected {OFFICIAL_REVISION}, got {revision or 'unavailable'}."
        )

    hashes: dict[str, str] = {}
    ckpt_dir = checkpoint_root()
    for name, expected in CHECKPOINTS.items():
        path = ckpt_dir / name
        if not path.is_file():
            raise ToothGroupNetworkUnavailable(f"Official checkpoint is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ToothGroupNetworkUnavailable(
                f"Official checkpoint hash mismatch for {name}: expected {expected}, got {actual}."
            )
        hashes[name] = actual
    bundle = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return ToothGroupNetworkRuntime(
        source_root=source_root,
        python=python,
        checkpoint_hashes=hashes,
        checkpoint_bundle_sha256=bundle,
        source_revision=revision,
        runner_script=runner_script,
    )


def _git_revision(source_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None
