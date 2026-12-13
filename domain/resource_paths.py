"""Central resolution for local resources kept outside the application tree."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

ALIGNER_RESOURCES_ROOT_ENV = "ALIGNER_RESOURCES_ROOT"
DEFAULT_ALIGNER_RESOURCES_ROOT = Path(
    "/home/hjawahreh/Desktop/Projects/AlignerStudioResources"
)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROTECTED_SCAN_HASHES = {
    "upper": "27e179d7b1e4357b0847010b1cf3c81ac116f9a69a20147952ad397905c36b5a",
    "lower": "ca5c5a3f7dad113575caa679289d13be667e9894f81bd9f9d0e46ea45c300448",
}
_MIGRATED_RESOURCE_MOUNTS = (
    (_PROJECT_ROOT / "services" / "api" / "data", ("api-data",)),
    (_PROJECT_ROOT / ".research" / "tmp" / "official_real_case_stage2_verified_v1",
     ("fixtures", "official_real_case_stage2_verified_v1")),
    (_PROJECT_ROOT / ".research" / "tmp" / "verified_segmentation_demo",
     ("fixtures", "verified_segmentation_demo")),
    (_PROJECT_ROOT / ".research" / "tmp" / "screen2_precomputed_release",
     ("fixtures", "screen2_precomputed_release")),
    (_PROJECT_ROOT / ".research" / "s7_3_premium_geometry_20261209",
     ("research", "s7_3_premium_geometry_20261209")),
    (_PROJECT_ROOT / ".research" / "s7_5_geometry_integration_20261209T163734Z",
     ("research", "s7_5_geometry_integration_20261209T163734Z")),
    (_PROJECT_ROOT / ".research" / "s7_7_generator_runs",
     ("research", "s7_7_generator_runs")),
    (_PROJECT_ROOT / ".research" / "tgnet_cpu_kernels", ("runtime", "tgnet_cpu_kernels")),
    (_PROJECT_ROOT / ".research", ("research",)),
    (_PROJECT_ROOT / "data", ("data",)),
)


@lru_cache(maxsize=8)
def _verified_protected_scan(root: Path, arch: str) -> Path | None:
    path = root / "source_scans" / f"{arch}jaw.stl"
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path if digest == _PROTECTED_SCAN_HASHES[arch] else None


def resource_root() -> Path:
    configured = str(os.environ.get(ALIGNER_RESOURCES_ROOT_ENV) or "").strip()
    return Path(configured).expanduser().resolve() if configured else DEFAULT_ALIGNER_RESOURCES_ROOT


def resource_path(*parts: str) -> Path:
    root = resource_root()
    for part in parts:
        component = Path(part)
        if component.is_absolute() or ".." in component.parts:
            raise ValueError(f"Resource path must stay beneath {root}: {part}")
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Resource path escapes {root}: {path}")
    return path


def rebase_resource_references(value: Any) -> Any:
    """Rebase serialized paths from copied resource trees without touching source data."""
    if isinstance(value, dict):
        rebased = {key: rebase_resource_references(item) for key, item in value.items()}
        source_path = rebased.get("source_mesh_path")
        source_hash = rebased.get("source_mesh_sha256")
        if isinstance(source_path, str) and isinstance(source_hash, str):
            path = Path(source_path)
            for arch, expected_hash in _PROTECTED_SCAN_HASHES.items():
                if (
                    source_hash == expected_hash
                    and path.name.endswith(f"-{arch}jaw.stl")
                ):
                    verified = _verified_protected_scan(resource_root(), arch)
                    if verified is not None:
                        rebased["source_mesh_path"] = str(verified)
                    break
        return rebased
    if isinstance(value, list):
        return [rebase_resource_references(item) for item in value]
    if not isinstance(value, str):
        return value

    path = Path(value)
    if not path.is_absolute():
        return value
    for source_root, resource_parts in _MIGRATED_RESOURCE_MOUNTS:
        try:
            relative = path.relative_to(source_root)
        except ValueError:
            continue
        return str(resource_path(*resource_parts, *relative.parts))
    return value
