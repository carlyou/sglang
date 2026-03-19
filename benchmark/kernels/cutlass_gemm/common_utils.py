"""Utilities for CUTLASS GEMM auto-tuning.

Provides the canonical config registry, file naming, and default batch sizes
used by the tuning script.
"""

import json
from typing import Any, Dict, List, TypedDict

from sglang.srt.layers.moe.cutlass_gemm_config import get_cutlass_config_file_name
from sglang.srt.utils import get_device_name


class CutlassConfigEntry(TypedDict):
    config_id: int
    schedule: str  # "PP" or "CO"
    tile_m: int
    tile_n: int
    tile_k: int
    cluster_m: int
    cluster_n: int
    cluster_k: int


# Canonical registry of all pre-compiled W4A8 MoE configs on SM90.
# Each entry maps a config_id to its template parameters.
_W4A8_MOE_SM90_CONFIGS: List[CutlassConfigEntry] = [
    # Existing configs (IDs 0-11)
    {
        "config_id": 0,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 32,
        "tile_k": 512,
        "cluster_m": 2,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 1,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 16,
        "tile_k": 512,
        "cluster_m": 2,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 2,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 16,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 3,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 32,
        "tile_k": 512,
        "cluster_m": 2,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 4,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 64,
        "tile_k": 512,
        "cluster_m": 2,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 5,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 64,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 6,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 16,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 7,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 32,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 8,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 16,
        "tile_k": 128,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 9,
        "schedule": "PP",
        "tile_m": 128,
        "tile_n": 32,
        "tile_k": 128,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 10,
        "schedule": "PP",
        "tile_m": 128,
        "tile_n": 32,
        "tile_k": 128,
        "cluster_m": 2,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 11,
        "schedule": "PP",
        "tile_m": 128,
        "tile_n": 64,
        "tile_k": 128,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    # New configs for expanded search space (IDs 12-16)
    {
        "config_id": 12,
        "schedule": "CO",
        "tile_m": 128,
        "tile_n": 64,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 2,
        "cluster_k": 1,
    },
    {
        "config_id": 13,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 32,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 14,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 15,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 32,
        "tile_k": 128,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
    {
        "config_id": 16,
        "schedule": "PP",
        "tile_m": 64,
        "tile_n": 32,
        "tile_k": 512,
        "cluster_m": 1,
        "cluster_n": 1,
        "cluster_k": 1,
    },
]


def get_cutlass_config_registry(
    kernel_type: str,
    sm_version: int = 90,
) -> List[CutlassConfigEntry]:
    """Return the list of pre-compiled configs for a given kernel type and SM."""
    if kernel_type == "w4a8_moe" and sm_version == 90:
        return _W4A8_MOE_SM90_CONFIGS
    raise ValueError(f"Unknown kernel_type={kernel_type}, sm_version={sm_version}")


def get_config_ids(kernel_type: str, sm_version: int = 90) -> List[int]:
    """Return just the config_id values for the given kernel."""
    return [
        c["config_id"] for c in get_cutlass_config_registry(kernel_type, sm_version)
    ]


def save_configs(
    configs: Dict[int, Any],
    filename: str,
) -> None:
    """Write best configs to a JSON file."""
    print(f"Writing best config to {filename}...")
    with open(filename, "w") as f:
        json.dump(configs, f, indent=4)
        f.write("\n")


def get_default_batch_sizes() -> List[int]:
    return [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
