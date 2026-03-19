# SPDX-License-Identifier: Apache-2.0
"""Config loader for auto-tuned CUTLASS GEMM kernels.

Mirrors the Triton MoE config loading pattern in fused_moe_triton_config.py.
Loads JSON config files mapping batch sizes (M) to optimal config_ids for
pre-compiled CUTLASS template instantiations.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Any, Dict, Optional

from sglang.srt.utils import get_device_name

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "cutlass_gemm_configs"
)


def get_cutlass_config_file_name(
    kernel_type: str,
    N: int,
    K: int,
) -> str:
    """Generate the config filename for a given kernel type and shape.

    Format: kernel={kernel_type},N={N},K={K},device_name={device}.json
    """
    device_name = get_device_name().replace(" ", "_")
    return f"kernel={kernel_type},N={N},K={K},device_name={device_name}.json"


@functools.lru_cache
def get_cutlass_gemm_configs(
    kernel_type: str,
    N: int,
    K: int,
) -> Optional[Dict[int, Any]]:
    """Load optimal CUTLASS GEMM configs from a JSON file.

    Returns a dict mapping batch sizes (M) to config dicts containing
    at minimum a 'config_id' field. Returns None if no config file found.
    """
    json_file_name = get_cutlass_config_file_name(kernel_type, N, K)

    config_dir = os.environ.get("SGLANG_CUTLASS_CONFIG_DIR", _DEFAULT_CONFIG_DIR)
    config_file_path = os.path.join(config_dir, json_file_name)

    if os.path.exists(config_file_path):
        with open(config_file_path) as f:
            logger.info(f"Using CUTLASS GEMM config from {config_file_path}.")
            return {int(key): val for key, val in json.load(f).items()}

    logger.debug(
        "No CUTLASS GEMM config found at %s, using hardcoded dispatch.",
        config_file_path,
    )
    return None


def try_get_optimal_cutlass_config(
    kernel_type: str,
    N: int,
    K: int,
    M: int,
) -> int:
    """Return the optimal config_id for the given kernel and dimensions.

    Looks up the nearest batch size in the config file. Returns -1 if no
    tuned config is available (falls back to hardcoded dispatch).
    """
    configs = get_cutlass_gemm_configs(kernel_type, N, K)
    if configs is None:
        return -1

    # Find the closest M in the config
    closest_m = min(configs.keys(), key=lambda x: abs(x - M))
    config = configs[closest_m]
    return config.get("config_id", -1)
