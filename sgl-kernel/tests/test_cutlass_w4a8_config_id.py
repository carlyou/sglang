"""Tests for CUTLASS W4A8 MoE auto-tuning config_id dispatch.

Tests:
1. Config loader: JSON loading and nearest-M lookup
2. Config ID dispatch: each config_id produces valid output
3. Fallback: config_id=-1 produces identical output to default dispatch
"""

import json
import os
import sys
import tempfile

import pytest
import torch

# GPU-dependent imports are deferred to avoid import errors on non-Hopper machines
sys.path.insert(0, os.path.dirname(__file__))


def _import_gpu_deps():
    """Lazily import GPU-dependent modules."""
    from sgl_kernel import cutlass_w4a8_moe_mm

    from sglang.jit_kernel.per_tensor_quant_fp8 import per_tensor_quant_fp8

    return cutlass_w4a8_moe_mm, per_tensor_quant_fp8


try:
    from utils import is_hopper
except ImportError:

    def is_hopper():
        if not torch.cuda.is_available():
            return False
        return torch.cuda.get_device_capability()[0] == 9


try:
    from sglang.srt.layers.moe.cutlass_gemm_config import (
        get_cutlass_gemm_configs,
        try_get_optimal_cutlass_config,
    )
except ImportError:
    # When running outside a full sglang install, load the module directly
    import importlib.util

    _config_path = os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "python",
            "sglang",
            "srt",
            "layers",
            "moe",
            "cutlass_gemm_config.py",
        )
    )
    _spec = importlib.util.spec_from_file_location("cutlass_gemm_config", _config_path)
    # Provide a stub for get_device_name before loading the module
    import types

    _utils_stub = types.ModuleType("sglang.srt.utils")
    _utils_stub.get_device_name = lambda: (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    )
    sys.modules["sglang.srt.utils"] = _utils_stub
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    get_cutlass_gemm_configs = _mod.get_cutlass_gemm_configs
    try_get_optimal_cutlass_config = _mod.try_get_optimal_cutlass_config


def pack_int4_values_to_int8(int4_values_interleaved: torch.Tensor) -> torch.Tensor:
    input_tensor_int8 = int4_values_interleaved.to(torch.int8)
    low_nibbles = input_tensor_int8[..., 0::2]
    high_nibbles = input_tensor_int8[..., 1::2]
    packed_tensor = (high_nibbles << 4) | (low_nibbles & 0x0F)
    return packed_tensor.to(torch.int8)


def pack_interleave(num_experts, ref_weight, ref_scale):
    n, k = ref_weight.shape[1], ref_weight.shape[2]
    weight = pack_int4_values_to_int8(ref_weight.cpu()).cuda()
    w_q = weight.view((num_experts, n, k // 2)).view(torch.int8).contiguous()

    alignment = 4 if k % 512 == 0 else 1
    scale_interleaved = ref_scale.reshape(
        ref_scale.shape[0],
        ref_scale.shape[1],
        (ref_scale.shape[2] // alignment),
        alignment,
    )
    scale_interleaved = scale_interleaved.permute(0, 2, 1, 3)
    scale_interleaved = scale_interleaved.reshape(
        ref_scale.shape[0],
        ref_scale.shape[2] // alignment,
        ref_scale.shape[1] * alignment,
    )
    w_scale = scale_interleaved.contiguous()
    return w_q, w_scale


def _per_tensor_quant_fp8(x):
    x_q = torch.empty_like(x, device=x.device, dtype=torch.float8_e4m3fn)
    x_s = torch.empty(1, device=x.device, dtype=torch.float32)
    per_tensor_quant_fp8(x, x_q, x_s, is_static=False)
    return x_q, x_s


def _setup_gemm_data(batch_size, n, k, num_experts):
    """Create test data for a grouped GEMM."""
    torch.manual_seed(42)
    dtype = torch.bfloat16
    device = "cuda"

    a = torch.randn(batch_size, k, dtype=dtype, device=device)
    ref_w = torch.randint(-8, 8, (num_experts, n, k), dtype=torch.int8, device=device)
    ref_w_scale = (
        torch.randn(num_experts, n, k // 128, dtype=dtype, device=device) * 0.005
    )

    w, w_scale = pack_interleave(num_experts, ref_w, ref_w_scale)

    experts_selection_result = torch.randint(
        0, num_experts, (batch_size,), device=device
    )
    permutation = torch.argsort(experts_selection_result)
    expert_token_counts = torch.bincount(
        experts_selection_result, minlength=num_experts
    )

    problem_sizes = []
    for i in range(num_experts):
        problem_sizes.append([n, expert_token_counts[i].item(), k])
    problem_sizes = torch.tensor(problem_sizes, dtype=torch.int32, device=device)

    expert_offsets = []
    offset = 0
    for i in range(num_experts):
        expert_offsets.append(offset)
        offset += problem_sizes[i][1].item()
    expert_offsets = torch.tensor(expert_offsets, dtype=torch.int32, device=device)

    a_q, a_scale = _per_tensor_quant_fp8(a)
    a_q_perm = a_q[permutation]

    a_strides = torch.full((num_experts, 3), k, device=device, dtype=torch.int64)
    c_strides = torch.full((num_experts, 3), n, device=device, dtype=torch.int64)

    return {
        "a_q_perm": a_q_perm,
        "w": w,
        "a_scale": a_scale,
        "w_scale": w_scale,
        "expert_offsets": expert_offsets,
        "problem_sizes": problem_sizes,
        "a_strides": a_strides,
        "b_strides": a_strides,
        "c_strides": c_strides,
        "s_strides": c_strides,
        "permutation": permutation,
        "n": n,
        "batch_size": batch_size,
    }


# ============================================================
# Test 1: Config loader unit tests (no GPU needed)
# ============================================================


class TestConfigLoader:
    def test_no_config_returns_none(self):
        """With no config file, get_cutlass_gemm_configs returns None."""
        # Clear lru_cache
        get_cutlass_gemm_configs.cache_clear()
        configs = get_cutlass_gemm_configs("w4a8_moe", 99999, 99999)
        assert configs is None

    def test_fallback_returns_minus_one(self):
        """With no config file, try_get_optimal_cutlass_config returns -1."""
        get_cutlass_gemm_configs.cache_clear()
        result = try_get_optimal_cutlass_config("w4a8_moe", 99999, 99999, 64)
        assert result == -1

    def test_load_config_from_env(self):
        """Test loading a config file via SGLANG_CUTLASS_CONFIG_DIR env var."""
        get_cutlass_gemm_configs.cache_clear()
        with tempfile.TemporaryDirectory() as tmpdir:
            config_data = {
                "1": {"config_id": 6},
                "32": {"config_id": 2},
                "128": {"config_id": 5},
            }
            # We need the device name to create the right filename
            from sglang.srt.utils import get_device_name

            device_name = get_device_name().replace(" ", "_")
            filename = f"kernel=w4a8_moe,N=4096,K=7168,device_name={device_name}.json"
            filepath = os.path.join(tmpdir, filename)
            with open(filepath, "w") as f:
                json.dump(config_data, f)

            old_env = os.environ.get("SGLANG_CUTLASS_CONFIG_DIR")
            try:
                os.environ["SGLANG_CUTLASS_CONFIG_DIR"] = tmpdir
                get_cutlass_gemm_configs.cache_clear()

                configs = get_cutlass_gemm_configs("w4a8_moe", 4096, 7168)
                assert configs is not None
                assert 1 in configs
                assert configs[1]["config_id"] == 6
                assert configs[32]["config_id"] == 2
                assert configs[128]["config_id"] == 5

                # Test nearest-M lookup
                result = try_get_optimal_cutlass_config("w4a8_moe", 4096, 7168, 20)
                assert result == 2  # nearest to 20 is 32

                result = try_get_optimal_cutlass_config("w4a8_moe", 4096, 7168, 2)
                assert result == 6  # nearest to 2 is 1

                result = try_get_optimal_cutlass_config("w4a8_moe", 4096, 7168, 100)
                assert result == 5  # nearest to 100 is 128
            finally:
                if old_env is not None:
                    os.environ["SGLANG_CUTLASS_CONFIG_DIR"] = old_env
                else:
                    os.environ.pop("SGLANG_CUTLASS_CONFIG_DIR", None)
                get_cutlass_gemm_configs.cache_clear()


# ============================================================
# Test 2: Each config_id produces valid (non-NaN, non-Inf) output
# ============================================================

# Only test configs that work with K%512==0 (IDs 0-7, 12-14, 16)
# and configs for K%512!=0 (IDs 8-11, 15)
_K512_CONFIG_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 16]
_K128_CONFIG_IDS = [8, 9, 10, 11, 15]
# Note: config_id 12 uses cluster 1x2x1 (N-dim cluster), 13 is PP 64x32x512,
# 14 is PP 64x64x512, 15 is PP 64x32x128, 16 is CO 64x32x512


@pytest.mark.skipif(not is_hopper(), reason="SM90 only")
@pytest.mark.parametrize("config_id", _K512_CONFIG_IDS)
def test_config_id_valid_output_k512(config_id):
    """Each config_id with K%512==0 should produce finite output."""
    batch_size, n, k, num_experts = 16, 512, 512, 2
    data = _setup_gemm_data(batch_size, n, k, num_experts)

    c = torch.empty((batch_size, n), dtype=torch.bfloat16, device="cuda")
    cutlass_w4a8_moe_mm(
        c,
        data["a_q_perm"],
        data["w"],
        data["a_scale"],
        data["w_scale"],
        data["expert_offsets"],
        data["problem_sizes"],
        data["a_strides"],
        data["b_strides"],
        data["c_strides"],
        data["s_strides"],
        128,
        8,
        config_id,
    )
    assert torch.isfinite(c).all(), f"config_id={config_id} produced non-finite values"


@pytest.mark.skipif(not is_hopper(), reason="SM90 only")
@pytest.mark.parametrize("config_id", _K128_CONFIG_IDS)
def test_config_id_valid_output_k128(config_id):
    """Each config_id with K%512!=0 should produce finite output."""
    batch_size, n, k, num_experts = 16, 512, 256, 2
    data = _setup_gemm_data(batch_size, n, k, num_experts)

    c = torch.empty((batch_size, n), dtype=torch.bfloat16, device="cuda")
    cutlass_w4a8_moe_mm(
        c,
        data["a_q_perm"],
        data["w"],
        data["a_scale"],
        data["w_scale"],
        data["expert_offsets"],
        data["problem_sizes"],
        data["a_strides"],
        data["b_strides"],
        data["c_strides"],
        data["s_strides"],
        128,
        8,
        config_id,
    )
    assert torch.isfinite(c).all(), f"config_id={config_id} produced non-finite values"


# ============================================================
# Test 3: config_id=-1 fallback produces same output as before
# ============================================================


@pytest.mark.skipif(not is_hopper(), reason="SM90 only")
@pytest.mark.parametrize("batch_size", [4, 16, 64])
def test_default_fallback_identical(batch_size):
    """config_id=-1 should produce the exact same output (bitwise) as the
    original hardcoded dispatch, which is also config_id=-1."""
    n, k, num_experts = 512, 512, 4
    data = _setup_gemm_data(batch_size, n, k, num_experts)

    # Run with config_id=-1 (default)
    c_default = torch.empty((batch_size, n), dtype=torch.bfloat16, device="cuda")
    cutlass_w4a8_moe_mm(
        c_default,
        data["a_q_perm"],
        data["w"],
        data["a_scale"],
        data["w_scale"],
        data["expert_offsets"],
        data["problem_sizes"],
        data["a_strides"],
        data["b_strides"],
        data["c_strides"],
        data["s_strides"],
        128,
        8,
        -1,
    )

    # Run again with config_id=-1
    c_again = torch.empty((batch_size, n), dtype=torch.bfloat16, device="cuda")
    cutlass_w4a8_moe_mm(
        c_again,
        data["a_q_perm"],
        data["w"],
        data["a_scale"],
        data["w_scale"],
        data["expert_offsets"],
        data["problem_sizes"],
        data["a_strides"],
        data["b_strides"],
        data["c_strides"],
        data["s_strides"],
        128,
        8,
        -1,
    )

    torch.testing.assert_close(c_default, c_again, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
