# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ROCm DeepSeek-V4.1 + DSpark batch-invariance (BI=1) invariants."""

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.kernels.linear.mxfp8 import rocm_native
from vllm.v1.attention.ops import rocm_aiter_mla_sparse


def test_rocm_native_bi1_pins_block_k_across_batch_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    for k in (1280, 2048, 2304, 5120, 8192):
        expected_bk = 256 if k % 256 == 0 else 128
        bks = {
            rocm_native._select_cfg(m, 5120, k)[2]
            for m in (1, 16, 64, 128, 256, 1024, 4096)
        }
        assert bks == {expected_bk}


def test_rocm_sparse_mla_and_woa_bi1_pin_splits_and_block_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    for q in (1, 8, 64, 512):
        assert rocm_aiter_mla_sparse._decode_num_splits(q, 4, 256.0, 512.0) == 1
        assert rocm_aiter_mla_sparse._decode_gfx950_num_splits(q, 4, 256.0, 512.0) == 1
        assert (
            rocm_aiter_mla_sparse.rocm_sparse_decode_bf16_num_splits(q, 64, 1024) == 1
        )
    bks = {
        rocm_aiter_mla_sparse._mxfp8_wo_a_bmm_config(m, 4)[2]
        for m in (1, 16, 64, 256, 1024, 4096)
    }
    assert bks == {256}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_mean_dim_large_grid_no_uint32_overflow_and_batch_invariant() -> None:
    from vllm.model_executor.determinism.batch_invariant import mean_dim

    torch.manual_seed(0)
    # 32768 * 5120 * 256 = 42.95B > UINT32_MAX: crashed 1D grid on HIP.
    x = torch.randn(32768, 4, 5120, dtype=torch.bfloat16, device="cuda")
    out_large = mean_dim(x, dim=1)
    out_single = mean_dim(x[:1], dim=1)
    assert out_large.shape == (32768, 5120)
    assert torch.equal(out_large[:1], out_single)
    # Boundary cases: empty output and empty reduction dim.
    assert mean_dim(x[:0], dim=1).shape == (0, 5120)
    assert torch.isnan(mean_dim(x[:2, :0, :4], dim=1)).all()
