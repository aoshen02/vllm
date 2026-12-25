# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 differential & compile tests for fused 4-stream postmix residual LoRA."""

import pytest
import torch

from vllm.lora.ops.triton_ops import rocm_fused_lora as rfl
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("pm_3d", [False, True])
def test_postmix_residual_add_matches_fp32_and_zero_leak(
    rank: int, pm_3d: bool
) -> None:
    torch.manual_seed(rank)
    m, k, h, hc = 16, 1024, 512, 4
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.25
    la = (torch.randn(2, 1, rank, k, dtype=torch.bfloat16, device="cuda") * 0.05,)
    lb = (torch.randn(2, 1, h, rank, dtype=torch.bfloat16, device="cuda") * 0.05,)
    res0 = torch.randn(m, hc, h, dtype=torch.bfloat16, device="cuda")
    post_mix = torch.randn(m, hc, dtype=torch.float32, device="cuda")
    pm_in = post_mix.unsqueeze(-1) if pm_3d else post_mix
    slots = torch.tensor(
        [0 if i % 2 == 0 else -1 for i in range(m)], dtype=torch.int32, device="cuda"
    )
    meta = LoRAKernelMeta.make(2, m, device="cuda")
    meta.prepare_tensors(slots)

    res = res0.clone()
    rfl.rocm_fused_lora_postmix_residual_add(
        res, pm_in, x, None, la, lb, meta, specialize_active_lora=True
    )
    assert torch.equal(res[slots == -1], res0[slots == -1])

    delta = torch.zeros(m, h, dtype=torch.float32, device="cuda")
    for i in range(m):
        if slots[i] == 0:
            delta[i] = (x[i].float() @ la[0][0, 0].float().t()) @ lb[0][
                0, 0
            ].float().t()
    expected = res0.float() + post_mix.unsqueeze(-1) * delta.unsqueeze(1)
    rel_l2 = (res.float() - expected).norm() / (expected.norm() + 1e-8)
    assert float(rel_l2) < 5e-3

    if rank == 32 and not pm_3d:
        res_c = res0.clone()

        @torch.compile(fullgraph=True)
        def compiled_pm(r: torch.Tensor, pm: torch.Tensor, inp: torch.Tensor):
            rfl.rocm_fused_lora_postmix_residual_add(
                r, pm, inp, None, la, lb, meta, specialize_active_lora=True
            )
            return r

        assert torch.equal(compiled_pm(res_c, pm_in, x), res)
