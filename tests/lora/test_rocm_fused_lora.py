# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 differential & invariant tests for ROCm fused + hipBLASLt hybrid LoRA."""

import pytest
import torch

import vllm.envs as envs
from vllm.lora.ops.triton_ops import rocm_fused_lora as rfl
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta


def test_split_k_bi1_invariants() -> None:
    # Under BI=1, SPLIT_K must depend solely on K (never M).
    for k in (1280, 2304, 5120, 8192):
        sks = {
            rfl._choose_split_k(k, m, is_mxfp8=False, bi_mode=True)
            for m in (1, 16, 64, 512, 2048, 8192)
        }
        assert len(sks) == 1
        sk = next(iter(sks))
        assert k % (sk * 64) == 0


def test_resolve_addmm_slot_guards_bi1_and_multilora() -> None:
    assert rfl._resolve_addmm_slot(2048, 32768, 32768, 1, 1, True, True, 0) == -1
    assert rfl._resolve_addmm_slot(2048, 32768, 32768, 1, 4, False, True, -2) == -1
    assert rfl._resolve_addmm_slot(256, 32768, 32768, 1, 4, False, True, 2) == 2
    assert rfl._resolve_addmm_slot(768, 4608, 2304, 2, 1, False, True, 0) == 0
    assert rfl._resolve_addmm_slot(768, 5120, 5120, 1, 1, False, True, 0) == -1


def test_h_scratch_growth_retains_replaced_buffer() -> None:
    rfl._SCRATCH_CACHE.clear()
    rfl._PINNED_SCRATCH_HISTORY.clear()
    h1 = rfl._get_scratch("h", (1, 16, 32), torch.bfloat16, torch.device("cpu"))
    ptr1 = h1.data_ptr()
    h2 = rfl._get_scratch("h", (3, 16, 32), torch.bfloat16, torch.device("cpu"))
    assert h2.data_ptr() != ptr1
    assert any(t.data_ptr() == ptr1 for t in rfl._PINNED_SCRATCH_HISTORY)


def _fp32_ref_lora(
    y0: torch.Tensor,
    x: torch.Tensor,
    la: tuple[torch.Tensor, ...],
    lb: tuple[torch.Tensor, ...],
    slots: torch.Tensor,
    scaling: float = 1.0,
) -> torch.Tensor:
    out = y0.float().clone()
    off = 0
    for a_s, b_s in zip(la, lb, strict=True):
        n_sl = b_s.shape[-2]
        for i in range(x.shape[0]):
            s = int(slots[i].item())
            if s < 0:
                continue
            h = (x[i].float() @ a_s[s, 0].float().t()) * scaling
            out[i, off : off + n_sl] += h @ b_s[s, 0].float().t()
        off += n_sl
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("m", [0, 1, 17, 64, 512])
@pytest.mark.parametrize("n_slices", [1, 2])
def test_rocm_fused_lora_bf16_fp32_parity_and_base_zero_leak(
    rank: int, m: int, n_slices: int
) -> None:
    torch.manual_seed(rank * 100 + m)
    k = 1024
    hs = (512,) if n_slices == 1 else (384, 256)
    total_n = sum(hs)
    max_loras = 3

    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.25
    y0 = torch.randn(m, total_n, dtype=torch.bfloat16, device="cuda") * 0.5
    la = tuple(
        torch.randn(max_loras, 1, rank, k, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in hs
    )
    lb = tuple(
        torch.randn(max_loras, 1, n, rank, dtype=torch.bfloat16, device="cuda") * 0.05
        for n in hs
    )

    # Mix base (-1) and multiple adapters (0, 1, 2) to verify base_zero_leak=0.
    slots = torch.tensor(
        [(-1 if i % 3 == 0 else i % max_loras) for i in range(m)],
        dtype=torch.int32,
        device="cuda",
    )
    meta = LoRAKernelMeta.make(max_loras, max(m, 16), device="cuda")
    meta.prepare_tensors(slots)

    y = y0.clone()
    rfl.rocm_fused_lora_dispatch(
        y,
        x,
        None,
        la,
        lb,
        meta,
        specialize_active_lora=True,
        scaling=1.0,
        add_inputs=True,
    )
    ref = _fp32_ref_lora(y0, x, la, lb, slots)
    if m > 0:
        base_rows = slots == -1
        if base_rows.any():
            assert torch.equal(y[base_rows], y0[base_rows])
        rel_l2 = (y.float() - ref).norm() / (ref.norm() + 1e-8)
        assert float(rel_l2) < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_rocm_fused_lora_bi1_bit_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    torch.manual_seed(42)
    rank, k, h = 32, 1024, 512
    x = torch.randn(64, k, dtype=torch.bfloat16, device="cuda") * 0.25
    la = (torch.randn(2, 1, rank, k, dtype=torch.bfloat16, device="cuda") * 0.05,)
    lb = (torch.randn(2, 1, h, rank, dtype=torch.bfloat16, device="cuda") * 0.05,)

    def run_for(n: int) -> torch.Tensor:
        y = torch.zeros(n, h, dtype=torch.bfloat16, device="cuda")
        slots = torch.zeros(n, dtype=torch.int32, device="cuda")
        meta = LoRAKernelMeta.make(2, 64, device="cuda")
        meta.prepare_tensors(slots)
        rfl.rocm_fused_lora_dispatch(
            y, x[:n], None, la, lb, meta, specialize_active_lora=True
        )
        return y

    assert torch.equal(run_for(1), run_for(64)[:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("rank", [8, 32])
def test_rocm_fused_lora_mxfp8_and_fullgraph_compile(rank: int) -> None:
    torch.manual_seed(rank)
    m, k, h = 32, 1024, 512
    x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.25
    x_g = x_bf16.float().view(m, k // 32, 32)
    exp = torch.ceil(torch.log2(x_g.abs().amax(-1).clamp(min=1e-12) / 240.0)).clamp(
        -127, 127
    )
    e8m0 = (exp.to(torch.int32) + 127).to(torch.uint8).contiguous()
    scale = torch.pow(2.0, exp).unsqueeze(-1)
    x_q = (
        (x_g / scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(m, k)
        .contiguous()
    )
    x_ref = (x_q.float().view(m, k // 32, 32) * scale).view(m, k)

    la = (torch.randn(2, 1, rank, k, dtype=torch.bfloat16, device="cuda") * 0.05,)
    lb = (torch.randn(2, 1, h, rank, dtype=torch.bfloat16, device="cuda") * 0.05,)
    y0 = torch.randn(m, h, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor(
        [0 if i % 2 == 0 else -1 for i in range(m)], dtype=torch.int32, device="cuda"
    )
    meta = LoRAKernelMeta.make(2, 64, device="cuda")
    meta.prepare_tensors(slots)

    y = y0.clone()
    rfl.rocm_fused_lora_dispatch(
        y, x_q, e8m0, la, lb, meta, specialize_active_lora=True
    )
    assert torch.equal(y[slots == -1], y0[slots == -1])
    ref = _fp32_ref_lora(y0, x_ref, la, lb, slots)
    assert float((y.float() - ref).norm() / (ref.norm() + 1e-8)) < 8e-3

    y_c = y0.clone()

    @torch.compile(fullgraph=True)
    def compiled_call(
        out: torch.Tensor, inp: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:
        rfl.rocm_fused_lora_dispatch(
            out, inp, sc, la, lb, meta, specialize_active_lora=True
        )
        return out

    assert torch.equal(compiled_call(y_c, x_q, e8m0), y)


def test_scratch_growth_retains_replaced_buffer_and_rank128_rejected() -> None:
    from types import SimpleNamespace

    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    rfl._SCRATCH_CACHE.clear()
    rfl._PINNED_SCRATCH_HISTORY.clear()
    b1 = rfl._get_scratch("partials", (1, 1, 8, 32), torch.float32, torch.device("cpu"))
    ptr1 = b1.data_ptr()
    b2 = rfl._get_scratch("partials", (3, 1, 8, 32), torch.float32, torch.device("cpu"))
    assert b2.data_ptr() != ptr1
    assert any(t.data_ptr() == ptr1 for t in rfl._PINNED_SCRATCH_HISTORY)

    pw = PunicaWrapperGPU.__new__(PunicaWrapperGPU)
    pw._use_rocm_fused_lora = True
    qa = SimpleNamespace(
        quant_key=kMxfp8Dynamic,
        data=torch.empty(4, 128, dtype=torch.float8_e4m3fn),
        scale=torch.empty(4, 4, dtype=torch.uint8),
    )
    la32 = (torch.empty(1, 1, 32, 128, dtype=torch.bfloat16),)
    lb32 = (torch.empty(1, 1, 64, 32, dtype=torch.bfloat16),)
    lb128 = (torch.empty(1, 1, 64, 128, dtype=torch.bfloat16),)
    la_sharded = (torch.empty(1, 1, 8, 128, dtype=torch.bfloat16),)
    assert pw.supports_quantized_input(qa, la32, lb32) is True
    assert pw.supports_quantized_input(qa, la32, lb128) is False
    assert pw.supports_quantized_input(qa, la_sharded, lb32) is False
    assert (
        rfl.can_use_rocm_fused_lora(None, qa.data, qa.scale, la32, lb32, (128,))
        is False
    )
