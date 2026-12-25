# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek-V4.1 ROCm amd_kernels high-concurrency row bounds."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.amd import akr_draft, akr_indexer, akr_mla, akr_moe


class _FakeBf16Gemm:
    op = "bf16_gemm"

    def __init__(self, weight: torch.Tensor, max_rows: int = 2048) -> None:
        self.weight = weight
        self.max_rows = max_rows
        self.call_rows: list[int] = []

    def blocker(self, x: torch.Tensor) -> str | None:
        if 1 <= x.shape[0] <= self.max_rows:
            return None
        return f"rows {x.shape[0]} > {self.max_rows}"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.call_rows.append(x.shape[0])
        return x @ self.weight.t()


def test_lm_head_logits_delegates_large_m_and_guards_bi_and_lora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.lora.layers.base import BaseLayerWithLoRA

    torch.manual_seed(0)
    weight = torch.randn(16, 8, dtype=torch.bfloat16)
    gemm = _FakeBf16Gemm(weight, max_rows=2048)
    lm_head = SimpleNamespace(tp_size=1, akr_lm_head=gemm)
    proc = SimpleNamespace(
        logits_as_input=False,
        soft_cap=None,
        scale=1.0,
        head_dtype=torch.bfloat16,
        org_vocab_size=12,
    )

    hidden = torch.randn(2500, 8, dtype=torch.bfloat16)
    out = akr_draft.lm_head_logits(proc, lm_head, hidden)
    assert out is not None
    assert gemm.call_rows == [2500]
    expected = (hidden @ weight.t())[:, :12]
    assert torch.equal(out, expected)

    # BI=1 and LoRA-wrapped processor/lm_head decline cleanly.
    monkeypatch.setattr(akr_draft.envs, "VLLM_BATCH_INVARIANT", True)
    assert akr_draft.lm_head_logits(proc, lm_head, hidden[:16]) is None
    monkeypatch.setattr(akr_draft.envs, "VLLM_BATCH_INVARIANT", False)

    class _FakeLoRAProc(BaseLayerWithLoRA):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    assert akr_draft.lm_head_logits(_FakeLoRAProc(), lm_head, hidden[:16]) is None

    # Non-contiguous or empty or non-bf16 head_dtype cleanly declines.
    assert akr_draft.lm_head_logits(proc, lm_head, hidden.t().contiguous().t()) is None
    assert akr_draft.lm_head_logits(proc, lm_head, hidden[:0]) is None
    proc.head_dtype = torch.float32
    assert akr_draft.lm_head_logits(proc, lm_head, hidden[:16]) is None

    # Older amd_kernels with max_rows=1024 cleanly declines >1024 without raising.
    proc.head_dtype = torch.bfloat16
    lm_head.akr_lm_head = _FakeBf16Gemm(weight, max_rows=1024)
    assert akr_draft.lm_head_logits(proc, lm_head, hidden[:1536]) is None
    assert akr_draft.lm_head_logits(proc, lm_head, hidden) is None


def test_lm_head_post_load_shuffle_preserves_row_major_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    raw = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    orig = raw.clone()
    seen_ptr: list[int] = []

    def fake_prepare(w: torch.Tensor, *, shuffle: bool = True):
        assert shuffle is True
        seen_ptr.append(w.data_ptr())
        # Simulate amd_kernels's in-place shuffle mutation on the passed tensor.
        w.copy_(w.flip(0))
        return _FakeBf16Gemm(w)

    fake_gemm_mod = types.ModuleType("amd_kernels.gemm")
    fake_gemm_mod.prepare_bf16_gemm = fake_prepare  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.gemm", fake_gemm_mod)
    monkeypatch.setattr(akr_draft.ROUTES, "on", lambda r: r == "lm_head")

    class _FakeParam:
        dtype = torch.bfloat16
        is_cuda = True

        def __init__(self, t: torch.Tensor) -> None:
            self.data = t

    lm_head = SimpleNamespace(tp_size=1, weight=_FakeParam(raw), akr_lm_head=None)
    model = SimpleNamespace(lm_head=lm_head)
    akr_draft.post_load(model, draft=False)

    assert lm_head.akr_lm_head is not None
    assert seen_ptr == [lm_head.akr_lm_head.weight.data_ptr()]
    assert seen_ptr[0] != raw.data_ptr()
    assert torch.equal(raw, orig)


def test_high_concurrency_row_bounds() -> None:
    assert akr_moe.shared_plan(512) == "stock"
    assert akr_moe.shared_plan(513) is None
    assert akr_mla.SPARSE_MLA_MAX_ROWS == 2048
    assert akr_indexer.INDEXER_MAX_ROWS == 2048
