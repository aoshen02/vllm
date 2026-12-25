# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for hybrid LoRA FFN support in DeepSeek-V4.1 AMD mono decode."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.amd import mono_decode


def test_lora_targets_moe_experts_gating() -> None:
    dense7 = SimpleNamespace(
        target_modules=[
            "wq_a",
            "wq_b",
            "wkv",
            "wo_a",
            "wo_b",
            "gate_up_proj",
            "down_proj",
        ]
    )
    assert mono_decode._lora_targets_moe_experts(dense7) is False
    assert mono_decode._lora_targets_moe_experts(SimpleNamespace(target_modules=None))
    assert mono_decode._lora_targets_moe_experts(
        SimpleNamespace(target_modules=["experts"])
    )
    assert mono_decode._lora_targets_moe_experts(
        SimpleNamespace(target_modules=["ffn.routed_experts"])
    )


def test_zero_shared_weights_shapes_and_cache() -> None:
    mono_decode._ZERO_SHARED_WEIGHTS.clear()
    dev = torch.device("cpu")
    w1 = mono_decode._zero_shared_weights(dev, tp=4)
    w2 = mono_decode._zero_shared_weights(dev, tp=4)
    assert w1 is w2
    sgu, sgu_s, sw2, sw2_s = w1
    assert sgu.dtype == torch.float8_e4m3fn and sw2.dtype == torch.float8_e4m3fn
    assert sgu_s.dtype == torch.uint8 and sw2_s.dtype == torch.uint8
    assert torch.all(sgu.float() == 0) and torch.all(sw2.float() == 0)
    assert torch.all(sgu_s == 127) and torch.all(sw2_s == 127)
    assert sgu.shape == (2 * 576, 5120) and sw2.shape == (5120, 576)


def test_hybrid_lora_ffn_row_cap_and_shared_expert_reduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mono = mono_decode.MonoDecodeLayer(ffn_only=True, hybrid_lora_ffn=True)
    m, h, hc = 4, 16, 4
    part = torch.randn(m, h, dtype=torch.bfloat16)
    res = torch.randn(m, hc, h, dtype=torch.bfloat16)
    post = torch.ones(m, hc, 1, dtype=torch.float32)
    comb = torch.eye(hc, dtype=torch.float32).unsqueeze(0).expand(m, -1, -1).clone()
    pre = torch.full((m, hc), 0.25, dtype=torch.float32)

    routed_val = torch.full((m, h), 3.0, dtype=torch.bfloat16)
    res_out = res + 1.0
    post_out, comb_out, pre_out = post.clone(), comb.clone(), pre.clone()

    class _FakeRunner:
        def ffn(self, _w, *_tensors, topk=6):
            return routed_val, res_out, post_out, comb_out, pre_out

    ar_calls = 0

    def _fake_ar(t: torch.Tensor) -> torch.Tensor:
        nonlocal ar_calls
        ar_calls += 1
        return t * 2.0

    seen_pre: list[torch.Tensor] = []

    def _fake_collapse(r: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        seen_pre.append(p)
        return (r.float() * p.unsqueeze(-1)).sum(dim=1).to(r.dtype)

    layer = SimpleNamespace(
        ffn_norm=lambda x: x,
        ffn=SimpleNamespace(
            shared_experts=SimpleNamespace(
                __call__=None,
                down_proj=SimpleNamespace(
                    base_layer=SimpleNamespace(reduce_results=False)
                ),
            )
        ),
    )

    class _Shared:
        down_proj = SimpleNamespace(base_layer=SimpleNamespace(reduce_results=False))

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, 1.5)

    layer.ffn.shared_experts = _Shared()

    monkeypatch.setattr(
        mono_decode.MonoDecodeLayer,
        "_decode_step",
        staticmethod(
            lambda _l, rows, max_rows=None: (
                (None, None, None)
                if rows <= (max_rows or 48)
                else ("too many", None, None)
            )
        ),
    )
    monkeypatch.setattr(mono_decode, "_mono_runner", lambda *a, **kw: _FakeRunner())
    monkeypatch.setattr(mono, "weights", lambda _l: object())
    monkeypatch.setattr(mono_decode, "hc_collapse_triton", _fake_collapse)
    monkeypatch.setattr(mono_decode, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mono_decode, "tensor_model_parallel_all_reduce", _fake_ar)

    # Rows > 12 must fall back cleanly to stock path (returns None).
    big = torch.zeros(13, h, dtype=torch.bfloat16)
    assert mono.ffn(layer, big, res, post, comb, pre) is None

    out = mono.ffn(layer, part, res, post, comb, pre)
    assert out is not None
    y, r_o, p_o, c_o, pr_o = out
    assert ar_calls == 1
    assert seen_pre == [pre]
    assert torch.equal(y, torch.full((m, h), 6.0, dtype=torch.bfloat16))
    assert r_o is res_out and pr_o is pre_out


def test_mono_head_and_fused_embedding_reject_lora_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.lora.layers import BaseLayerWithLoRA
    from vllm.models.deepseek_v41.amd import model_state
    from vllm.models.deepseek_v41.amd.mono import glue
    from vllm.platforms import current_platform

    class _FakeLoRALayer(BaseLayerWithLoRA):
        scale = 1.0
        soft_cap = None

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    assert (
        glue.fused_embedding(_FakeLoRALayer(), torch.zeros(2, dtype=torch.long)) is None
    )

    monkeypatch.setattr(model_state, "step_glue_on", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    ms = model_state.DeepseekV41RocmModelState.__new__(
        model_state.DeepseekV41RocmModelState
    )
    ms.vllm_config = SimpleNamespace(
        speculative_config=None,
        watermark_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_batch_sharded_sampling=False,
        ),
        model_config=SimpleNamespace(
            enable_trace_replay=False,
            return_sampling_mask=False,
            use_fp64_gumbel=False,
        ),
    )
    ms.model = SimpleNamespace(
        compute_logits_local=lambda *a, **kw: None,
        logits_processor=_FakeLoRALayer(),
        lm_head=SimpleNamespace(),
    )
    assert ms._mono_head_unsupported() == "LoRA lm_head or logits processor"
    ms.model.logits_processor = SimpleNamespace(scale=1.0, soft_cap=None)
    ms.model.lm_head = _FakeLoRALayer()
    assert ms._mono_head_unsupported() == "LoRA lm_head or logits processor"
