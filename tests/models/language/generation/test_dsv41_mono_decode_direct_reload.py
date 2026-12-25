# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4.1 --monokernel direct weight reload pointer stability."""

from dataclasses import dataclass

import torch

from vllm.models.deepseek_v41.amd.mono_decode import (
    MonoDecodeLayer,
    _sync_dataclass_tensors,
)


@dataclass
class _InnerWeights:
    wqkv: torch.Tensor
    wqkv_scale: torch.Tensor


@dataclass
class _OuterWeights:
    attn: _InnerWeights | None
    w13: torch.Tensor
    w13_s: torch.Tensor


def test_mono_refresh_after_reload_preserves_data_ptrs_and_updates_values() -> None:
    mono = MonoDecodeLayer(ffn_only=False)
    shared_w13 = torch.full((2, 4), 1, dtype=torch.uint8)
    s1 = torch.full((2, 2), 10, dtype=torch.uint8)
    wqkv1 = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
    wqkv_s1 = torch.full((4, 1), 20, dtype=torch.uint8)
    w1 = _OuterWeights(_InnerWeights(wqkv1, wqkv_s1), shared_w13, s1)

    mono._weights = w1
    ptrs = (
        w1.w13.data_ptr(),
        w1.w13_s.data_ptr(),
        w1.attn.wqkv.data_ptr(),
        w1.attn.wqkv_scale.data_ptr(),
    )

    # Simulate direct reload where w13 stayed in place and scales/wqkv reallocated.
    shared_w13.fill_(2)
    s2 = torch.full((2, 2), 99, dtype=torch.uint8)
    wqkv2 = torch.full((4, 4), 2.0, dtype=torch.float8_e4m3fn)
    wqkv_s2 = torch.full((4, 1), 88, dtype=torch.uint8)
    mono._build_weights = lambda _layer: _OuterWeights(  # type: ignore[method-assign]
        _InnerWeights(wqkv2, wqkv_s2), shared_w13, s2
    )

    mono.refresh_after_reload(layer=None)  # type: ignore[arg-type]
    assert mono._weights is w1
    assert (
        w1.w13.data_ptr(),
        w1.w13_s.data_ptr(),
        w1.attn.wqkv.data_ptr(),
        w1.attn.wqkv_scale.data_ptr(),
    ) == ptrs
    assert int(w1.w13[0, 0]) == 2
    assert int(w1.w13_s[0, 0]) == 99
    assert torch.equal(w1.attn.wqkv.view(torch.uint8), wqkv2.view(torch.uint8))
    assert int(w1.attn.wqkv_scale[0, 0]) == 88


def test_sync_dataclass_tensors_rebinds_on_shape_change() -> None:
    old = _OuterWeights(None, torch.zeros(2, 4), torch.zeros(2, 2))
    new = _OuterWeights(None, torch.ones(3, 4), torch.ones(2, 2))
    s_ptr = old.w13_s.data_ptr()
    _sync_dataclass_tensors(old, new)
    assert old.w13 is new.w13
    assert old.w13_s.data_ptr() == s_ptr
    assert torch.equal(old.w13_s, new.w13_s)


def test_draft_embed_refresh_copies_even_when_data_version_unchanged(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from vllm.models.deepseek_v41.amd.mono import draft_embed
    from vllm.models.deepseek_v41.amd.mono.common import peer_memory

    w = torch.nn.Parameter(torch.ones(4, 8, dtype=torch.bfloat16), requires_grad=False)
    peer_bytes = torch.zeros(4 * 8 * 2, dtype=torch.uint8)
    gather = draft_embed.DraftEmbedGather.__new__(draft_embed.DraftEmbedGather)
    gather.weight = w
    gather.peer = SimpleNamespace(bytes=peer_bytes)
    gather.group = None
    gather.source = (w.data_ptr(), w._version)
    agreed: list[bool] = []
    monkeypatch.setattr(peer_memory, "tp_agree", lambda ok, _g: agreed.append(ok))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    # Direct reload mutates .data in place without changing data_ptr or _version.
    w.data.fill_(3.0)
    assert gather.unchanged() is True
    gather.refresh()
    assert agreed == [True]
    assert torch.all(peer_bytes.view(torch.bfloat16).view_as(w) == 3.0)


def test_process_weights_refreshes_embed_gather_through_lora_wrapper(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from vllm.lora.layers.base import BaseLayerWithLoRA
    from vllm.models.deepseek_v41.amd import akr_hooks
    from vllm.models.deepseek_v41.amd.model import DeepseekV41ForCausalLM

    refreshed: list[bool] = []
    base_embed = SimpleNamespace(
        _embed_gather=SimpleNamespace(refresh=lambda: refreshed.append(True))
    )

    class _FakeWrappedEmbed(BaseLayerWithLoRA):
        def __init__(self, base) -> None:
            torch.nn.Module.__init__(self)
            self.base_layer = base

    wrapped = _FakeWrappedEmbed(base_embed)
    assert getattr(wrapped, "_embed_gather", None) is None
    monkeypatch.setattr(akr_hooks, "run_post_load", lambda _m: None)

    causal = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    causal.model = SimpleNamespace(
        finalize_mega_moe_weights=lambda: None,
        finalize_mhc_broadcast_weights=lambda: None,
        embed_tokens=wrapped,
    )
    causal.process_weights_after_loading()
    assert refreshed == [True]
