# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for AITER MegaMoE direct weight reload (in-place reshuffle & ptr stability)."""

import pytest
import torch
import torch.nn as nn

from vllm.models.deepseek_v4.amd import mega_moe


def test_mega_moe_finalize_weights_reshuffles_in_place_on_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = mega_moe.DeepseekV4AiterMegaMoEExperts.__new__(
        mega_moe.DeepseekV4AiterMegaMoEExperts
    )
    nn.Module.__init__(experts)
    experts.num_local_experts = 2
    experts.hidden_size = 64
    experts.intermediate_size = 32
    experts._capacities = [16]  # already initialized on cold start
    experts.fuse_shared_expert = False

    experts.w13_weight = nn.Parameter(
        torch.arange(2 * 64 * 32, dtype=torch.uint8).reshape(2, 64, 32),
        requires_grad=False,
    )
    experts.w13_weight_scale = nn.Parameter(
        torch.full((2, 64, 2), 11, dtype=torch.uint8), requires_grad=False
    )
    experts.w2_weight = nn.Parameter(
        torch.full((2, 64, 16), 22, dtype=torch.uint8), requires_grad=False
    )
    experts.w2_weight_scale = nn.Parameter(
        torch.full((2, 64, 1), 33, dtype=torch.uint8), requires_grad=False
    )

    monkeypatch.setattr(
        mega_moe.rocm_aiter_ops,
        "shuffle_weight_a16w4",
        lambda w, *_args: w.flip(-1).contiguous(),
    )
    monkeypatch.setattr(
        mega_moe.rocm_aiter_ops,
        "shuffle_scale_a16w4",
        lambda s, n, *_args: (s + 1).reshape(n, -1, s.shape[-1]).contiguous(),
    )

    ptrs_before = {
        name: p.data_ptr() for name, p in experts.named_parameters(recurse=False)
    }

    # First reload finalization: must reshuffle even though _capacities is populated.
    experts.finalize_weights()
    assert {
        name: p.data_ptr() for name, p in experts.named_parameters(recurse=False)
    } == ptrs_before
    assert int(experts.w13_weight_scale[0, 0, 0]) == 12
    assert int(experts.w2_weight_scale[0, 0, 0]) == 34

    # Second reload with updated checkpoint values: must re-run shuffle in place.
    experts.w13_weight_scale.data.fill_(50)
    experts.w2_weight_scale.data.fill_(60)
    experts.finalize_weights()
    assert {
        name: p.data_ptr() for name, p in experts.named_parameters(recurse=False)
    } == ptrs_before
    assert int(experts.w13_weight_scale[0, 0, 0]) == 51
    assert int(experts.w2_weight_scale[0, 0, 0]) == 61


def test_finalize_mega_moe_keeps_shared_experts_on_direct_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = mega_moe.DeepseekV4AiterMegaMoEExperts.__new__(
        mega_moe.DeepseekV4AiterMegaMoEExperts
    )
    nn.Module.__init__(experts)
    experts.fuse_shared_expert = True
    load_calls = 0
    fin_calls = 0

    def fake_load(se):
        nonlocal load_calls
        load_calls += 1

    def fake_fin():
        nonlocal fin_calls
        fin_calls += 1

    experts.load_shared_expert = fake_load  # type: ignore[method-assign]
    experts.finalize_weights = fake_fin  # type: ignore[method-assign]

    parent = nn.Module()
    parent.experts = experts
    parent.shared_experts = nn.Linear(4, 4)
    # Mark model as direct-reload tracked (matches record_checkpoint_layout).
    parent._ckpt_param_names = frozenset()

    mega_moe.finalize_mega_moe_weights(parent)
    assert parent.shared_experts is not None
    assert (load_calls, fin_calls) == (1, 1)

    mega_moe.finalize_mega_moe_weights(parent)
    assert (load_calls, fin_calls) == (2, 2)
