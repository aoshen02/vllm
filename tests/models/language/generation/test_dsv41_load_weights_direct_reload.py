# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4.1 load_weights direct-reload & load-plan compliance."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.models.deepseek_v4.common import shared_expert_loader as sel
from vllm.models.deepseek_v41.amd import model as amd_model


def test_non_local_expert_not_recorded_in_loaded_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = amd_model.DeepseekV4Model.__new__(amd_model.DeepseekV4Model)
    nn.Module.__init__(model)
    model.quant_config = None
    model.use_sequence_parallel = False

    w_local = nn.Parameter(torch.zeros(1, 4, 4), requires_grad=False)
    calls: list[int] = []

    def fake_loader(param, loaded, name, *, shard_id, expert_id, return_success):
        calls.append(expert_id)
        return expert_id == 0

    w_local.weight_loader = fake_loader  # type: ignore[attr-defined]
    model.register_parameter("layers_0_ffn_experts_w13_weight", w_local)
    model.named_parameters = lambda: [("layers.0.ffn.experts.w13_weight", w_local)]  # type: ignore[method-assign]
    model.get_expert_mapping = lambda: [  # type: ignore[method-assign]
        ("experts.w13_weight", "experts.0.w1", 0, "w1"),
        ("experts.w13_weight", "experts.1.w1", 1, "w1"),
    ]
    monkeypatch.setattr(amd_model, "is_pp_missing_parameter", lambda *a: False)

    loaded_remote = model.load_weights(
        [("layers.0.ffn.experts.1.w1.weight", torch.ones(4, 4))]
    )
    assert loaded_remote == set()

    loaded_local = model.load_weights(
        [("layers.0.ffn.experts.0.w1.weight", torch.ones(4, 4))]
    )
    assert loaded_local == {"layers.0.ffn.experts.w13_weight"}
    assert calls == [1, 0]


def test_load_padded_shared_expert_uses_fill_on_reload_without_cat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qcfg = SimpleNamespace(weight_block_size=[128, 128])
    monkeypatch.setattr(sel, "get_tensor_model_parallel_world_size", lambda: 4)

    # 2304 -> padded to 2560 (640 per rank; rank 3 holds 384 valid + 256 zeros).
    full_w1 = torch.arange(2304 * 8, dtype=torch.float32).reshape(2304, 8) + 1.0
    full_down = torch.arange(8 * 2304, dtype=torch.float32).reshape(8, 2304) + 1.0

    cat_called = False
    orig_cat = torch.cat

    def forbid_cat(*args, **kwargs):
        nonlocal cat_called
        cat_called = True
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", forbid_cat)

    for rank in range(4):
        monkeypatch.setattr(sel, "get_tensor_model_parallel_rank", lambda r=rank: r)
        gate_up = nn.Parameter(torch.full((1280, 8), -99.0), requires_grad=False)
        down = nn.Parameter(torch.full((8, 640), -99.0), requires_grad=False)

        assert sel.load_padded_shared_expert_weight(
            qcfg, "layers.0.ffn.shared_experts.gate_up_proj.weight", gate_up, full_w1, 0
        )
        assert sel.load_padded_shared_expert_weight(
            qcfg, "layers.0.ffn.shared_experts.down_proj.weight", down, full_down
        )
        assert getattr(gate_up, "fill_on_reload", False) is True
        assert getattr(down, "fill_on_reload", False) is True

        start = rank * 640
        valid = max(0, min(640, 2304 - start))
        assert torch.equal(gate_up[:valid], full_w1[start : start + valid])
        assert torch.equal(down[:, :valid], full_down[:, start : start + valid])
        if valid < 640:
            assert torch.equal(gate_up[valid:640], torch.zeros(640 - valid, 8))
            assert torch.equal(down[:, valid:640], torch.zeros(8, 640 - valid))

    assert not cat_called
