# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for R3 RoutedExpertsCaptureSource support on DeepseekV4AiterMegaMoEExperts."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCaptureSource,
    bind_routed_experts_capturer,
)
from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts


def test_mega_moe_implements_capture_source_and_captures_logical_ids() -> None:
    experts = DeepseekV4AiterMegaMoEExperts.__new__(DeepseekV4AiterMegaMoEExperts)
    torch.nn.Module.__init__(experts)
    experts.prefix = "model.layers.3.ffn.experts"
    experts.capture_fn = None
    experts._capacities = [16]
    experts._count_experts = False
    experts.eplb_state = SimpleNamespace(logical_to_physical_map=None)
    experts.fuse_shared_expert = False
    experts.akr = None
    experts.w13_weight = None
    experts.w13_weight_scale = None
    experts.w2_weight = None
    experts.w2_weight_scale = None
    experts.layer_slot = 0

    assert isinstance(experts, RoutedExpertsCaptureSource)

    captured: list[tuple[int, torch.Tensor]] = []
    capturer = SimpleNamespace(
        capture=lambda layer_id, topk_ids: captured.append((layer_id, topk_ids.clone()))
    )
    model = torch.nn.Sequential(experts)
    layer_ids = bind_routed_experts_capturer(model, capturer)
    assert layer_ids == [3]
    assert experts.capture_fn is not None

    dummy_rt = SimpleNamespace(
        select_layer_state=lambda slot: None,
        forward=lambda x, tw, ti, **kw: x,
    )
    experts.select_runtime = lambda m: (dummy_rt, 16)
    experts.route_hint = lambda rt, m: {}

    x = torch.zeros(2, 8)
    tw = torch.ones(2, 6)
    ti = torch.arange(12, dtype=torch.int32).reshape(2, 6)
    experts.forward(x, tw, ti, placed=False)
    assert len(captured) == 1
    assert captured[0][0] == 3
    assert torch.equal(captured[0][1], ti)

    with pytest.raises(AssertionError, match="logical expert ids"):
        experts.forward(x, tw, ti, placed=True)
