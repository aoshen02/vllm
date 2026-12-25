# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4.1 ROCm LoRA infrastructure & 21/21 amd_kernels bridge."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config.lora import LoRAConfig
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.row_parallel_linear import RowParallelLinearWithLoRA
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.models.deepseek_v41.amd import akr_attn, akr_mhc, akr_mla, vl_model
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)


def test_lora_config_targets_moe_experts_allows_dense_eplb_and_mega_moe() -> None:
    dense_cfg = LoRAConfig(
        max_lora_rank=32,
        target_modules=["wq_a", "wkv", "wq_b", "wo_b", "gate_up_proj", "down_proj"],
    )
    assert not dense_cfg.targets_moe_experts()
    dense_cfg.verify_with_kernel_config(SimpleNamespace(moe_backend="aiter_mega_moe"))

    all_cfg = LoRAConfig(max_lora_rank=32)
    assert all_cfg.targets_moe_experts()
    with pytest.raises(ValueError, match="aiter_mega_moe"):
        all_cfg.verify_with_kernel_config(SimpleNamespace(moe_backend="aiter_mega_moe"))

    moe_cfg = LoRAConfig(max_lora_rank=32, target_modules=["wq_b", "experts"])
    assert moe_cfg.targets_moe_experts()
    with pytest.raises(ValueError, match="aiter_mega_moe"):
        moe_cfg.verify_with_kernel_config(SimpleNamespace(moe_backend="aiter_mega_moe"))


def test_vl_model_supports_lora_and_row_parallel_delegates_attrs() -> None:
    assert issubclass(vl_model.DeepseekV41ForCausalLM, SupportsLoRA)
    assert "mtp." in vl_model.DeepseekV41ForCausalLM.lora_skip_prefixes

    base = SimpleNamespace(input_is_parallel=True, reduce_results=True)
    wrapper = RowParallelLinearWithLoRA.__new__(RowParallelLinearWithLoRA)
    nn.Module.__init__(wrapper)
    wrapper.base_layer = base
    assert wrapper.input_is_parallel is True
    assert wrapper.reduce_results is True
    wrapper.reduce_results = False
    assert base.reduce_results is False


def test_quantized_activation_source_used_in_base_linear_lora() -> None:
    src = torch.randn(4, 8, dtype=torch.bfloat16)
    qa = QuantizedActivation(
        data=torch.zeros(4, 8, dtype=torch.float8_e4m3fn),
        scale=torch.full((4, 1), 127, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((4, 8)),
        quant_key=kMxfp8Dynamic,
        source=src,
    )
    seen_x: list[torch.Tensor] = []

    class _FakePunica:
        supports_quantized_input = False

        def add_lora_linear(self, y, x, a, b, scale, slices, **kw):
            seen_x.append(x)
            y.add_(1.0)
            return y

    layer = BaseLinearLayerWithLoRA.__new__(BaseLinearLayerWithLoRA)
    nn.Module.__init__(layer)
    layer.input_size = 8
    layer.output_slices = (6,)
    layer.lora_a_stacked = ()
    layer.lora_b_stacked = ()
    layer.punica_wrapper = _FakePunica()

    out = torch.zeros(4, 6, dtype=torch.bfloat16)
    res = layer._apply_lora_to_output(qa, out)
    assert seen_x == [src]
    assert torch.equal(res, torch.ones_like(out))


def test_akr_routes_do_not_bypass_lora_wrappers() -> None:
    called: list[str] = []

    class _FakeLoraLinear(BaseLinearLayerWithLoRA):
        def __init__(self, tag: str) -> None:
            nn.Module.__init__(self)
            self._tag = tag

        def _apply_lora_to_output(self, x, output):
            called.append(self._tag)
            output.add_(2.0)
            return output

    class _FakeGemm:
        op = "mxfp8_linear"
        weight = torch.empty(4, 8)

        def blocker(self, *args):
            return None

        def __call__(self, *args):
            return torch.zeros(args[0].shape[0], 4, dtype=torch.bfloat16)

    x = torch.randn(2, 8, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        akr=SimpleNamespace(dense_gemm=_FakeGemm(), wq_b=_FakeGemm()),
        fused_wqa_wkv=_FakeLoraLinear("dense_gemm"),
        wq_b=_FakeLoraLinear("wq_b"),
    )
    out1 = akr_attn.dense_gemm(layer, x)
    assert out1 is not None and torch.equal(
        out1, torch.full((2, 4), 2.0, dtype=torch.bfloat16)
    )

    qa = QuantizedActivation(
        data=torch.zeros(2, 8, dtype=torch.float8_e4m3fn),
        scale=torch.full((2, 1), 127, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2, 8)),
        quant_key=kMxfp8Dynamic,
    )
    out2 = akr_attn.wq_b(layer, qa)
    assert out2 is not None and torch.equal(
        out2, torch.full((2, 4), 2.0, dtype=torch.bfloat16)
    )
    assert called == ["dense_gemm", "wq_b"]

    # Without add_lora_postmix_residual, wo_b_chain_ok declines (no silent bypass).
    mhc = akr_mhc.AkrMhc.__new__(akr_mhc.AkrMhc)
    mhc.wo_b = _FakeGemm()
    mhc.ffn_pack = torch.zeros(1)
    mhc.layer = SimpleNamespace(
        attn=SimpleNamespace(wo_b=_FakeLoraLinear("wo_b")),
        use_sequence_parallel=False,
        mono=None,
    )
    mhc.layer.attn.wo_b.punica_wrapper = SimpleNamespace()
    mhc.layer.attn.wo_b.lora_b_stacked = ()
    mhc.layer.attn.wo_b.tp_size = 1
    mhc.seam_ok = lambda m: True  # type: ignore[method-assign]
    assert mhc.wo_b_chain_ok(16) is False
    mhc.layer.attn.wo_b.punica_wrapper = SimpleNamespace(
        add_lora_postmix_residual=lambda *a: None,
        supports_lora_postmix_residual=lambda _lb: True,
    )
    assert mhc.wo_b_chain_ok(16) is True
    mhc.layer.attn.wo_b.tp_size = 2
    assert mhc.wo_b_chain_ok(16) is False
    assert akr_mla.WO_B_MIN_ROWS == 769


def test_decoder_replay_slices_and_restores_punica_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from vllm.models.deepseek_v41 import decoder_replay_layers as drl_mod

    monkeypatch.setattr(drl_mod, "override_forward_context", lambda _fc: nullcontext())
    orig_meta = LoRAKernelMeta.make(2, 8, device="cpu")
    orig_meta.prepare_tensors(torch.tensor([-1, 0, -1, 1, 0, -1], dtype=torch.int32))
    pw = SimpleNamespace(
        max_loras=2,
        token_mapping_meta=orig_meta,
        token_lora_indices=torch.tensor([-1, 0, -1, 1, 0, -1], dtype=torch.long),
    )
    seen_mappings: list[list[int]] = []

    class _FakeModel:
        decoder_replay_start = 0

        def __init__(self) -> None:
            mod = nn.Module()
            mod.punica_wrapper = pw
            self.layers = [mod]

        def run_layers(self, x):
            seen_mappings.append(
                pw.token_mapping_meta.token_lora_mapping[: x.shape[0]].tolist()
            )
            return (x + 1.0,)

    model = _FakeModel()
    drl = DecoderReplayLayers(
        window=4,
        run_layers=model.run_layers,
        write_batch_kv=lambda *a: None,
        metadata_prefixes=set(),
        first_swa_prefix="",
    )
    drl.replay_batch = ReplayBatch(
        rows=torch.tensor([1, 3, 4], dtype=torch.long),
        forward_context=None,  # type: ignore[arg-type]
        num_padded=4,
    )
    orig_ptr = orig_meta.token_lora_mapping.data_ptr()
    out = drl._run(torch.zeros(6, 4))
    assert seen_mappings == [[0, 1, 0, -1]]
    assert pw.token_mapping_meta is orig_meta
    assert orig_meta.token_lora_mapping.data_ptr() == orig_ptr
    assert orig_meta.token_lora_mapping[:6].tolist() == [-1, 0, -1, 1, 0, -1]
    assert out[0].shape == (6, 4)


def test_fully_sharded_loras_disabled_on_mxfp8_and_akr_direct_apply() -> None:
    from vllm.lora.layers import (
        ColumnParallelLinearWithShardedLoRA,
        MergedColumnParallelLinearWithShardedLoRA,
        MergedQKVParallelLinearWithShardedLoRA,
        MLAKVBProjWithShardedLoRA,
        MuseSparkQKVOGateWithShardedLoRA,
        QKVParallelLinearWithShardedLoRA,
        RowParallelLinearWithShardedLoRA,
    )
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
    from vllm.models.deepseek_v41.amd import akr_routes

    sharded_classes = (
        ColumnParallelLinearWithShardedLoRA,
        MergedColumnParallelLinearWithShardedLoRA,
        QKVParallelLinearWithShardedLoRA,
        MergedQKVParallelLinearWithShardedLoRA,
        RowParallelLinearWithShardedLoRA,
        MLAKVBProjWithShardedLoRA,
        MuseSparkQKVOGateWithShardedLoRA,
    )
    for cls in sharded_classes:
        assert cls.supports_direct_lora_apply is False
        inst = cls.__new__(cls)
        assert takes_rocm_mxfp8_input(inst) is False
        assert akr_routes.stock_mxfp8(inst) is None
        with pytest.raises(AssertionError, match="TP LoRA sharding"):
            akr_routes.apply_lora_if_wrapped(inst, torch.zeros(2, 4), torch.zeros(2, 4))


def test_wo_a_sharded_wo_b_gate_lora_and_mlp_qa_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.lora.layers import (
        BaseLayerWithLoRA,
        RowParallelLinearWithShardedLoRA,
    )
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP, attach_mxfp8_input
    from vllm.models.deepseek_v41.amd import akr_mla, akr_moe

    # P1-A: akr_mla.wo_a declines MXFP8 codes when wo_b is ShardedLoRA.
    sharded_wo_b = RowParallelLinearWithShardedLoRA.__new__(
        RowParallelLinearWithShardedLoRA
    )
    monkeypatch.setattr(akr_mla, "wo_a_serves", lambda _l, _a: True)
    fake_layer = SimpleNamespace(
        akr=SimpleNamespace(want_codes=False, wo_a=lambda *a: None),
        wo_b=sharded_wo_b,
    )
    qa = QuantizedActivation(
        torch.zeros(2, 32, dtype=torch.float8_e4m3fn),
        torch.full((2, 1), 127, dtype=torch.uint8),
        torch.bfloat16,
        torch.Size((2, 32)),
        None,
    )
    assert akr_mla.wo_a(fake_layer, qa) is None

    # P1-B: DeepseekV4MLP.forward passes BF16 (not qa) to ShardedLoRA gate_up_proj.
    seen_types: list[type] = []

    class _ShardedGateUp:
        supports_direct_lora_apply = False

        def __call__(self, inp):
            seen_types.append(type(inp))
            return torch.zeros(2, 8, dtype=torch.bfloat16), None

    mlp = DeepseekV4MLP.__new__(DeepseekV4MLP)
    mlp._gateup_scale = None
    mlp._gateup_takes_mxfp8 = None
    mlp._down_takes_mxfp8 = False
    mlp.gate_up_proj = _ShardedGateUp()
    mlp.act_fn = lambda t: t[:, :4]
    mlp.down_proj = lambda t: (t, None)
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    attach_mxfp8_input(x, qa)
    mlp.forward(x)
    assert seen_types == [torch.Tensor]

    # P1-D(1): akr_moe.router_topk declines LoRA-wrapped moe.gate.
    class _FakeGateLoRA(BaseLayerWithLoRA):
        def __init__(self) -> None:
            nn.Module.__init__(self)

    fake_moe = SimpleNamespace(akr_router=SimpleNamespace(), gate=_FakeGateLoRA())
    assert akr_moe.router_topk(fake_moe, x) is None

    # P1-C: _apply_wo_a_lora dispatches both n_local_groups=1 and grouped (>1).
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    attn = DeepseekV41ROCMAiterMLAAttention.__new__(DeepseekV41ROCMAiterMLAAttention)
    attn.n_local_groups = 2
    attn.o_lora_rank = 4
    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _fake_grouped(z_in, x_in, la, lb):
        calls.append((tuple(z_in.shape), tuple(la.shape), tuple(lb.shape)))
        z_in.add_(1.0)

    attn.wo_a = SimpleNamespace(
        lora_a_stacked=(torch.zeros(2, 1, 8, 16, dtype=torch.bfloat16),),
        lora_b_stacked=(torch.zeros(2, 1, 8, 8, dtype=torch.bfloat16),),
        punica_wrapper=SimpleNamespace(add_lora_grouped_linear=_fake_grouped),
    )
    out = attn._apply_wo_a_lora(
        torch.zeros(3, 2, 16, dtype=torch.bfloat16),
        torch.zeros(3, 2, 4, dtype=torch.bfloat16),
    )
    assert out.shape == (3, 8) and torch.all(out == 1.0)
    assert calls == [((3, 2, 4), (2, 2, 8, 16), (2, 2, 4, 8))]
