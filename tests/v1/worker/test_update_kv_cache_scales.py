# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPUWorker.update_kv_cache_scales in-place FP8 scale refresh."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.v1.worker.gpu_worker import Worker


class _DummyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kv_cache_dtype = "fp8"
        self.quant_method = BaseKVCacheMethod(quant_config=None)
        self.quant_method.create_weights(self)
        self._k_scale = torch.tensor(1.0, dtype=torch.float32)
        self._v_scale = torch.tensor(1.0, dtype=torch.float32)
        self._q_scale = torch.tensor(1.0, dtype=torch.float32)
        self._prob_scale = torch.tensor(1.0, dtype=torch.float32)
        self._k_scale_float = 1.0
        self._v_scale_float = 1.0
        self._q_scale_float = 1.0
        self._k_scale_cpu = torch.tensor(1.0, dtype=torch.float32)
        self._v_scale_cpu = torch.tensor(1.0, dtype=torch.float32)


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _DummyAttention()


def _make_worker(model: torch.nn.Module) -> Worker:
    worker = object.__new__(Worker)
    worker._weight_update_active = False
    worker.weight_transfer_engine = None
    worker.vllm_config = None
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    return worker


def test_update_kv_cache_scales_in_place_preserves_pointers() -> None:
    model = _DummyModel()
    worker = _make_worker(model)
    k_ptr = model.attn._k_scale.data_ptr()
    v_ptr = model.attn._v_scale.data_ptr()

    updated = worker.update_kv_cache_scales(
        {"attn.k_scale": 0.25, "attn.v_scale": 0.5, "missing.k_scale": 1.0}
    )
    assert updated == 2
    assert model.attn._k_scale.data_ptr() == k_ptr
    assert model.attn._v_scale.data_ptr() == v_ptr
    assert model.attn._k_scale_float == pytest.approx(0.25)
    assert model.attn._v_scale_float == pytest.approx(0.5)
    assert model.attn._k_scale.item() == pytest.approx(0.25)
    assert model.attn._v_scale.item() == pytest.approx(0.5)
    assert model.attn._k_scale_cpu.item() == pytest.approx(0.25)
    assert model.attn._v_scale_cpu.item() == pytest.approx(0.5)


def test_update_kv_cache_scales_rejects_invalid_inputs() -> None:
    worker = _make_worker(_DummyModel())
    with pytest.raises(ValueError, match="Unsupported KV-cache scale"):
        worker.update_kv_cache_scales({"attn.weight": 1.0})
    with pytest.raises(ValueError, match="must be positive"):
        worker.update_kv_cache_scales({"attn.k_scale": 0.0})
    with pytest.raises(ValueError, match="must be positive"):
        worker.update_kv_cache_scales({"attn.v_scale": -1.0})
