# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.aux_output_connector.fields import AuxFieldCapturer
from vllm.model_executor.layers import indexer_topk_capturer
from vllm.model_executor.layers.indexer_topk_capturer import (
    IndexerTopkSource,
    bind_indexer_topk_capturer,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def step_tokens(monkeypatch):
    """Set the number of tokens of the running forward pass."""
    tokens = [4]
    monkeypatch.setattr(
        indexer_topk_capturer,
        "get_forward_context",
        lambda: SimpleNamespace(is_padding=torch.zeros(tokens[0], dtype=torch.bool)),
    )
    return tokens


def _buffer(width=2):
    return torch.full((4, width), -7, dtype=torch.int32)


class FakeIndexer(torch.nn.Module, IndexerTopkSource):
    """A layer module that is its own source."""

    def __init__(self, width=2):
        super().__init__()
        self.topk_indices_buffer = _buffer(width)


class FakeImpl(IndexerTopkSource):
    def __init__(self, buffer):
        self.topk_indices_buffer = buffer


class FakeAttention(torch.nn.Module):
    """An attention layer whose sparse MLA impl is the source."""

    def __init__(self, buffer):
        super().__init__()
        self.impl = FakeImpl(buffer)


class TestIndexerTopkCapture:
    def test_layers_capture_into_their_slots(self, step_tokens):
        # Slots follow the layer ids of the module paths, whatever the order
        # of the calls; a narrower layer's tail stays -1. A layer that
        # reuses another's top-k shares its buffer and stores the same rows;
        # an impl without a buffer is not an indexer layer.
        shared = _buffer()
        model = torch.nn.Sequential(
            FakeAttention(shared),
            torch.nn.Linear(1, 1),
            FakeAttention(shared),
            FakeAttention(None),
            FakeIndexer(width=1),
        )
        capturer = bind_indexer_topk_capturer(model, 4)
        step_tokens[0] = 2
        model[4].topk_indices_buffer[:2] = torch.tensor([[5], [6]])
        model[4].capture_indexer_topk()
        shared[:2] = torch.tensor([[0, 1], [2, 3]])
        model[0].impl.capture_indexer_topk()
        model[2].impl.capture_indexer_topk()
        assert capturer.layer_ids == [0, 2, 4]
        assert capturer.snapshot(2).tolist() == [
            [[0, 1], [0, 1], [5, -1]],
            [[2, 3], [2, 3], [6, -1]],
        ]

    def test_a_step_where_a_layer_does_not_capture_is_refused(self, step_tokens):
        # A path that skips the call would store the layer's rows of an
        # earlier step; every step is checked.
        model = torch.nn.Sequential(FakeIndexer(), FakeIndexer())
        capturer = bind_indexer_topk_capturer(model, 4)
        model[0].capture_indexer_topk()
        with pytest.raises(RuntimeError, match=r"layers \[1\]"):
            capturer.snapshot(1)
        model[0].capture_indexer_topk()
        model[1].capture_indexer_topk()
        capturer.snapshot(1)
        model[1].capture_indexer_topk()
        with pytest.raises(RuntimeError, match=r"layers \[0\]"):
            capturer.snapshot(1)

    def test_an_unbound_source_does_nothing(self):
        FakeIndexer().capture_indexer_topk()

    def test_a_model_without_indexer_layers_is_refused(self):
        with pytest.raises(ValueError, match="no sparse-attention indexer"):
            bind_indexer_topk_capturer(torch.nn.Sequential(torch.nn.Linear(1, 1)), 4)


def _field_config(dcp=1, pcp=1, tp=1, shard_q=True):
    return SimpleNamespace(
        aux_output_config=SimpleNamespace(aux_fields={"indexer_topk"}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=tp,
        ),
        attention_config=SimpleNamespace(sparse_mla_shard_q=shard_q),
    )


@pytest.mark.parametrize(
    "parallel",
    [dict(), dict(tp=2, shard_q=False)],
    ids=["tp1", "tp2-without-shardq"],
)
def test_field_capturer_snapshots_every_enabled_field(parallel, step_tokens):
    model = torch.nn.Sequential(FakeIndexer())
    capturer = AuxFieldCapturer(model, _field_config(**parallel))
    step_tokens[0] = 3
    model[0].topk_indices_buffer[:3] = torch.tensor([[1, 2], [3, 4], [5, 6]])
    model[0].capture_indexer_topk()
    snapshot = capturer.snapshot(2)
    assert {name: rows.tolist() for name, rows in snapshot.items()} == {
        "indexer_topk": [[[1, 2]], [[3, 4]]]
    }


@pytest.mark.parametrize(
    "parallel",
    [dict(dcp=2), dict(pcp=2), dict(tp=2)],
    ids=["dcp", "pcp", "tp-shardq"],
)
def test_indexer_topk_refuses_token_sharded_indexers(parallel):
    # The first rank's top-k rows would cover only its share of the step.
    model = torch.nn.Sequential(FakeIndexer())
    with pytest.raises(ValueError, match="parallelism"):
        AuxFieldCapturer(model, _field_config(**parallel))
