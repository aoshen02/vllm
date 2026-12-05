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
    monkeypatch.setattr(indexer_topk_capturer, "_step_num_tokens", lambda: tokens[0])
    return tokens


def _buffer(topk=2, width=None):
    return torch.full((4, width or topk), -7, dtype=torch.int32)


class FakeIndexer(torch.nn.Module, IndexerTopkSource):
    """A layer module that is its own source."""

    def __init__(self, layer_id, topk=2, width=None):
        super().__init__()
        self.layer_id = layer_id
        self.topk_tokens = topk
        self.topk_indices_buffer = _buffer(topk, width)


class FakeImpl(IndexerTopkSource):
    def __init__(self, buffer):
        self.topk_indices_buffer = buffer


class FakeAttention(torch.nn.Module):
    """An attention layer whose sparse MLA impl is the source."""

    def __init__(self, layer_id, buffer):
        super().__init__()
        self.layer_name = f"model.layers.{layer_id}.self_attn.attn"
        self.impl = FakeImpl(buffer)


class TestIndexerTopkCapture:
    def test_layers_capture_into_their_slots(self, step_tokens):
        # Layers bind in any order and capture by layer id; a buffer wider
        # than top-k keeps its first top-k columns.
        model = torch.nn.Sequential(
            FakeIndexer(5, width=3), torch.nn.Linear(1, 1), FakeIndexer(2)
        )
        capturer = bind_indexer_topk_capturer(model, 4)
        step_tokens[0] = 2
        model[0].topk_indices_buffer[:2] = torch.tensor([[1, 2, 9], [3, 4, 9]])
        model[0].capture_indexer_topk()
        model[2].topk_indices_buffer[:2] = torch.tensor([[5, 6], [7, -1]])
        model[2].capture_indexer_topk()
        assert capturer.layer_ids == [2, 5]
        assert capturer.snapshot(2).tolist() == [
            [[5, 6], [1, 2]],
            [[7, -1], [3, 4]],
        ]

    def test_impls_of_attention_layers_are_sources(self, step_tokens):
        # A layer reusing another's top-k shares its buffer and stores the
        # same rows; an impl without a buffer is not an indexer layer; a
        # narrower layer's tail stays -1.
        shared = _buffer()
        model = torch.nn.Sequential(
            FakeAttention(1, shared),
            FakeAttention(2, shared),
            FakeAttention(3, None),
            FakeAttention(4, _buffer(topk=1)),
        )
        capturer = bind_indexer_topk_capturer(model, 4)
        step_tokens[0] = 1
        shared[:1] = torch.tensor([[0, 1]])
        model[3].impl.topk_indices_buffer[:1] = torch.tensor([[0]])
        for layer in model:
            layer.impl.capture_indexer_topk()
        assert capturer.layer_ids == [1, 2, 4]
        assert capturer.snapshot(1).tolist() == [[[0, 1], [0, 1], [0, -1]]]

    def test_a_step_where_a_layer_does_not_capture_is_refused(self, step_tokens):
        # A path that skips the call would store the layer's rows of an
        # earlier step; every step is checked.
        model = torch.nn.Sequential(FakeIndexer(0), FakeIndexer(1))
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
        FakeIndexer(0).capture_indexer_topk()

    @pytest.mark.parametrize(
        "layers,error",
        [
            ([], "no sparse-attention indexer layer"),
            ([FakeIndexer(0), FakeAttention(0, _buffer())], "two top-k sources"),
        ],
        ids=["no-indexer", "two-sources-of-a-layer"],
    )
    def test_models_without_one_source_per_layer_are_refused(self, layers, error):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1), *layers)
        with pytest.raises(ValueError, match=error):
            bind_indexer_topk_capturer(model, 4)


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
    model = torch.nn.Sequential(FakeIndexer(0))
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
    model = torch.nn.Sequential(FakeIndexer(0))
    with pytest.raises(ValueError, match="parallelism"):
        AuxFieldCapturer(model, _field_config(**parallel))
