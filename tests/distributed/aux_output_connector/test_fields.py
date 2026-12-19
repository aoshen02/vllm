# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `FIELD_BINDERS` registry, `hidden_states`, and `topk_logprobs`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.distributed.aux_output_connector.utils import (
    DictObjectStore,
    wait_for_writer,
)
from vllm.config.aux_output import AuxOutputConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
)
from vllm.distributed.aux_output_connector.fields import (
    FIELD_BINDERS,
    HIDDEN_STATES,
    TOPK_LOGPROBS,
    TOPK_TOKEN_IDS,
    AuxFieldCapturer,
    FieldCaptureContext,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    AuxRowsMisaligned,
    cp_token_ranges,
    read_aux_tensors,
    read_aux_tensors_batch,
    verify_aux_rows,
)
from vllm.distributed.aux_output_connector.worker import (
    ObjectAuxOutputWorkerConnector,
)

pytestmark = pytest.mark.cpu_test


def _make_vllm_config(aux_cfg: AuxOutputConfig) -> SimpleNamespace:
    return SimpleNamespace(
        aux_output_config=aux_cfg,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        max_concurrent_batches=2,
    )


class _FakeLogitsProcessor:
    def __init__(
        self,
        org_vocab_size: int,
        *,
        logits_as_input: bool = False,
    ) -> None:
        self.org_vocab_size = org_vocab_size
        self.logits_as_input = logits_as_input
        self.call_row_counts: list[int] = []

    def get_top_k_tokens(
        self,
        lm_head,
        hidden_states: torch.Tensor,
        k: int,
        embedding_bias: torch.Tensor | None = None,
        *,
        return_log_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert return_log_probs is True
        self.call_row_counts.append(len(hidden_states))
        logits = hidden_states.float() @ lm_head.weight.float().T
        if embedding_bias is not None:
            logits = logits + embedding_bias.float()
        values, ids = torch.log_softmax(logits, dim=-1).topk(k, dim=-1)
        return ids, values


def _make_lm_model(
    hidden_dim: int,
    vocab_size: int,
    *,
    tp_size: int = 1,
    with_bias: bool = False,
    vlm_wrapper: bool = False,
    logits_as_input: bool = False,
) -> tuple[torch.nn.Module, _FakeLogitsProcessor, SimpleNamespace]:
    weight = torch.randn((vocab_size, hidden_dim), dtype=torch.float32)
    bias = torch.randn(vocab_size, dtype=torch.float32) if with_bias else None
    lm_head = SimpleNamespace(
        weight=weight,
        bias=bias,
        tp_size=tp_size,
        num_embeddings_per_partition=vocab_size // tp_size,
    )
    lp = _FakeLogitsProcessor(vocab_size, logits_as_input=logits_as_input)
    inner = torch.nn.Module()
    inner.lm_head = lm_head  # type: ignore[assignment]
    inner.logits_processor = lp  # type: ignore[assignment]
    if not vlm_wrapper:
        return inner, lp, lm_head

    outer = torch.nn.Module()
    outer.language_model = inner
    outer.get_language_model = lambda: inner  # type: ignore[method-assign]
    return outer, lp, lm_head


def test_field_binders_snapshot_bfloat16_and_extensibility(monkeypatch):
    aux_cfg = AuxOutputConfig(
        enable_return_hidden_states=True, object_key_prefix="run-1"
    )
    vllm_cfg = _make_vllm_config(aux_cfg)
    capturer = AuxFieldCapturer(torch.nn.Linear(8, 8), vllm_cfg)

    hs = torch.randn((10, 8), dtype=torch.bfloat16)
    tensors, meta = capturer.snapshot(6, FieldCaptureContext(hidden_states=hs))
    assert meta == {"hidden_states_dtype": "bfloat16"}
    assert tensors[HIDDEN_STATES].dtype == torch.int16
    assert tensors[HIDDEN_STATES].shape == (6, 8)
    assert torch.equal(tensors[HIDDEN_STATES].view(torch.bfloat16), hs[:6])

    # Snapshot must be decoupled from subsequent in-place overwrites of hs.
    expected = hs[:6].clone()
    hs.zero_()
    assert torch.equal(tensors[HIDDEN_STATES].view(torch.bfloat16), expected)

    with pytest.raises(ValueError, match="requires LM-head hidden_states"):
        capturer.snapshot(6, FieldCaptureContext(hidden_states=None))

    # Registering a plain callable binder requires zero changes to AuxFieldCapturer.
    custom_data = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    monkeypatch.setitem(
        FIELD_BINDERS,
        "custom_probe",
        lambda _model, _cfg: (
            lambda num_rows, _ctx: (
                {"custom_probe": custom_data[:num_rows].clone()},
                {"tag": "v1"},
            )
        ),
    )
    custom_cfg = SimpleNamespace(
        aux_output_config=SimpleNamespace(
            aux_fields=frozenset({HIDDEN_STATES, "custom_probe"})
        )
    )
    cap2 = AuxFieldCapturer(torch.nn.Linear(4, 4), custom_cfg)  # type: ignore[arg-type]
    t2, m2 = cap2.snapshot(4, FieldCaptureContext(hidden_states=expected))
    assert set(t2) == {HIDDEN_STATES, "custom_probe"}
    assert m2 == {"hidden_states_dtype": "bfloat16", "tag": "v1"}
    assert torch.equal(t2["custom_probe"], custom_data[:4])


@pytest.mark.parametrize("vlm_wrapper", [False, True], ids=["llm", "vlm"])
def test_topk_logprobs_binder_chunking_tp_scaling_and_validation(
    monkeypatch, vlm_wrapper
):
    import vllm.v1.worker.gpu.sample.prompt_logprob as plp

    monkeypatch.setattr(plp, "CHUNK_SIZE", 2)
    monkeypatch.setattr(plp, "TOPK_MAX_ELEMENTS", 1024)

    # tp_size=2 scales chunk size from 2 -> 4, so 9 rows execute in [4, 4, 1].
    model, lp, lm_head = _make_lm_model(
        hidden_dim=8, vocab_size=32, tp_size=2, with_bias=True, vlm_wrapper=vlm_wrapper
    )
    aux_cfg = AuxOutputConfig(return_topk_logprobs=5, object_key_prefix="topk-1")
    capturer = AuxFieldCapturer(model, _make_vllm_config(aux_cfg))  # type: ignore[arg-type]

    # Zero rows must not invoke get_top_k_tokens.
    hs = torch.randn((11, 8), dtype=torch.bfloat16)
    empty_t, empty_m = capturer.snapshot(0, FieldCaptureContext(hidden_states=hs))
    assert lp.call_row_counts == []
    assert empty_m == {}
    assert empty_t[TOPK_TOKEN_IDS].shape == (0, 5)
    assert empty_t[TOPK_TOKEN_IDS].dtype == torch.int32
    assert empty_t[TOPK_LOGPROBS].shape == (0, 5)
    assert empty_t[TOPK_LOGPROBS].dtype == torch.float32

    tensors, meta = capturer.snapshot(9, FieldCaptureContext(hidden_states=hs))
    assert lp.call_row_counts == [4, 4, 1]
    assert meta == {}
    assert tensors[TOPK_TOKEN_IDS].dtype == torch.int32
    assert tensors[TOPK_LOGPROBS].dtype == torch.float32
    expected_logits = hs[:9].float() @ lm_head.weight.T + lm_head.bias
    exp_vals, exp_ids = torch.log_softmax(expected_logits, dim=-1).topk(5, dim=-1)
    assert torch.equal(tensors[TOPK_TOKEN_IDS], exp_ids.to(torch.int32))
    torch.testing.assert_close(tensors[TOPK_LOGPROBS], exp_vals)

    with pytest.raises(ValueError, match="requires LM-head hidden_states"):
        capturer.snapshot(4, FieldCaptureContext(hidden_states=None))

    # Validation guards: k > org_vocab_size, k > shard size, logits_as_input,
    # and models without logits_processor / lm_head.
    bad_vocab_cfg = _make_vllm_config(
        AuxOutputConfig(return_topk_logprobs=64, object_key_prefix="topk-1")
    )
    with pytest.raises(ValueError, match="exceeds vocab_size"):
        AuxFieldCapturer(model, bad_vocab_cfg)  # type: ignore[arg-type]

    bad_shard_cfg = _make_vllm_config(
        AuxOutputConfig(return_topk_logprobs=20, object_key_prefix="topk-1")
    )
    with pytest.raises(ValueError, match="per-TP-rank vocab shard size"):
        AuxFieldCapturer(model, bad_shard_cfg)  # type: ignore[arg-type]

    lai_model, _, _ = _make_lm_model(8, 32, logits_as_input=True)
    with pytest.raises(ValueError, match="logits_as_input"):
        AuxFieldCapturer(lai_model, _make_vllm_config(aux_cfg))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="logits_processor.get_top_k_tokens"):
        AuxFieldCapturer(torch.nn.Linear(8, 8), _make_vllm_config(aux_cfg))  # type: ignore[arg-type]


def test_worker_tp_collective_and_non_owning_rank_isolation(monkeypatch):
    """Non-zero TP ranks on the last PP stage must execute collective binders
    (like `topk_logprobs`) in lockstep with TP0 while skipping non-collective
    binders (like `hidden_states`) and returning `None` (no D2H / no writes)."""
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=False),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    # 1) hidden_states only -> non-zero TP rank skips binding & prepare_output.
    hs_only_cfg = AuxOutputConfig(
        enable_return_hidden_states=True, object_key_prefix="tp-test"
    )
    w_hs = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(hs_only_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(8, 8),
    )
    w_hs.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_hs._writer is None
    assert w_hs._field_capturer is None
    assert not w_hs._owns_output()
    w_hs.close()

    # 2) topk_logprobs + hidden_states -> non-zero TP rank binds ONLY topk_logprobs
    # and runs its collective in prepare_output without creating PendingAuxOutput.
    model, lp, _ = _make_lm_model(hidden_dim=8, vocab_size=32, tp_size=2)
    both_cfg = AuxOutputConfig(
        enable_return_hidden_states=True,
        return_topk_logprobs=4,
        object_key_prefix="tp-test",
    )
    w_tp1 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(both_cfg),  # type: ignore[arg-type]
        model=model,
    )
    w_tp1.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_tp1._writer is None
    assert not w_tp1._owns_output()
    assert w_tp1._field_capturer is not None
    assert set(w_tp1._field_capturer._snapshots) == {TOPK_LOGPROBS}

    w_tp1.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={"req-1": 0},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-1"],
            object_block_size=4,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=["req-1"],
        query_start_loc_np=np.array([0, 6], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=torch.arange(6, dtype=torch.int32),
    )
    pending = w_tp1.prepare_output(
        input_batch,  # type: ignore[arg-type]
        FieldCaptureContext(hidden_states=torch.randn((6, 8), dtype=torch.bfloat16)),
    )
    assert pending is None
    assert lp.call_row_counts == [6]
    assert w_tp1._pending_outputs == []
    w_tp1.close()

    # 3) Non-last PP rank skips even collective binders.
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=False),
    )
    w_pp0 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(both_cfg),  # type: ignore[arg-type]
        model=model,
    )
    w_pp0.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_pp0._writer is None
    assert w_pp0._field_capturer is None
    w_pp0.close()


def test_worker_standalone_hidden_states_end_to_end_and_cp_read(monkeypatch):
    """Dense-model teacher (`enable_return_routed_experts=False`,
    `enable_return_hidden_states=True`) writes BF16 hidden_states + token_ids
    via `ObjectAuxOutputWorkerConnector` and reads back bit-exact full & CP slices."""
    store = DictObjectStore()
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.create_aux_object_store",
        lambda _name, _extra: store,
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    aux_cfg = AuxOutputConfig(
        enable_return_routed_experts=False,
        enable_return_hidden_states=True,
        object_key_prefix="teacher-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(16, 16),
    )
    assert worker._capturer is None
    assert worker._field_capturer is None
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert worker._field_capturer is not None

    # Step 1: 16 tokens split across 4 blocks of 4 tokens
    block_size = 4
    n_tok = 16
    token_ids = torch.arange(100, 100 + n_tok, dtype=torch.int32)
    hidden = torch.randn((n_tok, 16), dtype=torch.bfloat16)
    spans = [
        (f"teacher-run/g0/b{i}", i * block_size, (i + 1) * block_size) for i in range(4)
    ]

    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={"req-1": 0},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-1"],
            object_block_size=block_size,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=["req-1"],
        query_start_loc_np=np.array([0, n_tok], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=token_ids,
    )
    pending = worker.prepare_output(
        input_batch, FieldCaptureContext(hidden_states=hidden)
    )  # type: ignore[arg-type]
    assert pending is not None
    pending.enqueue_cpu_copy(
        num_sampled=np.array([1], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    assert worker.process_output(pending) == {}
    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={},
            block_hashes={},
            finished_requests={"req-1"},
            object_writes={"req-1": spans},
        )
    )
    assert worker._writer is not None
    wait_for_writer(worker._writer)

    # Full read back: BF16 bit-exact + verify_aux_rows pass
    got_hs, got_tids, got_pos = read_aux_tensors(store, spans, HIDDEN_STATES)
    assert got_hs.dtype == torch.bfloat16
    assert torch.equal(got_hs, hidden)
    verify_aux_rows(token_ids.numpy(), np.arange(n_tok), got_tids, got_pos)

    # Pre-allocated torch.bfloat16 CPU tensor receives scatter directly (zero copy).
    out_bf16 = torch.empty((n_tok + 4, 16), dtype=torch.bfloat16)
    got_out, _, _ = read_aux_tensors(store, spans, HIDDEN_STATES, out=out_bf16)
    assert got_out.dtype == torch.bfloat16
    assert got_out.shape == (n_tok, 16)
    assert got_out.data_ptr() == out_bf16.data_ptr()
    assert torch.equal(got_out, hidden)

    # Wrong token_ids must raise AuxRowsMisaligned
    bad_tids = token_ids.numpy().copy()
    bad_tids[5] += 999
    with pytest.raises(AuxRowsMisaligned):
        verify_aux_rows(bad_tids, np.arange(n_tok), got_tids, got_pos)

    # Selective CP=4 Zigzag read (rank 0 -> [0, 2) and [14, 16))
    ranges = cp_token_ranges(n_tok, 0, 4, zigzag=True)
    batch_out_buf = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    batch_out = read_aux_tensors_batch(
        store, [spans], HIDDEN_STATES, out=batch_out_buf, token_ranges_list=[ranges]
    )
    cp_hs, cp_tids, cp_pos = batch_out[0]
    expected_cp = torch.cat([hidden[0:2], hidden[14:16]], dim=0)
    assert cp_hs.data_ptr() == batch_out_buf.data_ptr()
    assert torch.equal(cp_hs, expected_cp)
    verify_aux_rows(
        np.concatenate([token_ids.numpy()[0:2], token_ids.numpy()[14:16]]),
        np.array([0, 1, 14, 15], dtype=np.int64),
        cp_tids,
        cp_pos,
    )

    worker.close()


def test_worker_topk_logprobs_end_to_end(monkeypatch):
    """End-to-end `return_topk_logprobs` + `enable_return_hidden_states`
    delivery and CP selective read via `read_aux_tensors(_batch)`."""
    store = DictObjectStore()
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.create_aux_object_store",
        lambda _name, _extra: store,
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    hidden_dim, vocab_size, k = 16, 64, 8
    model, _, lm_head = _make_lm_model(hidden_dim, vocab_size, with_bias=True)
    aux_cfg = AuxOutputConfig(
        enable_return_hidden_states=True,
        return_topk_logprobs=k,
        object_key_prefix="sc-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=model,
    )
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]

    block_size = 4
    n_tok = 16
    token_ids = torch.arange(200, 200 + n_tok, dtype=torch.int32)
    hidden = torch.randn((n_tok, hidden_dim), dtype=torch.bfloat16)
    spans = [
        (f"sc-run/g0/b{i}", i * block_size, (i + 1) * block_size) for i in range(4)
    ]

    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={"req-1": 0},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-1"],
            object_block_size=block_size,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=["req-1"],
        query_start_loc_np=np.array([0, n_tok], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=token_ids,
    )
    pending = worker.prepare_output(
        input_batch,  # type: ignore[arg-type]
        FieldCaptureContext(hidden_states=hidden),
    )
    assert pending is not None
    pending.enqueue_cpu_copy(
        num_sampled=np.array([1], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    worker.process_output(pending)
    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={},
            block_hashes={},
            finished_requests={"req-1"},
            object_writes={"req-1": spans},
        )
    )
    assert worker._writer is not None
    wait_for_writer(worker._writer)

    expected_logits = hidden.float() @ lm_head.weight.T + lm_head.bias
    exp_vals, exp_ids = torch.log_softmax(expected_logits, dim=-1).topk(k, dim=-1)

    got_ids, got_tids, got_pos = read_aux_tensors(store, spans, TOPK_TOKEN_IDS)
    got_lps, _, _ = read_aux_tensors(store, spans, TOPK_LOGPROBS)
    got_hs, _, _ = read_aux_tensors(store, spans, HIDDEN_STATES)
    assert torch.equal(got_ids, exp_ids.to(torch.int32))
    torch.testing.assert_close(got_lps, exp_vals)
    assert torch.equal(got_hs, hidden)
    verify_aux_rows(token_ids.numpy(), np.arange(n_tok), got_tids, got_pos)

    # Selective CP=4 zigzag read returns exact slices.
    ranges = cp_token_ranges(n_tok, 0, 4, zigzag=True)
    cp_ids, cp_tids, cp_pos = read_aux_tensors_batch(
        store, [spans], TOPK_TOKEN_IDS, token_ranges_list=[ranges]
    )[0]
    cp_lps, _, _ = read_aux_tensors_batch(
        store, [spans], TOPK_LOGPROBS, token_ranges_list=[ranges]
    )[0]
    assert torch.equal(
        cp_ids, torch.cat([exp_ids[0:2], exp_ids[14:16]], dim=0).to(torch.int32)
    )
    torch.testing.assert_close(cp_lps, torch.cat([exp_vals[0:2], exp_vals[14:16]]))
    verify_aux_rows(
        np.concatenate([token_ids.numpy()[0:2], token_ids.numpy()[14:16]]),
        np.array([0, 1, 14, 15], dtype=np.int64),
        cp_tids,
        cp_pos,
    )

    worker.close()


def test_non_owning_pp_rank_skips_field_binding_and_writer(monkeypatch):
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=False),
    )
    aux_cfg = AuxOutputConfig(
        enable_return_routed_experts=False,
        enable_return_hidden_states=True,
        object_key_prefix="teacher-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(16, 16),
    )
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert worker._writer is None
    assert worker._field_capturer is None
    assert not worker._owns_output()
    worker.close()


def test_read_aux_tensors_generic_field_preallocated_out_and_fp16():
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    fp16 = torch.randn((8, 12), dtype=torch.float16)
    tids = np.arange(8, dtype=np.int32)
    writer.put(
        [
            (
                "run/g/b0",
                {"custom_embeds": fp16[:4].numpy(), "token_ids": tids[:4]},
                {"start": "0", "custom_embeds_dtype": "float16"},
            ),
            (
                "run/g/b1",
                {"custom_embeds": fp16[4:].numpy(), "token_ids": tids[4:]},
                {"start": "4", "custom_embeds_dtype": "float16"},
            ),
        ]
    )
    wait_for_writer(writer)
    out = np.empty((8, 12), dtype=np.float16)
    got, got_tids, got_pos = read_aux_tensors(
        store, [("run/g/b0", 0, 4), ("run/g/b1", 4, 8)], "custom_embeds", out=out
    )
    assert got.dtype == torch.float16
    assert torch.equal(got, fp16)
    verify_aux_rows(tids, np.arange(8), got_tids, got_pos)
    writer.close()


def test_snapshot_field_tensor_and_topk_reject_out_of_bounds_rows():
    from vllm.distributed.aux_output_connector.fields import snapshot_field_tensor

    hs = torch.randn((4, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requested 5 rows"):
        snapshot_field_tensor(HIDDEN_STATES, hs, 5)
    with pytest.raises(ValueError, match="requested -1 rows"):
        snapshot_field_tensor(HIDDEN_STATES, hs, -1)

    model, _, _ = _make_lm_model(hidden_dim=8, vocab_size=16)
    cfg = _make_vllm_config(
        AuxOutputConfig(
            enable_return_routed_experts=False,
            return_topk_logprobs=4,
            object_key_prefix="run",
        )
    )
    cap = AuxFieldCapturer(model, cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requested 5 rows"):
        cap.snapshot(5, FieldCaptureContext(hidden_states=hs))


def test_resolve_topk_head_rejects_opaque_head_nonpositive_scale_and_unwraps_vlm():
    from vllm.distributed.aux_output_connector.fields import _resolve_topk_head

    _, lp, lm_head = _make_lm_model(hidden_dim=8, vocab_size=32)

    # Rejects opaque_head even if logits_processor & lm_head are present.
    opaque_model = SimpleNamespace(
        logits_processor=lp, lm_head=lm_head, opaque_head=object()
    )
    with pytest.raises(ValueError, match="opaque LM head"):
        _resolve_topk_head(opaque_model, 4)  # type: ignore[arg-type]

    # Rejects non-positive / non-finite scale at bind time.
    for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
        bad_scale_lp = _FakeLogitsProcessor(org_vocab_size=32)
        bad_scale_lp.scale = bad_scale  # type: ignore[attr-defined]
        with pytest.raises(ValueError, match="positive finite logits_processor.scale"):
            _resolve_topk_head(
                SimpleNamespace(logits_processor=bad_scale_lp, lm_head=lm_head),  # type: ignore[arg-type]
                4,
            )

    # Unwraps VLM even when outer wrapper sets logits_processor=None and
    # get_language_model() raises NotImplementedError.
    inner = SimpleNamespace(logits_processor=lp, lm_head=lm_head)

    class _VLMWrapper:
        logits_processor = None
        language_model = inner

        def get_language_model(self):
            raise NotImplementedError

    got_lp, got_head = _resolve_topk_head(_VLMWrapper(), 4)  # type: ignore[arg-type]
    assert got_lp is lp and got_head is lm_head


def test_topk_tp_chunk_size_and_multi_step_rejection_with_all_fields(monkeypatch):
    from vllm.distributed.aux_output_connector.fields import _bind_topk_logprobs
    from vllm.v1.worker.gpu.sample.prompt_logprob import TOPK_MAX_ELEMENTS

    # TP=8 with large k must cap chunk_size by TOPK_MAX_ELEMENTS // (k * tp_size).
    k_big = 2048
    tp_size = 8
    model_tp, lp_tp, _ = _make_lm_model(
        hidden_dim=4, vocab_size=4096 * tp_size, tp_size=tp_size
    )
    cfg_tp = _make_vllm_config(
        AuxOutputConfig(
            enable_return_routed_experts=False,
            return_topk_logprobs=k_big,
            object_key_prefix="run",
        )
    )
    snap_fn = _bind_topk_logprobs(model_tp, cfg_tp)  # type: ignore[arg-type]
    max_expected_chunk = max(1, TOPK_MAX_ELEMENTS // (k_big * tp_size))
    snap_fn(
        max_expected_chunk + 5,
        FieldCaptureContext(hidden_states=torch.randn((max_expected_chunk + 5, 4))),
    )
    assert max(lp_tp.call_row_counts) <= max_expected_chunk

    # Multi-step chunked prefill + speculative rejection with hidden_states + topk.
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )
    store = DictObjectStore()
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.create_aux_object_store",
        lambda _name, _cfg: store,
    )
    k = 4
    model, _, _ = _make_lm_model(hidden_dim=8, vocab_size=32)
    aux_cfg = AuxOutputConfig(
        enable_return_routed_experts=False,
        enable_return_hidden_states=True,
        return_topk_logprobs=k,
        object_key_prefix="multi",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
    )
    try:
        worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]

        # Step 1: prefill 6 tokens [0..6), keep all 6.
        worker.begin_step(
            AuxOutputConnectorMetadata(
                generation=0,
                requests={},
                block_hashes={},
                finished_requests=(),
                object_runs=["req-1"],
                object_block_size=8,
            )
        )
        tids_all = torch.arange(100, 110, dtype=torch.int32)
        hs_all = torch.randn((10, 8), dtype=torch.bfloat16)
        p1 = worker.prepare_output(
            SimpleNamespace(
                req_ids=["req-1"],
                query_start_loc_np=np.array([0, 6], dtype=np.int32),
                num_computed_tokens_np=np.array([0], dtype=np.int32),
                input_ids=tids_all[:6],
            ),  # type: ignore[arg-type]
            FieldCaptureContext(hidden_states=hs_all[:6]),
        )
        assert p1 is not None
        p1.enqueue_cpu_copy(
            np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)
        )
        worker.process_output(p1)

        # Step 2: schedule 4 tokens [6..10), reject last 2 (keep [6..8)).
        p2 = worker.prepare_output(
            SimpleNamespace(
                req_ids=["req-1"],
                query_start_loc_np=np.array([0, 4], dtype=np.int32),
                num_computed_tokens_np=np.array([6], dtype=np.int32),
                input_ids=tids_all[6:10],
            ),  # type: ignore[arg-type]
            FieldCaptureContext(hidden_states=hs_all[6:10]),
        )
        assert p2 is not None
        p2.enqueue_cpu_copy(
            np.array([1], dtype=np.int32), np.array([2], dtype=np.int32)
        )
        worker.process_output(p2)

        spans = [("multi/g/b0", 0, 8)]
        worker.begin_step(
            AuxOutputConnectorMetadata(
                generation=0,
                requests={},
                block_hashes={},
                finished_requests=("req-1",),
                object_writes={"req-1": spans},
            )
        )
        assert worker._writer is not None
        wait_for_writer(worker._writer)
        got_hs, got_tids, got_pos = read_aux_tensors(store, spans, HIDDEN_STATES)
        got_ids, _, _ = read_aux_tensors(store, spans, TOPK_TOKEN_IDS)
        got_lps, _, _ = read_aux_tensors(store, spans, TOPK_LOGPROBS)
        assert torch.equal(got_hs, hs_all[:8])
        assert got_ids.shape == (8, k) and got_ids.dtype == torch.int32
        assert got_lps.shape == (8, k) and got_lps.dtype == torch.float32
        verify_aux_rows(tids_all[:8].numpy(), np.arange(8), got_tids, got_pos)
    finally:
        worker.close()


def test_pre_snapshot_row_trimming_mixed_batch_and_tp_lockstep(monkeypatch):
    """`capture_from_prompt_start` trims prompt rows BEFORE GPU snapshot and
    LM-head top-k compute across chunked prefill, mixed batches (contiguous
    slice and non-contiguous index_select), and non-owning TP ranks."""
    store = DictObjectStore()
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.create_aux_object_store",
        lambda _name, _extra: store,
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    k = 3
    vocab = 32
    hidden_dim = 8
    cfg = AuxOutputConfig(
        enable_return_hidden_states=True,
        return_topk_logprobs=k,
        object_key_prefix="trim-test",
        capture_from_prompt_start=True,
    )
    model_tp0, lp_tp0, _ = _make_lm_model(
        hidden_dim=hidden_dim, vocab_size=vocab, tp_size=2
    )
    model_tp1, lp_tp1, _ = _make_lm_model(
        hidden_dim=hidden_dim, vocab_size=vocab, tp_size=2
    )

    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    w_tp0 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(cfg),  # type: ignore[arg-type]
        model=model_tp0,
    )
    w_tp0.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]

    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=False),
    )
    w_tp1 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(cfg),  # type: ignore[arg-type]
        model=model_tp1,
    )
    w_tp1.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]

    try:
        meta_start = AuxOutputConnectorMetadata(
            generation=0,
            requests={},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-a", "req-b", "req-c"],
            object_block_size=4,
            object_run_starts={"req-a": 8, "req-b": 12, "req-c": 4},
        )
        w_tp0.begin_step(meta_start)
        w_tp1.begin_step(meta_start)

        # Step 1: all tokens fall before capture_start -> 0 rows snapshotted
        # on both TP ranks.
        hs_skip = torch.randn((8, hidden_dim), dtype=torch.bfloat16)
        batch_skip = SimpleNamespace(
            req_ids=["req-a", "req-b"],
            query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
            num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
            input_ids=torch.arange(8, dtype=torch.int32),
        )
        assert (
            w_tp0.prepare_output(
                batch_skip,  # type: ignore[arg-type]
                FieldCaptureContext(hidden_states=hs_skip),
            )
            is None
        )
        assert (
            w_tp1.prepare_output(
                batch_skip,  # type: ignore[arg-type]
                FieldCaptureContext(hidden_states=hs_skip),
            )
            is None
        )
        assert lp_tp0.call_row_counts == []
        assert lp_tp1.call_row_counts == []

        # Step 2: non-contiguous mixed batch:
        # - req-a at [8, 12): KEEP all 4 rows (batch [0, 4))
        # - req-b at [4, 12): SKIP all 8 rows (batch [4, 12), capture_start=12)
        # - req-c at [2, 8):  KEEP trailing 4 rows [4, 8) (batch [14, 18))
        # Total kept = 8 out of 18 rows!
        hs_mix = torch.randn((18, hidden_dim), dtype=torch.bfloat16)
        tids_mix = torch.arange(200, 218, dtype=torch.int32)
        batch_mix = SimpleNamespace(
            req_ids=["req-a", "req-b", "req-c"],
            query_start_loc_np=np.array([0, 4, 12, 18], dtype=np.int32),
            num_computed_tokens_np=np.array([8, 4, 2], dtype=np.int32),
            input_ids=tids_mix,
        )
        p0 = w_tp0.prepare_output(
            batch_mix,  # type: ignore[arg-type]
            FieldCaptureContext(hidden_states=hs_mix),
        )
        p1 = w_tp1.prepare_output(
            batch_mix,  # type: ignore[arg-type]
            FieldCaptureContext(hidden_states=hs_mix),
        )
        assert p0 is not None and p1 is None
        # Both TP ranks executed top-k on ONLY the 8 kept rows in lockstep!
        assert lp_tp0.call_row_counts == [8]
        assert lp_tp1.call_row_counts == [8]
        assert p0.field_tensors_gpu[HIDDEN_STATES].shape == (8, hidden_dim)
        assert p0.input_ids_gpu is not None and p0.input_ids_gpu.shape == (8,)

        p0.enqueue_cpu_copy(
            np.array([1, 0, 1], dtype=np.int32), np.array([0, 0, 0], dtype=np.int32)
        )
        w_tp0.process_output(p0)

        spans_a = [("trim-test/g/a_b2", 8, 12)]
        spans_c = [("trim-test/g/c_b1", 4, 8)]
        meta_end = AuxOutputConnectorMetadata(
            generation=0,
            requests={},
            block_hashes={},
            finished_requests=("req-a", "req-b", "req-c"),
            object_writes={"req-a": spans_a, "req-c": spans_c},
        )
        w_tp0.begin_step(meta_end)
        w_tp1.begin_step(meta_end)
        assert w_tp0._writer is not None
        w_tp0.flush(timeout_s=5.0)
        assert w_tp0._run_starts == {}
        assert w_tp1._run_starts == {}

        got_a, tids_a, pos_a = read_aux_tensors(store, spans_a, HIDDEN_STATES)
        got_c, tids_c, pos_c = read_aux_tensors(store, spans_c, HIDDEN_STATES)
        assert torch.equal(got_a, hs_mix[0:4])
        assert torch.equal(got_c, hs_mix[14:18])
        verify_aux_rows(tids_mix[0:4].numpy(), np.arange(8, 12), tids_a, pos_a)
        verify_aux_rows(tids_mix[14:18].numpy(), np.arange(4, 8), tids_c, pos_c)
    finally:
        w_tp0.close()
        w_tp1.close()


def test_fields_non_contiguous_bf16_and_dedup_gather_with_bounds():
    """`snapshot_field_tensor` handles non-contiguous bfloat16 rows and respects
    `num_rows` bounds with `row_indices`; `AuxFieldCapturer.snapshot` gathers
    `hidden_states` once when multiple fields share tensor `row_indices`."""
    from vllm.distributed.aux_output_connector.fields import snapshot_field_tensor

    # Non-contiguous bfloat16 tensor (transposed) must not fail `.view(int16)`.
    base = torch.randn((8, 6), dtype=torch.bfloat16).t()  # shape (6, 8), non-contig
    assert not base.is_contiguous()
    snap, meta = snapshot_field_tensor(HIDDEN_STATES, base, 4, row_indices=slice(1, 4))
    assert meta == {f"{HIDDEN_STATES}_dtype": "bfloat16"}
    assert snap.dtype == torch.int16 and snap.is_contiguous()
    assert torch.equal(snap.view(torch.bfloat16), base[1:4])

    # Open-ended slice must still respect `num_rows` boundary (no stale padding).
    padded = torch.arange(20, dtype=torch.float32).view(10, 2)
    snap_bounded, _ = snapshot_field_tensor(
        HIDDEN_STATES, padded, 4, row_indices=slice(2, None)
    )
    assert torch.equal(snap_bounded, padded[2:4])

    # Multiple fields with tensor row_indices share one pre-gathered hidden_states.
    model, lp, _ = _make_lm_model(hidden_dim=8, vocab_size=32, tp_size=1)
    cfg = _make_vllm_config(
        AuxOutputConfig(
            enable_return_hidden_states=True,
            return_topk_logprobs=4,
            object_key_prefix="dedup-test",
        )
    )
    capturer = AuxFieldCapturer(model, cfg)  # type: ignore[arg-type]
    hs = torch.randn((10, 8), dtype=torch.bfloat16)
    idx = torch.tensor([1, 3, 7], dtype=torch.long)
    tensors, meta2 = capturer.snapshot(
        8, FieldCaptureContext(hidden_states=hs, row_indices=idx)
    )
    assert lp.call_row_counts == [3]
    assert meta2 == {f"{HIDDEN_STATES}_dtype": "bfloat16"}
    assert torch.equal(tensors[HIDDEN_STATES].view(torch.bfloat16), hs[idx])
    assert tensors[TOPK_TOKEN_IDS].shape == (3, 4)
    assert tensors[TOPK_LOGPROBS].shape == (3, 4)
