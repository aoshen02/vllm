# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm.config import AuxOutputConfig
from vllm.config.utils import hash_config
from vllm.distributed.aux_output_connector.connector import (
    InlineAuxOutputSchedulerConnector,
    ObjectAuxOutputSchedulerConnector,
)
from vllm.distributed.aux_output_connector.fields import (
    AuxFieldCapturer,
    FieldCaptureContext,
)
from vllm.distributed.aux_output_connector.worker import (
    InlineAuxOutputWorkerConnector,
)
from vllm.model_executor.models.interfaces import (
    SupportsAuxOutputs,
    supports_aux_outputs,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


class _StaticPRMProbeModel(nn.Module, SupportsAuxOutputs):
    """Minimal FULL-CUDA-Graph-safe model with a static PRM probe buffer."""

    def __init__(self, max_tokens: int = 64, width: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(4, width, bias=False)
        self.register_buffer("_prm_buf", torch.zeros(max_tokens, width))
        self._last_n = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        # Mutate pre-allocated static buffer in place (no rebinding in graph).
        self._prm_buf[:n].copy_(self.proj(x))
        self._last_n = n
        return x

    def take_aux_outputs(self) -> dict[str, torch.Tensor]:
        return {"prm_score": self._prm_buf[: self._last_n]}


def _fake_kv_cache_manager(block_size: int = 16):
    group = SimpleNamespace(manager_cls=object, prefix_replay_tokens=0)
    return SimpleNamespace(
        enable_caching=True,
        enable_partial_hash_hits=False,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        group_block_sizes=[block_size],
        hash_block_size=block_size,
    )


def _fake_vllm_config(aux_cfg: AuxOutputConfig):
    return SimpleNamespace(
        aux_output_config=aux_cfg,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=8),
        max_concurrent_batches=2,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=2)),
        speculative_config=None,
    )


def _fake_request(
    req_id: str,
    *,
    prompt_len: int = 10,
    num_computed: int = 0,
    num_output: int = 0,
    status: RequestStatus = RequestStatus.RUNNING,
):
    return SimpleNamespace(
        request_id=req_id,
        sampling_params=SamplingParams(max_tokens=8),
        cache_salt=None,
        num_prompt_tokens=prompt_len,
        num_output_tokens=num_output,
        num_tokens=prompt_len + num_output,
        num_computed_tokens=num_computed,
        num_in_flight_tokens=0,
        num_stale_output_tokens=0,
        block_hashes=[],
        status=status,
        is_finished=lambda: status != RequestStatus.RUNNING,
        aux_objects=None,
    )


def _make_input_batch(
    req_ids: list[str],
    num_computed: list[int],
    num_scheduled: list[int],
):
    qsl = np.zeros(len(req_ids) + 1, dtype=np.int32)
    np.cumsum(num_scheduled, out=qsl[1:])
    total = int(qsl[-1])
    return SimpleNamespace(
        req_ids=req_ids,
        num_computed_tokens_np=np.asarray(num_computed, dtype=np.int32),
        query_start_loc_np=qsl,
        input_ids=torch.arange(total, dtype=torch.int32),
    )


def test_plugin_streaming_config_validation():
    default = AuxOutputConfig()
    assert not default.enabled
    assert default.capture_mode == "all"
    assert not default.stream_inline

    with pytest.raises(ValueError, match="stream_inline requires"):
        AuxOutputConfig(stream_inline=True)

    with pytest.raises(ValueError, match="require object_key_prefix"):
        AuxOutputConfig(enable_plugin_aux_outputs=True)

    inline_cfg = AuxOutputConfig(
        enable_plugin_aux_outputs=True,
        capture_mode="decode_only",
        stream_inline=True,
    )
    assert inline_cfg.enabled
    assert "plugin_outputs" in inline_cfg.aux_fields
    assert inline_cfg.object_key_prefix is None
    assert hash_config(inline_cfg) == hash_config(
        AuxOutputConfig(
            enable_plugin_aux_outputs=True,
            capture_mode="all",
            stream_inline=False,
            object_key_prefix="p",
        )
    )


def test_supports_aux_outputs_protocol_and_loud_refusal():
    plain_model = nn.Linear(4, 2)
    assert not supports_aux_outputs(plain_model)
    cfg = _fake_vllm_config(
        AuxOutputConfig(enable_plugin_aux_outputs=True, stream_inline=True)
    )
    with pytest.raises(ValueError, match="SupportsAuxOutputs"):
        AuxFieldCapturer(plain_model, cfg)

    prm_model = _StaticPRMProbeModel()
    assert supports_aux_outputs(prm_model)
    buf_ptr_before = prm_model._prm_buf.data_ptr()
    prm_model(torch.randn(5, 4))
    assert prm_model._prm_buf.data_ptr() == buf_ptr_before


def test_decode_only_skips_prefill_and_captures_mixed_batch():
    model = _StaticPRMProbeModel(max_tokens=32, width=2)
    aux_cfg = AuxOutputConfig(
        enable_plugin_aux_outputs=True,
        capture_mode="decode_only",
        stream_inline=True,
    )
    vllm_cfg = _fake_vllm_config(aux_cfg)
    sched = InlineAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(),
        num_objects=0,
        capture_mode="decode_only",
        stream_inline=True,
        enable_routed_experts=False,
    )
    worker = InlineAuxOutputWorkerConnector(vllm_config=vllm_cfg, model=model)
    worker._field_capturer = AuxFieldCapturer(model, vllm_cfg, is_output_rank=True)
    worker._inline_stream_active = True

    # Step 1: pure prefill (prompt_len=10, computed=0, scheduled=10) -> skipped!
    req_a = _fake_request("req-a", prompt_len=10, num_computed=0, num_output=0)
    meta1 = sched.build_connector_meta(
        SimpleNamespace(num_scheduled_tokens={"req-a": 10}), {"req-a": req_a}
    )
    assert meta1.prompt_lens == {"req-a": 10}
    worker.begin_step(meta1)
    model(torch.randn(10, 4))
    batch1 = _make_input_batch(["req-a"], [0], [10])
    pending1 = worker.prepare_output(batch1, FieldCaptureContext())
    assert pending1 is not None
    assert pending1.copy_slices == []
    assert pending1.field_tensors_gpu == {}
    pending1.enqueue_cpu_copy(np.array([1]), np.array([0]))
    out1 = worker.process_output(pending1)
    assert out1 == {}

    # Step 2: mixed batch (req-b prefill 6 toks + req-a decode 1 tok) -> only req-a!
    req_a_dec = _fake_request("req-a", prompt_len=10, num_computed=10, num_output=1)
    req_b_pre = _fake_request("req-b", prompt_len=6, num_computed=0, num_output=0)
    meta2 = sched.build_connector_meta(
        SimpleNamespace(num_scheduled_tokens={"req-b": 6, "req-a": 1}),
        {"req-b": req_b_pre, "req-a": req_a_dec},
    )
    worker.begin_step(meta2)
    x2 = torch.randn(7, 4)
    model(x2)
    expected_a = model._prm_buf[6:7].detach().numpy().copy()
    batch2 = _make_input_batch(["req-b", "req-a"], [0, 10], [6, 1])
    pending2 = worker.prepare_output(batch2, FieldCaptureContext())
    assert pending2 is not None
    assert pending2.copy_slices == [slice(6, 7)]
    pending2.enqueue_cpu_copy(np.array([1, 1]), np.array([0, 0]))
    out2 = worker.process_output(pending2)
    assert "req-b" not in out2
    assert "req-a" in out2
    req_a_aux = sched.take_aux_outputs(req_a_dec, out2)
    assert req_a_aux is not None
    assert np.array_equal(req_a_aux["prm_score"], expected_a)


def test_inline_streaming_prm_early_abort_zero_leak():
    model = _StaticPRMProbeModel(max_tokens=16, width=1)
    aux_cfg = AuxOutputConfig(
        enable_plugin_aux_outputs=True,
        capture_mode="decode_only",
        stream_inline=True,
    )
    vllm_cfg = _fake_vllm_config(aux_cfg)
    sched = InlineAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(),
        num_objects=0,
        capture_mode="decode_only",
        stream_inline=True,
        enable_routed_experts=False,
    )
    worker = InlineAuxOutputWorkerConnector(vllm_config=vllm_cfg, model=model)
    worker._field_capturer = AuxFieldCapturer(model, vllm_cfg, is_output_rank=True)
    worker._inline_stream_active = True

    round_leaks: list[int] = []
    for rnd in range(5):
        req_id = f"prm-req-{rnd}"
        processor = OutputProcessor(
            tokenizer=None,
            collect_stats=False,
            stream_interval=1,
        )
        sp = SamplingParams(max_tokens=8, output_kind=RequestOutputKind.DELTA)
        ec_req = EngineCoreRequest(
            request_id=req_id,
            prompt_token_ids=[1, 2, 3, 4],
            mm_features=None,
            sampling_params=sp,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            external_req_id=req_id,
        )
        processor.add_request(ec_req, prompt="p", parent_req=None)

        scores_by_step = [0.85, 0.12]
        received_scores: list[float] = []
        aborted = False
        for step_idx, score_val in enumerate(scores_by_step):
            req = _fake_request(
                req_id, prompt_len=4, num_computed=4 + step_idx, num_output=1 + step_idx
            )
            meta = sched.build_connector_meta(
                SimpleNamespace(num_scheduled_tokens={req_id: 1}), {req_id: req}
            )
            worker.begin_step(meta)
            model._prm_buf[:1].fill_(score_val)
            model._last_n = 1
            batch = _make_input_batch([req_id], [4 + step_idx], [1])
            pending = worker.prepare_output(batch, FieldCaptureContext())
            assert pending is not None
            pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
            worker_out = worker.process_output(pending)
            step_aux = sched.take_aux_outputs(req, worker_out)
            assert step_aux is not None

            eco = EngineCoreOutput(
                request_id=req_id,
                new_token_ids=[10 + step_idx],
                aux_outputs=step_aux,
            )
            proc_out = processor.process_outputs([eco])
            assert len(proc_out.request_outputs) == 1
            comp = proc_out.request_outputs[0].outputs[0]
            assert comp.aux_outputs is not None
            s = float(comp.aux_outputs["prm_score"][0, 0])
            received_scores.append(s)
            if s < 0.3:
                # Client triggers early abort on low PRM score.
                aborted = True
                processor.abort_requests([req_id], internal=False)
                req_done = _fake_request(
                    req_id,
                    prompt_len=4,
                    num_computed=4 + step_idx + 1,
                    num_output=1 + step_idx,
                    status=RequestStatus.FINISHED_ABORTED,
                )
                sched.request_finished(req_done)
                fin_meta = sched.build_connector_meta(
                    SimpleNamespace(num_scheduled_tokens={}), {}
                )
                worker.begin_step(fin_meta)
                break

        assert aborted
        assert received_scores == pytest.approx([0.85, 0.12], abs=1e-5)
        leaked = (
            len(worker._requests)
            + len(worker._decode_only_prompt_lens or {})
            + len(worker._pending_outputs)
            + len(processor.request_states)
        )
        assert leaked == 0
        round_leaks.append(leaked)

    assert round_leaks[-1] - round_leaks[1] == 0


def test_flag_off_bit_exact_and_zero_aux_outputs():
    cfg = AuxOutputConfig()
    assert not cfg.enabled

    torch.manual_seed(0)
    x = torch.randn(4, 4)
    model = _StaticPRMProbeModel(max_tokens=16, width=2)
    out_a = model(x)
    out_b = model(x)
    assert torch.equal(out_a, out_b)
    assert float((out_a - out_b).abs().max()) == 0.0

    eco = EngineCoreOutput(
        request_id="r0", new_token_ids=[42], finish_reason=FinishReason.STOP
    )
    assert eco.aux_outputs is None


def test_object_connector_decode_only_start():
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "prm-obj", capture_mode="decode_only"
    )
    req = _fake_request("r-obj", prompt_len=12, num_computed=0, num_output=0)
    meta = sched.build_connector_meta(
        SimpleNamespace(num_scheduled_tokens={"r-obj": 12}), {"r-obj": req}
    )
    assert meta.prompt_lens == {"r-obj": 12}
    assert sched._requests["r-obj"].prompt_start == 12


def test_incompatible_config_combinations_rejected():
    with pytest.raises(ValueError, match="enable_return_routed_experts"):
        AuxOutputConfig(
            enable_return_routed_experts=True,
            capture_mode="decode_only",
        )
    with pytest.raises(ValueError, match="object_key_prefix"):
        AuxOutputConfig(
            enable_plugin_aux_outputs=True,
            stream_inline=True,
            object_key_prefix="conflict-prefix",
        )


def test_chunked_prefill_stream_inline_buffers_and_concatenates():
    model = _StaticPRMProbeModel(max_tokens=32, width=2)
    aux_cfg = AuxOutputConfig(
        enable_plugin_aux_outputs=True,
        capture_mode="all",
        stream_inline=True,
    )
    vllm_cfg = _fake_vllm_config(aux_cfg)
    sched = InlineAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(),
        num_objects=0,
        capture_mode="all",
        stream_inline=True,
        enable_routed_experts=False,
    )
    worker = InlineAuxOutputWorkerConnector(vllm_config=vllm_cfg, model=model)
    worker._field_capturer = AuxFieldCapturer(model, vllm_cfg, is_output_rank=True)
    worker._inline_stream_active = True

    chunks_expected: list[np.ndarray] = []
    # 3 prefill chunks of 4 tokens each; only final chunk has emit=True.
    for idx in range(3):
        req = _fake_request(
            "r-chunk", prompt_len=12, num_computed=idx * 4, num_output=0
        )
        meta = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r-chunk": 4}), {"r-chunk": req}
        )
        worker.begin_step(meta)
        with torch.inference_mode():
            model(torch.randn(4, 4))
        chunks_expected.append(model._prm_buf[:4].detach().numpy().copy())
        batch = _make_input_batch(["r-chunk"], [idx * 4], [4])
        pending = worker.prepare_output(batch, FieldCaptureContext())
        assert pending is not None
        pending.enqueue_cpu_copy(np.array([0 if idx < 2 else 1]), np.array([0]))
        w_out = worker.process_output(pending)
        emitted = sched.take_aux_outputs(req, w_out, emit=(idx == 2))
        if idx < 2:
            assert emitted is None
        else:
            assert emitted is not None
            assert np.array_equal(
                emitted["prm_score"], np.concatenate(chunks_expected, axis=0)
            )
    assert sched._pending_aux_outputs == {}


def test_bfloat16_plugin_inline_restores_float32_values():
    class _BF16PRMModel(nn.Module, SupportsAuxOutputs):
        def __init__(self) -> None:
            super().__init__()
            buf = torch.tensor(
                [[0.25, -0.75], [1.5, 0.125]], dtype=torch.bfloat16
            )
            self.register_buffer("_buf", buf)

        def take_aux_outputs(self) -> dict[str, torch.Tensor]:
            return {"prm_bf16": self._buf}

    model = _BF16PRMModel()
    aux_cfg = AuxOutputConfig(
        enable_plugin_aux_outputs=True,
        capture_mode="all",
        stream_inline=True,
    )
    vllm_cfg = _fake_vllm_config(aux_cfg)
    sched = InlineAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(),
        num_objects=0,
        capture_mode="all",
        stream_inline=True,
        enable_routed_experts=False,
    )
    worker = InlineAuxOutputWorkerConnector(vllm_config=vllm_cfg, model=model)
    worker._field_capturer = AuxFieldCapturer(model, vllm_cfg, is_output_rank=True)
    worker._inline_stream_active = True

    req = _fake_request("r-bf16", prompt_len=2, num_computed=0, num_output=0)
    meta = sched.build_connector_meta(
        SimpleNamespace(num_scheduled_tokens={"r-bf16": 2}), {"r-bf16": req}
    )
    worker.begin_step(meta)
    batch = _make_input_batch(["r-bf16"], [0], [2])
    pending = worker.prepare_output(batch, FieldCaptureContext())
    assert pending is not None
    pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
    w_out = worker.process_output(pending)
    aux = sched.take_aux_outputs(req, w_out, emit=True)
    assert aux is not None
    assert aux["prm_bf16"].dtype == np.float32
    expected = model._buf.float().numpy()
    assert float(np.abs(aux["prm_bf16"] - expected).max()) == 0.0


def test_output_processor_unions_keys_across_aux_chunks():
    processor = OutputProcessor(tokenizer=None, collect_stats=False, stream_interval=2)
    sp = SamplingParams(max_tokens=4, output_kind=RequestOutputKind.FINAL_ONLY)
    ec_req = EngineCoreRequest(
        request_id="r-union",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id="r-union",
    )
    processor.add_request(ec_req, prompt="p", parent_req=None)
    processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="r-union",
                new_token_ids=[10],
                aux_outputs={"a": np.array([[1.0]], dtype=np.float32)},
            )
        ]
    )
    out = processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="r-union",
                new_token_ids=[11],
                finish_reason=FinishReason.STOP,
                aux_outputs={
                    "a": np.array([[2.0]], dtype=np.float32),
                    "b": np.array([[3.0]], dtype=np.float32),
                },
            )
        ]
    )
    comp = out.request_outputs[0].outputs[0]
    assert comp.aux_outputs is not None
    assert set(comp.aux_outputs.keys()) == {"a", "b"}
    exp_a = np.array([[1.0], [2.0]], dtype=np.float32)
    exp_b = np.array([[3.0]], dtype=np.float32)
    assert np.array_equal(comp.aux_outputs["a"], exp_a)
    assert np.array_equal(comp.aux_outputs["b"], exp_b)
