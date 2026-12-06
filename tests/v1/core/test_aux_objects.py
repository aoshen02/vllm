# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import regex as re
import torch
from safetensors.numpy import save

from tests.distributed.aux_output_connector.utils import fake_store, wait_for_writer
from tests.v1.core.test_async_scheduler import PipelinedEngine
from tests.v1.core.utils import EOS_TOKEN_ID, create_scheduler, mock_kv
from vllm.config import AuxOutputConfig
from vllm.distributed.aux_output_connector import worker as aux_worker
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    InlineAuxOutputSchedulerConnector,
    ObjectAuxOutputSchedulerConnector,
    create_aux_output_scheduler_connector,
    send_listed_abort_outputs,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    _load,
    aux_object_cache_salt,
    aux_salt_dir,
    aux_salt_prefix,
    client_cache_salt,
    read_aux_rows,
    read_aux_spans,
    verify_aux_rows,
)
from vllm.distributed.aux_output_connector.worker import (
    InlineAuxOutputWorkerConnector,
    ObjectAuxOutputWorkerConnector,
    PendingAuxOutput,
    _ObjectRun,
)
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.engine import (
    CheckpointState,
    EngineCoreRequest,
    FinishReason,
    PrefixHashConfig,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.worker_base import WorkerBase

pytestmark = pytest.mark.cpu_test

_BLOCK = 16
_PREFIX = "job"
_SALT = "g/1"


def _requests(
    request_ids,
    num_tokens,
    max_tokens,
    *,
    prompt=None,
    prompt_start=0,
    lookahead=0,
    token=0,
    cache_salt=_SALT,
    kv_transfer_params=None,
):
    init_none_hash(sha256)
    prompt = prompt or [token] * num_tokens
    out = []
    for request_id in request_ids:
        params = SamplingParams(
            max_tokens=max_tokens,
            ignore_eos=True,
            routed_experts_prompt_start=prompt_start,
            extra_args=(
                {"kv_transfer_params": dict(kv_transfer_params)}
                if kv_transfer_params is not None
                else None
            ),
        )
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        out.append(
            Request(
                request_id=request_id,
                prompt_token_ids=prompt,
                sampling_params=params,
                pooling_params=None,
                cache_salt=aux_object_cache_salt(_PREFIX, cache_salt),
                block_hasher=get_request_block_hasher(_BLOCK, sha256, lookahead),
            )
        )
    return out


def _worker(store):
    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._capturer = Mock()
    worker._writer = AuxObjectWriter(store, timeout_s=600.0)
    worker._runs = {}
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = 2
    return worker


def _input_batch(request_ids, starts, counts, input_ids=None):
    return SimpleNamespace(
        req_ids=request_ids,
        num_computed_tokens_np=np.array(starts),
        query_start_loc_np=np.cumsum([0, *counts]),
        input_ids=torch.full((sum(counts),), -1, dtype=torch.int32)
        if input_ids is None
        else torch.tensor(input_ids, dtype=torch.int32),
    )


def _async_output(
    model_runner_output: ModelRunnerOutput, pending: PendingAuxOutput
) -> ModelRunnerOutput:
    out = object.__new__(AsyncOutput)
    out.copy_event = Mock()
    out.take_kv_transfer_results = None
    rows = model_runner_output.sampled_token_ids
    width = max((len(r) for r in rows), default=0)
    out.sampled_token_ids = np.array(
        [r + [0] * (width - len(r)) for r in rows], dtype=np.int64
    ).reshape(len(rows), width)
    out.num_sampled_tokens_np = np.array([len(r) for r in rows], dtype=np.int32)
    out.model_runner_output = model_runner_output
    out.num_drafted_tokens_per_req_np = None
    out.num_verified_tokens_per_req_np = None
    out.sampling_mask_tensors = None
    out.num_nans = None
    out.logprobs_tensors = None
    out.prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
    out.prompt_token_id_logprobs_dict = (
        model_runner_output.prompt_token_id_logprobs_dict
    )
    out.pending_aux_output = pending
    out._has_fault = None
    return out.get_output()


def _model_output(
    scheduler_output: SchedulerOutput, sampled: dict[str, list[int]]
) -> ModelRunnerOutput:
    request_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=request_ids,
        sampled_token_ids=[sampled.get(r, []) for r in request_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


class _Engine:
    """Minimal harness pairing real Scheduler + ObjectAuxOutputSchedulerConnector
    + ObjectAuxOutputWorkerConnector + FakeMooncake store."""

    def __init__(
        self,
        scheduler: Scheduler | None = None,
        store: Any = None,
        *,
        object_block_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        if scheduler is None:
            scheduler = create_scheduler(enable_prefix_caching=True, **kwargs)
        self.scheduler = scheduler
        manager = scheduler.kv_cache_manager
        self.connector = ObjectAuxOutputSchedulerConnector(
            manager, _PREFIX, object_block_size=object_block_size
        )
        scheduler.aux_output_connector = self.connector
        self.client, self.store = store or fake_store()
        self.worker = _worker(self.store)
        self.version = 0
        self.num_hits = 0
        self.hits: dict[str, int] = {}
        self.requests: dict[str, Request] = {}
        self.finals: list[tuple[Request, Any, int, bool]] = []
        self.listings: dict[str, Any] = {}
        self._in_flight: dict[
            int, tuple[PendingAuxOutput | None, dict[str, Request]]
        ] = {}
        self._schedule = scheduler.schedule
        self._update = scheduler.update_from_output
        scheduler.schedule = self.schedule  # type: ignore[method-assign]
        scheduler.update_from_output = self.update_from_output  # type: ignore[method-assign]

    def schedule(self):
        out = self._schedule()
        meta = out.aux_output_connector_metadata
        self.worker.begin_step(meta)
        scheduled, ids, starts, counts, rows = {}, [], [], [], []
        for req_id, count in out.num_scheduled_tokens.items():
            req = self.scheduler.requests[req_id]
            self.requests[req_id] = req
            start = req.num_computed_tokens - count
            if meta is not None and req_id in (meta.object_runs or {}):
                self.hits[req_id] = start
                self.num_hits += start > 0
            step_rows = np.zeros((count, 3, 2), dtype=np.uint8)
            for offset, pos in enumerate(range(start, start + count)):
                step_rows[offset, 0] = [pos, self.version % 256]
            scheduled[req_id] = req
            ids.append(req_id)
            starts.append(start)
            counts.append(count)
            rows.append(step_rows)
        pending = None
        if ids:
            self.worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(
                np.concatenate(rows)
            )
            pending = self.worker.prepare_output(_input_batch(ids, starts, counts))
        self._in_flight[id(out)] = (pending, scheduled)
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        pending, scheduled = self._in_flight.pop(id(scheduler_output))
        if pending is not None:
            sampled = dict(
                zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids)
            )
            if pending.input_ids_gpu is not None:
                self._fill_input_ids(pending, scheduled, sampled)
            tokens = [sampled.get(r, []) for r in pending.request_ids]
            pending.enqueue_cpu_copy(
                np.array([len(t) for t in tokens]),
                np.zeros(len(tokens), dtype=np.int64),
            )
            model_runner_output = _async_output(model_runner_output, pending)
        outputs = self._update(scheduler_output, model_runner_output)
        for client_out in outputs.values():
            for output in client_out.outputs:
                req = (
                    scheduled.get(output.request_id) or self.requests[output.request_id]
                )
                if output.finish_reason in (FinishReason.STOP, FinishReason.LENGTH):
                    self.finals.append((req, output.aux_objects, req.num_tokens, False))
                    self.listings[req.request_id] = output.aux_objects
        return outputs

    @staticmethod
    def _fill_input_ids(pending, scheduled, sampled):
        # The device fills in the tokens the step's inputs take from earlier
        # steps; those it keeps are known once it samples.
        loc = pending.query_start_loc
        for index, request_id in enumerate(pending.request_ids):
            start = int(pending.token_starts[index])
            req = scheduled[request_id]
            tokens = [*req.all_token_ids, *sampled.get(request_id, [])]
            for row in range(loc[index], loc[index + 1]):
                position = start + row - loc[index]
                known = position < len(tokens)
                pending.input_ids_gpu[row] = tokens[position] if known else -2

    def step(self, scheduler_output, sampled=None):
        outputs = self.update_from_output(
            scheduler_output, _model_output(scheduler_output, sampled or {})
        )
        return {o.request_id: o for co in outputs.values() for o in co.outputs}

    def complete(self, scheduler_output):
        reqs = self.scheduler.requests
        return {
            r: [0]
            for r in scheduler_output.num_scheduled_tokens
            if r in reqs and reqs[r].num_computed_tokens >= reqs[r].num_tokens
        }

    def run(self):
        for _ in range(1000):
            if not self.scheduler.has_requests():
                return
            out = self.schedule()
            self.step(out, self.complete(out))
        raise AssertionError("the engine did not converge")

    def pause(self):
        self.worker.begin_step(self.connector.flush_metadata())
        wait_for_writer(self.worker._writer, 0.005)

    def rows(self, key):
        return read_aux_rows(self.store, [key], "routed_experts", timeout_s=0)

    def close(self):
        assert not self._in_flight
        self.run()
        self.pause()
        self.worker.close()
        _check(self)


def _check(engine: _Engine):
    for key, data in engine.client.objects.items():
        if not key.endswith(".dropped"):
            fields, metadata = _load(key, data)
            assert "crc32" in metadata, key
            assert len(fields["token_ids"]) == len(fields["routed_experts"]), key
    for req, objects, num_tokens, aborted in engine.finals:
        salt_dir = aux_salt_dir(client_cache_salt(req.cache_salt))
        if aborted and objects is None:
            continue
        assert objects is not None
        assert req.sampling_params is not None
        start = req.sampling_params.routed_experts_prompt_start
        size = engine.connector._object_size
        first, end = start - start % size, num_tokens - 1
        assert len({k for k, _, _ in objects}) == len(objects)
        tail_re = re.compile(rf"{_PREFIX}/{re.escape(salt_dir)}/tail-[0-9a-f]{{32}}")
        cursor = first
        for key, s, e in objects:
            assert s == cursor and s < e
            rows = engine.rows(key)
            assert rows[: e - s, 0, 0].tolist() == list(range(s, e))
            if not tail_re.fullmatch(key):
                size = engine.connector._object_size
                bh = req.block_hashes[(s + size) // _BLOCK - 1]
                assert key == f"{_PREFIX}/{salt_dir}/{bh.hex()}" and s % size == 0
            cursor = e
        # Every listed row is bound to the token it was computed for.
        _, row_tokens, row_positions = read_aux_spans(
            engine.store, objects, timeout_s=0
        )
        assert row_positions.tolist() == list(range(first, cursor))
        tokens = np.array(req.all_token_ids)
        verify_aux_rows(tokens[row_positions], row_positions, row_tokens, row_positions)
        if aborted:
            assert cursor <= end
        else:
            assert cursor == (end if start < end else first)


def _spans(objects):
    return [(s, e) for _, s, e in objects]


def _keys(engine, req_id):
    return [k for k, _, _ in engine.listings[req_id]]


def _block_keys(req: Request, n: int | None = None) -> list[str]:
    return [f"{aux_salt_prefix(_PREFIX, _SALT)}{h.hex()}" for h in req.block_hashes[:n]]


def _versions(engine: _Engine, objects) -> list[int]:
    return [
        int(v) for k, s, e in objects for v in engine.rows(k)[: e - s, 0, 1].tolist()
    ]


def _add(engine: _Engine, req_id: str, n: int, max_tokens: int, **kw: Any) -> Request:
    (req,) = _requests([req_id], n, max_tokens, **kw)
    engine.scheduler.add_request(req)
    return req


def _turn(engine, req_id, n, max_tokens=1, *, version=None, **kw):
    if version is not None:
        engine.version = version
    _add(engine, req_id, n, max_tokens, **kw)
    engine.run()


def _abort(engine: _Engine, req_id: str):
    core = object.__new__(EngineCoreProc)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True)
    )
    core.scheduler = engine.scheduler
    core.output_queue = queue.Queue()
    (req,) = engine.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
    core._send_abort_outputs([req])
    ((_, outputs),) = core.output_queue.queue
    (output,) = outputs.outputs
    engine.finals.append((req, output.aux_objects, req.num_tokens, True))
    engine.listings[req.request_id] = output.aux_objects
    return output


def _engine_core(engine: _Engine):
    worker = object.__new__(WorkerBase)
    worker.model_runner = SimpleNamespace(aux_output_connector=engine.worker)
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True)
    )
    core.scheduler = engine.scheduler
    core.model_executor = Mock()
    core.mm_receiver_cache = None
    core._kv_cache_reclaimable = False
    core._checkpoint_state = CheckpointState.RUNNING
    core.deferred_step = None
    core.collective_rpc = lambda method, args=(): [getattr(worker, method)(*args)]  # type: ignore[method-assign, misc]
    return core


@pytest.mark.parametrize(
    "async_scheduling,queue_size,lookahead",
    [(False, 1, 0), (True, 2, 0), (True, 2, 1)],
    ids=["sync", "async", "async-lookahead"],
)
def test_listings_resolve_under_preemption_and_weight_updates(
    async_scheduling, queue_size, lookahead
):
    engine = _Engine(
        async_scheduling=async_scheduling, num_blocks=20, max_num_batched_tokens=64
    )
    scheduler = engine.scheduler
    pending = [
        *_requests([f"0-{i}" for i in range(5)], 70, 27, lookahead=lookahead),
        *_requests([f"1-{i}" for i in range(3)], 102, 27, lookahead=lookahead),
    ]
    req_ids = {r.request_id for r in pending}
    preempted: list[str] = []
    orig_preempt = scheduler._preempt_request

    def preempt(req, ts, **kw):
        preempted.append(req.request_id)
        return orig_preempt(req, ts, **kw)

    scheduler._preempt_request = preempt  # type: ignore[method-assign]

    def before_step(step, _):
        engine.version = step // 4
        if "0-3" in engine.requests and "0-3" in scheduler.requests:
            scheduler.finish_requests("0-3", RequestStatus.FINISHED_ABORTED)
        if step % 2 == 0 and pending:
            scheduler.add_request(pending.pop(0))

    scheduler.add_request(pending.pop(0))
    PipelinedEngine(scheduler, queue_size=queue_size).run(before_step=before_step)
    engine.close()
    assert {r.request_id for r, *_ in engine.finals} == req_ids - {"0-3"}
    assert preempted and engine.num_hits


def test_siblings_admitted_in_one_step_share_the_prompt():
    engine = _Engine()
    for req in _requests(["first", "second"], 40, 1):
        engine.scheduler.add_request(req)
    out = engine.schedule()
    assert out.num_scheduled_tokens == {"first": 40, "second": 8}
    engine.step(out, {"first": [1], "second": [2]})
    engine.close()
    first, second = _keys(engine, "first"), _keys(engine, "second")
    assert len(first) == len(second) == 3
    assert first[:2] == second[:2] and first[2] != second[2]


@pytest.mark.parametrize(
    "first_salt,second_salt,expected",
    [(_SALT, _SALT, 8), (_SALT, "g", 40), (_SALT, None, 40), (None, None, 8)],
    ids=["same-salt", "salt-prefix", "no-salt", "both-without-salt"],
)
def test_only_requests_of_a_cache_salt_hit_its_blocks(
    first_salt, second_salt, expected
):
    engine = _Engine()
    _turn(engine, "first", 40, cache_salt=first_salt)
    _add(engine, "second", 40, 1, cache_salt=second_salt)
    out = engine.schedule()
    assert out.num_scheduled_tokens == {"second": expected}
    engine.step(out, {"second": [0]})
    engine.close()
    first, second = _keys(engine, "first"), _keys(engine, "second")
    dirs = {aux_salt_dir(first_salt), aux_salt_dir(second_salt)}
    assert {k.split("/")[1] for k in first + second} == dirs
    assert (first[:2] == second[:2]) == (first_salt == second_salt)


@pytest.mark.parametrize(
    "prompt,max_tokens,prompt_start,hit,expected",
    [
        ([0] * 72, 1, 0, 32, [(0, 16), (16, 32), (32, 48), (48, 64), (64, 72)]),
        ([0] * 72, 1, 40, 32, [(32, 48), (48, 64), (64, 72)]),
        ([0] * 72, 1, 72, 32, []),
        ([0] * 72, 9, 72, 32, [(64, 80)]),
    ],
    ids=["hit-blocks", "mid-block", "prompt-length", "prompt-length-then-decode"],
)
def test_listing_covers_the_positions_from_the_prompt_start(
    prompt, max_tokens, prompt_start, hit, expected
):
    engine = _Engine()
    _turn(engine, "first", 40, version=1)
    _turn(
        engine,
        "second",
        len(prompt),
        max_tokens,
        version=2,
        prompt=prompt,
        prompt_start=prompt_start,
    )
    engine.close()
    assert engine.hits["second"] == hit
    assert _spans(engine.listings["second"]) == expected


@pytest.mark.parametrize(
    "num_tokens,block_written",
    [(40, False), (47, True)],
    ids=["tail-settled", "block-in-flight"],
)
def test_aborted_request_lists_its_settled_positions(num_tokens, block_written):
    engine = _Engine(async_scheduling=True)
    req = _add(engine, "r", num_tokens, 8)
    prefill, decode = engine.schedule(), engine.schedule()
    engine.step(prefill, {"r": [0]})
    in_flight = engine.schedule()
    output = _abort(engine, "r")
    engine.step(decode, {"r": [0]})
    engine.step(in_flight, {"r": [0]})
    engine.pause()
    assert _spans(output.aux_objects)[-1][1] == num_tokens
    written = len(req.block_hashes) > 2 and _block_keys(req)[2] in engine.client.objects
    assert written == block_written
    _turn(engine, "next", 64, prompt_start=num_tokens)
    engine.close()


def test_prefix_cache_reset_and_pause_flush_writes():
    # Reset recomputes partial block under new version while keeping full blocks.
    engine = _Engine()
    engine.version = 1
    _add(engine, "r", 40, 6)
    for _ in range(2):
        engine.step(engine.schedule(), {"r": [0]})
    assert engine.scheduler.reset_prefix_cache(reset_running_requests=True)
    engine.version = 2
    engine.close()
    assert _spans(engine.listings["r"]) == [(0, 16), (16, 32), (32, 45)]
    assert _versions(engine, engine.listings["r"]) == [1] * 32 + [2] * 13

    # pause_scheduler flushes pending writes asynchronously without blocking.
    engine = _Engine(async_scheduling=True)
    req = _add(engine, "r", 46, 2)
    while not req.is_finished():
        engine.step(engine.schedule(), {"r": [0]})
    release = threading.Event()
    orig_put = engine.client.put_batch
    engine.client.put_batch = lambda *a: release.wait(10) and orig_put(*a)
    t0 = time.monotonic()
    _engine_core(engine).pause_scheduler(mode="keep", clear_cache=False)
    assert time.monotonic() - t0 < 1.0
    release.set()
    wait_for_writer(engine.worker._writer, 0.005)
    assert set(_keys(engine, "r")) <= set(engine.client.objects)
    engine.worker.close()


def test_dropped_object_recomputes_through_worker_and_scheduler_output():
    engine = _Engine(max_num_batched_tokens=16)
    (probe,) = _requests(["probe"], 40, 1)
    key0, key1 = _block_keys(probe, 2)
    drop_once = [True]
    dropped, in_rewrite, release = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    orig_put = engine.client.put_batch

    def scripted_put(keys, values, config):
        if keys == [key1]:
            if drop_once[0]:
                drop_once[0] = False
                return -900
            in_rewrite.set()
            release.wait(10)
            return orig_put(keys, values, config)
        rc = orig_put(keys, values, config)
        if keys == [f"{key1}.dropped"]:
            dropped.set()
        return rc

    engine.client.put_batch = scripted_put
    _add(engine, "first", 40, 1)
    engine.step(engine.schedule(), {})
    engine.step(engine.schedule(), {})
    last_step = engine.schedule()
    assert dropped.wait(5)
    engine.step(last_step, {"first": [0]})
    engine.run()
    wait_for_writer(engine.worker._writer, 0.005)
    assert key0 in engine.client.objects and f"{key1}.dropped" in engine.client.objects

    _add(engine, "second", 40, 1)
    s_recompute = engine.schedule()
    assert engine.hits["second"] == 16 and s_recompute.num_scheduled_tokens == {
        "second": 16
    }
    engine.step(s_recompute, {})
    s_tail = engine.schedule()
    assert in_rewrite.wait(5) and f"{key1}.dropped" not in engine.client.objects
    timer = threading.Timer(0.15, release.set)
    timer.start()
    engine.step(s_tail, {"second": [0]})
    engine.run()
    assert (
        len(read_aux_rows(engine.store, _keys(engine, "second"), "routed_experts", 5.0))
        == 40
    )
    timer.cancel()
    engine.close()
    assert (
        key1 in engine.client.objects and f"{key1}.dropped" not in engine.client.objects
    )


@pytest.mark.parametrize("rows_first", [False, True], ids=["on-output", "on-step"])
def test_object_run_and_worker_step_batching(rows_first):
    # _ObjectRun writes rows in position order and keeps taken objects immutable.
    rows = np.arange(48 * 6, dtype=np.uint8).reshape(48, 3, 2)
    ids = np.arange(1000, 1048, dtype=np.int32)
    run = _ObjectRun(_BLOCK)
    run.add(0, {"routed_experts": rows[:40], "token_ids": ids[:40]})
    for pos in range(40, 47):
        run.add(
            pos,
            {"routed_experts": rows[pos : pos + 1], "token_ids": ids[pos : pos + 1]},
        )
    run.writes = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47)]
    objs = run.take_ready()
    run.add(47, {"routed_experts": rows[47:], "token_ids": ids[47:]})
    run.writes = [("b2", 32, 48)]
    objs += run.take_ready()
    spans = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47), ("b2", 32, 48)]
    assert [(k, save(f), m) for k, f, m in objs] == [
        (
            k,
            save({"routed_experts": rows[s:e], "token_ids": ids[s:e]}),
            {"start": str(s)},
        )
        for k, s, e in spans
    ]
    saved_b2 = {name: a.copy() for name, a in objs[-1][1].items()}
    run.add(
        16,
        {
            "routed_experts": np.full((24, 3, 2), 255, dtype=np.uint8),
            "token_ids": np.full(24, 7, np.int32),
        },
    )
    for name, array in saved_b2.items():
        np.testing.assert_array_equal(objs[-1][1][name], array)

    # Worker batches all ready objects of a step into one writer.put call.
    client, store = fake_store()
    worker = _worker(store)
    puts: list[list[str]] = []
    orig_put = worker._writer.put

    def _record_put(o):
        puts.append([k for k, _, _ in o])
        return orig_put(o)

    worker._writer.put = _record_put
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0, {}, {}, (), object_runs=["r", "s"], object_block_size=_BLOCK
        )
    )
    worker._capturer.snapshot_routing_data.return_value = torch.zeros(
        (32, 3, 2), dtype=torch.uint8
    )
    pending = worker.prepare_output(_input_batch(["r", "s"], [0, 0], [16, 16]))
    meta = AuxOutputConnectorMetadata(
        0,
        {},
        {},
        (),
        object_writes={"r": [("job/g/1/a", 0, 16)], "s": [("job/g/2/b", 0, 16)]},
    )
    pending.enqueue_cpu_copy(np.array([1, 1]), np.array([0, 0]))
    if rows_first:
        pending.process_output()
        worker.begin_step(meta)
    else:
        worker.begin_step(meta)
        pending.process_output()
    worker.close()
    assert puts == [["job/g/1/a", "job/g/2/b"]]
    assert sorted(client.objects) == ["job/g/1/a", "job/g/2/b"]


def test_a_step_without_requests_writes_nothing():
    client, store = fake_store()
    worker = _worker(store)
    worker.begin_step(AuxOutputConnectorMetadata(0, {}, {}, ()))
    worker._capturer.snapshot_routing_data.return_value = torch.zeros(
        (0, 3, 2), dtype=torch.uint8
    )
    pending = worker.prepare_output(_input_batch([], [], []))
    pending.enqueue_cpu_copy(np.empty(0, np.int64), np.empty(0, np.int64))
    assert pending.process_output() == {}
    worker.close()
    assert not client.objects


def test_objects_bind_the_input_ids_of_their_step():
    # The next step refills the input buffer before this step's output is
    # consumed: the objects keep the token ids the step took.
    client, store = fake_store()
    worker = _worker(store)
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0, {}, {}, (), object_runs=["r", "s"], object_block_size=_BLOCK
        )
    )
    worker._capturer.snapshot_routing_data.return_value = torch.zeros(
        (32, 3, 2), dtype=torch.uint8
    )
    ids = list(range(1000, 1032))
    batch = _input_batch(["r", "s"], [0, 0], [16, 16], ids)
    pending = worker.prepare_output(batch)
    batch.input_ids.fill_(-1)
    pending.enqueue_cpu_copy(np.array([1, 1]), np.array([0, 0]))
    pending.process_output()
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_writes={"r": [("job/g/1/a", 0, 16)], "s": [("job/g/2/b", 0, 16)]},
        )
    )
    worker.close()
    for key, expected in [("job/g/1/a", ids[:16]), ("job/g/2/b", ids[16:])]:
        fields, metadata = _load(key, client.objects[key])
        assert fields["token_ids"].tolist() == expected
        assert metadata["start"] == "0"


@pytest.mark.parametrize(
    "key_prefix,types,bs,fa_id,partial,replay,caching,expected",
    [
        (
            "job",
            (SlidingWindowManager, FullAttentionManager),
            (16, 32),
            1,
            False,
            0,
            True,
            (1, 32),
        ),
        ("job", (FullAttentionManager,), (32,), None, True, 0, True, (0, 16)),
        (None, (FullAttentionManager,), (32,), None, False, 64, False, (0, 32)),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            None,
            False,
            64,
            True,
            "--no-swa-bounded-replay",
        ),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            None,
            False,
            0,
            False,
            "needs prefix caching",
        ),
    ],
    ids=["swa-alongside", "partial-hash", "no-prefix", "prefix-replay", "no-caching"],
)
def test_scheduler_connector_config_validation(
    key_prefix, types, bs, fa_id, partial, replay, caching, expected
):
    managers = [object.__new__(t) for t in types]
    for m, size in zip(managers, bs, strict=True):
        m.block_size = size
    kv = SimpleNamespace(
        enable_caching=caching,
        coordinator=SimpleNamespace(
            single_type_managers=managers,
            full_attention_group_id=fa_id,
            enable_partial_hash_hits=partial,
        ),
        block_pool=SimpleNamespace(hash_block_size=_BLOCK, num_hash_lookahead_tokens=0),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(prefix_replay_tokens=replay) for _ in managers
            ]
        ),
    )
    if key_prefix is None:
        inline_conn = InlineAuxOutputSchedulerConnector(kv, 4)
        assert (inline_conn._group_id, inline_conn._block_size) == expected
    elif isinstance(expected, tuple):
        obj_conn = ObjectAuxOutputSchedulerConnector(kv, key_prefix)
        assert (obj_conn._group_id, obj_conn._object_size) == expected
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            ObjectAuxOutputSchedulerConnector(kv, key_prefix)


def test_inline_instance_runs_no_object_code():
    # Without a key prefix every request returns inline rows, even one that
    # carries a cache salt: no run, write or object size, nothing to flush.
    scheduler = create_scheduler(enable_prefix_caching=True)
    conn = create_aux_output_scheduler_connector(
        scheduler.vllm_config, scheduler.kv_cache_manager
    )
    assert isinstance(conn, InlineAuxOutputSchedulerConnector)
    scheduler.aux_output_connector = conn
    scheduler.add_request(_requests(["r"], 40, 2)[0])
    meta = scheduler.schedule().aux_output_connector_metadata
    assert meta is not None and meta.requests == {"r": 0}
    assert (meta.object_runs, meta.object_writes, meta.object_block_size) == (
        None,
        None,
        0,
    )
    assert conn.flush_metadata() is None


@pytest.mark.parametrize(
    "key_prefix,expected",
    [(None, InlineAuxOutputWorkerConnector), ("job", ObjectAuxOutputWorkerConnector)],
    ids=["inline", "objects"],
)
def test_worker_connector_follows_the_key_prefix(monkeypatch, key_prefix, expected):
    monkeypatch.setattr(aux_worker, "RoutedExpertsCapturer", Mock())
    monkeypatch.setattr(aux_worker, "bind_routed_experts_capturer", Mock())
    monkeypatch.setattr(
        aux_worker, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix=key_prefix
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        max_concurrent_batches=2,
    )
    assert type(aux_worker.get_aux_output_connector(Mock(), config)) is expected


@pytest.mark.parametrize(
    "tp_first,pp_last,owns",
    [(True, True, True), (False, True, False), (True, False, False)],
    ids=["output-rank", "other-tp-rank", "earlier-pp-stage"],
)
def test_object_worker_writes_only_on_the_output_rank(
    monkeypatch, tp_first, pp_last, owns
):
    writer = Mock()
    monkeypatch.setattr(aux_worker, "AuxObjectWriter", writer)
    monkeypatch.setattr(aux_worker, "create_aux_object_store", Mock())
    monkeypatch.setattr(
        aux_worker, "get_tp_group", lambda: SimpleNamespace(is_first_rank=tp_first)
    )
    monkeypatch.setattr(
        aux_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=pp_last)
    )
    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix="job"
        )
    )
    worker._writer = None
    worker.initialize_output_storage(Mock())
    assert worker._owns_output() is owns
    assert writer.call_count == owns


@pytest.mark.parametrize(
    "key_prefix,enabled,cache_salt,stop,resumable,error",
    [
        ("job", True, "user", [], False, None),
        ("job", True, None, [], False, None),
        (None, True, "user", [], False, None),
        ("job", False, "user", [], False, None),
        ("job", True, "user", ["END"], False, "stop strings"),
        ("job", True, None, [], True, "streaming input"),
    ],
    ids=[
        "objects",
        "objects-without-cache-salt",
        "inline",
        "aux-disabled",
        "stop-strings",
        "streaming-input",
    ],
)
def test_engine_core_checks_and_salts_object_requests(
    key_prefix, enabled, cache_salt, stop, resumable, error
):
    # The engine core folds the salt of every request on an objects engine,
    # including one whose frontend hashed the prompt with the client's salt.
    init_none_hash(sha256)
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=enabled, object_key_prefix=key_prefix
        ),
        lora_config=None,
        watermark_config=None,
    )
    core.mm_receiver_cache = None
    core.request_block_hasher = get_request_block_hasher(_BLOCK, sha256)
    core.prefix_hash_config = PrefixHashConfig("sha256", _BLOCK, b"")
    params = SamplingParams(max_tokens=1)
    params.stop = stop
    frontend_hashes = [b"frontend"] * 2
    request = EngineCoreRequest(
        request_id="r",
        prompt_token_ids=[0] * 40,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=cache_salt,
        data_parallel_rank=None,
        resumable=resumable,
        block_hashes=frontend_hashes,
    )
    if error is not None:
        with pytest.raises(VLLMValidationError, match=error) as exc_info:
            core.preprocess_add_request(request)
        assert "object_key_prefix" in str(exc_info.value)
        return
    req, _ = core.preprocess_add_request(request)
    if key_prefix is None or not enabled:
        assert req.cache_salt == cache_salt and req.block_hashes == frontend_hashes
        return
    (expected,) = _requests(["r"], 40, 1, cache_salt=cache_salt)
    assert req.cache_salt == expected.cache_salt
    assert client_cache_salt(req.cache_salt) == cache_salt
    assert req.block_hashes == expected.block_hashes


@pytest.mark.parametrize("key_prefix", [None, "job"], ids=["inline", "objects"])
def test_frontend_rejects_parallel_sampling_on_objects_engine(key_prefix):
    # The engine core receives each of the n samples as its own request.
    processor = Mock(spec=InputProcessor)
    processor.tokenizer = None
    processor.generation_config_fields = {}
    processor.renderer = Mock()
    processor.renderer.get_eos_token_id.return_value = None
    processor.vllm_config = Mock()
    processor.vllm_config.aux_output_config = AuxOutputConfig(
        enable_return_routed_experts=True, object_key_prefix=key_prefix
    )
    prompt = {"type": "token", "prompt_token_ids": [1, 2, 3], "cache_salt": "user"}
    args = (processor, "r", prompt, SamplingParams(n=2), ("generate",))
    if key_prefix is None:
        assert InputProcessor.process_inputs(*args).cache_salt == "user"
        return
    with pytest.raises(VLLMValidationError, match="object_key_prefix .* n > 1"):
        InputProcessor.process_inputs(*args)


def test_abort_outputs_carry_listings_per_client():
    def request(request_id, client_index, listing):
        return SimpleNamespace(
            request_id=request_id, client_index=client_index, aux_objects=listing
        )

    listed = [
        request("a", 0, [("job/@none/k0", 0, 4)]),
        request("b", 1, [("job/@none/k1", 0, 2)]),
        request("c", 0, [("job/@none/k2", 4, 8)]),
    ]
    unlisted = [request("d", 0, None), request("e", 2, None)]
    output_queue: queue.Queue = queue.Queue()
    requests = [listed[0], unlisted[0], listed[1], unlisted[1], listed[2]]

    assert send_listed_abort_outputs(requests, output_queue) == unlisted

    sent = dict(output_queue.queue)
    assert {client: eco.finished_requests for client, eco in sent.items()} == {
        0: {"a", "c"},
        1: {"b"},
    }
    assert [
        (output.request_id, output.finish_reason, output.aux_objects)
        for eco in sent.values()
        for output in eco.outputs
    ] == [
        (request.request_id, FinishReason.ABORT, request.aux_objects)
        for request in (listed[0], listed[2], listed[1])
    ]


_TAIL_KEY = f"{aux_salt_prefix(_PREFIX, _SALT)}tail-{'0' * 32}"
_TAIL = [_TAIL_KEY, 32, 40]


@pytest.mark.parametrize(
    "num_tokens,num_local,num_external,tail,expected",
    [
        (40, 0, 40, None, 0),
        (40, 0, 40, _TAIL, 40),
        (48, 0, 48, None, 48),
        (40, 0, 39, _TAIL, 39),
        (49, 0, 48, None, 48),
        (40, 16, 24, _TAIL, 24),
        (40, 0, 40, [_TAIL_KEY, 16, 40], 0),
        (40, 0, 40, [_TAIL_KEY, 32, 38], 0),
        (50, 0, 48, [_TAIL_KEY, 32, 48], 0),
        (64, 0, 64, [_TAIL_KEY, 32, 64], 0),
        (64, 0, 48, [_TAIL_KEY, 48, 64], 48),
        (40, 0, 40, [f"{aux_salt_prefix(_PREFIX, 'g')}tail-{'0' * 32}", 32, 40], 0),
        (40, 0, 40, [_TAIL_KEY.replace("tail-" + "0" * 32, "0" * 64), 32, 40], 0),
        (40, 0, 40, [f"{_TAIL_KEY}.dropped", 32, 40], 0),
        (40, 0, 40, [_TAIL_KEY], 0),
        (40, 0, 40, True, 0),
        (40, 0, 40, [_TAIL_KEY, 32, "40"], 0),
    ],
    ids=[
        "inside-a-span-without-a-tail",
        "inside-a-span",
        "on-a-span-boundary",
        "backoff-inside-a-span",
        "backoff-on-a-span-boundary",
        "after-a-local-hit",
        "tail-in-another-span",
        "tail-short-of-the-hit",
        "tail-below-a-boundary-hit",
        "tail-below-the-last-span",
        "tail-after-the-hit",
        "tail-of-another-salt",
        "block-object",
        "drop-marker",
        "no-bounds",
        "not-a-listing-entry",
        "bound-not-an-int",
    ],
)
def test_remote_prefill_hit_inside_a_span_needs_the_prefillers_tail(
    num_tokens, num_local, num_external, tail, expected
):
    engine = _Engine()
    params: dict[str, Any] = {"do_remote_prefill": True}
    if tail is not None:
        params["aux_tail"] = tail
    (req,) = _requests(["r"], num_tokens, 1, kv_transfer_params=params)
    assert engine.connector.cap_external_hit(req, num_local, num_external) == expected
    engine.worker.close()


def _connector_scheduler(**kwargs: Any) -> Scheduler:
    scheduler = create_scheduler(
        enable_prefix_caching=True, use_kv_connector=mock_kv(0, False), **kwargs
    )
    connector = scheduler.connector
    assert connector is not None

    def finished(req, block_ids):
        # Like the P/D connectors: transfer params for a remote decoder.
        if not (req.kv_transfer_params or {}).get("do_remote_decode"):
            return False, None
        return False, {"remote_engine_id": "p"}

    connector.request_finished = finished  # type: ignore[method-assign]
    connector.request_finished_all_groups = finished  # type: ignore[method-assign]
    return scheduler


@pytest.mark.parametrize(
    "num_tokens,kv_transfer_params,tail",
    [
        (40, {"do_remote_decode": True}, (32, 40)),
        (48, {"do_remote_decode": True}, None),
        (40, None, None),
    ],
    ids=["inside-a-span", "on-a-span-boundary", "no-remote-decoder"],
)
def test_prefill_for_a_remote_decoder_returns_its_tail(
    num_tokens, kv_transfer_params, tail
):
    engine = _Engine(_connector_scheduler())
    _add(engine, "r", num_tokens, 1, kv_transfer_params=kv_transfer_params)
    outputs = {}
    while engine.scheduler.has_requests():
        out = engine.schedule()
        outputs.update(engine.step(out, engine.complete(out)))
    params = outputs["r"].kv_transfer_params
    if tail is None:
        assert not params or "aux_tail" not in params
    else:
        assert params["aux_tail"] == list(engine.listings["r"][-1])
        assert tuple(params["aux_tail"][1:]) == tail
    engine.close()


def _remote_decoder(decoder: _Engine, backoff: int) -> None:
    """Load a remote prefill asynchronously: the prompt up to `backoff`
    positions before its end."""
    connector = decoder.scheduler.connector
    assert connector is not None
    recving: set[str] = set()

    def matched(req, num_computed_tokens):
        if not (req.kv_transfer_params or {}).get("do_remote_prefill"):
            return 0, False
        num_remote = req.num_prompt_tokens - backoff - num_computed_tokens
        return max(num_remote, 0), num_remote > 0

    def allocated(req, blocks, num_external_tokens):
        if num_external_tokens:
            recving.add(req.request_id)

    update = decoder.update_from_output

    def update_from_output(scheduler_output, model_runner_output):
        if recving:
            model_runner_output.kv_connector_output = KVConnectorOutput(
                finished_recving=set(recving)
            )
            recving.clear()
        return update(scheduler_output, model_runner_output)

    connector.get_num_new_matched_tokens = matched  # type: ignore[method-assign]
    connector.update_state_after_alloc = allocated  # type: ignore[method-assign]
    decoder.update_from_output = update_from_output  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "num_tokens,backoff",
    [(40, 0), (48, 0), (49, 0), (40, 1)],
    ids=[
        "inside-a-span",
        "on-a-span-boundary",
        "one-past-a-span-boundary",
        "connector-backoff",
    ],
)
@pytest.mark.parametrize("cache_salt", ["g/1", "g/1/s0"], ids=["group", "trajectory"])
def test_remote_decoder_lists_the_prefillers_tail_and_its_own_rows(
    num_tokens, backoff, cache_salt
):
    prefiller = _Engine(_connector_scheduler())
    decoder = _Engine(_connector_scheduler(), store=(prefiller.client, prefiller.store))
    _remote_decoder(decoder, backoff)
    prefiller.version, decoder.version = 1, 2
    tokens, held = list(range(num_tokens)), 0
    for turn, (extra, max_tokens) in enumerate([(0, 26), (14, 5)]):
        req_id = f"t{turn}"
        tokens += list(range(100, 100 + extra))
        num_prompt = len(tokens)
        prefill = _add(
            prefiller,
            req_id,
            0,
            1,
            prompt=tokens[: num_prompt - backoff],
            prompt_start=held,
            cache_salt=cache_salt,
            kv_transfer_params={"do_remote_decode": True},
        )
        outputs = {}
        while prefiller.scheduler.has_requests():
            out = prefiller.schedule()
            outputs.update(prefiller.step(out, prefiller.complete(out)))
        prefiller.pause()
        assert prefill.is_finished()
        params = outputs[req_id].kv_transfer_params or {}
        decode = _add(
            decoder,
            req_id,
            0,
            max_tokens,
            prompt=list(tokens),
            prompt_start=held,
            cache_salt=cache_salt,
            kv_transfer_params={**params, "do_remote_prefill": True},
        )
        decoder.run()
        decoder.pause()
        assert decoder.hits[req_id] == num_prompt - 1
        # The decoder's own rows start where it computes, or at the span
        # boundary after a whole-prompt hit that ends on one.
        own = num_prompt - 1 if backoff or num_prompt % _BLOCK else num_prompt
        listing = decoder.listings[req_id]
        first = listing[0][1]
        versions = _versions(decoder, listing)
        for position in range(held, num_prompt + max_tokens - 1):
            expected = 2 if position >= own else 1
            assert versions[position - first] == expected, position
        seam = (num_prompt - backoff) // _BLOCK
        assert decoder.connector._dropped == (
            {decode.block_hashes[seam]}
            if seam * _BLOCK < num_prompt - 1 and seam < len(decode.block_hashes)
            else set()
        )
        tokens = list(decode.all_token_ids)
        held = len(tokens) - 1
    prefiller.close()
    decoder.close()


def test_split_span_is_not_hit_while_the_decoder_runs():
    prefiller = _Engine(_connector_scheduler())
    decoder = _Engine(_connector_scheduler(), store=(prefiller.client, prefiller.store))
    _remote_decoder(decoder, 0)
    tokens = list(range(40))
    _add(
        prefiller,
        "r",
        0,
        1,
        prompt=tokens,
        kv_transfer_params={"do_remote_decode": True},
    )
    outputs = {}
    while prefiller.scheduler.has_requests():
        out = prefiller.schedule()
        outputs.update(prefiller.step(out, prefiller.complete(out)))
    prefiller.pause()
    params = outputs["r"].kv_transfer_params
    decode = _add(
        decoder,
        "r",
        0,
        40,
        prompt=tokens,
        kv_transfer_params={**params, "do_remote_prefill": True},
    )
    while decode.num_computed_tokens < 66:
        out = decoder.schedule()
        decoder.step(out, decoder.complete(out))
    # A sibling sharing the decoder's KV past the span split with the prefiller.
    _add(decoder, "s", 0, 1, prompt=list(decode.all_token_ids[:64]) + [7])
    decoder.run()
    assert decoder.hits["s"] == 32
    prefiller.close()
    decoder.close()


@pytest.mark.parametrize(
    "num_hit,num_computed,tail,resumed",
    [
        (40, 39, (32, 39), True),
        (48, 47, None, True),
        (40, 48, None, False),
        (40, 16, None, False),
    ],
    ids=[
        "from-the-remote-hit",
        "whole-prompt-hit-on-a-span-boundary",
        "from-a-longer-local-hit",
        "below-the-remote-hit",
    ],
)
def test_run_takes_a_remote_hit_only_when_it_runs_from_it(
    num_hit, num_computed, tail, resumed
):
    engine = _Engine()
    params: dict[str, Any] = {"do_remote_prefill": True}
    if num_hit % _BLOCK:
        params["aux_tail"] = _TAIL
    (req,) = _requests(["r"], 65, 1, kv_transfer_params=params)
    dropped = req.block_hashes[1]
    engine.connector._dropped.add(dropped)
    assert engine.connector.cap_external_hit(req, 0, num_hit) == num_hit
    assert dropped in engine.connector._dropped
    req.num_computed_tokens = num_computed
    engine.connector._start_run(req)
    state = engine.connector._requests["r"]
    assert state.tail == (None if tail is None else (_TAIL_KEY, *tail))
    assert ("r" in engine.connector._seams) == (tail is not None)
    assert (dropped not in engine.connector._dropped) == resumed
    engine.worker.close()


def test_decode_aborted_before_its_prompt_start_lists_nothing():
    prefiller = _Engine(_connector_scheduler())
    decoder = _Engine(_connector_scheduler(), store=(prefiller.client, prefiller.store))
    _remote_decoder(decoder, 0)
    tokens = list(range(40))
    _add(
        prefiller,
        "r",
        0,
        1,
        prompt=tokens,
        prompt_start=39,
        kv_transfer_params={"do_remote_decode": True},
    )
    outputs = {}
    while prefiller.scheduler.has_requests():
        out = prefiller.schedule()
        outputs.update(prefiller.step(out, prefiller.complete(out)))
    prefiller.pause()
    params = outputs["r"].kv_transfer_params
    assert params["aux_tail"][1:] == [32, 40]
    _add(
        decoder,
        "r",
        0,
        20,
        prompt=tokens,
        prompt_start=39,
        kv_transfer_params={**params, "do_remote_prefill": True},
    )
    while True:
        out = decoder.schedule()
        if "r" in decoder.hits:
            break
        decoder.step(out, decoder.complete(out))
    output = _abort(decoder, "r")
    decoder.step(out, decoder.complete(out))
    assert output.aux_objects is None
    prefiller.close()
    decoder.close()


def test_run_resumed_below_the_split_span_does_not_drop_it():
    engine = _Engine()
    params = {"do_remote_prefill": True, "aux_tail": _TAIL}
    (req,) = _requests(["r"], 40, 30, kv_transfer_params=params)
    connector = engine.connector
    assert connector.cap_external_hit(req, 0, 40) == 40
    req.num_computed_tokens = 39
    connector._start_run(req)
    # Preempted before the split span is hashed, then run again from 32: the
    # run computes and writes the span whole.
    connector.request_finished(req)
    req.num_computed_tokens = 32
    connector._start_run(req)
    req.append_output_token_ids([0] * 9)
    assert len(req.block_hashes) == 3
    assert connector._before_dropped(req) == req.num_tokens
    engine.worker.close()


@pytest.mark.parametrize(
    "kv_transfer_params", [True, "yes", [1]], ids=["bool", "str", "list"]
)
def test_transfer_params_that_are_not_a_mapping_are_ignored(kv_transfer_params):
    engine = _Engine(_connector_scheduler())
    (req,) = _requests(["r"], 40, 1)
    req.kv_transfer_params = kv_transfer_params
    assert engine.connector.cap_external_hit(req, 0, 32) == 32
    req.aux_objects = [(_TAIL_KEY, 32, 40)]
    assert engine.connector.remote_tail(req, {"k": 1}) == {"k": 1}
    engine.worker.close()


def test_failed_remote_load_does_not_drop_the_span_it_would_split():
    engine = _Engine()
    params = {"do_remote_prefill": True, "aux_tail": _TAIL}
    (req,) = _requests(["r"], 65, 1, kv_transfer_params=params)
    assert engine.connector.cap_external_hit(req, 0, 40) == 40
    req.status = RequestStatus.FINISHED_ERROR
    engine.connector.request_finished(req)
    assert not engine.connector._dropped and not engine.connector._seams
    engine.worker.close()


def test_remote_hit_past_the_prefillers_hashed_spans_lists_its_tail():
    # Under hash look-ahead the prefiller, given a prompt cut 2 tokens short,
    # writes [32, 48) in its tail; the decoder's hit ends on that boundary.
    prefiller = _Engine(_connector_scheduler())
    decoder = _Engine(_connector_scheduler(), store=(prefiller.client, prefiller.store))
    prefiller.connector._hash_lookahead = decoder.connector._hash_lookahead = 2
    _remote_decoder(decoder, 2)
    tokens = list(range(50))
    _add(
        prefiller,
        "r",
        0,
        1,
        prompt=tokens[:48],
        lookahead=2,
        kv_transfer_params={"do_remote_decode": True},
    )
    outputs = {}
    while prefiller.scheduler.has_requests():
        out = prefiller.schedule()
        outputs.update(prefiller.step(out, prefiller.complete(out)))
    prefiller.pause()
    params = outputs["r"].kv_transfer_params
    assert params["aux_tail"][1:] == [32, 48]
    _add(
        decoder,
        "r",
        0,
        5,
        prompt=tokens,
        lookahead=2,
        kv_transfer_params={**params, "do_remote_prefill": True},
    )
    decoder.run()
    assert decoder.hits["r"] == 48
    assert decoder.listings["r"][2] == (params["aux_tail"][0], 32, 48)
    prefiller.close()
    decoder.close()


@pytest.mark.parametrize(
    "num_hit,tail,expected",
    [
        (48, None, 0),
        (48, [_TAIL_KEY, 32, 48], 48),
        (49, [_TAIL_KEY, 32, 49], 0),
        (50, [_TAIL_KEY, 48, 50], 50),
        (50, None, 0),
    ],
    ids=[
        "boundary-without-a-tail",
        "boundary-in-the-tail",
        "tail-over-two-spans",
        "inside-a-span",
        "inside-a-span-without-a-tail",
    ],
)
def test_remote_hit_under_hash_lookahead_needs_the_tail_past_hashed_spans(
    num_hit, tail, expected
):
    engine = _Engine()
    engine.connector._hash_lookahead = 2
    params: dict[str, Any] = {"do_remote_prefill": True}
    if tail is not None:
        params["aux_tail"] = tail
    (req,) = _requests(["r"], 65, 1, lookahead=2, kv_transfer_params=params)
    assert engine.connector.cap_external_hit(req, 0, num_hit) == expected
    engine.worker.close()


def test_decode_ending_before_the_split_span_is_hashed_lists_the_tail():
    # Under hash look-ahead the decoder accepts a hit whose split span it has
    # not hashed yet; it ends before computing the positions that hash it.
    prefiller = _Engine(_connector_scheduler())
    decoder = _Engine(_connector_scheduler(), store=(prefiller.client, prefiller.store))
    prefiller.connector._hash_lookahead = decoder.connector._hash_lookahead = 2
    _remote_decoder(decoder, 1)
    tokens = list(range(49))
    _add(
        prefiller,
        "r",
        0,
        1,
        prompt=tokens[:48],
        lookahead=2,
        kv_transfer_params={"do_remote_decode": True},
    )
    outputs = {}
    while prefiller.scheduler.has_requests():
        out = prefiller.schedule()
        outputs.update(prefiller.step(out, prefiller.complete(out)))
    prefiller.pause()
    params = outputs["r"].kv_transfer_params
    assert params["aux_tail"][1:] == [32, 48]
    decode = _add(
        decoder,
        "r",
        0,
        20,
        prompt=tokens,
        lookahead=2,
        kv_transfer_params={**params, "do_remote_prefill": True},
    )
    while True:
        out = decoder.schedule()
        if "r" in decoder.hits:
            break
        decoder.step(out, decoder.complete(out))
    assert len(decode.block_hashes) == 2
    output = _abort(decoder, "r")
    decoder.step(out, decoder.complete(out))
    assert output.aux_objects[-1] == (params["aux_tail"][0], 32, 48)
    prefiller.close()
    decoder.close()


@pytest.mark.parametrize("loading", [True, False], ids=["loading", "not-admitted"])
def test_remote_hit_is_taken_only_by_the_admission_that_loads_it(loading):
    engine = _Engine()
    connector = engine.connector
    connector._hash_lookahead = 2
    params = {"do_remote_prefill": True, "aux_tail": [_TAIL_KEY, 32, 48]}
    (req,) = _requests(["r"], 65, 1, lookahead=2, kv_transfer_params=params)
    assert connector.cap_external_hit(req, 0, 48) == 48
    if loading:
        connector.request_loading(req, 48)
    # The schedule ends; the request runs from 48 in a later one, from the
    # remote load or, not admitted, from a local hit of that length.
    connector.build_connector_meta(SimpleNamespace(num_scheduled_tokens={}), {})
    req.num_computed_tokens = 48
    connector._start_run(req)
    state = connector._requests["r"]
    assert state.tail == ((_TAIL_KEY, 32, 48) if loading else None)
    assert ("r" in connector._seams) == loading
    engine.worker.close()


def test_reset_during_a_remote_load_keeps_the_split_span_dropped():
    engine = _Engine()
    connector = engine.connector
    params = {"do_remote_prefill": True, "aux_tail": _TAIL}
    (req,) = _requests(["r"], 40, 30, kv_transfer_params=params)
    assert connector.cap_external_hit(req, 0, 40) == 40
    connector.request_loading(req, 40)
    connector.reset(clear_dropped=True)
    req.num_computed_tokens = 39
    connector._start_run(req)
    req.append_output_token_ids([0] * 9)
    assert connector._before_dropped(req) == 32
    engine.worker.close()


def test_object_block_size_groups_kv_blocks_and_aligns_prefix_hits():
    # KV block_size=16, object_block_size=32 -> 2 KV blocks per shared object.
    engine = _Engine(object_block_size=32)
    kv_mgr = engine.scheduler.kv_cache_manager
    with pytest.raises(ValueError, match="positive multiple"):
        ObjectAuxOutputSchedulerConnector(kv_mgr, _PREFIX, object_block_size=24)

    assert engine.connector._object_size == 32

    # Reproduce GLM-5.3 real-world case:
    # prompt_len=50 (3 KV blocks [0..48) + 2 tokens), prompt_start=49.
    # Span [0, 32) is strictly before prompt_start (skipped into _rowless).
    # Span [32, 64) straddles prompt_start=49 and holds response tokens [50..63].
    shared_prompt = list(range(10, 60))  # 50 tokens
    s0_prompt = shared_prompt + list(range(1000, 1050))  # 100 tokens total
    s1_prompt = shared_prompt + list(range(2000, 2050))  # different response
    s2_prompt = shared_prompt + list(range(1000, 1020)) + list(range(3000, 3030))
    # s2 shares [0..69] with s0 -> shares full object span [32, 64)!

    r0 = _add(engine, "s0", 0, 1, prompt=s0_prompt, prompt_start=49, cache_salt="g0")
    engine.run()
    engine.pause()
    assert r0.is_finished()
    assert engine.listings["s0"][0][1:] == (32, 64)

    # s1 shares KV blocks [0,16), [16,32), [32,48) (=48 tokens, mid-object!).
    # max_cache_hit MUST cap at 32 (object_block_size boundary), NOT 48 or 49,
    # so s1 computes [32, 64) and writes its own [32, 64) object to the store.
    r1 = _add(engine, "s1", 0, 1, prompt=s1_prompt, prompt_start=49, cache_salt="g0")
    assert engine.connector.max_cache_hit(r1) == 32
    engine.run()
    engine.pause()
    assert r1.is_finished()
    assert engine.hits["s1"] == 32
    for key, _s, _e in engine.listings["s1"]:
        assert engine.client.get(key) is not None, f"missing written object {key}"
    rows1, tids1, pos1 = read_aux_spans(engine.client, engine.listings["s1"])
    verify_aux_rows(
        s1_prompt[32:100],
        np.arange(32, 100),
        tids1,
        pos1,
    )
    assert len(rows1) == 100 - 32

    # s2 shares full object span [32, 64) with s0 -> hits all the way to 64
    # (skipping _rowless [0, 32) AND reusing s0's written [32, 64) object!).
    r2 = _add(engine, "s2", 0, 1, prompt=s2_prompt, prompt_start=49, cache_salt="g0")
    assert engine.connector.max_cache_hit(r2) == 64
    engine.run()
    engine.pause()
    assert r2.is_finished()
    assert engine.hits["s2"] == 64
    assert engine.listings["s2"][0] == engine.listings["s0"][0]
    rows2, tids2, pos2 = read_aux_spans(engine.client, engine.listings["s2"])
    verify_aux_rows(s2_prompt[32:100], np.arange(32, 100), tids2, pos2)
    assert len(rows2) == 100 - 32

    # Exact multiple prompt length (64 tokens) with prompt_start=32 must align
    # hit down to 32 (not 48) so [32, 64) is written cleanly as a full span.
    r3 = _add(
        engine, "s3", 0, 1, prompt=s0_prompt[:64], prompt_start=32, cache_salt="g0"
    )
    assert engine.connector.max_cache_hit(r3) == 32
    engine.run()
    engine.pause()
    assert r3.is_finished()
    rows3, tids3, pos3 = read_aux_spans(engine.client, engine.listings["s3"])
    verify_aux_rows(s0_prompt[32:64], np.arange(32, 64), tids3, pos3)
    assert len(rows3) == 32
    engine.close()


def test_prompt_start_skips_prefix_writes_and_keeps_prefix_cache_safe():
    engine = _Engine()
    connector = engine.connector
    # Prompt of 48 tokens (3 blocks of 16), prompt_start=32 -> first 2 blocks
    # [0, 16) and [16, 32) are strictly before prompt_start and must NOT be
    # written to the object store, while being marked dropped for any future
    # request that needs rows before position 32.
    (req_late,) = _requests(["r_late"], 48, 4, prompt_start=32)
    connector._start_run(req_late)
    req_late.num_computed_tokens = 48
    state = connector._requests["r_late"]
    connector._write_blocks(state, 48)
    written_spans = connector._writes.get("r_late", [])
    assert [(s, e) for _, s, e in written_spans] == [(32, 48)]
    # A second request with prompt_start=32 skips _rowless [0, 32) and can
    # also hit the written [32, 48) span (up to num_tokens - 1 = 47).
    (req_same,) = _requests(["r_same"], 48, 4, prompt_start=32)
    assert connector.max_cache_hit(req_same) == 47
    # A request with prompt_start=0 sees block 0 in _dropped and recomputes from 0.
    (req_early,) = _requests(["r_early"], 48, 4, prompt_start=0)
    assert connector.max_cache_hit(req_early) == 0
    engine.worker.close()


def test_pinned_d2h_slab_ring_buffer_isolates_concurrent_steps():
    _, store = fake_store()
    worker = _worker(store)
    worker._max_concurrent_batches = 2
    t0 = torch.arange(12, dtype=torch.int16).reshape(3, 4)
    t1 = torch.arange(100, 112, dtype=torch.int16).reshape(3, 4)
    slot0 = worker._next_d2h_slot()
    slot1 = worker._next_d2h_slot()
    assert slot0 != slot1
    a0 = worker._copy_to_pinned_cpu(t0, "hidden_states", slot0)
    a1 = worker._copy_to_pinned_cpu(t1, "hidden_states", slot1)
    np.testing.assert_array_equal(a0, t0.numpy())
    np.testing.assert_array_equal(a1, t1.numpy())
    # Reusing slot0 in step 2 does not corrupt _ObjectRun's copied full block.
    run = _ObjectRun(block_size=3)
    run.add(0, {"hidden_states": a0, "token_ids": np.arange(3, dtype=np.int32)})
    t2 = torch.full((3, 4), 777, dtype=torch.int16)
    worker._copy_to_pinned_cpu(t2, "hidden_states", worker._next_d2h_slot())
    np.testing.assert_array_equal(run.blocks[0]["hidden_states"], t0.numpy())
    worker.close()


def test_rowless_worker_pruning_skips_prefix_capture_and_buffers():
    # _ObjectRun skips allocating/copying blocks strictly before min_keep_start.
    run = _ObjectRun(block_size=16, min_keep_start=32)
    run.add(
        0,
        {
            "token_ids": np.arange(20, dtype=np.int32),
            "hidden_states": np.arange(20 * 4, dtype=np.int16).reshape(20, 4),
        },
    )
    assert run.end == 20
    assert run.blocks == {}
    # Chunk crossing min_keep_start=32 keeps only [32, 48) and ignores [20, 32).
    run.add(
        20,
        {
            "token_ids": np.arange(20, 48, dtype=np.int32),
            "hidden_states": np.arange(20 * 4, 48 * 4, dtype=np.int16).reshape(28, 4),
        },
    )
    assert run.end == 48
    assert sorted(run.blocks.keys()) == [2]
    np.testing.assert_array_equal(
        run.blocks[2]["token_ids"], np.arange(32, 48, dtype=np.int32)
    )

    # Full-step capture skip when every scheduled request ends <= min_keep_start.
    _, store = fake_store()
    worker = _worker(store)
    worker._return_hidden_states = True
    worker._capturer = None
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_runs=["r"],
            object_block_size=16,
            object_run_min_starts={"r": 32},
        )
    )
    batch0 = SimpleNamespace(
        req_ids=["r"],
        query_start_loc_np=np.array([0, 16], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=torch.arange(16, dtype=torch.int32),
    )
    hs0 = torch.zeros((16, 4), dtype=torch.bfloat16)
    pending0 = worker.prepare_output(batch0, hidden_states=hs0)
    assert pending0 is not None
    assert pending0.capture_skipped is True
    assert pending0.hidden_states_gpu is None
    assert pending0.input_ids_gpu is None
    pending0.enqueue_cpu_copy(
        num_sampled=np.array([0], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    assert pending0.hidden_states is None
    assert worker.process_output(pending0) == {}
    assert worker._runs["r"].end == 16
    assert worker._runs["r"].blocks == {}

    # Next chunk [16, 48) crosses min_keep_start=32 -> captures and keeps block 2.
    batch1 = SimpleNamespace(
        req_ids=["r"],
        query_start_loc_np=np.array([0, 32], dtype=np.int32),
        num_computed_tokens_np=np.array([16], dtype=np.int32),
        input_ids=torch.arange(16, 48, dtype=torch.int32),
    )
    hs1 = torch.arange(32 * 4, dtype=torch.int16).reshape(32, 4).view(torch.bfloat16)
    pending1 = worker.prepare_output(batch1, hidden_states=hs1)
    assert pending1 is not None
    assert pending1.capture_skipped is False
    assert pending1.hidden_states_gpu is not None
    pending1.enqueue_cpu_copy(
        num_sampled=np.array([0], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    assert worker.process_output(pending1) == {}
    assert pending1.hidden_states_gpu is None
    assert sorted(worker._runs["r"].blocks.keys()) == [2]
    np.testing.assert_array_equal(
        worker._runs["r"].blocks[2]["token_ids"], np.arange(32, 48, dtype=np.int32)
    )
    worker.close()


def test_cap_external_hit_stops_at_rowless_spans():
    engine = _Engine()
    connector = engine.connector
    (req_late,) = _requests(["r_late"], 48, 4, prompt_start=32)
    connector._start_run(req_late)
    req_late.num_computed_tokens = 48
    connector._write_blocks(connector._requests["r_late"], 48)
    # Request with prompt_start=0 needs rows from block 0 (which is _rowless),
    # so external hit over [0, 32) must be rejected.
    (req_early,) = _requests(["r_early"], 48, 4, prompt_start=0)
    assert connector.cap_external_hit(req_early, 0, 32) == 0
    # Request with prompt_start=32 skips [0, 32) and may take the external hit.
    (req_same,) = _requests(["r_same"], 48, 4, prompt_start=32)
    assert connector.cap_external_hit(req_same, 0, 32) == 32
    engine.worker.close()


def test_worker_releases_lock_before_writer_put():
    _, store = fake_store()
    worker = _worker(store)
    observed_locked: list[bool] = []
    real_put = worker._writer.put

    def checked_put(objects):
        observed_locked.append(worker._lock.locked())
        return real_put(objects)

    worker._writer.put = checked_put
    worker._return_hidden_states = True
    worker._capturer = None
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0, {}, {}, (), object_runs=["r"], object_block_size=4
        )
    )
    batch = SimpleNamespace(
        req_ids=["r"],
        query_start_loc_np=np.array([0, 4], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=torch.arange(4, dtype=torch.int32),
    )
    pending = worker.prepare_output(batch, hidden_states=torch.zeros((4, 2)))
    assert pending is not None
    pending.enqueue_cpu_copy(
        num_sampled=np.array([0], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    worker.process_output(pending)
    # Schedule write via begin_step -> put must run outside worker._lock.
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_writes={"r": [("job/@none/k0", 0, 4)]},
            object_block_size=4,
        )
    )
    assert observed_locked == [False]
    worker.close()
