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
from tests.v1.core.utils import EOS_TOKEN_ID, create_scheduler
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
    aux_object_cache_salt,
    aux_salt_dir,
    aux_salt_prefix,
    client_cache_salt,
    read_aux_rows,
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
from vllm.v1.outputs import ModelRunnerOutput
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
):
    init_none_hash(sha256)
    prompt = prompt or [token] * num_tokens
    out = []
    for request_id in request_ids:
        params = SamplingParams(
            max_tokens=max_tokens,
            ignore_eos=True,
            routed_experts_prompt_start=prompt_start,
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


def _input_batch(request_ids, starts, counts):
    total = int(sum(counts))
    return SimpleNamespace(
        req_ids=request_ids,
        num_computed_tokens_np=np.array(starts),
        query_start_loc_np=np.cumsum([0, *counts]),
        input_ids=torch.arange(total, dtype=torch.int32),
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

    def __init__(self, scheduler: Scheduler | None = None, **kwargs: Any) -> None:
        if scheduler is None:
            scheduler = create_scheduler(enable_prefix_caching=True, **kwargs)
        self.scheduler = scheduler
        manager = scheduler.kv_cache_manager
        self.connector = ObjectAuxOutputSchedulerConnector(manager, _PREFIX)
        scheduler.aux_output_connector = self.connector
        self.client, self.store = fake_store()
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
            full_rows = torch.from_numpy(np.concatenate(rows))

            def _snap(n, row_indices=None, _full=full_rows):
                prefix = _full[:n]
                if row_indices is None:
                    return prefix
                if isinstance(row_indices, slice):
                    return prefix[row_indices]
                return prefix.index_select(0, row_indices)

            self.worker._capturer.snapshot_routing_data.side_effect = _snap
            pending = self.worker.prepare_output(_input_batch(ids, starts, counts))
        self._in_flight[id(out)] = (pending, scheduled)
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        pending, scheduled = self._in_flight.pop(id(scheduler_output))
        if pending is not None:
            sampled = dict(
                zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids)
            )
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
    for req, objects, num_tokens, aborted in engine.finals:
        salt_dir = aux_salt_dir(client_cache_salt(req.cache_salt))
        if aborted and objects is None:
            continue
        assert objects is not None
        assert req.sampling_params is not None
        start = req.sampling_params.routed_experts_prompt_start
        first, end = start - start % _BLOCK, num_tokens - 1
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
    tids = np.arange(48, dtype=np.int32)
    run = _ObjectRun(_BLOCK)
    run.add(0, {"routed_experts": rows[:40], "token_ids": tids[:40]})
    for pos in range(40, 47):
        run.add(
            pos,
            {"routed_experts": rows[pos : pos + 1], "token_ids": tids[pos : pos + 1]},
        )
    run.writes = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47)]
    objs = run.take_ready()
    run.add(47, {"routed_experts": rows[47:], "token_ids": tids[47:]})
    run.writes = [("b2", 32, 48)]
    objs += run.take_ready()
    spans = [("b0", 0, 16), ("b1", 16, 32), ("t", 32, 47), ("b2", 32, 48)]
    assert [(k, save(f), m) for k, f, m in objs] == [
        (
            k,
            save({"routed_experts": rows[s:e], "token_ids": tids[s:e]}),
            {"start": str(s)},
        )
        for k, s, e in spans
    ]
    saved_b2 = objs[-1][1]["routed_experts"].copy()
    run.add(
        16,
        {
            "routed_experts": np.full((24, 3, 2), 255, dtype=np.uint8),
            "token_ids": np.zeros(24, dtype=np.int32),
        },
    )
    np.testing.assert_array_equal(objs[-1][1]["routed_experts"], saved_b2)

    # Worker batches all ready objects of a step into one writer.put call.
    client, store = fake_store()
    worker = _worker(store)
    puts: list[list[str]] = []
    orig_put = worker._writer.put

    def _record_put(o, **kw):
        puts.append([k for k, *_ in o])
        return orig_put(o, **kw)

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


@pytest.mark.parametrize(
    "key_prefix,types,bs,partial,replay,caching,expected",
    [
        (
            "job",
            (SlidingWindowManager, FullAttentionManager),
            (16, 32),
            False,
            0,
            True,
            (1, 32),
        ),
        ("job", (FullAttentionManager,), (32,), True, 0, True, (0, 16)),
        (None, (FullAttentionManager,), (32,), False, 64, False, (0, 32)),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            False,
            64,
            True,
            "--no-swa-bounded-replay",
        ),
        (
            "job",
            (FullAttentionManager,),
            (32,),
            False,
            0,
            False,
            "needs prefix caching",
        ),
    ],
    ids=["swa-alongside", "partial-hash", "no-prefix", "prefix-replay", "no-caching"],
)
def test_scheduler_connector_config_validation(
    key_prefix, types, bs, partial, replay, caching, expected
):
    kv = SimpleNamespace(
        enable_caching=caching,
        group_block_sizes=bs,
        hash_block_size=_BLOCK,
        enable_partial_hash_hits=partial,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(manager_cls=t, prefix_replay_tokens=replay)
                for t in types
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
    config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix=key_prefix
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        max_concurrent_batches=2,
    )
    assert type(aux_worker.get_aux_output_connector(Mock(), config)) is expected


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


def test_failed_sync_load_recompute_does_not_poison_object_store():
    """Preempting a request after loads_failed must not publish corrupted rows."""
    engine = _Engine(block_size=_BLOCK, num_blocks=16)
    (req,) = _requests(["r-bad"], 40, 4)
    engine.scheduler.add_request(req)
    # Run one step so the request has computed blocks in the connector.
    out = engine.scheduler.schedule()
    assert "r-bad" in out.num_scheduled_tokens
    connector = engine.connector
    state = connector._requests["r-bad"]
    state.written = 0
    # Simulate _restart_after_failed_sync_load: loads_failed then preemption.
    connector.loads_failed({"r-bad"})
    connector.request_finished(req)
    assert "r-bad" not in connector._writes
    assert state.computed == 0
    # Even if aborted before resuming, corrupted rows must not be written or listed.
    req.status = RequestStatus.FINISHED_ABORTED
    connector.request_finished(req)
    assert "r-bad" not in connector._writes
    assert req.aux_objects is None
    engine.worker.close()


def test_verify_aux_output_rejects_kv_sharing_fast_prefill():
    from vllm.config import VllmConfig

    cfg = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        model_config=SimpleNamespace(runner_type="generate", is_moe=True),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, kv_sharing_fast_prefill=True
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1
        ),
    )
    with pytest.raises(ValueError, match="kv-sharing-fast-prefill"):
        VllmConfig._verify_aux_output_compatibility(cfg)  # type: ignore[arg-type]


def test_attach_aux_dropped_objects_does_not_mutate_empty_singleton():
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = SimpleNamespace(
        aux_output_connector=SimpleNamespace(take_dropped_objects=lambda: ["job/g/k0"])
    )
    out = GPUModelRunner._attach_aux_dropped_objects(
        runner,  # type: ignore[arg-type]
        EMPTY_MODEL_RUNNER_OUTPUT,
    )
    assert out is not EMPTY_MODEL_RUNNER_OUTPUT
    assert out.aux_dropped_objects == ["job/g/k0"]
    assert EMPTY_MODEL_RUNNER_OUTPUT.aux_dropped_objects is None


def test_capture_from_prompt_start_config_validation():
    cfg_default = AuxOutputConfig(
        enable_return_routed_experts=True, object_key_prefix="job"
    )
    assert cfg_default.capture_from_prompt_start is False
    cfg_on = AuxOutputConfig(
        enable_return_routed_experts=True,
        object_key_prefix="job",
        capture_from_prompt_start=True,
    )
    assert cfg_on.compile_factors() == cfg_default.compile_factors()
    with pytest.raises(ValueError, match="capture_from_prompt_start"):
        AuxOutputConfig(
            enable_return_routed_experts=True, capture_from_prompt_start=True
        )


def test_capture_from_prompt_start_chunked_prefill_and_prefix_cache_safety():
    """`capture_from_prompt_start=True` skips prompt chunks before `prompt_start`
    at GPU snapshot time, preserves prefix-cache hits for sibling requests with
    the same `prompt_start`, and fail-closed recomputes for heterogeneous
    requests needing earlier prompt blocks."""
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=_BLOCK,
        num_blocks=64,
        max_num_batched_tokens=32,
    )
    engine = _Engine(scheduler=scheduler)
    engine.connector = ObjectAuxOutputSchedulerConnector(
        scheduler.kv_cache_manager, _PREFIX, capture_from_prompt_start=True
    )
    scheduler.aux_output_connector = engine.connector

    # Track exact row counts passed to snapshot_routing_data per step.
    snapshot_calls: list[tuple[int, Any]] = []
    prompt = list(range(10, 90))  # 80 tokens -> 5 blocks of 16

    def _run_with_real_rows(req: Request) -> None:
        engine.scheduler.add_request(req)
        for _ in range(100):
            if not engine.scheduler.has_requests():
                return
            out = engine._schedule()
            meta = out.aux_output_connector_metadata
            engine.worker.begin_step(meta)
            ids, starts, counts, rows = [], [], [], []
            scheduled = {}
            for req_id, count in out.num_scheduled_tokens.items():
                r = engine.scheduler.requests[req_id]
                engine.requests[req_id] = r
                start = r.num_computed_tokens - count
                if meta is not None and req_id in (meta.object_runs or {}):
                    engine.hits[req_id] = start
                    engine.num_hits += start > 0
                step_rows = np.zeros((count, 3, 2), dtype=np.uint8)
                for offset, pos in enumerate(range(start, start + count)):
                    step_rows[offset, 0] = [pos, engine.version % 256]
                scheduled[req_id] = r
                ids.append(req_id)
                starts.append(start)
                counts.append(count)
                rows.append(step_rows)
            pending = None
            if ids:
                full_rows = torch.from_numpy(np.concatenate(rows))

                def _snap(n, row_indices=None, _full=full_rows):
                    snapshot_calls.append((n, row_indices))
                    if row_indices is None:
                        return _full[:n]
                    if isinstance(row_indices, slice):
                        return _full[row_indices]
                    return _full.index_select(0, row_indices)

                engine.worker._capturer.snapshot_routing_data.side_effect = _snap
                pending = engine.worker.prepare_output(
                    _input_batch(ids, starts, counts)
                )
            engine._in_flight[id(out)] = (pending, scheduled)
            engine.step(out, engine.complete(out))
        raise AssertionError("did not converge")

    # 1. Request r1: prompt_len=80, prompt_start=66 -> first=64.
    # Chunks [0,32) and [32,64) must skip GPU snapshot completely!
    (r1,) = _requests(["r1"], 80, 4, prompt=prompt, prompt_start=66)
    _run_with_real_rows(r1)
    engine.worker.begin_step(engine.connector.flush_metadata())
    engine.worker.flush(timeout_s=5.0)
    # 0 snapshots during [0,32) and [32,64); only [64,80) + 3 decode steps = 4 calls.
    assert len(snapshot_calls) == 4
    # Only block 4 ([64,80)) + 1 tail ([80,83)) were written to Mooncake!
    assert len(engine.client.objects) == 2
    assert len(engine.listings["r1"]) == 2
    assert engine.listings["r1"][0][1:] == (64, 80)
    assert engine.listings["r1"][1][1:] == (80, 83)

    # 2. Sibling r2 with SAME prompt_start=66 hits KV prefix cache cleanly
    # through the unwritten prompt blocks [0,64) and writes 0 prompt blocks.
    snapshot_calls.clear()
    (r2,) = _requests(["r2"], 80, 4, prompt=prompt, prompt_start=66)
    _run_with_real_rows(r2)
    engine.worker.begin_step(engine.connector.flush_metadata())
    engine.worker.flush(timeout_s=5.0)
    assert engine.hits["r2"] == 64
    assert len(engine.listings["r2"]) == 2
    assert engine.listings["r2"][0][0] == engine.listings["r1"][0][0]

    # 3. Heterogeneous r3 wants earlier prompt_start=16 -> fail-closed capped
    # at 16 (before unwritten block [16,32)), recomputes & writes [16,64).
    (r3,) = _requests(["r3"], 80, 2, prompt=prompt, prompt_start=16)
    _run_with_real_rows(r3)
    engine.worker.begin_step(engine.connector.flush_metadata())
    engine.worker.flush(timeout_s=5.0)
    assert engine.hits["r3"] == 16
    assert engine.listings["r3"][0][1:] == (16, 32)
    assert engine.listings["r3"][-1][2] == 81

    # 4. Subsequent r4 with prompt_start=16 now gets full prefix hit (64)
    # because r3 populated [16,64) and cleared them from `_unwritten`.
    (r4,) = _requests(["r4"], 80, 2, prompt=prompt, prompt_start=16)
    _run_with_real_rows(r4)
    engine.worker.begin_step(engine.connector.flush_metadata())
    engine.worker.flush(timeout_s=5.0)
    assert engine.hits["r4"] == 64

    engine.worker.close()
    _check(engine)


def test_engine_core_and_gpu_worker_flush_aux_output_on_explicit_call_and_sleep(
    monkeypatch,
):
    """`EngineCore.flush_aux_output()` sends pending metadata with `wait=True`,
    propagates dropped keys, and `GPUWorker.sleep()` flushes before suspending."""
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    # 1. EngineCore.flush_aux_output() drains metadata + waits + forwards dropped.
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix="job"
        )
    )
    meta = AuxOutputConnectorMetadata(0, {}, {}, (), object_block_size=_BLOCK)
    aux_conn = Mock()
    aux_conn.flush_metadata.return_value = meta
    core.scheduler = SimpleNamespace(aux_output_connector=aux_conn)
    rpc_calls: list[tuple[str, Any, Any, Any]] = []

    def _fake_rpc(method, timeout=None, args=(), kwargs=None):
        rpc_calls.append((method, timeout, args, kwargs))
        return [(False, ["job/g/dropped-key"]), (False, None)]

    core.batch_queue = None
    core.deferred_step = None
    core._checkpoint_state = CheckpointState.RUNNING
    core.model_executor = SimpleNamespace(collective_rpc=_fake_rpc)
    assert core.flush_aux_output(timeout_s=30.0) is True
    assert rpc_calls == [
        ("flush_aux_output", 35.0, (meta,), {"wait": True, "timeout_s": 30.0})
    ]
    aux_conn.objects_dropped.assert_called_once_with(["job/g/dropped-key"])

    # 1b. Worker timeout returns False while still propagating dropped keys.
    aux_conn.objects_dropped.reset_mock()
    core.model_executor = SimpleNamespace(
        collective_rpc=lambda *_a, **_kw: [(True, ["job/g/d-timeout"])]
    )
    assert core.flush_aux_output(timeout_s=1.0) is False
    aux_conn.objects_dropped.assert_called_once_with(["job/g/d-timeout"])

    # 2. WorkerBase.flush_aux_output() applies metadata, waits, returns status.
    worker_base = object.__new__(WorkerBase)
    conn = Mock()
    conn.take_dropped_objects.return_value = ["job/g/d1"]
    worker_base.model_runner = SimpleNamespace(aux_output_connector=conn)
    timed_out, dropped = worker_base.flush_aux_output(meta, wait=True, timeout_s=12.0)
    conn.begin_step.assert_called_once_with(meta)
    conn.flush.assert_called_once_with(timeout_s=12.0)
    assert timed_out is False and dropped == ["job/g/d1"]

    # TimeoutError inside worker flush is captured cleanly without losing dropped keys.
    conn.flush.side_effect = TimeoutError("slow")
    timed_out2, dropped2 = worker_base.flush_aux_output(meta, wait=True, timeout_s=0.1)
    assert timed_out2 is True and dropped2 == ["job/g/d1"]

    # 3. GPUWorker.sleep() flushes & reclaims slabs BEFORE suspend().
    events: list[str] = []
    gpu_worker = object.__new__(GPUWorker)
    aux_mock = Mock()
    aux_mock.flush.side_effect = lambda: events.append("aux_flush")
    aux_mock.on_sleep.side_effect = lambda: events.append("aux_sleep")
    gpu_worker.model_runner = SimpleNamespace(
        aux_output_connector=aux_mock, model=Mock(), extensible_kv_cache=None
    )
    gpu_worker._sleep_mode_backend = Mock()
    gpu_worker._sleep_mode_backend.suspend.side_effect = lambda _d: events.append(
        "suspend"
    )
    gpu_worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False)
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker._bound_model_loader", lambda _r: None
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.has_kv_transfer_group", lambda: False
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.torch.accelerator.synchronize", lambda: None
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.torch.accelerator.get_memory_info",
        lambda: (1000, 2000),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.current_platform",
        SimpleNamespace(is_rocm=lambda: False),
    )
    gpu_worker.sleep(level=1)
    assert events == ["aux_flush", "aux_sleep", "suspend"]

    # 4. GPUWorker.checkpoint_prepare() flushes aux_connector before suspending state.
    events.clear()
    monkeypatch.setattr(
        "vllm.v1.worker.gpu_worker.checkpoint_prepare_distributed_state",
        lambda: events.append("ckpt_dist"),
    )
    gpu_worker.checkpoint_prepare()
    assert events == ["aux_flush", "aux_sleep", "ckpt_dist"]


def test_capture_from_prompt_start_same_step_admission_and_preempted_decode_safety():
    """Audit P0 regressions:
    1. Same-step waiting siblings `[req1(prompt_start=64), req2(prompt_start=0)]`:
       `req2` MUST NOT hit `req1`'s newly-admitted unwritten blocks `[0, 64)`.
    2. Preempted decoding request (`num_output_tokens > 0`, `prompt_start=0`):
       `_before_unavailable` uses `state.prompt_start`, not `_emit_start`.
    3. Dropped early block `< emit_first` does not permanently bust cache for
       later `prompt_start=64` requests.
    """
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=_BLOCK,
        num_blocks=64,
        max_num_batched_tokens=256,
    )
    engine = _Engine(scheduler=scheduler)
    engine.connector = ObjectAuxOutputSchedulerConnector(
        scheduler.kv_cache_manager, _PREFIX, capture_from_prompt_start=True
    )
    scheduler.aux_output_connector = engine.connector
    prompt = list(range(20, 100))  # 80 tokens -> 5 blocks of 16

    # 1. Enqueue both siblings BEFORE a single schedule() call.
    r1, r2 = _requests(["r1", "r2"], 80, 1, prompt=prompt, prompt_start=64)
    assert r2.sampling_params is not None
    r2.sampling_params.routed_experts_prompt_start = 0
    engine.scheduler.add_request(r1)
    engine.scheduler.add_request(r2)
    out = engine.scheduler.schedule()
    # r2 MUST recompute from 0 (NOT hit r1's unwritten [0, 64) blocks!).
    assert engine.hits["r2"] == 0
    assert out.num_scheduled_tokens["r2"] == 80
    engine.step(out, engine.complete(out))
    engine.run()
    engine.worker.begin_step(engine.connector.flush_metadata())
    engine.worker.flush(timeout_s=5.0)
    assert engine.listings["r2"][0][1:] == (0, 16)
    assert engine.listings["r1"][0][1:] == (64, 80)

    # 2. Preempted request with output tokens must still guard from state.prompt_start.
    (r_dec,) = _requests(["r-dec"], 40, 20, prompt=prompt[:40], prompt_start=0)
    engine.connector._requests["r-dec"] = SimpleNamespace(
        request=r_dec, salt_dir="g_1", prompt_start=0
    )
    r_dec.append_output_token_ids([1, 2, 3, 4, 5, 6, 7, 8, 9])
    # Mark block 2 ([32, 48)) unwritten; _before_unavailable must stop at 32 (not 48).
    blk2_hash = r_dec.block_hashes[2]
    engine.connector._unwritten.add(blk2_hash)
    assert engine.connector.max_cache_hit(r_dec) == 32

    # 3. Dropped block at [0, 16) must not cache-bust a request with prompt_start=64.
    (r_late,) = _requests(["r-late"], 80, 1, prompt=prompt, prompt_start=64)
    engine.connector._dropped.add(r_late.block_hashes[0])
    assert engine.connector.max_cache_hit(r_late) == 79

    engine.worker.close()
    _check(engine)


def test_engine_core_flush_drains_async_batch_queue():
    """`EngineCore.flush_aux_output()` drains already-queued async steps in
    `batch_queue` before calling `flush_metadata()` and worker `flush`."""
    from collections import deque
    from concurrent.futures import Future

    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix="job"
        )
    )
    core._checkpoint_state = CheckpointState.RUNNING
    core.deferred_step = None
    core._weight_version = None
    core.aborts_queue = queue.Queue()
    core.output_queue = queue.Queue()

    events: list[str] = []
    meta = AuxOutputConnectorMetadata(0, {}, {}, (), object_block_size=_BLOCK)
    aux_conn = Mock()
    aux_conn.flush_metadata.side_effect = lambda: events.append("flush_meta") or meta

    sched = Mock()
    sched.aux_output_connector = aux_conn

    def _update(so, mo):
        events.append("update_from_output")
        return {0: SimpleNamespace(outputs=["out"], finished_requests=set())}

    sched.update_from_output.side_effect = _update
    core.scheduler = sched
    core._untimed_iteration_details = lambda _so: None
    core._attach_iteration_details = lambda _o, _d: None
    core._attach_weight_version = lambda _o: None
    core.model_executor = SimpleNamespace(
        collective_rpc=lambda *_a, **_kw: events.append("rpc_flush") or [(False, None)]
    )

    fut: Future[Any] = Future()
    fut.set_result(Mock())
    core.batch_queue = deque([(fut, Mock(), fut)])

    assert core.flush_aux_output(timeout_s=5.0) is True
    assert events == ["update_from_output", "flush_meta", "rpc_flush"]
    assert not core.batch_queue
    assert not core.output_queue.empty()

    # InprocClient (no output_queue) buffers drained outputs for next step.
    del core.output_queue
    fut2: Future[Any] = Future()
    fut2.set_result(Mock())
    core.batch_queue = deque([(fut2, Mock(), fut2)])
    assert core.flush_aux_output(timeout_s=5.0) is True
    drained_out, executed = core.step_with_batch_queue()
    assert drained_out is not None and 0 in drained_out and not executed


def test_cow_rollback_of_sent_block_defers_mr_release():
    """CoW rollback on a block already handed to the writer queues the old MR
    buffer into `deferred_sent` rather than leaking arena memory."""
    from vllm.distributed.aux_output_connector.worker import _HostArrayPool, _ObjectRun

    pool = _HostArrayPool(max_bytes=1024 * 1024)
    run = _ObjectRun(block_size=4, array_pool=pool)
    run.add(
        0,
        {
            "token_ids": np.arange(4, dtype=np.int32),
            "routed_experts": np.zeros((4, 2), dtype=np.uint8),
        },
    )
    old_arrays = list(run.blocks[0].values())
    run.sent_blocks.add(0)
    deferred_sent: list[np.ndarray] = []
    run.add(
        2,
        {
            "token_ids": np.arange(2, 4, dtype=np.int32),
            "routed_experts": np.ones((2, 2), dtype=np.uint8),
        },
        deferred_sent=deferred_sent,
    )
    assert len(deferred_sent) == len(old_arrays)
    assert {id(a) for a in deferred_sent} == {id(a) for a in old_arrays}
    pool.release(deferred_sent)
    pool.clear()


def test_flush_aux_output_http_router():
    """`POST /flush_aux_output` returns 200 on success, 422 on invalid
    `timeout_s`, and 504 on `TimeoutError`."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm.entrypoints.serve.dev.cache.api_router import attach_router

    seen: list[float | None] = []

    class _FakeEngineClient:
        def __init__(self) -> None:
            self.fail_timeout = False

        async def flush_aux_output(self, timeout_s: float | None = None) -> None:
            seen.append(timeout_s)
            if self.fail_timeout:
                raise TimeoutError("flush timed out")

    app = FastAPI()
    client_stub = _FakeEngineClient()
    app.state.engine_client = client_stub
    attach_router(app)
    http = TestClient(app)

    r_ok = http.post("/flush_aux_output?timeout_s=12.5")
    assert r_ok.status_code == 200
    assert seen == [12.5]

    for bad in ("inf", "nan", "-1"):
        r_bad = http.post(f"/flush_aux_output?timeout_s={bad}")
        assert r_bad.status_code == 422

    client_stub.fail_timeout = True
    r_to = http.post("/flush_aux_output?timeout_s=0.1")
    assert r_to.status_code == 504
    assert "timed out" in r_to.json()["detail"]


def test_full_block_rollback_releases_mr_pool_without_leak():
    """Full-block rollback in `_ObjectRun.add` drops and recycles the old
    pooled block without a wasted CoW copy or arena leak."""
    from vllm.distributed.aux_output_connector.worker import _HostArrayPool, _ObjectRun

    pool = _HostArrayPool(max_bytes=1024 * 1024)
    run = _ObjectRun(block_size=4, array_pool=pool)
    run.add(
        0,
        {
            "token_ids": np.arange(4, dtype=np.int32),
            "routed_experts": np.zeros((4, 2), dtype=np.uint8),
        },
    )
    first_ids = {id(a) for a in run.blocks[0].values()}
    # Unsent full-block rollback must return arrays straight to `pool._free`.
    run.add(
        0,
        {
            "token_ids": np.arange(10, 14, dtype=np.int32),
            "routed_experts": np.ones((4, 2), dtype=np.uint8),
        },
    )
    # Reused immediately from pool._free — exact same array objects!
    assert {id(a) for a in run.blocks[0].values()} == first_ids

    # Sent full-block rollback defers old arrays without leaking new ones.
    old_sent = {id(a) for a in run.blocks[0].values()}
    run.sent_blocks.add(0)
    deferred: list[np.ndarray] = []
    run.add(
        0,
        {
            "token_ids": np.arange(20, 24, dtype=np.int32),
            "routed_experts": np.full((4, 2), 2, dtype=np.uint8),
        },
        deferred_sent=deferred,
    )
    assert {id(a) for a in deferred} == old_sent
    assert {id(a) for a in run.blocks[0].values()}.isdisjoint(old_sent)
    pool.release(deferred)
    pool.clear()


def test_hybrid_partial_hash_hits_lookahead_and_unwritten_pruning():
    """Hybrid model fixes:
    1. `num_hash_lookahead_tokens > 0`: delayed trailing prompt hash is marked
       in `_unwritten` once available.
    2. `enable_partial_hash_hits=True` (`_object_size < _block_size`): sub-block
       `_unwritten` hashes stay protected while enclosing full block is cached,
       and prune once evicted.
    3. Non-downward-closed group (`_has_downward_closed_group=False`) skips
       cache-based pruning.
    """
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    cached: set[bytes] = set()
    kv_mgr = SimpleNamespace(
        enable_caching=True,
        enable_partial_hash_hits=True,
        group_block_sizes=[32],
        hash_block_size=16,
        kv_cache_config=SimpleNamespace(
            num_blocks=16,
            kv_cache_groups=[
                SimpleNamespace(
                    manager_cls=FullAttentionManager,
                    prefix_cacheable=True,
                    prefix_replay_tokens=0,
                )
            ],
        ),
        has_cached_block=lambda h, gid: h in cached,
    )
    conn = ObjectAuxOutputSchedulerConnector(
        kv_mgr, _PREFIX, capture_from_prompt_start=True
    )
    assert conn._has_downward_closed_group is True
    assert conn._object_size == 16 and conn._block_size == 32

    h0, h1, h2 = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32
    req = SimpleNamespace(
        request_id="r1",
        cache_salt=None,
        num_prompt_tokens=32,
        num_tokens=33,
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        num_stale_output_tokens=0,
        block_hashes=[h0],  # h1 delayed by lookahead!
        sampling_params=SimpleNamespace(routed_experts_prompt_start=32),
        is_finished=lambda: False,
    )
    conn._start_run(req)
    assert h0 in conn._unwritten and h1 not in conn._unwritten
    assert conn._requests["r1"].unwritten_marked == 16
    assert conn._requests["r1"].unwritten_end == 32

    # Lookahead token arrives -> h1 now hashed -> _take_object_metadata marks h1!
    req.block_hashes = [h0, h1]
    conn._take_object_metadata()
    assert h1 in conn._unwritten
    assert conn._requests["r1"].unwritten_marked == 32

    # Finish request so h0/h1 are no longer active; enclosing full block h1 is
    # cached in GPU (h0 itself is NOT directly in FullAttentionManager cache!).
    req.num_computed_tokens = 32
    req.is_finished = lambda: True
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    conn.request_finished(req)
    assert conn._unwritten_enclosing[h0] == h1
    cached.add(h1)

    # Force prune: h0 MUST be kept because its enclosing full block h1 is cached!
    conn._unwritten.update((i + 10).to_bytes(32, "big") for i in range(9000))
    dummy_req = SimpleNamespace(block_hashes=[h2])
    conn._maybe_prune_unwritten(dummy_req)
    assert h0 in conn._unwritten and h1 in conn._unwritten
    assert len(conn._unwritten) == 2

    # Once h1 is evicted from GPU cache, both h0 and h1 prune cleanly!
    cached.clear()
    conn._unwritten.update((i + 10000).to_bytes(32, "big") for i in range(9000))
    conn._maybe_prune_unwritten(dummy_req)
    assert h0 not in conn._unwritten and h1 not in conn._unwritten

    # Non-downward-closed group (e.g. pure SWA / pure Mamba) must NOT prune.
    conn._has_downward_closed_group = False
    conn._unwritten.add(h0)
    conn._unwritten.update((i + 20000).to_bytes(32, "big") for i in range(9000))
    conn._maybe_prune_unwritten(dummy_req)
    assert h0 in conn._unwritten


def test_engine_core_flush_timeout_validation_and_checkpoint_skip():
    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix="job"
        )
    )
    core._checkpoint_state = CheckpointState.PREPARED
    core.model_executor = SimpleNamespace(_checkpoint_active=False)

    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            core.flush_aux_output(timeout_s=bad)
    # Prepared checkpoint skips RPC cleanly.
    assert core.flush_aux_output(timeout_s=1.0) is True
