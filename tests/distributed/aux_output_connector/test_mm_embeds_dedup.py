# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.distributed.aux_output_connector.utils import wait_for_writer
from vllm.config import AuxOutputConfig, VllmConfig
from vllm.config.utils import hash_config
from vllm.distributed.aux_output_connector.connector import (
    ObjectAuxOutputSchedulerConnector,
)
from vllm.distributed.aux_output_connector.object_store import (
    MM_EMBEDS_FIELD,
    AuxObjectWriter,
    AuxSampleReleaser,
    aux_mm_embeds_key,
    aux_object_cache_salt,
    aux_salt_prefix,
    get_aux_output_metrics,
    is_mm_embeds_key,
    read_aux_mm_embeds,
    read_aux_mm_embeds_batch,
    reset_aux_output_metrics,
    split_aux_objects,
)
from vllm.distributed.aux_output_connector.worker import ObjectAuxOutputWorkerConnector
from vllm.sampling_params import SamplingParams
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


class _CountingObjectStore:
    """In-memory AuxObjectStore counting put/get/exists calls for dedup tests."""

    def __init__(self, *, support_exists: bool = False) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_counts: dict[str, int] = {}
        self.get_counts: dict[str, int] = {}
        self.exists_calls = 0
        if support_exists:
            self.batch_is_exist = self._batch_is_exist  # type: ignore[method-assign]

    def _batch_is_exist(self, keys: list[str]) -> list[bool]:
        self.exists_calls += 1
        return [k in self.objects for k in keys]

    def put_batch(self, keys, values) -> None:
        for key, value in zip(keys, values, strict=True):
            self.put_counts[key] = self.put_counts.get(key, 0) + 1
            self.objects.setdefault(key, value)

    def get(self, key: str) -> bytes | None:
        self.get_counts[key] = self.get_counts.get(key, 0) + 1
        return self.objects.get(key)

    def remove_prefix(self, prefix: str) -> None:
        for key in [k for k in self.objects if k.startswith(prefix)]:
            del self.objects[key]

    def remove(self, keys) -> None:
        for key in keys:
            self.objects.pop(key, None)

    def close(self) -> None:
        pass


def _fake_kv_cache_manager(block_size: int = 16):
    group = SimpleNamespace(manager_cls=object, prefix_replay_tokens=0)
    return SimpleNamespace(
        enable_caching=True,
        enable_partial_hash_hits=False,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        group_block_sizes=[block_size],
        hash_block_size=block_size,
    )


def _fake_mm_request(
    req_id: str,
    mm_specs: list[tuple[str, int, int]],
    *,
    key_prefix: str = "job",
    cache_salt: str = "grp-1",
    num_tokens: int = 64,
):
    mm_features = [
        SimpleNamespace(
            identifier=mm_hash,
            mm_position=SimpleNamespace(offset=offset, length=length),
        )
        for mm_hash, offset, length in mm_specs
    ]
    params = SamplingParams(max_tokens=4)
    return SimpleNamespace(
        request_id=req_id,
        sampling_params=params,
        cache_salt=aux_object_cache_salt(key_prefix, cache_salt),
        mm_features=mm_features,
        num_prompt_tokens=num_tokens - 1,
        num_output_tokens=1,
        num_tokens=num_tokens,
        num_computed_tokens=num_tokens,
        num_in_flight_tokens=0,
        num_stale_output_tokens=0,
        block_hashes=[],
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        is_finished=lambda: True,
        aux_objects=None,
    )


def _make_worker(store: _CountingObjectStore) -> ObjectAuxOutputWorkerConnector:
    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._lock = __import__("threading").Lock()
    worker._submit_lock = __import__("threading").Lock()
    worker._submit_queue = __import__("collections").deque()
    worker._array_pool = None
    worker._pending_outputs = []
    worker._runs = {}
    worker._capture_windows = {}
    worker._window_generation = -1
    worker._generation = 0
    worker._step_metadata = None
    worker._pending_mm_writes = {}
    worker._submitted_mm_keys = set()
    worker._writer = AuxObjectWriter(store, timeout_s=5.0)
    return worker


def test_mm_embeds_config_validation():
    default = AuxOutputConfig()
    assert not default.enabled
    assert not default.enable_return_mm_embeds

    with pytest.raises(ValueError, match="require object_key_prefix"):
        AuxOutputConfig(enable_return_mm_embeds=True)

    enabled = AuxOutputConfig(enable_return_mm_embeds=True, object_key_prefix="mm-run")
    assert enabled.enabled
    assert hash_config(enabled) == hash_config(default)


def test_mm_embeds_key_helpers_and_split():
    with pytest.raises(ValueError, match="non-empty"):
        aux_mm_embeds_key("job", "s1", "")
    mm_key = aux_mm_embeds_key("job", "g/1", "sha256:abc/123")
    assert is_mm_embeds_key(mm_key)
    tok_key = "job/g%2F1/deadbeef"
    assert not is_mm_embeds_key(tok_key)
    toks, mms = split_aux_objects([(tok_key, 0, 16), (mm_key, 4, 20)])
    assert toks == [(tok_key, 0, 16)]
    assert mms == [(mm_key, 4, 20)]


def test_grpo_group16_mm_embeds_dedup_and_bit_exact():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    img_hash = "sha256:grpo-shared-img-0"
    img_tensor = torch.randn(16, 32, dtype=torch.bfloat16)
    encoder_outputs = {img_hash: img_tensor}

    try:
        reqs = {
            f"req-{i}": _fake_mm_request(f"req-{i}", [(img_hash, 4, 16)])
            for i in range(16)
        }
        sched_out = SimpleNamespace(
            num_scheduled_tokens={rid: 64 for rid in reqs}
        )
        meta = sched.build_connector_meta(sched_out, reqs)
        assert meta.object_mm_writes is not None
        assert sum(len(v) for v in meta.object_mm_writes.values()) == 1

        worker.begin_step(meta)
        worker.copy_aux_mm_embeds(encoder_outputs)
        wait_for_writer(worker._writer)

        expected_key = aux_mm_embeds_key("job", "grp-1", img_hash)
        assert store.put_counts[expected_key] == 1

        listings = []
        for req in reqs.values():
            sched.request_finished(req)
            assert req.aux_objects == [(expected_key, 4, 20)]
            listings.append(req.aux_objects)

        batch_out = read_aux_mm_embeds_batch(store, listings)
        assert len(batch_out) == 16
        assert store.get_counts[expected_key] == 1
        for seq_items in batch_out:
            assert len(seq_items) == 1
            mm_hash, start, end, restored = seq_items[0]
            assert (mm_hash, start, end) == (img_hash, 4, 20)
            assert restored.dtype == torch.bfloat16
            assert torch.equal(restored, img_tensor)
            assert float((restored.float() - img_tensor.float()).abs().max()) == 0.0
    finally:
        worker.close()


def test_multi_turn_agent_incremental_mm_embeds():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    imgs = {
        "img-a": torch.randn(8, 16, dtype=torch.float16),
        "img-b": torch.randn(12, 16, dtype=torch.float16),
        "img-c": torch.randn(6, 16, dtype=torch.float16),
    }

    try:
        turns = [
            ("turn-1", [("img-a", 0, 8)]),
            ("turn-2", [("img-a", 0, 8), ("img-b", 16, 12)]),
            ("turn-3", [("img-a", 0, 8), ("img-b", 16, 12), ("img-c", 36, 6)]),
        ]
        total_scheduled_writes = 0
        last_req = None
        for req_id, specs in turns:
            req = _fake_mm_request(req_id, specs, cache_salt="agent-conv-1")
            meta = sched.build_connector_meta(
                SimpleNamespace(num_scheduled_tokens={req_id: 64}), {req_id: req}
            )
            assert meta.object_mm_writes is not None
            total_scheduled_writes += sum(
                len(v) for v in meta.object_mm_writes.values()
            )
            worker.begin_step(meta)
            worker.copy_aux_mm_embeds(imgs)
            wait_for_writer(worker._writer)
            sched.request_finished(req)
            last_req = req

        assert total_scheduled_writes == 3
        assert sum(store.put_counts.values()) == 3
        assert last_req is not None and last_req.aux_objects is not None
        restored = read_aux_mm_embeds(store, last_req.aux_objects)
        assert [h for h, _, _, _ in restored] == ["img-a", "img-b", "img-c"]
        for mm_hash, _, _, tensor in restored:
            assert torch.equal(tensor, imgs[mm_hash])
    finally:
        worker.close()


def test_cross_cache_salt_isolation():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    img_hash = "sha256:shared-content"
    img_a = torch.ones(8, 16, dtype=torch.bfloat16)
    img_b = torch.full((8, 16), 2.0, dtype=torch.bfloat16)

    try:
        req_a = _fake_mm_request("req-a", [(img_hash, 0, 8)], cache_salt="salt-a")
        meta_a = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"req-a": 32}), {"req-a": req_a}
        )
        worker.begin_step(meta_a)
        worker.copy_aux_mm_embeds({img_hash: img_a})
        wait_for_writer(worker._writer)
        sched.request_finished(req_a)

        req_b = _fake_mm_request("req-b", [(img_hash, 0, 8)], cache_salt="salt-b")
        meta_b = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"req-b": 32}), {"req-b": req_b}
        )
        worker.begin_step(meta_b)
        worker.copy_aux_mm_embeds({img_hash: img_b})
        wait_for_writer(worker._writer)
        sched.request_finished(req_b)

        key_a = aux_mm_embeds_key("job", "salt-a", img_hash)
        key_b = aux_mm_embeds_key("job", "salt-b", img_hash)
        assert key_a != key_b
        assert store.put_counts[key_a] == 1
        assert store.put_counts[key_b] == 1

        store.remove_prefix(aux_salt_prefix("job", "salt-a"))
        assert store.get(key_a) is None
        out_b = read_aux_mm_embeds(store, req_b.aux_objects)
        assert torch.equal(out_b[0][3], img_b)
    finally:
        worker.close()


def test_cross_replica_store_dedup_and_metrics():
    reset_aux_output_metrics()
    store = _CountingObjectStore(support_exists=True)
    key = aux_mm_embeds_key("job", "pd-group", "sha256:pd-img")
    payload = torch.randn(8, 16, dtype=torch.bfloat16).view(torch.int16).numpy()
    meta = {f"{MM_EMBEDS_FIELD}_dtype": "bfloat16", "mm_hash": "sha256:pd-img"}

    w1 = AuxObjectWriter(store, timeout_s=5.0, dedup_existing=True)
    w2 = AuxObjectWriter(store, timeout_s=5.0, dedup_existing=True)
    try:
        w1.put([(key, {MM_EMBEDS_FIELD: payload}, meta)])
        wait_for_writer(w1)
        assert store.put_counts[key] == 1

        w2.put([(key, {MM_EMBEDS_FIELD: payload}, meta)])
        wait_for_writer(w2)
        assert store.put_counts[key] == 1
        metrics = get_aux_output_metrics()
        assert metrics["aux_dedup_hit_ratio"] == pytest.approx(0.5)
    finally:
        w1.close()
        w2.close()


def test_mm_embeds_refcount_protection_and_chaos_rounds():
    store = _CountingObjectStore()
    prompt_key = aux_mm_embeds_key("job", "grp-rc", "sha256:prompt-img")
    branch_key = aux_mm_embeds_key("job", "grp-rc", "sha256:turn2-img")

    round_counts: list[int] = []
    for _ in range(5):
        store.objects[prompt_key] = b"prompt-bytes"
        store.objects[branch_key] = b"branch-bytes"
        releaser = AuxSampleReleaser(
            store, "job", "grp-rc", num_samples=16, num_shared_tokens=32
        )
        for i in range(16):
            objs = [(prompt_key, 0, 16)]
            if i < 4:
                objs.append((branch_key, 48, 64))
            releaser.add(i, objs)

        assert releaser.refcount(branch_key) == 4
        for i in range(3):
            releaser.release(i)
            assert store.objects.get(branch_key) == b"branch-bytes"
            assert store.objects.get(prompt_key) == b"prompt-bytes"
        assert releaser.refcount(branch_key) == 1
        releaser.release(3)
        assert branch_key not in store.objects
        assert prompt_key in store.objects

        for i in range(4, 15):
            releaser.release(i)
            assert prompt_key in store.objects
        releaser.release(15)
        assert len(store.objects) == 0
        round_counts.append(len(store.objects))

    assert round_counts[-1] - round_counts[1] == 0


def test_mm_embeds_drop_and_rewrite_recovery():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    img_hash = "sha256:recoverable"
    img_tensor = torch.randn(4, 8, dtype=torch.float32)
    key = aux_mm_embeds_key("job", "grp-1", img_hash)

    try:
        r1 = _fake_mm_request("r1", [(img_hash, 0, 4)])
        m1 = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r1": 16}), {"r1": r1}
        )
        worker.begin_step(m1)
        worker.copy_aux_mm_embeds({img_hash: img_tensor})
        wait_for_writer(worker._writer)
        assert store.put_counts[key] == 1

        # Simulate writer drop propagation back to scheduler and worker.
        with worker._writer._cond:
            worker._writer._dropped.append(key)
        dropped = worker.take_dropped_objects()
        assert dropped == [key]
        sched.objects_dropped(dropped)

        r2 = _fake_mm_request("r2", [(img_hash, 0, 4)])
        m2 = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r2": 16}), {"r2": r2}
        )
        assert m2.object_mm_writes == {"r2": [(key, img_hash)]}
        worker.begin_step(m2)
        worker.copy_aux_mm_embeds({img_hash: img_tensor})
        wait_for_writer(worker._writer)
        assert store.put_counts[key] == 2
    finally:
        worker.close()


def test_mm_embeds_pp_gt_1_rejected():
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate", is_moe=False),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            prefill_context_parallel_size=1,
            distributed_executor_backend="mp",
        ),
        aux_output_config=AuxOutputConfig(
            enable_return_mm_embeds=True, object_key_prefix="mm-pp"
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="pipeline parallelism"):
        VllmConfig._verify_aux_output_compatibility(cfg)

    cfg.parallel_config.pipeline_parallel_size = 1
    VllmConfig._verify_aux_output_compatibility(cfg)


def test_mm_embeds_non_contiguous_bfloat16_slice():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    img_hash = "sha256:non-contig"
    base = torch.randn(16, 16, dtype=torch.bfloat16)
    sliced = base.transpose(0, 1)[::2]
    assert not sliced.is_contiguous()

    try:
        req = _fake_mm_request("r-nc", [(img_hash, 0, 8)])
        meta = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r-nc": 32}), {"r-nc": req}
        )
        worker.begin_step(meta)
        worker.copy_aux_mm_embeds({img_hash: sliced})
        wait_for_writer(worker._writer)
        sched.request_finished(req)
        restored = read_aux_mm_embeds(store, req.aux_objects)
        assert restored[0][3].dtype == torch.bfloat16
        assert torch.equal(restored[0][3], sliced.contiguous())
    finally:
        worker.close()


def test_mm_embeds_abort_before_encoder_rolls_back_and_cleans_pending():
    store = _CountingObjectStore()
    sched = ObjectAuxOutputSchedulerConnector(
        _fake_kv_cache_manager(), "job", enable_mm_embeds=True
    )
    worker = _make_worker(store)
    img_hash = "sha256:aborted-before-enc"
    img_tensor = torch.randn(8, 16, dtype=torch.bfloat16)
    key = aux_mm_embeds_key("job", "grp-1", img_hash)

    try:
        r1 = _fake_mm_request("r1", [(img_hash, 0, 8)])
        r1.num_computed_tokens = 0
        r1.status = RequestStatus.FINISHED_ABORTED
        m1 = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r1": 16}), {"r1": r1}
        )
        worker.begin_step(m1)
        assert "r1" in worker._pending_mm_writes

        # Abort r1 before copy_aux_mm_embeds runs.
        sched.request_finished(r1)
        assert r1.aux_objects is None
        m_fin = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={}), {}
        )
        worker.begin_step(m_fin)
        assert worker._pending_mm_writes == {}

        # Next request with the same mm_hash must schedule and write it cleanly.
        r2 = _fake_mm_request("r2", [(img_hash, 0, 8)])
        m2 = sched.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={"r2": 32}), {"r2": r2}
        )
        assert m2.object_mm_writes == {"r2": [(key, img_hash)]}
        worker.begin_step(m2)
        worker.copy_aux_mm_embeds({img_hash: img_tensor})
        wait_for_writer(worker._writer)
        sched.request_finished(r2)
        assert store.put_counts[key] == 1
        assert r2.aux_objects == [(key, 0, 8)]
        restored = read_aux_mm_embeds(store, r2.aux_objects)
        assert torch.equal(restored[0][3], img_tensor)
    finally:
        worker.close()
