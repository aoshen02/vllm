# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encoder outputs delivered as shared aux objects."""

import hashlib
import threading
import warnings
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.numpy import save

from tests.distributed.aux_output_connector.utils import fake_store, wait_for_writer
from tests.v1.core.test_aux_objects import (
    _BLOCK,
    _PREFIX,
    _Engine,
)
from tests.v1.core.utils import EOS_TOKEN_ID
from vllm.config import AuxOutputConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    ObjectAuxOutputSchedulerConnector,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    AuxSampleReleaser,
    aux_object_cache_salt,
    aux_salt_dir,
    is_mm_embeds_key,
    mm_embeds_fields,
    read_aux_mm_embeds,
    read_aux_mm_embeds_batch,
)
from vllm.distributed.aux_output_connector.worker import (
    ObjectAuxOutputWorkerConnector,
    _HostArrayPool,
    _MmEmbeds,
    copy_aux_mm_embeds,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

_SALT = "group-0"


def _embeds(identifier: str, num_embeds: int, dim: int = 16) -> torch.Tensor:
    seed = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_embeds, dim, generator=generator).to(torch.bfloat16)


def _key(identifier: str, salt: str | None = _SALT) -> str:
    return f"{_PREFIX}/{aux_salt_dir(salt)}/mm-{identifier}"


def _equal_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _mm_request(
    request_id: str,
    prompt: list[int],
    items: list[tuple[str, int, int]],
    max_tokens: int = 3,
    *,
    salt: str | None = _SALT,
    prompt_start: int = 0,
) -> Request:
    init_none_hash(sha256)
    params = SamplingParams(
        max_tokens=max_tokens,
        ignore_eos=True,
        routed_experts_prompt_start=prompt_start,
    )
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=params,
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=PlaceholderRange(offset=offset, length=length),
                identifier=identifier,
                modality="image",
            )
            for identifier, offset, length in items
        ],
        cache_salt=aux_object_cache_salt(_PREFIX, salt),
        block_hasher=get_request_block_hasher(_BLOCK, sha256, 0),
    )


class _MmEngine(_Engine):
    """Aux-objects harness with encoder outputs populated in encoder_cache."""

    def __init__(
        self, mm_embeds: bool = True, token_outputs: bool = True, **kwargs: Any
    ) -> None:
        super().__init__(model="llava-hf/llava-1.5-7b-hf", **kwargs)
        manager = self.scheduler.kv_cache_manager
        self.connector = ObjectAuxOutputSchedulerConnector(
            manager, _PREFIX, mm_embeds=mm_embeds, token_outputs=token_outputs
        )
        self.scheduler.aux_output_connector = self.connector
        self._token_outputs = token_outputs
        if not token_outputs:
            self.worker._return_hidden_states = False
        if mm_embeds:
            self.worker._mm = _MmEmbeds()
        self.encoder_cache = SimpleNamespace(encoder_outputs={})
        self.mm_writes: list[list[tuple[str, str]]] = []
        prepare_output = self.worker.prepare_output

        def copy_then_prepare(input_batch, hidden_states=None):
            copy_aux_mm_embeds(self.worker, self.encoder_cache)  # type: ignore[arg-type]
            if not self._token_outputs:
                saved = self.worker._capturer
                self.worker._capturer = None
                try:
                    return prepare_output(input_batch, hidden_states=hidden_states)
                finally:
                    self.worker._capturer = saved
            return prepare_output(input_batch, hidden_states=hidden_states)

        self.worker.prepare_output = copy_then_prepare  # type: ignore[method-assign]

    def add(self, request: Request) -> Request:
        for feature in request.mm_features:
            pos = feature.mm_position
            self.encoder_cache.encoder_outputs.setdefault(
                feature.identifier, _embeds(feature.identifier, pos.length)
            )
        self.scheduler.add_request(request)
        return request

    def schedule(self):
        out = super().schedule()
        meta = out.aux_output_connector_metadata
        self.mm_writes.append(list(meta.mm_embed_writes or ()))
        return out

    def mm_listing(self, req_id: str) -> list[tuple[str, int, int]]:
        return [
            entry
            for entry in (self.listings.get(req_id) or ())
            if is_mm_embeds_key(entry[0])
        ]

    def close(self) -> None:
        self.worker.close()


def test_mm_embeds_written_once_per_salt_and_batch_read_bit_exact():
    engine = _MmEngine()
    prompt = list(range(64))
    engine.add(_mm_request("a", prompt, [("img0", 8, 16), ("img1", 32, 16)]))
    engine.run()
    engine.add(_mm_request("b", prompt, [("img0", 8, 16), ("img1", 32, 16)]))
    engine.run()
    engine.pause()

    assert engine.mm_listing("a") == [(_key("img0"), 8, 24), (_key("img1"), 32, 48)]
    assert engine.mm_listing("b") == engine.mm_listing("a")
    # Written only once across both sibling requests sharing the salt.
    all_writes = [k for step in engine.mm_writes for k, _ in step]
    assert all_writes.count(_key("img0")) == 1
    assert all_writes.count(_key("img1")) == 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = read_aux_mm_embeds_batch(
            engine.store, [_key("img0"), _key("img1")], timeout_s=0
        )
    assert not any("not writable" in str(w.message) for w in caught)
    assert _equal_bits(batch[0], engine.encoder_cache.encoder_outputs["img0"])
    assert _equal_bits(batch[1], engine.encoder_cache.encoder_outputs["img1"])
    engine.close()


def test_mm_embeds_prompt_start_skips_earlier_items_on_write_and_listing():
    engine = _MmEngine()
    engine.add(
        _mm_request(
            "a",
            list(range(96)),
            [("old_img", 8, 16), ("new_img", 48, 16)],
            prompt_start=32,
        )
    )
    engine.run()
    engine.pause()

    # old_img ends at 24 <= prompt_start (32): neither written nor listed!
    all_writes = [k for step in engine.mm_writes for k, _ in step]
    assert _key("old_img") not in all_writes
    assert _key("new_img") in all_writes
    assert engine.mm_listing("a") == [(_key("new_img"), 48, 64)]
    assert _key("old_img") not in engine.client.objects
    assert _equal_bits(
        read_aux_mm_embeds(engine.store, _key("new_img"), timeout_s=0),
        engine.encoder_cache.encoder_outputs["new_img"],
    )
    engine.close()


def test_mm_embeds_dropped_item_is_rewritten():
    engine = _MmEngine()
    first = engine.add(_mm_request("a", list(range(64)), [("img0", 8, 16)]))
    engine.run()
    block_keys = [
        f"{_PREFIX}/{aux_salt_dir(_SALT)}/{h.hex()}" for h in first.block_hashes
    ]
    engine.connector.objects_dropped([_key("img0"), *block_keys])
    engine.add(_mm_request("b", list(range(64)), [("img0", 8, 16)]))
    engine.run()
    engine.pause()

    all_writes = [k for step in engine.mm_writes for k, _ in step]
    assert all_writes.count(_key("img0")) == 2
    assert engine.mm_listing("b") == [(_key("img0"), 8, 24)]
    engine.close()


def test_mm_embeds_identifier_not_key_segment_is_hashed():
    engine = _MmEngine()
    identifier = "user/tile 1"
    engine.add(_mm_request("a", list(range(64)), [(identifier, 8, 16)]))
    engine.run()
    engine.pause()

    expected_key = _key(hashlib.sha256(identifier.encode()).hexdigest())
    assert engine.mm_listing("a") == [(expected_key, 8, 24)]
    assert _equal_bits(
        read_aux_mm_embeds(engine.store, expected_key, timeout_s=0),
        engine.encoder_cache.encoder_outputs[identifier],
    )
    engine.close()


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=str
)
def test_mm_embeds_legacy_and_checksummed_read_keep_exact_bits(dtype):
    _, store = fake_store()
    embeds = torch.randn(16, 32).to(dtype)
    # Legacy metadata-free object (599b463f4a format) still reads cleanly.
    store.put_batch(["k/g/mm-legacy"], [save(mm_embeds_fields(embeds))])
    read = read_aux_mm_embeds(store, "k/g/mm-legacy", timeout_s=0)
    assert _equal_bits(read, embeds)


def test_mm_embeds_aux_sample_releaser_protects_shared_items_until_closure():
    client, store = fake_store()
    mm_entry = (_key("shared_img"), 8, 24)
    tail0 = (f"{_PREFIX}/{aux_salt_dir(_SALT)}/tail-0", 32, 48)
    tail1 = (f"{_PREFIX}/{aux_salt_dir(_SALT)}/tail-1", 32, 48)
    store.put_batch([mm_entry[0], tail0[0], tail1[0]], [b"m", b"0", b"1"])

    releaser = AuxSampleReleaser(
        store, _PREFIX, _SALT, num_samples=2, num_shared_tokens=0
    )
    releaser.add(0, [mm_entry, tail0])
    releaser.release(0)
    # Private tail0 reclaimed immediately, shared mm- object preserved until sample 1!
    assert tail0[0] not in client.objects
    assert mm_entry[0] in client.objects

    releaser.add(1, [mm_entry, tail1])
    releaser.release(1)
    assert not client.objects


def test_worker_writes_leftover_mm_copies_on_next_begin_step():
    client, store = fake_store()
    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._writer = AuxObjectWriter(store, timeout_s=60.0)
    worker._mm_writer = None
    worker._mm = _MmEmbeds()
    worker._runs = {}
    worker._generation = 0
    worker._pending_outputs = []
    worker._array_pool = _HostArrayPool()
    worker._pending_recycle = []
    worker._copy_pool = None
    worker._lock = threading.Lock()

    def meta(writes):
        return AuxOutputConnectorMetadata(0, {}, {}, (), mm_embed_writes=writes)

    embeds = _embeds("img0", 8, dim=32)
    worker.begin_step(meta([("k/g/mm-img0", "img0")]))
    copy_aux_mm_embeds(worker, SimpleNamespace(encoder_outputs={"img0": embeds}))  # type: ignore[arg-type]
    assert not client.objects
    worker.begin_step(meta(None))
    wait_for_writer(worker._writer)

    assert _equal_bits(read_aux_mm_embeds(store, "k/g/mm-img0", timeout_s=0), embeds)
    worker._writer.close()


def test_mm_embeds_config_works_standalone_and_with_hidden_states():
    # Standalone MM embeds (e.g. dense VLM) requires only object_key_prefix.
    cfg = AuxOutputConfig(enable_return_mm_embeds=True, object_key_prefix="run")
    assert cfg.enabled is True
    # Combined with hidden_states (no routed_experts required).
    cfg2 = AuxOutputConfig(
        enable_return_hidden_states=True,
        enable_return_mm_embeds=True,
        object_key_prefix="run",
    )
    assert cfg2.enabled is True
    with pytest.raises(ValueError, match="enable_return_mm_embeds requires"):
        AuxOutputConfig(enable_return_mm_embeds=True)


def test_mm_embeds_standalone_without_token_outputs():
    engine = _MmEngine(mm_embeds=True, token_outputs=False)
    prompt = list(range(64))
    engine.add(_mm_request("a", prompt, [("img0", 8, 16), ("img1", 32, 16)]))
    engine.run()
    # Second identical request hits prefix cache and still lists mm objects.
    engine.add(_mm_request("b", prompt, [("img0", 8, 16), ("img1", 32, 16)]))
    engine.run()
    engine.pause()

    expected = [(_key("img0"), 8, 24), (_key("img1"), 32, 48)]
    assert engine.listings["a"] == expected
    assert engine.listings["b"] == expected
    assert all(is_mm_embeds_key(k) for k in engine.client.objects)
    assert len(engine.client.objects) == 2

    loaded = read_aux_mm_embeds_batch(
        engine.store, [k for k, _, _ in expected], timeout_s=0
    )
    assert _equal_bits(loaded[0], _embeds("img0", 16))
    assert _equal_bits(loaded[1], _embeds("img1", 16))
    engine.close()


def test_chaos_pp_gt_1_abnormal_exit_unregisters_mr_slabs_and_closes_mm_writer():
    import ctypes

    from vllm.distributed.aux_output_connector.object_store import (
        MooncakeAuxObjectStore,
    )

    class _TrackingMRNative:
        def __init__(self) -> None:
            self.registered: dict[int, int] = {}
            self.closed = False

        def register_buffer(self, ptr: int, size: int) -> int:
            self.registered[ptr] = size
            return 0

        def unregister_buffer(self, ptr: int) -> int:
            self.registered.pop(ptr, None)
            return 0

        def batch_put_from(
            self, keys: list[str], ptrs: list[int], sizes: list[int], _cfg
        ) -> list[int]:
            for p, sz in zip(ptrs, sizes, strict=True):
                _ = ctypes.string_at(p, sz)
            return [0] * len(keys)

        def close(self) -> None:
            self.closed = True

    class _ExplodingWriter:
        def close(self) -> None:
            raise RuntimeError("simulated PP>1 abnormal rank crash")

    native = _TrackingMRNative()
    mm_store = MooncakeAuxObjectStore(native, replicate_config=object())
    mm_store._accepts_buffer_view = True
    mm_store._supports_mr_put = True
    # Pre-register both write and mm MR slabs to simulate mid-flight PP>1 rank
    assert mm_store.acquire_mr_slab(100, 1024 * 1024) is not None
    assert mm_store.acquire_mr_slab(101, 1024 * 1024) is not None
    assert len(native.registered) == 2

    worker = object.__new__(ObjectAuxOutputWorkerConnector)
    worker._writer = _ExplodingWriter()  # type: ignore[assignment]
    worker._mm_writer = AuxObjectWriter(mm_store, timeout_s=5.0)
    worker._mm = _MmEmbeds(max_concurrent_batches=2, mr_store=mm_store)
    worker._copy_pool = None
    worker._array_pool = _HostArrayPool()
    worker._pending_recycle = []
    worker._lock = threading.Lock()

    cleanup = worker._close_output_storage()
    with pytest.raises(RuntimeError, match="simulated PP>1 abnormal rank crash"):
        cleanup.close()
    # Even if primary writer explodes on PP>1 teardown, _mm_writer & MR slabs close!
    assert native.closed is True
    assert len(native.registered) == 0
