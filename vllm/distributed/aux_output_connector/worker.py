# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side auxiliary-output data plane."""

from __future__ import annotations

import queue
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxObject,
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
    object_put_timeout_s,
    retained_objects,
)
from vllm.distributed.aux_output_connector.object_store import (
    _PREFRAMED_HEADER_RESERVE,
    AuxObjects,
    AuxObjectWriter,
    PreframedAuxObject,
    create_aux_object_store,
    mm_embeds_fields,
)
from vllm.distributed.aux_output_connector.routed_experts import (
    RoutedExpertsBuffer,
    materialize_routed_experts,
    publish_routed_experts,
    routed_experts_keys,
)
from vllm.distributed.aux_output_connector.store import (
    BackgroundBlockObjectStore,
    BlockObjectStore,
)
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    _get_routed_experts_shape,
    bind_routed_experts_capturer,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv, round_up

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache


_COPY_POOL_MIN_ITEMS = 4
_COPY_POOL_MIN_BYTES = 4 * 1024 * 1024
_COPY_POOL_WORKERS = 4
_DEFAULT_ARRAY_POOL_MAX_BYTES = 256 * 1024 * 1024


_MR_ARENA_CHUNK_BYTES = 64 * 1024 * 1024


class _HostArrayPool:
    """Bounded pool of pre-faulted NumPy host arrays to eliminate per-block
    glibc `mmap`/`munmap` page faults and TLB shootdowns on the step hot path.

    When bound to an RDMA MR-capable store (`bind_mr_store`), new block arrays
    are carved from pre-registered RDMA MR arena slabs so `AuxObjectWriter`
    can transmit multi-field objects via zero-host-memcpy hardware
    scatter-gather (`batch_put_from_multi_buffers`)."""

    def __init__(self, max_bytes: int = _DEFAULT_ARRAY_POOL_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._lock = Lock()
        self._free: dict[tuple[tuple[int, ...], np.dtype[Any]], deque[np.ndarray]] = {}
        self._cached_bytes = 0
        self._mr_store: Any = None
        self._mr_slabs: list[np.ndarray] = []
        self._mr_base_ids: set[int] = set()
        self._mr_slab_cursor: int = 0
        self._mr_total_bytes: int = 0

    def bind_mr_store(self, mr_store: Any) -> None:
        """Bind an RDMA MR store so pooled blocks live natively inside
        registered RDMA MR memory (transparent no-op for non-MR stores)."""
        if mr_store is None or not getattr(mr_store, "_supports_mr_multi_put", False):
            return
        if not callable(getattr(mr_store, "register_mr_slab", None)):
            return
        with self._lock:
            self._mr_store = mr_store
            # Drop any previously cached non-MR arrays so future acquires draw
            # from registered MR arena slabs.
            self._free.clear()
            self._cached_bytes = 0

    def _alloc_from_mr_locked(
        self, shape: tuple[int, ...], dtype: np.dtype[Any]
    ) -> np.ndarray | None:
        if self._mr_store is None:
            return None
        count = 1
        for d in shape:
            count *= d
        nbytes = count * dtype.itemsize
        if nbytes == 0:
            return None
        aligned_need = (nbytes + 63) & ~63
        if not self._mr_slabs or (
            self._mr_slab_cursor + aligned_need > self._mr_slabs[-1].size
        ):
            chunk_bytes = max(_MR_ARENA_CHUNK_BYTES, aligned_need)
            if self._mr_total_bytes + chunk_bytes > max(
                self._max_bytes * 2, chunk_bytes
            ):
                return None
            slab_pair = self._mr_store.register_mr_slab(chunk_bytes)
            if slab_pair is None:
                self._mr_store = None
                return None
            slab_arr = slab_pair[0]
            self._mr_slabs.append(slab_arr)
            self._mr_base_ids.add(id(slab_arr))
            self._mr_slab_cursor = 0
            self._mr_total_bytes += slab_arr.size
        slab_arr = self._mr_slabs[-1]
        off = self._mr_slab_cursor
        self._mr_slab_cursor = off + aligned_need
        return np.frombuffer(slab_arr, dtype=dtype, count=count, offset=off).reshape(
            shape
        )

    def acquire(self, shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        dt = np.dtype(dtype)
        key = (shape, dt)
        with self._lock:
            bucket = self._free.get(key)
            if bucket:
                arr = bucket.pop()
                self._cached_bytes -= arr.nbytes
                return arr
            mr_arr = self._alloc_from_mr_locked(shape, dt)
            if mr_arr is not None:
                return mr_arr
        return np.empty(shape, dtype=dt)

    def release(self, arrays: Iterable[np.ndarray]) -> None:
        with self._lock:
            for arr in arrays:
                if not arr.flags["C_CONTIGUOUS"]:
                    continue
                if arr.base is not None and id(arr.base) not in self._mr_base_ids:
                    continue
                nbytes = arr.nbytes
                if (
                    id(arr.base) not in self._mr_base_ids
                    and self._cached_bytes + nbytes > self._max_bytes
                ):
                    continue
                key = (arr.shape, arr.dtype)
                bucket = self._free.get(key)
                if bucket is None:
                    bucket = deque()
                    self._free[key] = bucket
                bucket.append(arr)
                self._cached_bytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._cached_bytes = 0
            self._mr_slabs.clear()
            self._mr_base_ids.clear()
            self._mr_slab_cursor = 0
            self._mr_total_bytes = 0
            self._mr_store = None


@dataclass(slots=True)
class _ObjectRun:
    """Rows a request computed since it was last scheduled, with the token id
    each row was computed for, by KV block, and the objects still to write
    from them. A block a step computes whole is a view of that step's rows;
    a block computed over several steps is filled in place in its own
    buffer. Positions computed again, after a failed KV load, go to copies of
    their blocks: the writer may still read objects taken from them. Runs
    start on a block boundary, or after a remote prefill's tail; a tail object
    may start inside a block and span blocks."""

    block_size: int
    min_keep_start: int = 0
    array_pool: _HostArrayPool | None = None
    end: int = -1
    # Block -> field name -> array (including "token_ids").
    blocks: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    writes: list[AuxObject] = field(default_factory=list)
    extra_metadata: dict[str, str] = field(default_factory=dict)

    def advance(
        self,
        token_start: int,
        num_rows: int,
        extra_metadata: dict[str, str] | None = None,
    ) -> None:
        """Advance the run cursor over positions strictly below `min_keep_start`
        without copying row payloads."""
        if extra_metadata:
            self.extra_metadata.update(extra_metadata)
        if 0 <= self.end < token_start:
            token_start = self.end
        self.end = token_start + num_rows

    def add(
        self,
        token_start: int,
        fields: dict[str, np.ndarray],
        extra_metadata: dict[str, str] | None = None,
        *,
        pending_copies: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        if extra_metadata:
            self.extra_metadata.update(extra_metadata)
        num_rows = len(fields["token_ids"])
        if 0 <= self.end < token_start:
            # A step scheduled while drafts were in flight starts after the
            # ones rejected: its rows follow those kept.
            token_start = self.end
        size = self.block_size
        if token_start < self.end:
            for block in range(token_start // size, cdiv(self.end, size)):
                if (buffer := self.blocks.get(block)) is not None:
                    self.blocks[block] = {k: v.copy() for k, v in buffer.items()}
        position = token_start
        self.end = end = token_start + num_rows
        if position < self.min_keep_start:
            position = min(end, self.min_keep_start)
        pool = self.array_pool
        while position < end:
            block, offset = divmod(position, size)
            stop = min(end, position - offset + size)
            parts = {
                name: array[position - token_start : stop - token_start]
                for name, array in fields.items()
            }
            count = stop - position
            position = stop
            if count == size:
                # Copy out of the ring-buffered pinned D2H slab so future steps
                # can safely reuse the slab while this block awaits flush.
                if pool is not None:
                    block_dict: dict[str, np.ndarray] = {}
                    for name, part in parts.items():
                        dst = pool.acquire(part.shape, part.dtype)
                        block_dict[name] = dst
                        if pending_copies is not None:
                            pending_copies.append((dst, part))
                        else:
                            np.copyto(dst, part)
                    self.blocks[block] = block_dict
                else:
                    self.blocks[block] = {
                        name: part.copy() for name, part in parts.items()
                    }
                continue
            if (buffer := self.blocks.get(block)) is None:
                buffer = self.blocks[block] = {
                    name: (
                        pool.acquire((size, *part.shape[1:]), part.dtype)
                        if pool is not None
                        else np.empty((size, *part.shape[1:]), part.dtype)
                    )
                    for name, part in parts.items()
                }
            for name, part in parts.items():
                buffer[name][offset : offset + count] = part

    def take_ready(self, *, recyclable: list[np.ndarray] | None = None) -> AuxObjects:
        """Objects whose rows are all here. Later writes start at or after
        the start of the last one, so earlier blocks are dropped."""
        if not self.writes:
            return []
        ready = [write for write in self.writes if write[2] <= self.end]
        if not ready:
            return []
        self.writes = [write for write in self.writes if write[2] > self.end]
        size = self.block_size
        objects = [
            (
                key,
                self._fields(start, end),
                {"start": str(start), **self.extra_metadata},
            )
            for key, start, end in ready
        ]
        keep = min(
            (start for _, start, _ in self.writes),
            default=max(start for _, start, _ in ready),
        )
        for block in [block for block in self.blocks if block < keep // size]:
            evicted = self.blocks.pop(block)
            if recyclable is not None and self.array_pool is not None:
                recyclable.extend(evicted.values())
        return objects

    def _fields(self, start: int, end: int) -> dict[str, np.ndarray]:
        size = self.block_size
        first, offset = divmod(start, size)
        if offset + end - start <= size:
            block = self.blocks[first]
            return {
                name: rows[offset : offset + end - start]
                for name, rows in block.items()
            }
        blocks = [self.blocks[block] for block in range(first, cdiv(end, size))]
        return {
            name: np.concatenate([b[name] for b in blocks])[
                offset : offset + end - start
            ]
            for name in blocks[0]
        }


PP_ROUTED_EXPERTS_KEY = "routed_experts"


def add_pp_routes_buffer(
    intermediate_tensors: IntermediateTensors,
    vllm_config: VllmConfig,
    max_num_tokens: int,
    device: torch.device,
) -> None:
    aux_cfg = getattr(vllm_config, "aux_output_config", None)
    if aux_cfg is not None and not getattr(
        aux_cfg, "enable_return_routed_experts", True
    ):
        return
    num_layers, _, num_experts_per_tok = _get_routed_experts_shape(vllm_config)
    intermediate_tensors[PP_ROUTED_EXPERTS_KEY] = torch.zeros(
        (max_num_tokens, num_layers, num_experts_per_tok),
        dtype=torch.int32,
        device=device,
    )


_MM_RAW_TORCH_DTYPES = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}


@dataclass(slots=True)
class _MmEmbedsStepCopy:
    """One step's multimodal encoder outputs staged on a reusable pinned host
    slab (or pre-framed directly inside a CUDA-pinned RDMA MR slab), ready once
    `event` completes."""

    items: list[tuple[str, str, np.ndarray]]
    event: torch.cuda.Event | None
    preframed: list[PreframedAuxObject] | None = None
    release_slot: Any = None

    def materialize(
        self,
        pool: _HostArrayPool,
        copy_fn: Any,
    ) -> tuple[AuxObjects, list[np.ndarray]]:
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        pending_copies: list[tuple[np.ndarray, np.ndarray]] = []
        for key, field_name, src in self.items:
            dst = pool.acquire(src.shape, src.dtype)
            recyclable.append(dst)
            pending_copies.append((dst, src))
            objects.append((key, {field_name: dst}, {}))
        copy_fn(pending_copies)
        self.items = []
        return objects, recyclable


_MM_MR_SLOT_BASE = 100


class _MmEmbeds:
    """Copies the encoder outputs a step consumes into a reusable pinned host
    slab ring on a side CUDA stream (zero per-item `cudaHostAlloc` stalls).
    When the backing store supports pre-registered RDMA MR slabs, GPU DMA
    writes directly into a CUDA-pinned MR slab with `_PREFRAMED_HEADER_RESERVE`
    bytes ahead of each tensor for 1-copy GPU -> MR -> NIC delivery."""

    def __init__(
        self, max_concurrent_batches: int = 3, *, mr_store: Any = None
    ) -> None:
        self.writes: list[tuple[str, str]] = []
        self.copies: list[_MmEmbedsStepCopy] = []
        self._stream: torch.cuda.Stream | None = None
        n_slots = max(max_concurrent_batches, 2)
        self._pinned_slabs: list[torch.Tensor | None] = [None] * n_slots
        self._slot_cursor = 0
        self._mr_store = mr_store
        self._free_mr_slots: queue.Queue[int] | None = None
        if mr_store is not None and getattr(mr_store, "_supports_mr_put", False):
            self._free_mr_slots = queue.Queue()
            for i in range(n_slots):
                self._free_mr_slots.put(_MM_MR_SLOT_BASE + i)

    def take_copies(self) -> list[_MmEmbedsStepCopy]:
        copies, self.copies = self.copies, []
        return copies

    def begin_step(
        self, writes: list[tuple[str, str]] | None
    ) -> list[_MmEmbedsStepCopy]:
        leftover = self.take_copies()
        if writes:
            self.writes.extend(writes)
        return leftover

    def _acquire_pinned_slab(self, total_bytes: int) -> torch.Tensor:
        n_slots = len(self._pinned_slabs)
        slot = self._slot_cursor % n_slots
        self._slot_cursor = (slot + 1) % n_slots
        slab = self._pinned_slabs[slot]
        if slab is None or slab.numel() < total_bytes:
            alloc = max(total_bytes, slab.numel() * 2 if slab is not None else 0)
            slab = torch.empty((alloc,), dtype=torch.uint8, pin_memory=True)
            self._pinned_slabs[slot] = slab
        return slab

    def copy(self, encoder_outputs: dict[str, torch.Tensor]) -> None:
        if not self.writes:
            return
        writes, self.writes = self.writes, []
        cuda_items: list[tuple[str, torch.Tensor]] = []
        cpu_items: list[tuple[str, str, np.ndarray]] = []
        for key, identifier in writes:
            tensor = encoder_outputs.get(identifier)
            if tensor is None:
                logger.error(
                    "Encoder output %s of object %r is gone; not written.",
                    identifier,
                    key,
                )
                continue
            if tensor.is_cuda:
                cuda_items.append((key, tensor))
            else:
                fields = mm_embeds_fields(tensor.clone())
                ((field_name, arr),) = fields.items()
                cpu_items.append((key, field_name, arr))

        if cpu_items:
            self.copies.append(_MmEmbedsStepCopy(cpu_items, None))

        if not cuda_items:
            return

        # Fast 1-copy path: GPU DMA directly into a CUDA-pinned RDMA MR slab.
        if (
            self._free_mr_slots is not None
            and self._mr_store is not None
            and getattr(self._mr_store, "_supports_mr_put", False)
        ):
            payload_offsets: list[tuple[int, int]] = []
            cursor = 0
            for _, tensor in cuda_items:
                nbytes = tensor.numel() * tensor.element_size()
                payload_off = (cursor + _PREFRAMED_HEADER_RESERVE + 63) & ~63
                payload_offsets.append((payload_off, nbytes))
                cursor = (payload_off + nbytes + 63) & ~63
            slot = self._free_mr_slots.get()
            slab_triple = (
                self._mr_store.acquire_mr_tensor(slot, max(cursor, 64))
                if hasattr(self._mr_store, "acquire_mr_tensor")
                else None
            )
            if slab_triple is None:
                slab_pair = self._mr_store.acquire_mr_slab(
                    slot, max(cursor, 64), pin_cuda=True
                )
                if slab_pair is not None:
                    slab_triple = (
                        torch.from_numpy(slab_pair[0]),
                        slab_pair[0],
                        slab_pair[1],
                    )
            if slab_triple is not None:
                slab_tensor, slab_arr, slab_ptr = slab_triple
                device = cuda_items[0][1].device
                if self._stream is None:
                    self._stream = torch.cuda.Stream(device)
                stream = self._stream
                stream.wait_stream(torch.cuda.current_stream(device))
                preframed: list[PreframedAuxObject] = []
                with torch.cuda.stream(stream):
                    for (key, tensor), (off, nbytes) in zip(
                        cuda_items, payload_offsets, strict=True
                    ):
                        raw_dtype = _MM_RAW_TORCH_DTYPES[tensor.element_size()]
                        field_name = "mm_embeds." + str(tensor.dtype).removeprefix(
                            "torch."
                        )
                        src = tensor.contiguous().view(raw_dtype)
                        dst = (
                            slab_tensor[off : off + nbytes]
                            .view(raw_dtype)
                            .view(tensor.shape)
                        )
                        dst.copy_(src, non_blocking=True)
                        preframed.append(
                            PreframedAuxObject(
                                key=key,
                                field_name=field_name,
                                slab_arr=slab_arr,
                                slab_ptr=slab_ptr,
                                payload_offset=off,
                                shape=tuple(tensor.shape),
                                dtype=dst.numpy().dtype,
                                metadata={},
                            )
                        )
                    event = torch.cuda.Event()
                    event.record(stream)
                for _, tensor in cuda_items:
                    tensor.record_stream(stream)
                free_q = self._free_mr_slots
                self.copies.append(
                    _MmEmbedsStepCopy(
                        items=[],
                        event=event,
                        preframed=preframed,
                        release_slot=lambda s=slot, q=free_q: q.put(s),
                    )
                )
                return
            self._free_mr_slots.put(slot)

        # Fallback pinned slab ring when MR direct DMA is unavailable.
        aligned_offsets: list[tuple[int, int]] = []
        cursor = 0
        for _, tensor in cuda_items:
            nbytes = tensor.numel() * tensor.element_size()
            aligned_offsets.append((cursor, nbytes))
            cursor = (cursor + nbytes + 15) & ~15
        slab = self._acquire_pinned_slab(max(cursor, 16))
        device = cuda_items[0][1].device
        if self._stream is None:
            self._stream = torch.cuda.Stream(device)
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream(device))
        step_items: list[tuple[str, str, np.ndarray]] = []
        with torch.cuda.stream(stream):
            for (key, tensor), (off, nbytes) in zip(
                cuda_items, aligned_offsets, strict=True
            ):
                raw_dtype = _MM_RAW_TORCH_DTYPES[tensor.element_size()]
                field_name = "mm_embeds." + str(tensor.dtype).removeprefix("torch.")
                src = tensor.contiguous().view(raw_dtype)
                dst = slab[off : off + nbytes].view(raw_dtype).view(tensor.shape)
                dst.copy_(src, non_blocking=True)
                step_items.append((key, field_name, dst.numpy()))
            event = torch.cuda.Event()
            event.record(stream)
        for _, tensor in cuda_items:
            tensor.record_stream(stream)
        if step_items:
            self.copies.append(_MmEmbedsStepCopy(step_items, event))

    def clear(self) -> None:
        self.writes.clear()
        for step_copy in self.copies:
            if step_copy.release_slot is not None:
                step_copy.release_slot()
                step_copy.release_slot = None
        self.copies.clear()
        self._pinned_slabs = [None] * len(self._pinned_slabs)


def copy_aux_mm_embeds(
    connector: AuxOutputWorkerConnector | None,
    encoder_cache: EncoderCache | None,
) -> None:
    """Copy the encoder outputs this step writes as objects; call once the
    step's encoder outputs are in `encoder_cache`."""
    if connector is not None and connector._mm is not None:
        assert encoder_cache is not None
        connector._mm.copy(encoder_cache.encoder_outputs)


@dataclass(slots=True)
class _WorkerRequestState:
    aux_output_keys: list[str] = field(default_factory=list)
    pending_blocks: list[tuple[int, np.ndarray]] = field(default_factory=list)
    capture_cursor: int | None = None
    buffer_start: int = 0
    scheduled_cursor: int = 0
    emit_cursor: int = 0
    pending_outputs: int = 0
    # Terminal event received; teardown waits for in-flight step outputs.
    finished: bool = False


@dataclass(slots=True)
class PendingAuxOutput:
    """Own one step's auxiliary-output snapshot until its asynchronous copy is
    consumed."""

    connector: AuxOutputWorkerConnector
    request_ids: list[str]
    token_starts: np.ndarray
    query_start_loc: np.ndarray
    # GPU snapshots taken on the main stream.
    routed_experts_gpu: torch.Tensor | None
    hidden_states_gpu: torch.Tensor | None = None
    hidden_states_dtype: str | None = None
    # Filled by enqueue_cpu_copy on the output copy stream.
    routed_experts: np.ndarray | None = None
    hidden_states: np.ndarray | None = None
    num_sampled: np.ndarray | None = None
    num_rejected: np.ndarray | None = None
    # Object delivery: the run each request's rows go to.
    runs: dict[str, _ObjectRun] = field(default_factory=dict)
    # The step's input token ids, taken when it has runs, which bind them to
    # the rows they write.
    input_ids_gpu: torch.Tensor | None = None
    input_ids: np.ndarray | None = None
    # True when every request in this step lies strictly before its run's
    # `min_keep_start`, so GPU snapshots and PCIe D2H copies were skipped.
    capture_skipped: bool = False
    # Multimodal encoder-output copies captured on the side stream this step.
    mm_copies: list[_MmEmbedsStepCopy] = field(default_factory=list)

    def enqueue_cpu_copy(
        self, num_sampled: np.ndarray, num_rejected: np.ndarray
    ) -> None:
        """Enqueue asynchronous D2H copies into pinned host slabs; call on the
        output copy stream."""
        self.num_sampled = num_sampled
        self.num_rejected = num_rejected
        if self.capture_skipped:
            return
        slot = self.connector._next_d2h_slot()
        if self.routed_experts_gpu is not None:
            self.routed_experts = self.connector._copy_to_pinned_cpu(
                self.routed_experts_gpu, "routed_experts", slot
            )
        if self.hidden_states_gpu is not None:
            self.hidden_states = self.connector._copy_to_pinned_cpu(
                self.hidden_states_gpu, "hidden_states", slot
            )
        if self.input_ids_gpu is not None:
            self.input_ids = self.connector._copy_to_pinned_cpu(
                self.input_ids_gpu, "input_ids", slot
            )

    def process_output(self) -> dict[str, AuxRequestOutput]:
        return self.connector.process_output(self)

    def take_dropped_objects(self) -> list[str] | None:
        return self.connector.take_dropped_objects()

    def kept_rows(self) -> Iterator[tuple[str, int, int, int, np.ndarray]]:
        """Each request's first position and numbers of scheduled and sampled
        tokens, and the rows of the tokens it kept."""
        routed_experts = self.routed_experts
        assert routed_experts is not None, "auxiliary output CPU copy was not enqueued"
        for request_id, token_start, num_tokens, sampled, kept in self.kept_slices():
            # Copy out of the ring-buffered pinned D2H slab so inline outputs
            # returned to callers remain immutable across future steps.
            yield (
                request_id,
                token_start,
                num_tokens,
                sampled,
                routed_experts[kept].copy(),
            )

    def kept_slices(self) -> Iterator[tuple[str, int, int, int, slice]]:
        """As `kept_rows`, with the slice of the step's rows each request kept."""
        num_sampled = self.num_sampled
        num_rejected = self.num_rejected
        assert (
            (
                self.capture_skipped
                or self.routed_experts is not None
                or self.hidden_states is not None
            )
            and num_sampled is not None
            and num_rejected is not None
        ), "auxiliary output CPU copy was not enqueued"
        # Use the ModelRunner's actual batch boundaries rather than rebuilding them.
        query_start_loc = self.query_start_loc.tolist()
        for request_id, token_start, start, end, sampled, rejected in zip(
            self.request_ids,
            self.token_starts.tolist(),
            query_start_loc[:-1],
            query_start_loc[1:],
            num_sampled.tolist(),
            num_rejected.tolist(),
            strict=True,
        ):
            request_num_tokens = end - start
            assert request_num_tokens > 0, (
                "auxiliary output request token count must be positive"
            )
            # Capture precedes speculative acceptance, so discard the rejected
            # suffix. Batch boundaries still span the full executed range.
            assert 0 <= rejected <= request_num_tokens, (
                "auxiliary output rejected-token count is invalid"
            )
            yield (
                request_id,
                token_start,
                request_num_tokens,
                sampled,
                slice(start, end - rejected),
            )


class AuxOutputWorkerConnector(ABC):
    """Own capture and backend resources on the output worker. An instance
    delivers every request's rows one way, chosen at construction by
    `get_aux_output_connector`."""

    _return_hidden_states: bool = False
    _d2h_slot_cursor: int = 0
    _max_concurrent_batches: int = 1
    _pinned_slabs: dict[tuple[str, int], torch.Tensor] | None = None
    # Multimodal encoder-output copier (active on TP0/PP0 when enabled).
    _mm: _MmEmbeds | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
    ) -> None:
        aux_cfg = getattr(vllm_config, "aux_output_config", None)
        capturer: RoutedExpertsCapturer | None = None
        if aux_cfg is None or getattr(aux_cfg, "enable_return_routed_experts", True):
            max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            capturer = RoutedExpertsCapturer(
                max_num_batched_tokens=max_num_batched_tokens, vllm_config=vllm_config
            )
            pp_group = get_pp_group()
            if pp_group.world_size == 1:
                bind_routed_experts_capturer(model, capturer)
            else:
                error: ValueError | None = None
                try:
                    num_bound = bind_routed_experts_capturer(
                        model, capturer, allow_no_router=True
                    )
                except ValueError as e:
                    error, num_bound = e, 0
                totals = torch.tensor([num_bound, error is not None])
                torch.distributed.all_reduce(totals, group=pp_group.cpu_group)
                if error is not None:
                    raise error
                if totals[1]:
                    raise ValueError(
                        "Routed-experts capture failed on another pipeline stage."
                    )
                if not totals[0]:
                    raise ValueError(
                        "No supported MoE router found for routed-experts capture."
                    )
        self._capturer = capturer
        self._return_hidden_states = bool(
            getattr(aux_cfg, "enable_return_hidden_states", False)
        )
        self._vllm_config = vllm_config
        self._generation = 0
        self._step_metadata: AuxOutputConnectorMetadata | None = None
        # Steps whose asynchronous copy has not been consumed yet. The engine
        # consumes step outputs in order, so at most max_concurrent_batches
        # are outstanding; guarded by _lock against the output thread.
        self._pending_outputs: list[PendingAuxOutput] = []
        self._lock = Lock()
        self._max_concurrent_batches = vllm_config.max_concurrent_batches
        # Ring buffer of pinned host slabs for true async CUDA DMA D2H copies.
        self._d2h_slot_cursor = 0
        self._pinned_slabs: dict[tuple[str, int], torch.Tensor] = {}

    def _next_d2h_slot(self) -> int:
        slot = self._d2h_slot_cursor
        self._d2h_slot_cursor = (slot + 1) % max(self._max_concurrent_batches, 1)
        return slot

    def _copy_to_pinned_cpu(
        self, src: torch.Tensor, field_name: str, slot: int
    ) -> np.ndarray:
        if self._pinned_slabs is None:
            self._pinned_slabs = {}
        slabs = self._pinned_slabs
        key = (field_name, slot)
        slab = slabs.get(key)
        need_rows = src.shape[0]
        trailing = src.shape[1:]
        if (
            slab is None
            or slab.dtype != src.dtype
            or slab.shape[1:] != trailing
            or slab.shape[0] < need_rows
        ):
            alloc_rows = max(need_rows, slab.shape[0] * 2 if slab is not None else 0)
            use_pin = src.is_cuda
            slab = torch.empty(
                (alloc_rows, *trailing),
                dtype=src.dtype,
                device="cpu",
                pin_memory=use_pin,
            )
            slabs[key] = slab
        dst = slab[:need_rows]
        dst.copy_(src, non_blocking=src.is_cuda)
        if src.is_cuda:
            src.record_stream(torch.cuda.current_stream())
        return dst.numpy()

    @abstractmethod
    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Create the output data plane once the KV cache layout is resolved."""

    @abstractmethod
    def _owns_output(self) -> bool:
        """Whether this rank owns the output data plane."""

    @abstractmethod
    def _track_output(self, pending: PendingAuxOutput) -> None:
        """Record a new step output of the requests it covers."""

    @abstractmethod
    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Commit one consumed R3 snapshot and build request outputs."""

    @abstractmethod
    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> Any:
        """Apply one scheduler step's metadata, under `_lock`."""

    @abstractmethod
    def _close_output_storage(self) -> Any: ...

    def receive_pp_routes(
        self, intermediate_tensors: IntermediateTensors, num_tokens: int
    ) -> None:
        """Take the earlier stages' rows; this stage's forward writes its own."""
        if self._capturer is None:
            return
        received = intermediate_tensors[PP_ROUTED_EXPERTS_KEY]
        self._capturer.device_buffer[:num_tokens] = received[:num_tokens]

    def send_pp_routes(
        self, output_intermediate_tensors: IntermediateTensors
    ) -> IntermediateTensors:
        if self._capturer is None:
            return output_intermediate_tensors
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {PP_ROUTED_EXPERTS_KEY: self._capturer.device_buffer}
        )

    def _step_needs_capture(
        self,
        request_ids: list[str],
        token_starts: np.ndarray,
        query_start_loc: np.ndarray,
    ) -> bool:
        """Whether any request in this step produces rows that must be captured."""
        return True

    def prepare_output(
        self, input_batch: InputBatch, hidden_states: torch.Tensor | None = None
    ) -> PendingAuxOutput | None:
        """Snapshot one step's auxiliary tensors for asynchronous CPU transfer."""
        if not self._owns_output() or self._step_metadata is None:
            return None

        request_ids = list(input_batch.req_ids)
        query_start_loc = input_batch.query_start_loc_np[: len(request_ids) + 1]
        num_rows = int(query_start_loc[-1])
        token_starts = input_batch.num_computed_tokens_np
        needs_capture = self._step_needs_capture(
            request_ids, token_starts, query_start_loc
        )
        routed_experts_gpu = (
            self._capturer.snapshot_routing_data(num_rows)
            if needs_capture and self._capturer is not None
            else None
        )
        hidden_states_gpu: torch.Tensor | None = None
        hidden_states_dtype: str | None = None
        if self._return_hidden_states:
            assert hidden_states is not None, (
                "enable_return_hidden_states requires LM-head hidden_states"
            )
            hidden_states_dtype = str(hidden_states.dtype).removeprefix("torch.")
            if needs_capture:
                hs = hidden_states[:num_rows]
                # NumPy has no bfloat16: carry its bit pattern as int16.
                if hs.dtype == torch.bfloat16:
                    hs = hs.view(torch.int16)
                # Single contiguous GPU snapshot (avoids .contiguous() + .clone()).
                hidden_states_gpu = hs.clone(memory_format=torch.contiguous_format)
        pending_output = PendingAuxOutput(
            connector=self,
            request_ids=request_ids,
            token_starts=token_starts,
            query_start_loc=query_start_loc,
            routed_experts_gpu=routed_experts_gpu,
            hidden_states_gpu=hidden_states_gpu,
            hidden_states_dtype=hidden_states_dtype,
            capture_skipped=not needs_capture,
        )
        with self._lock:
            assert len(self._pending_outputs) < self._max_concurrent_batches, (
                "auxiliary output step outputs are not consumed in order"
            )
            self._pending_outputs.append(pending_output)
            self._track_output(pending_output)
            if self._mm is not None:
                pending_output.mm_copies = self._mm.take_copies()
        if needs_capture and pending_output.runs:
            # The next step overwrites the input buffer in stream order after
            # this copy.
            pending_output.input_ids_gpu = input_batch.input_ids[:num_rows].clone()
        return pending_output

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        return None

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        """Apply one scheduler step's request and block-hash updates.

        While an unconsumed step covers a finished request, its teardown is
        deferred to that step's process_output.
        """
        self._step_metadata = metadata
        if not self._owns_output() or metadata is None:
            return
        assert not metadata.requests.keys() & metadata.finished_requests, (
            "auxiliary output request cannot run and finish in one step"
        )
        assert metadata.generation >= self._generation, (
            "auxiliary output metadata generation moved backwards"
        )
        with self._lock:
            deferred = self._apply_metadata(metadata)
        if deferred is not None:
            self._flush_deferred_put(deferred)

    def _flush_deferred_put(self, deferred: Any) -> None:  # noqa: B027
        """Submit objects queued by `_apply_metadata` outside `_lock`."""

    def close(self) -> None:
        with self._lock:
            self._pending_outputs.clear()
            resource = self._close_output_storage()
        if resource is not None:
            resource.close()


class InlineAuxOutputWorkerConnector(AuxOutputWorkerConnector):
    """Return rows inline: keep them per KV block and hand each request's
    accepted rows to the scheduler."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(vllm_config=vllm_config, model=model)
        self._store: BackgroundBlockObjectStore | None = None
        self._buffer: RoutedExpertsBuffer | None = None
        self._requests: dict[str, _WorkerRequestState] = {}

    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Create the output data plane once the KV cache layout is resolved."""
        # Every TP rank participates in capture collectives, but only the
        # executor output rank owns the auxiliary output data plane.
        if not get_tp_group().is_first_rank or not get_pp_group().is_last_rank:
            return

        vllm_config = self._vllm_config
        assert self._capturer is not None
        shape_per_token = self._capturer.shape_per_token
        dtype: np.dtype[Any] = np.dtype(self._capturer.output_dtype_name)
        num_objects, hash_block_size = retained_objects(vllm_config, kv_cache_config)
        block_nbytes = hash_block_size * int(np.prod(shape_per_token)) * dtype.itemsize
        max_bytes = num_objects * block_nbytes
        self._store = BackgroundBlockObjectStore(
            BlockObjectStore(max_bytes=max_bytes, object_nbytes=block_nbytes),
            max_pending_batches=2 * vllm_config.scheduler_config.max_num_seqs,
        )
        self._buffer = RoutedExpertsBuffer(
            dtype,
            shape_per_token,
            hash_block_size,
            vllm_config.scheduler_config.max_num_seqs,
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.max_concurrent_batches,
        )

    def _owns_output(self) -> bool:
        return self._buffer is not None

    def _track_output(self, pending: PendingAuxOutput) -> None:
        for request_id in pending.request_ids:
            self._requests[request_id].pending_outputs += 1

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Commit one consumed R3 snapshot and build request outputs.

        Request teardown deferred by begin_step is completed here once no
        in-flight step covers the request.
        """
        with self._lock:
            teardown = []
            release_keys: list[str] = []
            try:
                outputs = self._commit_output(pending)
            finally:
                self._pending_outputs.remove(pending)
                for request_id in pending.request_ids:
                    state = self._requests[request_id]
                    state.pending_outputs -= 1
                    if state.pending_outputs == 0 and state.finished:
                        teardown.append(request_id)
                        release_keys.extend(reversed(state.aux_output_keys))
            if teardown:
                self._publish_blocks([], release_keys=release_keys)
                self._teardown(teardown)
            return outputs

    def _commit_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        buffer = self._buffer
        store = self._store
        assert buffer is not None and store is not None
        block_size = buffer.block_size

        # Publish the whole batch before materializing any consumer output.
        materialize_outputs: list[tuple[str, int, int]] = []
        block_batches = []
        outputs: dict[str, AuxRequestOutput] = {}

        for request_id, token_start, num_tokens, sampled, rows in pending.kept_rows():
            state = self._requests[request_id]
            capture_start = token_start
            capture_cursor = state.capture_cursor
            if capture_cursor is None:
                capture_cursor = capture_start
                # KV loaded up to mid-block has no rows here for that block.
                state.buffer_start = round_up(capture_start, block_size)

            assert capture_start >= capture_cursor, (
                "auxiliary output capture moved backwards"
            )
            if capture_start > capture_cursor:
                # Reattach after an optimistically scheduled suffix was rejected.
                assert capture_cursor < state.scheduled_cursor, (
                    "auxiliary output capture has an unbacked token gap"
                )
                capture_start = capture_cursor

            skip = max(state.buffer_start - capture_start, 0)

            emit_start = state.emit_cursor
            # Complete blocks without keys remain pending until a hash update.
            completed = buffer.capture(request_id, capture_start + skip, rows[skip:])
            token_end = capture_start + len(rows)
            state.capture_cursor = token_end
            state.scheduled_cursor = token_start + num_tokens
            block_batches.append((state, completed))

            if sampled > 0 and emit_start <= token_end:
                if emit_start >= capture_start:
                    outputs[request_id] = AuxRequestOutput(
                        emit_start, rows[emit_start - capture_start :]
                    )
                    state.emit_cursor = token_end
                else:
                    materialize_outputs.append((request_id, emit_start, token_end))

        # A consumer may reuse a block produced earlier in the same batch.
        self._publish_blocks(block_batches)

        for request_id, emit_start, token_end in materialize_outputs:
            state = self._requests[request_id]
            stored_end = (
                min(token_end // block_size, len(state.aux_output_keys)) * block_size
            )
            if emit_start < stored_end:
                first_block = emit_start // block_size
                stored = materialize_routed_experts(
                    store,
                    state.aux_output_keys[first_block : stored_end // block_size],
                    shape_per_token=buffer.shape_per_token,
                    dtype=buffer.dtype,
                )
                local_start = emit_start % block_size
                rows = stored[local_start : local_start + stored_end - emit_start]
                if stored_end < token_end:
                    suffix = buffer.read(
                        request_id, stored_end, token_end, state.pending_blocks
                    )
                    rows = np.concatenate((rows, suffix))
            else:
                rows = buffer.read(
                    request_id, emit_start, token_end, state.pending_blocks
                )
            outputs[request_id] = AuxRequestOutput(emit_start, rows)
            state.emit_cursor = token_end
        return outputs

    def _publish_blocks(
        self,
        batches: list[tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]],
        retain_keys: Sequence[str] = (),
        release_keys: Sequence[str] = (),
    ) -> None:
        store = self._store
        buffer = self._buffer
        assert store is not None and buffer is not None
        ready_batches = []
        for state, completed in batches:
            blocks = state.pending_blocks + completed
            keyed_end = len(state.aux_output_keys) * buffer.block_size
            ready = [(start, rows) for start, rows in blocks if start < keyed_end]
            state.pending_blocks = [
                (start, buffer.retain_block(rows))
                for start, rows in blocks
                if start >= keyed_end
            ]
            if ready:
                ready_batches.append((state.aux_output_keys, ready))
        if ready_batches or retain_keys or release_keys:
            publish_routed_experts(
                store,
                batches=ready_batches,
                block_size=buffer.block_size,
                retain_keys=retain_keys,
                release_keys=release_keys,
            )
        for _, blocks in ready_batches:
            for _, rows in blocks:
                buffer.release_block(rows)

    def _teardown(self, request_ids: Iterable[str]) -> None:
        """Drop finished requests' temporary state after publishing key releases."""
        buffer = self._buffer
        assert buffer is not None
        for request_id in request_ids:
            state = self._requests.pop(request_id)
            for _, rows in state.pending_blocks:
                buffer.release_block(rows)
            buffer.discard(request_id)

    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> None:
        assert self._buffer is not None
        namespace = str(self._generation)
        hashes = metadata.retained_block_hashes or ()
        retained_keys = routed_experts_keys(hashes, namespace)
        hashes = metadata.released_block_hashes or ()
        release_keys = routed_experts_keys(hashes, namespace)
        if metadata.generation > self._generation:
            # A generation change follows a prefix-cache reset, which the
            # scheduler only performs once all model output is consumed.
            assert not self._pending_outputs, (
                "auxiliary output generation changed with output in flight"
            )
            release_keys.extend(
                key
                for state in self._requests.values()
                for key in reversed(state.aux_output_keys)
            )
            self._buffer.reset()
            self._requests.clear()
            self._generation = metadata.generation
        for request_id, emit_start in metadata.requests.items():
            state = self._requests.setdefault(
                request_id, _WorkerRequestState(emit_cursor=emit_start)
            )
            if state.pending_outputs == 0:
                # In-flight steps leave the worker cursor behind the
                # scheduler's optimistic view; only check settled requests.
                assert emit_start <= state.emit_cursor, (
                    "auxiliary output Scheduler emit cursor moved ahead"
                )
        block_batches: list[
            tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]
        ] = []
        for request_id, block_hashes in metadata.block_hashes.items():
            state = self._requests[request_id]
            keys = routed_experts_keys(block_hashes, str(self._generation))
            state.aux_output_keys.extend(keys)
            retained_keys.extend(keys)
            block_batches.append((state, []))
        finished_now: list[str] = []
        for request_id in metadata.finished_requests:
            state = self._requests[request_id]
            state.finished = True
            if state.pending_outputs:
                continue
            finished_now.append(request_id)
            release_keys.extend(reversed(state.aux_output_keys))
        self._publish_blocks(block_batches, retained_keys, release_keys)
        self._teardown(finished_now)

    def _close_output_storage(self) -> BackgroundBlockObjectStore | None:
        store, self._store = self._store, None
        return store


class ObjectAuxOutputWorkerConnector(AuxOutputWorkerConnector):
    """Deliver rows as objects: keep each request's rows in its run and hand
    the objects the scheduler names to the writer."""

    _array_pool: _HostArrayPool | None = None
    _pending_recycle: list[np.ndarray] | None = None
    _copy_pool: ThreadPoolExecutor | None = None
    _mm_writer: AuxObjectWriter | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(vllm_config=vllm_config, model=model)
        self._writer: AuxObjectWriter | None = None
        self._mm_writer: AuxObjectWriter | None = None
        self._runs: dict[str, _ObjectRun] = {}
        self._array_pool = _HostArrayPool()
        self._pending_recycle = []
        self._copy_pool = None

    def _get_array_pool(self) -> _HostArrayPool:
        if self._array_pool is None:
            self._array_pool = _HostArrayPool()
        return self._array_pool

    def _submit_to_writer(
        self,
        writer: AuxObjectWriter | None,
        objects: AuxObjects,
        recyclable: list[np.ndarray],
        mm_copies: Sequence[_MmEmbedsStepCopy] = (),
    ) -> None:
        if mm_copies:
            pool = self._get_array_pool()
            objects = list(objects)
            recyclable = list(recyclable)
            for step_copy in mm_copies:
                if step_copy.preframed:
                    if writer is not None:
                        writer.put_preframed(
                            step_copy.preframed,
                            event=step_copy.event,
                            on_done=step_copy.release_slot,
                        )
                    elif step_copy.release_slot is not None:
                        step_copy.release_slot()
                    step_copy.preframed = None
                    step_copy.release_slot = None
                    continue
                mm_objs, mm_rec = step_copy.materialize(pool, self._run_pending_copies)
                objects.extend(mm_objs)
                recyclable.extend(mm_rec)
        if not objects or writer is None:
            return
        if recyclable:
            pool = self._get_array_pool()
            writer.put(objects, on_done=lambda arrs=recyclable: pool.release(arrs))
        else:
            writer.put(objects)

    def _run_pending_copies(
        self, pending_copies: list[tuple[np.ndarray, np.ndarray]]
    ) -> None:
        if not pending_copies:
            return
        total_bytes = sum(dst.nbytes for dst, _ in pending_copies)
        if (
            len(pending_copies) >= _COPY_POOL_MIN_ITEMS
            and total_bytes >= _COPY_POOL_MIN_BYTES
        ):
            if self._copy_pool is None:
                self._copy_pool = ThreadPoolExecutor(
                    max_workers=_COPY_POOL_WORKERS,
                    thread_name_prefix="vllm-aux-copy",
                )
            n = len(pending_copies)
            n_chunks = min(_COPY_POOL_WORKERS, n)
            step = (n + n_chunks - 1) // n_chunks
            chunks = [pending_copies[i : i + step] for i in range(0, n, step)]

            def _copy_chunk(chunk: list[tuple[np.ndarray, np.ndarray]]) -> None:
                for dst, src in chunk:
                    np.copyto(dst, src)

            list(self._copy_pool.map(_copy_chunk, chunks))
        else:
            for dst, src in pending_copies:
                np.copyto(dst, src)

    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Connect the object store once the KV cache layout is resolved."""
        if not get_tp_group().is_first_rank:
            return
        config = self._vllm_config.aux_output_config
        pp_group = get_pp_group()
        if pp_group.is_last_rank:
            self._writer = AuxObjectWriter(
                create_aux_object_store(
                    config.object_store, config.object_store_extra_config
                ),
                timeout_s=object_put_timeout_s(),
            )
            self._get_array_pool().bind_mr_store(self._writer._store)
        if getattr(config, "enable_return_mm_embeds", False) and getattr(
            pp_group, "is_first_rank", False
        ):
            # On PP > 1, encoders run on PP0 while per-token outputs write on
            # PP_last: open a dedicated writer on PP0 so vision embeddings go
            # straight to the store without cross-PP NCCL transfers.
            if self._writer is None:
                self._mm_writer = AuxObjectWriter(
                    create_aux_object_store(
                        config.object_store, config.object_store_extra_config
                    ),
                    timeout_s=object_put_timeout_s(),
                )
            active_mm_writer = self._writer or self._mm_writer
            self._mm = _MmEmbeds(
                self._max_concurrent_batches,
                mr_store=active_mm_writer._store
                if active_mm_writer is not None
                else None,
            )

    def _owns_output(self) -> bool:
        return self._writer is not None

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        if (
            self._writer is None
            and self._mm is not None
            and self._mm_writer is not None
            and metadata is not None
        ):
            # PP0_TP0 on PP > 1: only owns multimodal encoder-output writes.
            with self._lock:
                leftover = self._mm.begin_step(metadata.mm_embed_writes)
            if leftover:
                self._submit_to_writer(self._mm_writer, [], [], leftover)
            return
        super().begin_step(metadata)

    def _step_needs_capture(
        self,
        request_ids: list[str],
        token_starts: np.ndarray,
        query_start_loc: np.ndarray,
    ) -> bool:
        if not request_ids:
            return False
        if self._capturer is None and not self._return_hidden_states:
            return False
        qsl = query_start_loc.tolist()
        starts = token_starts[: len(request_ids)].tolist()
        for request_id, token_start, start, end in zip(
            request_ids, starts, qsl[:-1], qsl[1:], strict=True
        ):
            run = self._runs.get(request_id)
            if run is None or token_start + (end - start) > run.min_keep_start:
                return True
        return False

    def _track_output(self, pending: PendingAuxOutput) -> None:
        pending.runs = {
            request_id: self._runs[request_id]
            for request_id in pending.request_ids
            if request_id in self._runs
        }

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Add one consumed snapshot to the runs it covers and write the
        objects whose rows are all there. Returns no rows."""
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        writer: AuxObjectWriter | None = None
        with self._lock:
            try:
                routed_experts = pending.routed_experts
                hidden_states = pending.hidden_states
                input_ids = pending.input_ids
                extra_meta = (
                    {"hidden_states_dtype": pending.hidden_states_dtype}
                    if pending.hidden_states_dtype is not None
                    else None
                )
                if pending.capture_skipped:
                    for request_id, token_start, _, _, kept in pending.kept_slices():
                        run = pending.runs.get(request_id)
                        if run is None:
                            continue
                        run.advance(
                            token_start,
                            kept.stop - kept.start,
                            extra_metadata=extra_meta,
                        )
                        objects.extend(run.take_ready(recyclable=recyclable))
                else:
                    pending_copies: list[tuple[np.ndarray, np.ndarray]] = []
                    touched_runs: list[_ObjectRun] = []
                    for request_id, token_start, _, _, kept in pending.kept_slices():
                        assert input_ids is not None
                        fields: dict[str, np.ndarray] = {"token_ids": input_ids[kept]}
                        if routed_experts is not None:
                            fields["routed_experts"] = routed_experts[kept]
                        if hidden_states is not None:
                            fields["hidden_states"] = hidden_states[kept]
                        run = pending.runs[request_id]
                        run.add(
                            token_start,
                            fields,
                            extra_metadata=extra_meta,
                            pending_copies=pending_copies,
                        )
                        touched_runs.append(run)
                    self._run_pending_copies(pending_copies)
                    for run in touched_runs:
                        objects.extend(run.take_ready(recyclable=recyclable))
                if objects and self._pending_recycle:
                    recyclable.extend(self._pending_recycle)
                    self._pending_recycle.clear()
                writer = self._writer
            finally:
                self._pending_outputs.remove(pending)
                pending.routed_experts_gpu = None
                pending.hidden_states_gpu = None
                pending.input_ids_gpu = None
        mm_copies, pending.mm_copies = pending.mm_copies, []
        self._submit_to_writer(writer, objects, recyclable, mm_copies)
        return {}

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        dropped: list[str] = []
        if self._writer is not None:
            dropped.extend(self._writer.take_dropped())
        if self._mm_writer is not None:
            dropped.extend(self._mm_writer.take_dropped())
        return dropped or None

    def _flush_deferred_put(
        self,
        deferred: tuple[
            AuxObjectWriter,
            AuxObjects,
            list[np.ndarray],
            list[_MmEmbedsStepCopy],
        ],
    ) -> None:
        self._submit_to_writer(*deferred)

    def _apply_metadata(
        self, metadata: AuxOutputConnectorMetadata
    ) -> (
        tuple[
            AuxObjectWriter,
            AuxObjects,
            list[np.ndarray],
            list[_MmEmbedsStepCopy],
        ]
        | None
    ):
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        mm_leftover: list[_MmEmbedsStepCopy] = []
        if self._mm is not None:
            mm_leftover = self._mm.begin_step(metadata.mm_embed_writes)
        for request_id, writes in (metadata.object_writes or {}).items():
            run = self._runs[request_id]
            run.writes.extend(writes)
            objects.extend(run.take_ready(recyclable=recyclable))
        if metadata.generation > self._generation:
            # A generation change follows a prefix-cache reset, which the
            # scheduler only performs once all model output is consumed.
            assert not self._pending_outputs, (
                "auxiliary output generation changed with output in flight"
            )
            self._runs.clear()
            self._generation = metadata.generation
        # Step outputs in flight keep the runs they cover; only recycle blocks
        # of finished runs that no in-flight step still references.
        if self._pending_recycle is None:
            self._pending_recycle = []
        for request_id in metadata.finished_requests:
            finished_run = self._runs.pop(request_id, None)
            if (
                finished_run is not None
                and finished_run.blocks
                and not any(request_id in p.runs for p in self._pending_outputs)
            ):
                for blk in finished_run.blocks.values():
                    self._pending_recycle.extend(blk.values())
                finished_run.blocks.clear()
        if objects and self._pending_recycle:
            recyclable.extend(self._pending_recycle)
            self._pending_recycle.clear()
        min_starts = metadata.object_run_min_starts or {}
        pool = self._get_array_pool()
        for request_id in metadata.object_runs or ():
            self._runs[request_id] = _ObjectRun(
                metadata.object_block_size,
                min_keep_start=min_starts.get(request_id, 0),
                array_pool=pool,
            )
        if (objects or mm_leftover) and self._writer is not None:
            return (self._writer, objects, recyclable, mm_leftover)
        return None

    def _close_output_storage(self) -> Any:
        writer, self._writer = self._writer, None
        mm_writer, self._mm_writer = self._mm_writer, None
        if self._mm is not None:
            self._mm.clear()
        copy_pool, self._copy_pool = self._copy_pool, None
        array_pool = self._array_pool
        if self._pending_recycle is not None:
            self._pending_recycle.clear()

        class _Cleanup:
            def close(self) -> None:
                try:
                    if writer is not None:
                        writer.close()
                finally:
                    try:
                        if mm_writer is not None:
                            mm_writer.close()
                    finally:
                        if copy_pool is not None:
                            copy_pool.shutdown(wait=True)
                        if array_pool is not None:
                            array_pool.clear()

        return _Cleanup()


def get_aux_output_connector(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> AuxOutputWorkerConnector:
    """The worker connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    if vllm_config.aux_output_config.object_key_prefix is not None:
        return ObjectAuxOutputWorkerConnector(model=model, vllm_config=vllm_config)
    return InlineAuxOutputWorkerConnector(model=model, vllm_config=vllm_config)
