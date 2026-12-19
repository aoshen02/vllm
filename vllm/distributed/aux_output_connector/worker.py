# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side auxiliary-output data plane."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector._mooncake import (
    _MR_MIN_SLAB_BYTES,
    _MRSlab,
)
from vllm.distributed.aux_output_connector.connector import (
    AuxObject,
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
    object_put_timeout_s,
    retained_objects,
)
from vllm.distributed.aux_output_connector.fields import (
    AuxFieldCapturer,
    FieldCaptureContext,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjects,
    AuxObjectWriter,
    create_aux_object_store,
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
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.utils.math_utils import cdiv, round_up

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch


_DEFAULT_ARRAY_POOL_MAX_BYTES = max(
    0, int(os.environ.get("VLLM_AUX_OUTPUT_HOST_POOL_BYTES", str(256 * 1024 * 1024)))
)


_PINNED_SLAB_INIT_MAX_ROWS = 256


class _HostArrayPool:
    """Bounded pool of pre-faulted NumPy host arrays to avoid repeated 4 KiB
    page faults on per-block auxiliary-output copies.

    When attached to an MR-capable object store (`attach_mr_store`), allocates
    arrays out of page-aligned, hugepage-backed RDMA-registered arenas so
    `AuxObjectWriter` can scatter-gather payloads directly over RDMA without
    copying payload bytes on the CPU.
    """

    def __init__(self, max_bytes: int = _DEFAULT_ARRAY_POOL_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._spillover_max_bytes = (
            min(max_bytes, 64 * 1024 * 1024, max(16 * 1024 * 1024, max_bytes // 8))
            if max_bytes > 0
            else 0
        )
        self._lock = Lock()
        self._free: dict[tuple[tuple[int, ...], np.dtype[Any]], deque[np.ndarray]] = {}
        self._cached_bytes = 0
        self._mr_store: Any = None
        self._arena_enabled = False
        self._arenas: list[_MRSlab] = []
        self._arena_cursor = 0
        self._arena_total_bytes = 0
        self._arena_owned_ptrs: set[int] = set()

    def resize(self, max_bytes: int) -> None:
        """Update pool capacity before arenas are allocated."""
        with self._lock:
            self._max_bytes = max(0, max_bytes)
            self._spillover_max_bytes = (
                min(
                    self._max_bytes,
                    64 * 1024 * 1024,
                    max(16 * 1024 * 1024, self._max_bytes // 8),
                )
                if self._max_bytes > 0
                else 0
            )

    def attach_mr_store(self, store: Any) -> None:
        """Attach an MR-capable store for zero-copy arena allocations."""
        with self._lock:
            self._mr_store = store
            self._arena_enabled = store is not None

    def _alloc_from_arena_locked(
        self, shape: tuple[int, ...], dt: np.dtype[Any]
    ) -> np.ndarray | None:
        nbytes = int(np.prod(shape)) * dt.itemsize if shape else dt.itemsize
        if nbytes <= 0 or self._max_bytes <= 0 or not self._arena_enabled:
            return None
        aligned_nbytes = (nbytes + 63) & ~63
        if (
            not self._arenas
            or self._arena_cursor + aligned_nbytes > self._arenas[-1].nbytes
        ):
            remaining = self._max_bytes - self._arena_total_bytes
            if remaining < aligned_nbytes:
                return None
            chunk_bytes = min(remaining, max(_MR_MIN_SLAB_BYTES, aligned_nbytes))
            slab: _MRSlab | None = None
            try:
                slab = _MRSlab(chunk_bytes, floor_bytes=0)
                if not self._mr_store.register_user_buffer(slab.ptr, slab.nbytes):
                    slab.close()
                    self._arena_enabled = False
                    return None
            except Exception:
                if slab is not None:
                    slab.close()
                self._arena_enabled = False
                return None
            self._arenas.append(slab)
            self._arena_cursor = 0
            self._arena_total_bytes += slab.nbytes
        slab = self._arenas[-1]
        assert slab.arr is not None
        start = self._arena_cursor
        self._arena_cursor = start + aligned_nbytes
        arr = slab.arr[start : start + nbytes].view(dt).reshape(shape)
        self._arena_owned_ptrs.add(arr.ctypes.data)
        return arr

    def acquire(self, shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        dt = np.dtype(dtype)
        with self._lock:
            if bucket := self._free.get((shape, dt)):
                arr = bucket.pop()
                if arr.ctypes.data not in self._arena_owned_ptrs:
                    self._cached_bytes -= arr.nbytes
                return arr
            if self._arena_enabled:
                arena_arr = self._alloc_from_arena_locked(shape, dt)
                if arena_arr is not None:
                    return arena_arr
        return np.empty(shape, dtype=dt)

    def release(self, arrays: Iterable[np.ndarray]) -> None:
        with self._lock:
            for arr in arrays:
                if not arr.flags["C_CONTIGUOUS"]:
                    continue
                is_arena = arr.ctypes.data in self._arena_owned_ptrs
                if arr.base is not None and not is_arena:
                    continue
                if not is_arena:
                    heap_budget = max(
                        self._max_bytes - self._arena_total_bytes,
                        self._spillover_max_bytes,
                    )
                    if self._cached_bytes + arr.nbytes > heap_budget:
                        continue
                self._free.setdefault((arr.shape, arr.dtype), deque()).append(arr)
                if not is_arena:
                    self._cached_bytes += arr.nbytes

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._cached_bytes = 0
            self._arena_owned_ptrs.clear()
            arenas, self._arenas = self._arenas, []
            self._arena_cursor = 0
            self._arena_total_bytes = 0
            store, self._mr_store = self._mr_store, None
            self._arena_enabled = False
        for slab in arenas:
            if store is not None:
                store.unregister_user_buffer(slab.ptr)
            slab.close()


@dataclass(slots=True)
class _ObjectRun:
    """Rows a request computed since it was last scheduled, with the token id
    each row was computed for, by KV block, and the objects still to write
    from them. Positions computed again, after a failed KV load, go to copies
    of their blocks: the writer may still read objects taken from them."""

    block_size: int
    array_pool: _HostArrayPool | None = None
    end: int = -1
    blocks: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    writes: list[AuxObject] = field(default_factory=list)
    extra_metadata: dict[str, str] = field(default_factory=dict)
    sent_blocks: set[int] = field(default_factory=set)
    pending_count: int = 0
    finished: bool = False

    def add(
        self,
        token_start: int,
        fields: dict[str, np.ndarray],
        *,
        extra_metadata: dict[str, str] | None = None,
        deferred_sent: list[np.ndarray] | None = None,
    ) -> None:
        if extra_metadata:
            self.extra_metadata.update(extra_metadata)
        num_rows = len(fields["token_ids"])
        if 0 <= self.end < token_start:
            # A step scheduled while drafts were in flight starts after the
            # ones rejected: its rows follow those kept.
            token_start = self.end
        size = self.block_size
        end = token_start + num_rows
        pool = self.array_pool
        if token_start < self.end:
            for block in range(token_start // size, cdiv(self.end, size)):
                if (buffer := self.blocks.get(block)) is not None:
                    blk_start = block * size
                    if token_start <= blk_start and end >= blk_start + size:
                        # Block will be completely overwritten below; drop it
                        # without a wasted CoW copy and recycle its arrays.
                        self.blocks.pop(block)
                    elif pool is not None:
                        copied: dict[str, np.ndarray] = {}
                        for k, v in buffer.items():
                            dst = pool.acquire(v.shape, v.dtype)
                            np.copyto(dst, v)
                            copied[k] = dst
                        self.blocks[block] = copied
                    else:
                        self.blocks[block] = {k: v.copy() for k, v in buffer.items()}
                    if pool is not None:
                        if block in self.sent_blocks:
                            if deferred_sent is not None:
                                deferred_sent.extend(buffer.values())
                        else:
                            pool.release(buffer.values())
                    self.sent_blocks.discard(block)
        position = token_start
        self.end = end
        while position < end:
            block, offset = divmod(position, size)
            stop = min(end, position - offset + size)
            if position == token_start and stop == end:
                parts = fields
            else:
                rel_start = position - token_start
                rel_stop = stop - token_start
                parts = {
                    name: array[rel_start:rel_stop] for name, array in fields.items()
                }
            count = stop - position
            position = stop
            if count == size:
                if (old := self.blocks.pop(block, None)) is not None and (
                    pool is not None
                ):
                    if block in self.sent_blocks:
                        if deferred_sent is not None:
                            deferred_sent.extend(old.values())
                    else:
                        pool.release(old.values())
                    self.sent_blocks.discard(block)
                if pool is not None:
                    block_dict: dict[str, np.ndarray] = {}
                    for name, part in parts.items():
                        dst = pool.acquire(part.shape, part.dtype)
                        np.copyto(dst, part)
                        block_dict[name] = dst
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
        if self.finished and not self.writes:
            evict_keys = list(self.blocks)
        else:
            keep = min(
                (start for _, start, _ in self.writes),
                default=max(start for _, start, _ in ready),
            )
            evict_keys = [block for block in self.blocks if block < keep // size]
        for block in evict_keys:
            evicted = self.blocks.pop(block)
            self.sent_blocks.discard(block)
            if recyclable is not None and self.array_pool is not None:
                recyclable.extend(evicted.values())
        return objects

    def drain_blocks(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Split any remaining blocks of a retiring run into `(unsent, sent)`.

        `unsent` blocks were never handed to the writer and can be returned to
        the pool immediately; `sent` blocks must be released via a FIFO writer
        callback after all earlier async RDMA sends complete.
        """
        immediate: list[np.ndarray] = []
        deferred: list[np.ndarray] = []
        if self.array_pool is not None:
            for block_idx, blk in self.blocks.items():
                if block_idx in self.sent_blocks:
                    deferred.extend(blk.values())
                else:
                    immediate.extend(blk.values())
        self.blocks.clear()
        self.sent_blocks.clear()
        return immediate, deferred

    def _fields(self, start: int, end: int) -> dict[str, np.ndarray]:
        size = self.block_size
        first, offset = divmod(start, size)
        if offset + end - start <= size:
            block = self.blocks[first]
            self.sent_blocks.add(first)
            if offset == 0 and end - start == size:
                return dict(block)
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
    """Own one step's R3 snapshot until its asynchronous copy is consumed."""

    connector: AuxOutputWorkerConnector
    request_ids: list[str]
    token_starts: np.ndarray
    query_start_loc: np.ndarray
    # GPU snapshots taken on the main stream.
    routed_experts_gpu: torch.Tensor | None = None
    field_tensors_gpu: dict[str, torch.Tensor] = field(default_factory=dict)
    extra_metadata: dict[str, str] = field(default_factory=dict)
    input_ids_gpu: torch.Tensor | None = None
    # Filled by enqueue_cpu_copy on the output copy stream.
    routed_experts: np.ndarray | None = None
    field_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    input_ids: np.ndarray | None = None
    num_sampled: np.ndarray | None = None
    num_rejected: np.ndarray | None = None
    # Object delivery: the run each request's rows go to.
    runs: dict[str, _ObjectRun] = field(default_factory=dict)
    # True when prompt rows before `capture_from_prompt_start` were trimmed
    # before GPU snapshot and D2H copy.
    trimmed: bool = False

    def enqueue_cpu_copy(
        self, num_sampled: np.ndarray, num_rejected: np.ndarray
    ) -> None:
        """Enqueue asynchronous D2H copies; call on the output copy stream."""
        self.num_sampled = num_sampled
        self.num_rejected = num_rejected
        slot = self.connector._next_d2h_slot()
        if self.routed_experts_gpu is not None:
            self.routed_experts = self.connector._copy_to_pinned_cpu(
                self.routed_experts_gpu, "routed_experts", slot
            )
        for name, tensor in self.field_tensors_gpu.items():
            self.field_arrays[name] = self.connector._copy_to_pinned_cpu(
                tensor, name, slot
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
            yield request_id, token_start, num_tokens, sampled, routed_experts[kept]

    def kept_slices(self) -> Iterator[tuple[str, int, int, int, slice]]:
        """Each request's first position, scheduled and sampled token counts,
        and row slice in the step batch for the tokens it kept."""
        num_sampled = self.num_sampled
        num_rejected = self.num_rejected
        assert num_sampled is not None and num_rejected is not None, (
            "auxiliary output CPU copy was not enqueued"
        )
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
            if self.trimmed:
                assert request_num_tokens >= 0, (
                    "auxiliary output request token count must be non-negative"
                )
                assert rejected >= 0, "auxiliary output rejected-token count is invalid"
                kept_end = max(start, end - rejected)
            else:
                assert request_num_tokens > 0, (
                    "auxiliary output request token count must be positive"
                )
                # Capture precedes speculative acceptance, so discard the
                # rejected suffix. Batch boundaries still span the full
                # executed range.
                assert 0 <= rejected <= request_num_tokens, (
                    "auxiliary output rejected-token count is invalid"
                )
                kept_end = end - rejected
            yield (
                request_id,
                token_start,
                request_num_tokens,
                sampled,
                slice(start, kept_end),
            )


class AuxOutputWorkerConnector(ABC):
    """Own capture and backend resources on the output worker. An instance
    delivers every request's rows one way, chosen at construction by
    `get_aux_output_connector`."""

    # Class-level defaults keep unit tests constructing subclasses via
    # `object.__new__` safe without duplicating internal ring state.
    _d2h_slot_cursor: int = 0
    _pinned_slabs: dict[tuple[str, int], torch.Tensor] | None = None
    _row_indices_ring: list[torch.Tensor | None] | None = None
    _row_indices_events: list[Any] | None = None
    _row_indices_cursor: int = 0
    _max_num_batched_tokens: int = 0
    _field_capturer: AuxFieldCapturer | None = None
    _run_starts: dict[str, int] | None = None
    _run_starts_generation: int = 0

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
    ) -> None:
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        aux_cfg = vllm_config.aux_output_config
        self._model = model
        self._capturer: RoutedExpertsCapturer | None = None
        if aux_cfg.enable_return_routed_experts:
            capturer = RoutedExpertsCapturer(
                max_num_batched_tokens=max_num_batched_tokens, vllm_config=vllm_config
            )
            layer_ids = bind_routed_experts_capturer(model, capturer)
            if aux_cfg.compact_layers:
                capturer.set_capture_layers(layer_ids)
            self._capturer = capturer
        # Field binders are bound on the owning output rank in
        # `initialize_output_storage` so non-last PP / non-zero TP ranks stay
        # free of capture hooks.
        self._field_capturer = None
        self._vllm_config = vllm_config
        self._generation = 0
        self._step_metadata: AuxOutputConnectorMetadata | None = None
        # Steps whose asynchronous copy has not been consumed yet. The engine
        # consumes step outputs in order, so at most max_concurrent_batches
        # are outstanding; guarded by _lock against the output thread.
        self._pending_outputs: list[PendingAuxOutput] = []
        self._lock = Lock()
        self._max_concurrent_batches = vllm_config.max_concurrent_batches
        self._max_num_batched_tokens = max_num_batched_tokens
        # Ring buffer of pinned host slabs for true async CUDA DMA D2H copies.
        self._d2h_slot_cursor = 0
        self._pinned_slabs = {}
        ring_size = max(self._max_concurrent_batches, 4)
        self._row_indices_ring: list[torch.Tensor | None] = [None] * ring_size
        self._row_indices_events: list[Any] = [None] * ring_size
        self._row_indices_cursor = 0

    def _copy_row_indices_to_device(
        self, row_indices: torch.Tensor, target_device: torch.device
    ) -> torch.Tensor:
        if target_device.type != "cuda":
            return row_indices.to(device=target_device, non_blocking=True)
        n = row_indices.shape[0]
        ring = self._row_indices_ring
        events = self._row_indices_events
        if ring is None or events is None:
            ring_size = max(getattr(self, "_max_concurrent_batches", 1), 4)
            ring = self._row_indices_ring = [None] * ring_size
            events = self._row_indices_events = [None] * ring_size
            self._row_indices_cursor = 0
        slot = self._row_indices_cursor
        self._row_indices_cursor = (slot + 1) % len(ring)
        ev = events[slot]
        if ev is not None:
            # Ensure the prior H2D DMA from this slot completed before CPU
            # overwrites or frees the pinned buffer.
            ev.synchronize()
        buf = ring[slot]
        if buf is None or buf.shape[0] < n:
            cap = max(
                n,
                min(self._max_num_batched_tokens, _PINNED_SLAB_INIT_MAX_ROWS)
                if self._max_num_batched_tokens > 0
                else 256,
                buf.shape[0] * 2 if buf is not None else 0,
            )
            buf = torch.empty((cap,), dtype=torch.int64, device="cpu", pin_memory=True)
            ring[slot] = buf
        view = buf[:n]
        view.copy_(row_indices)
        gpu_idx = view.to(device=target_device, non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            events[slot] = ev
        ev.record(torch.cuda.current_stream(target_device))
        return gpu_idx

    def _next_d2h_slot(self) -> int:
        slot = self._d2h_slot_cursor
        self._d2h_slot_cursor = (slot + 1) % max(self._max_concurrent_batches, 1)
        return slot

    def _copy_to_pinned_cpu(
        self, src: torch.Tensor, field_name: str, slot: int
    ) -> np.ndarray:
        slabs = self._pinned_slabs
        if slabs is None:
            slabs = self._pinned_slabs = {}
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
            if slab is None and self._max_num_batched_tokens > 0:
                alloc_rows = max(
                    need_rows,
                    min(self._max_num_batched_tokens, _PINNED_SLAB_INIT_MAX_ROWS),
                )
            else:
                alloc_rows = max(
                    need_rows, slab.shape[0] * 2 if slab is not None else 0
                )
                if self._max_num_batched_tokens > 0:
                    alloc_rows = min(
                        alloc_rows, max(need_rows, self._max_num_batched_tokens)
                    )
            slab = torch.empty(
                (alloc_rows, *trailing),
                dtype=src.dtype,
                device="cpu",
                pin_memory=src.is_cuda,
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
    def _close_output_storage(self) -> Callable[[], None] | None: ...

    def _update_run_starts(self, metadata: AuxOutputConnectorMetadata) -> None:
        run_starts = self._run_starts
        if metadata.generation > self._run_starts_generation:
            if run_starts is not None:
                run_starts.clear()
            self._run_starts_generation = metadata.generation
        if run_starts:
            for request_id in metadata.finished_requests:
                run_starts.pop(request_id, None)
        if metadata.object_runs:
            starts = metadata.object_run_starts
            for request_id in metadata.object_runs:
                start = starts.get(request_id, 0) if starts is not None else 0
                if start > 0:
                    if run_starts is None:
                        run_starts = self._run_starts = {}
                    run_starts[request_id] = start
                elif run_starts is not None:
                    run_starts.pop(request_id, None)

    def _plan_row_selection(
        self,
        request_ids: list[str],
        token_starts: np.ndarray,
        query_start_loc: np.ndarray,
    ) -> tuple[slice | torch.Tensor | None, np.ndarray, np.ndarray, int]:
        """Compute active batch row indices before GPU snapshot and D2H copy."""
        total_rows = int(query_start_loc[-1])
        run_starts = self._run_starts
        if not run_starts or total_rows == 0:
            return None, token_starts, query_start_loc, total_rows
        starts_list = token_starts.tolist()
        # Fast-path pre-scan: prune requests that have passed their capture_start
        # so steady-state decode drops to O(1) with zero per-step allocations.
        needs_trim = False
        for req_id, tok_start in zip(request_ids, starts_list, strict=True):
            capture_start = run_starts.get(req_id)
            if capture_start is not None:
                if tok_start < capture_start:
                    needs_trim = True
                else:
                    del run_starts[req_id]
        if not needs_trim:
            return None, token_starts, query_start_loc, total_rows

        qsl_list = query_start_loc.tolist()
        spans: list[tuple[int, int]] = []
        adj_starts: list[int] = []
        adj_qsl: list[int] = [0]
        kept_total = 0
        for req_id, tok_start, lo, hi in zip(
            request_ids, starts_list, qsl_list[:-1], qsl_list[1:], strict=True
        ):
            capture_start = run_starts.get(req_id, 0)
            skip = max(capture_start - tok_start, 0)
            kept_lo = min(lo + skip, hi)
            kept_count = hi - kept_lo
            adj_starts.append(tok_start + (kept_lo - lo))
            kept_total += kept_count
            adj_qsl.append(kept_total)
            if kept_count > 0:
                if spans and spans[-1][1] == kept_lo:
                    spans[-1] = (spans[-1][0], hi)
                else:
                    spans.append((kept_lo, hi))
        adj_token_starts = np.asarray(adj_starts, dtype=token_starts.dtype)
        adj_qsl_arr = np.asarray(adj_qsl, dtype=query_start_loc.dtype)
        if kept_total == 0:
            return slice(0, 0), adj_token_starts, adj_qsl_arr, 0
        if len(spans) == 1:
            return (
                slice(spans[0][0], spans[0][1]),
                adj_token_starts,
                adj_qsl_arr,
                kept_total,
            )
        indices = np.concatenate(
            [np.arange(lo, hi, dtype=np.int64) for lo, hi in spans]
        )
        return torch.from_numpy(indices), adj_token_starts, adj_qsl_arr, kept_total

    def prepare_output(
        self,
        input_batch: InputBatch,
        capture_ctx: FieldCaptureContext | None = None,
    ) -> PendingAuxOutput | None:
        """Snapshot one step's auxiliary tensors for asynchronous CPU transfer.

        Called on every TP rank of the output PP stage so collective field
        binders (such as vocab-parallel `topk_logprobs`) run in lockstep;
        non-owning TP ranks drop their local results and return `None`.
        """
        if self._step_metadata is None or (
            not self._owns_output() and self._field_capturer is None
        ):
            return None

        request_ids = list(input_batch.req_ids)
        query_start_loc = input_batch.query_start_loc_np[: len(request_ids) + 1]
        num_rows = int(query_start_loc[-1])
        row_indices, adj_token_starts, adj_qsl, kept_rows = self._plan_row_selection(
            request_ids, input_batch.num_computed_tokens_np, query_start_loc
        )
        if kept_rows == 0:
            return None
        if isinstance(row_indices, torch.Tensor):
            target_device: torch.device | None = None
            if capture_ctx is not None and capture_ctx.hidden_states is not None:
                target_device = capture_ctx.hidden_states.device
            elif isinstance(input_batch.input_ids, torch.Tensor):
                target_device = input_batch.input_ids.device
            if target_device is not None and target_device.type != "cpu":
                row_indices = self._copy_row_indices_to_device(
                    row_indices, target_device
                )
        field_tensors_gpu: dict[str, torch.Tensor] = {}
        extra_metadata: dict[str, str] = {}
        if self._field_capturer is not None:
            ctx = capture_ctx
            if row_indices is not None:
                ctx = (
                    replace(capture_ctx, row_indices=row_indices)
                    if capture_ctx is not None
                    else FieldCaptureContext(row_indices=row_indices)
                )
            field_tensors_gpu, extra_metadata = self._field_capturer.snapshot(
                num_rows, ctx
            )
        if not self._owns_output():
            return None
        if self._capturer is not None:
            routed_experts_gpu = (
                self._capturer.snapshot_routing_data(num_rows)
                if row_indices is None
                else self._capturer.snapshot_routing_data(
                    num_rows, row_indices=row_indices
                )
            )
        else:
            routed_experts_gpu = None
        input_ids_gpu: torch.Tensor | None = None
        if self._needs_input_ids():
            # The next step overwrites the input buffer in stream order after
            # this copy. Capture before registering `_pending_outputs` so an OOM
            # here cannot leave a leaked entry.
            prefix_ids = input_batch.input_ids[:num_rows]
            if row_indices is None:
                input_ids_gpu = prefix_ids.clone()
            elif isinstance(row_indices, slice):
                input_ids_gpu = prefix_ids[row_indices].clone()
            else:
                idx = (
                    row_indices
                    if row_indices.device == prefix_ids.device
                    else row_indices.to(device=prefix_ids.device)
                )
                input_ids_gpu = prefix_ids.index_select(0, idx)
        pending_output = PendingAuxOutput(
            connector=self,
            request_ids=request_ids,
            token_starts=adj_token_starts,
            query_start_loc=adj_qsl,
            routed_experts_gpu=routed_experts_gpu,
            field_tensors_gpu=field_tensors_gpu,
            extra_metadata=extra_metadata,
            input_ids_gpu=input_ids_gpu,
            trimmed=row_indices is not None,
        )
        with self._lock:
            assert len(self._pending_outputs) < self._max_concurrent_batches, (
                "auxiliary output step outputs are not consumed in order"
            )
            self._pending_outputs.append(pending_output)
            self._track_output(pending_output)
        return pending_output

    def _needs_input_ids(self) -> bool:
        return False

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        return None

    def flush(self, timeout_s: float | None = None) -> None:  # noqa: B027
        """Wait for all queued auxiliary-output writes to finish."""

    def _clear_row_indices_ring_locked(self) -> None:
        if self._row_indices_events is not None and self._row_indices_ring is not None:
            for i, ev in enumerate(self._row_indices_events):
                if ev is not None:
                    ev.synchronize()
                    self._row_indices_events[i] = None
                self._row_indices_ring[i] = None

    def on_sleep(self) -> None:
        """Reclaim reusable pinned D2H slabs while the worker is asleep."""
        with self._lock:
            if not self._pending_outputs:
                if self._pinned_slabs is not None:
                    self._pinned_slabs.clear()
                self._clear_row_indices_ring_locked()

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        """Apply one scheduler step's request and block-hash updates.

        While an unconsumed step covers a finished request, its teardown is
        deferred to that step's process_output.
        """
        self._step_metadata = metadata
        if metadata is None:
            return
        if self._owns_output() or self._field_capturer is not None:
            self._update_run_starts(metadata)
        if not self._owns_output():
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
        pass

    def close(self) -> None:
        with self._lock:
            self._pending_outputs.clear()
            if self._run_starts is not None:
                self._run_starts.clear()
            if self._pinned_slabs is not None:
                self._pinned_slabs.clear()
            self._clear_row_indices_ring_locked()
            cleanup = self._close_output_storage()
        if cleanup is not None:
            cleanup()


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
        if not get_tp_group().is_first_rank:
            return

        vllm_config = self._vllm_config
        assert self._capturer is not None
        shape_per_token = self._capturer.shape_per_token
        dtype: np.dtype[Any] = np.dtype(self._capturer.output_dtype_name)
        bpt = int(np.prod(shape_per_token)) * dtype.itemsize
        num_objects, hash_block_size = retained_objects(
            vllm_config, kv_cache_config, bytes_per_token=bpt
        )
        block_nbytes = hash_block_size * bpt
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
            if (
                self._buffer is None
                or self._store is None
                or pending not in self._pending_outputs
            ):
                return {}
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
                    # Detach from the reusable pinned D2H ring slab before the
                    # next step overwrites it.
                    outputs[request_id] = AuxRequestOutput(
                        emit_start, rows[emit_start - capture_start :].copy()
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
        try:
            if ready_batches or retain_keys or release_keys:
                publish_routed_experts(
                    store,
                    batches=ready_batches,
                    block_size=buffer.block_size,
                    retain_keys=retain_keys,
                    release_keys=release_keys,
                )
        finally:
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

    def _close_output_storage(self) -> None:
        if self._store is not None:
            try:
                self._store.close()
            finally:
                self._store = None


class ObjectAuxOutputWorkerConnector(AuxOutputWorkerConnector):
    """Deliver rows as objects: keep each request's rows in its run and hand
    the objects the scheduler names to the writer."""

    _array_pool: _HostArrayPool | None = None
    _submit_queue: (
        deque[tuple[AuxObjectWriter, AuxObjects, list[np.ndarray], list[np.ndarray]]]
        | None
    ) = None
    _submit_lock: Lock | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(vllm_config=vllm_config, model=model)
        self._writer: AuxObjectWriter | None = None
        self._runs: dict[str, _ObjectRun] = {}
        self._array_pool = _HostArrayPool()
        self._submit_queue = deque()
        self._submit_lock = Lock()

    def _enqueue_submission_locked(
        self,
        writer: AuxObjectWriter | None,
        objects: AuxObjects,
        recyclable: list[np.ndarray],
        deferred_sent: list[np.ndarray],
    ) -> bool:
        """Record a writer submission under `_lock` to preserve strict FIFO
        ordering between `writer.put(objects)` and `pool.release(sent)` across
        concurrent `begin_step` and `process_output` threads."""
        if writer is None or (not objects and not deferred_sent):
            return False
        if self._submit_queue is None:
            self._submit_queue = deque()
        self._submit_queue.append((writer, objects, recyclable, deferred_sent))
        return True

    def _drain_submit_queue(self) -> None:
        """Submit queued batches to `AuxObjectWriter` in exact `_lock` commit
        order without holding `_lock` during potentially blocking `put()`."""
        submit_lock = self._submit_lock
        if submit_lock is None:
            with self._lock:
                if self._submit_lock is None:
                    self._submit_lock = Lock()
                submit_lock = self._submit_lock
        with submit_lock:
            while True:
                with self._lock:
                    if not self._submit_queue:
                        return
                    item = self._submit_queue.popleft()
                self._submit_to_writer(*item)

    def _submit_to_writer(
        self,
        writer: AuxObjectWriter | None,
        objects: AuxObjects,
        recyclable: list[np.ndarray],
        deferred_sent: list[np.ndarray] | None = None,
    ) -> None:
        pool = self._array_pool
        if writer is None:
            return
        if objects:
            if pool is not None and (recyclable or deferred_sent):
                to_release = (
                    recyclable + deferred_sent
                    if recyclable and deferred_sent
                    else (recyclable or list(deferred_sent or ()))
                )
                writer.put(objects, on_done=lambda arrs=to_release: pool.release(arrs))
            else:
                writer.put(objects)
            return
        if deferred_sent and pool is not None:
            writer.enqueue_callback(lambda arrs=deferred_sent: pool.release(arrs))

    def _estimate_host_pool_bytes(self, kv_cache_config: KVCacheConfig) -> int:
        """Auto-size `_HostArrayPool` for enabled fields and concurrency so
        zero-copy multi-MR stays active under large-scale `hidden_states`."""
        cfg = self._vllm_config
        aux_cfg = cfg.aux_output_config
        bpt = 4  # token_ids (int32)
        if self._capturer is not None:
            bpt += (
                int(np.prod(self._capturer.shape_per_token))
                * np.dtype(self._capturer.output_dtype_name).itemsize
            )
        if aux_cfg.enable_return_hidden_states:
            model_cfg = getattr(cfg, "model_config", None)
            hidden_size = getattr(model_cfg, "get_hidden_size", lambda: 0)()
            if isinstance(hidden_size, int) and hidden_size > 0:
                bpt += hidden_size * 2  # bf16/fp16
        if aux_cfg.return_topk_logprobs is not None:
            bpt += aux_cfg.return_topk_logprobs * 8  # int32 ids + fp32 logprobs
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
        block_size = (
            max((int(getattr(g, "block_size", 16)) for g in groups), default=16)
            if groups
            else 16
        )
        max_seqs = int(getattr(cfg.scheduler_config, "max_num_seqs", 64) or 64)
        max_batched = max(int(self._max_num_batched_tokens or 0), block_size)
        # 3 live blocks/seq (partial + unsettled + in-flight RDMA) + 2 prefill bursts.
        est = (3 * min(max_seqs, 256) * min(block_size, 128) + 2 * max_batched) * bpt
        return max(_DEFAULT_ARRAY_POOL_MAX_BYTES, min(2 * 1024 * 1024 * 1024, est))

    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Connect the object store once the KV cache layout is resolved."""
        # Non-last PP stages never hold LM-head inputs or write objects.
        if not get_pp_group().is_last_rank:
            return
        is_output_rank = get_tp_group().is_first_rank
        config = self._vllm_config.aux_output_config
        if config.aux_fields:
            capturer = AuxFieldCapturer(
                self._model, self._vllm_config, is_output_rank=is_output_rank
            )
            if capturer.has_fields:
                self._field_capturer = capturer
        # Every TP rank participates in collective field binders above, but
        # only the executor output rank (TP0 on last PP stage) writes objects.
        if not is_output_rank:
            return
        store = create_aux_object_store(
            config.object_store, config.object_store_extra_config
        )
        if self._array_pool is not None:
            if "VLLM_AUX_OUTPUT_HOST_POOL_BYTES" not in os.environ:
                self._array_pool.resize(self._estimate_host_pool_bytes(kv_cache_config))
            if getattr(store, "_supports_mr_multi_put", False):
                self._array_pool.attach_mr_store(store)
        self._writer = AuxObjectWriter(
            store,
            timeout_s=object_put_timeout_s(),
        )

    def _owns_output(self) -> bool:
        return self._writer is not None

    def _needs_input_ids(self) -> bool:
        return True

    def _track_output(self, pending: PendingAuxOutput) -> None:
        runs: dict[str, _ObjectRun] = {}
        for request_id in pending.request_ids:
            run = self._runs[request_id]
            run.pending_count += 1
            runs[request_id] = run
        pending.runs = runs

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Add one consumed R3 snapshot to the runs it covers and write the
        objects whose rows are all there. Returns no rows."""
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        immediate_release: list[np.ndarray] = []
        deferred_sent: list[np.ndarray] = []
        writer: AuxObjectWriter | None = None
        has_submission = False
        with self._lock:
            try:
                if self._writer is None or pending not in self._pending_outputs:
                    return {}
                routed_experts = pending.routed_experts
                field_arrays = pending.field_arrays
                extra_meta = pending.extra_metadata or None
                input_ids = pending.input_ids
                for request_id, token_start, _, _, kept in pending.kept_slices():
                    if kept.start == kept.stop:
                        continue
                    assert input_ids is not None
                    fields: dict[str, np.ndarray] = {"token_ids": input_ids[kept]}
                    if routed_experts is not None:
                        fields["routed_experts"] = routed_experts[kept]
                    fields.update((n, a[kept]) for n, a in field_arrays.items())
                    run = pending.runs[request_id]
                    run.add(
                        token_start,
                        fields,
                        extra_metadata=extra_meta,
                        deferred_sent=deferred_sent,
                    )
                    objects.extend(run.take_ready(recyclable=recyclable))
                writer = self._writer
            finally:
                if pending in self._pending_outputs:
                    self._pending_outputs.remove(pending)
                    for run in pending.runs.values():
                        run.pending_count = max(0, run.pending_count - 1)
                pending.routed_experts_gpu = None
                pending.field_tensors_gpu.clear()
                pending.input_ids_gpu = None
            for run in pending.runs.values():
                if run.finished and run.pending_count == 0:
                    imm, sent = run.drain_blocks()
                    immediate_release.extend(imm)
                    deferred_sent.extend(sent)
            has_submission = self._enqueue_submission_locked(
                writer, objects, recyclable, deferred_sent
            )
        if immediate_release and self._array_pool is not None:
            self._array_pool.release(immediate_release)
        if has_submission:
            self._drain_submit_queue()
        return {}

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        writer = self._writer
        return (writer.take_dropped() or None) if writer is not None else None

    def flush(self, timeout_s: float | None = None) -> None:
        """Wait for all queued asynchronous object-store writes to complete."""
        self._drain_submit_queue()
        writer = self._writer
        if writer is not None:
            writer.flush(timeout_s=timeout_s)

    def _flush_deferred_put(self, deferred: bool) -> None:
        if deferred:
            self._drain_submit_queue()

    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> bool:
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        immediate_release: list[np.ndarray] = []
        deferred_sent: list[np.ndarray] = []
        # Mark settled finished runs before `take_ready` so single-block and
        # tail writes evict and recycle all of their blocks in one pass.
        if metadata.finished_requests:
            for request_id in metadata.finished_requests:
                run = self._runs.get(request_id)
                if run is not None and run.pending_count == 0:
                    run.finished = True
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
            for stale_run in self._runs.values():
                imm, sent = stale_run.drain_blocks()
                immediate_release.extend(imm)
                deferred_sent.extend(sent)
            self._runs.clear()
            self._generation = metadata.generation
        pool = self._array_pool
        if metadata.finished_requests:
            for request_id in metadata.finished_requests:
                finished_run = self._runs.pop(request_id)
                if finished_run.pending_count > 0:
                    finished_run.finished = True
                else:
                    imm, sent = finished_run.drain_blocks()
                    immediate_release.extend(imm)
                    deferred_sent.extend(sent)
        if metadata.object_runs:
            for request_id in metadata.object_runs:
                if (prev_run := self._runs.get(request_id)) is not None:
                    if prev_run.pending_count > 0:
                        prev_run.finished = True
                    else:
                        imm, sent = prev_run.drain_blocks()
                        immediate_release.extend(imm)
                        deferred_sent.extend(sent)
                self._runs[request_id] = _ObjectRun(
                    metadata.object_block_size, array_pool=pool
                )
        if immediate_release and pool is not None:
            pool.release(immediate_release)
        return self._enqueue_submission_locked(
            self._writer, objects, recyclable, deferred_sent
        )

    def _close_output_storage(self) -> Callable[[], None]:
        writer, self._writer = self._writer, None
        self._runs.clear()
        if self._submit_queue is not None:
            self._submit_queue.clear()
        array_pool = self._array_pool

        def _cleanup() -> None:
            try:
                if writer is not None:
                    writer.close()
            finally:
                if array_pool is not None and (writer is None or not writer.is_alive()):
                    array_pool.clear()

        return _cleanup


def get_aux_output_connector(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> AuxOutputWorkerConnector:
    """The worker connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    if vllm_config.aux_output_config.object_key_prefix is not None:
        return ObjectAuxOutputWorkerConnector(model=model, vllm_config=vllm_config)
    return InlineAuxOutputWorkerConnector(model=model, vllm_config=vllm_config)
