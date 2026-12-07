# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared object stores that deliver auxiliary outputs to other processes."""

from __future__ import annotations

import atexit
import contextlib
import json
import math
import mmap
import os
import queue
import threading
import time
import zlib
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import numpy as np
import regex as re
import torch
from safetensors.numpy import load, save

from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

logger = init_logger(__name__)


class AuxOutputMetrics:
    """Lightweight, thread-safe observability counters for AuxOutput I/O.

    Tracks:
      - `aux_write_bytes`: cumulative payload bytes successfully written.
      - `aux_dedup_hit_ratio`: cross-replica `batch_is_exist` hit rate.
      - `aux_mr_slab_bytes`: live registered RDMA Memory Region bytes.
      - `aux_cp_read_amp`: fetched-tokens / requested-tokens read amplification.
      - `aux_dropped_count`: cumulative objects marked `.dropped`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.write_bytes: int = 0
        self.dedup_checked: int = 0
        self.dedup_hits: int = 0
        self.mr_slab_bytes: int = 0
        self.cp_fetched_tokens: int = 0
        self.cp_requested_tokens: int = 0
        self.dropped_count: int = 0

    def record_write(self, nbytes: int) -> None:
        if nbytes <= 0:
            return
        with self._lock:
            self.write_bytes += nbytes

    def record_dedup(self, checked: int, hits: int) -> None:
        if checked <= 0:
            return
        with self._lock:
            self.dedup_checked += checked
            self.dedup_hits += hits

    def record_mr_slab_delta(self, delta_bytes: int) -> None:
        if delta_bytes == 0:
            return
        with self._lock:
            self.mr_slab_bytes = max(0, self.mr_slab_bytes + delta_bytes)

    def record_cp_read(self, fetched_tokens: int, requested_tokens: int) -> None:
        if requested_tokens <= 0:
            return
        with self._lock:
            self.cp_fetched_tokens += fetched_tokens
            self.cp_requested_tokens += requested_tokens

    def record_dropped(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            self.dropped_count += count

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            dedup_ratio = (
                self.dedup_hits / self.dedup_checked if self.dedup_checked else 0.0
            )
            cp_amp = (
                self.cp_fetched_tokens / self.cp_requested_tokens
                if self.cp_requested_tokens
                else 1.0
            )
            return {
                "aux_write_bytes": self.write_bytes,
                "aux_dedup_hit_ratio": dedup_ratio,
                "aux_mr_slab_bytes": self.mr_slab_bytes,
                "aux_cp_read_amp": cp_amp,
                "aux_dropped_count": self.dropped_count,
            }

    def reset(self) -> None:
        with self._lock:
            self.write_bytes = 0
            self.dedup_checked = 0
            self.dedup_hits = 0
            self.mr_slab_bytes = 0
            self.cp_fetched_tokens = 0
            self.cp_requested_tokens = 0
            self.dropped_count = 0


_AUX_METRICS = AuxOutputMetrics()


def get_aux_output_metrics() -> dict[str, int | float]:
    """Return a snapshot of process-wide AuxOutput observability counters."""
    return _AUX_METRICS.snapshot()


def reset_aux_output_metrics() -> None:
    """Reset process-wide AuxOutput observability counters (for tests/steps)."""
    _AUX_METRICS.reset()


class AuxObjectStore(Protocol):
    """A store of immutable objects that outlive the processes writing and
    reading them. Keys are opaque strings. Writing a key that exists succeeds
    and keeps the object written first. A refusal that may succeed later
    raises `vllm.distributed.aux_output_connector.store.BlockObjectStoreError`
    and is retried until the batch's deadline;
    any other exception drops the batch. The class connects with the
    classmethod `create(**object_store_extra_config)`; the engine calls
    `put_batch`, `remove_prefix` and `close` from one writer thread."""

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None: ...

    def get(self, key: str) -> bytes | None:
        """Return the object, or `None` if it does not exist (yet)."""

    def remove_prefix(self, prefix: str) -> None:
        """Remove the objects whose keys start with `prefix`, as built by
        `aux_prefix` or `aux_salt_prefix`."""

    def remove(self, keys: Sequence[str]) -> None:
        """Remove the objects `keys`; keys that do not exist are skipped."""

    def close(self) -> None: ...


def create_aux_object_store(name: str, extra_config: dict[str, Any]) -> AuxObjectStore:
    """Connect the object store `name`: `"mooncake"`, or the qualified name of
    a class that implements `AuxObjectStore`, with `extra_config` as the
    keyword arguments of its `create`."""
    if name == "mooncake":
        return MooncakeAuxObjectStore.create(**extra_config)
    if not all(name.split(".")) or "." not in name:
        raise ValueError(
            f"object_store {name!r} is neither 'mooncake' nor a qualified class name."
        )
    return resolve_obj_by_qualname(name).create(**extra_config)


_NO_AVAILABLE_HANDLE = -200
_MC_KEY_NOT_FOUND = -704
_MC_BUFFER_TOO_SMALL = -600
_MR_MIN_SLAB_BYTES = 64 * 1024 * 1024
_MR_ALIGN = 4096
_READ_MR_SLOTS = (200, 201)
_READ_MR_MIN_SLOT_CAP = 256 * 1024
_READ_MR_PIPE_CHUNK = 64
_READ_MR_TARGET_SLAB_BYTES = 96 * 1024 * 1024


class _MRSlab:
    """Page-aligned, pre-faulted memory region registered as an RDMA MR.
    When `pin_cuda=True` on CUDA hosts, allocates directly via `torch.empty(...,
    pin_memory=True)` (`cudaHostAlloc`) so PyTorch `copy_(non_blocking=True)`
    uses true async hardware GPU DMA straight into the Mooncake RDMA MR."""

    def __init__(self, nbytes: int, *, pin_cuda: bool = False) -> None:
        aligned = (max(nbytes, _MR_MIN_SLAB_BYTES) + _MR_ALIGN - 1) & ~(_MR_ALIGN - 1)
        self._mm: mmap.mmap | None = None
        self.torch_buf: torch.Tensor | None = None
        self.cuda_pinned: bool = False
        if pin_cuda and torch.cuda.is_available():
            try:
                buf = torch.empty(aligned, dtype=torch.uint8, pin_memory=True)
                self.torch_buf = buf
                self.arr: np.ndarray | None = buf.numpy()
                self.ptr: int = int(buf.data_ptr())
                self.nbytes: int = aligned
                self.cuda_pinned = True
                return
            except Exception as e:
                logger.debug(
                    "CUDA pinned MR slab allocation failed (%s); falling back to mmap.",
                    e,
                )
        self._mm = mmap.mmap(
            -1,
            aligned,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        self.arr = np.frombuffer(self._mm, dtype=np.uint8)
        # Pre-fault every 4 KiB page on the local NUMA node before MR registration.
        self.arr[::4096] = 0
        self.ptr = int(self.arr.ctypes.data)
        self.nbytes = aligned

    def close(self, unregister_fn: Any = None) -> None:
        if self._mm is None and self.torch_buf is None:
            return
        if unregister_fn is not None and self.ptr:
            try:
                unregister_fn(self.ptr)
            except Exception as e:
                logger.warning("Failed to unregister Mooncake MR buffer: %s", e)
        self.arr = None
        self.ptr = 0
        self.cuda_pinned = False
        self.torch_buf = None
        if self._mm is not None:
            with contextlib.suppress(BufferError):
                self._mm.close()
            self._mm = None


class MooncakeAuxObjectStore:
    """`AuxObjectStore` on a standalone Mooncake store."""

    def __init__(
        self,
        store: Any,
        replicate_config: Any,
        *,
        checksum_algo: str | None = None,
    ) -> None:
        self._store = store
        self._replicate_config = replicate_config
        self._checksum_algo = checksum_algo
        # Native MooncakeDistributedStore consumes Python Buffer views in C++
        # and exposes pre-registered MR RDMA (`register_buffer`/`batch_put_from`).
        self._accepts_buffer_view = type(store).__module__.startswith("mooncake")
        self._supports_mr_put = (
            self._accepts_buffer_view
            and callable(getattr(store, "register_buffer", None))
            and callable(getattr(store, "batch_put_from", None))
        )
        self._supports_mr_multi_put = self._supports_mr_put and callable(
            getattr(store, "batch_put_from_multi_buffers", None)
        )
        self._supports_mr_get = (
            self._accepts_buffer_view
            and callable(getattr(store, "register_buffer", None))
            and callable(getattr(store, "batch_get_into", None))
        )
        self._mr_slabs: dict[int, _MRSlab] = {}
        self._arena_slabs: list[_MRSlab] = []
        self._external_mrs: dict[int, int] = {}
        self._registered_ranges: tuple[tuple[int, int], ...] = ()
        self._tracked_mr_bytes: int = 0
        self._mr_lock = threading.Lock()
        self._read_mr_slots: queue.Queue[int] = queue.Queue()
        for slot in _READ_MR_SLOTS:
            self._read_mr_slots.put(slot)
        self._read_slot_cap: int = 0

    @classmethod
    def create(
        cls,
        config_path: str | None = None,
        hard_pin: bool = False,
        local_hostname: str | None = None,
        checksum_algo: str | None = None,
    ) -> MooncakeAuxObjectStore:
        """Connect with the Mooncake configuration file `config_path`, or the
        one at `MOONCAKE_CONFIG_PATH` if it is `None`, with a master and pool
        separate from any Mooncake KV store. Objects are written hard-pinned if
        `hard_pin`, for a memory-only store; by default they are not pinned, for
        a store that offloads to SSD on eviction."""
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig

        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
            rdma_utils,
        )
        from vllm.distributed.mooncake_store import (
            MooncakeStoreConfig,
            setup_mooncake_store,
        )
        from vllm.utils.network_utils import get_ip

        config = (
            MooncakeStoreConfig.load_from_config()
            if config_path is None
            else MooncakeStoreConfig.from_file(config_path)
        )
        if config.mode != "standalone-store":
            raise ValueError(
                "Auxiliary-output objects must outlive the clients that write "
                "and read them: set mode to 'standalone-store' in the Mooncake "
                "configuration."
            )
        store = MooncakeDistributedStore()
        host = local_hostname or get_ip()
        setup_mooncake_store(
            store, config, rdma_utils.get_requester_local_hostname(host)
        )
        replicate_config = ReplicateConfig()
        replicate_config.with_hard_pin = hard_pin
        return cls(store, replicate_config, checksum_algo=checksum_algo)

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        """Write every object; raise `BlockObjectStoreError` if Mooncake has no
        room for them (`NO_AVAILABLE_HANDLE`), `RuntimeError` on other errors."""
        code = self._store.put_batch(list(keys), list(values), self._replicate_config)
        if code:
            error = (
                BlockObjectStoreError if code == _NO_AVAILABLE_HANDLE else RuntimeError
            )
            raise error(
                f"Mooncake failed to write {len(keys)} auxiliary-output "
                f"objects from {keys[0]!r}: {code}"
            )

    def _rebuild_registered_ranges_locked(self) -> None:
        ranges: list[tuple[int, int]] = []
        for s in self._mr_slabs.values():
            if s.ptr and s.nbytes:
                ranges.append((s.ptr, s.ptr + s.nbytes))
        for s in self._arena_slabs:
            if s.ptr and s.nbytes:
                ranges.append((s.ptr, s.ptr + s.nbytes))
        for ptr, sz in self._external_mrs.items():
            if ptr and sz:
                ranges.append((ptr, ptr + sz))
        self._registered_ranges = tuple(ranges)
        total_bytes = sum(hi - lo for lo, hi in ranges)
        if total_bytes != self._tracked_mr_bytes:
            _AUX_METRICS.record_mr_slab_delta(total_bytes - self._tracked_mr_bytes)
            self._tracked_mr_bytes = total_bytes

    def is_mr_registered(self, arr: np.ndarray) -> bool:
        """Return True iff `arr` is C-contiguous and fully backed by a memory
        region already registered with Mooncake RDMA."""
        if not arr.flags["C_CONTIGUOUS"]:
            return False
        nbytes = arr.nbytes
        if nbytes == 0:
            return True
        ptr = int(arr.ctypes.data)
        end = ptr + nbytes
        return any(lo <= ptr and end <= hi for lo, hi in self._registered_ranges)

    def register_mr_slab(
        self, nbytes: int, *, pin_cuda: bool = False
    ) -> tuple[np.ndarray, int] | None:
        """Allocate and register a persistent RDMA MR arena slab owned by this
        store (unregistered automatically in `close`)."""
        if not (self._supports_mr_put or self._supports_mr_get):
            return None
        with self._mr_lock:
            try:
                slab = _MRSlab(nbytes, pin_cuda=pin_cuda)
                rc = self._store.register_buffer(slab.ptr, slab.nbytes)
                if rc != 0:
                    slab.close()
                    return None
                self._arena_slabs.append(slab)
                self._rebuild_registered_ranges_locked()
                assert slab.arr is not None
                return slab.arr, slab.ptr
            except Exception as e:
                logger.warning("Mooncake MR arena registration failed (%s).", e)
                return None

    def alloc_mr_array(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        *,
        pin_cuda: bool = False,
    ) -> np.ndarray:
        """Allocate a C-contiguous NumPy array backed by a registered RDMA MR
        slab (transparently falling back to `np.empty` on non-MR stores)."""
        dt = np.dtype(dtype)
        count = math.prod(shape)
        nbytes = count * dt.itemsize
        slab_pair = self.register_mr_slab(max(nbytes, 64), pin_cuda=pin_cuda)
        if slab_pair is None:
            return np.empty(shape, dtype=dt)
        return np.frombuffer(slab_pair[0], dtype=dt, count=count).reshape(shape)

    def register_external_buffer(self, arr: np.ndarray) -> bool:
        """Register a caller-owned C-contiguous NumPy array with Mooncake RDMA
        for zero-copy direct `get_into_ranges` or scatter-gather writes."""
        if not (self._supports_mr_put or self._supports_mr_get):
            return False
        if not arr.flags["C_CONTIGUOUS"] or arr.nbytes == 0:
            return False
        ptr = int(arr.ctypes.data)
        nbytes = arr.nbytes
        with self._mr_lock:
            if ptr in self._external_mrs and self._external_mrs[ptr] >= nbytes:
                return True
            try:
                rc = self._store.register_buffer(ptr, nbytes)
                if rc != 0:
                    return False
                self._external_mrs[ptr] = nbytes
                self._rebuild_registered_ranges_locked()
                return True
            except Exception:
                return False

    def unregister_external_buffer(self, arr: np.ndarray) -> None:
        ptr = int(arr.ctypes.data)
        with self._mr_lock:
            if ptr not in self._external_mrs:
                return
            del self._external_mrs[ptr]
            unreg = getattr(self._store, "unregister_buffer", None)
            if callable(unreg):
                with contextlib.suppress(Exception):
                    unreg(ptr)
            self._rebuild_registered_ranges_locked()

    def _acquire_mr_slab_obj(
        self, slot: int, min_bytes: int, *, pin_cuda: bool = False
    ) -> _MRSlab | None:
        if not (self._supports_mr_put or self._supports_mr_get):
            return None
        want_cuda = pin_cuda and torch.cuda.is_available()
        with self._mr_lock:
            slab = self._mr_slabs.get(slot)
            if (
                slab is not None
                and slab.nbytes >= min_bytes
                and slab.arr is not None
                and (not want_cuda or slab.cuda_pinned)
            ):
                return slab
            new_size = max(min_bytes, slab.nbytes * 2 if slab is not None else 0)
            if slab is not None:
                slab.close(getattr(self._store, "unregister_buffer", None))
                del self._mr_slabs[slot]
            try:
                new_slab = _MRSlab(new_size, pin_cuda=pin_cuda)
                rc = self._store.register_buffer(new_slab.ptr, new_slab.nbytes)
                if rc != 0:
                    new_slab.close()
                    logger.warning(
                        "Mooncake register_buffer(%d B) returned %s; falling back to "
                        "non-MR path.",
                        new_slab.nbytes,
                        rc,
                    )
                    self._supports_mr_put = False
                    self._supports_mr_get = False
                    return None
                self._mr_slabs[slot] = new_slab
                self._rebuild_registered_ranges_locked()
                return new_slab
            except Exception as e:
                logger.warning(
                    "Mooncake MR slab registration failed (%s); falling back to "
                    "non-MR path.",
                    e,
                )
                self._supports_mr_put = False
                self._supports_mr_get = False
                return None

    def acquire_mr_slab(
        self, slot: int, min_bytes: int, *, pin_cuda: bool = False
    ) -> tuple[np.ndarray, int] | None:
        """Return a registered `(uint8_view, base_ptr)` RDMA MR slab for `slot`,
        or `None` if MR registration is unavailable."""
        slab = self._acquire_mr_slab_obj(slot, min_bytes, pin_cuda=pin_cuda)
        if slab is None or slab.arr is None:
            return None
        return slab.arr, slab.ptr

    def acquire_mr_tensor(
        self, slot: int, min_bytes: int
    ) -> tuple[torch.Tensor, np.ndarray, int] | None:
        """Return a CUDA-pinned registered `(uint8_tensor, uint8_view, base_ptr)`
        RDMA MR slab so GPU DMA writes directly into the RDMA MR."""
        slab = self._acquire_mr_slab_obj(slot, min_bytes, pin_cuda=True)
        if slab is None or slab.arr is None:
            return None
        tensor = (
            slab.torch_buf if slab.torch_buf is not None else torch.from_numpy(slab.arr)
        )
        return tensor, slab.arr, slab.ptr

    def read_pipe_chunk_size(self, sample_keys: Sequence[str]) -> int:
        """Choose a pipeline chunk count bounded by `_READ_MR_TARGET_SLAB_BYTES`
        so large objects (e.g. 16-32 MiB) do not allocate multi-GiB Read MR
        slabs and still overlap RDMA transfer with CPU decode."""
        cap = self._read_slot_cap
        if cap <= 0:
            get_size = getattr(self._store, "get_size", None)
            if callable(get_size):
                for k in sample_keys[:4]:
                    try:
                        sz = int(get_size(k))
                    except Exception:
                        sz = 0
                    if sz > 0:
                        cap = max(
                            _READ_MR_MIN_SLOT_CAP,
                            ((int(sz * 1.25) + 65535) & ~65535),
                        )
                        self._read_slot_cap = cap
                        break
        if cap <= 0:
            return _READ_MR_PIPE_CHUNK
        return max(4, min(_READ_MR_PIPE_CHUNK, _READ_MR_TARGET_SLAB_BYTES // cap))

    def rent_read_mr_slot(self) -> int:
        return self._read_mr_slots.get()

    def return_read_mr_slot(self, slot: int) -> None:
        self._read_mr_slots.put(slot)

    def get_batch_into_mr(
        self, keys: Sequence[str], slot: int
    ) -> list[memoryview | bytes | None]:
        """Zero-copy RDMA read directly into pre-registered Read MR `slot` via
        `batch_get_into`. Caller MUST finish consuming the returned views before
        calling `return_read_mr_slot(slot)`."""
        key_list = list(keys)
        if not key_list:
            return []
        if not self._supports_mr_get:
            return self.get_batch_views(key_list)
        slot_cap = self._read_slot_cap
        if slot_cap <= 0:
            probed = 0
            get_size = getattr(self._store, "get_size", None)
            if callable(get_size):
                for k in key_list[:4]:
                    try:
                        sz = int(get_size(k))
                    except Exception:
                        sz = 0
                    if sz > probed:
                        probed = sz
                        break
            if probed > 0:
                slot_cap = max(
                    _READ_MR_MIN_SLOT_CAP,
                    ((int(probed * 1.25) + 65535) & ~65535),
                )
                self._read_slot_cap = slot_cap
            else:
                # Keys may not exist yet; fall back to normal fetch/wait path.
                return self.get_batch_views(key_list)
        slab_pair = self.acquire_mr_slab(slot, len(key_list) * slot_cap)
        if slab_pair is None:
            return self.get_batch_views(key_list)
        slab_arr, slab_ptr = slab_pair
        ptrs = [slab_ptr + i * slot_cap for i in range(len(key_list))]
        sizes = [slot_cap] * len(key_list)
        rcs = self._store.batch_get_into(key_list, ptrs, sizes)
        views: list[memoryview | bytes | None] = [None] * len(key_list)
        oversized_idx: list[int] = []
        for i, rc in enumerate(rcs):
            if rc > 0:
                views[i] = memoryview(slab_arr[i * slot_cap : i * slot_cap + rc])
            elif rc == _MC_BUFFER_TOO_SMALL:
                oversized_idx.append(i)
            elif rc == _MC_KEY_NOT_FOUND or rc <= 0:
                views[i] = None
        if oversized_idx:
            over_keys = [key_list[i] for i in oversized_idx]
            over_vals = self.get_batch_views(over_keys)
            max_seen = slot_cap
            for i, val in zip(oversized_idx, over_vals, strict=True):
                views[i] = val
                if val is not None and len(val) > max_seen:
                    max_seen = len(val)
            if max_seen > self._read_slot_cap:
                self._read_slot_cap = (int(max_seen * 1.25) + 65535) & ~65535
        return views

    def put_batch_from_mr_multi(
        self,
        keys: Sequence[str],
        ptr_lists: Sequence[Sequence[int]],
        size_lists: Sequence[Sequence[int]],
    ) -> None:
        """Zero-copy scatter-gather RDMA write from multiple pre-registered MR
        buffers per key via `batch_put_from_multi_buffers`."""
        codes = self._store.batch_put_from_multi_buffers(
            list(keys),
            [list(ps) for ps in ptr_lists],
            [list(ss) for ss in size_lists],
            self._replicate_config,
        )
        bad = [c for c in codes if c]
        if bad:
            error = (
                BlockObjectStoreError
                if any(c == _NO_AVAILABLE_HANDLE for c in bad)
                else RuntimeError
            )
            raise error(
                f"Mooncake failed to scatter-gather MR-write {len(keys)} "
                f"auxiliary-output objects from {keys[0]!r}: {bad[0]}"
            )

    def put_batch_from_mr(
        self, keys: Sequence[str], ptrs: Sequence[int], sizes: Sequence[int]
    ) -> None:
        """Zero-copy RDMA write from pre-registered MR addresses."""
        codes = self._store.batch_put_from(
            list(keys), list(ptrs), list(sizes), self._replicate_config
        )
        bad = [c for c in codes if c]
        if bad:
            error = (
                BlockObjectStoreError
                if any(c == _NO_AVAILABLE_HANDLE for c in bad)
                else RuntimeError
            )
            raise error(
                f"Mooncake failed to MR-write {len(keys)} auxiliary-output "
                f"objects from {keys[0]!r}: {bad[0]}"
            )

    def batch_is_exist(self, keys: Sequence[str]) -> list[bool]:
        """Return whether each key already exists in Mooncake."""
        key_list = list(keys)
        if not key_list:
            return []
        exist_fn = getattr(self._store, "batch_is_exist", None)
        if callable(exist_fn):
            raw = exist_fn(key_list)
            if isinstance(raw, list) and len(raw) == len(key_list):
                return [v == 1 for v in raw]
        return [False] * len(key_list)

    def get(self, key: str) -> bytes | None:
        """Return the object, or `None` if it does not exist."""
        return self._store.get(key) or None

    def get_batch(self, keys: Sequence[str]) -> list[bytes | None]:
        """Return each object in `keys`, or `None` for any key not present."""
        key_list = list(keys)
        if not key_list:
            return []
        batch_fn = getattr(self._store, "get_batch", None)
        if callable(batch_fn):
            raw = batch_fn(key_list)
            if isinstance(raw, list) and len(raw) == len(key_list):
                return [item or None for item in raw]
        return [self.get(key) for key in key_list]

    def get_batch_views(self, keys: Sequence[str]) -> list[memoryview | bytes | None]:
        """Zero-copy batch read via `batch_get_buffer` when supported."""
        key_list = list(keys)
        if not key_list:
            return []
        if self._accepts_buffer_view:
            buf_fn = getattr(self._store, "batch_get_buffer", None)
            if callable(buf_fn):
                raw = buf_fn(key_list)
                if isinstance(raw, list) and len(raw) == len(key_list):
                    views: list[memoryview | bytes | None] = []
                    for h in raw:
                        if h is None:
                            views.append(None)
                            continue
                        mv = memoryview(h)
                        views.append(mv if len(mv) > 0 else None)
                    return views
        return self.get_batch(key_list)

    def remove_prefix(self, prefix: str) -> None:
        if (code := self._store.remove_by_regex(f"^{_escape(prefix)}", True)) < 0:
            raise RuntimeError(
                f"Mooncake failed to remove the objects under {prefix!r}: {code}"
            )

    def remove(self, keys: Sequence[str]) -> None:
        key_list = list(keys)
        if not key_list:
            return
        batch_fn = getattr(self._store, "batch_remove", None)
        if callable(batch_fn):
            batch_fn(key_list, True)
            return
        for key in key_list:
            self._store.remove(key, True)

    def close(self) -> None:
        with self._mr_lock:
            unreg = getattr(self._store, "unregister_buffer", None)
            for slab in self._mr_slabs.values():
                slab.close(unreg)
            self._mr_slabs.clear()
            for slab in self._arena_slabs:
                slab.close(unreg)
            self._arena_slabs.clear()
            if callable(unreg):
                for ptr in list(self._external_mrs):
                    with contextlib.suppress(Exception):
                        unreg(ptr)
            self._external_mrs.clear()
            self._rebuild_registered_ranges_locked()
        self._store.close()


_REGEX_SYNTAX = re.compile(r"[\\^$.*+?()[\]{}|]")


def _escape(text: str) -> str:
    return _REGEX_SYNTAX.sub(r"\\\g<0>", text)


def aux_prefix(key_prefix: str) -> str:
    """Key prefix of every object under `key_prefix`."""
    return f"{key_prefix}/"


DEFAULT_AUX_SALT_DIR = "@none"
"""The key directory of the objects of requests without a cache salt, shared
by all of them; `aux_salt_dir` never returns it for a salt."""

EMPTY_AUX_SALT_DIR = "@empty"
"""The key directory of the objects of requests with the empty cache salt
`""`, so that every key directory is non-empty."""


def aux_salt_dir(cache_salt: str | None) -> str:
    """The key directory of the objects of requests with the client cache salt
    `cache_salt`: the salt percent-encoded (`urllib.parse.quote` with no safe
    characters), so that a directory is non-empty, holds no `/` and no
    directory's keys start with another's; `EMPTY_AUX_SALT_DIR` for `""` and
    `DEFAULT_AUX_SALT_DIR` without a salt."""
    if cache_salt is None:
        return DEFAULT_AUX_SALT_DIR
    return quote(cache_salt, safe="") if cache_salt else EMPTY_AUX_SALT_DIR


def aux_salt_prefix(key_prefix: str, cache_salt: str | None) -> str:
    """Key prefix of every object of the requests with the client cache salt
    `cache_salt`."""
    return f"{key_prefix}/{aux_salt_dir(cache_salt)}/"


_SALT_MARKER = "@"


def aux_object_cache_salt(key_prefix: str, cache_salt: str | None) -> str:
    """The cache salt a request that writes objects under `key_prefix` runs
    with: requests share KV only with the same client cache salt and key
    prefix, never with requests that write no objects or write under another
    prefix."""
    return _SALT_MARKER + json.dumps([key_prefix, cache_salt])


def client_cache_salt(cache_salt: str | None) -> str | None:
    """The client cache salt `aux_object_cache_salt` folded into `cache_salt`.
    A salt that is no such fold is its own client salt."""
    if cache_salt is None or not cache_salt.startswith(_SALT_MARKER):
        return cache_salt
    try:
        _, salt = json.loads(cache_salt[len(_SALT_MARKER) :])
    except (TypeError, ValueError):
        return cache_salt
    return salt if salt is None or isinstance(salt, str) else cache_salt


class AuxObjectCorrupted(ValueError):
    """An object that does not parse or does not match its checksum."""


class AuxRowsMisaligned(ValueError):
    """Rows that are not those of the tokens they were placed next to.

    `index` is the first misaligned row, `position` the position the trainer
    placed it at, and `offset` the position it was computed for minus
    `position`: nonzero for rows shifted against their tokens, 0 for rows of
    other tokens at the same position, such as another sample's."""

    def __init__(self, message: str, index: int, position: int, offset: int):
        super().__init__(message)
        self.index = index
        self.position = position
        self.offset = offset

    def __reduce__(self):
        return type(self), (self.args[0], self.index, self.position, self.offset)


_NP_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype("<i1"): "I8",
    np.dtype("<u1"): "U8",
    np.dtype("<i2"): "I16",
    np.dtype("<u2"): "U16",
    np.dtype("<i4"): "I32",
    np.dtype("<u4"): "U32",
    np.dtype("<i8"): "I64",
    np.dtype("<u8"): "U64",
    np.dtype("<f2"): "F16",
    np.dtype("<f4"): "F32",
    np.dtype("<f8"): "F64",
    np.dtype("?"): "BOOL",
}
_SAFETENSORS_TO_NP_DTYPE: dict[str, np.dtype[Any]] = {
    v: k for k, v in _NP_TO_SAFETENSORS_DTYPE.items()
}


def _prepare_safetensors(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "crc32",
) -> tuple[bytes, int, list[np.ndarray]] | bytes:
    """Plan a standard little-endian Safetensors payload with checksum metadata.

    Returns `(header_bytes, total_size, ordered_arrays)` for zero-copy writing
    into any target buffer, or falls back to `safetensors.numpy.save` bytes for
    unsupported dtypes.
    """
    ready: dict[str, np.ndarray] = {}
    for name, a in fields.items():
        le_dtype = a.dtype.newbyteorder("<")
        ready[name] = (
            a
            if a.flags["C_CONTIGUOUS"] and a.dtype == le_dtype
            else np.ascontiguousarray(a, le_dtype)
        )
    algo = _resolve_checksum_algo(checksum_algo)
    full_meta = (
        {**metadata, "checksum": "none"}
        if algo == "none"
        else {**metadata, algo: _checksum(ready, metadata, algo)}
    )
    header: dict[str, Any] = {"__metadata__": full_meta}
    arrays: list[np.ndarray] = []
    offset = 0
    for name, a in ready.items():
        st_dtype = _NP_TO_SAFETENSORS_DTYPE.get(a.dtype)
        if st_dtype is None:
            return save(ready, metadata=full_meta)
        nbytes = a.nbytes
        header[name] = {
            "dtype": st_dtype,
            "shape": list(a.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        arrays.append(a)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return header_bytes, 8 + len(header_bytes) + offset, arrays


def _write_safetensors_into(
    dst: np.ndarray, header_bytes: bytes, arrays: list[np.ndarray]
) -> None:
    """Write a planned Safetensors payload into a contiguous uint8 slice."""
    pos = 8 + len(header_bytes)
    dst[:8] = np.frombuffer(len(header_bytes).to_bytes(8, "little"), dtype=np.uint8)
    dst[8:pos] = np.frombuffer(header_bytes, dtype=np.uint8)
    for a in arrays:
        src = a.view(np.uint8).ravel()
        if src.size:
            np.copyto(dst[pos : pos + src.size], src)
            pos += src.size


def _fast_safetensors_load(
    data: bytes,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Zero-copy Safetensors decoder returning read-only NumPy views into `data`."""
    if len(data) < 8:
        raise ValueError("truncated safetensors header length")
    header_size = int.from_bytes(data[:8], "little")
    data_start = 8 + header_size
    if header_size == 0 or data_start > len(data):
        raise ValueError("invalid safetensors header size")
    header_raw = data[8:data_start]
    if not isinstance(header_raw, (bytes, bytearray)):
        header_raw = bytes(header_raw)
    header = json.loads(header_raw)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    raw_meta = header.get("__metadata__")
    metadata: dict[str, str] = raw_meta if isinstance(raw_meta, dict) else {}
    payload_len = len(data) - data_start
    fields: dict[str, np.ndarray] = {}
    max_end = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"invalid tensor header for {name!r}")
        np_dtype = _SAFETENSORS_TO_NP_DTYPE.get(info.get("dtype", ""))
        if np_dtype is None:
            raw_bytes = data if isinstance(data, bytes) else bytes(data)
            return load(raw_bytes), metadata
        shape = tuple(int(d) for d in info["shape"])
        start, end = info["data_offsets"]
        if not (isinstance(start, int) and isinstance(end, int)):
            raise ValueError(f"invalid data_offsets for {name!r}")
        count = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"negative dimension in shape for {name!r}")
            count *= dim
        expected_nbytes = count * np_dtype.itemsize
        if not (0 <= start <= end <= payload_len) or (end - start) != expected_nbytes:
            raise ValueError(f"out-of-bounds tensor offsets for {name!r}")
        if end > max_end:
            max_end = end
        fields[name] = np.frombuffer(
            data, dtype=np_dtype, count=count, offset=data_start + start
        ).reshape(shape)
    if max_end != payload_len:
        raise ValueError("safetensors payload size does not match tensor offsets")
    return fields, metadata


try:
    import xxhash as _xxhash
except ImportError:
    _xxhash = None

try:
    import google_crc32c as _google_crc32c
except ImportError:
    _google_crc32c = None

_CHECKSUM_META_KEYS: tuple[str, ...] = ("xxh3_64", "crc32c", "crc32", "checksum")


def _resolve_checksum_algo(algo: str | None = None) -> str:
    name = (
        algo
        if algo is not None
        else os.environ.get("VLLM_AUX_OUTPUT_CHECKSUM", "crc32")
    ).lower()
    if name == "auto":
        if _xxhash is not None:
            return "xxh3_64"
        return "crc32"
    if name == "none":
        return "none"
    if name == "xxh3_64":
        if _xxhash is None:
            raise RuntimeError("checksum_algo='xxh3_64' requires the 'xxhash' package")
        return "xxh3_64"
    if name == "crc32c":
        if _google_crc32c is None:
            raise RuntimeError(
                "checksum_algo='crc32c' requires the 'google_crc32c' package"
            )
        return "crc32c"
    if name == "crc32":
        return "crc32"
    raise ValueError(
        f"Unsupported auxiliary-output checksum_algo {name!r}; "
        "expected 'crc32', 'crc32c', 'xxh3_64', 'none', or 'auto'."
    )


def _checksum(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    algo: str = "crc32",
) -> str:
    """Checksum of the metadata other than checksum keys, and of the arrays
    with their names, dtypes and shapes. Supports `crc32` (default wire
    compatible), `crc32c` (hardware SSE4.2/VPCLMULQDQ), and `xxh3_64` (SIMD)."""
    rest = sorted((k, v) for k, v in metadata.items() if k not in _CHECKSUM_META_KEYS)
    meta_bytes = json.dumps(rest).encode()
    if algo == "xxh3_64":
        assert _xxhash is not None
        h = _xxhash.xxh3_64(meta_bytes)
        for name in sorted(fields):
            array = np.ascontiguousarray(fields[name])
            h.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
            h.update(memoryview(array).cast("B"))
        return h.hexdigest()
    if algo == "crc32c":
        assert _google_crc32c is not None
        h_c = _google_crc32c.Checksum(meta_bytes)
        for name in sorted(fields):
            array = np.ascontiguousarray(fields[name])
            h_c.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
            h_c.update(memoryview(array).cast("B"))
        return f"{int.from_bytes(h_c.digest(), 'big'):08x}"
    crc = zlib.crc32(meta_bytes)
    for name in sorted(fields):
        array = np.ascontiguousarray(fields[name])
        crc = zlib.crc32(f"{name}:{array.dtype.str}:{array.shape}".encode(), crc)
        crc = zlib.crc32(memoryview(array).cast("B"), crc)
    return f"{crc:08x}"


def _metadata_checksum_algo(metadata: dict[str, str]) -> str | None:
    if metadata.get("checksum") == "none":
        return "none"
    for key in ("xxh3_64", "crc32c", "crc32"):
        if key in metadata:
            return key
    return None


def _load(key: str, data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The arrays and metadata of an object, checked against its checksum.
    Objects written without metadata or with explicit `checksum='none'` (for
    hardware-checksummed RoCEv2 RDMA fabrics) skip software hashing."""
    try:
        fields, metadata = _fast_safetensors_load(data)
    except Exception as e:
        raise AuxObjectCorrupted(
            f"auxiliary-output object {key!r} does not parse"
        ) from e
    if metadata:
        algo = _metadata_checksum_algo(metadata)
        if algo is None or (
            algo != "none" and metadata.get(algo) != _checksum(fields, metadata, algo)
        ):
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} does not match its checksum"
            )
    return fields, metadata


def _get(store: AuxObjectStore, key: str, deadline: float, timeout_s: float) -> bytes:
    sleep_s = 0.001
    while (data := store.get(key)) is None:
        if (reason := store.get(_drop_marker(key))) is not None:
            if (data := store.get(key)) is not None:
                break
            raise BlockObjectStoreError(
                f"auxiliary-output object {key!r} is missing, and the engine "
                f"dropped it: {reason.decode()}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BlockObjectStoreError(
                f"auxiliary-output object {key!r} is missing after {timeout_s}s"
            )
        time.sleep(min(sleep_s, remaining))
        sleep_s = min(sleep_s * 4.0, 0.05)
    return data


def _get_batch(
    store: AuxObjectStore,
    keys: Sequence[str],
    deadline: float,
    timeout_s: float,
    *,
    mr_slot: int | None = None,
) -> dict[str, bytes]:
    """Fetch all `keys` in vectorized batches when the store supports `get_batch`
    (or zero-copy `batch_get_into` into registered Read MR `mr_slot`)."""
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return {}
    mr_fn = (
        getattr(store, "get_batch_into_mr", None)
        if (mr_slot is not None and getattr(store, "_supports_mr_get", False))
        else None
    )
    batch_fn = getattr(store, "get_batch_views", None) or getattr(
        store, "get_batch", None
    )
    if not callable(batch_fn) and not callable(mr_fn):
        return {k: _get(store, k, deadline, timeout_s) for k in unique_keys}
    results: dict[str, bytes] = {}
    missing = unique_keys
    sleep_s = 0.001
    used_mr_once = False
    while missing:
        if callable(mr_fn) and not used_mr_once and mr_slot is not None:
            values = mr_fn(missing, mr_slot)
            used_mr_once = True
        else:
            assert callable(batch_fn)
            values = batch_fn(missing)
        still_missing: list[str] = []
        for k, v in zip(missing, values, strict=True):
            if v is not None:
                results[k] = v
            else:
                still_missing.append(k)
        if not still_missing:
            break
        marker_keys = [_drop_marker(k) for k in still_missing]
        markers = (
            batch_fn(marker_keys)
            if callable(batch_fn)
            else [store.get(mk) for mk in marker_keys]
        )
        for k, reason in zip(still_missing, markers, strict=True):
            if reason is not None:
                if (retry := store.get(k)) is not None:
                    results[k] = retry
                else:
                    raise BlockObjectStoreError(
                        f"auxiliary-output object {k!r} is missing, and the engine "
                        f"dropped it: {reason.decode()}"
                    )
        missing = [k for k in still_missing if k not in results]
        if not missing:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BlockObjectStoreError(
                f"auxiliary-output object {missing[0]!r} is missing after {timeout_s}s"
            )
        time.sleep(min(sleep_s, remaining))
        sleep_s = min(sleep_s * 4.0, 0.05)
    return results


def read_aux_rows(
    store: AuxObjectStore,
    keys: Sequence[str],
    field: str,
    timeout_s: float = 600.0,
) -> np.ndarray:
    """Concatenate `field` of the objects `keys`; wait up to `timeout_s` in
    total for objects still being written, unless the engine dropped them."""
    deadline = time.monotonic() + timeout_s
    parts = [
        _load(key, _get(store, key, deadline, timeout_s))[0][field] for key in keys
    ]
    return np.concatenate(parts) if parts else np.empty(0)


def cp_token_ranges(
    seq_len: int,
    cp_rank: int,
    cp_size: int,
    *,
    zigzag: bool = True,
) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping `[start, end)` token ranges owned by
    `cp_rank` out of `cp_size` Context Parallel ranks.

    With `zigzag=True` (Megatron load-balanced CP), partitions `[0, seq_len)`
    into `2 * cp_size` equal chunks and assigns `(cp_rank, 2*cp_size-1-cp_rank)`.
    With `zigzag=False`, partitions into `cp_size` contiguous chunks."""
    if cp_size < 1 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP rank/size: cp_rank={cp_rank}, cp_size={cp_size}")
    if seq_len <= 0:
        return []
    if cp_size == 1:
        return [(0, seq_len)]
    if not zigzag:
        if seq_len % cp_size != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be divisible by cp_size ({cp_size})"
            )
        chunk = seq_len // cp_size
        start = cp_rank * chunk
        return [(start, start + chunk)]
    num_chunks = 2 * cp_size
    if seq_len % num_chunks != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be divisible by 2 * cp_size ({num_chunks})"
        )
    chunk = seq_len // num_chunks
    first_idx = cp_rank
    second_idx = num_chunks - 1 - cp_rank
    return [
        (first_idx * chunk, (first_idx + 1) * chunk),
        (second_idx * chunk, (second_idx + 1) * chunk),
    ]


def slice_aux_spans(
    spans: Sequence[tuple[str, int, int]],
    token_ranges: Sequence[tuple[int, int]],
) -> list[tuple[str, int, int]]:
    """Intersect `aux_objects` `(key, start, end)` spans against sorted,
    non-overlapping `[r_start, r_end)` token ranges, pruning every object
    that does not overlap a requested range so only needed RDMA objects are
    fetched."""
    if not spans or not token_ranges:
        return []
    ranges = sorted((int(a), int(b)) for a, b in token_ranges if int(b) > int(a))
    if not ranges:
        return []
    for i in range(1, len(ranges)):
        if ranges[i][0] < ranges[i - 1][1]:
            raise ValueError(
                f"token_ranges must be non-overlapping, got "
                f"{ranges[i - 1]} and {ranges[i]}"
            )
    sliced: list[tuple[str, int, int]] = []
    r_idx = 0
    n_ranges = len(ranges)
    for key, start, end in spans:
        while r_idx < n_ranges and ranges[r_idx][1] <= start:
            r_idx += 1
        j = r_idx
        while j < n_ranges and ranges[j][0] < end:
            lo = max(start, ranges[j][0])
            hi = min(end, ranges[j][1])
            if hi > lo:
                sliced.append((key, lo, hi))
            j += 1
    return sliced


def read_aux_spans(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    field: str = "routed_experts",
    timeout_s: float = 600.0,
    *,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read positions `[start, end)` of object `key` for each `(key, start,
    end)`, in order: an `aux_objects` listing as returned, or as spliced onto
    a trajectory. The spans must abut: a gap masks the sample. When
    `token_ranges` is provided (e.g., from `cp_token_ranges`), only objects
    overlapping those ranges are fetched from the store. Return the rows of
    `field`, the token ids they were computed for, and their positions, for
    `verify_aux_rows`. Waits up to `timeout_s` in total for objects that are
    still being written."""
    rows, token_ids, positions, _ = _read_aux_spans_with_metadata(
        store, spans, field=field, timeout_s=timeout_s, token_ranges=token_ranges
    )
    return rows, token_ids, positions


def _rows_to_hidden_tensor(rows: np.ndarray, metadata: dict[str, str]) -> torch.Tensor:
    if rows.size == 0:
        return torch.empty(0)
    tensor = torch.from_numpy(np.ascontiguousarray(rows))
    dtype_name = metadata.get("hidden_states_dtype")
    if dtype_name == "bfloat16" or (dtype_name is None and rows.dtype == np.int16):
        return tensor.view(torch.bfloat16)
    if dtype_name is not None:
        target = getattr(torch, dtype_name, None)
        if isinstance(target, torch.dtype) and tensor.dtype != target:
            return tensor.view(target)
    return tensor


def read_aux_hidden_states(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    timeout_s: float = 600.0,
    *,
    out: np.ndarray | None = None,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Read `"hidden_states"` spans as a CPU `torch.Tensor` with its original
    dtype restored (`bfloat16` rows travel as `int16` bit patterns), plus the
    bound `token_ids` and `positions` for `verify_aux_rows`. Passing a
    pre-allocated `out` NumPy buffer avoids per-call mmap page faults. Passing
    `token_ranges` (e.g., from `cp_token_ranges`) fetches only the objects
    overlapping those ranges."""
    rows, token_ids, positions, metadata = _read_aux_spans_with_metadata(
        store,
        spans,
        field="hidden_states",
        timeout_s=timeout_s,
        out=out,
        token_ranges=token_ranges,
    )
    return _rows_to_hidden_tensor(rows, metadata), token_ids, positions


def read_aux_hidden_states_batch(
    store: AuxObjectStore,
    spans_list: Sequence[Sequence[tuple[str, int, int]]],
    timeout_s: float = 600.0,
    *,
    out: Sequence[np.ndarray] | np.ndarray | None = None,
    token_ranges_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Batch-read `"hidden_states"` for multiple sequences using 2-slab
    double-buffered RDMA `batch_get_into` pipelined with parallel checksum
    verification and scatter-copy into the per-sequence outputs.

    When `token_ranges_list` is supplied (one optional range list per sequence,
    e.g., from `cp_token_ranges`), non-overlapping objects are pruned before
    RDMA `batch_get_into` so each Context Parallel rank transfers only its own
    slice."""
    if not spans_list:
        return []
    if token_ranges_list is not None and len(token_ranges_list) != len(spans_list):
        raise ValueError(
            f"token_ranges_list length ({len(token_ranges_list)}) must match "
            f"spans_list length ({len(spans_list)})"
        )
    # Validate original abutting spans before slicing, then deduplicate keys.
    effective_spans_list: list[Sequence[tuple[str, int, int]]] = []
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for seq_idx, spans in enumerate(spans_list):
        for index, (key, start, _end) in enumerate(spans):
            if index and start != spans[index - 1][2]:
                raise ValueError(
                    f"auxiliary-output span {key!r} starts at {start}, not at the "
                    f"end of the span before it, {spans[index - 1][2]}"
                )
        seq_ranges = (
            token_ranges_list[seq_idx] if token_ranges_list is not None else None
        )
        eff = slice_aux_spans(spans, seq_ranges) if seq_ranges is not None else spans
        effective_spans_list.append(eff)
        for key, _start, _end in eff:
            if key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)

    if not getattr(store, "_supports_mr_get", False) or len(all_keys) < 4:
        results: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
        for idx, spans in enumerate(spans_list):
            seq_out = out[idx] if out is not None else None
            seq_ranges = (
                token_ranges_list[idx] if token_ranges_list is not None else None
            )
            results.append(
                read_aux_hidden_states(
                    store,
                    spans,
                    timeout_s=timeout_s,
                    out=seq_out,
                    token_ranges=seq_ranges,
                )
            )
        return results

    # Map every key to its list of (seq_idx, dst_row_offset, start, end) targets.
    key_targets: dict[str, list[tuple[int, int, int, int]]] = {}
    seq_total_rows: list[int] = []
    for seq_idx, spans in enumerate(effective_spans_list):
        cur = 0
        for key, start, end in spans:
            key_targets.setdefault(key, []).append((seq_idx, cur, start, end))
            cur += end - start
        seq_total_rows.append(cur)

    deadline = time.monotonic() + timeout_s
    chunk_fn = getattr(store, "read_pipe_chunk_size", None)
    pipe_chunk = chunk_fn(all_keys) if callable(chunk_fn) else _READ_MR_PIPE_CHUNK
    chunks = [all_keys[i : i + pipe_chunk] for i in range(0, len(all_keys), pipe_chunk)]

    seq_rows: list[np.ndarray | None] = [
        out[i] if out is not None else None for i in range(len(spans_list))
    ]
    seq_tids: list[np.ndarray | None] = [None] * len(spans_list)
    seq_pos: list[np.ndarray | None] = [None] * len(spans_list)
    seq_meta: list[dict[str, str]] = [{} for _ in spans_list]
    alloc_lock = threading.Lock()

    def _ensure_seq_buffers(
        seq_idx: int,
        row_dtype: np.dtype[Any],
        row_tail: tuple[int, ...],
        tid_dtype: np.dtype[Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_buf = seq_rows[seq_idx]
        t_buf = seq_tids[seq_idx]
        p_buf = seq_pos[seq_idx]
        if r_buf is not None and t_buf is not None and p_buf is not None:
            return r_buf, t_buf, p_buf
        with alloc_lock:
            n_rows = seq_total_rows[seq_idx]
            if seq_rows[seq_idx] is None:
                seq_rows[seq_idx] = np.empty((n_rows, *row_tail), dtype=row_dtype)
            if seq_tids[seq_idx] is None:
                seq_tids[seq_idx] = np.empty(n_rows, dtype=tid_dtype)
            if seq_pos[seq_idx] is None:
                seq_pos[seq_idx] = np.empty(n_rows, dtype=np.int64)
            r_buf = seq_rows[seq_idx]
            t_buf = seq_tids[seq_idx]
            p_buf = seq_pos[seq_idx]
            assert r_buf is not None and t_buf is not None and p_buf is not None
            return r_buf, t_buf, p_buf

    ready_q: queue.Queue[
        tuple[int, list[str], dict[str, bytes]] | BaseException | None
    ] = queue.Queue()
    stop_event = threading.Event()
    rent_fn = store.rent_read_mr_slot  # type: ignore[attr-defined]
    ret_fn = store.return_read_mr_slot  # type: ignore[attr-defined]

    def _fetcher() -> None:
        try:
            for chunk_keys in chunks:
                if stop_event.is_set():
                    break
                slot = rent_fn()
                try:
                    raw_map = _get_batch(
                        store, chunk_keys, deadline, timeout_s, mr_slot=slot
                    )
                except BaseException as exc:
                    ret_fn(slot)
                    ready_q.put(exc)
                    return
                ready_q.put((slot, chunk_keys, raw_map))
        except BaseException as exc:
            ready_q.put(exc)
            return
        ready_q.put(None)

    pool = _get_read_pool()
    fetched_tokens_by_key: dict[str, int] = {}
    ft = threading.Thread(target=_fetcher, daemon=True, name="vllm-aux-mr-reader")
    ft.start()
    try:
        while True:
            item = ready_q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            slot, chunk_keys, raw_map = item
            try:

                def _decode_and_scatter(
                    k: str, raw_map: dict[str, bytes] = raw_map
                ) -> None:
                    fields, metadata = _load(k, raw_map[k])
                    if (
                        _metadata_checksum_algo(metadata) is None
                        or "start" not in metadata
                        or "token_ids" not in fields
                    ):
                        raise AuxObjectCorrupted(
                            f"auxiliary-output object {k!r} has no token ids "
                            "or checksum"
                        )
                    hs_arr = fields["hidden_states"]
                    tid_arr = fields["token_ids"]
                    if len(hs_arr) != len(tid_arr):
                        raise AuxObjectCorrupted(
                            f"auxiliary-output object {k!r} holds {len(hs_arr)} rows "
                            f"of 'hidden_states' for {len(tid_arr)} token ids"
                        )
                    fetched_tokens_by_key[k] = len(tid_arr)
                    first = int(metadata["start"])
                    last = first + len(tid_arr)
                    for seq_idx, dst_off, start, end in key_targets[k]:
                        if not first <= start <= end <= last:
                            raise ValueError(
                                f"positions [{start}, {end}) are not in "
                                f"auxiliary-output object {k!r}, which holds "
                                f"[{first}, {last})"
                            )
                        r_buf, t_buf, p_buf = _ensure_seq_buffers(
                            seq_idx, hs_arr.dtype, hs_arr.shape[1:], tid_arr.dtype
                        )
                        n = end - start
                        if n:
                            np.copyto(
                                r_buf[dst_off : dst_off + n],
                                hs_arr[start - first : end - first],
                            )
                            np.copyto(
                                t_buf[dst_off : dst_off + n],
                                tid_arr[start - first : end - first],
                            )
                            p_buf[dst_off : dst_off + n] = np.arange(
                                start, end, dtype=np.int64
                            )
                        seq_meta[seq_idx] = metadata

                list(pool.map(_decode_and_scatter, chunk_keys))
            finally:
                ret_fn(slot)
    except BaseException:
        stop_event.set()
        while True:
            rem = ready_q.get()
            if rem is None or isinstance(rem, BaseException):
                break
            ret_fn(rem[0])
        raise
    finally:
        ft.join()
    _AUX_METRICS.record_cp_read(
        sum(fetched_tokens_by_key.values()), sum(seq_total_rows)
    )

    out_list: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
    for i in range(len(spans_list)):
        r_arr = seq_rows[i]
        t_arr = seq_tids[i]
        p_arr = seq_pos[i]
        if r_arr is None or t_arr is None or p_arr is None:
            out_list.append(
                (torch.empty(0), np.empty(0, np.int32), np.empty(0, np.int64))
            )
        else:
            out_list.append((_rows_to_hidden_tensor(r_arr, seq_meta[i]), t_arr, p_arr))
    return out_list


_PARALLEL_OBJECT_MIN_COUNT = 4
_PARALLEL_WRITE_MIN_BYTES = 2 * 1024 * 1024
_PARALLEL_READ_MIN_BYTES = 4 * 1024 * 1024
_MAX_SERIALIZE_WORKERS = 4
_MAX_LOAD_WORKERS = max(1, int(os.environ.get("VLLM_AUX_OUTPUT_READ_WORKERS", "8")))
_READ_POOL_LOCK = threading.Lock()
_READ_POOL: ThreadPoolExecutor | None = None


def _get_read_pool() -> ThreadPoolExecutor:
    global _READ_POOL
    pool = _READ_POOL
    if pool is not None:
        return pool
    with _READ_POOL_LOCK:
        if _READ_POOL is None:
            _READ_POOL = ThreadPoolExecutor(
                max_workers=_MAX_LOAD_WORKERS, thread_name_prefix="vllm-aux-load"
            )
            atexit.register(_shutdown_read_pool)
        return _READ_POOL


def _shutdown_read_pool() -> None:
    global _READ_POOL
    with _READ_POOL_LOCK:
        pool, _READ_POOL = _READ_POOL, None
    if pool is not None:
        pool.shutdown(wait=False)


def _serialize_object_to_slice(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    dst_u8: np.ndarray,
    *,
    checksum_algo: str = "crc32",
) -> int | None:
    """Serialize one object directly into a pre-registered MR slab slice."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return None
    header_bytes, total_size, arrays = plan
    if total_size > dst_u8.size:
        return None
    _write_safetensors_into(dst_u8[:total_size], header_bytes, arrays)
    return total_size


def _serialize_object_into(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    scratch: np.ndarray | None,
    *,
    checksum_algo: str = "crc32",
) -> tuple[np.ndarray | None, bytes | memoryview]:
    """Serialize one object into a reusable uint8 scratch buffer (zero glibc
    mmap/munmap per object) and return `(scratch, buffer_view)`."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return scratch, plan
    header_bytes, total_size, arrays = plan
    if scratch is None or scratch.size < total_size:
        alloc_size = max(total_size, (scratch.size * 2) if scratch is not None else 0)
        scratch = np.empty(alloc_size, dtype=np.uint8)
    _write_safetensors_into(scratch[:total_size], header_bytes, arrays)
    return scratch, memoryview(scratch[:total_size])


def _serialize_object(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "crc32",
) -> bytes:
    """Serialize one object's fields to safetensors bytes with checksum metadata."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return plan
    header_bytes, total_size, arrays = plan
    buf = np.empty(total_size, dtype=np.uint8)
    _write_safetensors_into(buf, header_bytes, arrays)
    return buf.tobytes()


def _read_aux_spans_with_metadata(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    *,
    field: str,
    timeout_s: float,
    out: np.ndarray | None = None,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    for index, (key, start, _end) in enumerate(spans):
        if index and start != spans[index - 1][2]:
            raise ValueError(
                f"auxiliary-output span {key!r} starts at {start}, not at the "
                f"end of the span before it, {spans[index - 1][2]}"
            )
    effective_spans = (
        slice_aux_spans(spans, token_ranges) if token_ranges is not None else spans
    )
    if not effective_spans:
        return np.empty(0), np.empty(0, np.int32), np.empty(0, np.int64), {}
    deadline = time.monotonic() + timeout_s
    mr_slot: int | None = None
    keys = [k for k, _, _ in effective_spans]
    if getattr(store, "_supports_mr_get", False) and len(keys) >= 4:
        mr_slot = store.rent_read_mr_slot()  # type: ignore[attr-defined]
    try:
        raw_by_key = _get_batch(store, keys, deadline, timeout_s, mr_slot=mr_slot)
        total_raw_bytes = sum(len(v) for v in raw_by_key.values())
        use_parallel = (
            len(raw_by_key) >= _PARALLEL_OBJECT_MIN_COUNT
            and total_raw_bytes >= _PARALLEL_READ_MIN_BYTES
        )
        loaded: dict[str, tuple[dict[str, np.ndarray], dict[str, str]]] = {}
        if use_parallel:
            unique_keys = list(raw_by_key.keys())
            pool = _get_read_pool()
            decoded = list(pool.map(lambda k: _load(k, raw_by_key[k]), unique_keys))
            loaded = dict(zip(unique_keys, decoded, strict=True))
        row_slices: list[np.ndarray] = []
        tid_slices: list[np.ndarray] = []
        pos_ranges: list[tuple[int, int]] = []
        last_metadata: dict[str, str] = {}
        for key, start, end in effective_spans:
            if (cached := loaded.get(key)) is None:
                cached = _load(key, raw_by_key[key])
                loaded[key] = cached
            fields, metadata = cached
            if (
                _metadata_checksum_algo(metadata) is None
                or "start" not in metadata
                or "token_ids" not in fields
            ):
                raise AuxObjectCorrupted(
                    f"auxiliary-output object {key!r} has no token ids or checksum"
                )
            if len(fields[field]) != len(fields["token_ids"]):
                raise AuxObjectCorrupted(
                    f"auxiliary-output object {key!r} holds {len(fields[field])} rows "
                    f"of {field!r} for {len(fields['token_ids'])} token ids"
                )
            first = int(metadata["start"])
            last = first + len(fields["token_ids"])
            if not first <= start <= end <= last:
                raise ValueError(
                    f"positions [{start}, {end}) are not in auxiliary-output object "
                    f"{key!r}, which holds [{first}, {last})"
                )
            last_metadata = metadata
            row_slices.append(fields[field][start - first : end - first])
            tid_slices.append(fields["token_ids"][start - first : end - first])
            pos_ranges.append((start, end))
        fetched_tokens = sum(len(f["token_ids"]) for f, _ in loaded.values())
        requested_tokens = sum(e - s for s, e in pos_ranges)
        _AUX_METRICS.record_cp_read(fetched_tokens, requested_tokens)
        if not row_slices:
            return np.empty(0), np.empty(0, np.int32), np.empty(0, np.int64), {}
        if len(row_slices) == 1:
            s0, e0 = pos_ranges[0]
            if out is not None:
                np.copyto(out, row_slices[0])
                out_r0 = out
            else:
                out_r0 = np.array(row_slices[0], copy=True, order="C")
            return (
                out_r0,
                np.array(tid_slices[0], copy=True, order="C"),
                np.arange(s0, e0, dtype=np.int64),
                last_metadata,
            )
        total_rows = sum(r.shape[0] for r in row_slices)
        row_dtype = row_slices[0].dtype
        row_tail = row_slices[0].shape[1:]
        out_rows = (
            out
            if out is not None
            else np.empty((total_rows, *row_tail), dtype=row_dtype)
        )
        out_tids = np.empty(total_rows, dtype=tid_slices[0].dtype)
        out_pos = np.empty(total_rows, dtype=np.int64)
        dst_offsets: list[int] = []
        cur = 0
        for r in row_slices:
            dst_offsets.append(cur)
            cur += r.shape[0]
        if (
            len(row_slices) >= _PARALLEL_OBJECT_MIN_COUNT
            and out_rows.nbytes >= _PARALLEL_READ_MIN_BYTES
        ):
            pool = _get_read_pool()

            def _scatter(idx: int) -> None:
                off = dst_offsets[idx]
                src_r = row_slices[idx]
                n = src_r.shape[0]
                if n:
                    np.copyto(out_rows[off : off + n], src_r)
                    np.copyto(out_tids[off : off + n], tid_slices[idx])
                    s_p, e_p = pos_ranges[idx]
                    out_pos[off : off + n] = np.arange(s_p, e_p, dtype=np.int64)

            list(pool.map(_scatter, range(len(row_slices))))
        else:
            for idx, off in enumerate(dst_offsets):
                src_r = row_slices[idx]
                n = src_r.shape[0]
                if n:
                    np.copyto(out_rows[off : off + n], src_r)
                    np.copyto(out_tids[off : off + n], tid_slices[idx])
                    s_p, e_p = pos_ranges[idx]
                    out_pos[off : off + n] = np.arange(s_p, e_p, dtype=np.int64)
        return out_rows, out_tids, out_pos, last_metadata
    finally:
        if mr_slot is not None:
            store.return_read_mr_slot(mr_slot)  # type: ignore[attr-defined]


def _as_writable_tensor(
    value: torch.Tensor | np.ndarray, device: torch.device | None = None
) -> torch.Tensor:
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = np.array(value, copy=True)
    return torch.as_tensor(value, device=device)


def verify_aux_rows(
    token_ids: torch.Tensor | np.ndarray,
    positions: torch.Tensor | np.ndarray,
    row_token_ids: torch.Tensor | np.ndarray,
    row_positions: torch.Tensor | np.ndarray,
    *,
    mask: torch.Tensor | np.ndarray | None = None,
) -> None:
    """Check that the rows placed at `token_ids` and `positions` (a trainer
    rank's inputs, after splicing, packing or context-parallel sharding) were
    computed for these tokens at these positions. `row_token_ids` and
    `row_positions` come from `read_aux_spans` and must go through every step
    that moves the rows, as the rows do. Positions are indices into the token
    sequence the engine was sent. Only the rows where `mask` is true are
    checked, such as the replay mask; all by default. Raises
    `AuxRowsMisaligned`."""
    has_torch = any(
        isinstance(x, torch.Tensor)
        for x in (token_ids, positions, row_token_ids, row_positions, mask)
    )
    if not has_torch:
        expected_np = np.asarray(token_ids).reshape(-1)
        position_np = np.asarray(positions).reshape(-1)
        row_token_np = np.asarray(row_token_ids).reshape(-1)
        row_position_np = np.asarray(row_positions).reshape(-1)
        selected_np = (
            np.ones(expected_np.shape, dtype=bool)
            if mask is None
            else np.asarray(mask).reshape(-1).astype(bool, copy=False)
        )
        arrays = (expected_np, position_np, row_token_np, row_position_np, selected_np)
        if len({a.size for a in arrays}) > 1:
            raise ValueError(
                f"{expected_np.size} token ids, {position_np.size} positions, "
                f"{row_token_np.size} rows bound to {row_position_np.size} positions "
                f"and a mask of {selected_np.size}"
            )
        bad_np = selected_np & (
            (row_token_np != expected_np) | (row_position_np != position_np)
        )
        if not bool(bad_np.any()):
            return
        num_mismatched = int(bad_np.sum())
        index = int(np.flatnonzero(bad_np)[0])
        at = int(position_np[index])
        offset = int(row_position_np[index]) - at
        raise AuxRowsMisaligned(
            f"{num_mismatched} auxiliary-output rows are misaligned; the first, "
            f"row {index} at position {at}, was computed for token "
            f"{int(row_token_np[index])} at position {at + offset} (offset {offset}), "
            f"not token {int(expected_np[index])}",
            index,
            at,
            offset,
        )

    expected = _as_writable_tensor(token_ids).reshape(-1)
    device = expected.device
    position = _as_writable_tensor(positions, device=device).reshape(-1)
    row_token = _as_writable_tensor(row_token_ids, device=device).reshape(-1)
    row_position = _as_writable_tensor(row_positions, device=device).reshape(-1)
    selected = (
        torch.ones_like(expected, dtype=torch.bool)
        if mask is None
        else _as_writable_tensor(mask, device=device).reshape(-1).bool()
    )
    tensors = (expected, position, row_token, row_position, selected)
    if len({t.numel() for t in tensors}) > 1:
        raise ValueError(
            f"{expected.numel()} token ids, {position.numel()} positions, "
            f"{row_token.numel()} rows bound to {row_position.numel()} positions "
            f"and a mask of {selected.numel()}"
        )
    bad = selected & ((row_token != expected) | (row_position != position))
    if not bool(bad.any()):
        return
    num_mismatched = int(bad.sum())
    index = int(bad.nonzero()[0, 0])
    at = int(position[index])
    offset = int(row_position[index]) - at
    raise AuxRowsMisaligned(
        f"{num_mismatched} auxiliary-output rows are misaligned; the first, "
        f"row {index} at position {at}, was computed for token "
        f"{int(row_token[index])} at position {at + offset} (offset {offset}), "
        f"not token {int(expected[index])}",
        index,
        at,
        offset,
    )


def _drop_marker(key: str) -> str:
    return f"{key}.dropped"


_MM_EMBEDS_FIELD = "mm_embeds."
_MM_RAW_DTYPES = {1: "uint8", 2: "int16", 4: "int32", 8: "int64"}


def is_mm_embeds_key(key: str) -> bool:
    """Whether `key`, from an `aux_objects` listing, names an encoder output
    rather than per-token hidden-state or routed-experts rows."""
    return key.rpartition("/")[2].startswith("mm-")


def mm_embeds_fields(embeds: torch.Tensor) -> dict[str, np.ndarray]:
    """The fields of an encoder-output object: the bits of `embeds` under
    `mm_embeds.<torch dtype>`, as NumPy has no bfloat16."""
    raw = getattr(torch, _MM_RAW_DTYPES[embeds.element_size()])
    name = _MM_EMBEDS_FIELD + str(embeds.dtype).removeprefix("torch.")
    return {name: embeds.contiguous().view(raw).numpy()}


def _decode_mm_embeds(
    key: str, raw: bytes | memoryview, *, copy: bool = False
) -> torch.Tensor:
    fields, metadata = _load(key, raw)  # type: ignore[arg-type]
    mm_items = [
        (name, bits)
        for name, bits in fields.items()
        if name.startswith(_MM_EMBEDS_FIELD)
    ]
    if len(mm_items) != 1:
        raise AuxObjectCorrupted(
            f"encoder-output object {key!r} has {len(mm_items)} mm_embeds fields"
        )
    name, bits = mm_items[0]
    dtype = getattr(torch, name.removeprefix(_MM_EMBEDS_FIELD))
    # Copy if read-only (avoids warning) or backed by a reusable MR slab.
    writable = bits.copy() if (copy or not bits.flags.writeable) else bits
    return torch.from_numpy(writable).view(dtype)


def read_aux_mm_embeds(
    store: AuxObjectStore, key: str, timeout_s: float = 600.0
) -> torch.Tensor:
    """Read one encoder-output object written under `key`."""
    raw = _get(store, key, time.monotonic() + timeout_s, timeout_s)
    return _decode_mm_embeds(key, raw)


def read_aux_mm_embeds_batch(
    store: AuxObjectStore,
    keys: Sequence[str],
    timeout_s: float = 600.0,
) -> list[torch.Tensor]:
    """Read multiple encoder-output objects using vectorized RDMA `batch_get_into`
    (double-buffered 2-slab pipelined for large batches) and parallel zero-copy
    safetensors decode + checksum verification."""
    key_list = list(keys)
    if not key_list:
        return []
    deadline = time.monotonic() + timeout_s
    unique_order = list(dict.fromkeys(key_list))
    chunk_fn = getattr(store, "read_pipe_chunk_size", None)
    pipe_chunk = (
        chunk_fn(unique_order)
        if (getattr(store, "_supports_mr_get", False) and callable(chunk_fn))
        else _READ_MR_PIPE_CHUNK
    )
    if getattr(store, "_supports_mr_get", False) and len(unique_order) > pipe_chunk:
        chunks = [
            unique_order[i : i + pipe_chunk]
            for i in range(0, len(unique_order), pipe_chunk)
        ]
        ready_q: queue.Queue[
            tuple[int, list[str], dict[str, bytes]] | BaseException | None
        ] = queue.Queue()
        stop_ev = threading.Event()
        rent_fn = store.rent_read_mr_slot  # type: ignore[attr-defined]
        ret_fn = store.return_read_mr_slot  # type: ignore[attr-defined]

        def _mm_fetcher() -> None:
            try:
                for ck in chunks:
                    if stop_ev.is_set():
                        break
                    sl = rent_fn()
                    try:
                        rm = _get_batch(store, ck, deadline, timeout_s, mr_slot=sl)
                    except BaseException as exc:
                        ret_fn(sl)
                        ready_q.put(exc)
                        return
                    ready_q.put((sl, ck, rm))
            except BaseException as exc:
                ready_q.put(exc)
                return
            ready_q.put(None)

        pool = _get_read_pool()
        ft = threading.Thread(target=_mm_fetcher, daemon=True, name="vllm-aux-mm-rd")
        ft.start()
        decoded: dict[str, torch.Tensor] = {}
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                sl, ck, rm = item
                try:
                    tens = list(
                        pool.map(
                            lambda k, rm=rm: _decode_mm_embeds(k, rm[k], copy=True), ck
                        )
                    )
                    for k, t in zip(ck, tens, strict=True):
                        decoded[k] = t
                finally:
                    ret_fn(sl)
        except BaseException:
            stop_ev.set()
            while True:
                rem = ready_q.get()
                if rem is None or isinstance(rem, BaseException):
                    break
                ret_fn(rem[0])
            raise
        finally:
            ft.join()
        return [decoded[k] for k in key_list]

    mr_slot: int | None = None
    if getattr(store, "_supports_mr_get", False) and len(unique_order) >= 4:
        mr_slot = store.rent_read_mr_slot()  # type: ignore[attr-defined]
    try:
        raw_by_key = _get_batch(
            store, unique_order, deadline, timeout_s, mr_slot=mr_slot
        )
        unique_keys = list(raw_by_key.keys())
        total_bytes = sum(len(v) for v in raw_by_key.values())
        must_copy = mr_slot is not None
        if (
            len(unique_keys) >= _PARALLEL_OBJECT_MIN_COUNT
            and total_bytes >= _PARALLEL_READ_MIN_BYTES
        ):
            pool = _get_read_pool()
            decoded_list = list(
                pool.map(
                    lambda k: _decode_mm_embeds(k, raw_by_key[k], copy=must_copy),
                    unique_keys,
                )
            )
            decoded = dict(zip(unique_keys, decoded_list, strict=True))
        else:
            decoded = {
                k: _decode_mm_embeds(k, raw_by_key[k], copy=must_copy)
                for k in unique_keys
            }
        return [decoded[k] for k in key_list]
    finally:
        if mr_slot is not None:
            store.return_read_mr_slot(mr_slot)  # type: ignore[attr-defined]


def _is_private_tail_key(key: str) -> bool:
    """Whether `key` is a request-private `tail-<uuid>` object never indexed in
    the prefix cache (safe to delete as soon as its owner sample is released)."""
    return key.rpartition("/")[2].startswith("tail-")


class AuxSampleReleaser:
    """Release the objects of a cache salt shared by `num_samples` samples one
    sample at a time while preserving content-addressed prefix-cache safety.

    Invariant:
      - Request-private `tail-<uuid>` objects are never indexed in the prefix
        cache and may be removed as soon as their owning sample is released.
      - Content-addressed `<block_hash>` objects (at ANY position, including
        `start >= num_shared_tokens` such as shared reasoning `<think>` blocks)
        may be hit by any in-flight sibling until all `num_samples` producers
        have registered; therefore `<block_hash>` objects are only eligible for
        per-sample refcount removal once the producer set is closed
        (`len(registered) >= num_samples`), or via `remove_prefix` on the final
        release.
    """

    def __init__(
        self,
        store: AuxObjectStore,
        key_prefix: str,
        cache_salt: str | None,
        num_samples: int,
        num_shared_tokens: int,
    ) -> None:
        if cache_salt is None:
            raise ValueError(
                "AuxSampleReleaser requires an explicit non-None cache_salt "
                "to avoid removing the shared '@none' namespace."
            )
        self._store = store
        self._prefix = aux_salt_prefix(key_prefix, cache_salt)
        self._num_samples = num_samples
        self._num_shared_tokens = num_shared_tokens
        self._lock = threading.Lock()
        self._keys: dict[Any, set[str]] = {}
        self._counts: dict[str, int] = {}
        self._registered: set[Any] = set()
        self._released: set[Any] = set()
        self._deferred: set[str] = set()

    def add(self, sample: Any, objects: Sequence[Sequence[Any]] | None) -> None:
        """Register the `[key, start, end]` entries of a response of `sample`."""
        with self._lock:
            if sample in self._released:
                return
            self._registered.add(sample)
            own = self._keys.setdefault(sample, set())
            for key, start, _ in objects or ():
                if (start >= self._num_shared_tokens or _is_private_tail_key(key)) and (
                    key not in own
                ):
                    own.add(key)
                    self._counts[key] = self._counts.get(key, 0) + 1
                    self._deferred.discard(key)
            if len(self._registered) >= self._num_samples and self._deferred:
                to_remove = sorted(self._deferred)
                self._store.remove(to_remove)
                self._deferred.clear()

    def release(self, sample: Any) -> None:
        """Release `sample` and remove its provably unreferenced objects."""
        with self._lock:
            self._registered.add(sample)
            self._released.add(sample)
            keys = self._keys.get(sample, ())
            producers_closed = len(self._registered) >= self._num_samples
            if len(self._released) >= self._num_samples:
                self._store.remove_prefix(self._prefix)
                self._deferred.clear()
            else:
                removable: list[str] = []
                deferred_now: list[str] = []
                for key in keys:
                    if self._counts[key] == 1:
                        if producers_closed or _is_private_tail_key(key):
                            removable.append(key)
                        else:
                            deferred_now.append(key)
                if producers_closed and self._deferred:
                    removable.extend(sorted(self._deferred))
                if removable:
                    self._store.remove(removable)
                    if producers_closed:
                        self._deferred.clear()
                self._deferred.update(deferred_now)
            for key in self._keys.pop(sample, ()):
                self._counts[key] -= 1
                if not self._counts[key]:
                    del self._counts[key]


_RETRY_INTERVAL_S = 0.2
_FULL_WARNING_INTERVAL_S = 10.0
_MAX_QUEUED_BATCHES = 256

AuxObjects = list[tuple[str, dict[str, np.ndarray], dict[str, str]]]
"""`(key, fields, metadata)`; the writer adds the checksum to the metadata."""


_PREFRAMED_HEADER_RESERVE = 512


@dataclass(slots=True)
class PreframedAuxObject:
    """Single-field tensor already DMA-copied into a registered Pinned MR Slab
    with `_PREFRAMED_HEADER_RESERVE` bytes reserved immediately ahead of
    `payload_offset`, allowing in-place Safetensors header framing and 0-copy
    RDMA `batch_put_from`."""

    key: str
    field_name: str
    slab_arr: np.ndarray
    slab_ptr: int
    payload_offset: int
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    metadata: dict[str, str]


@dataclass(slots=True)
class _Batch:
    objects: AuxObjects
    deadline: float
    on_done: Any = None
    preframed: list[PreframedAuxObject] | None = None
    event: Any = None
    release_after_send: bool = False


@dataclass(slots=True)
class _PreparedBatch:
    batch: _Batch
    slot: int | None
    keys: list[str]
    ptrs: list[int] | None = None
    sizes: list[int] | None = None
    multi_ptrs: list[list[int]] | None = None
    multi_sizes: list[list[int]] | None = None
    values: list[Any] | None = None


_MR_OBJ_HEADER_SLACK = 8192
_MR_COALESCE_MAX_OBJECTS = 32
_MR_COALESCE_MAX_BYTES = 128 * 1024 * 1024


def _frame_preframed_in_place(
    item: PreframedAuxObject, *, checksum_algo: str = "crc32"
) -> tuple[int, int] | None:
    """Write a standard Safetensors header right before `item.payload_offset`
    inside `item.slab_arr` (zero tensor payload copies) and return
    `(mr_ptr, total_size)` for direct RDMA `batch_put_from`."""
    count = math.prod(item.shape)
    arr = np.frombuffer(
        item.slab_arr, dtype=item.dtype, count=count, offset=item.payload_offset
    ).reshape(item.shape)
    plan = _prepare_safetensors(
        {item.field_name: arr}, item.metadata, checksum_algo=checksum_algo
    )
    if isinstance(plan, bytes):
        return None
    header_bytes, total_size, _ = plan
    prefix_len = 8 + len(header_bytes)
    if prefix_len > item.payload_offset:
        return None
    start = item.payload_offset - prefix_len
    item.slab_arr[start : start + 8] = np.frombuffer(
        len(header_bytes).to_bytes(8, "little"), dtype=np.uint8
    )
    item.slab_arr[start + 8 : item.payload_offset] = np.frombuffer(
        header_bytes, dtype=np.uint8
    )
    return item.slab_ptr + start, total_size


class AuxObjectWriter:
    """Write objects in the background, as safetensors with one array per
    field and the CRC-32 of the arrays in the metadata. A batch not written
    within `timeout_s` of being queued is dropped: the store refused it until
    then (refusals are retried every `_RETRY_INTERVAL_S`), or it was still
    queued behind a put that had not returned. A batch whose put fails
    otherwise is dropped at once. Each of its objects gets a drop marker that
    readers stop at, which names the cause. Once a batch the store refuses
    has waited `_FULL_WARNING_INTERVAL_S`, a warning at most that often says
    how long it has waited.
    Queuing waits while `_MAX_QUEUED_BATCHES` batches are queued or being
    written, at most until the first of them is written or misses its deadline.
    Once a batch has missed its deadline, until a put succeeds, queuing never
    waits: a full queue drops the batch."""

    def __init__(
        self,
        store: AuxObjectStore,
        *,
        timeout_s: float,
        serialize_workers: int = 1,
        checksum_algo: str | None = None,
        dedup_existing: bool | None = None,
    ) -> None:
        self._store = store
        self._timeout_s = timeout_s
        # Default to single-threaded serialization inside vLLM worker processes:
        # zero-MMAP _serialize_object_into already exceeds 4 GB/s on one thread
        # while avoiding multi-thread Python GIL contention with eager PyTorch
        # kernel dispatch. Standalone bulk writers may pass serialize_workers>1.
        self._serialize_workers = max(1, int(serialize_workers))
        self._checksum_algo = _resolve_checksum_algo(
            checksum_algo
            if checksum_algo is not None
            else getattr(store, "_checksum_algo", None)
        )
        if dedup_existing is None:
            dedup_existing = os.environ.get(
                "VLLM_AUX_OUTPUT_DEDUP_EXISTING", "1"
            ).lower() in ("1", "true", "yes")
        self._dedup_existing = bool(dedup_existing) and callable(
            getattr(store, "batch_is_exist", None)
        )
        self._cond = threading.Condition()
        # The batches not written yet, in queue order, and those in flight.
        self._pending: deque[_Batch] = deque()
        self._in_flight: deque[_Batch] = deque()
        self._active: _Batch | None = None
        self._closing = False
        self._failing = False
        self._markers: dict[str, bytes] = {}
        self._unwritten_markers: dict[str, bytes] = {}
        self._marked: set[str] = set()
        self._dropped: list[str] = []
        self._full_warned_at = float("-inf")
        self._ser_pool: ThreadPoolExecutor | None = None
        # Reusable pre-faulted uint8 scratch slabs (owned solely by _run thread).
        self._scratch_pool: list[np.ndarray | None] = []
        # When the store supports pre-registered RDMA MR puts, overlap Stage 1
        # (serialization into Ping-Pong MR slots) with Stage 2 (RDMA send).
        self._use_mr_pipeline = bool(getattr(store, "_supports_mr_put", False))
        self._use_mr_multi_put = bool(getattr(store, "_supports_mr_multi_put", False))
        self._free_mr_slots: queue.Queue[int] | None = None
        self._send_queue: (
            queue.Queue[_PreparedBatch | dict[str, bytes] | None] | None
        ) = None
        self._sender_thread: threading.Thread | None = None
        if self._use_mr_pipeline:
            self._free_mr_slots = queue.Queue()
            for mr_slot in (0, 1, 2):
                self._free_mr_slots.put(mr_slot)
            self._send_queue = queue.Queue()
            self._sender_thread = threading.Thread(
                target=self._sender_run, daemon=True, name="vllm-aux-mr-sender"
            )
            self._sender_thread.start()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="vllm-aux-object-writer"
        )
        self._thread.start()

    def put(self, objects: AuxObjects, *, on_done: Any = None) -> None:
        """Queue `(key, fields, metadata)` objects as one batch: a caller that
        puts once per step waits at most once per step."""
        with self._cond:
            self._expire(time.monotonic())
            while self._num_queued() >= _MAX_QUEUED_BATCHES and not self._failing:
                head = self._active or self._pending[0]
                self._cond.wait(head.deadline - time.monotonic())
                self._expire(time.monotonic())
            if self._num_queued() >= _MAX_QUEUED_BATCHES:
                self._drop(
                    objects, "the queue is full after a write missed its deadline"
                )
                self._cond.notify_all()
                if on_done is not None:
                    on_done()
                return
            for key, *_ in objects:
                self._markers.pop(_drop_marker(key), None)
            self._pending.append(
                _Batch(objects, time.monotonic() + self._timeout_s, on_done)
            )
            self._cond.notify_all()

    def put_preframed(
        self,
        items: list[PreframedAuxObject],
        *,
        event: Any = None,
        on_done: Any = None,
    ) -> None:
        """Queue GPU-DMA-filled Pinned MR Slab objects for 0-copy in-place
        Safetensors header framing and direct RDMA `batch_put_from`. `on_done`
        runs only after the RDMA send settles so the caller's MR slab slot is
        safe to reuse."""
        if not items:
            if on_done is not None:
                on_done()
            return
        placeholder_objects: AuxObjects = [
            (item.key, {}, item.metadata) for item in items
        ]
        with self._cond:
            self._expire(time.monotonic())
            while self._num_queued() >= _MAX_QUEUED_BATCHES and not self._failing:
                head = self._active or self._pending[0]
                self._cond.wait(head.deadline - time.monotonic())
                self._expire(time.monotonic())
            if self._num_queued() >= _MAX_QUEUED_BATCHES:
                self._drop(
                    placeholder_objects,
                    "the queue is full after a write missed its deadline",
                )
                self._cond.notify_all()
                if on_done is not None:
                    on_done()
                return
            for item in items:
                self._markers.pop(_drop_marker(item.key), None)
            self._pending.append(
                _Batch(
                    placeholder_objects,
                    time.monotonic() + self._timeout_s,
                    on_done=on_done,
                    preframed=items,
                    event=event,
                    release_after_send=True,
                )
            )
            self._cond.notify_all()

    def _num_queued(self) -> int:
        return len(self._pending) + len(self._in_flight)

    def _expire(self, now: float) -> None:
        """Drop the queued batches past their deadline; batches in flight
        past their deadline are settled by their send."""
        if any(b.deadline <= now for b in self._in_flight):
            self._failing = True
        while self._pending and self._pending[0].deadline <= now:
            batch = self._pending.popleft()
            self._drop(batch.objects, self._queued_too_long())
            if batch.on_done is not None:
                batch.on_done()
            self._failing = True

    def _existing_content_keys(self, keys: Sequence[str]) -> set[str]:
        """Query the backing store for already-present immutable content-addressed
        keys (skipping request-private `tail-*` keys which are always unique)."""
        if not self._dedup_existing:
            return set()
        check_keys = [k for k in keys if not _is_private_tail_key(k)]
        if not check_keys:
            return set()
        try:
            flags = self._store.batch_is_exist(check_keys)  # type: ignore[attr-defined]
        except Exception:
            return set()
        hits = {k for k, exists in zip(check_keys, flags, strict=True) if exists}
        _AUX_METRICS.record_dedup(len(check_keys), len(hits))
        return hits

    def _prepare_batch(self, batch: _Batch, slot: int | None) -> _PreparedBatch:
        algo = self._checksum_algo
        if batch.preframed is not None:
            items = batch.preframed
            # On preframed GPU-DMA slabs with checksum='none', there is no host
            # copy and no software hash left to skip, and Mooncake batch_put_from
            # already short-circuits duplicates natively.
            if algo != "none" and (
                existing := self._existing_content_keys([it.key for it in items])
            ):
                items = [it for it in items if it.key not in existing]
            if not items:
                if batch.event is not None:
                    batch.event.synchronize()
                    batch.event = None
                return _PreparedBatch(batch, None, [], ptrs=[], sizes=[])
            if batch.event is not None:
                batch.event.synchronize()
                batch.event = None
            keys = [item.key for item in items]
            framed = self._map_items(
                len(items),
                sum(math.prod(it.shape) * it.dtype.itemsize for it in items),
                lambda i: _frame_preframed_in_place(items[i], checksum_algo=algo),
            )
            if self._use_mr_pipeline and all(pair is not None for pair in framed):
                ptrs = [pair[0] for pair in framed if pair is not None]
                sizes = [pair[1] for pair in framed if pair is not None]
                return _PreparedBatch(batch, None, keys, ptrs=ptrs, sizes=sizes)
            values = [
                _serialize_object(
                    {
                        it.field_name: np.frombuffer(
                            it.slab_arr,
                            dtype=it.dtype,
                            count=math.prod(it.shape),
                            offset=it.payload_offset,
                        ).reshape(it.shape)
                    },
                    it.metadata,
                    checksum_algo=algo,
                )
                for it in items
            ]
            return _PreparedBatch(batch, None, keys, values=values)
        objects = batch.objects
        if existing := self._existing_content_keys([k for k, _, _ in objects]):
            objects = [obj for obj in objects if obj[0] not in existing]
        if not objects:
            if slot is not None and self._free_mr_slots is not None:
                self._free_mr_slots.put(slot)
            return _PreparedBatch(batch, None, [], ptrs=[], sizes=[])
        keys = [key for key, _, _ in objects]
        if slot is not None:
            # Zero-Host-Memcpy Hardware Scatter-Gather path: when all arrays
            # already reside in registered RDMA MR memory (e.g., MR-backed
            # _HostArrayPool Arena or store.alloc_mr_array), only write tiny
            # Safetensors JSON headers into `slot` and scatter-gather payloads
            # straight from their MR addresses via batch_put_from_multi_buffers.
            is_reg = (
                getattr(self._store, "is_mr_registered", None)
                if self._use_mr_multi_put
                else None
            )
            if callable(is_reg) and all(
                a.dtype == a.dtype.newbyteorder("<") and is_reg(a)
                for _, fields, _ in objects
                for a in fields.values()
            ):
                plans = self._map_objects(
                    objects,
                    lambda i: _prepare_safetensors(
                        objects[i][1], objects[i][2], checksum_algo=algo
                    ),
                )
                if all(not isinstance(p, bytes) for p in plans):
                    hdr_offsets: list[int] = []
                    hdr_cursor = 0
                    for p in plans:
                        assert not isinstance(p, bytes)
                        hdr_offsets.append(hdr_cursor)
                        hdr_cursor = (hdr_cursor + 8 + len(p[0]) + 7) & ~7
                    hdr_slab = self._store.acquire_mr_slab(  # type: ignore[attr-defined]
                        slot, max(hdr_cursor, 64)
                    )
                    if hdr_slab is not None:
                        slab_arr, slab_ptr = hdr_slab
                        multi_ptrs: list[list[int]] = []
                        multi_sizes: list[list[int]] = []
                        for p, off in zip(plans, hdr_offsets, strict=True):
                            assert not isinstance(p, bytes)
                            hdr_bytes, _tot, arrs = p
                            plen = 8 + len(hdr_bytes)
                            slab_arr[off : off + 8] = np.frombuffer(
                                len(hdr_bytes).to_bytes(8, "little"), dtype=np.uint8
                            )
                            slab_arr[off + 8 : off + plen] = np.frombuffer(
                                hdr_bytes, dtype=np.uint8
                            )
                            p_list = [slab_ptr + off]
                            s_list = [plen]
                            for a in arrs:
                                if a.nbytes:
                                    p_list.append(int(a.ctypes.data))
                                    s_list.append(a.nbytes)
                            multi_ptrs.append(p_list)
                            multi_sizes.append(s_list)
                        batch.release_after_send = True
                        return _PreparedBatch(
                            batch,
                            slot,
                            keys,
                            multi_ptrs=multi_ptrs,
                            multi_sizes=multi_sizes,
                        )
            offsets: list[int] = []
            caps: list[int] = []
            cursor = 0
            for _, fields, _ in objects:
                raw_bytes = sum(a.nbytes for a in fields.values())
                cap = (raw_bytes + _MR_OBJ_HEADER_SLACK + _MR_ALIGN - 1) & ~(
                    _MR_ALIGN - 1
                )
                offsets.append(cursor)
                caps.append(cap)
                cursor += cap
            slab_pair = self._store.acquire_mr_slab(slot, cursor)  # type: ignore[attr-defined]
            if slab_pair is not None:
                slab_arr, slab_ptr = slab_pair
                sizes_opt = self._map_objects(
                    objects,
                    lambda i: _serialize_object_to_slice(
                        objects[i][1],
                        objects[i][2],
                        slab_arr[offsets[i] : offsets[i] + caps[i]],
                        checksum_algo=algo,
                    ),
                )
                if all(sz is not None for sz in sizes_opt):
                    ptrs = [slab_ptr + off for off in offsets]
                    sizes = [int(sz) for sz in sizes_opt if sz is not None]
                    return _PreparedBatch(batch, slot, keys, ptrs=ptrs, sizes=sizes)
            assert self._free_mr_slots is not None
            self._free_mr_slots.put(slot)
        if not self._use_mr_pipeline and getattr(
            self._store, "_accepts_buffer_view", False
        ):
            need = len(objects)
            if len(self._scratch_pool) < need:
                self._scratch_pool.extend([None] * (need - len(self._scratch_pool)))
            encoded = self._map_objects(
                objects,
                lambda i: _serialize_object_into(
                    objects[i][1],
                    objects[i][2],
                    self._scratch_pool[i],
                    checksum_algo=algo,
                ),
            )
            values: list[Any] = []
            for idx, (buf, view) in enumerate(encoded):
                self._scratch_pool[idx] = buf
                values.append(view)
        else:
            values = self._map_objects(
                objects,
                lambda i: _serialize_object(
                    objects[i][1], objects[i][2], checksum_algo=algo
                ),
            )
        return _PreparedBatch(batch, None, keys, values=values)

    def _finish_send(self, prepared: _PreparedBatch) -> None:
        batch = prepared.batch
        self._clear_markers(batch.objects)
        error: str | None = None
        written_bytes = 0
        try:
            if not prepared.keys:
                error = None
            elif prepared.multi_ptrs is not None and prepared.multi_sizes is not None:
                mptrs, msizes = prepared.multi_ptrs, prepared.multi_sizes
                error = self._send_with_retry(
                    prepared.keys,
                    batch.deadline,
                    lambda: self._store.put_batch_from_mr_multi(  # type: ignore[attr-defined]
                        prepared.keys, mptrs, msizes
                    ),
                )
                if error is None:
                    written_bytes = sum(sum(sl) for sl in msizes)
            elif prepared.ptrs is not None and prepared.sizes is not None:
                ptrs, sizes = prepared.ptrs, prepared.sizes
                error = self._send_with_retry(
                    prepared.keys,
                    batch.deadline,
                    lambda: self._store.put_batch_from_mr(  # type: ignore[attr-defined]
                        prepared.keys, ptrs, sizes
                    ),
                )
                if error is None:
                    written_bytes = sum(sizes)
            else:
                assert prepared.values is not None
                vals = prepared.values
                error = self._send_with_retry(
                    prepared.keys,
                    batch.deadline,
                    lambda: self._store.put_batch(prepared.keys, vals),
                )
                if error is None:
                    written_bytes = sum(len(v) for v in vals)
        except Exception as e:
            error = f"the object store failed the write: {e!r}"
        finally:
            if written_bytes:
                _AUX_METRICS.record_write(written_bytes)
            if prepared.slot is not None and self._free_mr_slots is not None:
                self._free_mr_slots.put(prepared.slot)
            if batch.release_after_send and batch.on_done is not None:
                batch.on_done()
        self._settle_batch(batch, error)

    def _sender_run(self) -> None:
        assert self._send_queue is not None
        while True:
            item = self._send_queue.get()
            if item is None:
                if self._unwritten_markers:
                    markers, self._unwritten_markers = self._unwritten_markers, {}
                    self._write_markers(markers)
                return
            if isinstance(item, dict):
                self._write_markers(item)
            else:
                self._finish_send(item)

    def _run(self) -> None:
        try:
            while True:
                batch: _Batch | None = None
                markers: dict[str, bytes] = {}
                closing = False
                with self._cond:
                    self._expire(time.monotonic())
                    while not self._pending and not self._markers and not self._closing:
                        self._cond.wait()
                        self._expire(time.monotonic())
                    if self._pending:
                        batch = self._pending.popleft()
                        if self._use_mr_pipeline and batch.preframed is None:
                            merged_objs = list(batch.objects)
                            merged_bytes = sum(
                                a.nbytes
                                for _, flds, _ in merged_objs
                                for a in flds.values()
                            )
                            merged_keys = {k for k, _, _ in merged_objs}
                            callbacks = (
                                [batch.on_done] if batch.on_done is not None else []
                            )
                            min_deadline = batch.deadline
                            while (
                                self._pending
                                and self._pending[0].preframed is None
                                and len(merged_objs) + len(self._pending[0].objects)
                                <= _MR_COALESCE_MAX_OBJECTS
                            ):
                                nxt = self._pending[0]
                                nxt_bytes = sum(
                                    a.nbytes
                                    for _, flds, _ in nxt.objects
                                    for a in flds.values()
                                )
                                if merged_bytes + nxt_bytes > _MR_COALESCE_MAX_BYTES:
                                    break
                                if any(k in merged_keys for k, _, _ in nxt.objects):
                                    break
                                self._pending.popleft()
                                merged_objs.extend(nxt.objects)
                                merged_bytes += nxt_bytes
                                merged_keys.update(k for k, _, _ in nxt.objects)
                                min_deadline = min(min_deadline, nxt.deadline)
                                if nxt.on_done is not None:
                                    callbacks.append(nxt.on_done)
                            if len(merged_objs) > len(batch.objects):

                                def _run_all(cbs: list[Any] = callbacks) -> None:
                                    for cb in cbs:
                                        cb()

                                batch = _Batch(
                                    merged_objs,
                                    min_deadline,
                                    on_done=_run_all if callbacks else None,
                                )
                        self._in_flight.append(batch)
                        self._active = self._in_flight[0]
                        for key, *_ in batch.objects:
                            self._markers.pop(_drop_marker(key), None)
                    else:
                        markers, self._markers = self._markers, {}
                        closing = self._closing
                if batch is None:
                    if self._send_queue is not None:
                        if markers:
                            self._send_queue.put(markers)
                    else:
                        if closing:
                            markers = self._unwritten_markers | markers
                            self._unwritten_markers = {}
                        if markers:
                            self._write_markers(markers)
                    if closing:
                        break
                    continue
                slot = (
                    self._free_mr_slots.get()
                    if (self._free_mr_slots is not None and batch.preframed is None)
                    else None
                )
                try:
                    prepared = self._prepare_batch(batch, slot)
                except Exception as e:
                    if slot is not None and self._free_mr_slots is not None:
                        self._free_mr_slots.put(slot)
                    if batch.on_done is not None:
                        batch.on_done()
                    self._settle_batch(
                        batch, f"the object store failed the write: {e!r}"
                    )
                    continue
                if batch.on_done is not None and not batch.release_after_send:
                    batch.on_done()
                if self._send_queue is not None:
                    self._send_queue.put(prepared)
                else:
                    self._finish_send(prepared)
        finally:
            if self._send_queue is not None and self._sender_thread is not None:
                self._send_queue.put(None)
                self._sender_thread.join()
            if self._ser_pool is not None:
                self._ser_pool.shutdown(wait=True)
                self._ser_pool = None
            self._scratch_pool.clear()
            self._store.close()

    def _settle_batch(self, batch: _Batch, error: str | None) -> None:
        late = time.monotonic() >= batch.deadline
        with self._cond:
            with contextlib.suppress(ValueError):
                self._in_flight.remove(batch)
            self._active = self._in_flight[0] if self._in_flight else None
            if error is None:
                self._failing = False
                for key, *_ in batch.objects:
                    self._markers.pop(_drop_marker(key), None)
            else:
                self._drop(batch.objects, error)
                self._failing |= late
            self._expire(time.monotonic())
            self._cond.notify_all()
            markers, self._markers = self._markers, {}
        if error is None:
            self._clear_markers(batch.objects)
            markers = self._unwritten_markers | markers
            self._unwritten_markers = {}
        if markers:
            self._write_markers(markers)

    def _drop(self, objects: AuxObjects, reason: object) -> None:
        logger.error(
            "%d auxiliary-output objects from %r are not written: %s",
            len(objects),
            objects[0][0],
            reason,
        )
        text = str(reason).encode(errors="backslashreplace") or b"?"
        for key, *_ in objects:
            self._markers.setdefault(_drop_marker(key), text)
            self._dropped.append(key)
        _AUX_METRICS.record_dropped(len(objects))

    def take_dropped(self) -> list[str]:
        """The keys of the objects dropped since the last call."""
        with self._cond:
            dropped, self._dropped = self._dropped, []
        return dropped

    def _clear_markers(self, objects: AuxObjects) -> None:
        to_remove: list[str] = []
        for key, *_ in objects:
            marker = _drop_marker(key)
            self._unwritten_markers.pop(marker, None)
            if marker in self._marked:
                to_remove.append(marker)
        if to_remove:
            try:
                self._store.remove(to_remove)
            except Exception as e:
                logger.warning("Drop markers %r could not be removed: %s", to_remove, e)
            else:
                self._marked.difference_update(to_remove)

    def _write_markers(self, markers: dict[str, bytes]) -> None:
        self._marked.update(markers)
        try:
            self._store.put_batch(list(markers), list(markers.values()))
        except Exception as e:
            logger.error("Drop markers %s are not written yet: %s", list(markers), e)
            self._unwritten_markers.update(markers)

    def _queued_too_long(self) -> str:
        return f"still queued behind another write {self._timeout_s:g} s after queuing"

    def _map_items(self, count: int, total_bytes: int, fn: Any) -> list[Any]:
        if (
            self._serialize_workers > 1
            and count >= _PARALLEL_OBJECT_MIN_COUNT
            and total_bytes >= _PARALLEL_WRITE_MIN_BYTES
        ):
            if self._ser_pool is None:
                self._ser_pool = ThreadPoolExecutor(
                    max_workers=self._serialize_workers,
                    thread_name_prefix="vllm-aux-ser",
                )
            return list(self._ser_pool.map(fn, range(count)))
        return [fn(idx) for idx in range(count)]

    def _map_objects(self, objects: AuxObjects, fn: Any) -> list[Any]:
        total_bytes = sum(a.nbytes for _, fields, _ in objects for a in fields.values())
        return self._map_items(len(objects), total_bytes, fn)

    def _send_with_retry(
        self, keys: list[str], deadline: float, send_fn: Any
    ) -> str | None:
        refusal: BlockObjectStoreError | None = None
        while (wait := deadline - time.monotonic()) > 0:
            try:
                send_fn()
                return None
            except BlockObjectStoreError as e:
                refusal = e
                self._warn_full(keys, deadline)
                time.sleep(min(_RETRY_INTERVAL_S, wait))
        if refusal is None:
            return self._queued_too_long()
        return (
            f"the object store was full until {self._timeout_s:g} s after "
            f"queuing ({refusal}); raise VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS to "
            "wait longer, as writes wait 0.8 times it"
        )

    def _warn_full(self, keys: list[str], deadline: float) -> None:
        now = time.monotonic()
        waited = now - deadline + self._timeout_s
        if min(waited, now - self._full_warned_at) < _FULL_WARNING_INTERVAL_S:
            return
        self._full_warned_at = now
        logger.warning(
            "The auxiliary-output object store is full: %d objects from %r have "
            "waited %.1f s of %g s to be written.",
            len(keys),
            keys[0],
            waited,
            self._timeout_s,
        )

    def close(self) -> None:
        """Write what is queued, waiting until the last deadline at most; the
        writer thread closes the store once it is done."""
        with self._cond:
            last = self._pending[-1] if self._pending else self._active
            deadline = last.deadline if last else time.monotonic() + self._timeout_s
            self._closing = True
            self._cond.notify_all()
        self._thread.join(max(deadline - time.monotonic(), 0.0))
