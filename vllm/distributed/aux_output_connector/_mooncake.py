# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake standalone-store backend with pre-registered RDMA MR slabs."""

from __future__ import annotations

import contextlib
import math
import mmap
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import regex as re
import torch

from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger

logger = init_logger(__name__)

_NO_AVAILABLE_HANDLE = -200
_MC_KEY_NOT_FOUND = -704
_MC_BUFFER_TOO_SMALL = -600
_MR_MIN_SLAB_BYTES = 64 * 1024 * 1024
_MR_ALIGN = 4096
_READ_MR_SLOTS = (200, 201)
_READ_MR_MIN_SLOT_CAP = 256 * 1024
_READ_MR_PIPE_CHUNK = 64
_READ_MR_TARGET_SLAB_BYTES = 96 * 1024 * 1024

_REGEX_SYNTAX = re.compile(r"[\\^$.*+?()[\]{}|]")
_ON_MR_BYTES_DELTA: Callable[[int], None] | None = None


def _escape(text: str) -> str:
    return _REGEX_SYNTAX.sub(r"\\\g<0>", text)


def _set_mr_bytes_hook(fn: Callable[[int], None] | None) -> None:
    global _ON_MR_BYTES_DELTA
    _ON_MR_BYTES_DELTA = fn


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

    def _raise_put_error(
        self, op: str, keys: Sequence[str], codes: Sequence[int]
    ) -> None:
        bad = [c for c in codes if c]
        if not bad:
            return
        error = (
            BlockObjectStoreError
            if any(c == _NO_AVAILABLE_HANDLE for c in bad)
            else RuntimeError
        )
        raise error(
            f"Mooncake failed to {op} {len(keys)} auxiliary-output "
            f"objects from {keys[0]!r}: {bad[0]}"
        )

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        """Write every object; raise `BlockObjectStoreError` if Mooncake has no
        room for them (`NO_AVAILABLE_HANDLE`), `RuntimeError` on other errors."""
        code = self._store.put_batch(list(keys), list(values), self._replicate_config)
        self._raise_put_error("write", keys, (code,))

    def _rebuild_registered_ranges_locked(self) -> None:
        ranges = [
            (s.ptr, s.ptr + s.nbytes)
            for s in (*self._mr_slabs.values(), *self._arena_slabs)
            if s.ptr and s.nbytes
        ]
        self._registered_ranges = tuple(ranges)
        total_bytes = sum(hi - lo for lo, hi in ranges)
        if total_bytes != self._tracked_mr_bytes:
            if _ON_MR_BYTES_DELTA is not None:
                _ON_MR_BYTES_DELTA(total_bytes - self._tracked_mr_bytes)
            self._tracked_mr_bytes = total_bytes

    def _alloc_and_register_slab_locked(
        self, nbytes: int, *, pin_cuda: bool, disable_on_fail: bool
    ) -> _MRSlab | None:
        try:
            slab = _MRSlab(nbytes, pin_cuda=pin_cuda)
            rc = self._store.register_buffer(slab.ptr, slab.nbytes)
            if rc != 0:
                slab.close()
                logger.warning(
                    "Mooncake register_buffer(%d B) returned %s.", slab.nbytes, rc
                )
                if disable_on_fail:
                    self._supports_mr_put = self._supports_mr_get = False
                return None
            return slab
        except Exception as e:
            logger.warning("Mooncake MR slab registration failed (%s).", e)
            if disable_on_fail:
                self._supports_mr_put = self._supports_mr_get = False
            return None

    def is_mr_registered(self, arr: np.ndarray) -> bool:
        """Return True iff `arr` is C-contiguous and fully backed by a memory
        region already registered with Mooncake RDMA."""
        if not arr.flags["C_CONTIGUOUS"]:
            return False
        if arr.nbytes == 0:
            return True
        ptr = int(arr.ctypes.data)
        end = ptr + arr.nbytes
        return any(lo <= ptr and end <= hi for lo, hi in self._registered_ranges)

    def register_mr_slab(
        self, nbytes: int, *, pin_cuda: bool = False
    ) -> tuple[np.ndarray, int] | None:
        """Allocate and register a persistent RDMA MR arena slab owned by this
        store (unregistered automatically in `close`)."""
        if not (self._supports_mr_put or self._supports_mr_get):
            return None
        with self._mr_lock:
            slab = self._alloc_and_register_slab_locked(
                nbytes, pin_cuda=pin_cuda, disable_on_fail=False
            )
            if slab is None or slab.arr is None:
                return None
            self._arena_slabs.append(slab)
            self._rebuild_registered_ranges_locked()
            return slab.arr, slab.ptr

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
        slab_pair = self.register_mr_slab(
            max(count * dt.itemsize, 64), pin_cuda=pin_cuda
        )
        if slab_pair is None:
            return np.empty(shape, dtype=dt)
        return np.frombuffer(slab_pair[0], dtype=dt, count=count).reshape(shape)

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
            new_slab = self._alloc_and_register_slab_locked(
                new_size, pin_cuda=pin_cuda, disable_on_fail=True
            )
            if new_slab is None:
                return None
            self._mr_slabs[slot] = new_slab
            self._rebuild_registered_ranges_locked()
            return new_slab

    def acquire_mr_slab(
        self, slot: int, min_bytes: int, *, pin_cuda: bool = False
    ) -> tuple[np.ndarray, int] | None:
        """Return a registered `(uint8_view, base_ptr)` RDMA MR slab for `slot`,
        or `None` if MR registration is unavailable."""
        slab = self._acquire_mr_slab_obj(slot, min_bytes, pin_cuda=pin_cuda)
        return (
            (slab.arr, slab.ptr) if slab is not None and slab.arr is not None else None
        )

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

    def _probe_read_slot_cap(self, sample_keys: Sequence[str]) -> int:
        if self._read_slot_cap > 0:
            return self._read_slot_cap
        get_size = getattr(self._store, "get_size", None)
        if callable(get_size):
            for k in sample_keys[:4]:
                try:
                    sz = int(get_size(k))
                except Exception:
                    sz = 0
                if sz > 0:
                    self._read_slot_cap = max(
                        _READ_MR_MIN_SLOT_CAP, (int(sz * 1.25) + 65535) & ~65535
                    )
                    break
        return self._read_slot_cap

    def read_pipe_chunk_size(self, sample_keys: Sequence[str]) -> int:
        """Choose a pipeline chunk count bounded by `_READ_MR_TARGET_SLAB_BYTES`
        so large objects do not allocate multi-GiB Read MR slabs."""
        cap = self._probe_read_slot_cap(sample_keys)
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
        slot_cap = self._probe_read_slot_cap(key_list) if self._supports_mr_get else 0
        if slot_cap <= 0:
            return self.get_batch_views(key_list)
        slab_pair = self.acquire_mr_slab(slot, len(key_list) * slot_cap)
        if slab_pair is None:
            return self.get_batch_views(key_list)
        slab_arr, slab_ptr = slab_pair
        ptrs = [slab_ptr + i * slot_cap for i in range(len(key_list))]
        rcs = self._store.batch_get_into(key_list, ptrs, [slot_cap] * len(key_list))
        views: list[memoryview | bytes | None] = [None] * len(key_list)
        oversized_idx: list[int] = []
        for i, rc in enumerate(rcs):
            if rc > 0:
                views[i] = memoryview(slab_arr[i * slot_cap : i * slot_cap + rc])
            elif rc == _MC_BUFFER_TOO_SMALL:
                oversized_idx.append(i)
        if oversized_idx:
            over_vals = self.get_batch_views([key_list[i] for i in oversized_idx])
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
        self._raise_put_error("scatter-gather MR-write", keys, codes)

    def put_batch_from_mr(
        self, keys: Sequence[str], ptrs: Sequence[int], sizes: Sequence[int]
    ) -> None:
        """Zero-copy RDMA write from pre-registered MR addresses."""
        codes = self._store.batch_put_from(
            list(keys), list(ptrs), list(sizes), self._replicate_config
        )
        self._raise_put_error("MR-write", keys, codes)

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
            self._rebuild_registered_ranges_locked()
        self._store.close()
