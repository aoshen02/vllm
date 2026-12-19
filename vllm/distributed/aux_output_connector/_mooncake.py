# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake standalone-store backend with pre-registered RDMA MR slabs."""

from __future__ import annotations

import contextlib
import mmap
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import regex as re

from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger

logger = init_logger(__name__)

_NO_AVAILABLE_HANDLE = -200
_MC_BUFFER_TOO_SMALL = -600
_MC_REPLICA_IS_NOT_READY = -703
_MC_KEY_NOT_FOUND = -704
_MC_OBJECT_ALREADY_EXISTS = -705
_MR_MIN_SLAB_BYTES = 64 * 1024 * 1024
_MR_ALIGN = 4096
_READ_MR_SLOTS = (0, 1)
_READ_MR_MIN_SLOT_CAP = 256 * 1024
_READ_MR_PIPE_CHUNK = 64
_READ_MR_TARGET_SLAB_BYTES = 96 * 1024 * 1024
_READ_SLOT_CAP_CACHE_LIMIT = 256

_REGEX_SYNTAX = re.compile(r"[\\^$.*+?()[\]{}|]")
_ON_MR_BYTES_DELTA: Callable[[int], None] | None = None


def _align_up(nbytes: int, align: int = _MR_ALIGN) -> int:
    return (nbytes + align - 1) & ~(align - 1)


def _round_slot_cap(nbytes: int) -> int:
    return max(_READ_MR_MIN_SLOT_CAP, _align_up(int(nbytes * 1.25), 65536))


def _escape(text: str) -> str:
    return _REGEX_SYNTAX.sub(r"\\\g<0>", text)


def _set_mr_bytes_hook(fn: Callable[[int], None] | None) -> None:
    global _ON_MR_BYTES_DELTA
    _ON_MR_BYTES_DELTA = fn


class _MRSlab:
    """Page-aligned, pre-faulted host memory region registered as an RDMA MR."""

    def __init__(self, nbytes: int, *, floor_bytes: int = _MR_MIN_SLAB_BYTES) -> None:
        aligned = _align_up(max(nbytes, floor_bytes))
        self._mm: mmap.mmap | None = mmap.mmap(
            -1,
            aligned,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        madv_hp = getattr(mmap, "MADV_HUGEPAGE", None)
        if madv_hp is not None and hasattr(self._mm, "madvise"):
            with contextlib.suppress(OSError):
                self._mm.madvise(madv_hp)
        arr = np.frombuffer(self._mm, dtype=np.uint8)
        # Pre-fault pages on the local NUMA node before MR registration.
        arr[::4096] = 0
        self.arr: np.ndarray | None = arr
        self.ptr: int = int(arr.ctypes.data)
        self.nbytes: int = aligned

    def close(self, unregister_fn: Any = None) -> None:
        if self._mm is None:
            return
        if unregister_fn is not None and self.ptr:
            try:
                unregister_fn(self.ptr)
            except Exception as e:
                logger.warning("Failed to unregister Mooncake MR buffer: %s", e)
        self.arr = None
        self.ptr = 0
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
        self._closed = False
        # Native MooncakeDistributedStore consumes Python Buffer views in C++
        # and exposes pre-registered MR RDMA (`register_buffer`/`batch_put_from`).
        self._accepts_buffer_view = type(store).__module__.startswith("mooncake")
        has_register = self._accepts_buffer_view and callable(
            getattr(store, "register_buffer", None)
        )
        self._supports_mr_put = has_register and callable(
            getattr(store, "batch_put_from", None)
        )
        self._supports_mr_multi_put = has_register and callable(
            getattr(store, "batch_put_from_multi_buffers", None)
        )
        self._supports_mr_get = has_register and callable(
            getattr(store, "batch_get_into", None)
        )
        self._write_mr_slabs: dict[int, _MRSlab] = {}
        self._read_mr_slabs: dict[int, _MRSlab] = {}
        self._registered_ranges: list[tuple[int, int]] = []
        self._tracked_mr_bytes: int = 0
        self._mr_lock = threading.Lock()
        self._read_mr_slots: queue.LifoQueue[int] = queue.LifoQueue()
        for slot in reversed(_READ_MR_SLOTS):
            self._read_mr_slots.put(slot)
        self._read_slot_cap: int = 0
        self._read_slot_caps: dict[str, int] = {}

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
        # First-write-wins: OBJECT_ALREADY_EXISTS (-705) is idempotent success.
        bad = [c for c in codes if c not in (0, _MC_OBJECT_ALREADY_EXISTS)]
        if not bad:
            return
        # Only raise retryable capacity error if every failed code is -200.
        error = (
            BlockObjectStoreError
            if all(c == _NO_AVAILABLE_HANDLE for c in bad)
            else RuntimeError
        )
        first_key = keys[0] if keys else ""
        raise error(
            f"Mooncake failed to {op} {len(keys)} auxiliary-output "
            f"objects from {first_key!r}: {bad[0]}"
        )

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        """Write every object; raise `BlockObjectStoreError` if Mooncake has no
        room for them (`NO_AVAILABLE_HANDLE`), `RuntimeError` on other errors."""
        code = self._store.put_batch(list(keys), list(values), self._replicate_config)
        self._raise_put_error("write", keys, (code,))

    def _update_tracked_mr_bytes_locked(self) -> None:
        total_bytes = sum(
            s.nbytes
            for s in (*self._write_mr_slabs.values(), *self._read_mr_slabs.values())
            if s.ptr and s.nbytes
        ) + sum(hi - lo for lo, hi in self._registered_ranges)
        if total_bytes != self._tracked_mr_bytes:
            if _ON_MR_BYTES_DELTA is not None:
                _ON_MR_BYTES_DELTA(total_bytes - self._tracked_mr_bytes)
            self._tracked_mr_bytes = total_bytes

    def _acquire_slab_locked(
        self,
        slabs: dict[int, _MRSlab],
        slot: int,
        min_bytes: int,
        *,
        is_read: bool,
        floor_bytes: int = _MR_MIN_SLAB_BYTES,
    ) -> _MRSlab | None:
        if self._closed:
            return None
        slab = slabs.get(slot)
        if slab is not None and slab.nbytes >= min_bytes and slab.arr is not None:
            return slab
        new_size = max(min_bytes, slab.nbytes * 2 if slab is not None else 0)
        if slab is not None:
            slab.close(getattr(self._store, "unregister_buffer", None))
            del slabs[slot]
            self._update_tracked_mr_bytes_locked()
        new_slab: _MRSlab | None = None
        try:
            new_slab = _MRSlab(new_size, floor_bytes=floor_bytes)
            if (rc := self._store.register_buffer(new_slab.ptr, new_slab.nbytes)) != 0:
                raise RuntimeError(
                    f"register_buffer({new_slab.nbytes} B) returned {rc}"
                )
        except Exception as e:
            if new_slab is not None:
                new_slab.close()
            logger.warning("Mooncake MR slab registration failed (%s).", e)
            if is_read:
                self._supports_mr_get = False
            else:
                self._supports_mr_put = False
                self._supports_mr_multi_put = False
            return None
        slabs[slot] = new_slab
        self._update_tracked_mr_bytes_locked()
        return new_slab

    def acquire_mr_slab(
        self,
        slot: int,
        min_bytes: int,
        *,
        is_read: bool = False,
        floor_bytes: int = _MR_MIN_SLAB_BYTES,
    ) -> tuple[np.ndarray, int] | None:
        """Return a registered `(uint8_view, base_ptr)` RDMA MR slab for `slot`,
        or `None` if MR registration is unavailable."""
        enabled = self._supports_mr_get if is_read else self._supports_mr_put
        if not enabled or self._closed:
            return None
        with self._mr_lock:
            slabs = self._read_mr_slabs if is_read else self._write_mr_slabs
            slab = self._acquire_slab_locked(
                slabs, slot, min_bytes, is_read=is_read, floor_bytes=floor_bytes
            )
            return (
                (slab.arr, slab.ptr)
                if slab is not None and slab.arr is not None
                else None
            )

    def _key_cap_namespace(self, key: str) -> str:
        # Scope by top-level key_prefix (`<key_prefix>/<salt_dir>/<hash>`) so
        # distinct RL jobs/prefixes stay isolated without thrashing per salt.
        prefix, sep, _ = key.partition("/")
        return prefix if sep else ""

    def _set_read_slot_cap_locked(self, ns: str, cap: int) -> int:
        if (
            ns not in self._read_slot_caps
            and len(self._read_slot_caps) >= _READ_SLOT_CAP_CACHE_LIMIT
        ):
            self._read_slot_caps.pop(next(iter(self._read_slot_caps)))
        merged = max(self._read_slot_caps.get(ns, 0), cap)
        self._read_slot_caps[ns] = merged
        self._read_slot_cap = max(self._read_slot_cap, merged)
        return merged

    def _probe_read_slot_cap(self, sample_keys: Sequence[str]) -> int:
        if not sample_keys:
            return self._read_slot_cap
        ns = self._key_cap_namespace(sample_keys[0])
        with self._mr_lock:
            cached = self._read_slot_caps.get(ns, 0)
            if cached > 0:
                return cached
        get_size = getattr(self._store, "get_size", None)
        max_sz = 0
        if callable(get_size):
            # Probe at most 2 keys, preferring full-block (non-tail) objects so
            # chunk 0 does not latch on small tail-* sizes and fall back.
            non_tail = [
                k for k in sample_keys if not k.rpartition("/")[2].startswith("tail-")
            ]
            pool = non_tail or sample_keys
            probe_keys = (pool[0], pool[-1]) if len(pool) > 1 else (pool[0],)
            for k in probe_keys:
                try:
                    sz = int(get_size(k))
                except Exception:
                    sz = 0
                if sz > max_sz:
                    max_sz = sz
        with self._mr_lock:
            if max_sz > 0:
                return self._set_read_slot_cap_locked(ns, _round_slot_cap(max_sz))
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
    ) -> Sequence[memoryview | bytes | None]:
        """Zero-copy RDMA read directly into pre-registered Read MR `slot` via
        `batch_get_into`. Caller MUST finish consuming the returned views before
        calling `return_read_mr_slot(slot)`."""
        key_list = list(keys)
        if not key_list:
            return []
        slot_cap = self._probe_read_slot_cap(key_list) if self._supports_mr_get else 0
        if slot_cap <= 0:
            return self.get_batch_views(key_list)
        # Bound per-call MR slab size so a mid-batch cap growth cannot blow up RAM.
        if len(key_list) * slot_cap > _READ_MR_TARGET_SLAB_BYTES * 2:
            return self.get_batch_views(key_list)
        slab_pair = self.acquire_mr_slab(slot, len(key_list) * slot_cap, is_read=True)
        if slab_pair is None:
            return self.get_batch_views(key_list)
        slab_arr, slab_ptr = slab_pair
        ptrs = [slab_ptr + i * slot_cap for i in range(len(key_list))]
        rcs = self._store.batch_get_into(key_list, ptrs, [slot_cap] * len(key_list))
        if not isinstance(rcs, list) or len(rcs) != len(key_list):
            return self.get_batch_views(key_list)
        views: list[memoryview | bytes | None] = [None] * len(key_list)
        oversized_idx: list[int] = []
        unexpected_err: tuple[str, int] | None = None
        for i, rc in enumerate(rcs):
            if 0 < rc <= slot_cap:
                views[i] = memoryview(slab_arr[i * slot_cap : i * slot_cap + rc])
            elif rc == _MC_BUFFER_TOO_SMALL or rc > slot_cap:
                oversized_idx.append(i)
            elif (
                rc not in (0, _MC_KEY_NOT_FOUND, _MC_REPLICA_IS_NOT_READY)
                and unexpected_err is None
            ):
                unexpected_err = (key_list[i], rc)
        if unexpected_err is not None:
            raise RuntimeError(
                f"Mooncake batch_get_into failed on {unexpected_err[0]!r}: "
                f"{unexpected_err[1]}"
            )
        if oversized_idx:
            over_vals = self.get_batch_views([key_list[i] for i in oversized_idx])
            max_seen = slot_cap
            ns = self._key_cap_namespace(key_list[0])
            for i, val in zip(oversized_idx, over_vals, strict=True):
                views[i] = val
                if val is not None and len(val) > max_seen:
                    max_seen = len(val)
            with self._mr_lock:
                self._set_read_slot_cap_locked(ns, _round_slot_cap(max_seen))
        return views

    def register_user_buffer(self, ptr: int, nbytes: int) -> bool:
        """Register an external page-aligned host arena for zero-copy multi-buffer
        RDMA writes (`batch_put_from_multi_buffers`)."""
        if not self._supports_mr_multi_put or self._closed or not ptr or nbytes <= 0:
            return False
        with self._mr_lock:
            if self._closed:
                return False
            try:
                if self._store.register_buffer(ptr, nbytes) != 0:
                    return False
            except Exception:
                return False
            self._registered_ranges = [*self._registered_ranges, (ptr, ptr + nbytes)]
            self._update_tracked_mr_bytes_locked()
            return True

    def unregister_user_buffer(self, ptr: int) -> None:
        if not ptr:
            return
        with self._mr_lock:
            if self._closed:
                return
            self._registered_ranges = [
                r for r in self._registered_ranges if r[0] != ptr
            ]
            self._update_tracked_mr_bytes_locked()
            unreg = getattr(self._store, "unregister_buffer", None)
            if callable(unreg):
                with contextlib.suppress(Exception):
                    unreg(ptr)

    def is_mr_registered(self, ptr: int, nbytes: int) -> bool:
        if not self._registered_ranges or nbytes <= 0:
            return False
        end = ptr + nbytes
        return any(lo <= ptr and end <= hi for lo, hi in self._registered_ranges)

    def put_batch_from_mr(
        self, keys: Sequence[str], ptrs: Sequence[int], sizes: Sequence[int]
    ) -> None:
        """Zero-copy RDMA write from pre-registered MR addresses."""
        if not keys:
            return
        codes = self._store.batch_put_from(
            list(keys), list(ptrs), list(sizes), self._replicate_config
        )
        if not isinstance(codes, list) or len(codes) != len(keys):
            raise RuntimeError(
                f"Mooncake batch_put_from returned invalid result for "
                f"{len(keys)} keys: {codes!r}"
            )
        self._raise_put_error("MR-write", keys, codes)

    def put_batch_from_multi_mr(
        self,
        keys: Sequence[str],
        all_ptrs: Sequence[Sequence[int]],
        all_sizes: Sequence[Sequence[int]],
    ) -> None:
        """Zero-copy hardware scatter-gather RDMA write from pre-registered MR
        header + payload addresses via `batch_put_from_multi_buffers`."""
        if not keys:
            return
        codes = self._store.batch_put_from_multi_buffers(
            list(keys),
            [list(p) for p in all_ptrs],
            [list(s) for s in all_sizes],
            self._replicate_config,
        )
        if not isinstance(codes, list) or len(codes) != len(keys):
            raise RuntimeError(
                f"Mooncake batch_put_from_multi_buffers returned invalid result "
                f"for {len(keys)} keys: {codes!r}"
            )
        self._raise_put_error("MR-multi-write", keys, codes)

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

    def get_batch_views(
        self, keys: Sequence[str]
    ) -> Sequence[memoryview | bytes | None]:
        """Zero-copy batch read via `batch_get_buffer` when supported."""
        key_list = list(keys)
        if not key_list:
            return []
        if self._accepts_buffer_view:
            buf_fn = getattr(self._store, "batch_get_buffer", None)
            if callable(buf_fn):
                raw = buf_fn(key_list)
                if isinstance(raw, list) and len(raw) == len(key_list):
                    return [
                        mv if h is not None and len(mv := memoryview(h)) > 0 else None
                        for h in raw
                    ]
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
            if self._closed:
                return
            self._closed = True
            unreg = getattr(self._store, "unregister_buffer", None)
            if callable(unreg):
                for ptr, _ in self._registered_ranges:
                    with contextlib.suppress(Exception):
                        unreg(ptr)
            self._registered_ranges = []
            for slabs in (self._write_mr_slabs, self._read_mr_slabs):
                for slab in slabs.values():
                    slab.close(unreg)
                slabs.clear()
            self._update_tracked_mr_bytes_locked()
        self._store.close()
