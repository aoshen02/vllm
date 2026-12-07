# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared object stores that deliver auxiliary outputs to other processes."""

from __future__ import annotations

import json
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


class MooncakeAuxObjectStore:
    """`AuxObjectStore` on a standalone Mooncake store."""

    def __init__(self, store: Any, replicate_config: Any) -> None:
        self._store = store
        self._replicate_config = replicate_config
        # Native MooncakeDistributedStore.put_batch consumes Python Buffer views
        # synchronously into C++; fake Python stores in tests retain references.
        self._accepts_buffer_view = type(store).__module__.startswith("mooncake")

    @classmethod
    def create(
        cls,
        config_path: str | None = None,
        hard_pin: bool = False,
        local_hostname: str | None = None,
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
        return cls(store, replicate_config)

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
    fields: dict[str, np.ndarray], metadata: dict[str, str]
) -> tuple[bytes, int, list[np.ndarray]] | bytes:
    """Plan a standard little-endian Safetensors payload with CRC-32 metadata.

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
    full_meta = {**metadata, "crc32": _checksum(ready, metadata)}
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


def _checksum(fields: dict[str, np.ndarray], metadata: dict[str, str]) -> str:
    """CRC-32 of the metadata other than the checksum, and of the arrays with
    their names, dtypes and shapes."""
    rest = sorted((k, v) for k, v in metadata.items() if k != "crc32")
    crc = zlib.crc32(json.dumps(rest).encode())
    for name in sorted(fields):
        array = np.ascontiguousarray(fields[name])
        crc = zlib.crc32(f"{name}:{array.dtype.str}:{array.shape}".encode(), crc)
        crc = zlib.crc32(memoryview(array).cast("B"), crc)
    return f"{crc:08x}"


def _load(key: str, data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The arrays and metadata of an object, checked against its checksum.
    Objects written without metadata are not checked."""
    try:
        fields, metadata = _fast_safetensors_load(data)
    except Exception as e:
        raise AuxObjectCorrupted(
            f"auxiliary-output object {key!r} does not parse"
        ) from e
    if metadata and metadata.get("crc32") != _checksum(fields, metadata):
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
    store: AuxObjectStore, keys: Sequence[str], deadline: float, timeout_s: float
) -> dict[str, bytes]:
    """Fetch all `keys` in vectorized batches when the store supports `get_batch`."""
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return {}
    batch_fn = getattr(store, "get_batch", None)
    if not callable(batch_fn):
        return {k: _get(store, k, deadline, timeout_s) for k in unique_keys}
    results: dict[str, bytes] = {}
    missing = unique_keys
    sleep_s = 0.001
    while missing:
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
        markers = batch_fn(marker_keys)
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


def read_aux_spans(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    field: str = "routed_experts",
    timeout_s: float = 600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read positions `[start, end)` of object `key` for each `(key, start,
    end)`, in order: an `aux_objects` listing as returned, or as spliced onto
    a trajectory. The spans must abut: a gap masks the sample. Return the rows
    of `field`, the token ids they were computed for, and their positions, for
    `verify_aux_rows`. Waits up to `timeout_s` in total for objects that are
    still being written."""
    rows, token_ids, positions, _ = _read_aux_spans_with_metadata(
        store, spans, field=field, timeout_s=timeout_s
    )
    return rows, token_ids, positions


def read_aux_hidden_states(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    timeout_s: float = 600.0,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Read `"hidden_states"` spans as a CPU `torch.Tensor` with its original
    dtype restored (`bfloat16` rows travel as `int16` bit patterns), plus the
    bound `token_ids` and `positions` for `verify_aux_rows`."""
    import torch

    rows, token_ids, positions, metadata = _read_aux_spans_with_metadata(
        store, spans, field="hidden_states", timeout_s=timeout_s
    )
    if rows.size == 0:
        return torch.empty(0), token_ids, positions
    tensor = torch.from_numpy(np.ascontiguousarray(rows))
    dtype_name = metadata.get("hidden_states_dtype")
    if dtype_name == "bfloat16" or (dtype_name is None and rows.dtype == np.int16):
        tensor = tensor.view(torch.bfloat16)
    elif dtype_name is not None:
        target = getattr(torch, dtype_name, None)
        if isinstance(target, torch.dtype) and tensor.dtype != target:
            tensor = tensor.view(target)
    return tensor, token_ids, positions


_PARALLEL_OBJECT_MIN_COUNT = 4
_PARALLEL_WRITE_MIN_BYTES = 2 * 1024 * 1024
_PARALLEL_READ_MIN_BYTES = 4 * 1024 * 1024
_MAX_SERIALIZE_WORKERS = 4
_MAX_LOAD_WORKERS = 8


def _serialize_object_into(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    scratch: np.ndarray | None,
) -> tuple[np.ndarray | None, bytes | memoryview]:
    """Serialize one object into a reusable uint8 scratch buffer (zero glibc
    mmap/munmap per object) and return `(scratch, buffer_view)`."""
    plan = _prepare_safetensors(fields, metadata)
    if isinstance(plan, bytes):
        return scratch, plan
    header_bytes, total_size, arrays = plan
    if scratch is None or scratch.size < total_size:
        alloc_size = max(total_size, (scratch.size * 2) if scratch is not None else 0)
        scratch = np.empty(alloc_size, dtype=np.uint8)
    _write_safetensors_into(scratch[:total_size], header_bytes, arrays)
    return scratch, memoryview(scratch[:total_size])


def _serialize_object(fields: dict[str, np.ndarray], metadata: dict[str, str]) -> bytes:
    """Serialize one object's fields to safetensors bytes with CRC-32 metadata."""
    plan = _prepare_safetensors(fields, metadata)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    deadline = time.monotonic() + timeout_s
    rows, token_ids, positions = [], [], []
    raw_by_key = _get_batch(store, [k for k, _, _ in spans], deadline, timeout_s)
    loaded: dict[str, tuple[dict[str, np.ndarray], dict[str, str]]] = {}
    if (
        len(raw_by_key) >= _PARALLEL_OBJECT_MIN_COUNT
        and sum(len(v) for v in raw_by_key.values()) >= _PARALLEL_READ_MIN_BYTES
    ):
        unique_keys = list(raw_by_key.keys())
        max_workers = min(_MAX_LOAD_WORKERS, len(unique_keys))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="vllm-aux-load"
        ) as pool:
            decoded = list(pool.map(lambda k: _load(k, raw_by_key[k]), unique_keys))
        loaded = dict(zip(unique_keys, decoded, strict=True))
    last_metadata: dict[str, str] = {}
    for index, (key, start, end) in enumerate(spans):
        if index and start != spans[index - 1][2]:
            raise ValueError(
                f"auxiliary-output span {key!r} starts at {start}, not at the "
                f"end of the span before it, {spans[index - 1][2]}"
            )
        if (cached := loaded.get(key)) is None:
            cached = _load(key, raw_by_key[key])
            loaded[key] = cached
        fields, metadata = cached
        if (
            "crc32" not in metadata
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
        rows.append(fields[field][start - first : end - first])
        token_ids.append(fields["token_ids"][start - first : end - first])
        positions.append(np.arange(start, end, dtype=np.int64))
    if not rows:
        return np.empty(0), np.empty(0, np.int32), np.empty(0, np.int64), {}
    return (
        np.concatenate(rows),
        np.concatenate(token_ids),
        np.concatenate(positions),
        last_metadata,
    )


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


@dataclass(slots=True)
class _Batch:
    objects: AuxObjects
    deadline: float
    on_done: Any = None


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
    ) -> None:
        self._store = store
        self._timeout_s = timeout_s
        # Default to single-threaded serialization inside vLLM worker processes:
        # zero-MMAP _serialize_object_into already exceeds 4 GB/s on one thread
        # while avoiding multi-thread Python GIL contention with eager PyTorch
        # kernel dispatch. Standalone bulk writers may pass serialize_workers>1.
        self._serialize_workers = max(1, int(serialize_workers))
        self._cond = threading.Condition()
        # The batches not written yet, in queue order, and the one being written.
        self._pending: deque[_Batch] = deque()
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

    def _num_queued(self) -> int:
        return len(self._pending) + (self._active is not None)

    def _expire(self, now: float) -> None:
        """Drop the queued batches past their deadline; the batch being written
        past its deadline is settled by its put."""
        if self._active is not None and self._active.deadline <= now:
            self._failing = True
        while self._pending and self._pending[0].deadline <= now:
            batch = self._pending.popleft()
            self._drop(batch.objects, self._queued_too_long())
            if batch.on_done is not None:
                batch.on_done()
            self._failing = True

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
                        batch = self._active = self._pending.popleft()
                        for key, *_ in batch.objects:
                            self._markers.pop(_drop_marker(key), None)
                    else:
                        markers, self._markers = self._markers, {}
                        closing = self._closing
                if batch is None:
                    if closing:
                        markers = self._unwritten_markers | markers
                        self._unwritten_markers = {}
                    if markers:
                        self._write_markers(markers)
                    if closing:
                        break
                    continue
                self._clear_markers(batch.objects)
                error: str | None = None
                try:
                    error = self._write(batch.deadline, batch.objects)
                except Exception as e:
                    error = f"the object store failed the write: {e!r}"
                finally:
                    if batch.on_done is not None:
                        batch.on_done()
                self._settle_batch(batch, error)
        finally:
            if self._ser_pool is not None:
                self._ser_pool.shutdown(wait=True)
                self._ser_pool = None
            self._scratch_pool.clear()
            self._store.close()

    def _settle_batch(self, batch: _Batch, error: str | None) -> None:
        late = time.monotonic() >= batch.deadline
        with self._cond:
            self._active = None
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

    def _map_objects(self, objects: AuxObjects, fn: Any) -> list[Any]:
        total_bytes = sum(a.nbytes for _, fields, _ in objects for a in fields.values())
        if (
            self._serialize_workers > 1
            and len(objects) >= _PARALLEL_OBJECT_MIN_COUNT
            and total_bytes >= _PARALLEL_WRITE_MIN_BYTES
        ):
            if self._ser_pool is None:
                self._ser_pool = ThreadPoolExecutor(
                    max_workers=self._serialize_workers,
                    thread_name_prefix="vllm-aux-ser",
                )
            return list(self._ser_pool.map(fn, range(len(objects))))
        return [fn(idx) for idx in range(len(objects))]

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

    def _write(self, deadline: float, objects: AuxObjects) -> str | None:
        keys = [key for key, _, _ in objects]
        if getattr(self._store, "_accepts_buffer_view", False):
            need = len(objects)
            if len(self._scratch_pool) < need:
                self._scratch_pool.extend([None] * (need - len(self._scratch_pool)))
            encoded = self._map_objects(
                objects,
                lambda i: _serialize_object_into(
                    objects[i][1], objects[i][2], self._scratch_pool[i]
                ),
            )
            values: list[Any] = []
            for idx, (buf, view) in enumerate(encoded):
                self._scratch_pool[idx] = buf
                values.append(view)
        else:
            values = self._map_objects(
                objects, lambda i: _serialize_object(objects[i][1], objects[i][2])
            )
        return self._send_with_retry(
            keys, deadline, lambda: self._store.put_batch(keys, values)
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
