# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy Safetensors framing, parsing, and checksums for AuxOutput objects."""

from __future__ import annotations

import json
import math
import os
import zlib
from typing import Any

import numpy as np
from safetensors.numpy import load, save

_msgspec_json: Any
try:
    import msgspec.json as _msgspec_json
except ImportError:
    _msgspec_json = None


class AuxObjectCorrupted(ValueError):
    """An object that does not parse or does not match its checksum."""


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

_xxhash: Any
try:
    import xxhash as _xxhash
except ImportError:
    _xxhash = None

_CHECKSUM_META_KEYS: tuple[str, ...] = ("xxh3_64", "crc32", "checksum")


def _resolve_checksum_algo(algo: str | None = None) -> str:
    name = (
        algo if algo is not None else os.environ.get("VLLM_AUX_OUTPUT_CHECKSUM", "auto")
    ).lower()
    if name == "auto":
        return "xxh3_64" if _xxhash is not None else "crc32"
    if name in ("none", "crc32"):
        return name
    if name == "xxh3_64":
        if _xxhash is None:
            raise RuntimeError("checksum_algo='xxh3_64' requires the 'xxhash' package")
        return name
    raise ValueError(
        f"Unsupported auxiliary-output checksum_algo {name!r}; "
        "expected 'crc32', 'xxh3_64', 'none', or 'auto'."
    )


def _checksum(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    algo: str = "crc32",
) -> str:
    """Checksum of metadata (excluding checksum keys) and sorted field arrays."""
    rest = sorted((k, v) for k, v in metadata.items() if k not in _CHECKSUM_META_KEYS)
    meta_bytes = json.dumps(rest).encode()
    if algo == "xxh3_64":
        if _xxhash is None:
            raise RuntimeError(
                "verifying checksum_algo='xxh3_64' requires the 'xxhash' package"
            )
        h = _xxhash.xxh3_64()
        h.update(meta_bytes)
        for name in sorted(fields):
            array = fields[name]
            if not array.flags["C_CONTIGUOUS"]:
                array = np.ascontiguousarray(array)
            h.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
            h.update(memoryview(array).cast("B"))
        return h.hexdigest()
    crc = zlib.crc32(meta_bytes, 0)
    for name in sorted(fields):
        array = fields[name]
        if not array.flags["C_CONTIGUOUS"]:
            array = np.ascontiguousarray(array)
        crc = zlib.crc32(f"{name}:{array.dtype.str}:{array.shape}".encode(), crc)
        crc = zlib.crc32(memoryview(array).cast("B"), crc)
    return f"{crc:08x}"


def _metadata_checksum_algo(metadata: dict[str, str]) -> str | None:
    if metadata.get("checksum") == "none":
        return "none"
    for key in ("xxh3_64", "crc32"):
        if key in metadata:
            return key
    return None


def _prepare_safetensors(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "auto",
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
    header_bytes = (
        _msgspec_json.encode(header)
        if _msgspec_json is not None
        else json.dumps(header, separators=(",", ":")).encode("utf-8")
    )
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return header_bytes, 8 + len(header_bytes) + offset, arrays


def _write_safetensors_into(
    dst: np.ndarray, header_bytes: bytes, arrays: list[np.ndarray]
) -> None:
    """Write a planned Safetensors payload into a contiguous uint8 slice."""
    pos = 8 + len(header_bytes)
    dst_mv = memoryview(dst).cast("B")
    dst_mv[:8] = len(header_bytes).to_bytes(8, "little")
    dst_mv[8:pos] = header_bytes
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
    if _msgspec_json is not None:
        header = _msgspec_json.decode(header_raw)
    else:
        header = json.loads(
            header_raw
            if isinstance(header_raw, (bytes, bytearray))
            else bytes(header_raw)
        )
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    raw_meta = header.get("__metadata__")
    if raw_meta is not None and (
        not isinstance(raw_meta, dict)
        or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        )
    ):
        raise ValueError("safetensors __metadata__ must be a dict[str, str]")
    metadata: dict[str, str] = raw_meta if raw_meta is not None else {}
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
            return load(data if isinstance(data, bytes) else bytes(data)), metadata
        raw_shape = info.get("shape")
        if not isinstance(raw_shape, list) or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in raw_shape
        ):
            raise ValueError(f"invalid shape in header for {name!r}")
        shape = tuple(raw_shape)
        start, end = info["data_offsets"]
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or isinstance(start, bool)
            or isinstance(end, bool)
        ):
            raise ValueError(f"invalid data_offsets for {name!r}")
        count = math.prod(shape)
        if (
            not (0 <= start <= end <= payload_len)
            or (end - start) != count * np_dtype.itemsize
        ):
            raise ValueError(f"out-of-bounds tensor offsets for {name!r}")
        max_end = max(max_end, end)
        fields[name] = np.frombuffer(
            data, dtype=np_dtype, count=count, offset=data_start + start
        ).reshape(shape)
    if max_end != payload_len:
        raise ValueError("safetensors payload size does not match tensor offsets")
    return fields, metadata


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


def _serialize_object(
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    checksum_algo: str = "auto",
) -> bytes:
    """Serialize one object's fields to safetensors bytes with checksum metadata."""
    plan = _prepare_safetensors(fields, metadata, checksum_algo=checksum_algo)
    if isinstance(plan, bytes):
        return plan
    header_bytes, _total_size, arrays = plan
    parts: list[bytes | memoryview] = [
        len(header_bytes).to_bytes(8, "little"),
        header_bytes,
    ]
    for a in arrays:
        if a.nbytes:
            parts.append(memoryview(a).cast("B"))
    return b"".join(parts)
