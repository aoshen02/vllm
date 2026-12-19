# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse disk weight transfer engine.

The trainer publishes each version's sparse patches as one file on storage that
every inference host can read, while the engine serves. Each worker keeps its
part of the checkpoint in host memory, as its load plan writes it; in the update
it applies the new files there and copies that whole part into the model.
"""

import bisect
import contextlib
import hashlib
import json
import math
import os
import tempfile
import time
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_num_threads

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.model_loader.reload.plan import Box

logger = init_logger(__name__)

__all__ = [
    "SparseDiskTrainerInitInfo",
    "SparseDiskTrainerWeightTransferEngine",
    "SparseDiskWeightTransferEngine",
    "SparseDiskWeightTransferInitInfo",
    "SparseDiskWeightTransferUpdateInfo",
    "diff_sparse_patches",
    "diff_sparse_patches_iter",
    "patch_file",
    "save_sparse_patches",
]

_FORMAT = "sparse_disk/1"
_FORMAT_V2 = "sparse_disk/2"
_COMPRESSED_MAGIC = b"SDZ1"
_CODEC_ZSTD = 1
_CODEC_ZLIB = 2
# Same-size integer views, so patches are copied/XORed bit for bit whatever the dtype.
_INT_VIEWS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# Most patch elements mapped to the host copy at a time.
_APPLY_CHUNK = 1 << 24
# Streaming buffer size for SDZ1 compression and decompression.
_STREAM_CHUNK = 8 << 20

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None

_ZSTD_ERRORS: tuple[type[BaseException], ...] = (
    (_zstd.ZstdError,) if _zstd is not None else ()
)


def _is_frozen(name: str, frozen_prefixes: tuple[str, ...]) -> bool:
    return bool(frozen_prefixes) and any(prefix in name for prefix in frozen_prefixes)


def _write_payload(
    dst: Any, raw: bytes, compression: str, level: int = 3
) -> None:
    """Write a safetensors payload to an open binary file, streaming
    compression when enabled to avoid duplicating the full payload in RAM."""
    if compression == "none":
        dst.write(raw)
        return
    if compression == "auto":
        compression = "zstd" if _zstd is not None else "zlib"
    if compression == "zstd":
        if _zstd is None:
            raise RuntimeError(
                "compression='zstd' requires the `zstandard` package."
            )
        dst.write(_COMPRESSED_MAGIC + bytes([_CODEC_ZSTD]))
        cctx = _zstd.ZstdCompressor(level=level)
        view = memoryview(raw)
        with cctx.stream_writer(dst, closefd=False) as writer:
            for off in range(0, len(view), _STREAM_CHUNK):
                writer.write(view[off : off + _STREAM_CHUNK])
        return
    if compression == "zlib":
        dst.write(_COMPRESSED_MAGIC + bytes([_CODEC_ZLIB]))
        comp = zlib.compressobj(level=min(level, 6))
        view = memoryview(raw)
        for off in range(0, len(view), _STREAM_CHUNK):
            chunk = comp.compress(view[off : off + _STREAM_CHUNK])
            if chunk:
                dst.write(chunk)
        tail = comp.flush()
        if tail:
            dst.write(tail)
        return
    raise ValueError(
        f"Unsupported sparse_disk compression {compression!r}; "
        "expected 'none', 'auto', 'zstd', or 'zlib'"
    )


def _stream_decompress_to_file(
    src_path: Path, codec: int, dst_path: Path
) -> None:
    """Stream-decompress an `SDZ1` file into `dst_path` in bounded memory."""
    with open(src_path, "rb") as src_f, open(dst_path, "wb") as dst_f:
        src_f.seek(5)
        if codec == _CODEC_ZSTD:
            if _zstd is None:
                raise RuntimeError(
                    f"{src_path}: zstd-compressed patch requires `zstandard`."
                )
            _zstd.ZstdDecompressor().copy_stream(
                src_f,
                dst_f,
                read_size=_STREAM_CHUNK,
                write_size=_STREAM_CHUNK,
            )
        elif codec == _CODEC_ZLIB:
            decomp = zlib.decompressobj()
            while chunk := src_f.read(_STREAM_CHUNK):
                out = decomp.decompress(chunk)
                if out:
                    dst_f.write(out)
            tail = decomp.flush()
            if tail:
                dst_f.write(tail)
            if not decomp.eof:
                raise zlib.error("truncated zlib stream")
        else:
            raise ValueError(f"{src_path}: unknown compression codec {codec}")


def _patch_cache_key(path: Path) -> tuple[str, str]:
    """Host-local cache key that changes whenever the file is replaced."""
    resolved = path.resolve()
    st = resolved.stat()
    h = hashlib.sha256()
    h.update(f"{resolved}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|".encode())
    with open(resolved, "rb") as f:
        h.update(f.read(4096))
        if st.st_size > 4096:
            f.seek(max(0, st.st_size - 4096))
            h.update(f.read(4096))
    dir_hash = hashlib.sha256(str(resolved.parent).encode()).hexdigest()[:16]
    return dir_hash, f"{dir_hash}_{h.hexdigest()[:24]}"


def _prune_old_cache_entries(
    cache_root: Path, dir_hash: str, keep: Path
) -> None:
    for entry in cache_root.glob(f"{dir_hash}_*.safetensors"):
        if entry == keep:
            continue
        with contextlib.suppress(OSError):
            entry.unlink()


@contextlib.contextmanager
def _open_patch_file(path: Path) -> Iterator[Any]:
    """Open either a raw safetensors patch file (zero-copy `safe_open`) or a
    compressed `SDZ1` patch file (stream-decompressed to a host-shared cache
    file and opened via zero-copy `safe_open`)."""
    with open(path, "rb") as f:
        magic = f.read(5)
    if len(magic) == 5 and magic[:4] == _COMPRESSED_MAGIC:
        codec = magic[4]
        if _fcntl is not None:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            base_dir = os.environ.get("VLLM_SPARSE_DISK_CACHE_DIR") or (
                tempfile.gettempdir()
            )
            cache_root = Path(base_dir) / f"vllm_sparse_disk_{uid}"
            cache_root.mkdir(parents=True, exist_ok=True)
            dir_hash, key = _patch_cache_key(path)
            cached = cache_root / f"{key}.safetensors"
            lock_path = cache_root / f"{dir_hash}.lock"
            with open(lock_path, "a+b") as lock_f:
                _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_EX)
                try:
                    if not cached.exists():
                        tmp = cache_root / f"{key}.{os.getpid()}.tmp"
                        try:
                            _stream_decompress_to_file(path, codec, tmp)
                            os.replace(tmp, cached)
                            _prune_old_cache_entries(
                                cache_root, dir_hash, keep=cached
                            )
                        except BaseException:
                            with contextlib.suppress(OSError):
                                tmp.unlink()
                            raise
                    # Downgrade to shared lock so co-located workers mmap
                    # the same decompressed file concurrently.
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_SH)
                    with safe_open(cached, framework="pt") as f:
                        yield f
                finally:
                    _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_UN)
            return
        with tempfile.TemporaryDirectory(prefix="vllm_sdz1_") as tmpdir:
            dst = Path(tmpdir) / "patch.safetensors"
            _stream_decompress_to_file(path, codec, dst)
            with safe_open(dst, framework="pt") as f:
                yield f
        return
    with safe_open(path, framework="pt") as f:
        yield f


def _tensor_sha256(t: torch.Tensor) -> str:
    flat = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def diff_sparse_patches_iter(
    pairs: Iterable[tuple[str, torch.Tensor, torch.Tensor]],
    *,
    mode: Literal["replace", "xor"] = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = (),
    dense_fallback: bool = True,
) -> tuple[list[SparseWeightPatch], dict[str, str], dict[str, str]]:
    """Streaming variant of `diff_sparse_patches` that consumes `(name,
    base_tensor, new_tensor)` triples one tensor at a time, avoiding holding
    two full checkpoints in host RAM simultaneously.

    When `mode="xor"`, patch values store `old_bits ^ new_bits` (reinterpreted
    in the tensor's dtype) so low-bit-flip RL weight updates compress far more
    compactly under Zstd/zlib while remaining strictly bit-exact.

    When `block_bytes` is a multiple of a tensor's element size (e.g. `32`
    bytes for K=32 MXFP8 blocks or `16` bytes for K=32 packed MXFP4 blocks),
    dirty elements are coalesced to block boundaries; tensors matching any
    entry in `frozen_prefixes` are skipped.

    When `dense_fallback=True` (default), any tensor whose sparse
    `(indices, values)` payload would be at least as large as a dense tensor
    (e.g. `>= 20%` dirty elements for 1-byte FP8/FP4 tensors with 4-byte
    indices) is encoded densely with empty `indices` and full `values`,
    eliminating index bloat so Zstd compresses dense bitwise-XOR deltas
    directly.

    Returns `(patches, base_sha256, target_sha256)`.
    """
    if mode not in ("replace", "xor"):
        raise ValueError(
            f"Unsupported diff mode {mode!r}; expected 'replace' or 'xor'"
        )
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}")

    patches: list[SparseWeightPatch] = []
    base_digests: dict[str, str] = {}
    target_digests: dict[str, str] = {}
    seen: set[str] = set()

    for name, base_t, new_t in pairs:
        if _is_frozen(name, frozen_prefixes):
            continue
        if name in seen:
            raise ValueError(f"{name} appears twice in diff pairs")
        seen.add(name)
        if base_t.shape != new_t.shape or base_t.dtype != new_t.dtype:
            raise ValueError(
                f"Tensor {name!r} mismatch: "
                f"base=({tuple(base_t.shape)}, {base_t.dtype}) "
                f"vs new=({tuple(new_t.shape)}, {new_t.dtype})"
            )
        elem_size = new_t.element_size()
        if elem_size not in _INT_VIEWS:
            raise ValueError(f"Unsupported element size {elem_size} for {name!r}")

        int_dt = _INT_VIEWS[elem_size]
        b_flat = base_t.detach().contiguous().view(-1).view(int_dt)
        n_flat = new_t.detach().contiguous().view(-1).view(int_dt)
        xor_flat = torch.bitwise_xor(b_flat, n_flat)
        if not bool((xor_flat != 0).any()):
            continue

        base_digests[name] = _tensor_sha256(base_t)
        target_digests[name] = _tensor_sha256(new_t)

        n_elems = int(n_flat.numel())
        index_dtype = torch.int64 if n_elems >= 2**31 else torch.int32
        index_bytes = 8 if index_dtype == torch.int64 else 4
        elems_per_block = block_bytes // elem_size
        use_blocks = (
            elems_per_block > 1
            and block_bytes % elem_size == 0
            and n_elems % elems_per_block == 0
        )
        if use_blocks:
            dirty_blocks = (xor_flat.view(-1, elems_per_block) != 0).any(dim=1)
            dirty_elems = int(dirty_blocks.sum()) * elems_per_block
        else:
            dirty_mask = xor_flat != 0
            dirty_elems = int(dirty_mask.sum())

        if (
            dense_fallback
            and n_elems > 0
            and dirty_elems * (index_bytes + elem_size) >= n_elems * elem_size
        ):
            dense_vals = xor_flat if mode == "xor" else n_flat
            patches.append(
                SparseWeightPatch(
                    name=name,
                    indices=torch.empty(0, dtype=index_dtype),
                    values=dense_vals.view(new_t.dtype)
                    .reshape(new_t.shape)
                    .cpu(),
                    full_shape=tuple(new_t.shape),
                )
            )
            continue

        if use_blocks:
            dirty_block_idx = torch.nonzero(dirty_blocks, as_tuple=False).squeeze(1)
            offsets = torch.arange(
                elems_per_block, device=dirty_block_idx.device, dtype=torch.int64
            )
            indices = (
                dirty_block_idx.to(torch.int64).unsqueeze(1) * elems_per_block
                + offsets.unsqueeze(0)
            ).reshape(-1)
        else:
            indices = torch.nonzero(dirty_mask, as_tuple=False).squeeze(1)

        idx_out = indices.to(index_dtype)
        vals_int = xor_flat[indices] if mode == "xor" else n_flat[indices]
        patches.append(
            SparseWeightPatch(
                name=name,
                indices=idx_out.cpu(),
                values=vals_int.view(new_t.dtype).cpu(),
                full_shape=tuple(new_t.shape),
            )
        )
    return patches, base_digests, target_digests


def diff_sparse_patches(
    base_state: Mapping[str, torch.Tensor],
    new_state: Mapping[str, torch.Tensor],
    *,
    mode: Literal["replace", "xor"] = "xor",
    block_bytes: int = 32,
    frozen_prefixes: tuple[str, ...] = (),
    dense_fallback: bool = True,
) -> tuple[list[SparseWeightPatch], dict[str, str], dict[str, str]]:
    """Compute checkpoint-coordinate `SparseWeightPatch` entries between
    `base_state` and `new_state` in raw bit space.

    See `diff_sparse_patches_iter` for streaming large checkpoints without
    holding both state dicts in memory simultaneously.
    """

    def _iter_pairs() -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
        for name, new_t in new_state.items():
            if _is_frozen(name, frozen_prefixes):
                continue
            if name not in base_state:
                raise KeyError(f"Tensor {name!r} missing from base_state")
            yield name, base_state[name], new_t

    return diff_sparse_patches_iter(
        _iter_pairs(),
        mode=mode,
        block_bytes=block_bytes,
        frozen_prefixes=frozen_prefixes,
        dense_fallback=dense_fallback,
    )


def _numel(box: "Box") -> int:
    return math.prod(b - a for a, b in box)


def patch_file(patch_dir: str | Path, version: int) -> Path:
    """The file that holds `version`'s patches."""
    return Path(patch_dir) / f"patch-{version:012d}.safetensors"


def save_sparse_patches(
    patches: Iterable[SparseWeightPatch],
    patch_dir: str | Path,
    version: int,
    *,
    mode: Literal["replace", "xor"] = "replace",
    compression: Literal["none", "auto", "zstd", "zlib"] = "none",
    compress_level: int = 3,
    base_sha256: Mapping[str, str] | None = None,
    target_sha256: Mapping[str, str] | None = None,
) -> Path:
    """Write `version`'s patches, the changes from `version - 1`, to `patch_dir`.

    By default (`mode="replace"`, `compression="none"`, no digests), writes a
    `sparse_disk/1` safetensors file where patch values overwrite checkpoint
    values at strictly increasing flat indices.

    With `mode="xor"`, patch values store `old_bits ^ new_bits` and are applied
    by bitwise XOR on the worker; combined with `compression="auto"` / `"zstd"`
    / `"zlib"`, low-bit-flip RL deltas compress substantially smaller. Optional
    `base_sha256` and `target_sha256` maps enable fail-closed verification on
    workers initialized with `verify_sha256=True`.
    """
    if mode not in ("replace", "xor"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'replace' or 'xor'")
    if compression not in ("none", "auto", "zstd", "zlib"):
        raise ValueError(
            f"Unsupported sparse_disk compression {compression!r}; "
            "expected 'none', 'auto', 'zstd', or 'zlib'"
        )
    if compression == "zstd" and _zstd is None:
        raise RuntimeError(
            "compression='zstd' requires the `zstandard` package."
        )
    groups: dict[torch.dtype, list[SparseWeightPatch]] = {}
    dense_patches: list[SparseWeightPatch] = []
    names: set[str] = set()
    for patch in patches:
        indices = patch.indices
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"indices of {patch.name} must be int32 or int64")
        if patch.name in names:
            raise ValueError(f"{patch.name} is patched twice")
        names.add(patch.name)
        full_numel = math.prod(patch.full_shape)
        if (
            indices.ndim == 1
            and indices.numel() == 0
            and full_numel > 0
            and patch.values.numel() == full_numel
        ):
            dense_patches.append(patch)
            continue
        if indices.ndim != 1 or indices.shape != patch.values.shape:
            raise ValueError(
                f"indices and values of {patch.name} must be 1-D and the same length"
            )
        if indices.numel() and not (
            bool((indices[1:] > indices[:-1]).all())
            and int(indices[0]) >= 0
            and int(indices[-1]) < full_numel
        ):
            raise ValueError(
                f"indices of {patch.name} must be strictly increasing and in range"
            )
        groups.setdefault(patch.values.dtype, []).append(patch)
    tensors: dict[str, torch.Tensor] = {}
    entries = []
    for i, group in enumerate(groups.values()):
        wide = any(math.prod(p.full_shape) >= 2**31 for p in group)
        index_dtype = torch.int64 if wide else torch.int32
        tensors[f"{i}.indices"] = torch.cat(
            [p.indices.detach().cpu().to(index_dtype) for p in group]
        )
        tensors[f"{i}.values"] = torch.cat([p.values.detach().cpu() for p in group])
        entries += [
            {
                "name": p.name,
                "shape": list(p.full_shape),
                "group": i,
                "count": p.indices.numel(),
            }
            for p in group
        ]
    for j, patch in enumerate(dense_patches):
        key = f"d.{j}"
        tensors[key] = (
            patch.values.detach().cpu().contiguous().reshape(patch.full_shape)
        )
        entries.append(
            {
                "name": patch.name,
                "shape": list(patch.full_shape),
                "dense": True,
                "key": key,
            }
        )
    use_v2 = (
        mode != "replace"
        or bool(base_sha256)
        or bool(target_sha256)
        or bool(dense_patches)
    )
    metadata: dict[str, str] = {
        "format": _FORMAT_V2 if use_v2 else _FORMAT,
        "patches": json.dumps(entries),
    }
    if use_v2:
        metadata["mode"] = mode
    if base_sha256:
        metadata["base_sha256"] = json.dumps(dict(base_sha256))
    if target_sha256:
        metadata["target_sha256"] = json.dumps(dict(target_sha256))
    raw = save(tensors, metadata)
    # Created exclusively and written in place, as `save_file` may rename a
    # temporary file, which object-store mounts cannot do; opened outside the
    # try, so a published version is never removed. A version is applied only
    # after this returns, and a file cut short by a crash fails to open.
    path = patch_file(patch_dir, version)
    f = open(path, "xb")  # noqa: SIM115
    try:
        with f:
            _write_payload(
                f, raw, compression=compression, level=compress_level
            )
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    return path


@dataclass
class SparseDiskWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side init info for the sparse disk backend."""

    patch_dir: str
    """Directory the trainer publishes patch files to, at the same path on every
    inference host."""
    base_version: int = 0
    """Version of the checkpoint the inference servers started from."""
    verify_sha256: bool = False
    """Require and verify per-tensor `base_sha256` and `target_sha256` digests
    fail-closed before and after applying each file."""
    frozen_prefixes: tuple[str, ...] = ()
    """Name substrings of frozen checkpoint tensors (e.g. large immutable
    lookup tables) that are never patched and can be omitted from each worker's
    host copy when direct reload does not reprocess them."""

    def __post_init__(self) -> None:
        self.frozen_prefixes = tuple(self.frozen_prefixes)


@dataclass
class SparseDiskWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Update info for the sparse disk backend."""

    version: int
    stage_only: bool = False
    """If True, read, decompress, validate, and apply patch files up to
    `version` into the worker's host copy on CPU without touching live GPU
    weights or caches (safe while the engine continues serving). A subsequent
    call with `stage_only=False` commits the already-staged host copy during
    the pause."""


class SparseDiskWeightTransferEngine(
    WeightTransferEngine[
        SparseDiskWeightTransferInitInfo, SparseDiskWeightTransferUpdateInfo
    ]
):
    """Applies published patch files to this worker's host copy of its part of
    the checkpoint, then loads that whole part into the model.

    The first update builds the copy from the startup checkpoint, at
    `base_version`, and replays the files after it; a restarted server does the
    same. The copy holds what the load plan writes on this worker, in pinned
    memory where available.
    """

    init_info_cls = SparseDiskWeightTransferInitInfo
    update_info_cls = SparseDiskWeightTransferUpdateInfo
    supports_draft_weight_update = False

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self._init_info: SparseDiskWeightTransferInitInfo | None = None
        self._copy: _HostCopy | None = None
        # The version the model holds; it outlives the copy.
        self._loaded = 0

    def init_transfer_engine(self, init_info: SparseDiskWeightTransferInitInfo) -> None:
        """Check that the model can load through a load plan from its startup
        checkpoint files."""
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.default_loader import (
            DefaultModelLoader,
        )
        from vllm.model_executor.model_loader.reload import check_plannable

        load_format = self.vllm_config.load_config.load_format
        loader = get_model_loader(self.vllm_config.load_config)
        if type(loader) is not DefaultModelLoader or load_format in (
            "fastsafetensors",
            "instanttensor",
        ):
            raise ValueError(
                "sparse_disk builds its copy from the checkpoint files on the host "
                f"and needs the default loader, not load_format={load_format!r}"
            )
        if self._init_info is None:
            self._loaded = init_info.base_version
        elif init_info.base_version != self._init_info.base_version:
            raise ValueError(
                f"this server started from version {self._init_info.base_version}, "
                f"not {init_info.base_version}; restart it from that checkpoint"
            )
        if getattr(self.model, "secondary_weights", ()):
            raise ValueError("sparse_disk does not support secondary weight sources")
        check_plannable(self.model)
        self.shutdown()
        self._init_info = init_info

    def start_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import start_reload

        start_reload(self.model)

    def finish_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import finish_reload

        finish_reload(self.model, self.model_config, self.device)

    def parameter_sha256(
        self, names: Iterable[str] | None = None
    ) -> dict[str, str]:
        """Compute raw-byte SHA-256 digests of live model parameters (for
        post-reload verification gates)."""
        wanted = set(names) if names is not None else None
        out: dict[str, str] = {}
        for name, param in self.model.named_parameters():
            if wanted is not None and name not in wanted:
                continue
            out[name] = _tensor_sha256(param)
        return out

    def receive_weights(self, update_info: SparseDiskWeightTransferUpdateInfo) -> None:
        """Bring the host copy to the version, then load it into the model."""
        init_info = self._init_info
        if init_info is None:
            raise RuntimeError(
                "Sparse disk weight transfer engine not initialized. "
                "Call init_transfer_engine() first."
            )
        newest = max(self._loaded, self._copy.version if self._copy else 0)
        if update_info.version < newest:
            raise RuntimeError(
                f"this server has applied version {newest}, newer than "
                f"{update_info.version}; versions only move forward"
            )
        if self._copy is None:
            if update_info.stage_only:
                raise RuntimeError(
                    "Sparse disk host copy is not built yet; run an initial "
                    "send_weights() at base_version before calling stage_weights()."
                )
            self._copy = _HostCopy(
                self,
                init_info.base_version,
                frozen_prefixes=init_info.frozen_prefixes,
            )
        copy = self._copy
        # Stage 1 runs while serving: keep all mapping strictly on CPU so we
        # never contend for live GPU memory or synchronize the serving stream.
        map_device = (
            torch.device("cpu") if update_info.stage_only else self.device
        )
        mapped_on_accelerator = False
        with set_default_torch_num_threads():
            while copy.version < update_info.version:
                path = patch_file(init_info.patch_dir, copy.version + 1)
                started = time.perf_counter()
                try:
                    with _open_patch_file(path) as f:
                        mode, writes, target_sha256 = copy.map(
                            f,
                            verify_sha256=init_info.verify_sha256,
                            map_device=map_device,
                        )
                except (
                    ValueError,
                    SafetensorError,
                    zlib.error,
                    *_ZSTD_ERRORS,
                ) as e:
                    raise ValueError(f"{path}: {e}") from e
                if map_device.type != "cpu":
                    mapped_on_accelerator = True
                try:
                    for dtype, positions, values in writes:  # bit for bit
                        buf_view = copy.buffers[dtype].view(values.dtype)
                        if mode == "xor":
                            buf_view[positions] ^= values
                        else:
                            buf_view[positions] = values
                    if init_info.verify_sha256 and target_sha256:
                        copy.verify_digests(target_sha256, stage="target")
                except BaseException:
                    self.shutdown()  # partly written: rebuilt at the next update
                    raise
                del writes  # before the next file is mapped
                copy.version += 1
                logger.info(
                    "Applied %s (mode=%s, stage_only=%s) in %.2f s",
                    path,
                    mode,
                    update_info.stage_only,
                    time.perf_counter() - started,
                )
        if update_info.stage_only:
            return
        if mapped_on_accelerator:
            torch.accelerator.empty_cache()  # the mapping's temporaries
        copy.load(self.model)
        self._loaded = copy.version

    def shutdown(self) -> None:
        copy = self._copy
        if copy is not None:
            for ptr in copy.registered:
                copy.runtime.unregister_host(ptr)
        self._copy = None


def _can_skip_frozen(
    model: torch.nn.Module, plan: Any, name: str
) -> tuple[bool, list[str]]:
    """Return whether frozen checkpoint tensor `name` can be omitted from the
    host copy without direct reload zeroing or reprocessing it."""
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase,
    )

    dest = plan.get_dest(name)
    entry = plan.entries[name]
    if dest is None or entry.writes is None:
        return False, []
    for _, dst in dest:
        if getattr(dst, "fill_on_reload", False):
            return False, []
    param_names: list[str] = []
    for w in entry.writes:
        mod = model.get_submodule(w.module) if w.module else model
        if isinstance(getattr(mod, "quant_method", None), QuantizeMethodBase):
            return False, []
        param_names.append(f"{w.module}.{w.tensor}" if w.module else w.tensor)
    return True, param_names


class _HostCopy:
    """A worker's part of the checkpoint at `version`, as its load plan writes
    it: per checkpoint dtype, one host buffer of every box this worker loads.
    A name the plan leaves to `load_weights` holds its whole tensor there."""

    def __init__(
        self,
        engine: SparseDiskWeightTransferEngine,
        version: int,
        *,
        frozen_prefixes: tuple[str, ...] = (),
    ) -> None:
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.reload import plan_loads
        from vllm.utils.platform_utils import is_pin_memory_available
        from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime

        started = time.perf_counter()
        self.version = version
        self.device = device = engine.device
        model, model_config = engine.model, engine.model_config
        loader = get_model_loader(engine.vllm_config.load_config)
        # what the default loader feeds the model, as at the cold start
        meta = [
            ParamMeta(n, t.dtype, tuple(t.shape))
            for n, t in loader.get_all_weights(model_config, model)
        ]
        # every one of them, to check patch files against
        self.catalog = {m.name: (m.shape, m.dtype) for m in meta}
        self.plan = plan_loads(model, meta)
        # name -> [(box, offset into its dtype's buffer)]
        self.parts: dict[str, list[tuple[Box, int]]] = {}
        self.frozen_names: set[str] = set()
        self.frozen_param_names: list[str] = []
        retained_frozen: list[str] = []
        sizes: dict[torch.dtype, int] = {}
        for m in meta:
            if _is_frozen(m.name, frozen_prefixes):
                ok, param_names = _can_skip_frozen(model, self.plan, m.name)
                if ok:
                    self.frozen_names.add(m.name)
                    self.frozen_param_names.extend(param_names)
                    continue
                retained_frozen.append(m.name)
            for box in self.plan.get_boxes(m.name) or ():
                offset = sizes.get(m.dtype, 0)
                self.parts.setdefault(m.name, []).append((box, offset))
                sizes[m.dtype] = offset + _numel(box)
        if retained_frozen:
            logger.warning(
                "Retained %d frozen_prefixes tensors in host copy because "
                "direct reload requires reloading them (e.g. %s)",
                len(retained_frozen),
                retained_frozen[:5],
            )
        self.fallbacks = [
            m.name
            for m in meta
            if m.name not in self.frozen_names
            and self.plan.get_dest(m.name) is None
        ]
        self.buffers = {d: torch.empty(n, dtype=d) for d, n in sizes.items()}
        with set_default_torch_num_threads():
            for name, t in loader.get_all_weights(model_config, model):
                if name in self.frozen_names:
                    continue
                for box, flat in self._views(name):
                    part = t[tuple(slice(a, b) for a, b in box)]
                    flat.view(part.shape).copy_(part)
        self.pairs = [
            (dst, dict(self._views(name))[box].view(dst.shape))
            for name in self.parts
            for box, dst in self.plan.get_dest(name) or ()
        ]
        self._index_geometry()
        # last, so that a failure above leaves no registration behind
        pin = device.type != "cpu" and is_pin_memory_available()
        self.runtime = get_device_runtime()
        self.registered = [
            b.data_ptr()
            for b in self.buffers.values()
            if pin and self.runtime.register_host(b.data_ptr(), b.nbytes)
        ]
        logger.info(
            "Built the host copy of %d tensors (%d frozen skipped, %.2f GiB, %s) "
            "in %.1f s",
            len(meta) - len(self.frozen_names),
            len(self.frozen_names),
            sum(b.nbytes for b in self.buffers.values()) / 2**30,
            "pinned" if self.registered else "pageable",
            time.perf_counter() - started,
        )

    def _views(self, name: str) -> list[tuple["Box", torch.Tensor]]:
        parts = self.parts.get(name, ())
        flat = self.buffers[self.catalog[name][1]] if parts else None
        return [(box, flat[o : o + _numel(box)]) for box, o in parts]  # type: ignore[index]

    def _index_geometry(self) -> None:
        """Tensors to map patch elements in bulk: per checkpoint name, its shape
        and, per slot, one of its boxes on this worker with its copy offset;
        slots past its last box are empty. Kept on CPU (for `stage_only=True`)
        and mirrored to `self.device` when non-CPU."""
        self.ids = {name: i for i, name in enumerate(self.catalog)}
        ndim = max([1, *(len(shape) for shape, _ in self.catalog.values())])
        slots = max([1, *map(len, self.parts.values())])
        shapes, boxes, bases = [], [], []
        for name, (shape, _) in self.catalog.items():
            parts = [
                ([(0, 1)] * (ndim - len(box)) + list(box), offset)
                for box, offset in self.parts.get(name, ())
            ]
            parts += [([(0, 0)] * ndim, 0)] * (slots - len(parts))
            shapes.append([1] * (ndim - len(shape)) + list(shape))
            boxes.append([box for box, _ in parts])
            bases.append([offset for _, offset in parts])
        box_cpu = torch.tensor(boxes, dtype=torch.long)
        self.cpu_geometry = (
            torch.tensor(shapes, dtype=torch.long).T.contiguous(),
            box_cpu[..., 0].permute(1, 2, 0).contiguous(),
            box_cpu[..., 1].permute(1, 2, 0).contiguous(),
            torch.tensor(bases, dtype=torch.long).T.contiguous(),
        )
        if self.device.type == "cpu":
            self.geometry = self.cpu_geometry
        else:
            self.geometry = tuple(t.to(self.device) for t in self.cpu_geometry)

    def verify_digests(
        self, expected: Mapping[str, str], *, stage: str
    ) -> tuple[int, int]:
        """Fail-closed SHA-256 check on every tensor this worker holds whole
        (single-box or multi-box exact tiling). Returns `(verified,
        skipped_sharded)`."""
        verified = 0
        skipped_sharded = 0
        for name, expected_sha in expected.items():
            if name not in self.catalog or name in self.frozen_names:
                continue
            parts = self._views(name)
            if not parts:
                continue
            shape, dtype = self.catalog[name]
            total_elems = math.prod(shape)
            if len(parts) == 1 and _numel(parts[0][0]) == total_elems:
                actual_sha = _tensor_sha256(parts[0][1])
            elif sum(_numel(box) for box, _ in parts) == total_elems:
                full = torch.empty(shape, dtype=dtype)
                covered = torch.zeros(shape, dtype=torch.bool)
                for box, flat in parts:
                    slices = tuple(slice(a, b) for a, b in box)
                    full[slices].copy_(flat.view(full[slices].shape))
                    covered[slices] = True
                if not bool(covered.all()):
                    skipped_sharded += 1
                    continue
                actual_sha = _tensor_sha256(full)
            else:
                skipped_sharded += 1
                continue
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Fail-closed {stage} SHA256 mismatch on {name!r}: "
                    f"got={actual_sha[:16]} expected={expected_sha[:16]}"
                )
            verified += 1
        if skipped_sharded:
            log_fn = logger.warning if verified == 0 else logger.debug
            log_fn(
                "SHA-256 %s check verified %d whole tensors (%d sharded tensors "
                "cannot be full-tensor hashed on a single TP rank)",
                stage,
                verified,
                skipped_sharded,
            )
        return verified, skipped_sharded

    def map(
        self,
        f: Any,
        *,
        verify_sha256: bool = False,
        map_device: torch.device | None = None,
    ) -> tuple[
        str,
        list[tuple[torch.dtype, torch.Tensor | slice, torch.Tensor]],
        dict[str, str],
    ]:
        """Check every patch of the open file `f` against the checkpoint and
        find where its values land in this copy, without touching it:
        `(mode, [(buffer dtype, positions_or_slice, values as same-size
        integers)], target_sha256)`."""
        metadata = f.metadata() or {}
        fmt = metadata.get("format")
        if fmt not in (_FORMAT, _FORMAT_V2):
            raise ValueError(f"not a {_FORMAT} or {_FORMAT_V2} patch file")
        mode = metadata.get("mode", "replace")
        if mode not in ("replace", "xor"):
            raise ValueError(f"unsupported patch mode {mode!r}")
        entries = json.loads(metadata["patches"])
        if len({e["name"] for e in entries}) != len(entries):
            raise ValueError("a tensor is patched twice")
        base_sha256: dict[str, str] = (
            json.loads(metadata["base_sha256"]) if "base_sha256" in metadata else {}
        )
        target_sha256: dict[str, str] = (
            json.loads(metadata["target_sha256"])
            if "target_sha256" in metadata
            else {}
        )
        for e in entries:
            is_active = bool(e.get("dense")) or e.get("count", 0) > 0
            if e["name"] in self.frozen_names and is_active:
                raise ValueError(
                    f"{e['name']} is excluded by frozen_prefixes and cannot be patched"
                )
        if verify_sha256:
            active_names = [
                e["name"]
                for e in entries
                if e.get("dense") or e.get("count", 0) > 0
            ]
            missing_base = [n for n in active_names if n not in base_sha256]
            missing_target = [n for n in active_names if n not in target_sha256]
            if missing_base or missing_target:
                raise ValueError(
                    "verify_sha256=True requires base_sha256 and target_sha256 "
                    f"for all patched tensors (missing base={missing_base[:5]}, "
                    f"target={missing_target[:5]})"
                )
            if base_sha256:
                self.verify_digests(base_sha256, stage="base")
        writes: list[tuple[torch.dtype, torch.Tensor | slice, torch.Tensor]] = []
        dense_entries = [e for e in entries if e.get("dense")]
        sparse_entries = [e for e in entries if not e.get("dense")]
        for e in dense_entries:
            name = e["name"]
            if name not in self.catalog:
                raise ValueError(f"{name} is not in the checkpoint")
            raw_val = f.get_tensor(e["key"])
            ckpt_shape, ckpt_dtype = self.catalog[name]
            if (tuple(e["shape"]), raw_val.dtype) != (ckpt_shape, ckpt_dtype):
                raise ValueError(
                    f"{name} is {e['shape']} {raw_val.dtype}, "
                    f"the checkpoint {self.catalog[name]}"
                )
            if tuple(raw_val.shape) != ckpt_shape:
                raise ValueError(
                    f"dense patch tensor for {name} has shape "
                    f"{tuple(raw_val.shape)}, expected {ckpt_shape}"
                )
            int_dt = _INT_VIEWS[raw_val.element_size()]
            val_int = raw_val.contiguous().view(int_dt)
            for box, offset in self.parts.get(name, ()):
                part = (
                    val_int[tuple(slice(a, b) for a, b in box)]
                    .contiguous()
                    .reshape(-1)
                )
                writes.append((ckpt_dtype, slice(offset, offset + _numel(box)), part))
        for i in sorted({e["group"] for e in sparse_entries}):
            group = [e for e in sparse_entries if e["group"] == i]
            indices = f.get_tensor(f"{i}.indices")
            values = f.get_tensor(f"{i}.values")
            for e in group:
                if e["name"] not in self.catalog:
                    raise ValueError(f"{e['name']} is not in the checkpoint")
                if (tuple(e["shape"]), values.dtype) != self.catalog[e["name"]]:
                    raise ValueError(
                        f"{e['name']} is {e['shape']} {values.dtype}, "
                        f"the checkpoint {self.catalog[e['name']]}"
                    )
            counts = torch.tensor([e["count"] for e in group])
            if (
                counts.dtype != torch.int64
                or indices.dtype not in (torch.int32, torch.int64)
                or (counts < 0).any()
                or not indices.shape == values.shape == (int(counts.sum()),)
            ):
                raise ValueError(f"bad group {i}")
            names = [e["name"] for e in group]
            values = values.view(_INT_VIEWS[values.element_size()])
            for positions, src in self._map_bulk(
                names, counts, indices, values, map_device=map_device
            ):
                writes.append((self.catalog[names[0]][1], positions, src))
        return mode, writes, target_sha256

    def _map_bulk(
        self,
        names: list[str],
        counts: torch.Tensor,
        indices: torch.Tensor,
        values: torch.Tensor,
        *,
        map_device: torch.device | None = None,
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        """Check and map every element, a chunk at a time on `map_device`,
        and yield the copy offset and value of each one in a box."""
        dev = self.device if map_device is None else map_device
        geom = self.cpu_geometry if dev.type == "cpu" else self.geometry
        ids = torch.tensor([self.ids[n] for n in names], device=dev)
        size, start, stop, base = (t[..., ids] for t in geom)
        numel = size.prod(0)
        slots = [len(self.parts.get(n, ())) for n in names]
        boxes = torch.tensor(slots, device=dev)
        ends = counts.cumsum(0)
        ends_list = ends.tolist()
        chunk = _chunk_elements(dev)
        for lo in range(0, indices.numel(), chunk):
            hi = min(lo + chunk, indices.numel())
            first = max(lo - 1, 0)  # with the last element before, for the order
            a = bisect.bisect_right(ends_list, first)
            b = bisect.bisect_left(ends_list, hi) + 1
            span = ends[a:b].clamp(max=hi) - (ends[a:b] - counts[a:b]).clamp(min=first)
            k = torch.repeat_interleave(
                torch.arange(a, b, device=dev),
                span.to(dev),
                output_size=hi - first,
            )
            index = indices[first:hi].to(dev).long()
            falling = (k[1:] == k[:-1]) & (index[1:] <= index[:-1])
            bad = torch.cat([k[1:][falling], k[(index < 0) | (index >= numel[k])]])
            if bad.numel():
                raise ValueError(f"bad indices for {names[int(bad.min())]}")
            k, index = k[lo - first :], index[lo - first :]
            src = values[lo:hi].to(dev)
            for s in range(max(slots)):
                if s:  # only the names with a box in this slot
                    more = (boxes[k] > s).nonzero().view(-1)
                    k, index, src = k[more], index[more], src[more]
                rest = index
                selected = torch.ones_like(index, dtype=torch.bool)
                position = base[s, k]
                stride = torch.ones_like(index)
                for d in reversed(range(size.shape[0])):
                    extent = size[d, k]
                    coord = rest % extent
                    rest = rest // extent
                    a_d, b_d = start[s, d, k], stop[s, d, k]
                    selected &= (coord >= a_d) & (coord < b_d)
                    position += (coord - a_d) * stride
                    stride *= b_d - a_d
                chosen = selected.nonzero().view(-1)
                yield position[chosen].cpu(), src[chosen].cpu()

    def load(self, model: torch.nn.Module) -> None:
        """Copy the whole part into the model and report it loaded."""
        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        for dst, src in self.pairs:
            dst.copy_(src, non_blocking=src.dtype == dst.dtype)
        for name in self.parts:
            for w in self.plan.entries[name].writes or ():
                mark_loaded(model, f"{w.module}.{w.tensor}" if w.module else w.tensor)
        for param_name in self.frozen_param_names:
            mark_loaded(model, param_name)
        if self.fallbacks:
            model.load_weights(
                [
                    (n, self._views(n)[0][1].view(self.catalog[n][0]).clone())
                    for n in self.fallbacks
                ]
            )


def _chunk_elements(device: torch.device) -> int:
    """Patch elements to map at once: about 200 bytes each of free device
    memory, within bounds."""
    from vllm.platforms import current_platform

    if device.type == "cpu":
        return _APPLY_CHUNK
    free = current_platform.free_device_memory(device)
    free += torch.accelerator.memory_reserved(device)
    free -= torch.accelerator.memory_allocated(device)
    return max(1 << 20, min(_APPLY_CHUNK, free // 200))


@dataclass
class SparseDiskTrainerInitInfo(TrainerInitInfo):
    """Trainer-side init info for the sparse disk backend; the sender ships the
    worker-side fields at the handshake."""

    backend: ClassVar[str] = "sparse_disk"

    patch_dir: str
    """Directory to publish patch files to; every inference host must read it at
    the same path."""
    base_version: int = 0
    """Version of the checkpoint the inference servers started from; the first
    `publish` writes the next one."""
    mode: Literal["replace", "xor"] = "replace"
    """Patch encoding: `'replace'` overwrites values directly (`sparse_disk/1`),
    `'xor'` writes bitwise-XOR deltas (`sparse_disk/2`) for higher compression."""
    compression: Literal["none", "auto", "zstd", "zlib"] = "none"
    """Payload compression for published patch files."""
    compress_level: int = 3
    """Compression level passed to Zstd/zlib when `compression != 'none'`."""
    verify_sha256: bool = False
    """Propagated to workers: require and verify base/target SHA-256
    fail-closed."""
    frozen_prefixes: tuple[str, ...] = ()
    """Propagated to workers and used as default for `publish_diff` /
    `publish_diff_iter`: skip immutable checkpoint tensors from diffing and
    worker host copies."""

    def __post_init__(self) -> None:
        self.frozen_prefixes = tuple(self.frozen_prefixes)


class SparseDiskTrainerWeightTransferEngine(
    TrainerWeightTransferEngine[SparseDiskTrainerInitInfo]
):
    """Trainer-side sparse disk weight transfer engine.

    `publish(patches)`, `publish_diff(base_state, new_state)`, or streaming
    `publish_diff_iter(pairs)` writes the next version while the engine serves;
    optional `stage_weights()` pre-applies it to the workers' host copies on
    CPU while serving continues; `send_weights()`, called in the pause, loads
    it into the inference models.
    """

    init_info_cls = SparseDiskTrainerInitInfo

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        patch_dir: str,
        version: int,
        mode: Literal["replace", "xor"] = "replace",
        compression: Literal["none", "auto", "zstd", "zlib"] = "none",
        compress_level: int = 3,
        verify_sha256: bool = False,
        frozen_prefixes: tuple[str, ...] = (),
        source: WeightSource | None = None,
        is_sender: bool = True,
    ) -> None:
        if source is not None:
            raise ValueError(
                "Sparse disk weight transfer takes no WeightSource; pass each "
                "round's patches to publish(patches) instead."
            )
        super().__init__(client=client, source=source, is_sender=is_sender)
        self.patch_dir = patch_dir
        self.mode: Literal["replace", "xor"] = mode
        self.compression: Literal["none", "auto", "zstd", "zlib"] = compression
        self.compress_level = compress_level
        self.verify_sha256 = verify_sha256
        self.frozen_prefixes: tuple[str, ...] = tuple(frozen_prefixes)
        # The last version published.
        self.version = version

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseDiskTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        engine = cls(
            client=client,
            patch_dir=init_info.patch_dir,
            version=init_info.base_version,
            mode=init_info.mode,
            compression=init_info.compression,
            compress_level=init_info.compress_level,
            verify_sha256=init_info.verify_sha256,
            frozen_prefixes=init_info.frozen_prefixes,
            source=source,
            is_sender=init_info.is_sender,
        )
        engine._apply_pause_config(init_info)
        if engine.is_sender:
            payload: dict[str, Any] = {
                "patch_dir": engine.patch_dir,
                "base_version": engine.version,
            }
            if engine.verify_sha256:
                payload["verify_sha256"] = True
            if engine.frozen_prefixes:
                payload["frozen_prefixes"] = list(engine.frozen_prefixes)
            client.init_weight_transfer_engine(payload)
        return engine

    def publish(
        self,
        patches: Iterable[SparseWeightPatch],
        *,
        base_sha256: Mapping[str, str] | None = None,
        target_sha256: Mapping[str, str] | None = None,
    ) -> None:
        """Write the next version's patches."""
        if self.is_sender:
            save_sparse_patches(
                patches,
                self.patch_dir,
                self.version + 1,
                mode=self.mode,
                compression=self.compression,
                compress_level=self.compress_level,
                base_sha256=base_sha256,
                target_sha256=target_sha256,
            )
            self.version += 1

    def publish_diff_iter(
        self,
        pairs: Iterable[tuple[str, torch.Tensor, torch.Tensor]],
        *,
        block_bytes: int = 32,
        frozen_prefixes: tuple[str, ...] | None = None,
        dense_fallback: bool = True,
    ) -> Path | None:
        """Stream `(name, base_tensor, new_tensor)` pairs, diff them in raw bit
        space, and publish the next version without holding two full
        checkpoints in memory simultaneously."""
        if not self.is_sender:
            return None
        prefixes = (
            self.frozen_prefixes
            if frozen_prefixes is None
            else tuple(frozen_prefixes)
        )
        patches, base_digests, target_digests = diff_sparse_patches_iter(
            pairs,
            mode=self.mode,
            block_bytes=block_bytes,
            frozen_prefixes=prefixes,
            dense_fallback=dense_fallback,
        )
        path = save_sparse_patches(
            patches,
            self.patch_dir,
            self.version + 1,
            mode=self.mode,
            compression=self.compression,
            compress_level=self.compress_level,
            base_sha256=base_digests if self.verify_sha256 else None,
            target_sha256=target_digests if self.verify_sha256 else None,
        )
        self.version += 1
        return path

    def publish_diff(
        self,
        base_state: Mapping[str, torch.Tensor],
        new_state: Mapping[str, torch.Tensor],
        *,
        block_bytes: int = 32,
        frozen_prefixes: tuple[str, ...] | None = None,
        dense_fallback: bool = True,
    ) -> Path | None:
        """Diff `new_state` against `base_state` in raw bit space and publish
        the next version with optional XOR encoding, compression, and SHA-256
        digests."""
        if not self.is_sender:
            return None
        prefixes = (
            self.frozen_prefixes
            if frozen_prefixes is None
            else tuple(frozen_prefixes)
        )
        patches, base_digests, target_digests = diff_sparse_patches(
            base_state,
            new_state,
            mode=self.mode,
            block_bytes=block_bytes,
            frozen_prefixes=prefixes,
            dense_fallback=dense_fallback,
        )
        path = save_sparse_patches(
            patches,
            self.patch_dir,
            self.version + 1,
            mode=self.mode,
            compression=self.compression,
            compress_level=self.compress_level,
            base_sha256=base_digests if self.verify_sha256 else None,
            target_sha256=target_digests if self.verify_sha256 else None,
        )
        self.version += 1
        return path

    def stage_weights(self) -> None:
        """Stage the last published version into each worker's host copy on CPU
        while the engine continues serving (Stage 1 of two-stage decoupled
        updates)."""
        if not self.is_sender:
            return
        self.client.update_weights({"version": self.version, "stage_only": True})

    def send_weights(self) -> None:
        """Update the inference side to the last published version."""
        if not self.is_sender:
            return
        with self._pause_for_update():
            self.client.start_weight_update()
            self.client.update_weights({"version": self.version})
            self.client.finish_weight_update()
