# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side control plane for execution auxiliary outputs."""

from __future__ import annotations

import hashlib
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

import numpy as np
import regex as re

import vllm.envs as envs
from vllm.distributed.aux_output_connector.object_store import (
    aux_salt_dir,
    client_cache_salt,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    get_routed_experts_bytes_per_token,
)
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import (
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from queue import Queue

    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import ExternalBlockHash
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


def send_listed_abort_outputs(
    requests: list[Request],
    output_queue: Queue[tuple[int, EngineCoreOutputs] | bytes],
) -> list[Request]:
    """Send the final outputs of the aborted requests that have an object
    listing, with it, and return the other requests."""
    outputs: defaultdict[int, list[EngineCoreOutput]] = defaultdict(list)
    unlisted = []
    for request in requests:
        if request.aux_objects is None:
            unlisted.append(request)
            continue
        outputs[request.client_index].append(
            EngineCoreOutput(
                request.request_id,
                [],
                finish_reason=FinishReason.ABORT,
                aux_objects=request.aux_objects,
            )
        )
    for client_index, client_outputs in outputs.items():
        finished = {output.request_id for output in client_outputs}
        eco = EngineCoreOutputs(finished_requests=finished, outputs=client_outputs)
        output_queue.put_nowait((client_index, eco))
    return unlisted


def object_put_timeout_s() -> float:
    """Seconds an object write may take from being queued: 80% of the
    execute-model timeout, so that a step waiting on a full queue returns in
    time."""
    return 0.8 * envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS


def retained_objects(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, int]:
    """Number of hash-block objects whose routed experts the scheduler retains
    and the worker stores, and the tokens per object."""
    block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    max_bytes = vllm_config.aux_output_config.max_bytes
    if max_bytes is not None:
        object_nbytes = hash_block_size * get_routed_experts_bytes_per_token(
            vllm_config
        )
        return max(max_bytes // object_nbytes, 1), hash_block_size
    num_blocks = kv_cache_config.num_blocks
    if vllm_config.kv_transfer_config is not None:
        num_blocks *= 2
    return num_blocks * (block_size // hash_block_size), hash_block_size


def create_aux_output_scheduler_connector(
    vllm_config: VllmConfig, kv_cache_manager: KVCacheManager
) -> AuxOutputSchedulerConnector:
    """The scheduler connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    aux_cfg = vllm_config.aux_output_config
    key_prefix = aux_cfg.object_key_prefix
    if key_prefix is not None:
        return ObjectAuxOutputSchedulerConnector(
            kv_cache_manager,
            key_prefix,
            object_block_size=aux_cfg.object_block_size,
            mm_embeds=aux_cfg.enable_return_mm_embeds,
            token_outputs=(
                aux_cfg.enable_return_routed_experts
                or aux_cfg.enable_return_hidden_states
            ),
        )
    num_objects = retained_objects(vllm_config, kv_cache_manager.kv_cache_config)[0]
    return InlineAuxOutputSchedulerConnector(kv_cache_manager, num_objects)


_MAX_MM_WRITTEN = 1 << 16
_SAFE_MM_IDENTIFIER = re.compile(r"[A-Za-z0-9._:-]+")

AuxObject = tuple[str, int, int]
"""`(key, start, end)`: positions `[start, end)` are the first `end - start`
rows of the object `key`, whose first position is `start`. An encoder-output
object (`is_mm_embeds_key`) holds the rows of the item's placeholder
`[start, end)` that take an embedding."""


@dataclass(slots=True)
class PackedBlockHashes:
    """Contiguous, self-contained block hashes for scheduler-worker IPC."""

    data: bytes
    item_size: int

    def __iter__(self) -> Iterator[bytes]:
        for start in range(0, len(self.data), self.item_size):
            yield self.data[start : start + self.item_size]


@dataclass(slots=True)
class AuxOutputConnectorMetadata:
    generation: int
    requests: dict[str, int]
    block_hashes: dict[str, PackedBlockHashes]
    finished_requests: tuple[str, ...]
    retained_block_hashes: PackedBlockHashes | None = None
    released_block_hashes: PackedBlockHashes | None = None
    # Object delivery: requests whose worker keeps the rows they compute from
    # now on, in a new run; the objects to write from them; positions per
    # object; and optional per-run lower bound (`emit_block_start`) below which
    # rows are never written and may be skipped on the worker.
    object_runs: list[str] | None = None
    object_writes: dict[str, list[AuxObject]] | None = None
    object_block_size: int = 0
    object_run_min_starts: dict[str, int] | None = None
    # `(key, identifier)`: write the encoder output `identifier`, which this
    # step consumes, as the object `key`.
    mm_embed_writes: list[tuple[str, str]] | None = None


@dataclass(slots=True)
class AuxRequestOutput:
    token_start: int
    rows: np.ndarray


class AuxOutputSchedulerConnector(ABC):
    """Build worker metadata without owning auxiliary output payloads or stores.
    An instance delivers every request's rows one way, chosen at construction
    by `create_aux_output_scheduler_connector`."""

    def __init__(self, kv_cache_manager: KVCacheManager) -> None:
        # Terminal events are delivered with the next connector metadata.
        self._finished_requests: dict[str, PackedBlockHashes | None] = {}
        self._generation = 0
        coordinator = kv_cache_manager.coordinator
        self._group_id = getattr(coordinator, "full_attention_group_id", None) or 0
        self._manager = coordinator.single_type_managers[self._group_id]
        self._block_size = self._manager.block_size
        self._hash_block_size = kv_cache_manager.block_pool.hash_block_size

    @abstractmethod
    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""

    def flush_metadata(self) -> AuxOutputConnectorMetadata | None:
        """Metadata that hands the worker the writes due when the engine
        pauses, which no step would send before it resumes. Nothing waits
        for them. `None` for inline rows."""
        return None

    @abstractmethod
    def max_cache_hit(self, request: Request) -> int: ...

    @abstractmethod
    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int: ...

    @abstractmethod
    def request_loading(self, request: Request, num_tokens: int) -> None: ...

    def remote_tail(
        self, request: Request, kv_transfer_params: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """The KV transfer params a finished request returns."""
        return kv_transfer_params

    @abstractmethod
    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Return the accepted R3 rows for one scheduled request."""

    @abstractmethod
    def request_finished(self, request: Request) -> None:
        """Queue a request's terminal event."""

    @abstractmethod
    def objects_dropped(self, keys: list[str] | None) -> None:
        """Note the objects the writer dropped."""

    @abstractmethod
    def loads_failed(self, request_ids: set[str]) -> None:
        """Note the requests about to end with an error because KV they hold
        failed to load."""

    def reset(self, *, clear_dropped: bool = True) -> None:
        """Start a new auxiliary output namespace after a prefix-cache reset."""
        self._finished_requests.clear()
        self._generation += 1

    def _take_metadata(
        self,
        scheduled_requests: dict[str, int],
        block_hashes_by_request: dict[str, PackedBlockHashes],
        **fields: Any,
    ) -> AuxOutputConnectorMetadata:
        # Sending transfers ownership of these one-shot events.
        finished_requests = tuple(self._finished_requests)
        block_hashes_by_request.update(
            (request_id, block_hashes)
            for request_id, block_hashes in self._finished_requests.items()
            if block_hashes is not None
        )
        self._finished_requests = {}
        return AuxOutputConnectorMetadata(
            self._generation,
            scheduled_requests,
            block_hashes_by_request,
            finished_requests,
            **fields,
        )

    @staticmethod
    def _emit_start(request: Request) -> int:
        if request.num_output_tokens:
            return request.num_tokens - 1
        assert request.sampling_params is not None
        # A P/D prefiller may cut the prompt short of the requested start.
        return min(
            request.sampling_params.routed_experts_prompt_start,
            request.num_prompt_tokens,
        )


class InlineAuxOutputSchedulerConnector(AuxOutputSchedulerConnector):
    """Return rows inline, retained alongside the GPU prefix cache."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        num_objects: int,
    ) -> None:
        super().__init__(kv_cache_manager)
        # Number of hashes already sent to the worker for each active request.
        self._sent_hash_counts: dict[str, int] = {}
        self._kv_cached: OrderedDict[ExternalBlockHash, Sequence[BlockHash]] = (
            OrderedDict()
        )
        self._loading: dict[str, set[ExternalBlockHash]] = {}
        # KV blocks whose rows are not all here: loaded without rows, or
        # computed from mid-block on. Any other cached GPU block has rows.
        self._rowless: dict[ExternalBlockHash, BlockHash] = {}
        # First token each active request computes here.
        self._computed_from: dict[str, int] = {}
        self._capacity = num_objects // (self._block_size // self._hash_block_size)
        self._retained_hashes: list[bytes] = []
        self._released_hashes: list[bytes] = []

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        scheduled_requests: dict[str, int] = {}
        block_hashes_by_request: dict[str, PackedBlockHashes] = {}
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            self._sent_hash_counts.setdefault(request_id, 0)
            request = requests[request_id]
            self._computed_from.setdefault(request_id, request.num_computed_tokens)
            packed = self._take_new_hashes(
                request, request.num_computed_tokens + num_tokens
            )
            if packed is not None:
                block_hashes_by_request[request_id] = packed
            self._loading.pop(request_id, None)
            scheduled_requests[request_id] = self._emit_start(request)
        # A settled token can complete a hash block after the next async schedule
        # was built. Send a hash-only update if the request was not rescheduled.
        if len(self._sent_hash_counts) != len(scheduled_requests):
            for request_id in self._sent_hash_counts:
                if request_id in scheduled_requests:
                    continue
                request = requests[request_id]
                packed = self._take_new_hashes(request, request.num_computed_tokens)
                if packed is not None:
                    block_hashes_by_request[request_id] = packed
        metadata = self._take_metadata(
            scheduled_requests,
            block_hashes_by_request,
            retained_block_hashes=self._pack_hashes(self._retained_hashes),
            released_block_hashes=self._pack_hashes(self._released_hashes),
        )
        self._retained_hashes, self._released_hashes = [], []
        return metadata

    def max_cache_hit(self, request: Request) -> int:
        num_blocks = 0
        for block, keys in self._kv_blocks(request.block_hashes):
            if block in self._kv_cached:
                self._kv_cached.move_to_end(block)
            elif block in self._rowless or not self._gpu_cached(keys[-1]):
                break
            num_blocks += 1
        # A hit needs rows only from the first returned position on.
        num_hit = max(num_blocks * self._block_size, self._emit_start(request))
        return min(num_hit, request.num_tokens - 1)

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int:
        num_hit = num_local + num_external
        if num_hit <= self._emit_start(request):
            for block, keys in islice(
                self._kv_blocks(request.block_hashes),
                num_local // self._block_size,
                cdiv(num_hit, self._block_size),
            ):
                if block not in self._kv_cached:
                    self._rowless[block] = keys[-1]
        elif num_hit % self._block_size or num_hit > self.max_cache_hit(request):
            if num_external:
                logger.warning_once(
                    "Routed experts: refused a KV connector hit past "
                    "routed_experts_prompt_start, which needs this engine to "
                    "hold the routed experts of every block it loads; the "
                    "request computes those tokens again. Set "
                    "routed_experts_prompt_start to the number of tokens whose "
                    "routed experts the client already holds; if their rows "
                    "were evicted for capacity, a larger --aux-output-config "
                    "max_bytes also keeps these hits."
                )
            return 0
        return num_external

    def request_loading(self, request: Request, num_tokens: int) -> None:
        blocks = islice(
            self._kv_blocks(request.block_hashes), cdiv(num_tokens, self._block_size)
        )
        self._loading[request.request_id] = {block for block, _ in blocks}

    def _release_unheld(self) -> None:
        loading = set().union(*self._loading.values())
        if len(self._rowless) > self._capacity:
            self._rowless = {
                block: block_hash
                for block, block_hash in self._rowless.items()
                if block in loading or self._gpu_cached(block_hash)
            }
        excess = len(self._kv_cached) - self._capacity
        if excess <= 0:
            return
        victims = []
        for block, keys in self._kv_cached.items():
            if block not in loading and not self._gpu_cached(keys[-1]):
                victims.append(block)
                if len(victims) == excess:
                    break
        for block in victims:
            self._released_hashes.extend(self._kv_cached.pop(block))

    def _gpu_cached(self, block_hash: BlockHash) -> list[KVCacheBlock] | None:
        return self._manager.block_pool.get_cached_block(block_hash, [self._group_id])

    def _kv_blocks(
        self, hashes: Sequence[BlockHash]
    ) -> Iterator[tuple[ExternalBlockHash, Sequence[BlockHash]]]:
        step = self._block_size // self._hash_block_size
        for end in range(step, len(hashes) + 1, step):
            yield maybe_convert_block_hash(hashes[end - 1]), hashes[end - step : end]

    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Return the accepted R3 rows for one scheduled request."""
        request_id = request.request_id
        # The block this request started mid-block has no rows here. Its hash
        # exists only once its last token is known; record the block before
        # the scheduler can cache it.
        computed_from = self._computed_from.get(request_id, 0)
        index, offset = divmod(computed_from, self._block_size)
        last = (index + 1) * (self._block_size // self._hash_block_size) - 1
        if offset and self._sent_hash_counts[request_id] <= last < len(
            request.block_hashes
        ):
            block_hash = request.block_hashes[last]
            block = maybe_convert_block_hash(block_hash)
            if block not in self._kv_cached:
                self._rowless[block] = block_hash
        assert output is not None and request_id in output, (
            f"auxiliary output worker output is missing {request_id}"
        )
        request_output = output[request_id]
        token_end = request.num_tokens - 1
        local_end = token_end - request_output.token_start
        if local_end < 0:
            assert not request.is_finished(), (
                "finished auxiliary output output has no accepted token range: "
                f"request={request_id}, token_end={token_end}, "
                f"output_start={request_output.token_start}, "
                "output_end="
                f"{request_output.token_start + len(request_output.rows)}"
            )
            return None
        assert local_end <= len(request_output.rows), (
            "auxiliary output worker output has an invalid token range: "
            f"request={request_id}, token_end={token_end}, "
            f"output_start={request_output.token_start}, "
            f"output_end={request_output.token_start + len(request_output.rows)}"
        )
        return request_output.rows[:local_end]

    def request_finished(self, request: Request) -> None:
        """Queue a request's terminal event and final block hashes."""
        request_id = request.request_id
        self._loading.pop(request_id, None)
        if request_id in self._sent_hash_counts:
            # The next metadata delivers this terminal event to the worker.
            self._finished_requests[request_id] = self._take_new_hashes(
                request, request.num_computed_tokens
            )
            del self._sent_hash_counts[request_id]
        computed_from = self._computed_from.pop(request_id, request.num_tokens)
        num_blocks = request.num_computed_tokens // self._block_size
        blocks = islice(self._kv_blocks(request.block_hashes), num_blocks)
        for index, (block, keys) in enumerate(blocks):
            if index * self._block_size >= computed_from:
                self._rowless.pop(block, None)
            if (
                block not in self._kv_cached
                and block not in self._rowless
                and self._gpu_cached(keys[-1])
            ):
                self._kv_cached[block] = keys
                self._retained_hashes.extend(keys)
        self._release_unheld()

    def objects_dropped(self, keys: list[str] | None) -> None:
        """No objects are written."""

    def loads_failed(self, request_ids: set[str]) -> None:
        """Rows computed over KV that failed to load are not returned: the
        requests end with an error."""

    @staticmethod
    def _pack_hashes(hashes: Sequence[bytes]) -> PackedBlockHashes | None:
        if not hashes:
            return None
        return PackedBlockHashes(b"".join(hashes), len(hashes[0]))

    def _take_new_hashes(
        self, request: Request, num_computed_tokens: int
    ) -> PackedBlockHashes | None:
        block_hashes = request.block_hashes
        num_sent = self._sent_hash_counts[request.request_id]
        assert num_sent <= len(block_hashes), "KV block-hash history shrank"
        num_keyed = min(len(block_hashes), num_computed_tokens // self._hash_block_size)
        if num_keyed <= num_sent:
            return None
        self._sent_hash_counts[request.request_id] = num_keyed
        return self._pack_hashes(block_hashes[num_sent:num_keyed])

    def reset(self, *, clear_dropped: bool = True) -> None:
        super().reset(clear_dropped=clear_dropped)
        # The worker drops temporary state on generation changes; resend hashes.
        self._sent_hash_counts.clear()
        self._computed_from.clear()
        self._released_hashes.extend(chain.from_iterable(self._kv_cached.values()))
        self._kv_cached.clear()
        self._rowless.clear()


@dataclass(slots=True)
class _ObjectRequest:
    request: Request
    # Key directory of its objects, from its client cache salt.
    salt_dir: str
    prompt_start: int
    # Start of its current run, end of the spans its runs wrote, and
    # positions computed when it was last preempted.
    start: int = 0
    written: int = 0
    computed: int = 0
    running: bool = False
    in_worker: bool = False
    tail: AuxObject | None = None
    head: AuxObject | None = None
    # Leading multimodal items whose encoder output was scheduled for writing.
    mm_items: int = 0


class ObjectAuxOutputSchedulerConnector(AuxOutputSchedulerConnector):
    """Deliver every request's rows as shared objects, keyed
    `<key_prefix>/<salt dir>/<block hash>` with the key directory of its client
    cache salt (`aux_salt_dir`), and list them in its final output."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        key_prefix: str,
        *,
        object_block_size: int | None = None,
        mm_embeds: bool = False,
        token_outputs: bool = True,
    ) -> None:
        super().__init__(kv_cache_manager)
        if not kv_cache_manager.enable_caching:
            raise ValueError("AuxOutputConfig.object_key_prefix needs prefix caching.")
        if any(
            group.prefix_replay_tokens
            for group in kv_cache_manager.kv_cache_config.kv_cache_groups
        ):
            raise ValueError(
                "AuxOutputConfig.object_key_prefix does not support prefix "
                "replay: pass --no-swa-bounded-replay."
            )
        # Positions per object: every prefix-cache hit ends on an object
        # boundary. Optional object_block_size decouples object granularity
        # from the KV cache block size (must be a multiple of base_object_size).
        base_object_size = (
            self._hash_block_size
            if kv_cache_manager.coordinator.enable_partial_hash_hits
            else self._block_size
        )
        if object_block_size is not None:
            if (
                object_block_size < base_object_size
                or object_block_size % base_object_size != 0
            ):
                raise ValueError(
                    f"AuxOutputConfig.object_block_size ({object_block_size}) "
                    f"must be a positive multiple of {base_object_size}."
                )
            self._object_size = object_block_size
        else:
            self._object_size = base_object_size
        self._key_prefix = key_prefix
        self._hash_lookahead = kv_cache_manager.block_pool.num_hash_lookahead_tokens
        self._requests: dict[str, _ObjectRequest] = {}
        self._runs: list[str] = []
        self._run_min_starts: dict[str, int] = {}
        self._writes: dict[str, list[AuxObject]] = {}
        self._dropped: set[bytes] = set()
        # Spans intentionally skipped because they lie strictly before a
        # request's `prompt_start` (cf. InlineAuxOutputSchedulerConnector._rowless).
        self._rowless: set[bytes] = set()
        # By request: the remote prefill hit it was given in this schedule
        # (local hit, span boundary below the hit, end of the hit, prefiller's
        # tail key), the ones whose asynchronous load started, and the hash
        # index of the span that hit splits.
        self._remote: dict[str, tuple[int, int, int, str | None]] = {}
        self._loading: dict[str, tuple[int, int, int, str | None]] = {}
        self._seams: dict[str, tuple[Request, int]] = {}
        # Encoder-output objects written by this engine, most recent last.
        self._token_outputs = token_outputs
        self._mm_embeds = mm_embeds
        self._mm_written: OrderedDict[str, None] = OrderedDict()
        self._mm_writes: list[tuple[str, str]] = []

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        for request_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            request = requests[request_id]
            self._start_run(request)
            if self._mm_embeds:
                self._write_mm_embeds(request, num_tokens)
        # A remote hit not taken in its schedule is computed again when the
        # request is admitted later.
        for request_id in self._remote:
            self._seams.pop(request_id, None)
        self._remote.clear()
        return self._take_object_metadata()

    def flush_metadata(self) -> AuxOutputConnectorMetadata | None:
        return self._take_object_metadata()

    def _take_object_metadata(self) -> AuxOutputConnectorMetadata:
        size = self._object_size
        if self._token_outputs:
            for state in self._requests.values():
                # Only settled steps publish; most steps complete no span.
                if (
                    state.running
                    and (settled := self._settled(state.request))
                    >= state.written + size
                ):
                    self._write_blocks(state, settled)
        metadata = self._take_metadata(
            {},
            {},
            object_runs=self._runs or None,
            object_writes=self._writes or None,
            object_block_size=size,
            object_run_min_starts=self._run_min_starts or None,
            mm_embed_writes=self._mm_writes or None,
        )
        self._runs, self._writes, self._run_min_starts, self._mm_writes = (
            [],
            {},
            {},
            [],
        )
        return metadata

    def _write_mm_embeds(self, request: Request, num_tokens: int) -> None:
        """Write the encoder outputs of the multimodal items whose positions
        this step computes and that end after `prompt_start`."""
        if not request.mm_features:
            return
        state = self._requests[request.request_id]
        lo, hi = get_mm_features_in_window(
            request.mm_features,
            request.num_computed_tokens,
            request.num_computed_tokens + num_tokens,
        )
        for feature in request.mm_features[lo:hi]:
            pos = feature.mm_position
            # Skip items strictly before prompt_start (never listed in _mm_listing).
            if pos.offset + pos.length <= state.prompt_start:
                continue
            key = self._mm_key(state, feature.identifier)
            if key in self._mm_written:
                self._mm_written.move_to_end(key)
                continue
            self._mm_written[key] = None
            if len(self._mm_written) > _MAX_MM_WRITTEN:
                self._mm_written.popitem(last=False)
            self._mm_writes.append((key, feature.identifier))
        state.mm_items = max(state.mm_items, hi)

    def _mm_key(self, state: _ObjectRequest, identifier: str) -> str:
        if not _SAFE_MM_IDENTIFIER.fullmatch(identifier):
            identifier = hashlib.sha256(identifier.encode()).hexdigest()
        return f"{self._key_prefix}/{state.salt_dir}/mm-{identifier}"

    def _mm_listing(self, state: _ObjectRequest) -> list[AuxObject]:
        """`(key, offset, offset + length)` of written items ending after
        `prompt_start`."""
        listing: list[AuxObject] = []
        for feature in state.request.mm_features[: state.mm_items]:
            pos = feature.mm_position
            end = pos.offset + pos.length
            if end > state.prompt_start:
                listing.append(
                    (self._mm_key(state, feature.identifier), pos.offset, end)
                )
        return listing

    def _start_run(self, request: Request) -> None:
        """Start a run of a scheduled request, in which the worker keeps the
        rows it computes. A preempted request runs again from its
        prefix-cache hit, a span boundary: the positions after it are
        computed again, and their rows replace the earlier ones, as for inline
        rows. The blocks before it were written at the preemption. A hit of
        the whole prompt computes its last position again; the run starts at
        the end of the hit, so that row is neither written nor listed. A remote
        prefill hit inside a span starts the run where it computes, after the
        prefiller's tail: no object holds that span whole, and it is not hit."""
        state = self._requests.get(request.request_id)
        if state is None:
            salt_dir = aux_salt_dir(client_cache_salt(request.cache_salt))
            state = _ObjectRequest(request, salt_dir, self._emit_start(request))
            self._requests[request.request_id] = state
        if not self._token_outputs or state.running:
            return
        state.running = state.in_worker = True
        num_computed = request.num_computed_tokens
        state.start = round_up(num_computed, self._object_size)
        state.tail = state.head = None
        remote = self._loading.pop(request.request_id, None)
        if remote is None:
            remote = self._remote.pop(request.request_id, None)
        # A whole-prompt load computes the last position of the hit again.
        if remote is not None and min(remote[1], remote[2] - 1) <= num_computed:
            num_local, start, end, key = remote
            if num_computed <= end:
                self._remote_written(request, num_local, start)
                if key is not None and start < num_computed:
                    state.tail = (key, start, num_computed)
                    state.start = num_computed
                    index = (start + self._object_size) // self._hash_block_size - 1
                    self._seams[request.request_id] = (request, index)
        if state.tail is None:
            self._seams.pop(request.request_id, None)
        state.written = state.start
        emit_block_start = state.prompt_start - state.prompt_start % self._object_size
        if emit_block_start > 0:
            self._run_min_starts[request.request_id] = emit_block_start
        self._runs.append(request.request_id)

    def _object_key(self, state: _ObjectRequest, start: int) -> str:
        block_hash = state.request.block_hashes[
            (start + self._object_size) // self._hash_block_size - 1
        ]
        return f"{self._key_prefix}/{state.salt_dir}/{block_hash.hex()}"

    def _write_blocks(self, state: _ObjectRequest, limit: int) -> None:
        """Write the full spans of the current run that end at `limit` or
        before and are hashed, skipping spans strictly before `prompt_start`.
        Skipped spans are recorded in `_rowless` so any future request whose
        `prompt_start` falls inside them recomputes and writes them, while
        requests with the same or later `prompt_start` still hit KV cache."""
        request, size = state.request, self._object_size
        end = min(limit, len(request.block_hashes) * self._hash_block_size)
        first = round_up(state.written, size)
        writes: list[AuxObject] = []
        last_span_end = state.written
        for start in range(first, end - end % size, size):
            span_end = start + size
            last_span_end = span_end
            if span_end <= state.prompt_start:
                block_hash = request.block_hashes[span_end // self._hash_block_size - 1]
                self._rowless.add(block_hash)
                continue
            writes.append((self._object_key(state, start), start, span_end))
        if writes:
            if state.written < first and first > state.prompt_start:
                state.head = (self._tail_key(state), state.written, first)
                self._writes.setdefault(request.request_id, []).append(state.head)
            self._writes.setdefault(request.request_id, []).extend(writes)
            written_hashes = [
                bytes.fromhex(key.rpartition("/")[2]) for key, _, _ in writes
            ]
            if self._dropped:
                self._dropped.difference_update(written_hashes)
            if self._rowless:
                self._rowless.difference_update(written_hashes)
        if last_span_end > state.written:
            state.written = last_span_end

    def _end_run(
        self, state: _ObjectRequest, end: int, limit: int, tail: bool = True
    ) -> list[AuxObject]:
        """End the run of a finished request: write its blocks up to `limit`,
        and list its positions from the block holding its prompt start up to
        `end`. A listing names only objects that are written: the blocks the
        run wrote, one object per span, and one tail object, written from the
        run's rows, for the positions after them. A run that holds no rows,
        or none before `end`, lists its written blocks up to `end` and no
        tail."""
        request = state.request
        end = min(end, request.num_tokens - 1)
        self._write_blocks(state, limit)
        size = self._object_size
        first = state.prompt_start - state.prompt_start % size
        written = min(state.written, end)
        boundary = max(written - written % size, first)
        # The span a remote prefill split is listed from the prefiller's tail
        # and the run's first object; it may not be hashed yet.
        seam, parts = -1, []
        if (
            end > state.prompt_start
            and state.tail is not None
            and first <= state.tail[1] < end
        ):
            seam = state.tail[1]
            parts = [(state.tail[0], seam, min(state.tail[2], end))]
            if state.head is not None and boundary > seam:
                parts.append(state.head)
        listing: list[AuxObject] = []
        for start in range(first, boundary, size):
            if start == seam:
                listing.extend(parts)
            else:
                listing.append((self._object_key(state, start), start, start + size))
        if seam >= boundary:
            listing.extend(parts)
        start = max(boundary, state.start)
        if tail and end > max(start, state.prompt_start):
            key = self._tail_key(state)
            listing.append((key, start, end))
            self._writes.setdefault(request.request_id, []).append((key, start, end))
        return listing

    def _tail_key(self, state: _ObjectRequest) -> str:
        return f"{self._key_prefix}/{state.salt_dir}/tail-{uuid.uuid4().hex}"

    @staticmethod
    def _settled(request: Request) -> int:
        """Positions the current run computed whose step outputs were
        processed. Stale output still in flight belongs to the run a
        preemption ended, not to this one."""
        in_flight = request.num_in_flight_tokens - request.num_stale_output_tokens
        return request.num_computed_tokens - in_flight

    def _gpu_cached(self, block_hash: BlockHash) -> bool:
        return (
            self._manager.block_pool.get_cached_block(block_hash, [self._group_id])
            is not None
        )

    def max_cache_hit(self, request: Request) -> int:
        if not self._token_outputs:
            return request.num_tokens - 1
        self._mark_seams()
        emit_start = self._emit_start(request)
        # `_end_run` lists every full `object_size` span starting from
        # `emit_block_start` onward. A local prefix hit may skip `_rowless`
        # spans strictly before `emit_block_start`, but MUST NEVER end
        # mid-object (e.g. on a smaller KV block boundary inside an uncached
        # `object_size` span), otherwise `_start_run` rounds `state.start` up
        # past that span and `_end_run` lists an object that was never written.
        size = self._object_size
        emit_block_start = emit_start - emit_start % size
        step = size // self._hash_block_size
        check_gpu = size > self._block_size
        hit = 0
        for end in range(step, len(request.block_hashes) + 1, step):
            block_hash = request.block_hashes[end - 1]
            if block_hash in self._dropped:
                break
            if hit >= emit_block_start and block_hash in self._rowless:
                break
            if check_gpu and not self._gpu_cached(block_hash):
                break
            hit += size
        limit = min(hit, request.num_tokens - 1)
        if check_gpu:
            limit -= limit % size
        return limit

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int:
        if not self._token_outputs:
            return num_external
        if self._transfer_params(request).get("do_remote_prefill"):
            return self._remote_hit(request, num_local, num_external)
        num_hit = num_local + num_external
        hashed = len(request.block_hashes) * self._hash_block_size
        usable = num_hit % self._object_size == 0 and num_hit <= min(
            hashed, self._before_dropped(request)
        )
        return num_external if usable else 0

    def _remote_hit(self, request: Request, num_local: int, num_external: int) -> int:
        """Accept a remote prefill whose spans the prefiller wrote whole up to
        `start`, and whose positions after it, within one span, its tail object
        holds. Spans whose hashes cover a position past the hit (hash
        look-ahead) were hashed over other tokens by the prefiller."""
        size, num_hit = self._object_size, num_local + num_external
        tail = self._transfer_params(request).get("aux_tail")
        self._remote.pop(request.request_id, None)
        self._loading.pop(request.request_id, None)
        self._seams.pop(request.request_id, None)
        start = max(num_hit - self._hash_lookahead, 0) // size * size
        key = None
        is_valid_tail = self._is_tail(request, tail)
        if is_valid_tail:
            assert tail is not None
            if tail[1] < start:
                return 0
        if start < num_hit:
            if not is_valid_tail:
                return 0
            assert tail is not None
            if not (
                tail[1] == start and tail[2] >= num_hit and num_hit - start <= size
            ):
                return 0
            key = tail[0]
        if start > len(request.block_hashes) * self._hash_block_size:
            return 0
        if key is not None:
            index = (start + size) // self._hash_block_size - 1
            self._seams[request.request_id] = (request, index)
        self._remote[request.request_id] = (num_local, start, num_hit, key)
        return num_external

    def _remote_written(self, request: Request, num_local: int, start: int) -> None:
        """Resume hits on the spans of a remote prefill a request runs from:
        the prefiller wrote them."""
        if self._dropped:
            step = self._object_size // self._hash_block_size
            self._dropped.difference_update(
                request.block_hashes[end - 1]
                for end in range(
                    (num_local + self._object_size) // self._hash_block_size,
                    start // self._hash_block_size + 1,
                    step,
                )
            )

    def _is_tail(self, request: Request, tail: Any) -> bool:
        """Whether `tail` is a listing entry of a tail object of the request's
        cache salt."""
        if not isinstance(tail, (list, tuple)) or len(tail) != 3:
            return False
        key, tail_start, tail_end = tail
        salt_dir = aux_salt_dir(client_cache_salt(request.cache_salt))
        prefix = f"{self._key_prefix}/{salt_dir}/tail-"
        return (
            isinstance(key, str)
            and key.startswith(prefix)
            and len(name := key[len(prefix) :]) == 32
            and set(name) <= set("0123456789abcdef")
            and type(tail_start) is int
            and type(tail_end) is int
        )

    def remote_tail(
        self, request: Request, kv_transfer_params: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Add the tail object of a prefill for a remote decoder to the KV
        transfer params it returns."""
        listing = request.aux_objects
        if kv_transfer_params is None or not listing:
            return kv_transfer_params
        if not self._transfer_params(request).get("do_remote_decode"):
            return kv_transfer_params
        if not listing[-1][0].rpartition("/")[2].startswith("tail-"):
            return kv_transfer_params
        return {**kv_transfer_params, "aux_tail": list(listing[-1])}

    @staticmethod
    def _transfer_params(request: Request) -> dict[str, Any]:
        params = request.kv_transfer_params
        return params if isinstance(params, dict) else {}

    def request_loading(self, request: Request, num_tokens: int) -> None:
        """Hits are capped by `cap_external_hit` alone. A remote hit whose
        asynchronous load starts is kept for the run after it."""
        remote = self._remote.pop(request.request_id, None)
        if remote is not None and remote[2] == num_tokens:
            self._loading[request.request_id] = remote
        elif remote is not None:
            self._seams.pop(request.request_id, None)

    def take_output(
        self,
        request: Request,
        output: dict[str, AuxRequestOutput] | None,
    ) -> np.ndarray | None:
        """Rows are not returned inline."""
        return None

    def objects_dropped(self, keys: list[str] | None) -> None:
        """Stop hits on the spans whose objects the writer dropped, until a
        request computes and writes them again."""
        for key in keys or ():
            name = key.rpartition("/")[2]
            if name.startswith("mm-"):
                self._mm_written.pop(key, None)
            elif not name.startswith("tail-"):
                self._dropped.add(bytes.fromhex(name))

    def _before_dropped(self, request: Request) -> int:
        """Start of the first object of `request` that was dropped, that has no
        rows from `emit_block_start` onward, or that no object holds whole."""
        self._mark_seams()
        if self._dropped or self._rowless:
            size = self._object_size
            emit_start = self._emit_start(request)
            emit_block_start = emit_start - emit_start % size
            step = size // self._hash_block_size
            for end in range(step, len(request.block_hashes) + 1, step):
                span_start = (end - step) * self._hash_block_size
                block_hash = request.block_hashes[end - 1]
                if block_hash in self._dropped or (
                    span_start >= emit_block_start and block_hash in self._rowless
                ):
                    return span_start
        return request.num_tokens

    def _mark_seams(self) -> None:
        """Stop hits on the spans remote prefills split, once they are hashed:
        no object holds them whole."""
        for request_id, (request, index) in list(self._seams.items()):
            if index < len(request.block_hashes):
                self._dropped.add(request.block_hashes[index])
                del self._seams[request_id]

    def loads_failed(self, request_ids: set[str]) -> None:
        """Requests about to end with an error because KV they hold failed to
        load: what their steps in flight compute is not written."""
        for request_id in request_ids:
            if (state := self._requests.get(request_id)) is not None:
                state.running = False

    def request_finished(self, request: Request) -> None:
        """Write the full blocks a preempted request computed, which the
        prefix cache keeps; it runs again from its prefix-cache hit.
        End the run of a finished one and keep its listing for its final
        output: the positions whose tokens it returned. One that ended with an
        error lists nothing and writes what it computed, which other requests
        may hit, unless KV it held failed to load (`loads_failed`).
        """
        request_id = request.request_id
        self._remote.pop(request_id, None)
        self._loading.pop(request_id, None)
        state = self._requests.get(request_id)
        seam = self._seams.pop(request_id, None) if request.is_finished() else None
        if (
            seam is not None
            and state is not None
            and state.tail is not None
            and seam[1] < len(request.block_hashes)
        ):
            self._dropped.add(request.block_hashes[seam[1]])
        if state is None:
            return
        if not self._token_outputs:
            if not request.is_finished():
                return
            del self._requests[request_id]
            if request.status == RequestStatus.FINISHED_ERROR:
                return
            listing = self._mm_listing(state) if self._mm_embeds else []
            aborted = request.status == RequestStatus.FINISHED_ABORTED
            request.aux_objects = None if aborted and not listing else listing
            return
        num_computed = request.num_computed_tokens
        if not request.is_finished():
            self._write_blocks(state, num_computed)
            state.running = False
            state.computed = num_computed
            return
        del self._requests[request_id]
        if state.in_worker:
            self._finished_requests[request_id] = None
        if request.status == RequestStatus.FINISHED_ERROR:
            if state.running:
                self._write_blocks(state, num_computed)
            return
        tail = True
        if state.running and self._settled(request) >= state.written:
            end, limit = self._settled(request), num_computed
        elif state.running or not state.in_worker:
            # Its run holds no rows to list: a recompute of a failed load
            # took it back below the blocks it wrote, or a prefix-cache reset
            # dropped the run. It lists its written blocks.
            end = limit = state.written
            tail = False
        else:
            # Preempted: its run still holds the rows it computed, and rows
            # computed over a draft it did not keep end before its last token.
            end = state.computed
            limit = min(state.computed, request.num_tokens - 1)
        listing = self._end_run(state, end, limit, tail)
        if self._mm_embeds:
            listing += self._mm_listing(state)
        aborted = request.status == RequestStatus.FINISHED_ABORTED
        request.aux_objects = None if aborted and not listing else listing

    def reset(self, *, clear_dropped: bool = True) -> None:
        """After a prefix-cache reset the worker drops its runs: a preempted
        request starts a new one when it runs again."""
        super().reset(clear_dropped=clear_dropped)
        for state in self._requests.values():
            state.in_worker = False
        if clear_dropped:
            self._dropped.clear()
            self._rowless.clear()
            self._seams.clear()
            self._mm_written.clear()
