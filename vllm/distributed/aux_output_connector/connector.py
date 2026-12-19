# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side control plane for execution auxiliary outputs."""

from __future__ import annotations

import copy
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

import numpy as np

import vllm.envs as envs
from vllm.distributed.aux_output_connector.object_store import (
    aux_salt_dir,
    client_cache_salt,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    get_routed_experts_bytes_per_token,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_capacity,
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from queue import Queue

    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import ExternalBlockHash
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash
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
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    *,
    bytes_per_token: int | None = None,
) -> tuple[int, int]:
    """Number of hash-block objects whose routed experts the scheduler retains
    and the worker stores, and the tokens per object."""
    block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    max_bytes = vllm_config.aux_output_config.max_bytes
    if max_bytes is not None:
        bpt = (
            bytes_per_token
            if bytes_per_token is not None
            else get_routed_experts_bytes_per_token(vllm_config)
        )
        object_nbytes = hash_block_size * bpt
        return max(max_bytes // object_nbytes, 1), hash_block_size
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    if len(groups) > 1:
        # Hybrid multi-group models share `num_blocks` across groups whose LCM
        # `block_size` can greatly exceed the actual token capacity.
        gpu_tokens, _ = get_kv_cache_capacity(vllm_config, kv_cache_config)
        if vllm_config.kv_transfer_config is not None:
            gpu_tokens *= 2
    else:
        num_blocks = kv_cache_config.num_blocks
        if vllm_config.kv_transfer_config is not None:
            num_blocks *= 2
        gpu_tokens = num_blocks * block_size
    num_tokens = gpu_tokens + _cpu_tier_tokens(vllm_config, kv_cache_config, block_size)
    return max(num_tokens // hash_block_size, 1), hash_block_size


def _cpu_tier_tokens(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    block_size: int,
    transfer: Any | None = None,
) -> int:
    """Tokens held by a local CPU KV offload tier, or 0 for remote/disk tiers."""
    if transfer is None:
        transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return 0
    connector = getattr(transfer, "kv_connector", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}

    if connector == "MultiConnector":
        from vllm.config.kv_transfer import KVTransferConfig

        engine_id = getattr(transfer, "engine_id", None)
        total = 0
        for child in extra.get("connectors", ()):
            total += _cpu_tier_tokens(
                vllm_config,
                kv_cache_config,
                block_size,
                KVTransferConfig(engine_id=engine_id, **child),
            )
        return total

    if connector == "OffloadingConnector":
        if not extra.get("cpu_bytes_to_use"):
            return 0
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            build_offloading_config,
        )
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
        from vllm.v1.kv_offload.factory import OffloadingSpecFactory

        spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
        if not issubclass(spec_cls, CPUOffloadingSpec):
            return 0
        cfg_view = vllm_config
        if transfer is not vllm_config.kv_transfer_config:
            cfg_view = copy.copy(vllm_config)
            cfg_view.kv_transfer_config = transfer
        spec = spec_cls(build_offloading_config(cfg_view, kv_cache_config))
        return (
            spec.num_chunks
            * spec.blocks_per_chunk
            * max(spec.tokens_per_block, default=0)
        )

    if connector == "SimpleCPUOffloadConnector":
        if (
            not vllm_config.cache_config.enable_prefix_caching
            or extra.get("kv_offload_backend", "cpu") != "cpu"
        ):
            return 0
        num_cpu_blocks = extra.get("num_cpu_blocks")
        if num_cpu_blocks is None:
            from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
                DEFAULT_CPU_CAPACITY_BYTES,
            )
            from vllm.v1.simple_kv_offload.sizing import num_offload_blocks

            per_rank = (
                int(extra["cpu_bytes_to_use_per_rank"])
                if "cpu_bytes_to_use_per_rank" in extra
                else int(extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
                // vllm_config.parallel_config.world_size
            )
            if per_rank <= 0:
                return 0
            num_cpu_blocks = num_offload_blocks(kv_cache_config, per_rank)
        elif type(num_cpu_blocks) is not int or num_cpu_blocks <= 0:
            return 0
        return num_cpu_blocks * block_size

    return 0


def create_aux_output_scheduler_connector(
    vllm_config: VllmConfig, kv_cache_manager: KVCacheManager
) -> AuxOutputSchedulerConnector:
    """The scheduler connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    key_prefix = vllm_config.aux_output_config.object_key_prefix
    if key_prefix is not None:
        return ObjectAuxOutputSchedulerConnector(
            kv_cache_manager,
            key_prefix,
            capture_from_prompt_start=(
                vllm_config.aux_output_config.capture_from_prompt_start
            ),
            has_external_kv=vllm_config.kv_transfer_config is not None,
        )
    num_objects = retained_objects(vllm_config, kv_cache_manager.kv_cache_config)[0]
    return InlineAuxOutputSchedulerConnector(kv_cache_manager, num_objects)


AuxObject = tuple[str, int, int]
"""`(key, start, end)`: positions `[start, end)` are the first `end - start`
rows of the object `key`, whose first position is `start`."""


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
    # object.
    object_runs: list[str] | None = None
    object_writes: dict[str, list[AuxObject]] | None = None
    object_block_size: int = 0
    object_run_starts: dict[str, int] | None = None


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
        self._kv_cache_manager = kv_cache_manager
        groups = kv_cache_manager.kv_cache_config.kv_cache_groups
        full_attn_group = next(
            (
                idx
                for idx, group in enumerate(groups)
                if issubclass(group.manager_cls, FullAttentionManager)
                and getattr(group, "prefix_cacheable", True)
            ),
            None,
        )
        if full_attn_group is not None:
            self._group_id = full_attn_group
            self._has_downward_closed_group = True
        else:
            self._group_id = next(
                (
                    idx
                    for idx, group in enumerate(groups)
                    if getattr(group, "prefix_cacheable", True)
                ),
                0,
            )
            self._has_downward_closed_group = False
        self._block_size = kv_cache_manager.group_block_sizes[self._group_id]
        self._hash_block_size = kv_cache_manager.hash_block_size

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

    def request_admitted(self, request: Request) -> None:  # noqa: B027
        """Note that `request` was admitted into the running batch and its KV
        blocks were placed in the prefix cache."""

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
        """Note the requests about to end with an error or restart because KV
        they hold failed to load."""

    def is_waiting_for_teardown(self, request: Request) -> bool:
        """Whether the worker must finish tearing down an earlier run of
        `request` before it can be scheduled again."""
        return False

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
        step = self._block_size // self._hash_block_size
        self._capacity = max(1, num_objects // step) if num_objects > 0 else 0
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
        excess = len(self._kv_cached) - self._capacity
        if len(self._rowless) <= self._capacity and excess <= 0:
            return
        loading = set().union(*self._loading.values()) if self._loading else set()
        if len(self._rowless) > self._capacity:
            self._rowless = {
                block: block_hash
                for block, block_hash in self._rowless.items()
                if block in loading or self._gpu_cached(block_hash)
            }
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

    def _gpu_cached(self, block_hash: BlockHash) -> bool:
        return self._kv_cache_manager.has_cached_block(block_hash, self._group_id)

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
        if offset and last < len(request.block_hashes):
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
            block_start = index * self._block_size
            if block_start >= computed_from:
                self._rowless.pop(block, None)
            elif (
                computed_from < block_start + self._block_size
                and block not in self._kv_cached
                and self._gpu_cached(keys[-1])
            ):
                # Partial-hash hit started mid-block: this request never
                # computed its leading sub-blocks, so do not promote it.
                self._rowless[block] = keys[-1]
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
        requests end with an error or restart."""

    def is_waiting_for_teardown(self, request: Request) -> bool:
        return (
            request.request_id in self._finished_requests
            or request.num_stale_output_tokens > 0
        )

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
    # Deferred `_unwritten` range for `num_hash_lookahead_tokens > 0` where
    # trailing prompt block hashes appear only after decoding begins.
    unwritten_marked: int = 0
    unwritten_end: int = 0
    running: bool = False
    in_worker: bool = False


class ObjectAuxOutputSchedulerConnector(AuxOutputSchedulerConnector):
    """Deliver every request's rows as shared objects, keyed
    `<key_prefix>/<salt dir>/<block hash>` with the key directory of its client
    cache salt (`aux_salt_dir`), and list them in its final output."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        key_prefix: str,
        *,
        capture_from_prompt_start: bool = False,
        has_external_kv: bool = False,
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
        # boundary.
        self._object_size = (
            self._hash_block_size
            if kv_cache_manager.enable_partial_hash_hits
            else self._block_size
        )
        self._key_prefix = key_prefix
        self._capture_from_prompt_start = capture_from_prompt_start
        self._has_external_kv = has_external_kv
        self._requests: dict[str, _ObjectRequest] = {}
        self._runs: list[str] = []
        self._run_starts: dict[str, int] = {}
        self._writes: dict[str, list[AuxObject]] = {}
        self._dropped: set[bytes] = set()
        self._unwritten: set[bytes] = set()
        # For hybrid models with `enable_partial_hash_hits` (`object_size <
        # block_size`), maps each unwritten sub-block hash to its enclosing
        # full-block hash (if hashed) so pruning never drops a sub-block while
        # its enclosing full block is still cached.
        self._unwritten_enclosing: dict[bytes, bytes | None] = {}
        self._unwritten_prune_limit: int = 0

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests: dict[str, Request],
    ) -> AuxOutputConnectorMetadata:
        """Build one step's incremental worker metadata."""
        for request_id in scheduler_output.num_scheduled_tokens:
            self._start_run(requests[request_id])
        return self._take_object_metadata()

    def flush_metadata(self) -> AuxOutputConnectorMetadata | None:
        return self._take_object_metadata()

    def _take_object_metadata(self) -> AuxOutputConnectorMetadata:
        size = self._object_size
        for state in self._requests.values():
            if state.unwritten_marked < state.unwritten_end:
                state.unwritten_marked = self._mark_unwritten(
                    state.request, state.unwritten_marked, state.unwritten_end
                )
            # Only settled steps publish; most steps complete no span.
            if (
                state.running
                and (settled := self._settled(state.request)) >= state.written + size
            ):
                self._write_blocks(state, settled)
        metadata = self._take_metadata(
            {},
            {},
            object_runs=self._runs or None,
            object_writes=self._writes or None,
            object_block_size=size,
            object_run_starts=self._run_starts or None,
        )
        self._runs, self._run_starts, self._writes = [], {}, {}
        return metadata

    def _prompt_start(self, request: Request) -> int:
        if (state := self._requests.get(request.request_id)) is not None:
            return state.prompt_start
        assert request.sampling_params is not None
        return min(
            request.sampling_params.routed_experts_prompt_start,
            request.num_prompt_tokens,
        )

    def request_admitted(self, request: Request) -> None:
        """Mark prompt spans skipped by `capture_from_prompt_start` immediately
        upon admission so a sibling admitted in the same scheduling step cannot
        hit those KV blocks without objects."""
        if not self._capture_from_prompt_start:
            return
        base_start = round_up(request.num_computed_tokens, self._object_size)
        prompt_start = self._prompt_start(request)
        first = prompt_start - prompt_start % self._object_size
        if first > base_start:
            self._mark_unwritten(request, base_start, first)

    def _start_run(self, request: Request) -> None:
        """Start a run of a scheduled request, in which the worker keeps the
        rows it computes. A preempted request runs again from its
        prefix-cache hit, a span boundary: the positions after it are
        computed again, and their rows replace the earlier ones, as for inline
        rows. The blocks before it were written at the preemption. A hit of
        the whole prompt computes its last position again; the run starts at
        the end of the hit, so that row is neither written nor listed."""
        state = self._requests.get(request.request_id)
        if state is None:
            salt_dir = aux_salt_dir(client_cache_salt(request.cache_salt))
            state = _ObjectRequest(request, salt_dir, self._prompt_start(request))
            self._requests[request.request_id] = state
        if state.running:
            return
        state.running = state.in_worker = True
        base_start = round_up(request.num_computed_tokens, self._object_size)
        if self._capture_from_prompt_start:
            first = state.prompt_start - state.prompt_start % self._object_size
            capture_start = max(base_start, first)
            if capture_start > base_start:
                state.unwritten_marked = self._mark_unwritten(
                    request, base_start, capture_start
                )
                state.unwritten_end = capture_start
            state.start = state.written = capture_start
            if capture_start > request.num_computed_tokens:
                self._run_starts[request.request_id] = capture_start
        else:
            state.start = state.written = base_start
        self._runs.append(request.request_id)

    def _mark_unwritten(self, request: Request, start: int, end: int) -> int:
        """Record spans skipped before `prompt_start` so a later request that
        needs them recomputes instead of hitting KV cache without objects.
        Returns the end position actually marked (may be `< end` when
        `num_hash_lookahead_tokens > 0` delays trailing prompt hashes)."""
        size = self._object_size
        block_hashes = request.block_hashes
        limit = min(end, len(block_hashes) * self._hash_block_size)
        stop = limit - limit % size
        if stop <= start:
            return start
        track_enclosing = size < self._block_size
        full_bs = self._block_size
        hash_bs = self._hash_block_size
        for pos in range(start, stop, size):
            idx = (pos + size) // hash_bs - 1
            h = block_hashes[idx]
            self._unwritten.add(h)
            if track_enclosing:
                enc_end = (pos // full_bs + 1) * full_bs
                enc_idx = enc_end // hash_bs - 1
                self._unwritten_enclosing[h] = (
                    block_hashes[enc_idx] if enc_idx < len(block_hashes) else None
                )
        self._maybe_prune_unwritten(request)
        return stop

    def _maybe_prune_unwritten(self, current_request: Request) -> None:
        """Keep `_unwritten` bounded in long-running servers without an external
        KV connector by dropping hashes evicted from GPU prefix cache."""
        if self._has_external_kv or not self._has_downward_closed_group:
            return
        kv_cfg = getattr(self._kv_cache_manager, "kv_cache_config", None)
        num_blocks = getattr(kv_cfg, "num_blocks", 0)
        base_limit = max(2 * int(num_blocks), 8192)
        limit = max(base_limit, self._unwritten_prune_limit)
        if len(self._unwritten) <= limit:
            return
        has_cached = getattr(self._kv_cache_manager, "has_cached_block", None)
        if not callable(has_cached):
            return
        active_hashes: set[bytes] = set(current_request.block_hashes)
        for state in self._requests.values():
            active_hashes.update(state.request.block_hashes)
        group_id = self._group_id
        if self._object_size == self._block_size:
            self._unwritten = {
                h
                for h in self._unwritten
                if h in active_hashes or has_cached(h, group_id)
            }
        else:
            enclosing = self._unwritten_enclosing
            kept: set[bytes] = set()
            for h in self._unwritten:
                if h in active_hashes or has_cached(h, group_id):
                    kept.add(h)
                    continue
                enc = enclosing.get(h)
                if enc is not None and (
                    enc in active_hashes or has_cached(enc, group_id)
                ):
                    kept.add(h)
                else:
                    enclosing.pop(h, None)
            self._unwritten = kept
        self._unwritten_prune_limit = max(base_limit, 2 * len(self._unwritten))

    def _object_key(self, state: _ObjectRequest, start: int) -> str:
        block_hash = state.request.block_hashes[
            (start + self._object_size) // self._hash_block_size - 1
        ]
        return f"{self._key_prefix}/{state.salt_dir}/{block_hash.hex()}"

    def _write_blocks(self, state: _ObjectRequest, limit: int) -> None:
        """Write the full spans of the current run that end at `limit` or
        before and are hashed, whatever any KV cache group keeps: every span
        another request can hit was computed by a run that writes it."""
        request, size = state.request, self._object_size
        end = min(limit, len(request.block_hashes) * self._hash_block_size)
        stop = end - end % size
        if state.written >= stop:
            return
        prefix = f"{self._key_prefix}/{state.salt_dir}/"
        block_hashes = request.block_hashes
        hash_bs = self._hash_block_size
        dropped = self._dropped
        unwritten = self._unwritten
        writes: list[AuxObject] = []
        for start in range(state.written, stop, size):
            block_hash = block_hashes[(start + size) // hash_bs - 1]
            writes.append((f"{prefix}{block_hash.hex()}", start, start + size))
            if dropped:
                dropped.discard(block_hash)
            if unwritten:
                unwritten.discard(block_hash)
                if self._unwritten_enclosing:
                    self._unwritten_enclosing.pop(block_hash, None)
        self._writes.setdefault(request.request_id, []).extend(writes)
        state.written = writes[-1][2]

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
        listing = [
            (self._object_key(state, start), start, start + size)
            for start in range(first, boundary, size)
        ]
        if tail and end > max(boundary, state.prompt_start) and boundary >= state.start:
            key = f"{self._key_prefix}/{state.salt_dir}/tail-{uuid.uuid4().hex}"
            listing.append((key, boundary, end))
            self._writes.setdefault(request.request_id, []).append((key, boundary, end))
        return listing

    @staticmethod
    def _settled(request: Request) -> int:
        """Positions the current run computed whose step outputs were
        processed. Stale output still in flight belongs to the run a
        preemption ended, not to this one."""
        in_flight = request.num_in_flight_tokens - request.num_stale_output_tokens
        return request.num_computed_tokens - in_flight

    def max_cache_hit(self, request: Request) -> int:
        return min(self._before_unavailable(request), request.num_tokens - 1)

    def cap_external_hit(
        self, request: Request, num_local: int, num_external: int
    ) -> int:
        num_hit = num_local + num_external
        hashed = len(request.block_hashes) * self._hash_block_size
        usable = num_hit % self._object_size == 0 and num_hit <= min(
            hashed, self._before_unavailable(request)
        )
        return num_external if usable else 0

    def request_loading(self, request: Request, num_tokens: int) -> None:
        """Hits are capped by `cap_external_hit` alone."""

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
            if not (name := key.rpartition("/")[2]).startswith("tail-"):
                self._dropped.add(bytes.fromhex(name))

    def _before_unavailable(self, request: Request) -> int:
        """Start of the first object of `request` that cannot be reused from
        the store: either dropped by the writer, or skipped by an earlier
        `capture_from_prompt_start` run when needed by `request`."""
        dropped = self._dropped
        unwritten = self._unwritten
        if not dropped and not unwritten:
            return request.num_tokens
        step = self._object_size // self._hash_block_size
        if self._capture_from_prompt_start:
            prompt_start = self._prompt_start(request)
            emit_first = prompt_start - prompt_start % self._object_size
            first_end = emit_first // self._hash_block_size + step
        else:
            first_end = step
        block_hashes = request.block_hashes
        for end in range(first_end, len(block_hashes) + 1, step):
            block_hash = block_hashes[end - 1]
            if block_hash in dropped or block_hash in unwritten:
                return (end - step) * self._hash_block_size
        return request.num_tokens

    def loads_failed(self, request_ids: set[str]) -> None:
        """Requests about to end with an error or restart because KV they hold
        failed to load: what their steps in flight compute is not written."""
        for request_id in request_ids:
            if (state := self._requests.get(request_id)) is not None:
                state.running = False
                state.computed = state.written
                self._writes.pop(request_id, None)

    def request_finished(self, request: Request) -> None:
        """Write the full blocks a preempted request computed, which the
        prefix cache keeps; it runs again from its prefix-cache hit.
        End the run of a finished one and keep its listing for its final
        output: the positions whose tokens it returned. One that ended with an
        error lists nothing and writes what it computed, which other requests
        may hit, unless KV it held failed to load (`loads_failed`).
        """
        request_id = request.request_id
        state = self._requests.get(request_id)
        if state is None:
            return
        if state.unwritten_marked < state.unwritten_end:
            state.unwritten_marked = self._mark_unwritten(
                request, state.unwritten_marked, state.unwritten_end
            )
        if (
            self._object_size < self._block_size
            and state.unwritten_end > 0
            and self._unwritten_enclosing
        ):
            # Refresh enclosing full-block hashes that became available while
            # this request decoded past `unwritten_end`.
            size = self._object_size
            full_bs = self._block_size
            hash_bs = self._hash_block_size
            block_hashes = request.block_hashes
            tail_start = (
                (state.unwritten_end - 1) // full_bs * full_bs
                if state.unwritten_end > 0
                else 0
            )
            enc_idx = (tail_start + full_bs) // hash_bs - 1
            if enc_idx < len(block_hashes):
                enc_hash = block_hashes[enc_idx]
                for pos in range(tail_start, state.unwritten_end, size):
                    idx = (pos + size) // hash_bs - 1
                    if idx < len(block_hashes):
                        h = block_hashes[idx]
                        if h in self._unwritten_enclosing and (
                            self._unwritten_enclosing[h] is None
                        ):
                            self._unwritten_enclosing[h] = enc_hash
        num_computed = request.num_computed_tokens
        if not request.is_finished():
            if state.running:
                self._write_blocks(state, num_computed)
                state.running = False
                state.computed = num_computed
            else:
                state.computed = state.written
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
            self._unwritten.clear()
        self._unwritten_enclosing.clear()
        self._unwritten_prune_limit = 0
