# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture of the top-k positions that sparse-attention indexers select."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from functools import partial

import torch

from vllm.forward_context import get_forward_context
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset


class IndexerTopkSource:
    """Holds a layer's indexer top-k rows in `topk_indices_buffer`, one row per
    token of the step. The layer calls `capture_indexer_topk()` once its
    indexer has written them; that does nothing unless
    `enable_return_indexer_topk` bound a capturer.

    The sparse MLA impls are sources, so every model whose attention calls
    `record_logical_topk_ready()` after its indexer needs no code of its own.
    A source without `layer_id` takes it from its attention layer's
    `layer_name`; one without `topk_tokens` stores its buffer's full width."""

    topk_indices_buffer: torch.Tensor | None
    _indexer_topk_capture: Callable[[], None] | None = None

    def capture_indexer_topk(self) -> None:
        if self._indexer_topk_capture is not None:
            self._indexer_topk_capture()


def _step_num_tokens() -> int:
    """Rows of the running forward pass (its micro-batch under DBO), padding
    included: a fixed count while a CUDA graph is captured."""
    is_padding = get_forward_context().is_padding
    assert is_padding is not None, "the forward context has no token count"
    return is_padding.shape[0]


class IndexerTopkCapturer:
    """Copy each indexer layer's top-k rows of a step into one GPU buffer of
    shape `[num_tokens, num_indexer_layers, width]`, `width` the widest
    layer's top-k; a narrower layer's tail stays -1. Every op is a copy into
    a persistent buffer, so it also replays in CUDA graphs.

    Each capture also stamps its layer with the step number. A layer whose
    attention path did not capture in a step (a platform or fused decode
    path without the call) would store the previous step's rows, so its
    stamp fails the step's check, read back without blocking."""

    def __init__(
        self,
        widths: dict[int, int],
        max_num_batched_tokens: int,
        device: torch.device,
    ) -> None:
        self.layer_ids = sorted(widths)
        self._slots = {layer_id: slot for slot, layer_id in enumerate(self.layer_ids)}
        self._widths = widths
        self.device_buffer = torch.full(
            (max_num_batched_tokens, len(self.layer_ids), max(widths.values())),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._step = torch.zeros((), dtype=torch.int64, device=device)
        self._stamps = torch.full(
            (len(self.layer_ids),), -1, dtype=torch.int64, device=device
        )
        # Per snapshot: whether each layer missed its capture, on the host
        # once the event completes.
        self._checks: deque[tuple[torch.cuda.Event | None, torch.Tensor]] = deque()

    def capture(self, source: IndexerTopkSource, layer_id: int) -> None:
        n = _step_num_tokens()
        offset = dbo_current_ubatch_token_offset()
        width = self._widths[layer_id]
        assert source.topk_indices_buffer is not None
        slot = self._slots[layer_id]
        self.device_buffer[offset : offset + n, slot, :width] = (
            source.topk_indices_buffer[:n, :width]
        )
        self._stamps[slot] = self._step

    def snapshot(self, num_tokens: int) -> torch.Tensor:
        """A stable copy of the current step's rows. Raises once the check of
        an earlier step finds a layer that did not capture."""
        self._raise_on_missed_captures()
        rows = self.device_buffer[:num_tokens].clone()
        missed = self._stamps != self._step
        if missed.is_cuda:
            host = torch.empty(missed.shape, dtype=torch.bool, pin_memory=True)
            host.copy_(missed, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            self._checks.append((event, host))
        else:
            self._checks.append((None, missed))
        self._step += 1
        self._raise_on_missed_captures()
        return rows

    def _raise_on_missed_captures(self) -> None:
        while self._checks and (
            self._checks[0][0] is None or self._checks[0][0].query()
        ):
            missed = self._checks.popleft()[1]
            if missed.any():
                layers = [self.layer_ids[i] for i in missed.nonzero().flatten()]
                raise RuntimeError(
                    f"enable_return_indexer_topk: indexer layers {layers} run "
                    "an attention path that does not capture their top-k."
                )


def _find_sources(model: torch.nn.Module) -> dict[int, tuple[IndexerTopkSource, int]]:
    """Map layer id to (source, top-k width) for every source in `model`: a
    module that is a source, or the impl of an attention layer. The width is
    the source's `topk_tokens`, else its buffer's."""
    from vllm.model_executor.models.utils import extract_layer_index

    sources: dict[int, tuple[IndexerTopkSource, int]] = {}
    for module in model.modules():
        if isinstance(module, IndexerTopkSource):
            source = module
        elif isinstance(getattr(module, "impl", None), IndexerTopkSource):
            source = module.impl
        else:
            continue
        buffer = source.topk_indices_buffer
        if buffer is None:
            continue
        layer_id = getattr(source, "layer_id", None)
        if layer_id is None:
            layer_id = extract_layer_index(module.layer_name)
        width = getattr(source, "topk_tokens", None) or buffer.shape[1]
        if layer_id in sources and sources[layer_id][0] is not source:
            raise ValueError(f"two top-k sources for layer {layer_id}")
        sources[layer_id] = (source, width)
    return sources


def bind_indexer_topk_capturer(
    model: torch.nn.Module, max_num_batched_tokens: int
) -> IndexerTopkCapturer:
    """Attach a capturer to the indexer layers of `model`."""
    sources = _find_sources(model)
    if not sources:
        raise ValueError(
            "enable_return_indexer_topk: the model has no sparse-attention "
            "indexer layer that stores its top-k."
        )
    buffer = next(iter(sources.values()))[0].topk_indices_buffer
    assert buffer is not None
    capturer = IndexerTopkCapturer(
        {layer_id: width for layer_id, (_, width) in sources.items()},
        max_num_batched_tokens,
        buffer.device,
    )
    for layer_id, (source, _) in sources.items():
        source._indexer_topk_capture = partial(capturer.capture, source, layer_id)
    return capturer
