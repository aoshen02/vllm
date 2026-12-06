# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture of the top-k positions that sparse-attention indexers select."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

from vllm.forward_context import get_forward_context
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset


class IndexerTopkSource:
    """Holds a layer's indexer top-k rows in `topk_indices_buffer`, one row per
    token of the step. The layer calls `capture_indexer_topk()` once its
    indexer has written them; that does nothing unless
    `enable_return_indexer_topk` bound a capturer. The sparse MLA impls are
    sources and call it in `record_logical_topk_ready()`."""

    topk_indices_buffer: torch.Tensor | None
    _indexer_topk_capture: Callable[[], None] | None = None

    def capture_indexer_topk(self) -> None:
        if self._indexer_topk_capture is not None:
            self._indexer_topk_capture()


class IndexerTopkCapturer:
    """Copy each indexer layer's top-k rows of a step into one GPU buffer of
    shape `[num_tokens, num_indexer_layers, width]`, `width` the widest
    layer's buffer; a narrower layer's tail stays -1. Every op is a copy into
    a persistent buffer, so it also replays in CUDA graphs.

    Each capture also stamps its layer with the step. A layer whose attention
    path did not capture in a step (a platform or fused decode path without
    the call) would store an earlier step's rows; its stamp fails the step's
    check, read back without blocking a later step."""

    def __init__(
        self, widths: dict[int, int], max_num_batched_tokens: int, device: torch.device
    ) -> None:
        """`widths` maps each layer id to its buffer's width; slots follow
        layer order."""
        self.layer_ids = sorted(widths)
        self.device_buffer = torch.full(
            (max_num_batched_tokens, len(widths), max(widths.values())),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._step = torch.zeros((), dtype=torch.int64, device=device)
        self._stamps = torch.full((len(widths),), -1, dtype=torch.int64, device=device)
        on_gpu = device.type == "cuda"
        self._missed = torch.zeros(len(widths), dtype=torch.bool, pin_memory=on_gpu)
        self._missed_ready = torch.cuda.Event() if on_gpu else None

    def capture(self, source: IndexerTopkSource, slot: int) -> None:
        # Rows of the running forward pass (its micro-batch under DBO),
        # padding included: a fixed count while a CUDA graph is captured.
        is_padding = get_forward_context().is_padding
        assert is_padding is not None
        n = is_padding.shape[0]
        rows = source.topk_indices_buffer
        assert rows is not None
        offset = dbo_current_ubatch_token_offset()
        self.device_buffer[offset : offset + n, slot, : rows.shape[1]] = rows[:n]
        self._stamps[slot] = self._step

    def snapshot(self, num_tokens: int) -> torch.Tensor:
        """A stable copy of the current step's rows. Raises once a step's
        check finds a layer that did not capture."""
        ready = self._missed_ready
        if ready is not None and ready.query() and self._missed.any():
            self._raise()
        rows = self.device_buffer[:num_tokens].clone()
        self._missed.copy_(self._stamps != self._step, non_blocking=True)
        self._step += 1
        if ready is None:
            if self._missed.any():
                self._raise()
        else:
            ready.record()
        return rows

    def _raise(self) -> None:
        layers = [self.layer_ids[i] for i in self._missed.nonzero().flatten()]
        raise RuntimeError(
            f"enable_return_indexer_topk: indexer layers {layers} run an "
            "attention path that does not capture their top-k."
        )


def bind_indexer_topk_capturer(
    model: torch.nn.Module, max_num_batched_tokens: int
) -> IndexerTopkCapturer:
    """Attach a capturer to every source of `model`: a module that is one, or
    the impl of an attention layer, by the layer id of its module path."""
    from vllm.model_executor.models.utils import extract_layer_index

    sources: dict[int, IndexerTopkSource] = {}
    for name, module in model.named_modules():
        source = module if isinstance(module, IndexerTopkSource) else None
        if isinstance(getattr(module, "impl", None), IndexerTopkSource):
            source = module.impl
        if source is not None and source.topk_indices_buffer is not None:
            sources[extract_layer_index(name)] = source
    if not sources:
        raise ValueError(
            "enable_return_indexer_topk: the model has no sparse-attention "
            "indexer layer that stores its top-k."
        )
    buffers = {i: source.topk_indices_buffer for i, source in sources.items()}
    capturer = IndexerTopkCapturer(
        {i: buffer.shape[1] for i, buffer in buffers.items()},  # type: ignore[union-attr]
        max_num_batched_tokens,
        next(iter(buffers.values())).device,  # type: ignore[union-attr]
    )
    for slot, layer_id in enumerate(capturer.layer_ids):
        source = sources[layer_id]
        source._indexer_topk_capture = partial(capturer.capture, source, slot)
    return capturer
