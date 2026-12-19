# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry-driven capture of auxiliary output fields stored in shared objects.

Each entry in `FIELD_BINDERS` is a callable binder (plain `FieldBinder` or
`FieldSpec`) that returns a `FieldSnapshot` yielding `{array_name: tensor}`
GPU rows `[num_rows, ...]` and optional object metadata. Setting
`tp_collective=True` on a `FieldSpec` runs its snapshot in lockstep on every
TP rank of the output PP stage (e.g. vocab-parallel `topk_logprobs`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig

HIDDEN_STATES = "hidden_states"
TOPK_LOGPROBS = "topk_logprobs"
TOPK_TOKEN_IDS = "topk_token_ids"


@dataclass(frozen=True, slots=True)
class FieldCaptureContext:
    """Per-step model outputs passed to every registered `FieldSnapshot`."""

    hidden_states: torch.Tensor | None = None
    row_indices: slice | torch.Tensor | None = None
    hidden_states_detached: bool = False


FieldSnapshot = Callable[
    [int, FieldCaptureContext], tuple[dict[str, torch.Tensor], dict[str, str]]
]
FieldBinder = Callable[[torch.nn.Module, "VllmConfig"], FieldSnapshot]


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Callable binder with rank-participation metadata."""

    bind: FieldBinder
    tp_collective: bool = False

    def __call__(
        self, model: torch.nn.Module, vllm_config: VllmConfig
    ) -> FieldSnapshot:
        return self.bind(model, vllm_config)


def _select_rows(
    field: str,
    tensor: torch.Tensor,
    num_rows: int,
    row_indices: slice | torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Select active rows of `tensor` before GPU cloning or LM-head compute.

    Returns `(selected, already_cloned)`.
    """
    if num_rows < 0 or num_rows > tensor.shape[0]:
        raise ValueError(
            f"aux field {field!r} requested {num_rows} rows, "
            f"but tensor only has {tensor.shape[0]} rows."
        )
    prefix = tensor[:num_rows]
    if row_indices is None:
        return prefix, False
    if isinstance(row_indices, slice):
        return prefix[row_indices], False
    idx = (
        row_indices
        if row_indices.device == prefix.device
        else row_indices.to(device=prefix.device)
    )
    return prefix.index_select(0, idx), True


def snapshot_field_tensor(
    field: str,
    tensor: torch.Tensor,
    num_rows: int,
    *,
    row_indices: slice | torch.Tensor | None = None,
    already_detached: bool = False,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Copy the active rows of `tensor` into a contiguous GPU snapshot.

    NumPy has no native bfloat16 dtype, so bfloat16 rows travel as contiguous
    int16 bit patterns paired with `f"{field}_dtype"` metadata for generic
    restoration by `read_aux_tensors(_batch)`.
    """
    rows, already_cloned = _select_rows(field, tensor, num_rows, row_indices)
    dtype_name = str(rows.dtype).removeprefix("torch.")
    if (already_cloned or already_detached) and rows.is_contiguous():
        snapshot = rows
    else:
        snapshot = rows.clone(memory_format=torch.contiguous_format)
    if snapshot.dtype == torch.bfloat16:
        snapshot = snapshot.view(torch.int16)
    return snapshot, {f"{field}_dtype": dtype_name}


def _snapshot_hidden_states(
    num_rows: int,
    ctx: FieldCaptureContext,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if ctx.hidden_states is None:
        raise ValueError("enable_return_hidden_states requires LM-head hidden_states.")
    tensor, meta = snapshot_field_tensor(
        HIDDEN_STATES,
        ctx.hidden_states,
        num_rows,
        row_indices=ctx.row_indices,
        already_detached=ctx.hidden_states_detached
        and (ctx.row_indices is None or isinstance(ctx.row_indices, slice)),
    )
    return {HIDDEN_STATES: tensor}, meta


def _resolve_topk_head(model: torch.nn.Module, k: int) -> tuple[Any, Any]:
    """Locate and validate `(logits_processor, lm_head)` for vocab-parallel top-k."""
    target: Any = model
    if getattr(target, "logits_processor", None) is None:
        get_lm = getattr(target, "get_language_model", None)
        if callable(get_lm):
            try:
                target = get_lm()
            except NotImplementedError:
                target = getattr(target, "language_model", target)
        else:
            target = getattr(target, "language_model", target)
    if getattr(target, "opaque_head", None) is not None:
        raise ValueError(
            "return_topk_logprobs does not support models with an opaque LM head."
        )
    logits_processor = getattr(target, "logits_processor", None)
    lm_head = getattr(target, "lm_head", None)
    if (
        logits_processor is None
        or lm_head is None
        or not hasattr(logits_processor, "get_top_k_tokens")
    ):
        raise ValueError(
            "return_topk_logprobs requires a model exposing "
            "`logits_processor.get_top_k_tokens` and `lm_head`."
        )
    if getattr(logits_processor, "logits_as_input", False):
        raise ValueError(
            "return_topk_logprobs does not support logits_as_input models."
        )
    scale = getattr(logits_processor, "scale", 1.0)
    if isinstance(scale, bool) or (
        isinstance(scale, (int, float)) and (not math.isfinite(scale) or scale <= 0)
    ):
        raise ValueError(
            "return_topk_logprobs requires positive finite logits_processor.scale, "
            f"got {scale}."
        )
    for limit, label in (
        (getattr(logits_processor, "org_vocab_size", None), "vocab_size"),
        (
            getattr(lm_head, "num_embeddings_per_partition", None),
            "per-TP-rank vocab shard size",
        ),
    ):
        if isinstance(limit, int) and k > limit:
            raise ValueError(f"return_topk_logprobs ({k}) exceeds {label} ({limit}).")
    return logits_processor, lm_head


def _compute_topk_logprobs(
    logits_processor: Any,
    lm_head: Any,
    rows: torch.Tensor,
    k: int,
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Compute chunked vocab-parallel top-k token IDs (int32) and logprobs (float32)."""
    num_rows = rows.shape[0]
    if num_rows == 0:
        return {
            TOPK_TOKEN_IDS: torch.empty((0, k), dtype=torch.int32, device=rows.device),
            TOPK_LOGPROBS: torch.empty((0, k), dtype=torch.float32, device=rows.device),
        }
    embedding_bias = getattr(lm_head, "bias", None)
    token_ids: list[torch.Tensor] = []
    logprobs: list[torch.Tensor] = []
    for start in range(0, num_rows, chunk_size):
        ids, values = logits_processor.get_top_k_tokens(
            lm_head,
            rows[start : start + chunk_size],
            k,
            embedding_bias=embedding_bias,
            return_log_probs=True,
        )
        token_ids.append(ids.to(torch.int32))
        logprobs.append(values)
    all_ids = token_ids[0] if len(token_ids) == 1 else torch.cat(token_ids, dim=0)
    all_lps = logprobs[0] if len(logprobs) == 1 else torch.cat(logprobs, dim=0)
    return {
        TOPK_TOKEN_IDS: all_ids.contiguous(),
        TOPK_LOGPROBS: all_lps.contiguous(),
    }


def _bind_topk_logprobs(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> FieldSnapshot:
    from vllm.v1.worker.gpu.sample.prompt_logprob import (
        CHUNK_SIZE as PROMPT_LOGPROBS_CHUNK_SIZE,
    )
    from vllm.v1.worker.gpu.sample.prompt_logprob import TOPK_MAX_ELEMENTS

    k = vllm_config.aux_output_config.return_topk_logprobs
    assert k is not None and k > 0
    logits_processor, lm_head = _resolve_topk_head(model, k)
    tp_size = max(1, int(getattr(lm_head, "tp_size", 1)))
    chunk_size = max(
        1, min(PROMPT_LOGPROBS_CHUNK_SIZE * tp_size, TOPK_MAX_ELEMENTS // (k * tp_size))
    )

    def _snapshot(
        num_rows: int, ctx: FieldCaptureContext
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        if ctx.hidden_states is None:
            raise ValueError("return_topk_logprobs requires LM-head hidden_states.")
        rows, _ = _select_rows(
            TOPK_LOGPROBS, ctx.hidden_states, num_rows, ctx.row_indices
        )
        return (
            _compute_topk_logprobs(logits_processor, lm_head, rows, k, chunk_size),
            {},
        )

    return _snapshot


FIELD_BINDERS: dict[str, FieldBinder] = {
    HIDDEN_STATES: lambda _model, _vllm_config: _snapshot_hidden_states,
    TOPK_LOGPROBS: FieldSpec(_bind_topk_logprobs, tp_collective=True),
}


class AuxFieldCapturer:
    """Capture auxiliary fields enabled by `AuxOutputConfig.aux_fields`."""

    def __init__(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
        *,
        is_output_rank: bool = True,
    ) -> None:
        self._snapshots: dict[str, FieldSnapshot] = {}
        for name in sorted(vllm_config.aux_output_config.aux_fields):
            binder = FIELD_BINDERS[name]
            if is_output_rank or getattr(binder, "tp_collective", False):
                self._snapshots[name] = binder(model, vllm_config)

    @property
    def has_fields(self) -> bool:
        return bool(self._snapshots)

    def snapshot(
        self,
        num_rows: int,
        ctx: FieldCaptureContext | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Capture stable GPU snapshots and metadata for all bound fields."""
        capture_ctx = ctx if ctx is not None else FieldCaptureContext()
        effective_rows = num_rows
        if (
            len(self._snapshots) > 1
            and self._snapshots.keys() <= {HIDDEN_STATES, TOPK_LOGPROBS}
            and capture_ctx.hidden_states is not None
            and isinstance(capture_ctx.row_indices, torch.Tensor)
        ):
            selected_hs, _ = _select_rows(
                HIDDEN_STATES,
                capture_ctx.hidden_states,
                num_rows,
                capture_ctx.row_indices,
            )
            capture_ctx = FieldCaptureContext(
                hidden_states=selected_hs,
                row_indices=None,
                hidden_states_detached=True,
            )
            effective_rows = selected_hs.shape[0]
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        for take in self._snapshots.values():
            field_tensors, meta = take(effective_rows, capture_ctx)
            tensors.update(field_tensors)
            if meta:
                metadata.update(meta)
        return tensors, metadata
