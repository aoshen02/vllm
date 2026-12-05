# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture of the auxiliary outputs that objects store besides the routed
experts, as `AuxOutputConfig` enables them.

A field is one entry of `FIELD_BINDERS`: a function that hooks the model and
returns how to take a step's rows, `[num_tokens, ...]` on the GPU. The worker
stores every enabled field in the objects beside the routed experts and needs
no change for a new one."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.indexer_topk_capturer import (
    bind_indexer_topk_capturer,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ROUTED_EXPERTS = "routed_experts"

# Takes the first `num_tokens` rows of the current step.
RowSnapshot = Callable[[int], torch.Tensor]


def _bind_indexer_topk(model: torch.nn.Module, vllm_config: VllmConfig) -> RowSnapshot:
    # The first TP rank stores the rows: every rank must score every token.
    parallel = vllm_config.parallel_config
    if (
        parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
    ):
        raise ValueError(
            "enable_return_indexer_topk does not support context parallelism."
        )
    if (
        parallel.tensor_parallel_size > 1
        and vllm_config.attention_config.sparse_mla_shard_q
    ):
        raise ValueError(
            "enable_return_indexer_topk with tensor parallelism needs "
            "sparse_mla_shard_q=False in --attention-config: ShardQ scores "
            "each token on one rank only."
        )
    max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    return bind_indexer_topk_capturer(model, max_num_tokens).snapshot


FIELD_BINDERS: dict[str, Callable[[torch.nn.Module, VllmConfig], RowSnapshot]] = {
    "indexer_topk": _bind_indexer_topk,
}


class AuxFieldCapturer:
    """Capture the fields that `AuxOutputConfig.aux_fields` enables."""

    def __init__(self, model: torch.nn.Module, vllm_config: VllmConfig) -> None:
        self._snapshots = {
            name: FIELD_BINDERS[name](model, vllm_config)
            for name in sorted(vllm_config.aux_output_config.aux_fields)
        }

    def snapshot(self, num_rows: int) -> dict[str, torch.Tensor]:
        """Stable copies of the current step's first `num_rows` rows of every
        enabled field."""
        return {field: take(num_rows) for field, take in self._snapshots.items()}
