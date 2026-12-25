# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 lm_head and DSpark draft projection on amd_kernels.

lm_head: the bf16 head GEMM of `compute_logits` (target and DSpark draft, which
    share the head), at the row counts where it beats vLLM's own dispatch
    (`gemm.prepare_bf16_gemm` on the row-major weight as it is).
main_proj: the draft's MXFP8 input projection of the concatenated target
    hidden states (`gemm.prepare_mxfp8_linear`).
"""

import torch

from vllm import envs
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.amd_kernels_routes import covered
from vllm.models.deepseek_v41.amd.akr_routes import (
    ROUTES,
    linear_call,
    mxfp8_linear,
    prepared,
    refill_handle,
)

LM_HEAD_CHUNK_ROWS = 2048


def lm_head_logits(processor, lm_head, hidden: torch.Tensor) -> torch.Tensor | None:
    """`processor(lm_head, hidden)` on amd_kernels, or None for the stock path.
    Only for a processor that adds nothing to the GEMM on one rank."""
    head = getattr(lm_head, "akr_lm_head", None)
    if (
        head is None
        or envs.VLLM_BATCH_INVARIANT
        or isinstance(processor, BaseLayerWithLoRA)
        or isinstance(lm_head, BaseLayerWithLoRA)
        or lm_head.tp_size != 1
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.head_dtype not in (None, torch.bfloat16)
        or hidden.dim() != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
    ):
        return None
    m = hidden.shape[0]
    if m == 0:
        return None
    # Delegate >2048 slicing to amd_kernels (one output allocation, zero temp copies).
    probe = hidden if m <= LM_HEAD_CHUNK_ROWS else hidden[:LM_HEAD_CHUNK_ROWS]
    rem = m % LM_HEAD_CHUNK_ROWS
    if not covered(head.op, head.blocker(probe)) or (
        m > LM_HEAD_CHUNK_ROWS
        and rem
        and not covered(head.op, head.blocker(hidden[m - rem :]))
    ):
        return None
    return head(hidden)[..., : processor.org_vocab_size]


def main_proj(model, x: torch.Tensor) -> torch.Tensor | None:
    """`model.main_proj(x)` on amd_kernels, or None for the stock linear."""
    gemm = getattr(model, "akr_main_proj", None)
    if (
        gemm is None
        or isinstance(getattr(model, "main_proj", None), BaseLayerWithLoRA)
        or not x.is_contiguous()
    ):
        return None
    return linear_call(gemm, x)


def post_load(model, draft: bool) -> None:
    from amd_kernels.gemm import prepare_bf16_gemm

    if draft:
        if ROUTES.on("main_proj"):
            inner = model.model
            refill_handle(
                inner,
                "akr_main_proj",
                prepared("main_proj", mxfp8_linear(inner.main_proj)),
            )
            if inner.akr_main_proj is None:
                ROUTES.fail("main_proj", "main_proj is not an MXFP8 linear")
        return
    head = getattr(model, "lm_head", None)
    if not ROUTES.on("lm_head") or head is None:
        return
    w = getattr(head, "base_layer", head).weight
    is_reload = getattr(model, "_akr_post_load_done", False)
    if w.dtype == torch.bfloat16 and w.is_cuda and head.tp_size == 1:
        # Clone before in-place shuffle so lm_head.weight stays row-major.
        refill_handle(
            head,
            "akr_lm_head",
            prepared(
                "lm_head",
                prepare_bf16_gemm(
                    w.data.clone(), shuffle=True, warm_up=not is_reload
                ),
            ),
        )
    if getattr(head, "akr_lm_head", None) is None:
        ROUTES.fail("lm_head", "lm_head is not one rank's bf16 weight")
