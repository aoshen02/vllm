# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for execution auxiliary outputs."""

from typing import Any, Self

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors


@config
class AuxOutputConfig:
    """Configuration for auxiliary-output delivery."""

    enable_return_routed_experts: bool = False
    """Capture and return routed-experts auxiliary outputs."""

    enable_return_hidden_states: bool = False
    """Store the final hidden states, the input of the LM head, in shared
    objects under `object_key_prefix`."""

    enable_return_mm_embeds: bool = False
    """Write the multimodal encoder output of each multimodal item consumed as
    a shared object under `object_key_prefix` and list it in `aux_objects`."""

    max_bytes: int | None = Field(default=None, gt=0)
    """Initial capacity, or `None` to derive it from the KV cache capacity.
    Grows when every object is referenced."""

    object_key_prefix: str | None = None
    """Deliver every request's auxiliary outputs as shared objects under this
    key prefix, listed in `aux_objects`, instead of inline; a new one per
    engine start."""

    object_store: str = "mooncake"
    """Store of those objects: `"mooncake"`, or the qualified name of an
    `AuxObjectStore` class."""

    object_store_extra_config: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments of the object store's `create`, e.g.
    `MooncakeAuxObjectStore.create`."""

    object_block_size: int | None = Field(default=None, gt=0)
    """Tokens per shared object (must be a multiple of the KV cache block
    size), or `None` to match the KV cache block size. Larger values reduce
    object-store metadata and RPC overhead on long sequences."""

    @model_validator(mode="after")
    def _check_object_key_prefix(self) -> Self:
        prefix = self.object_key_prefix
        if prefix is not None and not (prefix and "/" not in prefix):
            raise ValueError("object_key_prefix must be non-empty and without '/'.")
        if self.enable_return_hidden_states and prefix is None:
            raise ValueError("enable_return_hidden_states requires object_key_prefix.")
        if self.enable_return_mm_embeds and prefix is None:
            raise ValueError("enable_return_mm_embeds requires object_key_prefix.")
        return self

    @property
    def enabled(self) -> bool:
        """Whether any execution auxiliary output is enabled."""
        return (
            self.enable_return_routed_experts
            or self.enable_return_hidden_states
            or self.enable_return_mm_embeds
        )

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.
        """
        ignored_factors = {
            "enable_return_hidden_states",
            "enable_return_mm_embeds",
            "max_bytes",
            "object_block_size",
            "object_key_prefix",
            "object_store",
            "object_store_extra_config",
        }
        return get_compile_factors(self, ignored_factors)
