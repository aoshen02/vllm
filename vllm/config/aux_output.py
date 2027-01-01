# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for execution auxiliary outputs."""

from typing import Any, Literal, Self

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors


@config
class AuxOutputConfig:
    """Configuration for auxiliary-output delivery."""

    enable_return_routed_experts: bool = False
    """Capture and return routed-experts auxiliary outputs."""

    compact_layers: bool = False
    """Give the layer axis only the layer visits that route tokens (the MoE
    layers), in layer-visit order, instead of every decoder layer visit."""

    enable_return_hidden_states: bool = False
    """Store hidden states in shared objects under `object_key_prefix`.
    When `hidden_state_layer_ids` is `None`, stores the final post-norm LM-head
    input as 2D `[rows, hidden_size]`."""

    hidden_state_layer_ids: list[int] | None = Field(default=None, min_length=1)
    """Layer indices exported in `hidden_states` as `[rows, layers, hidden_size]`.
    Nonnegative IDs use the model's EAGLE layer-boundary convention in ascending
    order; `-1` denotes the final post-norm LM-head hidden state (placed last).
    Nonnegative IDs require a model implementing `SupportsEagle3` and `PP == 1`.
    """

    return_topk_logprobs: int | None = Field(default=None, gt=0)
    """Store the top-`k` next-token IDs (`topk_token_ids`, int32 `[k]`) and
    log-probabilities (`topk_logprobs`, float32 `[k]`, log-softmax of the raw
    logits) in shared objects under `object_key_prefix`."""

    enable_plugin_aux_outputs: bool = False
    """Capture custom per-token tensors from models implementing
    `SupportsAuxOutputs`."""

    capture_mode: Literal["all", "decode_only"] = "all"
    """Token phases to capture: `"all"` (prefill + decode) or `"decode_only"`."""

    stream_inline: bool = False
    """Emit plugin auxiliary outputs incrementally per step on `RequestOutput`."""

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

    @model_validator(mode="after")
    def _check_object_key_prefix(self) -> Self:
        layers = self.hidden_state_layer_ids
        if layers is not None:
            nonneg = [i for i in layers if i >= 0]
            neg = [i for i in layers if i < 0]
            if (
                any(i != -1 for i in neg)
                or len(neg) > 1
                or (neg and layers[-1] != -1)
                or nonneg != sorted(set(nonneg))
            ):
                raise ValueError(
                    "hidden_state_layer_ids must have unique ascending nonnegative "
                    "indices with optional trailing -1 for the final hidden state."
                )
        if self.stream_inline and not self.enable_plugin_aux_outputs:
            raise ValueError("stream_inline requires enable_plugin_aux_outputs=True.")
        if self.stream_inline and self.enable_return_routed_experts:
            raise ValueError(
                "stream_inline=True is incompatible with "
                "enable_return_routed_experts=True."
            )
        if self.capture_mode == "decode_only" and not self.stream_inline:
            raise ValueError(
                "capture_mode='decode_only' requires stream_inline=True "
                "(use per-request aux_output_start/aux_output_end with "
                "object_key_prefix)."
            )
        prefix = self.object_key_prefix
        if prefix is not None and not (prefix and "/" not in prefix):
            raise ValueError("object_key_prefix must be non-empty and without '/'.")
        if self.stream_inline and prefix is not None:
            raise ValueError(
                "stream_inline=True is incompatible with object_key_prefix."
            )
        object_required = (
            self.aux_fields - {"plugin_outputs"}
            if self.stream_inline
            else self.aux_fields
        )
        if object_required and prefix is None:
            raise ValueError(
                f"Aux output fields {sorted(object_required)} "
                "require object_key_prefix."
            )
        return self

    @property
    def intermediate_hidden_state_layers(self) -> tuple[int, ...]:
        """Nonnegative EAGLE tap layer IDs requested in `hidden_state_layer_ids`."""
        if self.hidden_state_layer_ids is None:
            return ()
        return tuple(i for i in self.hidden_state_layer_ids if i >= 0)

    @property
    def aux_fields(self) -> frozenset[str]:
        """Registry-managed auxiliary output fields enabled in shared objects."""
        fields: list[str] = []
        if self.enable_return_hidden_states or self.hidden_state_layer_ids is not None:
            fields.append("hidden_states")
        if self.return_topk_logprobs is not None:
            fields.append("topk_logprobs")
        if self.enable_plugin_aux_outputs:
            fields.append("plugin_outputs")
        return frozenset(fields)

    @property
    def enabled(self) -> bool:
        """Whether any execution auxiliary output is enabled."""
        return self.enable_return_routed_experts or bool(self.aux_fields)

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.
        """
        ignored_factors = {
            "enable_return_hidden_states",
            "return_topk_logprobs",
            "capture_mode",
            "stream_inline",
            "max_bytes",
            "object_key_prefix",
            "object_store",
            "object_store_extra_config",
        }
        return get_compile_factors(self, ignored_factors)
