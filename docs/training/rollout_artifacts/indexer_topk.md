# Indexer Top-K Return (Sparse-Attention Replay)

In sparse-attention models (DeepSeek-V3.2, GLM-5, DeepSeek-V4, DeepSeek-V4.1), a lightweight indexer selects the top-k positions each query attends to. The selection is discrete: a trainer that runs the indexer again can pick different positions from the rollout, and its attention then differs from the one that sampled the tokens. `enable_return_indexer_topk` stores the positions each indexer layer selected, so the training forward pass can reuse them.

```bash
vllm serve deepseek-ai/DeepSeek-V3.2 --aux-output-config '{
  "enable_return_routed_experts": true,
  "enable_return_indexer_topk": true,
  "object_key_prefix": "run-0042",
  "object_store_extra_config": {"config_path": "mooncake.json"}}'
```

The rows are delivered only through the shared object store, beside the routed experts: the engine refuses to start without `object_key_prefix` and `enable_return_routed_experts`. Requests, listings, turns, release and limits are those of [Aux Outputs for RL](aux_outputs.md#usage).

## Rows

Each object holds an array `indexer_topk` beside `routed_experts`, one row per position: int32 `[positions, layers, width]`. Read it with `object_store.read_aux_rows(store, keys, "indexer_topk")`. The layer axis lists the stored layers in layer order; `width` is the widest of their top-k.

| Model | Stored layers | Values |
| --- | --- | --- |
| DeepSeek-V3.2, GLM-5 | every sparse-attention layer; a layer that reuses a preceding layer's top-k (`index_topk_freq`, `indexer_types`) holds the reused positions | token positions of the request, `0 <= x <= p` for position `p` |
| DeepSeek-V4 | the layers with an indexer (compress ratio 4) | positions of the compressed KV entries, `0 <= x < (p + 1) // 4` |
| DeepSeek-V4.1 | the layers with an indexer (`index_source_layer_ids`); the layers that reuse their top-k are not stored | positions of the compressed KV entries, `0 <= x < (p + 1) // r` for the layer's compress ratio `r` |
| other models | the sparse-attention layers that capture (see [Adding a model](#adding-a-model)) | what the model's indexer hands to attention, in its units |

Entries are in the order the indexer returns them; unused entries, and the columns past a layer's own top-k, are -1. A position with fewer candidates than the top-k holds all of them.

On DeepSeek-V3.2 and GLM-5 a prefill-only step that runs outside a full CUDA graph, and whose sequences all fit in the top-k, normally skips the indexer and attends to every position. With `enable_return_indexer_topk` the indexer runs for those steps too, so their rows hold the positions it selected.

## Requirements

- The indexer must score every token on the first tensor-parallel rank, which writes the objects. With tensor parallelism set `"sparse_mla_shard_q": false` in `--attention-config`: ShardQ scores each prefill token on one rank only. Context parallelism (DCP, PCP) is refused.
- Pipeline parallelism is refused, as for all objects.
- A model without a layer that stores its top-k is refused at startup. A step in which a stored layer's attention path did not capture (a platform or fused decode path without the capture) fails the engine within a few steps, before wrong rows reach more objects.

## Adding a model

A layer stores its top-k by being an `IndexerTopkSource` (`vllm/model_executor/layers/indexer_topk_capturer.py`) and calling `capture_indexer_topk()` once its indexer has written the step's rows to `topk_indices_buffer`; the call does nothing unless the flag is on. The shared sparse MLA attention already does both in `record_logical_topk_ready()`, so a model that calls it after its indexer needs nothing more.
