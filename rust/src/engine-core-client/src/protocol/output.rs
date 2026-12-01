// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use enum_as_inner::EnumAsInner;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_default::DefaultFromSerde;
use serde_repr::{Deserialize_repr, Serialize_repr};
use serde_tuple::{Deserialize_tuple, Serialize_tuple};
use serde_with::serde_as;

use super::serde_utils::AllowTrailingFields;
use super::utility::UtilityOutput;
use crate::error::{Error, Result, bail_ext_value_decode, ext_value_decode};
use crate::protocol::logprobs::{MaybeWireLogprobs, WireLogprobs};
use crate::protocol::sampling_mask::{MaybeWireSamplingMask, WireSamplingMask};
use crate::protocol::stats::{PrefillStats, SchedulerStats};
use crate::protocol::tensor::WireNdArray;
use crate::protocol::{OpaqueValue, decode_msgpack, encode_msgpack};

/// The stop reason associated with a finished output.
///
/// Python models this as the union-typed `stop_reason: int | str | None`
/// field on `EngineCoreOutput`; the Rust client narrows it into a tagged enum.
///
/// Original Python field:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L155>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopReason {
    TokenId(u32),
    Text(String),
}

/// Reason a request finished: stop, length, abort, error, or repetition.
///
/// This mirrors the Python enum and uses integer encoding for compact wire
/// representation.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L41-L63>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize_repr, Deserialize_repr)]
#[repr(u8)]
pub enum EngineCoreFinishReason {
    /// A stop string was emitted.
    Stop = 0,
    /// `max_tokens` or `max_model_len` was reached.
    Length = 1,
    /// The request was aborted by the client.
    Abort = 2,
    /// A retryable request-level internal error occurred.
    Error = 3,
    /// A repetitive token pattern was detected.
    Repetition = 4,
}

/// Event types emitted by engine-core for one request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L113-L118>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize_repr, Deserialize_repr)]
#[repr(u8)]
pub enum EngineCoreEventType {
    Queued = 1,
    Scheduled = 2,
    Preempted = 3,
}

/// A timestamped engine-core event associated with one request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L121-L130>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineCoreEvent {
    pub r#type: EngineCoreEventType,
    pub timestamp: f64,
}

/// Engine-core output for a single request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/d3af8c18317c0dc008d42e4367fbb9045cfb7bf6/vllm/v1/engine/__init__.py#L154-L184>
///
/// Fields that are set on few outputs (first or final output, or opt-in
/// features) are boxed: outputs are moved by value through the dispatcher and
/// the request stream once per engine step, so their inline size matters.
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
pub struct EngineCoreOutput {
    pub request_id: String,
    pub new_token_ids: Vec<u32>,
    /// Decoded sample logprobs for the newly generated positions in this
    /// output.
    #[serde(default)]
    pub new_logprobs: Option<MaybeWireLogprobs>,
    /// Decoded prompt logprobs for the scored prompt positions emitted in this
    /// output.
    #[serde(default)]
    pub new_prompt_logprobs_tensors: Option<MaybeWireLogprobs>,
    #[serde(default)]
    pub pooling_output: Option<Box<OpaqueValue>>,
    #[serde(default)]
    pub finish_reason: Option<EngineCoreFinishReason>,
    #[serde(default)]
    pub stop_reason: Option<StopReason>,
    #[serde(default)]
    pub events: Option<Vec<EngineCoreEvent>>,
    #[serde(default)]
    pub kv_transfer_params: Option<Box<serde_json::Value>>,
    #[serde(default)]
    pub ec_transfer_params: Option<Box<serde_json::Value>>,
    #[serde(default)]
    pub trace_headers: Option<Box<OpaqueValue>>,
    /// Breakdown of the scheduled prefill computation, set on the first output
    /// of a newly scheduled prefill and elided for subsequent decode outputs.
    #[serde(default)]
    pub prefill_stats: Option<Box<PrefillStats>>,
    /// Routed-expert rows `[num_rows, num_layers, top_k]` captured for this
    /// output, when `enable_return_routed_experts` is on.
    #[serde(default)]
    pub routed_experts: Option<Box<WireNdArray>>,
    /// Number of NaNs seen in logits. Values above zero indicate corruption.
    #[serde(default)]
    pub num_nans_in_logits: u32,
    /// Multi-modal hashes the engine could not find in its receiver cache,
    /// because the frontend sent `data: None` for an item the engine had
    /// already evicted. Non-empty makes the output retryable: a frontend that
    /// keeps a metadata-only shadow of the engine cache drops these entries and
    /// resends the request with the item data attached.
    ///
    /// TODO: always `None` here, since this client has no multi-modal processor
    /// cache and always sends item data inline. Act on it once the Rust
    /// frontend grows one.
    #[serde(default)]
    pub mm_cache_miss_hashes: Option<Vec<String>>,
    #[serde(default)]
    pub new_sampling_mask: Option<MaybeWireSamplingMask>,
    /// Per-request speculative-decoding acceptance metrics, set on the final
    /// output when `--per-request-spec-decode-metrics` is enabled.
    #[serde(default)]
    pub spec_decode_metrics: Option<Box<RequestSpecDecodeMetrics>>,
    /// Log probabilities of `SamplingParams.prompt_logprob_token_ids`, set on
    /// the first output of a request that asked for them.
    #[serde(default)]
    pub prompt_token_id_logprobs: Option<Box<WireNdArray>>,
    /// Request-level error sent with [`EngineCoreFinishReason::Error`], e.g.
    /// when a paused engine rejects a request.
    #[serde(default)]
    pub error: Option<Box<RequestError>>,
    /// Whether the sampler watermarks this request, after EngineCore applied
    /// `watermark_config.enforce`. Set on the first output, and only when the
    /// engine has a `watermark_config`.
    #[serde(default)]
    pub watermarking: Option<bool>,
}

/// A request-level error that does not mark the engine as unhealthy.
///
/// Python models this as a plain `@dataclass`, so it is serialized by msgspec
/// as a map (named fields).
///
/// Original Python definition: `RequestError` in `vllm/outputs.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
}

impl RequestError {
    /// `code` of an error caused by the request itself, e.g. a structured-output
    /// constraint the engine's backend cannot compile. Python raises
    /// `VLLMValidationError` for it.
    pub const VALIDATION_ERROR: &str = "validation_error";

    /// Whether the request itself is invalid, so frontends report a client
    /// error.
    pub fn is_validation_error(&self) -> bool {
        self.code == Self::VALIDATION_ERROR
    }
}

/// Raw per-sequence speculative-decoding accumulator.
///
/// Python models this as a plain `@dataclass`, so it is serialized by msgspec
/// as a map (named fields). Derived values such as acceptance rates are
/// computed by the frontend, not carried on the wire.
///
/// Original Python definition: `RequestSpecDecodeMetrics` in
/// `vllm/v1/metrics/stats.py`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSpecDecodeMetrics {
    /// Configured `num_speculative_tokens`.
    #[serde(default)]
    pub num_spec_tokens: u64,
    /// Verify-step counts indexed by accepted draft-token count.
    #[serde(default)]
    pub histogram: Vec<u64>,
    /// Total proposed draft tokens.
    #[serde(default)]
    pub num_draft_tokens: u64,
    /// Accepted draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_accepted: Vec<u64>,
    /// Proposed draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_drafted: Vec<u64>,
    /// Total draft tokens the target model ran a forward pass on.
    #[serde(default)]
    pub num_verified_tokens: u64,
    /// Verified draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_verified: Vec<u64>,
}

impl EngineCoreOutput {
    /// Returns whether this output is terminal for the request.
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }

    /// Move the large arrays of wire-format fields into the ordered
    /// auxiliary-frame list, the inverse of [`Self::resolve_in_place`].
    fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        if let Some(value) = &mut self.new_logprobs {
            value.extract_aux_frames(aux_frames, threshold);
        }
        if let Some(value) = &mut self.new_prompt_logprobs_tensors {
            value.extract_aux_frames(aux_frames, threshold);
        }
        if let Some(value) = &mut self.new_sampling_mask {
            value.extract_aux_frames(aux_frames, threshold);
        }
        if let Some(value) = &mut self.prompt_token_id_logprobs {
            value.extract_aux_frame(aux_frames, threshold);
        }
        if let Some(value) = &mut self.routed_experts {
            value.extract_aux_frame(aux_frames, threshold);
        }
    }

    /// Resolve all wire-format fields in-place by looking up aux frames and
    /// decoding raw-view payloads as needed.
    fn resolve_in_place(&mut self, frames: &[Bytes]) -> Result<()> {
        self.new_logprobs = (self.new_logprobs.take())
            .map(|value| value.resolve(frames, "new_logprobs"))
            .transpose()?;
        self.new_prompt_logprobs_tensors = (self.new_prompt_logprobs_tensors.take())
            .map(|value| value.resolve(frames, "new_prompt_logprobs_tensors"))
            .transpose()?;
        self.new_sampling_mask = (self.new_sampling_mask.take())
            .map(|value| value.resolve(frames, "new_sampling_mask"))
            .transpose()?;
        if let Some(value) = self.prompt_token_id_logprobs.as_mut() {
            value
                .resolve_aux_frame(frames)
                .map_err(|message| ext_value_decode!("prompt_token_id_logprobs: {message}"))?;
        }
        if let Some(value) = self.routed_experts.as_mut() {
            value
                .resolve_aux_frame(frames)
                .map_err(|message| ext_value_decode!("routed_experts: {message}"))?;
        }
        Ok(())
    }
}

/// Raw Python/msgpack engine-core output envelope.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L186-L214>
#[serde_as]
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
struct WireEngineCoreOutputs {
    #[serde(default)]
    engine_index: u32,
    /// Outputs grouped for this client in the current engine tick.
    // Match msgspec's append-only schema evolution, including Omni extensions.
    #[serde_as(deserialize_as = "Vec<AllowTrailingFields>")]
    #[serde(default)]
    outputs: Vec<EngineCoreOutput>,
    #[serde(default)]
    scheduler_stats: Option<Box<SchedulerStats>>,
    #[serde(default)]
    timestamp: f64,
    #[serde(default)]
    utility_output: Option<UtilityOutput>,
    #[serde(default)]
    finished_requests: Option<BTreeSet<String>>,
    /// In DP mode, signals that the current wave finished and engines are
    /// paused.
    #[serde(default)]
    wave_complete: Option<u32>,
    /// In DP mode, signals that a request arrived for an old wave and the next
    /// wave needs to start in other engines.
    #[serde(default)]
    start_wave: Option<u32>,
    /// Label of the weights used for this step, as set by the
    /// `set_weight_version` utility; `"default"` until set.
    #[serde(default)]
    weight_version: Option<String>,
    /// Per-output array fields batched for transport.
    /// [`Self::unpack_fields`] gives each output its rows back.
    #[serde(default)]
    packed_fields: Option<Vec<PackedOutputField>>,
}

/// One per-output array field of every output in a message, batched.
///
/// Python packs it in `EngineCoreOutputs.pack_for_transport`.
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
struct PackedOutputField {
    /// The `EngineCoreOutput` field.
    name: String,
    /// Per component, the outputs' arrays concatenated in output order. Numpy
    /// fields fill `arrays` and torch fields `tensors`; the other is empty.
    /// Both use the same wire tuple.
    arrays: Vec<Option<WireNdArray>>,
    tensors: Vec<Option<WireNdArray>>,
    /// Per component, the row count of each output; -1 where it has none. An
    /// output whose first component is -1 does not have the field.
    rows: Vec<Vec<i64>>,
}

impl PackedOutputField {
    /// Each output's arrays of the field: per output, one per component.
    fn split(self, num_outputs: usize, frames: &[Bytes]) -> Result<Vec<Vec<Option<WireNdArray>>>> {
        let Self {
            name,
            arrays,
            tensors,
            rows,
        } = self;
        let name = &name;
        let arrays = match (arrays.is_empty(), tensors.is_empty()) {
            (_, true) => arrays,
            (true, false) => tensors,
            (false, false) => {
                bail_ext_value_decode!("packed field {name}: both arrays and tensors")
            }
        };
        if rows.len() != arrays.len() || rows.iter().any(|r| r.len() != num_outputs) {
            bail_ext_value_decode!("packed field {name}: rows do not match arrays and outputs");
        }
        let mut per_output = vec![Vec::with_capacity(arrays.len()); num_outputs];
        for (array, rows) in arrays.into_iter().zip(&rows) {
            let counts: Vec<usize> = rows.iter().filter_map(|&n| usize::try_from(n).ok()).collect();
            if rows.iter().any(|&n| n < -1) || (counts.is_empty() != array.is_none()) {
                bail_ext_value_decode!("packed field {name}: bad rows {rows:?}");
            }
            let mut parts = match array {
                Some(mut array) => {
                    array
                        .resolve_aux_frame(frames)
                        .map_err(|message| ext_value_decode!("packed field {name}: {message}"))?;
                    array
                        .split_rows(&counts)
                        .map_err(|error| ext_value_decode!("packed field {name}: {error}"))?
                }
                None => Vec::new(),
            }
            .into_iter();
            for (arrays, &n) in per_output.iter_mut().zip(rows) {
                arrays.push(if n < 0 { None } else { parts.next() });
            }
        }
        Ok(per_output)
    }
}

impl WireEngineCoreOutputs {
    /// Give each output its rows of the batched fields back. Needs the message
    /// frames: large arrays travel in auxiliary frames.
    fn unpack_fields(&mut self, frames: &[Bytes]) -> Result<()> {
        for field in self.packed_fields.take().into_iter().flatten() {
            let name = field.name.clone();
            let num_components = field.arrays.len().max(field.tensors.len());
            let per_output = field.split(self.outputs.len(), frames)?;
            for (output, arrays) in self.outputs.iter_mut().zip(per_output) {
                let mut arrays = arrays.into_iter();
                let Some(first) = arrays.next().flatten() else {
                    continue;
                };
                let mut next = || {
                    arrays
                        .next()
                        .flatten()
                        .ok_or_else(|| ext_value_decode!("packed field {name}: missing component"))
                };
                match (name.as_str(), num_components) {
                    ("new_logprobs", 3) => {
                        output.new_logprobs =
                            Some(MaybeWireLogprobs::Wire(Box::new(WireLogprobs {
                                logprob_token_ids: first,
                                logprobs: next()?,
                                token_ranks: next()?,
                                cu_num_generated_tokens: None,
                                cu_num_generated_tokens_tensor: None,
                            })));
                    }
                    ("routed_experts", 1) => output.routed_experts = Some(Box::new(first)),
                    ("new_prompt_logprobs_tensors", 3) => {
                        output.new_prompt_logprobs_tensors =
                            Some(MaybeWireLogprobs::Wire(Box::new(WireLogprobs {
                                logprob_token_ids: first,
                                logprobs: next()?,
                                token_ranks: next()?,
                                cu_num_generated_tokens: None,
                                cu_num_generated_tokens_tensor: None,
                            })));
                    }
                    ("prompt_token_id_logprobs", 1) => {
                        output.prompt_token_id_logprobs = Some(Box::new(first));
                    }
                    // Opaque to this client: kept as the wire value it would have
                    // received unbatched.
                    ("pooling_output", 1) => {
                        output.pooling_output =
                            Some(Box::new(rmpv::ext::to_value(&first).map_err(|error| {
                                ext_value_decode!("packed field {name}: {error}")
                            })?));
                    }
                    ("new_sampling_mask", 2) => {
                        output.new_sampling_mask =
                            Some(MaybeWireSamplingMask::Wire(Box::new(WireSamplingMask {
                                token_ids: first,
                                offsets: next().ok(),
                                cu_num_generated_tokens: None,
                            })));
                    }
                    _ => bail_ext_value_decode!(
                        "unknown packed field {name} with {num_components} components"
                    ),
                }
            }
        }
        Ok(())
    }
}

/// Data-parallel control notifications multiplexed through `EngineCoreOutputs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpControlMessage {
    WaveComplete(u32),
    StartWave(u32),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestBatchOutputs {
    pub engine_index: u32,
    pub outputs: Vec<EngineCoreOutput>,
    pub scheduler_stats: Option<Box<SchedulerStats>>,
    pub timestamp: f64,
    pub finished_requests: Option<BTreeSet<String>>,
    /// Label of the weights used for this step. It changes only while
    /// generation is paused, so it applies to every output in the batch.
    pub weight_version: Option<Arc<str>>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct UtilityCallOutput {
    pub engine_index: u32,
    pub timestamp: f64,
    pub output: UtilityOutput,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DpControlOutput {
    pub engine_index: u32,
    pub timestamp: f64,
    pub control: DpControlMessage,
}

/// Semantic engine-core output families.
///
/// Python currently uses one product-shaped wire struct. The Rust protocol
/// exposes the finite semantic families while preserving the same msgpack shape
/// for serialization.
#[derive(Debug, Clone, PartialEq, EnumAsInner)]
pub enum EngineCoreOutputs {
    RequestBatch(RequestBatchOutputs),
    Utility(UtilityCallOutput),
    DpControl(DpControlOutput),
}

impl From<RequestBatchOutputs> for EngineCoreOutputs {
    fn from(outputs: RequestBatchOutputs) -> Self {
        Self::RequestBatch(outputs)
    }
}

impl From<UtilityCallOutput> for EngineCoreOutputs {
    fn from(output: UtilityCallOutput) -> Self {
        Self::Utility(output)
    }
}

impl From<DpControlOutput> for EngineCoreOutputs {
    fn from(output: DpControlOutput) -> Self {
        Self::DpControl(output)
    }
}

impl EngineCoreOutputs {
    /// Move the large arrays of wire-format fields into the ordered
    /// auxiliary-frame list, the inverse of [`Self::resolve_in_place`].
    fn extract_aux_frames(&mut self, threshold: usize) -> Vec<Bytes> {
        let mut aux_frames = Vec::new();
        if let Self::RequestBatch(batch) = self {
            for output in &mut batch.outputs {
                output.extract_aux_frames(&mut aux_frames, threshold);
            }
        }
        aux_frames
    }

    /// Resolve all wire-format fields in-place by looking up aux frames and
    /// decoding raw-view payloads as needed.
    fn resolve_in_place(&mut self, frames: &[Bytes]) -> Result<()> {
        if let Self::RequestBatch(batch) = self {
            for output in &mut batch.outputs {
                output.resolve_in_place(frames)?;
            }
        }
        Ok(())
    }
}

/// Classify the raw wire message into a more semantic Rust enum.
impl TryFrom<WireEngineCoreOutputs> for EngineCoreOutputs {
    type Error = Error;

    fn try_from(value: WireEngineCoreOutputs) -> Result<Self> {
        // Reached by `Deserialize`, which has no frames; dropping the batched
        // fields would silently lose them from every output.
        if value.packed_fields.is_some() {
            bail_ext_value_decode!(
                "batched output fields need the message frames; decode with \
                 `EngineCoreOutputs::from_frames`"
            );
        }
        let has_request_payload = !value.outputs.is_empty()
            || value.scheduler_stats.is_some()
            || value.finished_requests.is_some();

        match (
            has_request_payload,
            &value.utility_output,
            &value.wave_complete,
            &value.start_wave,
        ) {
            (true, None, None, None) => Ok(RequestBatchOutputs {
                engine_index: value.engine_index,
                outputs: value.outputs,
                scheduler_stats: value.scheduler_stats,
                timestamp: value.timestamp,
                finished_requests: value.finished_requests,
                weight_version: value.weight_version.map(Arc::from),
            }
            .into()),
            (false, Some(_), None, None) => Ok(UtilityCallOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                output: value.utility_output.unwrap(),
            }
            .into()),
            (false, None, Some(_), None) => Ok(DpControlOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                control: DpControlMessage::WaveComplete(value.wave_complete.unwrap()),
            }
            .into()),
            (false, None, None, Some(_)) => Ok(DpControlOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                control: DpControlMessage::StartWave(value.start_wave.unwrap()),
            }
            .into()),

            _ => Err(Error::Decode {
                target_type: "EngineCoreOutputs",
                message: "invalid wire shape".to_string(),
            }),
        }
    }
}

impl From<EngineCoreOutputs> for WireEngineCoreOutputs {
    fn from(value: EngineCoreOutputs) -> Self {
        match value {
            EngineCoreOutputs::RequestBatch(batch) => Self {
                engine_index: batch.engine_index,
                outputs: batch.outputs,
                scheduler_stats: batch.scheduler_stats,
                timestamp: batch.timestamp,
                finished_requests: batch.finished_requests,
                weight_version: batch.weight_version.map(|version| version.to_string()),
                ..Default::default()
            },
            EngineCoreOutputs::Utility(utility) => Self {
                engine_index: utility.engine_index,
                timestamp: utility.timestamp,
                utility_output: Some(utility.output),
                ..Default::default()
            },
            EngineCoreOutputs::DpControl(control) => {
                let (wave_complete, start_wave) = match control.control {
                    DpControlMessage::WaveComplete(wave) => (Some(wave), None),
                    DpControlMessage::StartWave(wave) => (None, Some(wave)),
                };
                Self {
                    engine_index: control.engine_index,
                    timestamp: control.timestamp,
                    wave_complete,
                    start_wave,
                    ..Default::default()
                }
            }
        }
    }
}

impl Serialize for EngineCoreOutputs {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        // Clones the batch; an engine encodes by value with `into_frames`
        // instead.
        WireEngineCoreOutputs::from(self.clone()).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EngineCoreOutputs {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        WireEngineCoreOutputs::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

impl EngineCoreOutputs {
    /// Decode one ordinary or multipart engine-core output message into the strong
    /// typed public protocol shape.
    pub fn from_frames(frames: &[Bytes]) -> Result<Self> {
        let first_frame =
            frames.first().ok_or_else(|| ext_value_decode!("missing output frame"))?;

        let mut wire: WireEngineCoreOutputs = decode_msgpack(first_frame.as_ref())?;
        wire.unpack_fields(frames)?;
        let mut outputs = Self::try_from(wire)?;
        outputs.resolve_in_place(frames)?;
        Ok(outputs)
    }

    /// Encode into one ordinary or multipart message: the msgpack frame, then
    /// an auxiliary frame for each array of at least `aux_frame_threshold`
    /// bytes, as Python's `MsgpackEncoder` does. The inverse of
    /// [`Self::from_frames`].
    pub fn into_frames(mut self, aux_frame_threshold: usize) -> Result<Vec<Bytes>> {
        let aux_frames = self.extract_aux_frames(aux_frame_threshold);
        let mut frames = Vec::with_capacity(1 + aux_frames.len());
        frames.push(Bytes::from(encode_msgpack(&WireEngineCoreOutputs::from(
            self,
        ))?));
        frames.extend(aux_frames);
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::protocol::dtype::TensorDtype;
    use crate::protocol::output::EngineCoreOutput;
    use crate::protocol::{decode_msgpack, encode_msgpack};

    #[test]
    fn engine_core_outputs_roundtrip_finished_fields() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![42],
                finish_reason: Some(EngineCoreFinishReason::Length),
                stop_reason: Some(StopReason::Text("stop".to_string())),
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..Default::default()
        };

        let encoded = encode_msgpack(&outputs).unwrap();
        let decoded: WireEngineCoreOutputs = decode_msgpack(&encoded).unwrap();

        assert_eq!(decoded.outputs.len(), 1);
        assert_eq!(
            decoded.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );
        assert_eq!(
            decoded.finished_requests,
            Some(BTreeSet::from(["req-1".to_string()]))
        );
    }

    #[test]
    fn engine_core_outputs_ignore_appended_fields() {
        let output = EngineCoreOutput {
            request_id: "req-1".into(),
            new_token_ids: vec![42],
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        };
        let mut fields = crate::protocol::decode_value(&encode_msgpack(&output).unwrap())
            .unwrap()
            .as_array()
            .unwrap()
            .clone();
        // Omni appends multimodal_output, is_segment_finished, and
        // new_prompt_len_snapshot. Unknown payloads may contain nested values.
        fields.extend([
            OpaqueValue::Map(vec![(
                "audio".into(),
                OpaqueValue::Array(vec![OpaqueValue::Ext(1, vec![0, 1])]),
            )]),
            false.into(),
            OpaqueValue::Nil,
        ]);
        let wire = (0, vec![OpaqueValue::Array(fields); 2]);
        let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        // A second output also checks that the first output's tail was consumed.
        assert_eq!(decoded.as_request_batch().unwrap().outputs, vec![output; 2]);
    }

    #[test]
    fn engine_core_output_requires_valid_known_fields() {
        for fields in [
            vec![],
            vec!["req-1".into()],
            vec!["req-1".into(), OpaqueValue::Nil],
            vec!["req-1".into(), OpaqueValue::Array(vec![]), false.into()],
        ] {
            let wire = (0, vec![OpaqueValue::Array(fields)]);
            let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
            assert!(EngineCoreOutputs::from_frames(&frames).is_err());
        }
        let wire = (0, vec![("req-1", vec![42_u32])]);
        let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        assert_eq!(
            decoded.as_request_batch().unwrap().outputs,
            vec![EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![42],
                ..Default::default()
            }]
        );
    }

    #[test]
    fn engine_core_outputs_classify_request_batch() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..Default::default()
        };

        expect_test::expect![[r#"
            RequestBatch(
                RequestBatchOutputs {
                    engine_index: 0,
                    outputs: [
                        EngineCoreOutput {
                            request_id: "req-1",
                            new_token_ids: [
                                7,
                            ],
                            new_logprobs: None,
                            new_prompt_logprobs_tensors: None,
                            pooling_output: None,
                            finish_reason: None,
                            stop_reason: None,
                            events: None,
                            kv_transfer_params: None,
                            ec_transfer_params: None,
                            trace_headers: None,
                            prefill_stats: None,
                            routed_experts: None,
                            num_nans_in_logits: 0,
                            mm_cache_miss_hashes: None,
                            new_sampling_mask: None,
                            spec_decode_metrics: None,
                            prompt_token_id_logprobs: None,
                            error: None,
                            watermarking: None,
                        },
                    ],
                    scheduler_stats: None,
                    timestamp: 0.0,
                    finished_requests: Some(
                        {
                            "req-1",
                        },
                    ),
                    weight_version: None,
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_classify_utility() {
        let outputs = WireEngineCoreOutputs {
            utility_output: Some(UtilityOutput {
                call_id: 42_u64.into(),
                failure_message: None,
                result: None,
            }),
            ..Default::default()
        };

        expect_test::expect![[r#"
            Utility(
                UtilityCallOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    output: UtilityOutput {
                        call_id: 42,
                        failure_message: None,
                        result: None,
                    },
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_classify_control() {
        let outputs = WireEngineCoreOutputs {
            start_wave: Some(3),
            ..Default::default()
        };

        expect_test::expect![[r#"
            DpControl(
                DpControlOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    control: StartWave(
                        3,
                    ),
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_encode_large_arrays_in_aux_frames() {
        use crate::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob, WireLogprobs};
        use crate::protocol::tensor::WireNdArray;

        const THRESHOLD: usize = 64;
        // One position with 16 candidates: 16 * 8 bytes of token ids go in an
        // auxiliary frame, 16 * 4 bytes of logprobs too, the rank stays inline.
        let entries: Vec<TokenLogprob> = (0..16)
            .map(|i| TokenLogprob {
                token_id: 100 + i,
                logprob: -(i as f32),
                rank: if i == 0 { 3 } else { i },
            })
            .collect();
        let wire = WireLogprobs {
            logprob_token_ids: WireNdArray::from_i64(
                vec![1, 16],
                entries.iter().map(|e| i64::from(e.token_id)).collect(),
            )
            .unwrap(),
            logprobs: WireNdArray::from_f32(
                vec![1, 16],
                entries.iter().map(|e| e.logprob).collect(),
            )
            .unwrap(),
            token_ranks: WireNdArray::from_i64(vec![1], vec![3]).unwrap(),
            cu_num_generated_tokens: None,
            cu_num_generated_tokens_tensor: None,
        };
        let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![100],
                new_logprobs: Some(MaybeWireLogprobs::Wire(Box::new(wire))),
                ..Default::default()
            }],
            timestamp: 2.5,
            weight_version: Some("v1".into()),
            ..Default::default()
        });

        let frames = outputs.into_frames(THRESHOLD).unwrap();
        assert_eq!(frames.len(), 3);
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        let batch = decoded.as_request_batch().unwrap();
        assert_eq!((batch.engine_index, batch.timestamp), (1, 2.5));
        assert_eq!(batch.weight_version.as_deref(), Some("v1"));
        assert_eq!(
            *batch.outputs[0].new_logprobs.as_ref().unwrap().as_direct().unwrap(),
            Logprobs {
                positions: vec![PositionLogprobs { entries }]
            }
        );
    }

    #[test]
    fn engine_core_outputs_unpack_packed_fields() {
        let field =
            |name: &str, arrays: Vec<Option<WireNdArray>>, rows: Vec<Vec<i64>>| PackedOutputField {
                name: name.into(),
                arrays,
                tensors: vec![],
                rows,
            };
        // Output 0: two logprobs positions and a single-position mask.
        // Output 1: three rows of routed experts and a two-position mask.
        // Output 2: one logprobs position and one row of routed experts.
        let logprobs = || {
            field(
                "new_logprobs",
                vec![
                    Some(WireNdArray::from_i32(vec![3, 2], vec![10, 11, 20, 21, 30, 31]).unwrap()),
                    Some(
                        WireNdArray::from_f32(
                            vec![3, 2],
                            vec![-0.5, -1.5, -0.25, -2.0, -1.0, -3.0],
                        )
                        .unwrap(),
                    ),
                    Some(WireNdArray::from_i32(vec![3], vec![1, 2, 1]).unwrap()),
                ],
                vec![vec![2, -1, 1]; 3],
            )
        };
        let routed_experts = || {
            field(
                "routed_experts",
                vec![Some(WireNdArray::from_raw(
                    TensorDtype::U8,
                    vec![4, 2],
                    (0..8).collect(),
                ))],
                vec![vec![-1, 3, 1]],
            )
        };
        let sampling_mask = || {
            field(
                "new_sampling_mask",
                vec![
                    Some(WireNdArray::from_i64(vec![5], vec![7, 8, 1, 2, 3]).unwrap()),
                    Some(WireNdArray::from_i64(vec![3], vec![0, 2, 3]).unwrap()),
                ],
                vec![vec![2, 3, -1], vec![-1, 3, -1]],
            )
        };
        let packed = |fields: Vec<PackedOutputField>| WireEngineCoreOutputs {
            outputs: ["a", "b", "c"]
                .map(|request_id| EngineCoreOutput {
                    request_id: request_id.into(),
                    new_token_ids: vec![1],
                    ..Default::default()
                })
                .into(),
            packed_fields: Some(fields),
            ..Default::default()
        };
        let decode = |wire: &WireEngineCoreOutputs| {
            EngineCoreOutputs::from_frames(&[Bytes::from(encode_msgpack(wire).unwrap())])
        };

        let decoded = decode(&packed(vec![logprobs(), routed_experts(), sampling_mask()])).unwrap();
        let outputs = &decoded.as_request_batch().unwrap().outputs;
        let token_ids = |output: &EngineCoreOutput| {
            output.new_logprobs.as_ref().map(|lp| {
                lp.positions
                    .iter()
                    .map(|position| position.entries.iter().map(|e| e.token_id).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(
            token_ids(&outputs[0]),
            Some(vec![vec![10, 11], vec![20, 21]])
        );
        assert_eq!(token_ids(&outputs[1]), None);
        assert_eq!(token_ids(&outputs[2]), Some(vec![vec![30, 31]]));
        let experts = |output: &EngineCoreOutput| {
            output.routed_experts.as_ref().map(|array| {
                (
                    array.shape.clone(),
                    array.data.as_raw_view().unwrap().to_vec(),
                )
            })
        };
        assert_eq!(experts(&outputs[0]), None);
        assert_eq!(experts(&outputs[1]), Some((vec![3, 2], (0..6).collect())));
        assert_eq!(experts(&outputs[2]), Some((vec![1, 2], vec![6, 7])));
        let masks: Vec<_> = outputs
            .iter()
            .map(|output| output.new_sampling_mask.as_ref().map(|mask| mask.rows.clone()))
            .collect();
        assert_eq!(
            masks,
            [
                Some(vec![vec![7, 8]]),
                Some(vec![vec![1, 2], vec![3]]),
                None
            ]
        );

        // Rows that disagree with the arrays or the outputs fail, as do
        // unknown fields.
        let bad_rows = [
            vec![vec![1, 1, 1]],
            vec![vec![2, 1]],
            vec![vec![-1, -2, 4]],
            vec![],
        ];
        for rows in bad_rows {
            let mut field = routed_experts();
            field.rows = rows;
            assert!(decode(&packed(vec![field])).is_err());
        }
        let mut unknown = routed_experts();
        unknown.name = "new_token_ids".into();
        assert!(decode(&packed(vec![unknown])).is_err());
        // Without the frames the batched fields would be dropped, so this fails.
        let bytes = encode_msgpack(&packed(vec![logprobs()])).unwrap();
        let without_frames: Result<EngineCoreOutputs> = decode_msgpack(&bytes);
        assert!(without_frames.is_err());
    }

    #[test]
    fn engine_core_outputs_encode_utility_and_control() {
        for outputs in [
            EngineCoreOutputs::Utility(UtilityCallOutput {
                engine_index: 2,
                timestamp: 1.0,
                output: UtilityOutput {
                    call_id: 7_u64.into(),
                    failure_message: Some("boom".into()),
                    result: None,
                },
            }),
            EngineCoreOutputs::DpControl(DpControlOutput {
                engine_index: 0,
                timestamp: 1.0,
                control: DpControlMessage::WaveComplete(4),
            }),
        ] {
            let frames = outputs.clone().into_frames(0).unwrap();
            assert_eq!(EngineCoreOutputs::from_frames(&frames).unwrap(), outputs);
        }
    }

    #[test]
    fn engine_core_outputs_rejects_mixed_shape() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            utility_output: Some(UtilityOutput {
                call_id: 1_u64.into(),
                failure_message: None,
                result: None,
            }),
            ..Default::default()
        };

        let error = EngineCoreOutputs::try_from(outputs).unwrap_err();
        expect_test::expect![[
            r#"messagepack decode failed for EngineCoreOutputs: invalid wire shape"#
        ]]
        .assert_eq(&error.to_string());
    }
}
