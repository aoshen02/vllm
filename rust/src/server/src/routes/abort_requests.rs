// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use serde::{Deserialize, Serialize};

use crate::error::ApiError;
use crate::routes::openai::utils::types::StringOrArray;
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;

#[derive(Debug, Deserialize)]
pub(crate) struct AbortRequestsRequest {
    request_ids: Option<StringOrArray>,
}

#[derive(Debug, Serialize)]
pub(crate) struct AbortRequestsResponse {
    status: &'static str,
    aborted: usize,
}

/// Abort in-flight requests without pausing the scheduler.
///
/// Empty/missing `request_ids` aborts all in-flight requests. Like Python's
/// `POST /abort_requests`, accepts JSON regardless of `Content-Type` and
/// returns `{"status": "aborted", "aborted": <count>}`.
pub async fn abort_requests(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Result<Json<AbortRequestsResponse>, ApiError> {
    let Json(value) = Json::<serde_json::Value>::from_bytes(&body)?;
    if !value.is_object() {
        return Err(ApiError::invalid_request(
            "Request body must be a JSON object".to_string(),
            None,
        ));
    }
    let Json(body) = Json::<AbortRequestsRequest>::from_bytes(&body)?;
    // Empty/missing `request_ids` aborts all in-flight requests.
    let request_ids = body.request_ids.map(StringOrArray::into_vec).unwrap_or_default();

    let aborted_internal = state
        .chat
        .abort(&request_ids)
        .await
        .map_err(|error| utility_call_error("abort_requests", error))?;

    let aborted = if request_ids.is_empty() {
        aborted_internal
    } else {
        request_ids.len()
    };

    Ok(Json(AbortRequestsResponse {
        status: "aborted",
        aborted,
    }))
}
