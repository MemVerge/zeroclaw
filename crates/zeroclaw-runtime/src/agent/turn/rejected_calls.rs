//! Human-facing projection of native calls that cannot reach dispatch.
use super::parse_response::NativeToolCallRejection;
use crate::agent::tool_execution::dispatch_failure::{
    RejectedDispatch, emit_dispatch_failure, unavailable_tool_reason,
};
use tokio::sync::mpsc::Sender;
use zeroclaw_api::agent::TurnEvent;
use zeroclaw_providers::ToolCall;

pub(crate) async fn report_native_rejection(
    sender: Option<&Sender<TurnEvent>>,
    rejection: &NativeToolCallRejection,
) {
    for result in &rejection.results {
        emit_dispatch_failure(
            sender,
            RejectedDispatch {
                name: &result.name,
                id: Some(&result.tool_call_id),
            },
            &result.error_reason,
        )
        .await;
    }
}

pub(crate) async fn report_unavailable_native_calls(
    sender: Option<&Sender<TurnEvent>>,
    calls: &[ToolCall],
) {
    for call in calls {
        emit_dispatch_failure(
            sender,
            RejectedDispatch {
                name: &call.name,
                id: Some(&call.id),
            },
            &unavailable_tool_reason(&call.name),
        )
        .await;
    }
}
