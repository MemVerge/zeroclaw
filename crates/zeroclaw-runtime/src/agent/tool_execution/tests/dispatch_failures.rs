use super::*;
use zeroclaw_api::agent::TurnEvent;

async fn dispatch(name: &str, id: Option<&str>, excluded: &[String]) -> Vec<TurnEvent> {
    let (sender, mut receiver) = tokio::sync::mpsc::channel(16);
    let meta = crate::agent::turn::TurnMeta {
        parent_agent_alias: None,
        agent_alias: None,
        turn_id: "dispatch-test",
        channel_name: "test",
    };
    let outcome = execute_one_tool(
        &PreparedToolCall::new(ParsedToolCall {
            name: name.into(),
            arguments: serde_json::json!({"unused": "sensitive arguments"}),
            tool_call_id: id.map(str::to_owned),
        }),
        ToolDispatchContext {
            tools_registry: &[],
            activated_tools: None,
            excluded_tools: excluded,
            model_switch_callback: None,
        },
        &meta,
        &NoopObserver,
        None,
        None,
        Some(&sender),
    )
    .await
    .expect("rejected dispatch remains a tool outcome");
    assert!(!outcome.success);
    drop(sender);
    let mut events = Vec::new();
    while let Some(event) = receiver.recv().await {
        events.push(event);
    }
    events
}

#[tokio::test]
async fn unknown_idless_dispatch_emits_one_fact_without_inventing_an_id() {
    let events = dispatch("missing", None, &[]).await;

    assert!(
        matches!(&events[..], [TurnEvent::ToolDispatchFailed { id: None, name, error }]
        if name == "missing" && error == "Unknown tool: missing")
    );
}

#[tokio::test]
async fn excluded_dispatch_preserves_the_native_id() {
    let events = dispatch("disabled", Some("call-7"), &["disabled".into()]).await;

    assert!(
        matches!(&events[..], [TurnEvent::ToolDispatchFailed { id, name, error }]
        if id.as_deref() == Some("call-7") && name == "disabled"
            && error == "Tool not available in this turn: disabled")
    );
}

#[tokio::test]
async fn dispatch_diagnostics_do_not_expose_credentials_in_tool_names() {
    let events = dispatch("missing api_key=sk-private-test-secret", None, &[]).await;

    assert!(
        matches!(&events[..], [TurnEvent::ToolDispatchFailed { name, error, .. }]
        if !name.contains("sk-private-test-secret") && !error.contains("sk-private-test-secret"))
    );
}

#[tokio::test]
async fn a_closed_event_receiver_does_not_change_the_dispatch_outcome() {
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    drop(receiver);
    let outcome = crate::agent::tool_execution::dispatch_failure::report_dispatch_failure(
        Some(&sender),
        crate::agent::tool_execution::dispatch_failure::RejectedDispatch {
            name: "missing",
            id: None,
        },
        crate::agent::tool_execution::ToolExecutionOutcome {
            output: "Unknown tool: missing".into(),
            output_data: None,
            success: false,
            error_reason: Some("Unknown tool: missing".into()),
            duration: std::time::Duration::ZERO,
            receipt: None,
        },
    )
    .await;

    assert!(!outcome.success);
    assert_eq!(outcome.output, "Unknown tool: missing");
}
