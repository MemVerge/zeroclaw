use super::*;

#[tokio::test]
async fn rejected_dispatch_is_reported_before_the_recovery_answer() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut agent = build_agent(
        Box::new(ScriptedProvider::new(vec![
            tool_response(vec![tool_call("missing-1", "missing_tool")]),
            text_response("Recovered answer"),
        ])),
        vec![Box::new(CountingTool {
            name: "available",
            calls: calls.clone(),
        })],
    );
    let (sender, mut receiver) = mpsc::channel(256);
    agent
        .turn_streamed_with_steering_state("recover", sender, None, None)
        .await
        .expect("unknown tool must remain recoverable");
    let mut events = Vec::new();
    while let Ok(event) = receiver.try_recv() {
        events.push(event);
    }

    let failure = events
        .iter()
        .position(|event| {
            matches!(event,
                TurnEvent::ToolDispatchFailed { id, name, error }
                if id.as_deref() == Some("missing-1") && name == "missing_tool"
                    && error == "Unknown tool: missing_tool"
            )
        })
        .unwrap_or_else(|| panic!("missing native dispatch-failure fact: {events:?}"));
    let answer = events
        .iter()
        .position(|event| {
            matches!(event,
                TurnEvent::Chunk { delta } if delta.contains("Recovered answer")
            )
        })
        .expect("recovery answer");
    assert!(failure < answer);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, TurnEvent::ToolDispatchFailed { .. }))
            .count(),
        1
    );
    assert!(
        !events.iter().any(|event| matches!(
            event,
            TurnEvent::ToolCall { .. } | TurnEvent::ToolResult { .. }
        )),
        "a rejected dispatch did not execute a tool"
    );
}
