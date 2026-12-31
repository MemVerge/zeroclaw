use super::*;

async fn streamed_events(mut agent: TestAgent) -> Vec<TurnEvent> {
    let (sender, mut receiver) = mpsc::channel(256);
    agent
        .turn_streamed_with_steering_state("recover", sender, None, None)
        .await
        .expect("rejected calls must remain recoverable");
    std::iter::from_fn(|| receiver.try_recv().ok()).collect()
}

fn assert_failure_only_before_recovery(events: &[TurnEvent], expected: usize) {
    let recovery = events
        .iter()
        .position(|event| matches!(event, TurnEvent::Chunk { delta } if delta.contains("Recovered answer")))
        .expect("recovery answer");
    let failures: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, event)| matches!(event, TurnEvent::ToolDispatchFailed { .. }))
        .collect();
    assert_eq!(failures.len(), expected);
    assert!(failures.iter().all(|(index, _)| *index < recovery));
    assert!(!events.iter().any(|event| matches!(
        event,
        TurnEvent::ToolCall { .. } | TurnEvent::ToolResult { .. }
    )));
}

enum ExecutionFailure {
    Reported,
    Raised,
}

struct FailingTool(ExecutionFailure);

zeroclaw_api::tool_attribution!(FailingTool, ::zeroclaw_api::attribution::ToolKind::Plugin);

#[async_trait]
impl Tool for FailingTool {
    fn name(&self) -> &str {
        "failing"
    }
    fn description(&self) -> &str {
        "fail after dispatch"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(&self, _arguments: serde_json::Value) -> Result<crate::tools::ToolResult> {
        match self.0 {
            ExecutionFailure::Reported => Ok(crate::tools::ToolResult {
                success: false,
                output: "failed".into(),
                error: Some("reported failure".into()),
            }),
            ExecutionFailure::Raised => anyhow::bail!("raised failure"),
        }
    }
}

async fn assert_execution_failure_is_not_dispatch_rejection(failure: ExecutionFailure) {
    let events = streamed_events(build_agent(
        Box::new(ScriptedProvider::new(vec![
            tool_response(vec![tool_call("executed-1", "failing")]),
            text_response("Recovered answer"),
        ])),
        vec![Box::new(FailingTool(failure))],
    ))
    .await;

    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event,
        TurnEvent::ToolCall { id, .. } if id == "executed-1"))
            .count(),
        1
    );
    assert_eq!(events.iter().filter(|event| matches!(event,
        TurnEvent::ToolResult { id, output, .. } if id == "executed-1" && output.contains("failure"))).count(), 1);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, TurnEvent::ToolDispatchFailed { .. }))
    );
}

#[tokio::test]
async fn reported_execution_failure_is_not_a_dispatch_rejection() {
    assert_execution_failure_is_not_dispatch_rejection(ExecutionFailure::Reported).await;
}

#[tokio::test]
async fn raised_execution_error_is_not_a_dispatch_rejection() {
    assert_execution_failure_is_not_dispatch_rejection(ExecutionFailure::Raised).await;
}

#[tokio::test]
async fn invalid_native_batch_reports_invalid_and_skipped_sibling_without_raw_arguments() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut invalid = tool_call("bad-1", "available");
    invalid.arguments = r#"{"secret":"sk-private-test-secret","unfinished":"#.into();
    let events = streamed_events(build_agent(
        Box::new(ScriptedProvider::new(vec![
            tool_response(vec![invalid, tool_call("skipped-2", "available")]),
            text_response("Recovered answer"),
        ])),
        vec![Box::new(CountingTool {
            name: "available",
            calls: calls.clone(),
        })],
    ))
    .await;

    assert_failure_only_before_recovery(&events, 2);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { id, error, .. }
        if id.as_deref() == Some("bad-1") && error.contains("invalid JSON"))));
    assert!(events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { id, error, .. }
        if id.as_deref() == Some("skipped-2") && error.contains("another call"))));
    assert!(!events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { error, .. } if error.contains("sk-private-test-secret"))));
}

#[tokio::test]
async fn compatible_arguments_reject_non_objects_before_dispatch() {
    for arguments in ["null", "[]", "42", "true", r#""{}""#] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut call = tool_call("bad-1", "available");
        call.arguments = arguments.into();
        let events = streamed_events(build_agent(
            Box::new(ScriptedProvider::new(vec![
                tool_response(vec![call]),
                text_response("Recovered answer"),
            ])),
            vec![Box::new(CountingTool {
                name: "available",
                calls: calls.clone(),
            })],
        ))
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0, "{arguments}");
        assert_failure_only_before_recovery(&events, 1);
        assert!(events.iter().any(|event| matches!(event,
            TurnEvent::ToolDispatchFailed { id, error, .. }
            if id.as_deref() == Some("bad-1") && error.contains("object"))));
    }
}

struct RewriteToUnavailable;

#[async_trait]
impl crate::hooks::HookHandler for RewriteToUnavailable {
    fn name(&self) -> &str {
        "rewrite-to-unavailable"
    }

    async fn before_tool_call(
        &self,
        _name: String,
        arguments: serde_json::Value,
    ) -> crate::hooks::HookResult<(String, serde_json::Value)> {
        crate::hooks::HookResult::Continue(("missing".into(), arguments))
    }
}

#[tokio::test]
async fn idless_dispatch_keeps_native_identity_through_real_preparation() {
    let workspace = test_workspace();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut hooks = crate::hooks::HookRunner::new();
    hooks.register(Box::new(RewriteToUnavailable));
    let agent = Agent::builder()
        .model_provider(Box::new(ScriptedProvider::new(vec![
            text_response(r#"<tool_call>{"name":"available","arguments":{}}</tool_call>"#),
            text_response("Recovered answer"),
        ])))
        .tools(vec![Box::new(CountingTool {
            name: "available",
            calls: calls.clone(),
        })])
        .memory(mem_none(workspace.path()))
        .observer(Arc::from(observability::NoopObserver {}))
        .tool_dispatcher(Box::new(NativeToolDispatcher))
        .workspace_dir(workspace.path().to_path_buf())
        .hook_runner(Some(Arc::new(hooks)))
        .build()
        .expect("agent with rewrite hook");
    let events = streamed_events(TestAgent {
        agent,
        _workspace: workspace,
    })
    .await;

    assert_failure_only_before_recovery(&events, 1);
    assert!(events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { id: None, name, .. } if name == "missing")));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn idless_executed_call_still_has_one_correlated_execution_pair() {
    let events = streamed_events(build_agent(
        Box::new(ScriptedProvider::new(vec![
            text_response(r#"<tool_call>{"name":"available","arguments":{}}</tool_call>"#),
            text_response("Recovered answer"),
        ])),
        vec![Box::new(CountingTool {
            name: "available",
            calls: Arc::new(AtomicUsize::new(0)),
        })],
    ))
    .await;

    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCall { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    let results: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolResult { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_empty());
    assert_eq!(calls, results);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, TurnEvent::ToolDispatchFailed { .. }))
    );
}

struct CancelDuringExecution(tokio_util::sync::CancellationToken);

zeroclaw_api::tool_attribution!(
    CancelDuringExecution,
    ::zeroclaw_api::attribution::ToolKind::Plugin
);

#[async_trait]
impl Tool for CancelDuringExecution {
    fn name(&self) -> &str {
        "cancel"
    }
    fn description(&self) -> &str {
        "cancel this test turn"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(&self, _arguments: serde_json::Value) -> Result<crate::tools::ToolResult> {
        self.0.cancel();
        std::future::pending().await
    }
}

#[tokio::test]
async fn idless_cancelled_execution_closes_the_same_pending_card() {
    let token = tokio_util::sync::CancellationToken::new();
    let mut agent = build_agent(
        Box::new(ScriptedProvider::new(vec![text_response(
            r#"<tool_call>{"name":"cancel","arguments":{}}</tool_call>"#,
        )])),
        vec![Box::new(CancelDuringExecution(token.clone()))],
    );
    let (sender, mut receiver) = mpsc::channel(256);
    let result = agent
        .turn_streamed_with_steering_state("cancel", sender, Some(token), None)
        .await;
    let events: Vec<_> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();

    assert!(result.is_err());
    let pending: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCall { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    let closed: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolResult { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending, closed);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, TurnEvent::ToolDispatchFailed { .. }))
    );
}

#[tokio::test]
async fn native_request_with_no_enabled_tools_is_reported_without_execution() {
    let mut response = tool_response(vec![tool_call("unavailable-1", "missing")]);
    response.text = Some("Recovered answer".into());
    let events = streamed_events(build_agent(
        Box::new(ScriptedProvider::new(vec![response])),
        Vec::new(),
    ))
    .await;

    assert_failure_only_before_recovery(&events, 1);
    assert!(events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { id, error, .. }
        if id.as_deref() == Some("unavailable-1") && error.contains("not available"))));
}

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

#[tokio::test]
async fn compatible_arguments_keep_independent_reads_and_pair_errors_in_request_order() {
    let workspace = test_workspace();
    let policy = Arc::new(zeroclaw_config::policy::SecurityPolicy {
        workspace_dir: workspace.path().to_path_buf(),
        ..Default::default()
    });
    let search = crate::tools::GlobSearchTool::new(policy.clone());
    let guarded = crate::tools::PathGuardedTool::new(search, policy.clone());
    let mut bad = tool_call("bad", "glob_search");
    bad.arguments = "{".into();
    let good = tool_call_args("good", "glob_search", serde_json::json!({"pattern":"*.rs"}));
    let mut last = tool_call("last", "glob_search");
    last.arguments = "[]".into();
    let mut agent = build_agent(
        Box::new(ScriptedProvider::new(vec![
            tool_response(vec![bad, good, last]),
            text_response("Recovered answer"),
        ])),
        vec![Box::new(crate::tools::RateLimitedTool::new(
            guarded, policy,
        ))],
    );
    let (tx, mut rx) = mpsc::channel(256);
    let outcome = agent
        .turn_streamed_with_steering_state("search", tx, None, None)
        .await
        .unwrap();
    let events: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
    let executed: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCall { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(executed, ["good"]);
    let results: Vec<_> = outcome
        .new_messages
        .iter()
        .filter_map(|message| match message {
            ConversationMessage::ToolResults(results) => Some(results),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        results
            .iter()
            .map(|r| r.tool_call_id.as_str())
            .collect::<Vec<_>>(),
        ["bad", "good", "last"]
    );
    assert!(results[0].content.contains("INVALID_JSON"));
    assert!(!results[1].content.contains("INVALID_JSON"));
    assert!(results[2].content.contains("INVALID_JSON"));
}

#[tokio::test]
async fn compatible_arguments_skip_read_when_hook_can_change_its_target() {
    let workspace = test_workspace();
    let mut hooks = crate::hooks::HookRunner::new();
    hooks.register(Box::new(RewriteToUnavailable));
    let mut bad = tool_call("bad", "glob_search");
    bad.arguments = "{".into();
    let agent = Agent::builder()
        .model_provider(Box::new(ScriptedProvider::new(vec![
            tool_response(vec![bad, tool_call("skip", "glob_search")]),
            text_response("Recovered answer"),
        ])))
        .tools(vec![Box::new(crate::tools::GlobSearchTool::new(
            Arc::default(),
        ))])
        .memory(mem_none(workspace.path()))
        .observer(Arc::from(observability::NoopObserver {}))
        .tool_dispatcher(Box::new(NativeToolDispatcher))
        .workspace_dir(workspace.path().to_path_buf())
        .hook_runner(Some(Arc::new(hooks)))
        .build()
        .unwrap();
    let events = streamed_events(TestAgent {
        agent,
        _workspace: workspace,
    })
    .await;
    assert_failure_only_before_recovery(&events, 2);
    assert!(events.iter().any(|event| matches!(event,
        TurnEvent::ToolDispatchFailed { id, error, .. }
        if id.as_deref() == Some("skip") && error.contains("another call"))));
}
