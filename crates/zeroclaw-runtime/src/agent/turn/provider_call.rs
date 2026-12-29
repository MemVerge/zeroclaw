//! The provider call step: request announcement, budget enforcement, and the
//! streaming/non-streaming chat dispatch.

use super::context::TurnCtx;
use super::events::StreamDelta;
use super::knobs::StreamFailureBehavior;
use super::outcome::{StreamInterruptedAfterOutput, ToolLoopCancelled, is_tool_loop_cancelled};
use super::redact::scrub_credentials;
use super::stream_consume::consume_provider_streaming_response;
use crate::agent::cost::check_tool_loop_budget;
use crate::cost::types::BudgetCheck;
use crate::observability::ObserverEvent;
use crate::tools::ToolSpec;
use anyhow::Result;
use std::time::{Duration, Instant};
use zeroclaw_api::StopReason;
use zeroclaw_providers::{ChatMessage, ChatRequest, ChatResponse, ModelProvider, ProviderDispatch};

pub(super) fn is_input_capacity(error: &anyhow::Error) -> bool {
    matches!(
        error.downcast_ref::<zeroclaw_api::model_provider::StreamError>(),
        Some(zeroclaw_api::model_provider::StreamError::InputCapacity(_))
    )
}

pub(crate) struct ProviderCallOutcome {
    pub(crate) chat_result: Result<ChatResponse>,
    pub(crate) stop_reason: StopReason,
    pub(crate) streamed_live_deltas: bool,
    pub(crate) streamed_protocol_suppressed: bool,
    pub(crate) streamed_visible_text: String,
}

pub(crate) async fn announce_llm_request(
    ctx: &TurnCtx<'_>,
    history: &[ChatMessage],
    active_model_provider: &dyn ModelProvider,
    active_model_provider_name: &str,
    active_model: &str,
    iteration: usize,
) -> Instant {
    // ── Progress: LLM thinking ────────────────────────────
    if let Some(tx) = ctx.on_delta {
        let phase = if iteration == 0 {
            "\u{1f914} Thinking...\n".to_string()
        } else {
            format!("\u{1f914} Thinking (round {})...\n", iteration + 1)
        };
        let _ = tx.send(StreamDelta::Status(phase)).await;
    }

    ctx.observer.record_event(&ObserverEvent::LlmRequest {
        model_provider: active_model_provider_name.to_string(),
        model: active_model.to_string(),
        messages_count: history.len(),
        channel: Some(ctx.channel_name.to_string()),
        agent_alias: ctx.agent_alias.map(|s| s.to_string()),
        parent_agent_alias: ctx.parent_agent_alias.map(|s| s.to_string()),
        turn_id: Some(ctx.turn_id.to_string()),
    });
    {
        let _provider_guard = ::zeroclaw_log::attribution_span!(active_model_provider).entered();
        let mut attrs = ::serde_json::json!({
            "iteration": iteration + 1,
            "messages_count": history.len(),
            "model": active_model,
            "trace_id": ctx.turn_id,
        });
        // Opt-in request payload capture (observability.log_llm_request_payload,
        // default off). When enabled, attach the scrubbed + truncated message
        // history; when off (or no writer installed) `attrs` is unchanged.
        if let Some((policy, truncate_bytes)) = ::zeroclaw_log::llm_request_payload_policy()
            && policy.captures_payload()
            && let ::serde_json::Value::Object(map) = &mut attrs
        {
            let rendered: Vec<::serde_json::Value> = history
                .iter()
                .map(|m| {
                    ::serde_json::json!({"role": m.role.as_str(), "content": m.content.as_str()})
                })
                .collect();
            let serialized = ::serde_json::to_string(&rendered).unwrap_or_default();
            let scrubbed = scrub_credentials(&serialized);
            if let Some(capture) =
                ::zeroclaw_log::capture_llm_request(policy, truncate_bytes, &scrubbed)
            {
                map.insert(
                    "request_messages".to_string(),
                    ::serde_json::Value::String(capture.text),
                );
                if capture.truncated {
                    map.insert("request_messages_truncated".to_string(), true.into());
                    map.insert(
                        "request_messages_original_bytes".to_string(),
                        capture.original_bytes.into(),
                    );
                }
            }
        }
        ::zeroclaw_log::record!(
            INFO,
            ::zeroclaw_log::Event::new(module_path!(), ::zeroclaw_log::Action::Send)
                .with_category(::zeroclaw_log::EventCategory::Provider)
                .with_attrs(attrs),
            "llm_request"
        );
    }

    let llm_started_at = Instant::now();

    // Fire void hook before LLM call
    if let Some(hooks) = ctx.hooks {
        hooks.fire_llm_input(history, ctx.model).await;
    }

    llm_started_at
}

/// Budget enforcement — block if limit exceeded (no-op when not scoped).
pub(crate) fn enforce_tool_loop_budget() -> Result<()> {
    if let Some(BudgetCheck::Exceeded {
        current_usd,
        limit_usd,
        period,
    }) = check_tool_loop_budget()
    {
        ::zeroclaw_log::record!(
            WARN,
            ::zeroclaw_log::Event::new(module_path!(), ::zeroclaw_log::Action::Reject)
                .with_category(::zeroclaw_log::EventCategory::Provider)
                .with_outcome(::zeroclaw_log::EventOutcome::Failure)
                .with_attrs(::serde_json::json!({
                    "current_usd": current_usd,
                    "limit_usd": limit_usd,
                    "period": format!("{period:?}"),
                })),
            "tool-call loop budget exceeded"
        );
        anyhow::bail!(
            "Budget exceeded: ${:.4} of ${:.2} {:?} limit. Cannot make further API calls until the budget resets.",
            current_usd,
            limit_usd,
            period
        );
    }
    Ok(())
}

/// One provider call: streaming via `consume_provider_streaming_response`
/// with non-streaming fallback, or plain non-streaming chat with optional
/// per-step timeout and cancel select. See [`ProviderCallOutcome`] for the
/// cancel asymmetry this function must preserve.
pub(crate) async fn call_provider(
    ctx: &TurnCtx<'_>,
    active_model_provider: &dyn ModelProvider,
    active_model: &str,
    prepared_messages: &[ChatMessage],
    request_tools: Option<&[ToolSpec]>,
    should_consume_provider_stream: bool,
    stream_failure_behavior: StreamFailureBehavior,
    iteration: usize,
) -> Result<ProviderCallOutcome> {
    let mut streamed_live_deltas = false;
    let mut streamed_protocol_suppressed = false;
    let mut streamed_visible_text = String::new();
    let mut stop_reason = StopReason::Unspecified;

    let chat_result = if should_consume_provider_stream {
        // Attribution is opened by ProviderDispatch::from_ref(...).stream_chat
        // inside `consume_provider_streaming_response`; the caller does not
        // wrap a second attribution_span! here.
        let stream_future = consume_provider_streaming_response(
            active_model_provider,
            prepared_messages,
            request_tools,
            active_model,
            ctx.temperature,
            ctx.cancellation_token,
            ctx.on_delta,
            ctx.event_tx,
            ctx.strict_tool_parsing,
        );
        match stream_future.await {
            Ok(streamed) => {
                stop_reason = streamed.stop.clone();
                streamed_live_deltas = streamed.forwarded_live_deltas;
                streamed_protocol_suppressed = streamed.suppressed_protocol;
                streamed_visible_text = streamed.forwarded_visible_text;
                let replay_content = if streamed.replay_reasoning_content.is_empty() {
                    streamed.reasoning_content
                } else {
                    streamed.replay_reasoning_content
                };
                let reasoning_content = (!replay_content.is_empty()).then_some(replay_content);
                Ok(zeroclaw_providers::ChatResponse {
                    text: Some(streamed.response_text),
                    tool_calls: streamed.tool_calls,
                    usage: streamed.usage,
                    reasoning_content,
                })
            }
            Err(stream_err)
                if is_tool_loop_cancelled(&stream_err)
                    || is_input_capacity(&stream_err)
                    || stream_err
                        .downcast_ref::<StreamInterruptedAfterOutput>()
                        .is_some() =>
            {
                Err(stream_err)
            }
            Err(stream_err) if stream_failure_behavior == StreamFailureBehavior::ReturnError => {
                Err(stream_err)
            }
            Err(stream_err) => {
                ::zeroclaw_log::record!(
                    WARN,
                    ::zeroclaw_log::Event::new(module_path!(), ::zeroclaw_log::Action::Fail)
                        .with_category(::zeroclaw_log::EventCategory::Provider)
                        .with_outcome(::zeroclaw_log::EventOutcome::Failure)
                        .with_attrs(::serde_json::json!({
                            "model": active_model,
                            "iteration": iteration + 1,
                            "error": scrub_credentials(&stream_err.to_string()),
                            "trace_id": ctx.turn_id,
                        })),
                    "llm_stream_fallback: provider stream failed, falling back to non-streaming chat"
                );
                {
                    let dispatcher = ProviderDispatch::from_ref(active_model_provider);
                    let chat_future = dispatcher.chat(
                        ChatRequest {
                            messages: prepared_messages,
                            tools: request_tools,
                            thinking: zeroclaw_api::NATIVE_THINKING_OVERRIDE
                                .try_with(Clone::clone)
                                .ok()
                                .flatten(),
                        },
                        active_model,
                        ctx.temperature,
                    );
                    if let Some(token) = ctx.cancellation_token {
                        tokio::select! {
                            () = token.cancelled() => Err(ToolLoopCancelled.into()),
                            result = chat_future => result,
                        }
                    } else {
                        chat_future.await
                    }
                }
            }
        }
    } else {
        // Non-streaming path: wrap with optional per-step timeout from
        // pacing config to catch hung model responses.
        let dispatcher = ProviderDispatch::from_ref(active_model_provider);
        let chat_future = dispatcher.chat(
            ChatRequest {
                messages: prepared_messages,
                tools: request_tools,
                thinking: zeroclaw_api::NATIVE_THINKING_OVERRIDE
                    .try_with(Clone::clone)
                    .ok()
                    .flatten(),
            },
            active_model,
            ctx.temperature,
        );

        match ctx.pacing.step_timeout_secs {
            Some(step_secs) if step_secs > 0 => {
                let step_timeout = Duration::from_secs(step_secs);
                if let Some(token) = ctx.cancellation_token {
                    tokio::select! {
                        () = token.cancelled() => return Err(ToolLoopCancelled.into()),
                        result = tokio::time::timeout(step_timeout, chat_future) => {
                            match result {
                                Ok(inner) => inner,
                                Err(_) => anyhow::bail!(
                                    "LLM inference step timed out after {step_secs}s (step_timeout_secs)"
                                ),
                            }
                        },
                    }
                } else {
                    match tokio::time::timeout(step_timeout, chat_future).await {
                        Ok(inner) => inner,
                        Err(_) => anyhow::bail!(
                            "LLM inference step timed out after {step_secs}s (step_timeout_secs)"
                        ),
                    }
                }
            }
            _ => {
                if let Some(token) = ctx.cancellation_token {
                    tokio::select! {
                        () = token.cancelled() => return Err(ToolLoopCancelled.into()),
                        result = chat_future => result,
                    }
                } else {
                    chat_future.await
                }
            }
        }
    };

    Ok(ProviderCallOutcome {
        chat_result,
        stop_reason,
        streamed_live_deltas,
        streamed_protocol_suppressed,
        streamed_visible_text,
    })
}

#[cfg(test)]
mod stream_failure_tests {
    use super::super::context::TurnCtx;
    use super::super::knobs::{LoopKnobs, StreamFailureBehavior};
    use super::super::outcome::{StreamInterruptedAfterOutput, is_tool_loop_cancelled};
    use super::call_provider;
    use crate::observability::NoopObserver;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio_util::sync::CancellationToken;
    use zeroclaw_api::attribution::{Attributable, ModelProviderKind, ProviderKind, Role};
    use zeroclaw_api::{StopReason, agent::TurnEvent};
    use zeroclaw_config::schema::PacingConfig;
    use zeroclaw_providers::traits::{
        StreamChunk, StreamError, StreamEvent, StreamOptions, StreamResult,
    };
    use zeroclaw_providers::{ChatMessage, ChatRequest, ChatResponse, ModelProvider};

    #[derive(Clone, Copy)]
    enum StreamScenario {
        CompleteContentFiltered,
        InputCapacity,
        FailBeforeOutput,
        FailAfterReasoning,
        WaitForCancellation,
        FailAfterOutput,
    }

    struct ScriptedStreamProvider {
        chat_calls: AtomicUsize,
        stream_scenario: StreamScenario,
    }

    #[async_trait]
    impl ModelProvider for ScriptedStreamProvider {
        async fn chat_with_system(
            &self,
            _system_prompt: Option<&str>,
            _message: &str,
            _model: &str,
            _temperature: Option<f64>,
        ) -> anyhow::Result<String> {
            anyhow::bail!("chat_with_system should not be called")
        }

        async fn chat(
            &self,
            _request: ChatRequest<'_>,
            _model: &str,
            _temperature: Option<f64>,
        ) -> anyhow::Result<ChatResponse> {
            self.chat_calls.fetch_add(1, Ordering::SeqCst);
            Ok(ChatResponse {
                text: Some("fallback response".to_string()),
                tool_calls: Vec::new(),
                usage: None,
                reasoning_content: None,
            })
        }

        fn supports_streaming(&self) -> bool {
            true
        }

        fn stream_chat(
            &self,
            _request: ChatRequest<'_>,
            _model: &str,
            _temperature: Option<f64>,
            _options: StreamOptions,
        ) -> futures_util::stream::BoxStream<'static, StreamResult<StreamEvent>> {
            match self.stream_scenario {
                StreamScenario::CompleteContentFiltered => {
                    Box::pin(futures_util::stream::iter(vec![Ok(StreamEvent::Final {
                        stop: StopReason::ContentFiltered,
                    })]))
                }
                StreamScenario::InputCapacity => Box::pin(futures_util::stream::iter(vec![Err(
                    StreamError::InputCapacity("over budget".to_string()),
                )])),
                StreamScenario::FailBeforeOutput => {
                    Box::pin(futures_util::stream::iter(vec![Err(
                        StreamError::ModelProvider("stream failed".to_string()),
                    )]))
                }
                StreamScenario::FailAfterReasoning => Box::pin(futures_util::stream::iter(vec![
                    Ok(StreamEvent::TextDelta(StreamChunk::reasoning("checking"))),
                    Err(StreamError::ModelProvider("stream failed".to_string())),
                ])),
                StreamScenario::WaitForCancellation => Box::pin(futures_util::stream::pending()),
                StreamScenario::FailAfterOutput => Box::pin(futures_util::stream::iter(vec![
                    Ok(StreamEvent::TextDelta(StreamChunk::delta("partial"))),
                    Err(StreamError::ModelProvider("stream failed".to_string())),
                ])),
            }
        }
    }

    #[tokio::test]
    async fn successful_stream_preserves_content_filtered_stop_reason() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::CompleteContentFiltered,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let ctx = test_ctx(&observer, &pacing);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            StreamFailureBehavior::ReturnError,
            0,
        )
        .await
        .expect("provider dispatch should complete");

        assert!(outcome.chat_result.is_ok());
        assert_eq!(outcome.stop_reason, StopReason::ContentFiltered);
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 0);
    }

    impl Attributable for ScriptedStreamProvider {
        fn role(&self) -> Role {
            Role::Provider(ProviderKind::Model(ModelProviderKind::Custom))
        }

        fn alias(&self) -> &str {
            "failing-stream-provider"
        }
    }

    fn test_ctx<'a>(observer: &'a NoopObserver, pacing: &'a PacingConfig) -> TurnCtx<'a> {
        TurnCtx {
            observer,
            provider_name: "test-provider",
            model: "test-model",
            temperature: None,
            approval: None,
            channel_name: "test",
            channel_reply_target: None,
            cancellation_token: None,
            on_delta: None,
            event_tx: None,
            hooks: None,
            dedup_exempt_tools: &[],
            pacing,
            strict_tool_parsing: false,
            channel: None,
            turn_id: "stream-failure-test",
            agent_alias: None,
            parent_agent_alias: None,
        }
    }

    #[tokio::test]
    async fn default_behavior_falls_back_to_non_streaming_chat() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::FailBeforeOutput,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let ctx = test_ctx(&observer, &pacing);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            LoopKnobs::default().stream_failure_behavior,
            0,
        )
        .await
        .expect("provider dispatch should complete");

        let response = outcome
            .chat_result
            .expect("default behavior should use the non-streaming response");
        assert_eq!(response.text.as_deref(), Some("fallback response"));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn default_behavior_falls_back_after_reasoning_only_output() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::FailAfterReasoning,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(2);
        let mut ctx = test_ctx(&observer, &pacing);
        ctx.event_tx = Some(&event_tx);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            LoopKnobs::default().stream_failure_behavior,
            0,
        )
        .await
        .expect("provider dispatch should complete");

        let response = outcome.chat_result.expect("fallback response");
        assert_eq!(response.text.as_deref(), Some("fallback response"));
        assert!(matches!(
            event_rx.try_recv(),
            Ok(TurnEvent::Thinking { delta }) if delta == "checking"
        ));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn local_capacity_survives_stream_consumption_without_a_fallback_request() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::InputCapacity,
        };
        let outcome = call_provider(
            &test_ctx(&NoopObserver, &PacingConfig::default()),
            &provider,
            "test-model",
            &[ChatMessage::user("hello")],
            None,
            true,
            StreamFailureBehavior::FallbackToNonStreaming,
            0,
        )
        .await
        .unwrap();
        assert!(super::is_input_capacity(&outcome.chat_result.unwrap_err()));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn return_error_behavior_does_not_issue_non_streaming_request() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::FailBeforeOutput,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let ctx = test_ctx(&observer, &pacing);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            StreamFailureBehavior::ReturnError,
            0,
        )
        .await
        .expect("provider dispatch should surface the stream result");

        let error = outcome
            .chat_result
            .expect_err("stream error should be returned without fallback");
        assert_eq!(
            error.to_string(),
            "model_provider stream error: ModelProvider error: stream failed"
        );
        assert!(matches!(
            error.downcast_ref::<StreamError>(),
            Some(StreamError::ModelProvider(message)) if message == "stream failed"
        ));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn return_error_behavior_preserves_stream_cancellation() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::WaitForCancellation,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let cancellation_token = CancellationToken::new();
        cancellation_token.cancel();
        let mut ctx = test_ctx(&observer, &pacing);
        ctx.cancellation_token = Some(&cancellation_token);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            StreamFailureBehavior::ReturnError,
            0,
        )
        .await
        .expect("provider dispatch should surface cancellation");

        let error = outcome
            .chat_result
            .expect_err("cancelled stream should return cancellation");
        assert!(is_tool_loop_cancelled(&error));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn return_error_behavior_preserves_interruption_after_visible_output() {
        let provider = ScriptedStreamProvider {
            chat_calls: AtomicUsize::new(0),
            stream_scenario: StreamScenario::FailAfterOutput,
        };
        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(2);
        let mut ctx = test_ctx(&observer, &pacing);
        ctx.event_tx = Some(&event_tx);
        let messages = [ChatMessage::user("hello")];

        let outcome = call_provider(
            &ctx,
            &provider,
            "test-model",
            &messages,
            None,
            true,
            StreamFailureBehavior::ReturnError,
            0,
        )
        .await
        .expect("provider dispatch should surface stream interruption");

        let error = outcome
            .chat_result
            .expect_err("post-output stream failure should return interruption");
        let interruption = error
            .downcast_ref::<StreamInterruptedAfterOutput>()
            .expect("visible output should preserve the structured interruption");
        assert_eq!(interruption.partial_text, "partial");
        assert!(matches!(
            event_rx.try_recv(),
            Ok(TurnEvent::Chunk { delta }) if delta == "partial"
        ));
        assert_eq!(provider.chat_calls.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod payload_capture_tests {
    use super::super::context::TurnCtx;
    use super::announce_llm_request;
    use crate::observability::NoopObserver;
    use async_trait::async_trait;
    use zeroclaw_api::attribution::{Attributable, ModelProviderKind, ProviderKind, Role};
    use zeroclaw_config::schema::PacingConfig;
    use zeroclaw_log::LogConfig;
    use zeroclaw_providers::{ChatMessage, ModelProvider};

    /// Minimal provider stub. Only `chat_with_system` is required by
    /// `ModelProvider`; `announce_llm_request` never calls it (it only opens
    /// `attribution_span!` over the provider), so a trivial reply is fine.
    struct StubProvider;

    #[async_trait]
    impl ModelProvider for StubProvider {
        async fn chat_with_system(
            &self,
            _system_prompt: Option<&str>,
            _message: &str,
            _model: &str,
            _temperature: Option<f64>,
        ) -> anyhow::Result<String> {
            Ok(String::new())
        }
    }

    impl Attributable for StubProvider {
        fn role(&self) -> Role {
            Role::Provider(ProviderKind::Model(ModelProviderKind::Custom))
        }
        fn alias(&self) -> &str {
            "stub-provider"
        }
    }

    fn test_ctx<'a>(observer: &'a NoopObserver, pacing: &'a PacingConfig) -> TurnCtx<'a> {
        TurnCtx {
            parent_agent_alias: None,
            observer,
            provider_name: "stub",
            model: "stub-model",
            temperature: None,
            approval: None,
            channel_name: "test",
            channel_reply_target: None,
            cancellation_token: None,
            on_delta: None,
            event_tx: None,
            hooks: None,
            dedup_exempt_tools: &[],
            pacing,
            strict_tool_parsing: false,
            channel: None,
            agent_alias: None,
            turn_id: "trace-req-test",
        }
    }

    async fn next_llm_request(
        rx: &mut tokio::sync::broadcast::Receiver<serde_json::Value>,
    ) -> serde_json::Value {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let step = remaining.min(std::time::Duration::from_millis(50));
            match tokio::time::timeout(step, rx.recv()).await {
                Ok(Ok(value)) => {
                    let ours = value
                        .get("attributes")
                        .and_then(|a| a.get("trace_id"))
                        .and_then(|v| v.as_str())
                        == Some("trace-req-test");
                    if ours && value.get("message").and_then(|v| v.as_str()) == Some("llm_request")
                    {
                        return value;
                    }
                }
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => {}
                Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                Err(_elapsed) => {}
            }
        }
        panic!("did not observe an llm_request broadcast record within the deadline");
    }

    fn install_writer(payload_mode: &str) {
        let cfg = LogConfig {
            log_llm_request_payload: payload_mode.into(),
            log_tool_io_truncate_bytes: 40,
            log_persistence: "none".into(),
            ..LogConfig::default()
        };
        zeroclaw_log::init_from_config(&cfg, std::path::Path::new("/"));
    }

    // The raw credential embedded in one message. The rendering-layer scrubber
    // (`redact::scrub_credentials`) matches the `api_key: <value>` pattern and
    // redacts the value, preserving only its first 4 chars. The unique secret
    // tail below must NOT survive into the captured payload.
    const SECRET_TAIL: &str = "ABCDEF1234567890SECRET";

    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn llm_request_payload_redacts_truncates_and_off_omits() {
        // Serialize against writer::tests and the broadcast-hook tests for the
        // whole test: we drive `record!` -> LogCaptureLayer -> broadcast hook,
        // and a parallel `clear_broadcast_hook` would otherwise drop our event.
        let _writer_guard = zeroclaw_log::__private_test_writer_lock();
        let _hook_guard = zeroclaw_log::__private_test_hook_lock();

        zeroclaw_log::try_install_capture_subscriber();
        let mut rx = zeroclaw_log::subscribe_or_install();

        let observer = NoopObserver;
        let pacing = PacingConfig::default();
        let provider = StubProvider;
        let history = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user(format!("deploy with api_key: sk-{SECRET_TAIL} please")),
        ];

        // ---- ON: redacted + truncate cap 40 ----
        install_writer("redacted");
        while rx.try_recv().is_ok() {}

        let ctx = test_ctx(&observer, &pacing);
        let _ = announce_llm_request(&ctx, &history, &provider, "stub", "stub-model", 0).await;
        let on_record = next_llm_request(&mut rx).await;

        let attrs = on_record
            .get("attributes")
            .expect("llm_request record carries attributes");
        let request_messages = attrs
            .get("request_messages")
            .and_then(|v| v.as_str())
            .expect("request_messages present and a String when capture is on");
        assert!(
            !request_messages.contains(SECRET_TAIL),
            "captured payload must not contain the raw secret; got: {request_messages}"
        );
        assert_eq!(
            attrs
                .get("request_messages_truncated")
                .and_then(|v| v.as_bool()),
            Some(true),
            "payload exceeds the 40-byte cap so it must be flagged truncated"
        );
        let original_bytes = attrs
            .get("request_messages_original_bytes")
            .and_then(|v| v.as_u64())
            .expect("request_messages_original_bytes is a number");
        assert!(
            original_bytes > 40,
            "original payload byte length must exceed the cap; got {original_bytes}"
        );
        assert!(
            attrs.get("messages_count").is_some(),
            "messages_count is always present"
        );

        // ---- OFF: payload omitted entirely ----
        install_writer("off");
        while rx.try_recv().is_ok() {}

        let ctx = test_ctx(&observer, &pacing);
        let _ = announce_llm_request(&ctx, &history, &provider, "stub", "stub-model", 0).await;
        let off_record = next_llm_request(&mut rx).await;

        let off_attrs = off_record
            .get("attributes")
            .expect("llm_request record carries attributes");
        assert!(
            off_attrs.get("request_messages").is_none(),
            "request_messages must be absent when the policy is off"
        );
        assert!(
            off_attrs.get("request_messages_truncated").is_none(),
            "no truncation metadata when capture is off"
        );
        assert!(
            off_attrs.get("messages_count").is_some(),
            "messages_count is present regardless of payload policy"
        );

        zeroclaw_log::clear_broadcast_hook();
    }
}
