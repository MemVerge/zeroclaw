use super::*;
use axum::{Json, Router, extract::State, response::IntoResponse, routing::post};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::net::TcpListener;

const OPAQUE: &str = "enc_opaque_reasoning_payload";

type Captured = Arc<Mutex<Vec<Value>>>;

fn output() -> Vec<Value> {
    vec![
        json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":OPAQUE}),
        json!({"type":"function_call","id":"fc_1","call_id":"call_a","name":"lookup","arguments":"{}"}),
        json!({"type":"function_call","id":"fc_2","call_id":"call_b","name":"lookup","arguments":"{}"}),
    ]
}

fn tools() -> Vec<ToolSpec> {
    vec![ToolSpec::new("lookup", "Lookup", json!({"type":"object"}))]
}

fn assistant_message(calls: &[ProviderToolCall], replay: &str) -> ChatMessage {
    ChatMessage::assistant(
        json!({"content": null, "tool_calls": calls, "reasoning_content": replay}).to_string(),
    )
}

fn tool_results(calls: &[ProviderToolCall]) -> Vec<ChatMessage> {
    calls
        .iter()
        .map(|call| {
            ChatMessage::tool(
                json!({"tool_call_id": call.id, "content": format!("result-{}", call.id)})
                    .to_string(),
            )
        })
        .collect()
}

fn replay_envelope() -> String {
    crate::openai_codex::encode_responses_history_items(&output(), true).unwrap()
}

fn assert_replayed_request(body: &Value) {
    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    let input = body["input"].as_array().expect("input items");
    assert_eq!(input.len(), 6);
    assert_eq!(input[0]["role"], "user");
    assert_eq!(input[1]["type"], "reasoning");
    assert_eq!(input[1]["encrypted_content"], OPAQUE);
    assert_eq!(
        input
            .iter()
            .filter(|item| item["type"] == "reasoning")
            .count(),
        1
    );
    for (index, call_id) in ["call_a", "call_b"].into_iter().enumerate() {
        assert_eq!(input[2 + index]["type"], "function_call");
        assert_eq!(input[2 + index]["call_id"], call_id);
        assert_eq!(input[4 + index]["type"], "function_call_output");
        assert_eq!(input[4 + index]["call_id"], call_id);
    }
}

fn provider(api_url: &str) -> OpenAiResponsesModelProvider {
    OpenAiResponsesModelProvider::builder("test")
        .api_url(api_url)
        .credential(Some("test-key"))
        .store(Some(false))
        .build()
}

async fn serve(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = zeroclaw_spawn::spawn!(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), handle)
}

async fn two_rounds_non_streaming_handler(
    State(captured): State<Captured>,
    Json(body): Json<Value>,
) -> Json<Value> {
    captured.lock().push(body);
    Json(json!({"status": "completed", "output": output()}))
}

#[tokio::test]
async fn responses_replay_survives_two_non_streaming_tool_rounds() {
    let captured: Captured = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/responses", post(two_rounds_non_streaming_handler))
        .with_state(captured.clone());
    let (url, server) = serve(app).await;
    let provider = provider(&url);
    let tools = tools();
    let first = [ChatMessage::user("lookup")];

    let first_response = provider
        .chat(
            ProviderChatRequest {
                messages: &first,
                tools: Some(tools.as_slice()),
                thinking: None,
            },
            "test",
            None,
        )
        .await
        .unwrap();
    assert_eq!(first_response.text, None);
    assert_eq!(
        first_response.reasoning_content.as_deref(),
        Some(replay_envelope().as_str())
    );
    let calls = first_response.tool_calls;
    assert_eq!(
        calls
            .iter()
            .map(|call| call.id.as_str())
            .collect::<Vec<_>>(),
        ["call_a", "call_b"]
    );
    let replay = first_response.reasoning_content.unwrap();

    let mut second = vec![
        ChatMessage::user("lookup"),
        assistant_message(&calls, &replay),
    ];
    second.extend(tool_results(&calls));
    provider
        .chat(
            ProviderChatRequest {
                messages: &second,
                tools: Some(tools.as_slice()),
                thinking: None,
            },
            "test",
            None,
        )
        .await
        .unwrap();
    server.abort();

    let bodies = captured.lock();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(bodies[0]["input"].as_array().unwrap().len(), 1);
    assert_replayed_request(&bodies[1]);
}

async fn streaming_handler(
    State(captured): State<Captured>,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    captured.lock().push(body);
    let response = json!({"status": "completed", "output": output()});
    let events = [
        json!({"type": "response.output_item.done", "item": output()[0]}),
        json!({"type": "response.completed", "response": response}),
        json!({"type": "response.done", "response": response}),
    ];
    let data = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>();
    ([("content-type", "text/event-stream")], data)
}

async fn drain_stream(
    provider: &OpenAiResponsesModelProvider,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
) -> Vec<StreamEvent> {
    let mut stream = provider.stream_chat(
        ProviderChatRequest {
            messages,
            tools: Some(tools),
            thinking: None,
        },
        "test",
        None,
        StreamOptions::new(true),
    );
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }
    events
}

#[tokio::test]
async fn responses_streaming_replays_once_before_final_across_two_rounds() {
    let captured: Captured = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/responses", post(streaming_handler))
        .with_state(captured.clone());
    let (url, server) = serve(app).await;
    let provider = provider(&url);
    let tools = tools();
    let first = [ChatMessage::user("lookup")];

    let events = drain_stream(&provider, &first, &tools).await;
    let replays = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ReasoningContent(content) => Some(content.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(replays.len(), 1);
    assert_eq!(replays[0], replay_envelope());
    let reasoning_at = events
        .iter()
        .position(|event| matches!(event, StreamEvent::ReasoningContent(_)))
        .unwrap();
    let final_at = events
        .iter()
        .position(|event| matches!(event, StreamEvent::Final { .. }))
        .unwrap();
    assert!(reasoning_at < final_at);
    for event in &events {
        if let StreamEvent::TextDelta(chunk) = event {
            let visible = format!(
                "{}{}",
                chunk.delta,
                chunk.reasoning.as_deref().unwrap_or_default()
            );
            assert!(
                !visible.contains(OPAQUE),
                "opaque reasoning leaked: {visible}"
            );
        }
    }
    let calls = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 2);

    let mut second = vec![
        ChatMessage::user("lookup"),
        assistant_message(&calls, &replays[0]),
    ];
    second.extend(tool_results(&calls));
    let second_events = drain_stream(&provider, &second, &tools).await;
    assert_eq!(
        second_events
            .iter()
            .filter(|event| matches!(event, StreamEvent::ReasoningContent(_)))
            .count(),
        1
    );
    server.abort();

    let bodies = captured.lock();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["stream"], true);
    assert_eq!(bodies[0]["include"], json!(["reasoning.encrypted_content"]));
    assert_replayed_request(&bodies[1]);
}

#[test]
fn missing_or_mismatched_reasoning_keeps_ordinary_tool_calls() {
    let items = output();
    let body: ResponsesApiBody = serde_json::from_value(json!({"output": &items})).unwrap();
    let calls = extract_responses_api_tool_calls(&body);
    assert!(responses_replay(&items, &calls).is_some());

    assert!(responses_replay(&items[..2], &calls).is_none());
    let mut unencrypted = items.clone();
    unencrypted[0]["encrypted_content"] = Value::Null;
    assert!(responses_replay(&unencrypted, &calls).is_none());

    let mut mismatched = calls.clone();
    mismatched[1].id = "call_other".into();
    assert!(responses_replay(&items, &mismatched).is_none());
    assert_eq!(
        calls
            .iter()
            .map(|call| call.id.as_str())
            .collect::<Vec<_>>(),
        ["call_a", "call_b"]
    );

    assert_eq!(
        replay_include(Some(false), true),
        Some(["reasoning.encrypted_content"])
    );
    assert_eq!(replay_include(Some(true), true), None);
    assert_eq!(replay_include(Some(false), false), None);
}
