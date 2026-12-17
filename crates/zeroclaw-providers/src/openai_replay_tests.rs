use super::*;
use axum::{Json, Router, response::IntoResponse, routing::post};
use serde_json::{Value, json};

fn output() -> Vec<Value> {
    vec![
        json!({"type":"reasoning","id":"rs_1","encrypted_content":"opaque","summary":[]}),
        json!({"type":"function_call","id":"fc_1","call_id":"a","name":"lookup","arguments":"{}"}),
        json!({"type":"function_call","id":"fc_2","call_id":"b","name":"lookup","arguments":"{}"}),
    ]
}

async fn respond(Json(body): Json<Value>) -> axum::response::Response {
    let response = json!({"status":"completed","output":output()});
    if body["stream"] == true {
        let events = [
            json!({"type":"response.output_item.done","item":output()[0]}),
            json!({"type":"response.completed","response":response}),
            json!({"type":"response.done","response":response}),
        ];
        let data = events
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect::<String>();
        ([("content-type", "text/event-stream")], data).into_response()
    } else {
        Json(response).into_response()
    }
}

#[tokio::test]
async fn responses_replay_keeps_order_and_emits_one_opaque_record_per_wave() {
    let app = Router::new().route("/responses", post(respond));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = zeroclaw_spawn::spawn!(async move { axum::serve(listener, app).await.unwrap() });
    let provider = OpenAiResponsesModelProvider::builder("test")
        .api_url(&format!("http://{addr}"))
        .credential(Some("test"))
        .store(Some(false))
        .build();
    let messages = [ChatMessage::user("lookup")];
    let request = || ProviderChatRequest {
        messages: &messages,
        tools: None,
        thinking: None,
    };
    let response = provider.chat(request(), "test", None).await.unwrap();
    let mut stream = provider.stream_chat(request(), "test", None, StreamOptions::new(true));
    let mut opaque = Vec::new();
    let mut calls = Vec::new();
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::ReasoningContent(value) => opaque.push(value),
            StreamEvent::ToolCall(call) => calls.push(call),
            StreamEvent::TextDelta(_) => panic!("opaque output became visible"),
            _ => {}
        }
    }
    server.abort();
    assert_eq!(calls.len(), 2);
    assert_eq!(opaque.len(), 1);
    assert_eq!(response.reasoning_content.as_ref(), opaque.first());
    let history = ChatMessage::assistant(
        json!({
            "content":null, "tool_calls":calls, "reasoning_content":opaque[0]
        })
        .to_string(),
    );
    let (_, input) = build_responses_input(&[history]);
    assert_eq!(input, output());
}

#[test]
fn partial_or_unencrypted_output_keeps_ordinary_calls() {
    let mut items = output();
    let body = serde_json::from_value(json!({"output":items})).unwrap();
    let calls = extract_responses_api_tool_calls(&body);
    assert!(responses_replay(&items[..2], &calls).is_none());
    items[0]["encrypted_content"] = Value::Null;
    assert!(responses_replay(&items, &calls).is_none());
}
