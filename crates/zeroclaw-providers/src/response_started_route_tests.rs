//! Route-level checks for the opt-in response-started liveness event.

use crate::anthropic::AnthropicModelProvider;
use crate::compatible::OpenAiCompatibleModelProvider;
use crate::openai::OpenAiResponsesModelProvider;
use crate::traits::{ChatMessage, ChatRequest, ModelProvider, StreamEvent, StreamOptions};
use futures_util::StreamExt;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const OK_THEN_SILENCE: &str = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n";
const SERVER_ERROR: &str = "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}";

/// Answers every connection with `reply`, then holds the connection open.
async fn serve(reply: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let address = listener.local_addr().expect("loopback address");
    zeroclaw_spawn::spawn!(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            zeroclaw_spawn::spawn!(async move {
                let mut request = [0_u8; 16 * 1024];
                let request_read = socket.read(&mut request).await.is_ok();
                if request_read && socket.write_all(reply.as_bytes()).await.is_ok() {
                    std::future::pending::<()>().await;
                }
            });
        }
    });
    format!("http://{address}")
}

#[derive(Clone, Copy)]
enum Route {
    Compatible,
    Responses,
    Anthropic,
}

const ROUTES: [Route; 3] = [Route::Compatible, Route::Responses, Route::Anthropic];

fn provider(route: Route, base: &str, liveness: bool) -> Box<dyn ModelProvider> {
    match route {
        Route::Compatible => {
            let builder = OpenAiCompatibleModelProvider::builder("test")
                .display_name("Test")
                .base_url(&format!("{base}/v1"))
                .auth_style(crate::compatible::AuthStyle::Bearer)
                .credential(Some("key"));
            let builder = if liveness {
                builder.response_started_liveness()
            } else {
                builder
            };
            Box::new(builder.build())
        }
        Route::Responses => {
            let builder = OpenAiResponsesModelProvider::builder("test")
                .api_url(&format!("{base}/v1/responses"))
                .credential(Some("key"));
            let builder = if liveness {
                builder.response_started_liveness()
            } else {
                builder
            };
            Box::new(builder.build())
        }
        Route::Anthropic => {
            let builder = AnthropicModelProvider::builder("test")
                .base_url(base)
                .credential(Some("key"));
            let builder = if liveness {
                builder.response_started_liveness()
            } else {
                builder
            };
            Box::new(builder.build())
        }
    }
}

/// The first stream item, or `None` when nothing arrives within two seconds.
async fn first_item(
    route: Route,
    reply: &'static str,
    liveness: bool,
) -> Option<Result<StreamEvent, String>> {
    let base = serve(reply).await;
    let provider = provider(route, &base, liveness);
    let messages = [ChatMessage::user("hello")];
    let request = ChatRequest {
        messages: &messages,
        tools: None,
        thinking: None,
    };
    let mut stream = provider.stream_chat(request, "test-model", None, StreamOptions::new(true));
    tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .ok()
        .flatten()
        .map(|item| item.map_err(|error| error.to_string()))
}

fn is_liveness(item: &Option<Result<StreamEvent, String>>) -> bool {
    matches!(item, Some(Ok(StreamEvent::TextDelta(chunk))) if chunk.delta.is_empty() && !chunk.is_final)
}

#[tokio::test]
async fn an_error_status_is_reported_without_a_liveness_event() {
    for route in ROUTES {
        let item = first_item(route, SERVER_ERROR, true).await;

        assert!(
            matches!(item, Some(Err(_))),
            "expected an error first, got {item:?}"
        );
    }
}

#[tokio::test]
async fn a_successful_status_sends_liveness_when_enabled() {
    for route in ROUTES {
        let item = first_item(route, OK_THEN_SILENCE, true).await;

        assert!(
            is_liveness(&item),
            "expected the liveness delta, got {item:?}"
        );
    }
}

#[tokio::test]
async fn without_the_flag_nothing_is_sent_before_the_body() {
    for route in ROUTES {
        let item = first_item(route, OK_THEN_SILENCE, false).await;

        assert!(item.is_none(), "expected silence, got {item:?}");
    }
}
