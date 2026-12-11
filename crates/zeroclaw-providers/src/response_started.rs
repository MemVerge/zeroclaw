//! Opt-in "response started" liveness for streaming providers.
//!
//! When enabled, a provider sends one empty, non-final text delta as soon as
//! the model endpoint answers with a successful status, before any SSE body is
//! read. Callers that bound the time to first output (MemBox) can then tell
//! "the endpoint has not answered at all" apart from "the endpoint answered
//! and the model is still working". The runtime ignores empty deltas, so the
//! event is invisible to users.

use crate::traits::{StreamChunk, StreamEvent, StreamResult};
use tokio::sync::mpsc::Sender;

/// The invisible liveness event sent once after successful response headers.
pub fn response_started_event() -> StreamEvent {
    StreamEvent::TextDelta(StreamChunk::delta(String::new()))
}

/// Sends the liveness event when `enabled`. Returns `false` when the receiver
/// is gone, so the caller can stop the stream.
pub(crate) async fn send_response_started(
    tx: &Sender<StreamResult<StreamEvent>>,
    enabled: bool,
) -> bool {
    !enabled || tx.send(Ok(response_started_event())).await.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn disabled_sends_nothing() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        assert!(send_response_started(&tx, false).await);
        drop(tx);
        assert!(rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn enabled_sends_one_empty_non_final_delta() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        assert!(send_response_started(&tx, true).await);
        let event = rx.recv().await.expect("event").expect("ok event");
        let StreamEvent::TextDelta(chunk) = event else {
            panic!("expected a text delta");
        };
        assert!(chunk.delta.is_empty());
        assert!(!chunk.is_final);
    }

    #[tokio::test]
    async fn closed_receiver_reports_false() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        assert!(!send_response_started(&tx, true).await);
    }
}
