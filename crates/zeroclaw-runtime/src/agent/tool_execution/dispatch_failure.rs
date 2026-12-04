//! On-demand stream projection of the dispatch outcome, not execution state.
use super::{ToolExecutionOutcome, TurnEvent, scrub_credentials};
use tokio::sync::mpsc::Sender;

pub(crate) struct RejectedDispatch<'a> {
    pub name: &'a str,
    pub id: Option<&'a str>,
}

pub(crate) fn unavailable_tool_reason(name: &str) -> String {
    format!("Tool not available in this turn: {name}")
}

pub(super) async fn report_dispatch_failure(
    sender: Option<&Sender<TurnEvent>>,
    request: RejectedDispatch<'_>,
    outcome: ToolExecutionOutcome,
) -> ToolExecutionOutcome {
    emit_dispatch_failure(
        sender,
        request,
        outcome.error_reason.as_deref().unwrap_or(&outcome.output),
    )
    .await;
    outcome
}

pub(crate) async fn emit_dispatch_failure(
    sender: Option<&Sender<TurnEvent>>,
    request: RejectedDispatch<'_>,
    reason: &str,
) {
    if let Some(sender) = sender {
        let event = TurnEvent::ToolDispatchFailed {
            id: request.id.map(str::to_owned),
            name: scrub_credentials(request.name),
            error: scrub_credentials(reason),
        };
        if sender.send(event).await.is_err() {
            report_closed_receiver();
        }
    }
}

fn report_closed_receiver() {
    ::zeroclaw_log::record!(
        WARN,
        ::zeroclaw_log::Event::new(module_path!(), ::zeroclaw_log::Action::Note)
            .with_category(::zeroclaw_log::EventCategory::Tool)
            .with_outcome(::zeroclaw_log::EventOutcome::Unknown),
        "tool dispatch failure could not be delivered: turn event receiver closed"
    );
}
