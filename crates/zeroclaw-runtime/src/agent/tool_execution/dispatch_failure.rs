//! On-demand stream projection of the dispatch outcome, not execution state.
use super::{ToolExecutionOutcome, TurnEvent, scrub_credentials};
use tokio::sync::mpsc::Sender;

pub(super) struct RejectedDispatch<'a> {
    pub name: &'a str,
    pub id: Option<&'a str>,
}

pub(super) async fn report_dispatch_failure(
    sender: Option<&Sender<TurnEvent>>,
    request: RejectedDispatch<'_>,
    outcome: ToolExecutionOutcome,
) -> ToolExecutionOutcome {
    if let Some(sender) = sender {
        let event = TurnEvent::ToolDispatchFailed {
            id: request.id.map(str::to_owned),
            name: scrub_credentials(request.name),
            error: scrub_credentials(outcome.error_reason.as_deref().unwrap_or(&outcome.output)),
        };
        if sender.send(event).await.is_err() {
            report_closed_receiver();
        }
    }
    outcome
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
