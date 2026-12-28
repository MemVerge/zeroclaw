//! Caller-identified turn boundary for the shared tool loop.
use super::{
    ChatMessage, TrimResult, breadcrumb, estimate_history_tokens, is_system, trim_candidate,
};

/// An overflow cannot be retried without losing work or resending the same input.
/// The provider failure remains in the error chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ActiveTurnOverflow {
    #[error("no earlier turn can be dropped before the protected request")]
    NoEarlierTurn,
    #[error("trimming would not reduce the protected request")]
    NoProgress,
}

/// User rows keep their order when preflight removes orphan tools or coalesces
/// system prompts. Only a committed cut changes the protected user's ordinal.
pub(crate) struct ActiveTurn {
    prior_users: usize,
}

impl ActiveTurn {
    pub(crate) fn new(history: &[ChatMessage], start: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            history.get(start).is_some_and(ChatMessage::is_user),
            "protected turn must start at an input user message (index {start})"
        );
        Ok(Self {
            prior_users: user_count(&history[..start]),
        })
    }

    /// Count removed working-history rows (including any previous notice),
    /// before inserting the new notice. All protected rows form one kept turn.
    pub(crate) fn trim(
        &mut self,
        history: &[ChatMessage],
        budget: usize,
    ) -> Result<TrimResult, ActiveTurnOverflow> {
        let start = history
            .iter()
            .enumerate()
            .filter(|(_, row)| row.is_user())
            .nth(self.prior_users)
            .map(|(index, _)| index)
            .ok_or(ActiveTurnOverflow::NoEarlierTurn)?;
        let before = estimate_history_tokens(history);
        let mut result = trim_candidate(history, budget, before, Some(start))
            .ok_or(ActiveTurnOverflow::NoEarlierTurn)?;
        let leading = history.iter().take_while(|row| is_system(row)).count();
        let first_kept = leading + result.dropped_messages;
        result.history.insert(leading, breadcrumb());
        result.tokens_after = estimate_history_tokens(&result.history);
        // Leading non-user rows disappear at provider preparation time. Their
        // removal alone must not authorize another dispatch.
        let hidden = history[leading..start]
            .iter()
            .take_while(|row| !row.is_user())
            .count();
        let visible = before - estimate_history_tokens(&history[leading..leading + hidden]);
        if result.tokens_after >= visible {
            return Err(ActiveTurnOverflow::NoProgress);
        }
        self.prior_users = 1 + user_count(&history[first_kept..start]);
        Ok(result)
    }
}

fn user_count(rows: &[ChatMessage]) -> usize {
    rows.iter().filter(|row| row.is_user()).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeroclaw_api::model_provider::{MessageContentField, MessageContentSource};

    #[test]
    fn only_an_original_user_index_is_valid() {
        let rows = [
            ChatMessage::system("s"),
            ChatMessage::user("q"),
            ChatMessage::tool("t"),
        ];
        for start in [0, 2, rows.len(), usize::MAX] {
            assert!(ActiveTurn::new(&rows, start).is_err());
        }
        assert!(ActiveTurn::new(&rows, 1).is_ok());
    }

    #[test]
    fn host_user_rows_do_not_authorize_a_retry_without_history() {
        let rows = [ChatMessage::user("question"), ChatMessage::user("feedback")];
        let mut turn = ActiveTurn::new(&rows, 0).unwrap();
        assert!(matches!(
            turn.trim(&rows, 1),
            Err(ActiveTurnOverflow::NoEarlierTurn)
        ));
    }

    #[test]
    fn hidden_rows_and_a_replaced_notice_cannot_count_as_progress() {
        let rows = [
            ChatMessage::system("s"),
            ChatMessage::assistant("hidden".repeat(1000)),
            breadcrumb(),
            ChatMessage::user("question"),
        ];
        let mut turn = ActiveTurn::new(&rows, 3).unwrap();
        assert!(matches!(
            turn.trim(&rows, 1),
            Err(ActiveTurnOverflow::NoProgress)
        ));
    }

    #[test]
    fn existing_notice_and_earlier_turn_are_replaced_without_losing_sources() {
        let source = MessageContentSource {
            source_id: 42,
            field: MessageContentField::Text,
            range: 0..3,
        };
        let rows = [
            breadcrumb(),
            ChatMessage::user("old".repeat(500)),
            ChatMessage {
                content_sources: vec![source.clone()],
                ..ChatMessage::user("ask")
            },
            ChatMessage::user("host"),
        ];
        let mut turn = ActiveTurn::new(&rows, 2).unwrap();
        let kept = turn.trim(&rows, 1).unwrap();
        assert_eq!((kept.dropped_messages, kept.kept_turns), (2, 1));
        assert_eq!(kept.history.len(), 3);
        assert_eq!(kept.history[1].content_sources, [source]);
        assert!(matches!(
            turn.trim(&kept.history, 1),
            Err(ActiveTurnOverflow::NoProgress)
        ));
    }
}
