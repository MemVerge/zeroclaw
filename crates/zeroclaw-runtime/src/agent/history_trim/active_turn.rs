//! Caller-identified turn boundary for the shared tool loop.
use super::{ChatMessage, TrimResult, trim_for_overflow};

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
    pub(crate) is_context_overflow: fn(&anyhow::Error) -> bool,
}

impl ActiveTurn {
    pub(crate) fn new(
        history: &[ChatMessage],
        start: usize,
        is_context_overflow: fn(&anyhow::Error) -> bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            history.get(start).is_some_and(ChatMessage::is_user),
            "protected turn must start at an input user message (index {start})"
        );
        Ok(Self {
            prior_users: user_count(&history[..start]),
            is_context_overflow,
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
        let result = trim_for_overflow(history, budget, Some(start))?;
        // The protected suffix is intact. A deduplicated notice may have
        // added zero or one rows, so count the resulting prefix directly.
        let retained_start = result.history.len() - (history.len() - start);
        self.prior_users = user_count(&result.history[..retained_start]);
        Ok(result)
    }
}

fn user_count(rows: &[ChatMessage]) -> usize {
    rows.iter().filter(|row| row.is_user()).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::history_trim::breadcrumb;
    use zeroclaw_api::model_provider::{MessageContentField, MessageContentSource};

    #[test]
    fn only_an_original_user_index_is_valid() {
        let rows = [
            ChatMessage::system("s"),
            ChatMessage::user("q"),
            ChatMessage::tool("t"),
        ];
        for start in [0, 2, rows.len(), usize::MAX] {
            assert!(ActiveTurn::new(&rows, start, |_| false).is_err());
        }
        assert!(ActiveTurn::new(&rows, 1, |_| false).is_ok());
    }

    #[test]
    fn host_user_rows_do_not_authorize_a_retry_without_history() {
        let rows = [ChatMessage::user("question"), ChatMessage::user("feedback")];
        let mut turn = ActiveTurn::new(&rows, 0, |_| false).unwrap();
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
        let mut turn = ActiveTurn::new(&rows, 3, |_| false).unwrap();
        assert!(matches!(
            turn.trim(&rows, 1),
            Err(ActiveTurnOverflow::NoProgress)
        ));
    }

    #[test]
    fn a_question_matching_the_notice_stays_protected_when_insertion_is_skipped() {
        let rows = [
            ChatMessage::user("old".repeat(1000)),
            breadcrumb(),
            ChatMessage::user("feedback"),
        ];
        let mut turn = ActiveTurn::new(&rows, 1, |_| false).unwrap();
        let result = turn.trim(&rows, 1).unwrap();
        assert_eq!(result.history.len(), 2);
        assert_eq!(turn.prior_users, 0);
        assert!(matches!(
            turn.trim(&result.history, 1),
            Err(ActiveTurnOverflow::NoEarlierTurn)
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
        let mut turn = ActiveTurn::new(&rows, 2, |_| false).unwrap();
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
