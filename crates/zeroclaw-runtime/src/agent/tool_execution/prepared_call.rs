//! Request identity and execution correlation have different lifetimes.
use super::ParsedToolCall;

pub(crate) struct PreparedToolCall {
    pub(crate) name: String,
    pub(crate) arguments: serde_json::Value,
    correlation: CallCorrelation,
}

/// Store a native ID once, or create an execution-only ID for an id-less request.
enum CallCorrelation {
    Native(String),
    Generated(String),
}

impl PreparedToolCall {
    pub(crate) fn new(request: ParsedToolCall) -> Self {
        let correlation = match request.tool_call_id {
            Some(id) => CallCorrelation::Native(id),
            None => CallCorrelation::Generated(uuid::Uuid::new_v4().to_string()),
        };
        Self {
            name: request.name,
            arguments: request.arguments,
            correlation,
        }
    }

    pub(crate) fn native_id(&self) -> Option<&str> {
        match &self.correlation {
            CallCorrelation::Native(id) => Some(id),
            CallCorrelation::Generated(_) => None,
        }
    }

    pub(crate) fn event_id(&self) -> &str {
        match &self.correlation {
            CallCorrelation::Native(id) | CallCorrelation::Generated(id) => id,
        }
    }

    /// Preserve the existing execution/history correlation without overwriting
    /// the request identity consumed by rejected-dispatch events.
    pub(crate) fn execution_call(&self) -> ParsedToolCall {
        ParsedToolCall {
            name: self.name.clone(),
            arguments: self.arguments.clone(),
            tool_call_id: Some(self.event_id().to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: Option<&str>) -> ParsedToolCall {
        ParsedToolCall {
            name: "available".into(),
            arguments: serde_json::json!({}),
            tool_call_id: id.map(str::to_owned),
        }
    }

    #[test]
    fn idless_request_stays_idless_after_minting_execution_correlation() {
        let prepared = PreparedToolCall::new(request(None));

        assert!(prepared.native_id().is_none());
        assert!(!prepared.event_id().is_empty());
    }

    #[test]
    fn native_id_is_reused_for_execution_correlation() {
        let prepared = PreparedToolCall::new(request(Some("native-1")));

        assert_eq!(prepared.event_id(), "native-1");
        assert_eq!(prepared.native_id(), Some("native-1"));
    }

    #[test]
    fn execution_projection_reuses_one_id_without_mutating_the_request() {
        let prepared = PreparedToolCall::new(request(None));
        let execution = prepared.execution_call();

        assert_eq!(execution.tool_call_id.as_deref(), Some(prepared.event_id()));
        assert_eq!(
            prepared.execution_call().tool_call_id,
            execution.tool_call_id
        );
        assert!(prepared.native_id().is_none());
    }
}
