//! ZeroClaw API layer — trait definitions and shared types.

pub mod agent;
pub mod attribution;
pub mod channel;
pub mod elicitation;
pub mod graceful_stop;
pub mod hook;
pub mod ingress;
pub mod jsonrpc;
pub mod media;
pub mod memory_traits;
pub mod model_provider;
pub mod observability_traits;
pub mod peripherals_traits;
pub mod plan;
pub mod platform;
pub mod principal;
pub mod runtime_status;
pub mod runtime_traits;
pub mod schema;
pub mod session_keys;
pub mod stop_reason;
pub mod tool;
pub mod vad;

pub use graceful_stop::{GracefulStopReason, GracefulStopSignal};
pub use model_provider::{
    MEMBOX_PROMPT_CACHE_BOUNDARY_PREFIX, has_membox_prompt_cache_boundary,
    strip_membox_prompt_cache_boundary,
};
pub use stop_reason::StopReason;

tokio::task_local! {
    /// Current thread/sender ID for per-sender rate limiting.
    /// Set by the agent loop, read by SecurityPolicy.
    pub static TOOL_LOOP_THREAD_ID: Option<String>;

    /// Override for tool choice mode, set by the agent loop.
    /// Read by model_providers that support native tool calling.
    pub static TOOL_CHOICE_OVERRIDE: Option<String>;

    /// Session key for the currently active session.
    /// Scoped by gateway and channel turns, read by SessionsCurrentTool.
    pub static TOOL_LOOP_SESSION_KEY: Option<String>;

    /// Native extended thinking parameters, set by the outer orchestration
    /// functions and read by `run_tool_call_loop` when building `ChatRequest`.
    pub static NATIVE_THINKING_OVERRIDE: Option<crate::model_provider::NativeThinkingParams>;

    /// Host-requested graceful wrap-up. Distinct from the loop cancellation
    /// token: when set, the runtime stops dispatching calls that have not
    /// started yet (the next sequential sibling, or the unstarted calls after
    /// an asynchronous preparation step) and then issues one `tools=None`
    /// completion. Calls already launched in parallel are allowed to finish,
    /// and a wave admitted with the stop already pending (for example a host
    /// budget wrap-up raised while the response streamed) runs before the
    /// tools-free completion. See
    /// [`graceful_stop`](crate::graceful_stop) for the full contract.
    pub static GRACEFUL_STOP: Option<std::sync::Arc<crate::graceful_stop::GracefulStopSignal>>;
}
