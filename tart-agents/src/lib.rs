//! The *tart* agent harness.

#![warn(missing_docs)]

mod agent;
mod agents;
mod debug;
mod errors;
mod history;
mod image;
mod progress;
pub mod prompts;
pub mod session;
mod tools;
pub mod usage;

mod backends;

#[cfg(target_os = "macos")]
pub mod chatgpt;

#[cfg(target_os = "macos")]
pub use yaps as sandbox;

pub use history::Transcript;
pub use image::ImageAttachment;
pub use progress::Progress;
pub use session::{CHAT_PROJECT, SESSIONS_ROOT, Session};

pub use agent::{Agent, ChatMode, TurnHandle};
pub use agents::{AGENT_TOOL, AgentId, Agents, MAIN, MAX_SUBAGENTS, Outcome};

pub use tools::{CONTENT_CAP, CancelToken, bounded, manual_command};

/// Most model rounds one generation may take before giving up.
///
/// Read from the `TART_MAX_TOOL_ROUNDS` environment variable when it holds a positive
/// integer, [`DEFAULT_MAX_TOOL_ROUNDS`] otherwise. Smaller values help prevent looping
/// but may prematurely end a turn in extended agentic work.
#[inline]
pub fn max_tool_rounds() -> usize {
    std::env::var("TART_MAX_TOOL_ROUNDS")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .filter(|&rounds| rounds > 0)
        .unwrap_or(DEFAULT_MAX_TOOL_ROUNDS)
}

/// Recover the content of a mutex, poisoned or otherwise.
#[inline]
pub(crate) fn locked<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The round cap when `TART_MAX_TOOL_ROUNDS` is unset or invalid.
pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 4096;

/// How hard the model reasons, as the Responses provider spells it: the
/// `async-openai` vocabulary, re-exported so callers need no direct dependency
/// of their own.
pub use backends::ReasoningEffort;
pub use backends::openai_responses::Provider;
