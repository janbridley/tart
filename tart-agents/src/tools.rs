#[cfg(target_os = "macos")]
use std::collections::HashSet;
use std::io::Read as _;
use std::io::{self, Seek, Write as _};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::process::{CommandExt, ExitStatusExt as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::Context as _;

use crate::backends::{FunctionToolCall, Tool, ToolResult, tool};
use nix::sys::signal::{Signal, kill, killpg};
use nix::unistd::Pid;

use crate::{Agent, AgentId, Agents, ChatMode, ImageAttachment, Progress, sandbox::Policy};

mod web;

pub(crate) use web::{fetch, search};

/// Number a file's lines under a shared lock.
const READ_PROGRAM: &str = include_str!("data/read.pl");
/// Apply literal replacements under an exclusive lock.
const EDIT_PROGRAM: &str = include_str!("data/edit.pl");

/// The Perl file tools' exit code for a missing file.
const FILE_MISSING: i32 = 3;
/// The Perl file tools' exit code for a directory, FIFO, or other special file.
const FILE_NOT_REGULAR: i32 = 4;
const FILE_IMAGE: i32 = 5;

/// The timeout a bash call runs under when none is requested.
const DEFAULT_BASH_TIMEOUT: Duration = Duration::from_secs(120);

/// The longest timeout a bash call may ask for.
const MAX_BASH_TIMEOUT: Duration = Duration::from_mins(30);

/// The most of any one blob the model is handed, in bytes.
pub const CONTENT_CAP: usize = 64 * 1024;

/// How often a manual command's watchdog wakes to check its cancel token.
const CANCEL_POLL: Duration = Duration::from_millis(100);

/// The front end's control for a running manual command.
#[derive(Clone, Default)]
pub struct CancelToken {
    /// Set by `cancel`, watched by the runner's watchdog.
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// A token for a command nobody has cancelled yet.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel the run this token fronts, if it is still going.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Whether [`CancelToken::cancel`] was called.
    pub(crate) fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// The bash tool; commands execute under the caller's [`Policy`].
#[must_use]
pub(crate) fn bash() -> Tool {
    tool(
        "bash",
        "Run a bash command in a sandbox (writes restricted to granted roots, no network) \
        and return its stdout, with stderr as a separate paragraph below",
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/bash.ts#L565>
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to execute"},
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in milliseconds (max 600000)"
                }
            },
            "required": ["command"]
        }),
    )
}

/// Define the Read tool with a one-based offset and a line-count limit.
#[must_use]
pub(crate) fn read() -> Tool {
    tool(
        "read",
        "Read a file in a sandbox (reads restricted to granted roots). Text is numbered \
        (cat -n style) and can be limited by offset and line count. PNG, JPEG, WebP, \
        and GIF images up to 10 MiB are returned whole; line ranges apply only to text",
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
                "offset": {"type": "integer", "description": "Line number to start reading from, 1-based; omit to start at the top"},
                "limit": {"type": "integer", "description": "Number of lines to read; omit to read to the end"}
            },
            "required": ["file_path"]
        }),
    )
}

/// The edit tool; replacements execute under the caller's [`Policy`].
#[must_use]
pub(crate) fn edit() -> Tool {
    tool(
        "edit",
        "Replace an exact string in an existing file. old_string must match the file exactly, including whitespace and \
        newlines, and occur exactly once unless replace_all is true: include surrounding \
        lines to make it unique. An empty new_string deletes old_string. The file must \
        already exist and be valid UTF-8, so use bash to create files. Prefer this tool \
        over bash for changing existing files",
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "Text to replace; must match exactly and be unique unless replace_all"},
                "new_string": {"type": "string", "description": "Replacement text; empty deletes old_string"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of one unique match"}
            },
            "required": ["file_path", "old_string", "new_string"]
        }),
    )
}

/// The `spawn_agent` tool; only the main agent is offered it.
#[must_use]
pub(crate) fn spawn_agent() -> Tool {
    tool(
        "spawn_agent",
        "Spawn a subagent for a well-scoped task. Returns an id immediately; the subagent \
        runs independently with your tools (minus `spawn_agent` and `check_agent`) and its \
        final message becomes its report, delivered to you as a message when it finishes. \
        `check_agent` can check for it without blocking, but waiting is never required. \
        Only call this tool for a concrete, bounded subtask that can run independently \
        alongside useful local work; otherwise continue locally. Do not spawn subagents \
        unless the user explicitly asks for subagents, delegation, or parallel agent work. \
        At most 8 subagents run or await delivery at once",
        serde_json::json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "The complete task for the subagent: it sees nothing else of this conversation"}
            },
            "required": ["task"]
        }),
    )
}

/// The `check_agent` tool; only the main agent is offered it.
#[must_use]
pub(crate) fn check_agent() -> Tool {
    tool(
        "check_agent",
        "Check one subagent's status without blocking. Returns its report when it has \
        finished (claiming it, so it will not also arrive as a message), or says it is \
        still running: in which case end the turn and let the report arrive on its own \
        instead of polling. Check only when the very next step is blocked on the result and you are unsure whether the agent is making progress.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "The subagent's id, as `spawn_agent` reported it"}
            },
            "required": ["id"]
        }),
    )
}

/// Parse a tool call's arguments as JSON.
fn parse_arguments(arguments: &str) -> anyhow::Result<serde_json::Value> {
    serde_json::from_str(arguments)
        .map_err(|error| anyhow::anyhow!("tool arguments weren't JSON: {error}"))
}

/// A required string field from parsed tool arguments, absent ones reported.
fn string_field(args: &serde_json::Value, tool: &str, name: &str) -> anyhow::Result<String> {
    args[name].as_str().map(str::to_string).ok_or_else(|| {
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/input-validation-model-content.ts#L18>
        anyhow::anyhow!(
            "InputValidationError: {tool} failed due to the following issue:\nThe required \
             parameter `{name}` is missing"
        )
    })
}

/// One parsed bash tool call.
#[derive(Debug)]
struct Bash {
    /// The command to run.
    command: String,
    /// How long the command may run, clamped into the allowed range.
    timeout: Duration,
}

/// Parse a Bash call and bound its timeout to one second through 30 minutes.
fn parse_bash(arguments: &str) -> anyhow::Result<Bash> {
    let args = parse_arguments(arguments)?;
    let requested = args["timeout"].as_f64();
    if requested.is_some_and(|milliseconds| milliseconds < 1000.0) {
        anyhow::bail!("timeout is measured in milliseconds; pass at least 1000");
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the clamp bounds the value to 1-1800 seconds before the cast"
    )]
    let milliseconds = requested
        .unwrap_or(DEFAULT_BASH_TIMEOUT.as_millis() as f64)
        .clamp(1000.0, MAX_BASH_TIMEOUT.as_millis() as f64)
        .round() as u64;
    Ok(Bash {
        command: string_field(&args, "bash", "command")?,
        timeout: Duration::from_millis(milliseconds),
    })
}

/// One parsed read tool call.
#[derive(Debug)]
struct Read {
    /// The file to read.
    file_path: String,
    /// Line number to start from, 1-based. `None` starts at the top.
    offset: Option<u64>,
    /// How many lines to read. `None` reads to the end.
    limit: Option<u64>,
}

/// Extract the fields from a read tool call's JSON arguments.
fn parse_read(arguments: &str) -> anyhow::Result<Read> {
    let args = parse_arguments(arguments)?;
    Ok(Read {
        file_path: string_field(&args, "read", "file_path")?,
        offset: args["offset"].as_u64().filter(|&offset| offset > 0),
        limit: args["limit"].as_u64().filter(|&limit| limit > 0),
    })
}

/// One parsed edit tool call.
#[derive(Debug)]
struct Edit {
    /// The file to edit.
    file_path: String,
    /// The exact text to replace.
    old_string: String,
    /// The replacement text. An empty string deletes `old_string`.
    new_string: String,
    /// Replace every occurrence instead of requiring a unique match.
    replace_all: bool,
}

/// Parse an Edit call, defaulting to a unique match.
fn parse_edit(arguments: &str) -> anyhow::Result<Edit> {
    let args = parse_arguments(arguments)?;
    Ok(Edit {
        file_path: string_field(&args, "edit", "file_path")?,
        old_string: string_field(&args, "edit", "old_string")?,
        new_string: string_field(&args, "edit", "new_string")?,
        replace_all: args["replace_all"].as_bool().unwrap_or(false),
    })
}

/// Read the self-contained task for a subagent.
fn parse_spawn(arguments: &str) -> anyhow::Result<String> {
    string_field(&parse_arguments(arguments)?, "spawn_agent", "task")
}

/// Read the numeric ID returned when the subagent was spawned.
fn parse_check(arguments: &str) -> anyhow::Result<u64> {
    parse_arguments(arguments)?["id"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("check_agent needs an integer 'id'"))
}

/// Report every tool call, including validation and execution failures.
pub(crate) fn execute<F: Fn(Progress)>(
    call: &FunctionToolCall,
    tools: &Tooling<'_>,
    on_progress: &F,
) -> ToolResult {
    traced(call, on_progress, || dispatch(call, tools))
}

/// Validate tool access and arguments before running the selected handler.
fn dispatch(call: &FunctionToolCall, tools: &Tooling<'_>) -> anyhow::Result<ToolOutput> {
    let name = call.name.as_str();
    let args = &call.arguments;
    if tools.template.mode() == ChatMode::Chat
        && matches!(name, "bash" | "read" | "edit" | "spawn_agent" | "check_agent")
    {
        anyhow::bail!("the {name} tool is not available in chat mode");
    }
    Ok(match name {
        "bash" => run_bash(&parse_bash(args)?, tools),
        "read" => run_read(&parse_read(args)?, tools.policy),
        "edit" => apply_edit(&parse_edit(args)?, tools.policy),
        "search" => web::run_search(&web::parse_search(args)?),
        "fetch" => web::run_fetch(&web::parse_fetch(args)?),
        "spawn_agent" => {
            // Spawn the subagent and return its ID immediately.
            let task = parse_spawn(args)?;
            let agents = tools.agents.context("subagents cannot spawn their own")?;
            match agents.spawn(tools.template, &task) {
                Ok(id) => ToolOutput::new(format!("started subagent {id}: {task}"), Some(0)),
                Err(error) => ToolOutput::new(error.to_string(), None),
            }
        }
        "check_agent" => {
            // Claim a finished report without waiting for a running subagent.
            let id = parse_check(args)?;
            let agents = tools.agents.context("subagents have no subagents to check on")?;
            match agents.claim(AgentId::from(id)) {
                Ok(Some(outcome)) => ToolOutput::new(
                    format!("subagent {id} finished: {}", outcome.report()),
                    Some(0),
                ),
                Ok(None) => ToolOutput::new(
                    format!(
                        "subagent {id} is still running; its report arrives as a \
                         message when it finishes, so end the turn rather than \
                         waiting for a result"
                    ),
                    None,
                ),
                Err(error) => ToolOutput::new(error.to_string(), None),
            }
        }
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/executor/call-runner.ts#L128>
        _ => anyhow::bail!("Tool not found: {name}"),
    })
}

/// A tool result with an optional separate view for the front end.
struct ToolOutput {
    result: ToolResult,
    display: Option<String>,
    exit: Option<i32>,
}

impl ToolOutput {
    const fn new(text: String, exit: Option<i32>) -> Self {
        Self {
            result: ToolResult::Text(text),
            display: None,
            exit,
        }
    }

    /// Return a validation error the model can act on.
    fn invalid(error: impl std::fmt::Display) -> Self {
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/executor/errors.ts#L22>
        Self::new(format!("<tool_use_error>{error}</tool_use_error>"), None)
    }

    fn io_error(error: &io::Error) -> Self {
        Self::new(format!("error: {error}"), None)
    }
}

/// One finished process's combined streams: stdout, then stderr as its own paragraph.
fn combined_output(output: &Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    match (stdout.is_empty(), stderr.is_empty()) {
        (true, true) => String::new(),
        (true, false) => stderr.into_owned(),
        (false, true) => stdout.into_owned(),
        (false, false) => format!("{stdout}\n{stderr}"),
    }
}

/// Whether an exit code of 1 from `command` counts as success.
fn exit_one_is_success(command: &str) -> bool {
    // The exempt list is transcribed from Claude Code's documented Bash behavior.
    let mut words = command.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    // A leading path belongs to the binary's name.
    let first = first.rsplit('/').next().unwrap_or(first);
    match first {
        "grep" | "rg" | "egrep" | "fgrep" | "find" | "diff" | "test" | "[" => true,
        "git" => matches!(words.next(), Some("diff" | "grep")),
        _ => false,
    }
}

/// Maximum output sizes in bytes before the data is spilled to a file.
const BASH_SUCCESS_CAP: usize = 30_000;
const BASH_FAILURE_CAP: usize = 10_000;

/// How much of a spilled output previews inline, in bytes.
const SPILL_PREVIEW: usize = 2_000;

/// A size in binary units with one decimal, a trailing `.0` trimmed: `2KB`, `1.5MB`.
fn bash_byte_size(bytes: usize) -> String {
    // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/bash-model-content.ts#L177>
    let unit = |value: f64| {
        let fixed = format!("{value:.1}");
        fixed.strip_suffix(".0").unwrap_or(&fixed).to_owned()
    };
    let kilobytes = bytes as f64 / 1024.0;
    if kilobytes < 1.0 {
        format!("{bytes} bytes")
    } else if kilobytes < 1024.0 {
        format!("{}KB", unit(kilobytes))
    } else if kilobytes < 1024.0 * 1024.0 {
        format!("{}MB", unit(kilobytes / 1024.0))
    } else {
        format!("{}GB", unit(kilobytes / 1024.0 / 1024.0))
    }
}

/// Frame command output, optionally saving oversized successes for later reads.
fn command_text(text: &str, status: ExitStatus, one_is_success: bool, spill: bool) -> String {
    let success = status.success() || (one_is_success && status.code() == Some(1));
    if success {
        if spill && text.len() > BASH_SUCCESS_CAP {
            return spill_to_file(text)
                .map_or_else(|| bounded(text, BASH_FAILURE_CAP), |(pointer, _)| pointer);
        }
        return if text.is_empty() {
            "(Bash completed with no output)".to_string()
        } else {
            text.to_string()
        };
    }

    append_line(&bounded(text, BASH_FAILURE_CAP), &exit_line(status))
}

/// `text` with `line` appended as its own final line, without doubling a trailing `\n`
fn append_line(text: &str, line: &str) -> String {
    if text.is_empty() || text.ends_with('\n') {
        format!("{text}{line}")
    } else {
        format!("{text}\n{line}")
    }
}

/// The trailing failure line: the exit code, or the shell's conventional
/// 128+signal for a death by signal.
fn exit_line(status: ExitStatus) -> String {
    let code = status
        .code()
        .or_else(|| status.signal().map(|signal| 128 + signal));

    // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/bash-model-content.ts#L52>
    format!("Exit code {}", code.unwrap_or(1))
}

/// Keep oversized tool output in a private file for later reads.
pub(crate) fn spill_to_file(text: &str) -> Option<(String, PathBuf)> {
    spill_to_dir(&std::env::temp_dir().join("tart"), text)
}

/// Save the full output in the given directory and return its preview and path.
fn spill_to_dir(dir: &Path, text: &str) -> Option<(String, PathBuf)> {
    // Keep the directory private and refuse a pre-existing symlink.
    if dir.symlink_metadata().is_ok_and(|meta| meta.is_symlink()) {
        return None;
    }
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .ok()?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).ok()?;
    let mut file = tempfile::Builder::new()
        .prefix("tart-output-")
        .suffix(".output")
        .tempfile_in(dir)
        .ok()?;
    file.write_all(text.as_bytes()).ok()?;
    let (_, path) = file.keep().ok()?;
    // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/bash-model-content.ts#L177>
    Some((
        format!(
            "<persisted-output>\nOutput too large ({}). Full output saved to: {}\n\n{}\n\
             </persisted-output>",
            bash_byte_size(text.len()),
            path.display(),
            bounded(text, SPILL_PREVIEW),
        ),
        path,
    ))
}

/// Information required for a tool call, including sandbox and cancellation info.
pub(crate) struct Tooling<'a> {
    /// The policy the call's commands run sandboxed under.
    pub(crate) policy: &'a Policy,
    /// The turn's cancel lever: Esc kills a command in flight.
    pub(crate) cancel: &'a CancelToken,
    /// The subagent registry, when this agent can spawn.
    pub(crate) agents: Option<&'a Agents>,
    /// The agent whose turn this is: the template a `spawn_agent` clones.
    pub(crate) template: &'a Agent,
}

/// One finished command run under a watchdog: a deadline or a cancel.
struct WatchedRun {
    /// The command's streams and exit status, with streams read back from their log files.
    output: Output,
    /// Why the watchdog sent a kill signal, when it did.
    killed: Option<KillReason>,
    /// A warning about processes that survived cleanup, when any can be identified.
    note: Option<String>,
}

/// Which lever a watchdog pulled to kill a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KillReason {
    /// The deadline passed.
    Timeout,
    /// The cancel token fired.
    Cancelled,
}

/// Model-facing explanation for a command the timeout killed.
fn timeout_text(text: &str, timeout: Duration) -> String {
    // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/bash-semantics.ts#L105>
    format!(
        "{}\nCommand timed out after {}",
        append_line(text, "Exit code 137"),
        duration_text(timeout)
    )
}

/// Styled duration: `1s`, `2m 0s`, `6m 40s`.
fn duration_text(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {}s", seconds / 60, seconds % 60)
    }
}

/// Model-facing explanation for a command the user cancelled with Esc.
fn cancel_text(text: &str) -> String {
    let separator = if text.is_empty() { "" } else { "\n" };
    format!("[cancelled]{separator}{text}")
}

/// The harness's one way to bound text: keep the first and last `cap / 2` bytes.
///
/// Bytes are snapped to a character boundary to handle larger symbols.
#[inline]
pub fn bounded(text: &str, cap: usize) -> String {
    let half = cap / 2;
    if text.len() <= cap {
        return text.to_string();
    }
    // Slicing must land on a char boundary; lossy decoding made `text` valid.
    let head_end = text.floor_char_boundary(half);
    let tail_start = text.ceil_char_boundary(text.len() - half);
    let head = &text[..head_end];
    let tail = &text[tail_start..];
    format!(
        "{head}\n[truncated; first and last {} shown]\n{tail}",
        bash_byte_size(half)
    )
}

/// Run a command with cancellation and an optional timeout, then clean up its group.
fn run_watched(
    command: &mut Command,
    deadline: Option<Duration>,
    cancel: &CancelToken,
) -> io::Result<WatchedRun> {
    // Inherited file descriptors cannot keep the caller waiting the way pipes can.
    let out = tempfile::tempfile()?;
    let err = tempfile::tempfile()?;
    let mut child = command
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out.try_clone()?))
        .stderr(Stdio::from(err.try_clone()?))
        .spawn()?;
    let group = Pid::from_raw(child.id().cast_signed());

    let (finished, wake) = mpsc::channel::<()>();
    let token = cancel.clone();
    let end = deadline.map(|timeout| Instant::now() + timeout);
    let watchdog = std::thread::spawn(move || {
        let reason = loop {
            if token.cancelled() {
                break KillReason::Cancelled;
            }
            let wait = end.map_or(CANCEL_POLL, |end| {
                CANCEL_POLL.min(end.saturating_duration_since(Instant::now()))
            });
            if wake.recv_timeout(wait) == Err(RecvTimeoutError::Disconnected) {
                return None;
            }
            if end.is_some_and(|end| Instant::now() >= end) {
                break KillReason::Timeout;
            }
        };
        // Find descendants in separate process groups while the shell is alive.
        let targets = kill_list(group).unwrap_or_default();
        if wake.try_recv() == Err(mpsc::TryRecvError::Disconnected) {
            return None;
        }
        let _ = killpg(group, Signal::SIGKILL);
        kill_processes(&targets);
        Some(reason)
    });

    let status = child.wait();
    drop(finished);
    let killed = watchdog.join().ok().flatten();
    let note = sweep(group);
    let status = status?;

    Ok(WatchedRun {
        output: Output {
            status,
            stdout: read_log_from_start(out)?,
            stderr: read_log_from_start(err)?,
        },
        killed,
        note,
    })
}

/// Read a command's captured stream from the start of its anonymous log file.
fn read_log_from_start(mut log: std::fs::File) -> io::Result<Vec<u8>> {
    log.rewind()?;
    let mut bytes = Vec::new();
    log.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn kill_processes(pids: &[Pid]) {
    for &pid in pids {
        let _ = kill(pid, Signal::SIGKILL);
    }
}

/// How many [`sweep`] rounds a closeout spends on leftovers.
const SWEEP_ATTEMPTS: usize = 3;
/// The pause between [`sweep`] rounds, enough to outlast a member forking.
const SWEEP_RETRY: Duration = Duration::from_millis(50);

/// Kill remaining group members after reparenting and warn if any survive cleanup.
fn sweep(group: Pid) -> Option<String> {
    for _ in 0..SWEEP_ATTEMPTS {
        let _ = killpg(group, Signal::SIGKILL);
        let targets = kill_list(group)?;
        if targets.is_empty() {
            return None;
        }
        kill_processes(&targets);
        std::thread::sleep(SWEEP_RETRY);
    }
    let pids = kill_list(group)?;
    (!pids.is_empty()).then(|| straggler_note(&pids))
}

/// Name the processes that survived cleanup in a warning.
fn straggler_note(pids: &[Pid]) -> String {
    let pids = pids.iter().map(Pid::to_string).collect::<Vec<_>>();
    format!(
        "\n\nwarning: {} process(es) the command left running could not be \
         killed; no later call can see or signal them: pids {}",
        pids.len(),
        pids.join(", ")
    )
}

/// List live group members and descendants, including jobs in separate groups while the leader lives.
#[cfg(target_os = "macos")]
fn kill_list(group: Pid) -> Option<Vec<Pid>> {
    let table = process_table()?;
    let leader = group.as_raw();
    let mut targets: HashSet<i32> = table
        .iter()
        .filter(|proc| proc.live && proc.pgid == leader && proc.pid != leader)
        .map(|proc| proc.pid)
        .collect();
    let mut frontier = vec![leader];
    while let Some(parent) = frontier.pop() {
        for proc in table.iter().filter(|proc| proc.live && proc.ppid == parent) {
            targets.insert(proc.pid);
            frontier.push(proc.pid);
        }
    }
    targets.remove(&leader);
    Some(targets.into_iter().map(Pid::from_raw).collect())
}

/// One row of `ps` output, as this closeout needs it.
#[cfg(target_os = "macos")]
struct Process {
    /// The process ID.
    pid: i32,
    /// The parent process ID.
    ppid: i32,
    /// The process group ID.
    pgid: i32,
    /// Whether the process is still alive rather than a zombie.
    live: bool,
}

/// Read the complete process table using `ps`, returning `None` on failure.
#[cfg(target_os = "macos")]
fn process_table() -> Option<Vec<Process>> {
    let table = Command::new("/bin/ps")
        .args(["-A", "-o", "pid=,ppid=,pgid=,state="])
        .output()
        .ok()?;
    if !table.status.success() {
        return None;
    }
    String::from_utf8_lossy(&table.stdout)
        .lines()
        .map(|row| {
            let mut columns = row.split_whitespace();
            Some(Process {
                pid: columns.next()?.parse().ok()?,
                ppid: columns.next()?.parse().ok()?,
                pgid: columns.next()?.parse().ok()?,
                live: !columns.next()?.starts_with('Z'),
            })
        })
        .collect()
}

/// Off macOS the process table is not read: the group kill is the whole
/// closeout, and nothing can be listed or reported.
#[cfg(not(target_os = "macos"))]
fn kill_list(_group: Pid) -> Option<Vec<Pid>> {
    Some(Vec::new())
}

/// Attribute the exit to the watchdog only if the command died from `SIGKILL`.
fn landed_kill(killed: Option<KillReason>, status: ExitStatus) -> Option<KillReason> {
    killed.filter(|_| status.signal() == Some(Signal::SIGKILL as i32))
}

/// Emit one start and one bounded output event for a tool call.
fn traced<F: Fn(Progress)>(
    call: &FunctionToolCall,
    on_progress: &F,
    run: impl FnOnce() -> anyhow::Result<ToolOutput>,
) -> ToolResult {
    on_progress(Progress::ToolStart {
        id: call.call_id.clone(),
        name: call.name.clone(),
        arguments: call.arguments.clone(),
    });
    let result = run().unwrap_or_else(ToolOutput::invalid);
    let display = result.display.as_deref().unwrap_or(match &result.result {
        ToolResult::Text(text) => text.as_str(),
        ToolResult::Image(_) => "[image attachment]",
    });
    on_progress(Progress::ToolOutput {
        id: call.call_id.clone(),
        output: bounded(display, CONTENT_CAP),
        exit: result.exit,
    });
    result.result
}

/// Run a sandboxed shell command with the turn’s cancellation token.
fn run_bash(bash: &Bash, tools: &Tooling<'_>) -> ToolOutput {
    let mut command = tools.policy.command("/bin/bash");
    command.arg("-c").arg(&bash.command);
    let WatchedRun { output, killed, note } =
        match run_watched(&mut command, Some(bash.timeout), tools.cancel) {
            Ok(run) => run,
            Err(error) => return ToolOutput::io_error(&error),
        };
    let text = combined_output(&output);
    let exit = output.status.code();
    let (mut text, mut display, exit) = match landed_kill(killed, output.status) {
        Some(KillReason::Timeout) => (timeout_text(&text, bash.timeout), None, exit),
        Some(KillReason::Cancelled) => (cancel_text(&text), None, exit),
        None => {
            let exempt = exit == Some(1) && exit_one_is_success(&bash.command);
            (
                command_text(&text, output.status, exempt, true),
                Some(text),
                if exempt { Some(0) } else { exit },
            )
        }
    };
    if let Some(note) = note {
        text.push_str(&note);
        if let Some(display) = &mut display {
            display.push_str(&note);
        }
    }
    ToolOutput {
        result: ToolResult::Text(text),
        display,
        exit,
    }
}

/// Run one command the user typed, with their privileges.
#[inline]
pub fn manual_command(command: &str, cancel: &CancelToken) -> String {
    let mut shell = Command::new("/bin/bash");
    shell.arg("-c").arg(command);
    match run_watched(&mut shell, None, cancel) {
        Ok(WatchedRun { output, killed, note }) => {
            let text = bounded(&combined_output(&output), CONTENT_CAP);
            let mut text = match landed_kill(killed, output.status) {
                Some(KillReason::Cancelled) => cancel_text(&text),
                // No deadline exists to outlive, so nothing else kills it.
                _ => command_text(&text, output.status, false, false),
            };
            if let Some(note) = note {
                text.push_str(&note);
            }
            text
        }
        Err(error) => format!("error: {error}"),
    }
}

/// Return numbered lines from a file the caller's policy allows reading.
fn run_read(read: &Read, policy: &Policy) -> ToolOutput {
    read_file(read, &mut policy.command("/usr/bin/perl"))
}

/// Run the reader with a configured Perl command and translate its exit status.
fn read_file(read: &Read, command: &mut Command) -> ToolOutput {
    // The Perl reader takes inclusive bounds, with zero marking an unbounded end.
    let start = read.offset.unwrap_or(1);
    let end = read.limit.map_or(0, |limit| start.saturating_add(limit - 1));
    command.args(["-e", READ_PROGRAM, "--", &read.file_path]).args([
        start.to_string(),
        end.to_string(),
        ImageAttachment::MAX_BYTES.to_string(),
    ]);
    match command.output() {
        Ok(output) if output.status.code() == Some(FILE_MISSING) => {
            ToolOutput::new(missing_file_message(), None)
        }
        Ok(output) if output.status.code() == Some(FILE_NOT_REGULAR) => {
            ToolOutput::new(combined_output(&output), None)
        }
        Ok(output) if output.status.code() == Some(FILE_IMAGE) => {
            match ImageAttachment::from_bytes(&output.stdout) {
                Ok(image) => ToolOutput {
                    result: ToolResult::Image(image),
                    display: None,
                    exit: Some(0),
                },
                Err(error) => ToolOutput::invalid(error),
            }
        }
        Ok(output) => ToolOutput::new(combined_output(&output), output.status.code()),
        Err(error) => ToolOutput::io_error(&error),
    }
}

/// Apply an exact replacement through the caller’s sandbox policy.
fn apply_edit(edit: &Edit, policy: &Policy) -> ToolOutput {
    edit_file(edit, &mut policy.command("/usr/bin/perl"))
}

/// Name the working directory so relative paths are easy to check.
fn missing_file_message() -> String {
    let cwd =
        std::env::current_dir().map_or_else(|_| ".".to_string(), |dir| dir.display().to_string());
    // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/read.ts#L401>
    format!("File does not exist. Note: your current working directory is {cwd}.")
}

/// Run the editor with a configured Perl command and translate its exit status.
fn edit_file(edit: &Edit, command: &mut Command) -> ToolOutput {
    if edit.old_string.is_empty() {
        return ToolOutput::invalid(format!(
            "edit: old_string must not be empty: {}",
            edit.file_path
        ));
    }
    if edit.old_string == edit.new_string {
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/edit.ts#L107>
        return ToolOutput::invalid(
            "No changes to make: old_string and new_string are exactly the same.",
        );
    }
    command
        .args(["-e", EDIT_PROGRAM, "--", &edit.file_path])
        .env("TART_OLD", &edit.old_string)
        .env("TART_NEW", &edit.new_string)
        .env("TART_ALL", if edit.replace_all { "1" } else { "0" });
    let output = match command.output() {
        Ok(output) => output,
        Err(error) => {
            return ToolOutput::new(
                format!("edit failed on {}: failed to run perl: {error}", edit.file_path),
                None,
            );
        }
    };
    match output.status.code() {
        Some(0) => {
            // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/edit.ts#L78>
            let receipt = if edit.replace_all {
                format!(
                    "The file {} has been updated. All occurrences were successfully replaced.",
                    edit.file_path
                )
            } else {
                format!("The file {} has been updated successfully.", edit.file_path)
            };
            ToolOutput::new(
                format!("{receipt} (context is current; no need to re-read)"),
                Some(0),
            )
        }
        Some(FILE_MISSING) => ToolOutput::invalid(missing_file_message()),
        Some(FILE_NOT_REGULAR) => ToolOutput::invalid(combined_output(&output)),
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/edit.ts#L213>
        Some(5) => ToolOutput::invalid(format!(
            "String to replace not found in file.\nString: {}",
            edit.old_string
        )),
        // <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/edit.ts#L639>
        Some(6) => ToolOutput::invalid(format!(
            "Found {} matches of the string to replace, but replace_all is false. To replace \
             all occurrences, set replace_all to true. To replace only one occurrence, please \
             provide more context to uniquely identify the instance.\nString: {}",
            String::from_utf8_lossy(&output.stdout).trim(),
            edit.old_string
        )),
        Some(7) => ToolOutput::new(combined_output(&output), None),
        _ => ToolOutput::new(
            format!(
                "edit failed on {}: {}{}",
                edit.file_path,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            ),
            Some(1),
        ),
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::print_stderr,
        clippy::panic,
        reason = "test assertions and skip notes"
    )]

    use super::*;
    use crate::backends::openai_responses::WireTool;
    use nix::sys::signal::kill;

    /// Whether the process table can be read from here.
    fn can_enumerate() -> bool {
        Command::new("/bin/ps")
            .arg("-o")
            .arg("pid=")
            .arg("-p")
            .arg(std::process::id().to_string())
            .output()
            .is_ok_and(|found| found.status.success())
    }

    /// One manual run with any closeout warning stripped.
    fn manual(command: &str, cancel: &CancelToken) -> String {
        manual_command(command, cancel)
            .split("\n\nwarning: ")
            .next()
            .unwrap_or_default()
            .to_string()
    }

    use crate::sandbox::live::skip_unless_live;
    use macro_rules_attribute::apply;
    use std::time::Instant;

    /// A tool call for `name` carrying `arguments` as the provider sent them.
    pub(super) fn call(name: &str, arguments: String) -> FunctionToolCall {
        FunctionToolCall {
            namespace: None,
            name: name.to_string(),
            arguments,
            call_id: "call_0".to_string(),
            id: Some("item_0".to_string()),
            status: None,
            caller: None,
            r#async: None,
        }
    }

    /// A `bash` tool call requesting `command`.
    fn bash_call(arguments: &str) -> FunctionToolCall {
        call("bash", arguments.to_string())
    }

    /// A policy over a root, an agent on it, and the unarmed tooling over
    /// both: the scaffolding every `execute` test needs.
    pub(super) struct TestSetup {
        policy: Policy,
        agent: Agent,
        token: CancelToken,
    }

    impl TestSetup {
        /// A rig whose sandbox grants writes under `root`.
        pub(super) fn new(root: impl AsRef<Path>) -> Self {
            let policy = Policy::new(root).unwrap();
            Self {
                agent: Agent::new("http://localhost:9", "key", "model", policy.clone()),
                policy,
                token: CancelToken::new(),
            }
        }

        /// The tooling `execute` takes: no cancel lever, no subagents.
        pub(super) fn tools(&self) -> Tooling<'_> {
            Tooling {
                policy: &self.policy,
                cancel: &self.token,
                agents: None,
                template: &self.agent,
            }
        }
    }

    #[test]
    fn tool_definitions_match_the_wire_schema() {
        for (tool, name, required, optional) in [
            (bash(), "bash", &["command"][..], &["timeout"][..]),
            (read(), "read", &["file_path"], &["offset", "limit"]),
            (
                edit(),
                "edit",
                &["file_path", "old_string", "new_string"],
                &["replace_all"],
            ),
        ] {
            let wire = serde_json::to_value(WireTool::Function(tool)).unwrap();
            assert_eq!(wire["type"], "function");
            assert_eq!(wire["name"], name);
            assert_eq!(wire["parameters"]["required"], serde_json::json!(required));
            let properties = wire["parameters"]["properties"].as_object().unwrap();
            assert_eq!(properties.len(), required.len() + optional.len());
            for key in required.iter().chain(optional) {
                assert!(properties.contains_key(*key), "{name}: {key}");
            }
        }
        let wire = serde_json::to_value(WireTool::Function(bash())).unwrap();
        let properties = &wire["parameters"]["properties"];
        assert_eq!(properties["command"]["description"], "The command to execute");
        assert_eq!(properties["timeout"]["type"], "number");
        assert_eq!(
            properties["timeout"]["description"],
            "Optional timeout in milliseconds (max 600000)"
        );
    }

    #[test]
    fn bash_arguments_validate_the_command_and_bound_the_timeout() {
        for (request, expected) in [
            (r#"{"command":"ls -la"}"#, DEFAULT_BASH_TIMEOUT),
            (r#"{"command":"ls -la","timeout":"300"}"#, DEFAULT_BASH_TIMEOUT),
            (
                r#"{"command":"ls -la","timeout":1234.6}"#,
                Duration::from_millis(1235),
            ),
            (r#"{"command":"ls -la","timeout":99999999}"#, MAX_BASH_TIMEOUT),
        ] {
            let bash = parse_bash(request).unwrap();
            assert_eq!(bash.command, "ls -la");
            assert_eq!(bash.timeout, expected);
        }
        for (request, expected) in [
            ("not json", "tool arguments weren't JSON"),
            ("{}", "The required parameter `command` is missing"),
            (r#"{"command":"ls","timeout":999.5}"#, "pass at least 1000"),
            (r#"{"command":"ls","timeout":0}"#, "pass at least 1000"),
            (r#"{"command":"ls","timeout":-5}"#, "pass at least 1000"),
        ] {
            let error = parse_bash(request).unwrap_err().to_string();
            assert!(error.contains(expected), "{request}: {error}");
        }
    }

    fn output(raw: i32, stdout: &str, stderr: &str) -> Output {
        Output {
            status: ExitStatus::from_raw(raw),
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
        }
    }

    /// The tool result for a finished command, with no exit-one exemption.
    fn framed(raw: i32, stdout: &str, stderr: &str) -> String {
        let output = output(raw, stdout, stderr);
        command_text(&combined_output(&output), output.status, false, true)
    }

    #[test]
    fn command_results_include_both_streams_and_preserve_exit_status() {
        for (status, stdout, stderr, expected) in [
            (0, "hi\n", "", "hi\n"),
            (0, "", "", "(Bash completed with no output)"),
            (0, "hi", "warning", "hi\nwarning"),
            (1 << 8, "hi\n", "boom\n", "hi\n\nboom\nExit code 1"),
            (1 << 8, "", "", "Exit code 1"),
            (9, "", "", "Exit code 137"),
        ] {
            assert_eq!(framed(status, stdout, stderr), expected);
        }
    }

    /// The search-and-test family's "no match" exit is a success.
    #[test]
    fn an_exit_one_from_the_search_family_is_success() {
        assert!(exit_one_is_success("grep needle file"));
        assert!(exit_one_is_success("/usr/bin/rg needle"));
        assert!(exit_one_is_success("git diff --stat"));
        assert!(exit_one_is_success("git grep needle"));
        assert!(!exit_one_is_success("git push"));
        assert!(!exit_one_is_success("cargo test"));

        // The exemption only forgives an exit of exactly 1.
        let forgiven = output(1 << 8, "", "");
        assert_eq!(
            command_text("", forgiven.status, exit_one_is_success("grep x"), true),
            "(Bash completed with no output)"
        );
        let failed = output(2 << 8, "", "");
        assert_eq!(
            command_text("", failed.status, exit_one_is_success("grep x"), true),
            "Exit code 2"
        );
    }

    #[test]
    fn an_oversized_success_spills_to_a_private_file() {
        let text = "x".repeat(BASH_SUCCESS_CAP + 1);
        let framed = command_text(&text, ExitStatus::from_raw(0), false, true);
        let lines: Vec<_> = framed.lines().collect();
        assert_eq!(lines[0], "<persisted-output>");
        let (size, saved) = lines[1].split_once(". Full output saved to: ").unwrap();
        assert_eq!(size, "Output too large (29.3KB)");
        assert_eq!(
            lines[2..],
            [
                "",
                &"x".repeat(1000),
                "[truncated; first and last 1000 bytes shown]",
                &"x".repeat(1000),
                "</persisted-output>"
            ]
        );
        let path = Path::new(saved);
        let temp = std::env::temp_dir();
        assert_eq!(path.parent(), Some(temp.join("tart").as_path()));
        assert!(
            path.canonicalize()
                .unwrap()
                .starts_with(temp.canonicalize().unwrap())
        );
        assert_eq!(std::fs::read_to_string(path).unwrap(), text);
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::remove_file(path).unwrap();
        assert_eq!(command_text(&text, ExitStatus::from_raw(0), false, false), text);
    }

    /// A scratch directory that cannot be created - here because the path is
    /// occupied by a regular file - spills nothing, and says so, rather than
    /// returning a pointer to a file that was never written.
    #[test]
    fn a_failed_spill_returns_none_rather_than_a_dead_pointer() {
        let blocker = tempfile::tempdir().unwrap();
        let in_the_way = blocker.path().join("tart");
        std::fs::write(&in_the_way, "occupied").unwrap();

        assert!(spill_to_dir(&in_the_way, &"x".repeat(4_096)).is_none());
    }

    /// A failure past the inline cap shrinks to a head-and-tail excerpt.
    #[test]
    fn an_oversized_failure_excerpts_head_and_tail() {
        let text = format!(
            "{}zzzz{}",
            "a".repeat(BASH_FAILURE_CAP),
            "b".repeat(BASH_FAILURE_CAP)
        );
        let output = output(1 << 8, &text, "");
        let framed = command_text(&combined_output(&output), output.status, false, true);

        let (excerpted, code) = framed.split_once("\nExit code ").unwrap();
        assert_eq!(code, "1");
        // The excerpt is `bounded` at the failure cap, so the seam carries the
        // same truncation marker the display caps use.
        let (head, rest) = excerpted.split_once('\n').unwrap();
        let (marker, tail) = rest.split_once('\n').unwrap();
        assert_eq!(marker, "[truncated; first and last 4.9KB shown]", "{framed}");
        assert_eq!(head.chars().count(), BASH_FAILURE_CAP / 2);
        assert!(head.chars().all(|c| c == 'a'), "{head}");
        assert!(tail.chars().all(|c| c == 'b'), "{tail}");
    }

    #[test]
    fn timeout_text_appends_claude_code_kill_lines() {
        assert_eq!(
            timeout_text("partial\ntail\n", DEFAULT_BASH_TIMEOUT),
            "partial\ntail\nExit code 137\nCommand timed out after 2m 0s"
        );
        assert_eq!(
            timeout_text("", MAX_BASH_TIMEOUT),
            "Exit code 137\nCommand timed out after 30m 0s"
        );
        // Sub-minute durations carry no minute marker.
        assert_eq!(
            timeout_text("", Duration::from_millis(1000)),
            "Exit code 137\nCommand timed out after 1s"
        );
        assert_eq!(duration_text(Duration::from_millis(59_999)), "59s");
        assert_eq!(duration_text(Duration::from_secs(60)), "1m 0s");
    }

    #[test]
    fn bounded_keeps_both_ends_on_utf8_boundaries() {
        assert_eq!(bounded("hi\n", 10), "hi\n");
        for (text, retained) in [("abcdef".repeat(1024), 1024), ("語".repeat(4000), 1023)] {
            assert_eq!(
                bounded(&text, 2048),
                format!(
                    "{}\n[truncated; first and last 1KB shown]\n{}",
                    &text[..retained],
                    &text[text.len() - retained..]
                )
            );
        }
    }

    #[test]
    fn manual_command_frames_success_and_failure() {
        let token = CancelToken::new();
        for (command, expected) in [
            ("echo hi", "hi\n"),
            ("true", "(Bash completed with no output)"),
            ("false", "Exit code 1"),
            ("echo boom >&2; exit 3", "boom\nExit code 3"),
        ] {
            assert_eq!(manual(command, &token), expected);
        }
    }

    /// A token cancelled before the run kills the command at once; one cancelled
    /// mid-run keeps the output the command had already written.
    #[test]
    fn a_cancelled_manual_command_dies_with_its_group() {
        let ahead = CancelToken::new();
        ahead.cancel();
        let started = Instant::now();
        assert_eq!(manual("sleep 9871 & sleep 9871 & wait", &ahead), "[cancelled]");
        assert!(started.elapsed() < Duration::from_secs(5));

        let live = CancelToken::new();
        let token = live.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            token.cancel();
        });
        let started = Instant::now();
        // Bash blocks on `wait`, so a prompt return proves the cancel killed
        // it. The sleeps themselves die with the group kill.
        let framed = manual("echo started; sleep 9871 & sleep 9871 & wait", &live);
        assert_eq!(framed, "[cancelled]\nstarted\n");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// The user's shell context is inherited: same working directory, same
    /// environment, unlike the web tools' cleared environment. `pwd -P`, not
    /// `$PWD`, since bash re-derives that from its own cwd at startup.
    #[test]
    fn manual_command_inherits_the_parents_directory_and_environment() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(
            manual("pwd -P", &CancelToken::new()),
            format!("{}\n", cwd.display())
        );
        if let Ok(home) = std::env::var("HOME") {
            assert_eq!(manual("printenv HOME", &CancelToken::new()), format!("{home}\n"));
        }
    }

    #[test]
    fn run_watched_stops_on_timeout_or_cancellation() {
        for (timeout, reason) in [
            (Duration::from_millis(300), KillReason::Timeout),
            (Duration::from_secs(60), KillReason::Cancelled),
        ] {
            let cancel = CancelToken::new();
            let trigger = (reason == KillReason::Cancelled).then(|| {
                let cancel = cancel.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(100));
                    cancel.cancel();
                })
            });
            let started = Instant::now();
            let run = run_watched(
                Command::new("/bin/bash").args(["-c", "sleep 9871 & sleep 9871 & wait"]),
                Some(timeout),
                &cancel,
            )
            .unwrap();
            assert_eq!(run.killed, Some(reason));
            assert!(!run.output.status.success());
            assert!(started.elapsed() < Duration::from_secs(5));
            if let Some(trigger) = trigger {
                trigger.join().unwrap();
            }
        }
    }

    /// Wait for `pid` to disappear. SIGCONT is a no-op for these sleepers, so
    /// only ESRCH proves one is gone.
    fn wait_gone(pid: Pid, what: &str) {
        let gone = (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            matches!(kill(pid, Signal::SIGCONT), Err(nix::errno::Errno::ESRCH))
        });
        let _ = kill(pid, Signal::SIGKILL);
        assert!(gone, "{what} outlived the call");
    }

    /// Run `script` as one call and assert the sweep killed its sleeper. The
    /// script must background a sleeper, write its pid into `{pids}`, and let
    /// the call end, which must also happen promptly.
    fn assert_swept(script: &str, what: &str) {
        if !can_enumerate() {
            eprintln!("skipped: process enumeration is denied under this sandbox");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pid");
        let mut command = Command::new("/bin/bash");
        command.arg("-c").arg(format!(
            "{}; echo spawned",
            script.replace("{pids}", &pids.display().to_string())
        ));
        let started = Instant::now();
        let cancel = CancelToken::new();
        let run = run_watched(&mut command, Some(DEFAULT_BASH_TIMEOUT), &cancel).unwrap();
        assert_eq!(combined_output(&run.output), "spawned\n", "{what}");
        assert!(run.output.status.success(), "{what}");
        assert!(run.note.is_none(), "{what}: {:?}", run.note);
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{what} held the call"
        );
        let written = std::fs::read_to_string(&pids).unwrap();
        let pid = Pid::from_raw(written.trim().parse().unwrap());
        wait_gone(pid, what);
    }

    #[test]
    fn natural_exit_sweeps_group_stragglers() {
        for (script, label) in [
            (
                "nohup sleep 9871 >/dev/null 2>&1 </dev/null & echo $! > {pids}",
                "disowned",
            ),
            (
                "( ( sleep 9872 >/dev/null 2>&1 </dev/null ) & echo $! > {pids} )",
                "nested",
            ),
        ] {
            assert_swept(script, label);
        }
    }

    /// An own-pgroup job (`set -m`) leaves the group. At a natural end its
    /// shell is gone and its parent chain is severed, so nothing can name it:
    /// it survives, and the test kills it. A timeout still reaches one,
    /// because the shell is alive to walk from.
    #[test]
    fn an_own_pgroup_job_outlives_a_natural_end() {
        if !can_enumerate() {
            eprintln!("skipped: process enumeration is denied under this sandbox");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pid");
        let mut command = Command::new("/bin/bash");
        command.arg("-c").arg(format!(
            "set -m; sleep 9875 >/dev/null 2>&1 </dev/null & echo $! > {}; set +m",
            pids.display()
        ));

        let cancel = CancelToken::new();
        let run = run_watched(&mut command, Some(DEFAULT_BASH_TIMEOUT), &cancel).unwrap();

        assert!(run.output.status.success(), "{:?}", run.killed);
        assert!(run.note.is_none(), "note: {:?}", run.note);
        let written = std::fs::read_to_string(&pids).unwrap();
        let pid = Pid::from_raw(written.trim().parse().unwrap());
        let alive = kill(pid, Signal::SIGCONT).is_ok();
        let _ = kill(pid, Signal::SIGKILL);
        assert!(alive, "the own-pgroup job died with the call");
    }

    /// A timeout takes down more than the group. The watchdog collects the
    /// leader's descendants before killing, so it also reaches an own-pgroup
    /// job.
    #[test]
    fn a_timeout_kills_own_pgroup_jobs() {
        if !can_enumerate() {
            eprintln!("skipped: process enumeration is denied under this sandbox");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pid");
        let mut command = Command::new("/bin/bash");
        command.arg("-c").arg(format!(
            "set -m; sleep 9874 >/dev/null 2>&1 </dev/null & echo $! > {}; sleep 30",
            pids.display()
        ));

        let cancel = CancelToken::new();
        let run = run_watched(&mut command, Some(Duration::from_millis(300)), &cancel).unwrap();

        assert_eq!(run.killed, Some(KillReason::Timeout));
        assert!(run.note.is_none(), "note: {:?}", run.note);
        let written = std::fs::read_to_string(&pids).unwrap();
        let pid = Pid::from_raw(written.trim().parse().unwrap());
        wait_gone(pid, "the own-pgroup sleep");
    }

    /// A process that starts a session of its own (`setsid`) leaves before
    /// the sweep can name it. Only deliberate daemonization crosses that
    /// line; the test kills the daemon.
    #[test]
    fn a_setsid_daemon_outlives_the_call() {
        if !can_enumerate() {
            eprintln!("skipped: process enumeration is denied under this sandbox");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pid");
        let mut command = Command::new("/bin/bash");
        command.arg("-c").arg(format!(
            "/usr/bin/perl -MPOSIX=setsid -e ' \
                defined(my $first = fork) or die; \
                if ($first) {{ waitpid($first, 0); exit 0; }} \
                setsid() >= 0 or die; \
                defined(my $daemon = fork) or die; \
                if ($daemon) {{ open(my $out, q(>), q({})) or die; \
                    print $out $daemon; close $out; exit 0; }} \
                exec q(/bin/sleep), q(9876) or die; \
             '; echo spawned",
            pids.display()
        ));

        let cancel = CancelToken::new();
        let run = run_watched(&mut command, Some(DEFAULT_BASH_TIMEOUT), &cancel).unwrap();

        assert_eq!(combined_output(&run.output), "spawned\n");
        // Unseen, so unreported: the daemon left the group and the chain.
        assert!(run.note.is_none(), "note: {:?}", run.note);
        let written = std::fs::read_to_string(&pids).unwrap();
        let pid = Pid::from_raw(written.trim().parse().unwrap());
        let alive = kill(pid, Signal::SIGCONT).is_ok();
        let _ = kill(pid, Signal::SIGKILL);
        assert!(alive, "the setsid daemon died with the call");
    }

    /// A detached multiplexer is the idiomatic way to background work, so the
    /// policy denies the pty master. `screen -dm` can still exit 0, but its
    /// command never runs. The marker is the invariant; screen's exit code is
    /// not, because it detaches before it windows anything.
    #[test]
    fn a_detached_screen_cannot_run_work_under_the_policy() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran");
        let policy = Policy::new(std::env::temp_dir()).expect("temp dir is a valid root");
        let mut screen = policy.command("/usr/bin/screen");
        screen
            .arg("-dmS")
            .arg("tart-probe")
            .arg("/bin/sh")
            .arg("-c")
            .arg(format!("echo ran > {}", marker.display()));
        // The sandbox wrapper itself must run for the denial to be exercised.
        let probe = policy.command("/usr/bin/true").output();
        if !probe.is_ok_and(|ran| ran.status.success()) {
            eprintln!("skipped: sandbox-exec is denied under this sandbox");
            return;
        }
        let cancel = CancelToken::new();
        let run = run_watched(&mut screen, Some(DEFAULT_BASH_TIMEOUT), &cancel).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        // Leave no server behind, then assert the command never ran.
        let _ = Command::new("/usr/bin/screen")
            .args(["-S", "tart-probe", "-X", "quit"])
            .output();
        assert!(
            !marker.exists(),
            "the detached command ran: {}",
            combined_output(&run.output)
        );
    }

    #[test]
    fn file_tools_refuse_a_fifo() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("fifo");
        assert!(
            Command::new("/usr/bin/mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let result = perl_edit(&fifo, "a", "b", false);
        assert_eq!(
            result,
            format!(
                "<tool_use_error>edit: not a regular file: {}</tool_use_error>",
                fifo.display()
            )
        );
        let read = Read {
            file_path: fifo.display().to_string(),
            offset: None,
            limit: None,
        };
        let result = read_file(&read, &mut Command::new("/usr/bin/perl"));
        assert_eq!(
            String::try_from(result.result),
            Ok(format!("read: not a regular file: {}", fifo.display()))
        );
        assert_eq!(result.exit, None);
    }

    /// A fast command finishes un-killed and successful, and the sender's drop
    /// joins the watchdog at once rather than letting it sleep out the timeout.
    #[test]
    fn run_watched_wakes_the_watchdog_when_the_command_finishes_early() {
        let mut command = Command::new("/bin/echo");
        command.arg("hi");
        let started = Instant::now();

        let run =
            run_watched(&mut command, Some(DEFAULT_BASH_TIMEOUT), &CancelToken::new()).unwrap();

        assert_eq!(run.killed, None);
        assert_eq!(combined_output(&run.output), "hi\n");
        assert!(run.output.status.success());
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn execute_reports_command_then_output() {
        let rig = TestSetup::new(std::env::current_dir().unwrap());
        for (command, output, displayed, exit) in [
            ("echo hi", "hi\n", "hi\n", Some(0)),
            ("false", "Exit code 1", "", Some(1)),
            ("true", "(Bash completed with no output)", "", Some(0)),
            (
                "grep needle /dev/null",
                "(Bash completed with no output)",
                "",
                Some(0),
            ),
        ] {
            let request = call("bash", serde_json::json!({ "command": command }).to_string());
            assert_eq!(
                execute_recorded(&request, &rig.tools()),
                (output.to_string(), displayed.to_string(), exit)
            );
        }
    }

    pub(super) fn execute_recorded(
        request: &FunctionToolCall,
        tools: &Tooling<'_>,
    ) -> (String, String, Option<i32>) {
        let events = std::cell::RefCell::new(Vec::new());
        let result = execute(request, tools, &|event| events.borrow_mut().push(event));
        let [
            Progress::ToolStart { id, name, arguments },
            Progress::ToolOutput { id: output_id, output, exit },
        ] = <[Progress; 2]>::try_from(events.into_inner()).unwrap()
        else {
            panic!("expected a tool start followed by its output");
        };
        assert_eq!(id, request.call_id);
        assert_eq!(output_id, id);
        assert_eq!(name, request.name);
        assert_eq!(arguments, request.arguments);
        (result.try_into().expect("expected text output"), output, exit)
    }

    /// An output past the cap reaches the front end capped with the marker;
    /// the model's own copy is spilled whole by the agent loop, so the
    /// expanded view shows the capped excerpt rather than a pointer.
    #[test]
    fn oversized_output_reaches_the_front_end_capped() {
        let events = std::cell::RefCell::new(Vec::new());
        let result = traced(
            &bash_call(r#"{"command":"echo hi"}"#),
            &|progress| events.borrow_mut().push(progress),
            || Ok(ToolOutput::new("x".repeat(70_000), Some(0))),
        );

        let text = String::try_from(result).expect("expected text output");
        assert_eq!(text.len(), 70_000, "the model sees the whole text");
        assert!(
            matches!(
                events.borrow().as_slice(),
                [Progress::ToolStart { .. }, Progress::ToolOutput { output, .. }]
                    if output.len() < 70_000
                        && output.contains("[truncated; first and last 32KB shown]")
            ),
            "the event's copy is capped like the model's history"
        );
    }

    #[test]
    fn dispatch_errors_are_reported_as_tool_output() {
        let mut rig = TestSetup::new(std::env::current_dir().unwrap());
        for (name, arguments, expected) in [
            ("rm", "{}", "Tool not found: rm"),
            ("read", "{}", "The required parameter `file_path` is missing"),
            (
                "spawn_agent",
                r#"{"task":"work"}"#,
                "subagents cannot spawn their own",
            ),
            (
                "check_agent",
                r#"{"id":4}"#,
                "subagents have no subagents to check on",
            ),
        ] {
            let (text, display, exit) =
                execute_recorded(&call(name, arguments.to_string()), &rig.tools());
            assert!(
                text.starts_with("<tool_use_error>") && text.contains(expected),
                "{text}"
            );
            assert_eq!((text, exit), (display, None));
        }

        rig.agent.set_mode(ChatMode::Chat);
        let agents = Agents::new(|_, _| ());
        rig.agent.set_subagents(std::sync::Arc::new(agents.clone()));
        let tools = Tooling { agents: Some(&agents), ..rig.tools() };
        for name in ["bash", "read", "edit", "spawn_agent", "check_agent"] {
            let (text, display, exit) = execute_recorded(&call(name, "{}".into()), &tools);
            assert_eq!(
                text,
                format!(
                    "<tool_use_error>the {name} tool is not available in chat mode</tool_use_error>"
                )
            );
            assert_eq!((text, exit), (display, None));
        }
    }

    /// A temporary file holding `contents`, removed when the guard drops.
    fn scratch(contents: &str) -> tempfile::NamedTempFile {
        use std::io::Write as _;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(contents.as_bytes()).unwrap();
        file
    }

    /// An `edit` tool call replacing `old` with `new` in `path`, in the
    /// schema's `file_path` shape.
    fn edit_call(path: &Path, old: &str, new: &str) -> FunctionToolCall {
        call(
            "edit",
            serde_json::json!({
                "file_path": path, "old_string": old, "new_string": new
            })
            .to_string(),
        )
    }

    /// One parsed edit call for `path`, as its JSON arguments would have built it.
    fn an_edit(path: &Path, old: &str, new: &str, replace_all: bool) -> Edit {
        Edit {
            file_path: path.display().to_string(),
            old_string: old.to_string(),
            new_string: new.to_string(),
            replace_all,
        }
    }

    fn perl_edit(path: &Path, old: &str, new: &str, replace_all: bool) -> String {
        edit_file(
            &an_edit(path, old, new, replace_all),
            &mut Command::new("/usr/bin/perl"),
        )
        .result
        .try_into()
        .expect("expected text output")
    }

    #[test]
    fn perl_edits_are_literal_and_require_a_unique_match_by_default() {
        const UPDATED: &str = "The file {path} has been updated successfully. (context is current; no need to re-read)";
        for (original, old, new, all, expected, message) in [
            (
                "line1: cost $5.00 (a)\nline2: b.*x [y]\nline3\n",
                "b.*x [y]\nline3",
                r"REPL($1)$&\E",
                false,
                "line1: cost $5.00 (a)\nline2: REPL($1)$&\\E\n",
                UPDATED,
            ),
            (
                "a a a\n",
                "a",
                "b",
                true,
                "b b b\n",
                "The file {path} has been updated. All occurrences were successfully replaced. \
                 (context is current; no need to re-read)",
            ),
            (
                "keep\ndrop me\nkeep\n",
                "drop me\n",
                "",
                false,
                "keep\nkeep\n",
                UPDATED,
            ),
            (
                "alpha beta\n",
                "gamma",
                "delta",
                false,
                "alpha beta\n",
                "<tool_use_error>String to replace not found in file.\nString: gamma</tool_use_error>",
            ),
            (
                "x x x\n",
                "x",
                "y",
                false,
                "x x x\n",
                "<tool_use_error>Found 3 matches of the string to replace, but replace_all is false. To replace \
                 all occurrences, set replace_all to true. To replace only one occurrence, please \
                 provide more context to uniquely identify the instance.\nString: x</tool_use_error>",
            ),
            (
                "a",
                "a",
                "a",
                false,
                "a",
                "<tool_use_error>No changes to make: old_string and new_string are exactly the same.</tool_use_error>",
            ),
        ] {
            let file = scratch(original);
            let text = perl_edit(file.path(), old, new, all);
            assert_eq!(text, message.replace("{path}", file.path().to_str().unwrap()));
            assert_eq!(std::fs::read_to_string(file.path()).unwrap(), expected);
        }
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            perl_edit(&dir.path().join("missing"), "a", "b", false),
            format!("<tool_use_error>{}</tool_use_error>", missing_file_message())
        );

        let unicode = scratch("α\u{ffff}\n");
        assert!(perl_edit(unicode.path(), "α", "語", false).contains("updated successfully"));
        assert_eq!(std::fs::read_to_string(unicode.path()).unwrap(), "語\u{ffff}\n");

        let file = scratch("");
        std::fs::write(file.path(), b"a\xff").unwrap();
        let result = perl_edit(file.path(), "a", "b", false);
        assert!(result.contains("stream did not contain valid UTF-8"), "{result}");
        assert_eq!(std::fs::read(file.path()).unwrap(), b"a\xff");
    }

    #[test]
    fn standalone_editor_rejects_missing_or_empty_inputs_without_writing() {
        let file = scratch("hello");
        for (old, new) in [
            (None, Some("bye")),
            (Some(""), Some("bye")),
            (Some("hello"), None),
        ] {
            let mut command = Command::new("/usr/bin/perl");
            command
                .args(["-e", EDIT_PROGRAM, "--"])
                .arg(file.path())
                .env_remove("TART_OLD")
                .env_remove("TART_NEW")
                .env("TART_ALL", "1")
                .envs(old.map(|text| ("TART_OLD", text)))
                .envs(new.map(|text| ("TART_NEW", text)));
            assert_eq!(command.output().unwrap().status.code(), Some(1));
            assert_eq!(std::fs::read_to_string(file.path()).unwrap(), "hello");
        }
    }

    #[test]
    fn concurrent_perl_edits_to_one_file_both_apply() {
        let file = scratch("AA eleven\nmid\nBB twelve\n");
        let spawn_edit = |old: &'static str, new: &'static str| {
            let path = file.path().to_path_buf();
            std::thread::spawn(move || perl_edit(&path, old, new, false))
        };
        let first = spawn_edit("AA", "aa");
        let second = spawn_edit("BB", "bb");

        assert!(first.join().unwrap().contains("updated successfully"));
        assert!(second.join().unwrap().contains("updated successfully"));
        assert_eq!(
            std::fs::read_to_string(file.path()).unwrap(),
            "aa eleven\nmid\nbb twelve\n"
        );
    }

    /// Live: reaches `sandbox-exec`, so it only passes outside a nested sandbox.
    #[apply(skip_unless_live!)]
    #[test]
    fn concurrent_edits_to_one_file_both_apply() {
        let file = scratch("one UNO alpha\ntwo DOS beta\n");
        let spawn_edit = |old: &str, new: &str| {
            let call = edit_call(file.path(), old, new);
            std::thread::spawn(move || {
                let rig = TestSetup::new(std::env::temp_dir());
                String::try_from(execute(&call, &rig.tools(), &|_| {}))
                    .expect("expected text output")
            })
        };
        let first = spawn_edit("UNO", "uno");
        let second = spawn_edit("DOS", "dos");

        assert!(first.join().unwrap().contains("updated successfully"));
        assert!(second.join().unwrap().contains("updated successfully"));
        assert_eq!(
            std::fs::read_to_string(file.path()).unwrap(),
            "one uno alpha\ntwo dos beta\n"
        );
    }

    #[test]
    fn parse_file_and_agent_arguments() {
        let edit =
            parse_edit(r#"{"file_path":"src/main.rs","old_string":"a","new_string":"b"}"#).unwrap();
        assert_eq!(edit.file_path, "src/main.rs");
        assert!(!edit.replace_all);
        assert!(
            parse_edit(r#"{"old_string":"a","new_string":"b"}"#)
                .unwrap_err()
                .to_string()
                .contains("The required parameter `file_path` is missing")
        );
        for (arguments, offset, limit) in [
            (
                r#"{"file_path":"src/main.rs","offset":10,"limit":41}"#,
                Some(10),
                Some(41),
            ),
            (r#"{"file_path":"src/main.rs","offset":20}"#, Some(20), None),
            (
                r#"{"file_path":"src/main.rs","offset":0,"limit":5}"#,
                None,
                Some(5),
            ),
            (
                r#"{"file_path":"src/main.rs","offset":10,"limit":0}"#,
                Some(10),
                None,
            ),
        ] {
            let read = parse_read(arguments).unwrap();
            assert_eq!(read.file_path, "src/main.rs");
            assert_eq!((read.offset, read.limit), (offset, limit));
        }
        assert_eq!(
            parse_spawn(r#"{"task":"count the tests"}"#).unwrap(),
            "count the tests"
        );
        assert!(
            parse_spawn("{}")
                .unwrap_err()
                .to_string()
                .contains("`task` is missing")
        );
        assert_eq!(parse_check(r#"{"id":2}"#).unwrap(), 2);
        assert!(
            parse_check(r#"{"id":"two"}"#)
                .unwrap_err()
                .to_string()
                .contains("needs an integer")
        );
    }

    #[test]
    fn reads_wait_for_the_edit_lock() {
        let file = scratch("one\ntwo\n");
        // Stand in for an in-flight edit: an exclusive flock, as edit.pl takes.
        let editor = std::fs::OpenOptions::new()
            .append(true)
            .open(file.path())
            .unwrap();
        editor.lock().unwrap();
        let path = file.path().to_path_buf();
        let reader = std::thread::spawn(move || {
            let read = Read {
                file_path: path.display().to_string(),
                offset: None,
                limit: None,
            };
            let result = read_file(&read, &mut Command::new("/usr/bin/perl"));
            String::try_from(result.result).expect("expected text output")
        });

        // The read blocks on the shared lock until the "edit" finishes.
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!reader.is_finished());
        drop(editor);
        assert_eq!(reader.join().unwrap(), "     1\tone\n     2\ttwo\n");
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn read_returns_numbered_contents_and_ranges() {
        let file = scratch("a\nb\nc\nd\n");
        let rig = TestSetup::new(std::env::temp_dir());
        for (offset, limit, expected) in [
            (None, None, "     1\ta\n     2\tb\n     3\tc\n     4\td\n"),
            (Some(2), Some(2), "     2\tb\n     3\tc\n"),
            (Some(3), None, "     3\tc\n     4\td\n"),
            (None, Some(1), "     1\ta\n"),
        ] {
            let request = call(
                "read",
                serde_json::json!({
                    "file_path": file.path(), "offset": offset, "limit": limit
                })
                .to_string(),
            );
            assert_eq!(
                execute_recorded(&request, &rig.tools()),
                (expected.into(), expected.into(), Some(0))
            );
        }
        let dir = tempfile::tempdir().unwrap();
        let request = call(
            "read",
            serde_json::json!({"file_path": dir.path().join("missing")}).to_string(),
        );
        assert_eq!(
            String::try_from(execute(&request, &rig.tools(), &|_| {})),
            Ok(missing_file_message())
        );
    }

    const TEST_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRosAAAAASUVORK5CYII=";

    fn png_file(dir: &Path) -> Read {
        use base64::{Engine as _, engine::general_purpose::STANDARD};

        let path = dir.join("no-extension");
        std::fs::write(&path, STANDARD.decode(TEST_PNG).unwrap()).unwrap();
        Read {
            file_path: path.display().to_string(),
            offset: Some(2),
            limit: Some(1),
        }
    }

    #[test]
    fn read_returns_whole_images_and_rejects_oversized_ones() {
        let dir = tempfile::tempdir().unwrap();
        let read = png_file(dir.path());
        let request = call("read", "{}".to_string());
        let events = std::cell::RefCell::new(Vec::new());
        let result = traced(&request, &|event| events.borrow_mut().push(event), || {
            Ok(read_file(&read, &mut Command::new("/usr/bin/perl")))
        });
        let transcript = crate::Transcript::new().unwrap();
        transcript.push_round(Vec::new(), "", vec![(request, result)]);
        let item = &transcript.request_items()[1];
        let wire = serde_json::to_value(item).unwrap();
        assert_eq!(wire["type"], "function_call_output");
        assert_eq!(wire["call_id"], "call_0");
        assert_eq!(wire["output"][0]["type"], "input_image");
        assert_eq!(
            wire["output"][0]["image_url"],
            format!("data:image/png;base64,{TEST_PNG}")
        );
        assert_eq!(
            serde_json::from_value::<crate::backends::InputItem>(wire).unwrap(),
            *item
        );
        assert!(matches!(
            events.borrow().as_slice(),
            [Progress::ToolStart { .. }, Progress::ToolOutput { output, exit: Some(0), .. }]
                if output == "[image attachment]"
        ));

        std::fs::OpenOptions::new()
            .write(true)
            .open(&read.file_path)
            .unwrap()
            .set_len((ImageAttachment::MAX_BYTES + 1) as u64)
            .unwrap();
        let result = read_file(&read, &mut Command::new("/usr/bin/perl"));
        assert_eq!(result.exit, Some(1));
        assert_eq!(
            String::try_from(result.result),
            Ok("read: image exceeds 10 MiB\n".into())
        );
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn read_images_obeys_the_sandbox_policy() {
        let dir = tempfile::tempdir().unwrap();
        let read = png_file(dir.path());
        let allowed = run_read(&read, &Policy::new(dir.path()).unwrap().read_only());
        String::try_from(allowed.result).expect_err("expected image output");
        let denied = run_read(&read, &Policy::no_access());
        assert_ne!(denied.exit, Some(0));
        let denied = String::try_from(denied.result).expect("expected text output");
        assert!(denied.contains("Operation not permitted"));
    }
}
