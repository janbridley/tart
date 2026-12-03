//! A terminal chat front end for the tart agent harness.
//!
//! ```text
//! │ transcript (wraps, auto-tails)          │
//! │ ❯ hello                                 │
//! ├─────────────────────────────────────────┤
//! │ ❯ ▊ prompt, grows with its content      │
//! └─────────────────────────────────────────┘
//! ```

#![warn(missing_docs)]

mod attachments;
mod cli;
mod clipboard;
mod config;
mod file_mentions;
mod init;
mod keybinds;
mod pane;
mod perf;
mod recorded;
mod session_picker;
mod settings;
mod tmux_override;
mod turn_picker;

#[cfg(test)]
mod testutil;

use std::collections::BTreeMap;
use std::io::{Write as _, stdout};
use std::path::Path;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyboardEnhancementFlags,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use ratatui::crossterm::execute;
use ratatui::text::Span;

use init::Startup;
use pane::{DIM_STYLE, Mode, Pane, PaneEvent, ULTRATHINK, Wake};
use perf::Perf;
use recorded::MANUAL_AT;
use tart_agents::{
    AGENT_TOOL, Agent, AgentId, Agents, CancelToken, ChatMode, MAIN, Outcome, Progress,
    ReasoningEffort, Session, Transcript, manual_command, prompts,
    usage::{Cost, Ledger},
};

use tmux_override::{override_shift_up, restore_tmux};

/// How often the event loop redraws while animating, in milliseconds.
pub const DRAW_INTERVAL_MS: u64 = 100;

fn main() -> anyhow::Result<()> {
    let Some(cli) = cli::Cli::parse()? else {
        return Ok(());
    };
    let mut startup = Startup::try_from(&cli)?;
    if let Some(prompt) = cli.headless {
        return startup.run_headless(prompt);
    }

    install_panic_hook();
    let (mut terminal, _tmux) = enter_terminal()?;
    let mut pane = startup.open_pane();
    let result = run(
        &mut terminal,
        &mut startup.agent,
        startup.transcript,
        &mut startup.session,
        &mut pane,
        &startup.config,
    );
    leave_terminal(&mut terminal)?;
    // Print an exit summary once we've closed the TUI
    print_exit_summary(&startup.session, &startup.config.prices());
    result
}

impl Startup {
    /// Run a single turn using the same worker and session record as the TUI.
    pub(crate) fn run_headless(&mut self, prompt: String) -> anyhow::Result<()> {
        let transcript = &self.transcript;
        transcript.push_user(prompt)?;
        self.session.record(transcript)?;

        let (sender, progress) = mpsc::channel();
        self.agent.spawn(transcript, move |event| {
            let _ = sender.send(event);
        });
        let terminal = progress.into_iter().find(Progress::is_terminal);
        self.session.record(transcript)?;
        match terminal {
            Some(Progress::Done { message }) => {
                if let Some(answer) = message {
                    writeln!(stdout().lock(), "{answer}")?;
                }
                Ok(())
            }
            Some(Progress::Failed(error)) => anyhow::bail!("{error}"),
            Some(Progress::Cancelled) => anyhow::bail!("generation cancelled"),
            _ => anyhow::bail!("generation ended without a terminal event"),
        }
    }
}

/// Print the session's spend and estimated cost as codex does on close.
#[allow(
    clippy::print_stdout,
    reason = "the exit line is stdout's one job, after the TUI has closed"
)]
fn print_exit_summary(session: &Session, prices: &BTreeMap<String, Cost>) {
    if let Some(line) = Ledger::exit_summary(&session.stem(), prices) {
        println!("{line}");
    }
}

/// Refresh the status line's cost block from the ledger.
fn refresh_cost(pane: &mut Pane, session: &Session, prices: &BTreeMap<String, Cost>) {
    pane.set_session_cost(Ledger::session_cost(&session.stem(), prices));
}

/// Enter the alternate screen with bracketed paste and disambiguated escape codes on.
fn enter_terminal() -> anyhow::Result<(DefaultTerminal, Option<tmux_override::TmuxGuard>)> {
    let terminal = ratatui::try_init()?;
    execute!(stdout(), EnableBracketedPaste)?;
    execute!(
        stdout(),
        PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
    )?;
    // The alternate screen is live, so the conditional rebind takes effect.
    Ok((terminal, override_shift_up()))
}

/// Leave the alternate screen, restoring the terminal modes and the cursor.
fn leave_terminal(terminal: &mut DefaultTerminal) -> anyhow::Result<()> {
    ratatui::try_restore()?;
    execute!(stdout(), PopKeyboardEnhancementFlags)?;
    execute!(stdout(), DisableBracketedPaste)?;
    Ok(terminal.show_cursor()?)
}

/// Leave a normal terminal (and the tmux binding restored) even on panic.
fn install_panic_hook() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_tmux();
        let _ = ratatui::try_restore();
        let _ = execute!(stdout(), DisableBracketedPaste);
        hook(info);
    }));
}

/// Parse a `/effort` argument, spelled exactly as the config file spells one.
fn effort_of(name: &str) -> Option<ReasoningEffort> {
    serde_json::from_value(serde_json::Value::String(name.to_string())).ok()
}

/// The user message recording one manual command and its framed output, so the
/// model reads the run like pasted text rather than a tool result.
///
/// The fence is four backticks long, so a fence marker inside a command or its
/// output cannot close it early.
fn manual_message(command: &str, framed: &str) -> String {
    format!(
        "{MANUAL_AT}\n\n````console\n$ {command}\n{}\n````",
        framed.trim_end()
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "the event loop reads best as one straight-line function"
)]
fn run(
    terminal: &mut DefaultTerminal,
    agent: &mut Agent,
    mut transcript: Transcript,
    session: &mut Session,
    pane: &mut Pane,
    config: &config::Config,
) -> anyhow::Result<()> {
    // The sandbox's grant root, for deciding which mentions need attaching.
    let cwd = std::env::current_dir()?;
    let prices = config.prices();
    refresh_cost(pane, session, &prices); // a resumed session's cost, if any
    // Forward terminal input onto the wake channel so the event loop has a single wait point.
    let (wake, wake_receiver) = mpsc::channel();
    std::thread::spawn({
        let sender = wake.clone();
        move || -> Option<()> {
            loop {
                let event = event::read().ok()?;
                sender.send(Wake::Input(event)).ok()?;
            }
        }
    });

    let (mut quit, mut perf_on, mut perf) = (false, false, Perf::default());
    // The registry every conversation registers in: the main turn's lever at startup,
    // each subagent's as the model spawns it.
    let agents = Agents::new({
        let sender = wake.clone();
        move |id, progress| {
            let _ = sender.send(Wake::Generation(id, progress));
        }
    });
    // Chat mode leaves the subagent tools unarmed: no `set_subagents`.
    if agent.mode() != ChatMode::Chat {
        agent.set_subagents(std::sync::Arc::new(agents.clone()));
    }
    agents.adopt(agent.handle());
    // A manual command's cancel lever, held while one runs; Esc and quit set it.
    let mut manual_cancel: Option<CancelToken> = None;
    // A plan switch deferred by a running turn, applied when the turn ends.
    let mut pending_plan: Option<bool> = None;
    // State-mutation time since the last frame.
    let mut work = Duration::ZERO;
    while !quit {
        let t0 = Instant::now();
        let done = terminal.draw(|frame| pane.render(frame, frame.area()))?;
        let frame = t0.elapsed() + std::mem::take(&mut work);
        if perf_on {
            pane.set_perf(Some(perf.frame(frame, done.buffer)));
        } else {
            pane.set_perf(None);
        }
        // Wait for the next event to apply, or skip redraw if there's nothing to do.
        let woke = if pane.animating() {
            wake_receiver.recv_timeout(Duration::from_millis(DRAW_INTERVAL_MS))
        } else {
            wake_receiver.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        match woke {
            Ok(Wake::Input(Event::Key(key))) => match pane.on_key(key) {
                Some(PaneEvent::Quit) => quit = true,
                // Esc with nothing open aborts the main turn or the manual command.
                // Subagents stay running unless `/stop`
                Some(PaneEvent::Cancel) => {
                    agents.cancel_main();
                    // Esc also cancels a plan switch still waiting for the turn.
                    pending_plan = None;
                    if let Some(token) = &manual_cancel {
                        token.cancel();
                    }
                }
                // Copy the selected text when we exit copy mode.
                Some(PaneEvent::Copy(text)) => clipboard::copy(&text)?,
                // Run the user's command unsandboxed on its own thread.
                Some(PaneEvent::Command(command)) => {
                    pane.manual_running(Some(command.clone()));
                    let token = CancelToken::new();
                    {
                        let token = token.clone();
                        let sender = wake.clone();
                        std::thread::spawn(move || {
                            let framed = manual_command(&command, &token);
                            let _ = sender.send(Wake::Command(framed));
                        });
                    }
                    manual_cancel = Some(token);
                }
                // Shift+Tab: toggle plan mode, exactly as `/plan` does.
                Some(PaneEvent::Plan) => {
                    let on = !pane.is_plan();
                    pending_plan = pane.set_plan(agent, &mut transcript, on)?;
                }
                // Enter approved the drafted plan: leave plan mode and start
                // the implementing turn, which may now write.
                Some(PaneEvent::Approve) => {
                    if agent.mode() != ChatMode::Chat {
                        pane.set_mode(Mode::Default);
                        agent.set_mode(ChatMode::Default);
                        transcript.set_reminder(None)?;
                        pane.note("plan approved · implementing");
                        pane.echo(prompts::PLAN_APPROVAL);
                        transcript.push_user(prompts::PLAN_APPROVAL.to_string())?;
                        // Rounds bill under the session's stem: name it first.
                        session.record(&transcript)?;
                        pane.start_turn(agent, false, &transcript, &wake);
                    }
                }
                Some(PaneEvent::PasteClipboard) => match clipboard::Paste::from_clipboard() {
                    Ok(clipboard::Paste::Image(image)) => pane.stage_image(image),
                    Ok(clipboard::Paste::Text(text)) => pane.on_paste(&text),
                    Err(error) => pane.note(format!("clipboard: {error}")),
                },
                Some(PaneEvent::Submit(draft)) => match draft.text.trim() {
                    // Clear the display and the model's memory of the session
                    "/clear" => {
                        pane.clear();
                        transcript.clear();
                        // The abandoned file stays as history; the next turn
                        // starts a fresh one.
                        session.reset();
                        // Its subagents die with it, reports included.
                        agents.clear();
                    }
                    "/quit" | "/exit" => quit = true,
                    "/perf" => {
                        perf_on = !perf_on;
                        perf = Perf::default();
                    }
                    // Toggle the coding sandbox's GPU grants for this session.
                    "/gpu" => {
                        if agent.mode() == ChatMode::Chat {
                            pane.note("chat has no sandbox to grant");
                        } else {
                            pane.note(format!(
                                "gpu: {}",
                                if agent.toggle_gpu() { "on" } else { "off" }
                            ));
                        }
                    }
                    // Stop one subagent without stopping anything else.
                    _ if let Some(arg) = draft.text.trim().strip_prefix("/stop") => {
                        match arg.trim().parse::<u64>() {
                            Ok(id) => {
                                agents.cancel(AgentId::from(id));
                                pane.note(format!("stop sent to subagent {id}"));
                            }
                            Err(_) => pane.note("usage: /stop <id> · /agents to list"),
                        }
                    }
                    // List the running subagents.
                    "/agents" => {
                        let running = agents.running();
                        let listed = if running.is_empty() {
                            "none".to_string()
                        } else {
                            running
                                .into_iter()
                                .map(|(id, task)| format!("{id}: {task}"))
                                .collect::<Vec<_>>()
                                .join(" · ")
                        };
                        pane.note(format!("subagents: {listed}"));
                    }
                    // Observe one subagent by swapping in its view temporarily.
                    _ if let Some(arg) = draft.text.trim().strip_prefix("/agent") => {
                        match arg.trim().parse::<u64>() {
                            Ok(id) => match agents.task(AgentId::from(id)) {
                                Some(task) => pane.observe(AgentId::from(id), &task),
                                None => pane.note(format!("no subagent {id} · /agents to list")),
                            },
                            Err(_) => pane.note("usage: /agent <id> · /agents to list"),
                        }
                    }
                    // A submitted `/resume` line means the chooser was closed;
                    // it opens by itself while the line is being typed.
                    _ if file_mentions::is_command(draft.text.trim(), "/resume") => {
                        pane.note("type /resume and pick a session as you type");
                    }
                    // A submitted `/rewind` line means the chooser was closed;
                    // it opens by itself while the line is being typed.
                    _ if file_mentions::is_command(draft.text.trim(), "/rewind") => {
                        pane.note("type /rewind and pick a turn as you type");
                    }
                    // A submitted `/model` line means the chooser was closed;
                    // it opens by itself while the line is being typed.
                    _ if file_mentions::is_command(draft.text.trim(), "/model") => {
                        pane.note("type /model and pick an agent as you type");
                    }
                    // Set how hard the model reasons.
                    _ if let Some(arg) = draft.text.trim().strip_prefix("/effort") => {
                        let arg = arg.trim();
                        match effort_of(arg) {
                            Some(effort) => {
                                agent.set_reasoning_effort(effort);
                                pane.note(format!("reasoning effort: {arg}"));
                            }
                            // Bare and unknown arguments both show the usage.
                            None => {
                                pane.note("usage: /effort none|minimal|low|medium|high|xhigh|max");
                            }
                        }
                    }
                    // Toggle plan mode: read-only research and planning.
                    "/plan" => {
                        let on = !pane.is_plan();
                        pending_plan = pane.set_plan(agent, &mut transcript, on)?;
                    }
                    _ if draft.text.trim().starts_with('/') => {
                        let commands = if agent.mode() == ChatMode::Chat {
                            "/clear /rewind /resume /model /effort /perf /quit"
                        } else {
                            "/clear /rewind /resume /model /plan /effort /agents /agent /stop /perf /gpu /quit"
                        };
                        pane.note(format!(
                            "unknown command {} · {commands}",
                            draft.text.split_whitespace().next().unwrap_or_default()
                        ));
                    }
                    _ => {
                        // A queued message drains into the record ahead of the
                        // fresh submit, joining its turn.
                        // An `ultrathink` in the line or the queue boosts this one turn.
                        let ultrathink =
                            draft.text.contains(ULTRATHINK) || pane.queue_has_ultrathink();
                        pane.drain_queued(&transcript, &cwd)?;
                        pane.record_draft(&transcript, draft, &cwd)?;
                        session.record(&transcript)?;
                        pane.start_turn(agent, ultrathink, &transcript, &wake);
                    }
                },
                // A session picked in the `/resume` chooser swaps the conversation
                //
                // We flush the full abandoned file so we can later resume.
                Some(PaneEvent::Resume(path)) => match session.reopen(&path) {
                    Ok((restored, resumed)) => {
                        let history = restored.replay();
                        *session = resumed;
                        transcript = restored;
                        // The restored record carries no preamble: a coding convo
                        // sends the current AGENTS.md again, as does `--resume`
                        let agents_md = if agent.mode() == ChatMode::Chat {
                            None
                        } else {
                            settings::Settings::load().agents_md(&cwd)
                        };
                        if let Some(doc) = &agents_md {
                            transcript.set_preamble(Some(&prompts::project_doc(doc)))?;
                        }
                        // The pane's rewind chooser follows the new record.
                        pane.set_conversation(&transcript);
                        // The restored record carries no reminder; plan mode
                        // outlives a resume, so re-arm it on the new transcript.
                        transcript
                            .set_reminder(pane.is_plan().then_some(prompts::PLAN_REMINDER))?;
                        pane.clear();
                        // The resumed conversation's subagents are not its:
                        // they die with the one it replaced.
                        agents.clear();
                        let name = path.file_stem().map_or_else(
                            || path.display().to_string(),
                            |stem| stem.to_string_lossy().into_owned(),
                        );
                        pane.note(format!("resumed {name}"));
                        if let Some(doc) = &agents_md {
                            pane.note(format!(
                                "loaded AGENTS.md from the working directory ({} bytes)",
                                doc.len()
                            ));
                        }
                        pane.extend(history);
                        // Usage gauge restores with the conversation.
                        if let Some((input, cached, output)) = Ledger::gauge_for(&name) {
                            pane.extend([Progress::Usage { input, cached, output }]);
                        }
                        refresh_cost(pane, session, &prices);
                    }
                    // A file too damaged to open just puts the error into our pane.
                    Err(error) => pane.note(error.to_string()),
                },
                Some(PaneEvent::Rewind { start, draft }) => {
                    // Abandoned subagents survive into the new session
                    transcript.rewind(start);
                    session.reset();
                    pane.clear();
                    pane.extend(transcript.replay());
                    let running = agents.running();
                    for (id, task) in &running {
                        pane.start_agent(*id, task);
                        // Re-open subagent transcripts so they're not just blank.
                        pane.child_event(
                            *id,
                            &Progress::ToolStart {
                                id: id.tag(),
                                name: AGENT_TOOL.to_string(),
                                arguments: task.clone(),
                            },
                        );
                    }
                    // The restored draft is the turn the numbering continues from
                    let base = if let Some(draft) = draft {
                        pane.set_draft(draft);
                        format!(
                            "rewound to turn {} · new session from here",
                            transcript.user_turns().len() + 1
                        )
                    } else {
                        "rewound to start of session · new session from here".to_string()
                    };
                    let suffix = match running.len() {
                        0 => String::new(),
                        1 => " · 1 subagent still running".to_string(),
                        n => format!(" · {n} subagents still running"),
                    };
                    pane.note(format!("{base}{suffix}"));
                }
                // An agent picked in the `/model` chooser: swap the endpoint,
                // the model, and the effort for the next turn.
                Some(PaneEvent::Model(choice)) => config.swap(&choice, agent, pane),
                None => {}
            },
            Ok(Wake::Input(Event::Paste(text))) => pane.on_paste(&text),
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("event channel closed"),
            // A manual command finished: echo it, then record the exchange as user msg
            Ok(Wake::Command(framed)) => {
                manual_cancel = None;
                if let Some(command) = pane.manual_done(&framed) {
                    transcript.push_user(manual_message(&command, &framed))?;
                    session.record(&transcript)?;
                }
            }
            // Update the pane as progress arrives and time it into `work`.
            Ok(Wake::Generation(id, progress)) => {
                let ping = Instant::now();
                if id == MAIN {
                    on_main_event(
                        pane,
                        agent,
                        &mut transcript,
                        session,
                        &agents,
                        &cwd,
                        &wake,
                        &mut pending_plan,
                        &prices,
                        &progress,
                    )?;
                } else {
                    on_child_event(
                        pane,
                        agent,
                        &agents,
                        session,
                        &transcript,
                        &wake,
                        &prices,
                        id,
                        &progress,
                    )?;
                }
                work += ping.elapsed();
            }
            // Resizes are handled at render time (see Pane::render); the redraw
            // timer just loops around and draws again.
            Ok(Wake::Input(_)) | Err(RecvTimeoutError::Timeout) => {}
        }
    }
    // A quit mid-generation keeps the partial turn; in-flight requests (if
    // any) are reconstructed or repaired in the transcript.
    session.record(&transcript)?;
    // A quit mid-manual-command kills it rather than orphaning the group.
    if let Some(token) = manual_cancel {
        token.cancel();
    }
    Ok(())
}

/// Apply one MAIN event: the pane, the record, the session. A terminal event
/// ends the turn, delivers pending subagent reports, and requeues.
#[allow(
    clippy::too_many_arguments,
    reason = "the event touches every arm of the loop's state"
)]
fn on_main_event(
    pane: &mut Pane,
    agent: &mut Agent,
    transcript: &mut Transcript,
    session: &mut Session,
    agents: &Agents,
    cwd: &Path,
    wake: &Sender<Wake>,
    pending_plan: &mut Option<bool>,
    prices: &BTreeMap<String, Cost>,
    progress: &Progress,
) -> anyhow::Result<()> {
    // When the turn ends the worker has already recorded the entire turn
    if progress.is_terminal() {
        pane.set_generating(false);
        // A finished plan in plan mode is ready for Enter to approve
        pane.set_plan_ready(matches!(progress, Progress::Done { .. }));
        // A plan switch queued mid-turn takes effect now, ahead of
        // any queued message that starts the next turn.
        if let Some(on) = pending_plan.take() {
            pane.set_plan(agent, transcript, on)?;
        }
        // A failure also resolves anything still running, then
        // shows the error.
        if let Progress::Failed(error) = progress {
            pane.fail_pending(error);
            pane.append_span(&Span::styled(error.clone(), DIM_STYLE));
        }
        let requeued = if matches!(progress, Progress::Done { .. } | Progress::Cancelled) {
            // Pending subagent reports deliver together as
            // one turn; a queued user message follows when
            // that turn ends.
            pane.deliver_reports(agents, agent, transcript, wake)?
                || pane.requeue(agent, transcript, cwd, wake)?
        } else {
            pane.spill_queued();
            false
        };
        // A cancelled turn keeps its streamed partial message + notify.
        // (The pane already spilled any queued message when
        // Esc landed. A cancel is a take-back.)
        if matches!(progress, Progress::Cancelled) && !requeued {
            pane.note("⎋ cancelled");
        }
        session.record(transcript)?;
    } else {
        // Each billed round refreshes the cost block.
        if matches!(progress, Progress::Usage { .. }) {
            refresh_cost(pane, session, prices);
        }
        pane.apply(progress);
    }
    Ok(())
}

/// Apply one child event: its box, its spend, and, once it has ended, its report.
/// Apply one child event: its box, its spend, and, once it has ended, its report.
#[allow(
    clippy::too_many_arguments,
    reason = "the event touches every arm of the loop's state"
)]
fn on_child_event(
    pane: &mut Pane,
    agent: &Agent,
    agents: &Agents,
    session: &mut Session,
    transcript: &Transcript,
    wake: &Sender<Wake>,
    prices: &BTreeMap<String, Cost>,
    id: AgentId,
    progress: &Progress,
) -> anyhow::Result<()> {
    pane.child_event(id, progress);
    match progress {
        Progress::ToolStart { name, arguments, .. } => {
            if name == AGENT_TOOL {
                pane.start_agent(id, arguments);
            } else {
                pane.touch_agent(id, name, arguments);
            }
        }
        _ if progress.is_terminal() => {
            // Peek, don't claim: the outcome is read for the box, and claiming waits
            // for delivery, so a `wait` inside this turn could still take the report
            // for itself.
            let (report, exit) = agents
                .with_outcome(id, |outcome| {
                    (outcome.report(), matches!(outcome, Outcome::Done(_)).then_some(0))
                })
                .unwrap_or_else(|| ("report delivered through wait".to_string(), Some(0)));
            // The id queues either way: the report's delivery ends any observation of
            // ion of it, and a `wait`-claimed one still retires its view in the sweep.
            pane.report(id);
            pane.finish_agent(id, report, exit);
            // Idle: the reports start their turn now.
            // Busy: the running turn's end delivers them.
            if !pane.is_generating() {
                // The reports' turn bills under the session: name it first.
                session.record(transcript)?;
                pane.deliver_reports(agents, agent, transcript, wake)?;
            }
        }
        // A child's spend meters into the status line's agent total and cost.
        Progress::Usage { output, .. } => {
            pane.add_child_output(*output);
            refresh_cost(pane, session, prices);
        }
        _ => {}
    }
    Ok(())
}
