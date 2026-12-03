//! `Pane` object stores data and rendering logic for the terminal interface.

mod copy;
mod digest;
mod editor;
mod markdown;
mod spinners;
mod transcript;
mod wrap;

use itertools::Itertools;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::{Frame, symbols};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::time::Instant;
use tart_agents::{
    AGENT_TOOL, Agent, AgentId, Agents, ChatMode, ImageAttachment, MAIN, Progress, ReasoningEffort,
    Transcript as Conversation, TurnHandle, prompts,
    usage::{Dollars, Money},
};
use unicode_segmentation::UnicodeSegmentation;

pub(crate) use editor::{Editor, g_to_byte, graphemes};

use crate::attachments;
use crate::clipboard::Selection;
use crate::config::AgentChoice;
use crate::file_mentions::{self, FilePopup, Picker};
use crate::recorded::REPORTS_AT;
use crate::session_picker::{derive_query as session_query, session_picker};
use crate::turn_picker::rewind_picker;
use copy::{CopyCursor, clamp_cell, window_top};
use transcript::Transcript;
pub(crate) use wrap::ULTRATHINK;
use wrap::wrap_draft;

pub(crate) use wrap::grapheme_width;

pub const PROMPT: &str = "❯ ";
/// Cells before the editor starts (the prompt symbol's width).
const GUTTER: u16 = 2;

pub const DIM_STYLE: Style = Style::new().fg(Color::DarkGray);
/// The highlight for the transcript's actionable hints.
pub(crate) const HIGHLIGHT_STYLE: Style = Style::new().fg(Color::Blue);
const PROMPT_STYLE: Style = Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD);

/// The prompt glyph while the `!` manual-command mode is on: also 2 cells.
const BANG_PROMPT: &str = "! ";
/// The bang glyph's color, matching the frame it announces.
const BANG_STYLE: Style = Style::new().fg(Color::Magenta).add_modifier(Modifier::BOLD);
/// The rules' color while the mode is on or a run is in flight; see [`reframe`].
const BANG_RULE: Color = Color::Magenta;

/// The prompt glyph while plan mode is on: also 2 cells.
const PLAN_PROMPT: &str = "◇ ";
/// The plan glyph's color, matching the frame it announces.
const PLAN_STYLE: Style = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
/// The rules' color while plan mode is on; see [`reframe`].
const PLAN_RULE: Color = Color::Yellow;

/// The copy cursor and the editor caret are the cell under them, inverted.
const CURSOR_STYLE: Style = Style::new().add_modifier(Modifier::REVERSED);

#[derive(Debug, PartialEq)]
pub(crate) struct Draft {
    pub(crate) text: String,
    pub(crate) images: Vec<ImageAttachment>,
}

impl Draft {
    fn label(&self) -> String {
        ImageAttachment::describe(&self.text, self.images.len())
    }
}

#[cfg(test)]
impl From<&str> for Draft {
    fn from(text: &str) -> Self {
        Self {
            text: text.to_string(),
            images: Vec::new(),
        }
    }
}

/// Key results the pane cannot handle itself.
#[derive(Debug, PartialEq)]
pub enum PaneEvent {
    Submit(Draft),
    PasteClipboard,
    /// A manual command the user types, ready to run unsandboxed.
    Command(String),
    /// Text chosen in copy mode, ready for the clipboard.
    Copy(String),
    /// A session picked in the `/resume` chooser, ready to swap to.
    Resume(PathBuf),
    /// A rewind point picked in the `/rewind` chooser, ready to cut the record
    /// back to `start` and restore `draft` to the composer.
    Rewind {
        start: usize,
        draft: Option<Draft>,
    },
    /// An agent picked in the `/model` chooser, ready to switch to.
    Model(AgentChoice),
    /// Esc with nothing open, with a turn or a manual command in flight.
    Cancel,
    /// Shift+Tab or `/plan`: toggle plan mode, moving the agent's mode with it.
    Plan,
    /// Enter on an empty draft approved the drafted plan.
    Approve,
    Quit,
}

/// One wake source for the event loop.
pub enum Wake {
    /// Terminal input, read on its own thread.
    Input(Event),
    /// Progress from a background generation, tagged with the agent that ran it.
    Generation(AgentId, Progress),
    /// A finished manual command's framed output.
    Command(String),
}

/// The composer's mode: exactly one at a time.
///
/// `Bang` and `Plan` cannot both be on, and the glyph and frame each show the current
/// mode. Changes to or from [`Mode::Plan`] always travel through the front end
/// (via [`PaneEvent::Plan`] or [`PaneEvent::Approve`]) so the agent's chat mode moves
/// with them; `Bang` is only triggered on the TUI side, as it doesn't impact the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Ordinary chat with the agent.
    #[default]
    Default,
    /// The `!` manual-command mode, allowing user-triggered shell commands.
    Bang,
    /// Plan mode: read-only research, with Enter approving a drafted plan.
    Plan,
}

/// The popup over the prompt, when one is open.
pub(crate) enum Popup {
    /// The `@file` typeahead over the working directory.
    Files(FilePopup),
    /// The `/resume` chooser over past sessions.
    Sessions(Picker<PathBuf>),
    /// The `/model` chooser over configured agents.
    Models(Picker<AgentChoice>),
    /// The `/rewind` chooser over this conversation's user turns.
    Turns(Picker<(usize, Option<String>)>),
}

impl Popup {
    /// Arrows move the highlight; whether Tab/Enter accepts.
    fn key(&mut self, code: KeyCode) -> bool {
        match self {
            Popup::Files(popup) => match code {
                KeyCode::Up => popup.select_prev(),
                KeyCode::Down => popup.select_next(),
                _ => {}
            },
            // The typed choosers all key alike.
            Popup::Sessions(picker) => Self::chooser_key(picker, code),
            Popup::Models(picker) => Self::chooser_key(picker, code),
            Popup::Turns(picker) => Self::chooser_key(picker, code),
        }
        matches!(code, KeyCode::Tab | KeyCode::Enter)
    }

    /// Arrows move a typed chooser's highlight.
    fn chooser_key<T>(picker: &mut Picker<T>, code: KeyCode) {
        match code {
            KeyCode::Up => picker.select_prev(),
            KeyCode::Down => picker.select_next(),
            _ => {}
        }
    }

    /// Draw the popup above `anchor`, titled for its chooser; `bang` swaps the typeahead.
    fn render(&mut self, frame: &mut Frame, anchor: Rect, bang: bool) {
        let hint = if bang {
            "↑↓ select · Tab insert · Esc close"
        } else {
            "↑↓ select · Tab/Enter insert · Esc close"
        };
        match self {
            Popup::Files(popup) => popup.render(frame, anchor, "files", hint),
            Popup::Sessions(picker) => {
                picker.render(frame, anchor, "sessions", "↑↓ select · Enter resume · Esc close");
            }
            Popup::Models(picker) => {
                picker.render(frame, anchor, "models", "↑↓ select · Enter switch · Esc close");
            }
            Popup::Turns(picker) => {
                picker.render(frame, anchor, "rewind", "↑↓ select · Enter rewind · Esc close");
            }
        }
    }
}

/// One finished response's token usage, as shown on the status line.
#[derive(Clone, Copy)]
struct Usage {
    /// All input tokens, cached included.
    input: u64,
    /// The input tokens served from the prompt cache.
    cached: u64,
    /// The tokens the model generated.
    output: u64,
}

/// One manual command in flight.
struct ManualCommand {
    /// The text of the command
    command: String,
    /// A timestamp for when the command started
    started: Instant,
}

/// The TUI interface.
#[derive(Default)]
pub struct Pane {
    /// Input interface for the `Pane`.
    prompt: Editor,
    images: Vec<ImageAttachment>,
    /// Conversation history.
    transcript: Transcript,
    /// A `CopyCursor` in copymode, or `None` otherwise.
    copy: Option<CopyCursor>,
    /// The `@file` typeahead or a `/command` chooser, while one is present
    popup: Option<Popup>,
    /// Where `/resume` lists sessions from: the sessions root and project.
    session_dir: Option<(PathBuf, PathBuf)>,
    /// Whether this pane runs in chat mode, where plan mode does not exist.
    chat: bool,
    /// The conversation `/rewind` lists turns from; re-pointed on a `/resume`
    conversation: Option<Conversation>,
    /// The agents `/model` lists, from the agents file.
    models: Vec<AgentChoice>,
    /// The `/perf` stats line, shown on the bottom rule row; `None` when off.
    perf: Option<String>,
    /// The last response's token usage.
    usage: Option<Usage>,
    /// The model's context window, from the agents file.
    context_tokens: Option<u64>,
    /// When the generating turn started; `None` when the model is idle.
    /// Enter keeps the draft while set, and the status rule's spinner runs
    /// off the elapsed time for a steady frame rate.
    spin: Option<Instant>,
    /// The subagents with a box open, one per spinner slot.
    slots: [Option<(AgentId, Instant)>; spinners::AGENTS.len()],
    /// The subagent whose view the transcript area shows in place of the main
    /// one; see [`Pane::observe`].
    observing: Option<AgentId>,
    /// Every subagent's view, painting from its spawn: the registry's record
    /// holds only completed rounds, so the round in flight — the very one
    /// worth watching — lives here or nowhere. A view retires with its
    /// child's report.
    children: Vec<(AgentId, Transcript)>,
    /// The composer's mode: ordinary chat, `!` commands, or plan mode.
    mode: Mode,
    /// A plan has landed in plan mode, so Enter would approve it.
    plan_ready: bool,
    /// A manual command in flight, holding the purple frame until its output lands.
    manual: Option<ManualCommand>,
    /// The messages queued while a turn runs.
    queued: VecDeque<Draft>,
    /// The finished subagents whose reports await delivery.
    ///
    /// All pending reports deliver together as one message, unless a `wait`
    /// claimed one first.
    reports: Vec<AgentId>,
    /// Output tokens the subagents have spent, metered apart from the main
    /// turn's own usage.
    child_tokens: u64,
    /// The session's tracked cost, when a priced model has a specific amount.
    session_cost: Option<Money>,
    /// The agent's turn lever: queueing a message cancels the running turn.
    control: TurnHandle,
}

impl Pane {
    pub fn on_key(&mut self, key: KeyEvent) -> Option<PaneEvent> {
        // Press and Repeat drive the app, Release is not important/useful.
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return None;
        }
        let event = self.route(key);
        // The popups track the draft, except in copy mode.
        if self.copy.is_none() {
            self.sync_popup(Some(&key));
        }
        event
    }

    /// Update a popup based on input keystrokes (e.g. `@` opens, `Esc` closes).
    fn sync_popup(&mut self, key: Option<&KeyEvent>) {
        // Bang mode completes the argument under the caret as a file, bash's
        // default for arguments, so neither prefix popup applies: an `@` or a
        // leading `/resume` is just text in a command.
        if matches!(self.mode, Mode::Bang) {
            self.sync_completion(false);
            return;
        }
        match file_mentions::command_query(&self.prompt, "/model") {
            // The `/model` chooser, mirroring the `/resume` arm below.
            Some(query) => {
                if let Some(Popup::Models(picker)) = &mut self.popup {
                    picker.set_query(query);
                } else if key.is_some_and(|key| key.code != KeyCode::Esc) && !self.models.is_empty()
                {
                    let picks: Vec<_> = self
                        .models
                        .iter()
                        .map(|choice| (choice.clone(), choice.to_string()))
                        .collect();
                    self.popup = Some(Popup::Models(Picker::from_picks(picks, query)));
                }
            }
            None => match file_mentions::command_query(&self.prompt, "/rewind") {
                // The `/rewind` chooser, over this conversation's own turns.
                Some(query) => {
                    if let Some(Popup::Turns(picker)) = &mut self.popup {
                        picker.set_query(query);
                    } else if key.is_some_and(|key| key.code != KeyCode::Esc) {
                        self.popup = self
                            .conversation
                            .as_ref()
                            .and_then(|conversation| rewind_picker(conversation, query))
                            .map(Popup::Turns);
                    }
                }
                None => match session_query(&self.prompt) {
                    Some(query) => {
                        if let Some(Popup::Sessions(picker)) = &mut self.popup {
                            picker.set_query(query);
                        } else if key.is_some_and(|key| key.code != KeyCode::Esc) {
                            self.popup = self
                                .session_dir
                                .as_ref()
                                .and_then(|(root, project)| session_picker(root, project, query))
                                .map(Popup::Sessions);
                        }
                    }
                    None => {
                        file_mentions::update(
                            &mut self.popup,
                            file_mentions::derive_query(&self.prompt),
                            key.is_some_and(file_mentions::rearm),
                        );
                    }
                },
            },
        }
    }

    /// One key the open popup owns: arrows move the highlight, Tab/Enter accepts.
    fn popup_key(&mut self, key: KeyEvent) -> Option<PaneEvent> {
        self.popup
            .as_mut()?
            .key(key.code)
            .then(|| self.accept_popup())
            .flatten()
    }

    /// Close the open popup and apply its highlighted row.
    fn accept_popup(&mut self) -> Option<PaneEvent> {
        // Completed files close the popup, but completed *folders* may not
        match self.popup.take() {
            Some(Popup::Sessions(picker)) => {
                if self.spin.is_none()
                    && let Some(path) = picker.selected().cloned()
                {
                    self.clear_prompt();
                    return Some(PaneEvent::Resume(path));
                }
            }
            Some(Popup::Models(picker)) => {
                if let Some(choice) = picker.selected() {
                    let choice = choice.clone();
                    self.prompt.clear();
                    return Some(PaneEvent::Model(choice));
                }
            }
            // /rewind must wait for idle like /resume, otherwise we could break history
            Some(Popup::Turns(picker)) => {
                if self.spin.is_none()
                    && self.manual.is_none()
                    && let Some((start, draft)) = picker.selected().cloned()
                {
                    self.clear_prompt();
                    let draft = draft.map(|text| Draft {
                        text,
                        images: self
                            .conversation
                            .as_ref()
                            .map_or_else(Vec::new, |c| c.user_images(start)),
                    });
                    return Some(PaneEvent::Rewind { start, draft });
                }
            }
            Some(Popup::Files(popup)) => {
                // A mention replaces its `@` word, or a completion its argument.
                let into_directory = if matches!(self.mode, Mode::Bang) {
                    popup.accept_argument(&mut self.prompt)
                } else {
                    popup.accept(&mut self.prompt)
                };
                if into_directory {
                    self.popup = Some(Popup::Files(popup));
                }
            }
            None => {}
        }
        None
    }

    /// Key routing without the popup bookkeeping.
    #[allow(clippy::too_many_lines, reason = "This control should be in one place")]
    fn route(&mut self, key: KeyEvent) -> Option<PaneEvent> {
        // Copy mode takes every key first, so the draft is immutable while scrolling
        if let Some(cursor) = self.copy {
            match key.code {
                // q or Esc leaves copy mode.
                KeyCode::Char('q' | 'Q') | KeyCode::Esc => self.copy = None,
                // Space (unconditionally) begins a selection at the current position
                KeyCode::Char(' ') => {
                    self.copy = Some(CopyCursor {
                        anchor: Some((cursor.row, cursor.col)),
                        ..cursor
                    });
                }
                // Enter copies the selection to clipboard and exits copy mode.
                KeyCode::Enter => {
                    let text = Selection::between(cursor.anchor, (cursor.row, cursor.col))
                        .map(|selection| selection.text(self.transcript.rows()))
                        .filter(|text| !text.is_empty());
                    self.copy = None;
                    if let Some(text) = text {
                        return Some(PaneEvent::Copy(text));
                    }
                }
                _ => self.copy = Some(cursor.moved(self.transcript.rows(), key.code)),
            }
            return None;
        }
        // The observed subagent takes plain keys so Esc or `q` quit to main convo.
        if self.observing.is_some() && !key.modifiers.contains(KeyModifiers::CONTROL) {
            if matches!(key.code, KeyCode::Esc | KeyCode::Char('q' | 'Q')) {
                self.observing = None;
            }
            return None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c' | 'd') => return Some(PaneEvent::Quit),
                // Ctrl+Left walks back out of an observed subagent, mirroring
                // the hint row; the composer claims no ctrl+arrow of its own.
                KeyCode::Left if self.observing.is_some() => self.observing = None,
                KeyCode::Char('u') => self.clear_prompt(),
                KeyCode::Char('v')
                    if self.observing.is_none() && !matches!(self.mode, Mode::Bang) =>
                {
                    return Some(PaneEvent::PasteClipboard);
                }
                // The rendered row's edges, crossing onto the neighboring row
                // when already at one.
                KeyCode::Char('a') => self.prompt.home(),
                KeyCode::Char('e') => self.prompt.end(),
                // ⌃Y steps the draft back one edit group
                KeyCode::Char('y') => self.prompt.undo(),
                // Toggle the thinking run's visibility for the currently viewed agent
                KeyCode::Char('t') => self.view().toggle_thinking(),
                // Toggle expanding the tool outputs' collapsed middles.
                KeyCode::Char('o') => self.view().toggle_expand(),
                _ => {}
            }
            return None;
        }
        // A queued message claims Option+Up before the draft jump, moving
        // the queue into the composer for editing; Enter re-queues the edited
        // draft as a new message.
        if key.code == KeyCode::Up
            && key.modifiers.contains(KeyModifiers::ALT)
            && !self.queued.is_empty()
        {
            self.spill_queued();
            return None;
        }
        // macOS word/line bindings (Option/Cmd + arrows/Backspace); unclaimed
        // Option-chars fall through to `insert_char`.
        if crate::keybinds::mac_modifiers(&mut self.prompt, &key) {
            return None;
        }
        // Popups take the arrow keys, Tab, and Enter before the events hit the pane
        let claimed = match key.code {
            KeyCode::Up | KeyCode::Down | KeyCode::Tab => true,
            KeyCode::Enter => !matches!(self.mode, Mode::Bang),
            _ => false,
        };
        if self.popup.is_some() && !key.modifiers.contains(KeyModifiers::ALT) && claimed {
            return self.popup_key(key);
        }
        match key.code {
            KeyCode::Enter if key.modifiers.contains(KeyModifiers::ALT) => self.prompt.new_line(),
            // Classify manual commands BEFORE queueing
            KeyCode::Enter if matches!(self.mode, Mode::Bang) => return self.submit_bang(),
            // A draft mid-generation queues for the next turn, interrupting it,
            // but slash commands still have to wait.
            // `/agent` is the an exception, as it only modifies the user's view.
            KeyCode::Enter if self.spin.is_some() => {
                let text = self.prompt.text();
                let trimmed = text.trim();
                if file_mentions::is_command(trimmed, "/agent") {
                    return self.submit();
                }
                if (!trimmed.is_empty() || !self.images.is_empty()) && !trimmed.starts_with('/') {
                    let images = std::mem::take(&mut self.images);
                    self.queue_message(Draft { text, images });
                    self.clear_prompt();
                    self.prompt.forget_undo();
                }
            }
            KeyCode::Enter => return self.submit(),
            // Esc with nothing to close cancels the turn or a manual command,
            // and dismisses an offered plan approval without leaving plan mode.
            KeyCode::Esc => {
                self.plan_ready = false;
                if !self.escape() && (self.spin.is_some() || self.manual.is_some()) {
                    if self.spin.is_some() {
                        self.spill_queued();
                    }
                    return Some(PaneEvent::Cancel);
                }
            }
            KeyCode::Up if key.modifiers.contains(KeyModifiers::SHIFT) => {
                self.copy = Some(CopyCursor::enter(self.transcript.rows().len()));
            }
            // Shift+Tab toggles plan mode. Plain terminals send BackTab; a
            // kitty-enhanced one sends Tab with SHIFT, so both are valid.
            KeyCode::BackTab if !matches!(self.mode, Mode::Bang) && !self.chat => {
                return Some(PaneEvent::Plan);
            }
            KeyCode::Tab
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    && !matches!(self.mode, Mode::Bang)
                    && !self.chat =>
            {
                return Some(PaneEvent::Plan);
            }
            // Tab completes the argument under the caret as a file
            KeyCode::Tab if matches!(self.mode, Mode::Bang) => self.sync_completion(true),
            // `!` on an empty draft enters the manual-command mode; anywhere
            // else (or with the mode already on) it is an ordinary character.
            KeyCode::Char('!') if !matches!(self.mode, Mode::Bang) && self.draft_is_empty() => {
                self.mode = Mode::Bang;
            }
            KeyCode::Char(c) => self.prompt.insert_char(c),
            KeyCode::Tab => self.prompt.insert_char('\t'),
            // An empty draft's backspace leaves the mode instead of deleting.
            KeyCode::Backspace if matches!(self.mode, Mode::Bang) && self.draft_is_empty() => {
                self.mode = Mode::Default;
            }
            KeyCode::Backspace
                if self.prompt.line == 0 && self.prompt.g == 0 && !self.images.is_empty() =>
            {
                self.images.pop();
            }
            KeyCode::Backspace => self.prompt.backspace(),
            KeyCode::Left => self.prompt.left(),
            KeyCode::Right => self.prompt.right(),
            KeyCode::Up => self.prompt.up(),
            KeyCode::Down => self.prompt.down(),
            KeyCode::Home => self.prompt.home(),
            KeyCode::End => self.prompt.end(),
            _ => {}
        }
        None
    }

    /// Pastes end up in the prompt box, newlines included.
    pub fn on_paste(&mut self, text: &str) {
        if self.copy.is_none() && self.observing.is_none() {
            // A pasted command starting with the marker enters the mode.
            if !matches!(self.mode, Mode::Bang)
                && self.draft_is_empty()
                && let Some(command) = text.strip_prefix('!')
            {
                self.mode = Mode::Bang;
                self.prompt.insert_str(command);
            } else {
                self.prompt.insert_str(text);
            }
            // A paste refilters an open popup but never opens one.
            self.sync_popup(None);
        }
    }

    /// Close the file popup, else leave copy mode. Returns whether anything was closed.
    pub fn escape(&mut self) -> bool {
        self.popup.take().is_some() || self.copy.take().is_some()
    }

    /// Paint one event into the tui
    pub fn apply(&mut self, progress: &Progress) {
        match progress {
            Progress::User(text) => {
                self.echo(text);
                self.begin_response();
            }
            Progress::Usage { input, cached, output } => {
                self.set_usage(*input, *cached, *output);
            }
            // A transient note sits in the status line until sent, and every other arm
            // is the conversation's own, shared with the observed views below.
            _ => Self::paint(&mut self.transcript, progress),
        }
    }

    /// Paint one event into a conversation's view.
    #[inline]
    fn paint(view: &mut Transcript, progress: &Progress) {
        match progress {
            Progress::Thinking(text) => view.append_thinking(text),
            Progress::Answer(text) => view.append(text),
            Progress::Note(text) => view.note(text),
            Progress::ToolStart { id, name, arguments } if name != AGENT_TOOL => {
                view.start_tool(id.clone(), name.clone(), arguments.clone());
            }
            Progress::ToolOutput { id, output, exit } => {
                view.finish_tool(id, output.clone(), *exit);
            }
            Progress::Done { .. } => view.note("done"),
            Progress::Failed(error) => view.note(format!("failed: {error}")),
            Progress::Cancelled => view.note("cancelled"),
            _ => {}
        }
    }

    /// Append a dim system line to the UI that is excluded from the sessions record.
    pub fn note<S: Into<String>>(&mut self, text: S) {
        self.transcript.note(text);
    }

    /// Append a styled streaming fragment outside the answer.
    pub fn append_span(&mut self, span: &Span<'static>) {
        self.transcript.append_span(span);
    }

    /// Retire the previous response's thinking; see [`Transcript::begin_response`].
    pub fn begin_response(&mut self) {
        self.transcript.begin_response();
    }

    /// Open a subagent's running box on its task; see [`Transcript::start_agent`].
    pub fn start_agent(&mut self, id: AgentId, arguments: &str) {
        // A returning id keeps its slot; a new one takes the first free slot.
        let taken = |slot: &Option<(AgentId, Instant)>| slot.is_some_and(|(sid, _)| sid == id);
        if !self.slots.iter().any(taken)
            && let Some(slot) = self.slots.iter_mut().find(|slot| slot.is_none())
        {
            *slot = Some((id, Instant::now()));
        }
        self.transcript.start_agent(id.tag(), arguments.to_string());
    }

    /// Append a subagent's latest call to its box; see [`Transcript::touch_agent`].
    pub fn touch_agent(&mut self, id: AgentId, name: &str, arguments: &str) {
        self.transcript.touch_agent(&id.tag(), name, arguments);
    }

    /// Resolve the subagent's box with its report; see [`Transcript::finish_tool`].
    pub fn finish_agent(&mut self, id: AgentId, output: String, exit: Option<i32>) {
        // The slot frees for the next arrival, wherever the agent sat.
        if let Some(slot) = self
            .slots
            .iter_mut()
            .find(|slot| slot.is_some_and(|(sid, _)| sid == id))
        {
            *slot = None;
        }
        self.finish_tool(&id.tag(), output, exit);
    }

    /// Show the subagent `id`'s view in place of the main one.
    pub fn observe(&mut self, id: AgentId, task: &str) {
        if !self.children.iter().any(|(bid, _)| *bid == id) {
            self.children.push((
                id,
                Transcript::titled(&format!("{} · {}", id.tag(), clip_line(task, ONE_LINE_CAP))),
            ));
        }
        self.observing = Some(id);
    }

    /// Take one of a subagent's events into its view, painting as it arrives.
    pub fn child_event(&mut self, id: AgentId, progress: &Progress) {
        if let Some((_, view)) = self.children.iter_mut().find(|(bid, _)| *bid == id) {
            Self::paint(view, progress);
            return;
        }
        let Progress::ToolStart { name, arguments, .. } = progress else {
            return;
        };
        if name == AGENT_TOOL {
            self.children.push((
                id,
                Transcript::titled(&format!(
                    "{} · {}",
                    id.tag(),
                    clip_line(arguments, ONE_LINE_CAP)
                )),
            ));
        }
    }

    /// The currently-visible transcript: the observed subagent's, or the main one's.
    fn view(&mut self) -> &mut Transcript {
        self.observing
            .and_then(|id| self.children.iter_mut().find(|(bid, _)| *bid == id))
            .map_or(&mut self.transcript, |(_, view)| view)
    }

    /// Fill in the pending invocation; see [`Transcript::finish_tool`].
    pub fn finish_tool(&mut self, id: &str, output: String, exit: Option<i32>) {
        self.transcript.finish_tool(id, output, exit);
    }

    /// Resolve still-running invocations; see [`Transcript::fail_pending`].
    pub fn fail_pending(&mut self, reason: &str) {
        self.transcript.fail_pending(reason);
    }

    /// Record one response's token usage for the status line.
    pub const fn set_usage(&mut self, input: u64, cached: u64, output: u64) {
        self.usage = Some(Usage { input, cached, output });
    }

    /// Record the model's context window, from the agents file; `None` leaves
    /// the status line's gauge without a window.
    pub const fn set_context_tokens(&mut self, tokens: Option<u64>) {
        self.context_tokens = tokens;
    }

    /// Record the session's tracked cost, from the ledger; `None` drops the price block
    pub const fn set_session_cost(&mut self, cost: Option<Money>) {
        self.session_cost = cost;
    }

    /// Name the agents `/model` picks from, from the agents file.
    pub fn set_models(&mut self, models: Vec<AgentChoice>) {
        self.models = models;
    }

    /// Name the directory `/resume` picks sessions from.
    pub fn set_session_dir(&mut self, root: PathBuf, project: PathBuf) {
        self.session_dir = Some((root, project));
    }

    /// Mark the pane as running in chat mode, where plan mode does not exist.
    pub const fn set_chat(&mut self, chat: bool) {
        self.chat = chat;
    }

    /// Name the conversation `/rewind` picks rewind points from.
    pub fn set_conversation(&mut self, conversation: &Conversation) {
        self.conversation = Some(conversation.clone());
    }

    /// The status line's text: the context size against the model's window,
    /// with the cache share when the provider reports one.
    fn status_text(&self) -> Option<String> {
        let usage = self.usage?;
        let context = usage.input + usage.output;
        let mut parts = vec![match self.context_tokens {
            Some(window) => format!("{} / {}", token_count(context), token_count(window)),
            None => token_count(context),
        }];
        if usage.cached > 0 && usage.input > 0 {
            // draughts king character for the cache: white below 95%, black below.
            let share = usage.cached * 100 / usage.input;
            parts.push(format!("{share}% {}", if share < 95 { "⛁" } else { "⛃" }));
        }
        if self.child_tokens > 0 {
            parts.push(format!("{} in agents", token_count(self.child_tokens)));
        }
        if let Some(cost) = self.session_cost {
            parts.push(Dollars(cost).to_string());
        }
        Some(parts.join(" · "))
    }

    /// The status rule's current spinner frame, or None while idle.
    fn spinner(&self) -> Option<&'static str> {
        let started = self
            .spin
            .or_else(|| self.manual.as_ref().map(|manual| manual.started))?;
        Some(spinners::main_dots(started.elapsed().as_millis()))
    }

    /// Whether the frame still needs updates as time passes.
    pub fn animating(&self) -> bool {
        self.spin.is_some() || self.manual.is_some() || self.slots.iter().any(Option::is_some)
    }

    /// The bottom rule's right-aligned block while subagents run.
    ///
    /// One cell per slot up to the highest occupied one, so each set of agent
    /// dispatches is grouped fairly naturally. Once later agents start to exit, the
    /// space is cleared for the next round of launches.
    fn agent_block(&self) -> Option<String> {
        let slots = &self.slots[..=self.slots.iter().rposition(Option::is_some)?];
        let cells: Vec<char> = slots
            .iter()
            .zip(spinners::AGENTS)
            .rev()
            .map(|(occ, table)| occ.map_or(' ', |(_, at)| table.frame(at.elapsed().as_millis())))
            .collect();
        Some(format!("[{}]", cells.iter().join(" ")))
    }

    /// The bottom rule's badge while a manual command runs: `! <command>`.
    fn manual_command_badge(&self, width: u16) -> Option<String> {
        self.manual.as_ref().map(|manual| {
            // The badge reads `[ ! <command> ]` after the spinner's three cells.
            let budget = width.saturating_sub(9) as usize;
            let command = manual.command.replace('\n', " ");
            format!("! {}", ellipsize(&command, budget))
        })
    }

    /// The bottom rule's badge while plan mode is on, replacing the token gauge.
    fn plan_badge(&self, width: u16) -> Option<String> {
        if !matches!(self.mode, Mode::Plan) {
            return None;
        }
        let text = if self.plan_ready {
            "plan · ⏎ approve · esc revise"
        } else {
            "plan · read-only"
        };
        // The badge reads `[ <text> ]` after the spinner's three cells.
        Some(ellipsize(text, width.saturating_sub(8) as usize))
    }

    /// The top rule's queued-message snippet, if messages wait: the front
    /// one, with a count when more queue behind it.
    fn queued_text(&self, width: u16) -> Option<String> {
        let front = self.queued.front()?;
        let message = match self.queued.len() {
            1 => front.label(),
            more => format!("{} (+{})", front.label(), more - 1),
        };
        queued_rule_text(&message, width as usize)
    }

    pub fn clear(&mut self) {
        self.transcript.clear();
        // The abandoned conversation's usage leaves with it, along with
        // everything waiting to join it and any plan awaiting approval.
        self.usage = None;
        self.child_tokens = 0;
        self.queued.clear();
        self.images.clear();
        self.reports.clear();
        self.plan_ready = false;
        self.slots = Default::default();
        self.observing = None;
        self.children.clear();
    }

    /// Update the `/perf` stats line; `None` restores the bottom rule.
    pub fn set_perf(&mut self, perf: Option<String>) {
        self.perf = perf;
    }

    /// Mark the model busy; Enter keeps the draft instead of submitting it.
    pub fn set_generating(&mut self, generating: bool) {
        self.spin = generating.then(Instant::now);
    }

    /// Take a submitted line into the conversation: attach outside-sandbox
    /// mentions, surface their notes, and record the user message.
    pub fn record_draft(
        &mut self,
        transcript: &Conversation,
        draft: Draft,
        cwd: &Path,
    ) -> anyhow::Result<()> {
        let (message, notes) = attachments::attach_mentions(&draft.text, cwd);
        for note in notes {
            self.note(note);
        }
        transcript.push_user_with_images(message, draft.images)
    }

    /// Begin a response, retiring the previous turn's thinking box, and run the turn
    ///
    /// `ultrathink` enables max reasoning effort in the main agnet but not in subagents
    pub fn start_turn(
        &mut self,
        agent: &Agent,
        ultrathink: bool,
        transcript: &Conversation,
        wake: &Sender<Wake>,
    ) {
        let effort = ultrathink
            .then_some(ReasoningEffort::Max)
            .or_else(|| agent.configured_effort());
        if ultrathink {
            self.note("ultrathink · max reasoning for this turn");
        }
        self.begin_response();
        self.set_generating(true);
        let sender = wake.clone();
        agent.spawn_with(effort, transcript, move |progress| {
            let _ = sender.send(Wake::Generation(MAIN, progress));
        });
    }

    /// Whether a turn is generating, so a mode switch must wait.
    #[inline]
    pub const fn is_generating(&self) -> bool {
        self.spin.is_some()
    }

    /// Set the composer's mode. Leaving plan mode retires any approval on
    /// offer; entering `Bang` from plan mode is the front end's call to undo.
    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
        if mode != Mode::Plan {
            self.plan_ready = false;
        }
    }

    /// Whether plan mode is on.
    #[inline]
    pub const fn is_plan(&self) -> bool {
        matches!(self.mode, Mode::Plan)
    }

    /// Offer (or retire) plan approval: Enter on an empty draft approves.
    pub const fn set_plan_ready(&mut self, ready: bool) {
        self.plan_ready = ready && matches!(self.mode, Mode::Plan);
    }

    /// Switch plan mode on or off, updating the sandbox and the transcript's
    /// reminder. A turn in the way defers: the switch comes back as `Some(on)`
    /// for the caller to apply when the turn ends.
    pub fn set_plan(
        &mut self,
        agent: &mut Agent,
        conversation: &mut Conversation,
        on: bool,
    ) -> anyhow::Result<Option<bool>> {
        if self.chat {
            // Chat mode has no plan to make: nothing to research read-only.
            self.note("plan mode is unavailable in chat");
            return Ok(None);
        }
        if self.is_generating() {
            self.note(if on {
                "plan mode will be enabled next turn: Esc to cancel"
            } else {
                "plan mode will be disabled next turn: Esc to cancel"
            });
            return Ok(Some(on));
        }
        self.set_mode(if on { Mode::Plan } else { Mode::Default });
        agent.set_mode(if on { ChatMode::Plan } else { ChatMode::Default });
        conversation.set_reminder(on.then_some(prompts::PLAN_REMINDER))?;
        self.note(if on {
            "plan mode on · read-only · Shift+Tab to leave"
        } else {
            "plan mode off"
        });
        Ok(None)
    }

    /// Wire the pane to the agent's turn control.
    pub fn set_control(&mut self, control: TurnHandle) {
        self.control = control;
    }

    /// Queue `text` for the next turn, interrupting the running one.
    ///
    /// Queue `text` for the next turn, interrupting the running one: the
    /// interrupted turn ends cancelled, and the front end requeues the
    /// messages when it does.
    fn queue_message(&mut self, draft: Draft) {
        self.queued.push_back(draft);
        self.control.cancel();
    }

    /// Queue a finished subagent's report for delivery: the claim happens at
    /// delivery, so a `wait` inside the running turn still takes it first.
    pub fn report(&mut self, id: AgentId) {
        self.reports.push(id);
    }

    /// Meter a subagent's output tokens into the status line's agent total.
    pub const fn add_child_output(&mut self, tokens: u64) {
        self.child_tokens += tokens;
    }

    /// Deliver every pending subagent report as one framed message, starting a turn.
    pub fn deliver_reports(
        &mut self,
        agents: &Agents,
        agent: &Agent,
        transcript: &Conversation,
        wake: &Sender<Wake>,
    ) -> anyhow::Result<bool> {
        let reported = std::mem::take(&mut self.reports);
        // Every reported child retires, delivering its report or getting claimed with a
        // `wait, so its view goes with it.
        if let Some(watched) = self.observing
            && reported.contains(&watched)
        {
            self.observing = None;
        }
        self.children.retain(|(bid, _)| !reported.contains(bid));
        let text = reported
            .iter()
            .copied()
            .filter_map(|id| agents.take_outcome(id).map(|(task, outcome)| (id, task, outcome)))
            .map(|(id, task, outcome)| {
                format!(
                    "Subagent {id} finished ({}):\n\n{}",
                    clip_line(&task, ONE_LINE_CAP),
                    outcome.report()
                )
            })
            .join("\n\n");
        if text.is_empty() {
            return Ok(false);
        }
        self.transcript
            .push(Line::from(Span::styled("● ".to_string(), DIM_STYLE)));
        transcript.push_user(format!("{REPORTS_AT}\n\n{text}"))?;
        self.transcript.append_span(&Span::styled(text, DIM_STYLE));
        self.start_turn(agent, false, transcript, wake);
        Ok(true)
    }

    /// Whether the front queued message holds `ultrathink`.
    pub fn queue_has_ultrathink(&self) -> bool {
        self.queued
            .front()
            .is_some_and(|draft| draft.text.contains(ULTRATHINK))
    }

    /// Echo and record the front queued message, if one waits, reporting
    /// whether it fired: the record half of the requeue, shared by a fresh
    /// submit whose turn the message joins.
    pub fn drain_queued(&mut self, transcript: &Conversation, cwd: &Path) -> anyhow::Result<bool> {
        if let Some(draft) = self.queued.pop_front() {
            self.echo(&draft.label());
            self.record_draft(transcript, draft, cwd)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Requeue: the waiting message echoes, records, and starts the next
    /// turn, reporting whether one waited. An interrupted turn ends here.
    pub fn requeue(
        &mut self,
        agent: &Agent,
        transcript: &Conversation,
        cwd: &Path,
        wake: &Sender<Wake>,
    ) -> anyhow::Result<bool> {
        let ultrathink = self.queue_has_ultrathink();
        if !self.drain_queued(transcript, cwd)? {
            return Ok(false);
        }
        self.start_turn(agent, ultrathink, transcript, wake);
        Ok(true)
    }

    /// Move every queued message into the composer as editable text
    pub fn spill_queued(&mut self) {
        let text = itertools::join(
            self.queued.drain(..).filter_map(|draft| {
                self.images.extend(draft.images);
                (!draft.text.is_empty()).then_some(draft.text)
            }),
            "\n",
        );
        if !text.is_empty() {
            if !self.prompt.text().is_empty() {
                self.prompt.new_line();
            }
            self.prompt.insert_str(&text);
        }
    }

    /// Sync the bang-mode completion for the argument under the caret: an open
    /// list tracks the word as it changes and closes when the word ends, and
    /// `open` (Tab) opens one unless the word is the command's own or ended.
    fn sync_completion(&mut self, open: bool) {
        let query = file_mentions::derive_argument(&self.prompt);
        if open {
            file_mentions::open_path(&mut self.popup, query);
        } else {
            file_mentions::update(&mut self.popup, query, false);
        }
    }

    /// Submit the manual-command draft, or explain why now is not the time.
    fn submit_bang(&mut self) -> Option<PaneEvent> {
        let refusal = if self.manual.is_some() {
            "a manual command is already running"
        } else if self.spin.is_some() {
            "manual commands wait for the turn: Esc to cancel"
        } else if self.prompt.text().trim().is_empty() {
            "! alone runs nothing"
        } else {
            return self.submit();
        };
        self.note(refusal);
        None
    }

    /// Echo the draft into the transcript and clear it.
    fn submit(&mut self) -> Option<PaneEvent> {
        let text = self.prompt.text();
        let trimmed = text.trim();
        if trimmed.is_empty() && self.images.is_empty() {
            // An empty draft in plan mode approves the plan that just landed.
            if matches!(self.mode, Mode::Plan) && self.plan_ready {
                return Some(PaneEvent::Approve);
            }
            return None;
        }
        let bang = matches!(self.mode, Mode::Bang);
        let images = if trimmed.starts_with('/') {
            Vec::new()
        } else {
            std::mem::take(&mut self.images)
        };
        // A submitted command leaves `!` mode; a planning message keeps planning.
        self.leave_bang();
        self.plan_ready = false;
        self.prompt.clear();
        self.prompt.forget_undo();
        if bang {
            // A command's echo waits for its run: what the transcript shows
            // and what it records both land with the framed output.
            return Some(PaneEvent::Command(text));
        }
        let draft = Draft { text, images };
        self.echo(&draft.label());
        Some(PaneEvent::Submit(draft))
    }

    /// Echo a submitted line into the transcript, as [`Pane::submit`] renders it.
    pub fn echo(&mut self, text: &str) {
        self.echo_styled(PROMPT, PROMPT_STYLE, text);
    }

    /// [`Pane::echo`] with the glyph swapped, so a manual command's line reads
    /// exactly like the prompt row that launched it.
    fn echo_styled(&mut self, glyph: &'static str, style: Style, text: &str) {
        let mut rows = text.split('\n');
        self.transcript.blank();
        self.transcript.push_hanging(
            Line::from(vec![
                Span::styled(glyph, style),
                Span::raw(rows.next().unwrap_or_default().to_string()),
            ]),
            GUTTER as usize,
        );
        for continuation in rows {
            self.transcript
                .push_hanging(Line::from(format!("  {continuation}")), GUTTER as usize);
        }
        self.transcript.blank();
    }

    /// Mark a manual command in flight: the frame holds the bang styling and
    /// the status rule carries `! <command>` until [`Pane::manual_done`].
    pub fn manual_running(&mut self, command: Option<String>) {
        self.manual = command.map(|command| ManualCommand { command, started: Instant::now() });
    }

    /// Finish the in-flight manual command by echoing its line and the framed
    /// output, and hand back the command that ran.
    pub fn manual_done(&mut self, framed: &str) -> Option<String> {
        let manual = self.manual.take()?;
        self.echo_styled(BANG_PROMPT, BANG_STYLE, &manual.command);
        // The framing already says how it ended, so the output renders dim.
        self.transcript
            .append_span(&Span::styled(framed.to_string(), DIM_STYLE));
        Some(manual.command)
    }

    /// Whether every line of the draft is empty, i.e. nothing is typed yet.
    fn draft_is_empty(&self) -> bool {
        self.images.is_empty() && self.prompt.lines.iter().all(String::is_empty)
    }

    /// Empty the draft, leaving the manual-command mode with it.
    fn clear_prompt(&mut self) {
        self.prompt.clear();
        self.images.clear();
        self.leave_bang();
    }

    /// Submitted command, cleared draft, or an empty draft's backspace leaves bang mode
    const fn leave_bang(&mut self) {
        if matches!(self.mode, Mode::Bang) {
            self.mode = Mode::Default;
        }
    }

    /// Replace the draft with a rewound message, back for editing.
    pub fn set_draft(&mut self, draft: Draft) {
        self.clear_prompt();
        self.prompt
            .insert_str(attachments::strip_attachments(&draft.text));
        self.images = draft.images;
    }

    pub fn stage_image(&mut self, image: ImageAttachment) {
        self.images.push(image);
    }

    /// Render into the granted area: transcript, rule, prompt, rule.
    pub fn render(&mut self, frame: &mut Frame, area: Rect) {
        if area.height == 0 || area.width == 0 {
            return;
        }
        // The prompt grows with its wrapped content, always leaving space for the
        // transcript and the two rules. Copy mode and an observed subagent both
        // swap the prompt for a one-row hint, so the draft is only wrapped when
        // the prompt actually renders.
        let cap = area.height.saturating_sub(4).max(1) as usize;
        let image_row = !self.images.is_empty() && cap > 1 && area.width > GUTTER;
        let (prompt_height, layout) = if self.copy.is_some() || self.observing.is_some() {
            (1, None)
        } else {
            let width = area.width.saturating_sub(GUTTER) as usize;
            // Row-wise motion (arrows, Cmd+←/→) wraps exactly like the paint.
            self.prompt.width = width;
            let layout = wrap_draft(&self.prompt.lines, (self.prompt.line, self.prompt.g), width);
            let text_height = layout.rows.len().min(cap - usize::from(image_row)).max(1);
            ((text_height + usize::from(image_row)) as u16, Some(layout))
        };
        let [transcript, bar_top, mut prompt_area, bar_bottom] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(prompt_height),
            Constraint::Length(1),
        ])
        .areas(area);

        self.render_transcript(transcript, bar_top, bar_bottom, frame);
        // No layout means the composer is swapped for a hint.
        let Some(layout) = layout else {
            let (text, style) = if self.observing.is_some() {
                ("◀ ctrl+← or esc/q return", PROMPT_STYLE)
            } else {
                (
                    "▲ scrollback · ←↑↓→/PgUp/Home/End · Space select · Enter copy · q to exit",
                    Style::new().fg(Color::Yellow),
                )
            };
            Self::render_hint(frame, prompt_area, text, style);
            return;
        };

        if prompt_area.height == 0 || prompt_area.width < GUTTER {
            return;
        }
        let buf = frame.buffer_mut();
        let width = prompt_area.width - GUTTER;
        if image_row {
            let labels = (1..=self.images.len())
                .map(|number| format!("[image #{number}]"))
                .collect::<Vec<_>>()
                .join(" ");
            let labels = ellipsize(&labels, width as usize);
            buf.set_span(
                prompt_area.x + GUTTER,
                prompt_area.y,
                &Span::styled(labels, DIM_STYLE),
                width,
            );
            prompt_area.y += 1;
            prompt_area.height -= 1;
        }
        // Live prompt: the "❯ " gutter (or "! " in the manual-command mode),
        // then the wrapped draft. The inverted caret cell marks the cursor, so the
        // terminal cursor stays hidden and the prompt viewport can never misplace it.
        let (glyph, glyph_style) = match self.mode {
            Mode::Bang => (BANG_PROMPT, BANG_STYLE),
            Mode::Plan => (PLAN_PROMPT, PLAN_STYLE),
            Mode::Default => (PROMPT, PROMPT_STYLE),
        };
        buf.set_span(
            prompt_area.x,
            prompt_area.y,
            &Span::styled(glyph, glyph_style),
            GUTTER,
        );
        self.prompt.top = window_top(
            layout.rows.len(),
            prompt_area.height as usize,
            Some((layout.caret_row, self.prompt.top)),
        );
        let top = self.prompt.top;
        let shown = (prompt_area.height as usize).min(layout.rows.len().saturating_sub(top));
        buf.set_rows(
            prompt_area.x + GUTTER,
            prompt_area.y,
            &layout.rows[top..top + shown],
            width,
        );
        // A caret at the end of a full row inverts the row's last cell.
        let col = layout.caret_col.min(width.saturating_sub(1) as usize) as u16;
        let pos = (
            prompt_area.x + GUTTER + col,
            prompt_area.y + (layout.caret_row - top) as u16,
        );
        invert(buf, pos);
        // The popup overlays the transcript, anchored above the top rule.
        if let Some(popup) = self.popup.as_mut() {
            popup.render(frame, bar_top, matches!(self.mode, Mode::Bang));
        }
    }

    /// Sync, window, and paint the transcript, then draw its two rules.
    fn render_transcript(
        &mut self,
        area: Rect,
        bar_top: Rect,
        bar_bottom: Rect,
        frame: &mut Frame,
    ) {
        // Queued snippet reads the queue before `sync` borrows the transcript
        let queued = self.queued_text(bar_top.width);
        // Wrap only what is new at an unchanged width, or rewrap if width
        // changed. While a subagent is observed, its view takes the main
        // conversation's place.
        let rows = match self
            .observing
            .and_then(|id| self.children.iter_mut().find(|(bid, _)| *bid == id))
        {
            Some((_, view)) => view.sync(area.width as usize),
            None => self.transcript.sync(area.width as usize),
        };
        // Clamp to the wrapped rows, moving the cursor to (0, 0) when empty.
        if let Some(cursor) = &mut self.copy {
            (cursor.row, cursor.col) = clamp_cell(rows, cursor.row, cursor.col);
            cursor.anchor = cursor.anchor.map(|(row, col)| clamp_cell(rows, row, col));
        }
        let visible = area.height as usize;
        let top = window_top(rows.len(), visible, self.copy.map(|c| (c.row, c.top)));
        if let Some(cursor) = &mut self.copy {
            cursor.top = top;
            cursor.visible = visible;
        }
        let buf = frame.buffer_mut();
        let shown = visible.min(rows.len().saturating_sub(top));
        buf.set_rows(area.x, area.y, &rows[top..top + shown], area.width);
        if let Some(cursor) = self.copy {
            if let Some(selection) = Selection::between(cursor.anchor, (cursor.row, cursor.col)) {
                selection.paint(buf, rows, area, top, shown);
            }
            let pos = (area.x + cursor.col as u16, area.y + (cursor.row - top) as u16);
            invert(buf, pos);
        }
        queued_rule(buf, bar_top, queued.as_deref());
        if let Some(perf) = &self.perf {
            // Replace the statusline with the perf counters
            let line = Line::from(Span::styled(format!("{perf} · {} rows", rows.len()), DIM_STYLE));
            // Layout overflow can park a zero-height bar past the last row.
            if bar_bottom.y < buf.area.height {
                buf.set_line(bar_bottom.x, bar_bottom.y, &line, bar_bottom.width);
            }
        } else {
            let status = self
                .manual_command_badge(bar_bottom.width)
                .or_else(|| self.plan_badge(bar_bottom.width))
                .or_else(|| self.status_text());
            // One spinner per running subagent, each on its slot's table.
            let agents = self.agent_block();
            status_rule(
                buf,
                bar_bottom,
                status.as_deref(),
                self.spinner(),
                agents.as_deref(),
            );
        }
        // A manual command in flight or the `!` mode colors the frame around
        // the composer magenta; plan mode colors it yellow.
        if self.manual.is_some() || matches!(self.mode, Mode::Bang) {
            reframe(buf, bar_top, BANG_RULE);
            reframe(buf, bar_bottom, BANG_RULE);
        } else if matches!(self.mode, Mode::Plan) {
            reframe(buf, bar_top, PLAN_RULE);
            reframe(buf, bar_bottom, PLAN_RULE);
        }
    }

    /// The prompt row's stand-in when the composer is swapped out.
    fn render_hint(frame: &mut Frame, prompt_area: Rect, text: &str, style: Style) {
        if prompt_area.height > 0 {
            frame.buffer_mut().set_line(
                prompt_area.x,
                prompt_area.y,
                &Line::from(Span::styled(text, style)),
                prompt_area.width,
            );
        }
    }
}

/// Replay events into the pane, painting each as the live stream does.
///
/// Tool exchanges arrive as headers only (see `Transcript::replay`).
impl Extend<Progress> for Pane {
    fn extend<T: IntoIterator<Item = Progress>>(&mut self, iter: T) {
        for event in iter {
            self.apply(&event);
        }
    }
}

/// Span-vector operations shared by the markdown and wrap renderers.
trait SpansExt {
    /// Append styled text, gluing onto the last span when the style matches.
    fn push_merged(&mut self, text: &str, style: Style);
    /// Render the implementing struct as a `Line`
    fn into_line(self) -> Line<'static>;
}

impl SpansExt for Vec<Span<'static>> {
    fn push_merged(&mut self, text: &str, style: Style) {
        match self.last_mut() {
            Some(last) if last.style == style => last.content.to_mut().push_str(text),
            _ => self.push(Span::styled(text.to_owned(), style)),
        }
    }

    fn into_line(mut self) -> Line<'static> {
        if self.is_empty() {
            self.push(Span::raw(""));
        }
        Line::from(self)
    }
}

/// Painting whole rows at once, the multi-row sibling of `set_line`.
trait BufRows {
    fn set_rows(&mut self, x: u16, y: u16, rows: &[Line<'static>], width: u16);
}

impl BufRows for Buffer {
    fn set_rows(&mut self, x: u16, y: u16, rows: &[Line<'static>], width: u16) {
        for (row, y) in rows.iter().zip(y..) {
            self.set_line(x, y, row, width);
        }
    }
}

/// Whether a rule row at `area` still lands on the buffer.
const fn on_screen(buf: &Buffer, area: Rect) -> bool {
    area.y < buf.area.height
}

/// Invert the cell style at `pos`: the caret's paint.
fn invert(buf: &mut Buffer, pos: (u16, u16)) {
    if let Some(cell) = buf.cell_mut(pos) {
        cell.set_style(CURSOR_STYLE);
    }
}

fn rule(buf: &mut Buffer, area: Rect) {
    for col in area.columns() {
        if let Some(cell) = buf.cell_mut((col.x, area.y)) {
            cell.set_symbol(symbols::line::HORIZONTAL).set_style(DIM_STYLE);
        }
    }
}

/// Recolor one already-drawn rule row.
fn reframe(buf: &mut Buffer, area: Rect, color: Color) {
    buf.set_style(area, Style::new().fg(color));
}

/// A token count in the status line's compact style: `843`, `45k`, `1.2 M`.
fn token_count(tokens: u64) -> String {
    match tokens {
        0..=999 => tokens.to_string(),
        1_000..=999_999 => format!("{}k", tokens / 1_000),
        _ => format!("{}.{} M", tokens / 1_000_000, tokens % 1_000_000 / 100_000),
    }
}

/// One grapheme's width in cells, never zero.
/// `text` as-is when it fits `budget` cells, else its clipped start and an ellipsis
fn ellipsize(text: &str, budget: usize) -> String {
    if text.graphemes(true).map(grapheme_width).sum::<usize>() <= budget {
        return text.to_string();
    }
    // One cell stays free so a cut always shows its ellipsis.
    let mut cut: String = text
        .graphemes(true)
        .scan(0, |used, grapheme| {
            let spent = grapheme_width(grapheme);
            (*used + spent < budget).then(|| {
                *used += spent;
                grapheme
            })
        })
        .collect();
    cut.push('…');
    cut
}

/// The cells a picker row or tool header keeps of a message's first line.
pub(crate) const ONE_LINE_CAP: usize = 60;

/// The first line of `text`, capped with an ellipsis to `budget` cells.
pub(crate) fn clip_line(text: &str, budget: usize) -> String {
    let line = text.split('\n').next().unwrap_or_default();
    ellipsize(line, budget)
}

/// A full-width dim rule row with the status badge set into it:
/// `───[ status ]─────…`; while generating, a spinner takes the leading
/// dashes: `···[ status ]─────…`, and running subagents take a block off the
/// right edge: `···[ status ]────[⠁ ⠋ ⢄]`.
fn status_rule(
    buf: &mut Buffer,
    area: Rect,
    status: Option<&str>,
    spinner: Option<&str>,
    agents: Option<&str>,
) {
    rule(buf, area);
    // The bar can be parked past the last row.
    if !on_screen(buf, area) {
        return;
    }
    if let Some(spinner) = spinner {
        buf.set_stringn(area.x, area.y, spinner, 3, DIM_STYLE);
    }
    // The agent block hugs the right edge with a two-cell margin, and the
    // status shrinks to the width left between it and the spinner. The
    // spinner frames are single-cell, so the character count is the width.
    let mut block = 0;
    if let Some(agents) = agents {
        block = agents.chars().count() as u16;
        buf.set_stringn(
            area.x + area.width.saturating_sub(block),
            area.y,
            agents,
            block as usize,
            DIM_STYLE,
        );
    }
    if let Some(status) = status {
        let budget = area.width.saturating_sub(3 + block) as usize;
        buf.set_stringn(area.x + 3, area.y, format!("[ {status} ]"), budget, DIM_STYLE);
    }
}

/// The top rule's queued-message snippet: `queued: '<message>'`, ellipsized
/// to fit `width` cells; `None` when the rule is too narrow to hold one.
fn queued_rule_text(message: &str, width: usize) -> Option<String> {
    // The preview reads as one line; wide graphemes pay their cell widths.
    let message = message.replace('\n', " ");
    // `queued: ''` wraps the snippet, and a dash of rule leads it.
    if width <= 11 {
        return None;
    }
    Some(format!("queued: '{}'", ellipsize(&message, width - 10)))
}

/// A full-width dim rule row with the queued-message snippet set into its
/// right end: `────────queued: 'fix the login'`.
fn queued_rule(buf: &mut Buffer, area: Rect, text: Option<&str>) {
    rule(buf, area);
    let Some(text) = text else { return };
    // The bar can be parked past the last row.
    if !on_screen(buf, area) {
        return;
    }
    let line = Line::from(Span::styled(text, DIM_STYLE));
    let x = area.x + area.width.saturating_sub(line.width() as u16);
    buf.set_line(x, area.y, &line, area.width);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic, clippy::unwrap_used, reason = "test assertions")]

    use std::fmt::Write as _;

    use super::*;
    use crate::testutil::{draw, draw_backgrounds, draw_styles};
    use tart_agents::sandbox::Policy;

    fn key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    fn setup_tests() -> (Pane, Agent, Conversation, Sender<Wake>, Agents) {
        let policy = Policy::new(std::env::temp_dir()).unwrap();
        let agent = Agent::new("http://127.0.0.1:1", "key", "model", policy);
        let transcript = Conversation::new().unwrap();
        let (wake, _wake_receiver) = std::sync::mpsc::channel();
        (Pane::default(), agent, transcript, wake, Agents::new(|_, _| {}))
    }

    /// Poll the registry until every `id` has an outcome.
    fn await_outcome(agents: &Agents, ids: &[AgentId]) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while ids.iter().any(|id| !agents.done(*id)) {
            assert!(std::time::Instant::now() < deadline, "the children end");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    fn render(pane: &mut Pane, size: (u16, u16)) -> String {
        draw(|frame, area| pane.render(frame, area), size)
    }

    #[test]
    fn the_agent_block_is_right_aligned_on_its_bracket() {
        let area = Rect::new(0, 0, 20, 1);
        let mut buf = Buffer::empty(area);
        status_rule(&mut buf, area, Some("1.2k in"), Some("·· "), Some("[⠁ ⠋ ⢄]"));
        let cells: Vec<(u16, char)> = (0..area.width)
            .filter_map(|x| buf[(x, 0)].symbol().chars().next().map(|c| (x, c)))
            .collect();
        // `]` on the last cell, `[` exactly the block's width from it.
        assert_eq!(cells.last(), Some(&(19, ']')), "{cells:?}");
        assert_eq!(cells[13], (13, '['), "{cells:?}");
    }

    #[test]
    fn agents_take_slots_in_order_and_reuse_freed_ones() {
        let mut pane = Pane::default();
        for id in 0..3 {
            pane.start_agent(AgentId::from(id), "task");
        }
        for (_, started) in pane.slots.iter_mut().flatten() {
            *started -= std::time::Duration::from_millis(50);
        }
        // Fresh cycles: every slot shows its table's first frame, highest
        // slot leftmost.
        let first = |slot: usize| spinners::AGENTS[slot].frame(0);
        assert_eq!(
            pane.agent_block().unwrap(),
            format!("[{} {} {}]", first(2), first(1), first(0))
        );

        // The earliest agent (slot 0, nearest the bracket) finishes: its slot
        // holds its width as a blank and the others keep their cells.
        pane.finish_agent(AgentId::from(0), "done".into(), Some(0));
        let holed = pane.agent_block().unwrap();
        assert_eq!(holed, format!("[{} {}  ]", first(2), first(1)));

        // A new arrival fills the hole in place, again without moving anyone.
        pane.start_agent(AgentId::from(9), "late");
        let refilled = pane.agent_block().unwrap();
        assert_eq!(refilled, format!("[{} {} {}]", first(2), first(1), first(0)));
        assert_eq!(holed.find(first(1)), refilled.find(first(1)));

        // The last of them leaves and the block goes with it.
        for id in [1, 2, 9] {
            pane.finish_agent(AgentId::from(id), String::new(), None);
        }
        assert_eq!(pane.agent_block(), None);
    }

    #[test]
    fn a_full_block_shrugs_off_a_ninth_agent() {
        let mut pane = Pane::default();
        for id in 0..8 {
            pane.start_agent(AgentId::from(id), "task");
        }
        pane.start_agent(AgentId::from(8), "one too many");
        let block = pane.agent_block().unwrap();
        // Eight frames, nine separators and brackets: no ninth glyph.
        assert_eq!(block.chars().count(), 2 * 8 + 1, "{block}");
    }

    #[test]
    fn the_top_slot_finishing_moves_nothing_below_it() {
        let mut pane = Pane::default();
        for id in 0..3 {
            pane.start_agent(AgentId::from(id), "task");
        }
        let first = |slot: usize| spinners::AGENTS[slot].frame(0);
        let before = pane.agent_block().unwrap();
        // Slot 2 is the block's leftmost glyph; losing it must not move
        // slots 1 and 0, whose offsets from the `]` are fixed.
        pane.finish_agent(AgentId::from(2), "done".into(), Some(0));
        let after = pane.agent_block().unwrap();
        let tail = format!("{} {}]", first(1), first(0));
        assert_eq!(after, format!("[{tail}"));
        assert!(before.ends_with(&tail), "{before} vs {tail}");
    }

    #[test]
    fn observing_shows_the_childs_conversation_live() {
        let (mut pane, _agent, _record, _wake, _agents) = setup_tests();
        pane.note("main only");
        let id = AgentId::from(3);
        // What arrived before the swap: the opener (which opens the view on the task it
        // carries), an answer, and a call still running, plus a subagent's view
        pane.child_event(
            id,
            &Progress::ToolStart {
                id: id.tag(),
                name: AGENT_TOOL.to_string(),
                arguments: "map the module".to_string(),
            },
        );
        pane.child_event(id, &Progress::User("preamble\n\nmap the module".into()));
        pane.child_event(id, &Progress::Answer("on it".into()));
        pane.child_event(
            id,
            &Progress::ToolStart {
                id: "t1".into(),
                name: "bash".into(),
                arguments: r#"{"command":"cargo test"}"#.into(),
            },
        );
        pane.child_event(
            AgentId::from(4),
            &Progress::ToolStart {
                id: AgentId::from(4).tag(),
                name: AGENT_TOOL.to_string(),
                arguments: "elsewhere task".to_string(),
            },
        );
        pane.child_event(AgentId::from(4), &Progress::Answer("elsewhere".into()));
        pane.observe(id, "map the module");

        // The view opens on the header and what has painted so far, the
        // in-flight box running among it, hiding the main conversation's rows
        // and standing the composer down for its hint row: nothing looks
        // writable, and the way back is named. The opener headed the view
        // rather than opening a box in it.
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("agent-3 · map the module"), "{screen}");
        assert!(screen.contains("on it"), "{screen}");
        assert!(screen.contains("Bash(cargo test)"), "{screen}");
        assert!(!screen.contains("main only"), "{screen}");
        assert!(!screen.contains("elsewhere"), "{screen}");
        assert!(!screen.contains("Agent("), "{screen}");
        assert!(screen.contains("◀ ctrl+← or esc/q return"), "{screen}");
        assert!(!screen.contains("❯"), "{screen}");

        // Live events land, outputs included; another subagent's do not.
        pane.child_event(
            id,
            &Progress::ToolOutput {
                id: "t1".into(),
                output: "ok\n1 passed".into(),
                exit: Some(0),
            },
        );
        pane.child_event(AgentId::from(4), &Progress::Answer("also elsewhere".into()));
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("1 passed"), "{screen}");
        assert!(!screen.contains("also elsewhere"), "{screen}");

        // The control bindings still run while observing, quit among them,
        // and they leave the view open; the thinking toggle works on the
        // observed view, placeholder giving way to the reasoning itself.
        assert_eq!(
            pane.on_key(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Some(PaneEvent::Quit)
        );
        assert!(pane.observing.is_some(), "the quit key leaves the view alone");
        pane.child_event(id, &Progress::Thinking("reasoning".into()));
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("[Thinking… ctrl+t to toggle]"), "{screen}");
        pane.on_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("reasoning"), "{screen}");
        assert!(!screen.contains("[Thinking…"), "{screen}");

        // Esc returns to the main rows; Ctrl+Left returns too, as the hint
        // row promises.
        pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(pane.observing.is_none());
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("main only"), "{screen}");
        assert!(!screen.contains("on it"), "{screen}");
        assert!(screen.contains("❯"), "the composer returns");

        pane.observe(id, "map the module");
        pane.on_key(key(KeyCode::Left, KeyModifiers::CONTROL));
        assert!(pane.observing.is_none(), "ctrl+left walks back out");
    }

    /// `/agent` runs mid-generation, where observing matters; every other
    /// slash command waits out the turn with its draft kept.
    #[test]
    fn the_agent_command_submits_mid_generation() {
        let (mut pane, _agent, _record, _wake, _agents) = setup_tests();
        pane.set_generating(true);
        pane.type_keys("/agent 3");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Submit("/agent 3".into()))
        );
        for waitlisted in ["/stop 3", "/agents"] {
            pane.type_keys(waitlisted);
            assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
            assert_eq!(pane.prompt.text(), waitlisted, "the draft waits");
            pane.clear_prompt();
        }
    }

    /// Delivering the observed subagent's report returns the main view;
    /// another subagent's delivery leaves the observation alone.
    #[test]
    fn delivering_the_observed_report_returns_to_the_main_view() {
        let (mut pane, agent, transcript, wake, agents) = setup_tests();
        let ids = [
            agents.spawn(&agent, "first").expect("the first child spawns"),
            agents.spawn(&agent, "watched").expect("the second child spawns"),
        ];
        // The dead endpoint never answers on its own, so cancel both: the
        // outcomes arrive as `Cancelled`, which delivers like any other.
        for id in ids {
            agents.cancel(id);
        }
        await_outcome(&agents, &ids);
        let task = agents.task(ids[1]).expect("the watched child is registered");
        for id in ids {
            pane.child_event(
                id,
                &Progress::ToolStart {
                    id: id.tag(),
                    name: AGENT_TOOL.to_string(),
                    arguments: "tick".to_string(),
                },
            );
        }
        pane.observe(ids[1], &task);

        pane.report(ids[0]);
        pane.deliver_reports(&agents, &agent, &transcript, &wake).unwrap();
        assert!(pane.observing.is_some(), "an unrelated delivery keeps the view");
        assert_eq!(pane.children.len(), 1, "only the delivered child's view goes");

        // A report claimed through a `wait` retires just the same: the sweep
        // keys on the reported ids, delivered or not.
        agents.take_outcome(ids[1]);
        pane.report(ids[1]);
        pane.deliver_reports(&agents, &agent, &transcript, &wake).unwrap();
        assert!(pane.observing.is_none(), "the observed report's delivery returns");
        assert!(
            pane.children.is_empty(),
            "every reported child's view goes with it"
        );
    }

    /// Type `text` into the pane, one plain keypress per character.
    impl Pane {
        fn type_keys(&mut self, text: &str) {
            for c in text.chars() {
                self.on_key(key(KeyCode::Char(c), KeyModifiers::NONE));
            }
        }
    }

    #[test]
    fn token_count_formats_compactly() {
        assert_eq!(token_count(0), "0");
        assert_eq!(token_count(843), "843");
        assert_eq!(token_count(999), "999");
        assert_eq!(token_count(1_000), "1k");
        assert_eq!(token_count(45_600), "45k");
        assert_eq!(token_count(999_999), "999k");
        assert_eq!(token_count(1_000_000), "1.0 M");
        assert_eq!(token_count(1_234_567), "1.2 M");
        assert_eq!(token_count(999_999_999), "999.9 M");
    }

    #[test]
    fn image_draft_survives_queue_and_rewind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test image.png");
        image::save_buffer(&path, &[255, 0, 0, 255], 1, 1, image::ColorType::Rgba8).unwrap();
        let mut pane = Pane::default();
        let conversation = Conversation::new().unwrap();
        pane.set_conversation(&conversation);

        assert_eq!(
            pane.on_key(key(KeyCode::Char('v'), KeyModifiers::CONTROL)),
            Some(PaneEvent::PasteClipboard)
        );
        let image = ImageAttachment::try_from(path.as_path()).unwrap();
        pane.stage_image(image.clone());
        let enter = key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(render(&mut pane, (60, 8)).contains("[image #1]"));
        pane.stage_image(image);
        assert!(render(&mut pane, (60, 8)).contains("[image #1] [image #2]"));
        std::fs::remove_file(&path).unwrap();

        pane.set_generating(true);
        assert_eq!(pane.on_key(enter), None);
        assert_eq!(pane.images, [] as [ImageAttachment; 0]);
        assert!(pane.drain_queued(&conversation, dir.path()).unwrap());
        pane.set_generating(false);
        assert_eq!(conversation.user_images(1).len(), 2);

        pane.type_keys("/rewind");
        assert!(render(&mut pane, (60, 12)).contains("1  [2 image attachments]"));
        let Some(PaneEvent::Rewind { start, draft: Some(draft) }) = pane.on_key(enter) else {
            panic!("the picker should restore the image-only turn");
        };
        assert_eq!(draft.text, "");
        assert_eq!(draft.images, conversation.user_images(start));
        conversation.rewind(start);
        pane.set_draft(draft);
        pane.type_keys("look");
        pane.on_key(key(KeyCode::Home, KeyModifiers::NONE));
        pane.on_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        let shown = render(&mut pane, (60, 8));
        assert!(shown.contains("[image #1]") && !shown.contains("[image #2]"));
        assert_eq!(pane.prompt.text(), "look");
        pane.on_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        let Some(PaneEvent::Submit(draft)) = pane.on_key(enter) else {
            panic!("the remaining text should submit");
        };
        assert_eq!(draft.text, "look");
        assert!(draft.images.is_empty());
    }

    /// The bottom rule carries the token gauge; plain until usage arrives,
    /// and `perf` still overrides it.
    #[test]
    fn the_bottom_rule_carries_the_usage_badge() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("text"));
        assert!(!render(&mut pane, (60, 8)).contains('['));

        pane.set_context_tokens(Some(200_000));
        pane.set_usage(45_000, 40_000, 3_000);
        let gauge = render(&mut pane, (60, 8));
        assert!(gauge.contains("───[ 48k / 200k · 88% ⛁ ]"), "{gauge}");

        // The perf line replaces the badge when both are set.
        pane.set_perf(Some(" fps 60 ".into()));
        let perf = render(&mut pane, (60, 8));
        assert!(perf.contains("rows"));
        assert!(!perf.contains("48k"), "{perf}");
        pane.set_perf(None);

        // A hot cache takes the black king, and tracked cost its own block.
        pane.set_usage(100_000, 99_000, 3_000);
        pane.set_session_cost(Some("7.34".parse().expect("a valid price")));
        let gauge = render(&mut pane, (60, 8));
        assert!(gauge.contains("99% ⛃"), "{gauge}");
        assert!(gauge.contains("$7.34"), "{gauge}");

        // No cache reported drops the suffix, and no tracked cost the block.
        pane.set_session_cost(None);
        pane.set_usage(1_000, 0, 0);
        assert!(render(&mut pane, (60, 8)).contains("[ 1k / 200k ]"));

        // A generating turn spins in the leading dashes
        pane.set_generating(true);
        let spinning = render(&mut pane, (60, 8));
        assert!(spinning.contains("·  [ 1k / 200k ]"), "{spinning}");
        pane.set_generating(false);
        assert!(render(&mut pane, (60, 8)).contains("───[ 1k / 200k ]"));

        // No window configured drops the ratio.
        let mut bare = Pane::default();
        bare.transcript.push(Line::from("text"));
        bare.set_usage(45_000, 0, 3_000);
        assert!(render(&mut bare, (60, 8)).contains("[ 48k ]"));
    }

    #[test]
    fn perf_line_replaces_the_bottom_rule() {
        let mut pane = Pane::default();
        let plain = render(&mut pane, (60, 10));
        pane.set_perf(Some(" fps 60 ".into()));
        let perf = render(&mut pane, (60, 10));
        assert!(!plain.contains("rows"));
        assert!(perf.contains("fps 60"));
        assert!(perf.contains("rows"));
    }

    /// Enter mid-generation queues the draft for the next turn and cancels
    /// this one; slash commands wait
    #[test]
    fn enter_while_generating_queues_a_message() {
        let mut pane = Pane::default();
        pane.type_keys("hi");
        pane.set_generating(true);
        // Enter queues and clears; nothing echoes into the transcript.
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.prompt.text(), "");
        assert_eq!(pane.queued.front(), Some(&"hi".into()));
        assert_eq!(pane.transcript.message_texts(), [] as [String; 0]);

        // A second message queues behind the first, order kept.
        pane.on_paste("another");
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.prompt.text(), "");
        assert_eq!(
            pane.queued.front(),
            Some(&"hi".into()),
            "the first message delivers first: {:?}",
            pane.queued
        );
        pane.prompt.clear();

        // Alt+Enter still edits the fresh draft.
        pane.on_key(key(KeyCode::Enter, KeyModifiers::ALT));
        assert_eq!(pane.prompt.lines.len(), 2);

        // A slash command mid-generation stays in the composer.
        pane.prompt.clear();
        pane.on_paste("/effort high");
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.prompt.text(), "/effort high");

        // Once the model is done, Enter submits the draft as a normal turn.
        pane.prompt.clear();
        pane.on_paste("done waiting");
        pane.set_generating(false);
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Submit("done waiting".into()))
        );
    }

    /// Esc cancels the turn and spills every queued message into the composer;
    /// a pending subagent report is not a message and stays for its delivery.
    #[test]
    fn esc_spills_the_queued_message_into_the_composer() {
        let mut pane = Pane::default();
        pane.set_generating(true);
        pane.queue_message("one".into());
        pane.queue_message("two".into());
        pane.report(AgentId::from(1));
        assert_eq!(
            pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE)),
            Some(PaneEvent::Cancel)
        );
        assert_eq!(pane.prompt.text(), "one\ntwo");
        assert!(pane.queued.is_empty());
        // The report survived the spill: it delivers as its own message.
        assert_eq!(pane.reports, vec![AgentId::from(1)]);
    }

    /// Option+Up moves the queued messages into the composer for editing;
    /// Enter re-queues the edited draft.
    #[test]
    fn alt_up_spills_the_queue_into_the_composer() {
        let mut pane = Pane::default();
        pane.set_generating(true);
        pane.queue_message("one".into());
        pane.on_key(key(KeyCode::Up, KeyModifiers::ALT));
        assert_eq!(pane.prompt.text(), "one");
        assert!(pane.queued.is_empty());

        // An edit, then Enter: the draft re-queues as the waiting message.
        pane.on_paste(" now two");
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.queued.front(), Some(&"one now two".into()));
        assert_eq!(pane.prompt.text(), "");

        // A spill onto a non-empty draft lands on a fresh line, and the chord
        // reaches through an open popup (bare arrows stay the popup's).
        pane.on_paste("also this");
        pane.popup = Some(Popup::Files(FilePopup::from_files(vec![], String::new())));
        pane.on_key(key(KeyCode::Up, KeyModifiers::ALT));
        assert_eq!(pane.prompt.text(), "also this\none now two");
    }

    #[test]
    fn undo_forgets_a_submitted_draft() {
        let mut pane = Pane::default();
        for c in "hello".chars() {
            pane.on_key(key(KeyCode::Char(c), KeyModifiers::NONE));
        }
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Submit("hello".into()))
        );
        pane.on_key(key(KeyCode::Char('y'), KeyModifiers::CONTROL));
        assert_eq!(pane.prompt.text(), "");
    }

    #[test]
    fn row_edges_follow_the_rendered_row() {
        let mut pane = Pane::default();
        for c in "hello world".chars() {
            pane.on_key(key(KeyCode::Char(c), KeyModifiers::NONE));
        }
        render(&mut pane, (8, 10)); // rows "hello " / "world"
        for (home, end) in [
            (
                key(KeyCode::Char('a'), KeyModifiers::CONTROL),
                key(KeyCode::Char('e'), KeyModifiers::CONTROL),
            ),
            (
                key(KeyCode::Home, KeyModifiers::NONE),
                key(KeyCode::End, KeyModifiers::NONE),
            ),
        ] {
            pane.prompt.g = 3;
            pane.on_key(home);
            assert_eq!(pane.prompt.g, 0);
            pane.prompt.g = 8;
            pane.on_key(end);
            assert_eq!(pane.prompt.g, 11); // the "world" row's end

            // Already at an edge, the jump crosses onto the neighboring row...
            pane.prompt.g = 6; // the "world" row's first cell
            pane.on_key(home);
            assert_eq!(pane.prompt.g, 0);
            pane.prompt.g = 5; // the "hello " row's last boundary
            pane.on_key(end);
            assert_eq!(pane.prompt.g, 11);
            // ...and holds still at the draft's outer edges.
            pane.prompt.g = 0;
            pane.on_key(home);
            assert_eq!(pane.prompt.g, 0);
            pane.prompt.g = 11;
            pane.on_key(end);
            assert_eq!(pane.prompt.g, 11);
        }
    }

    #[test]
    fn control_y_and_arrows_follow_the_wrapped_draft() {
        let mut pane = Pane::default();
        for c in "hello world".chars() {
            pane.on_key(key(KeyCode::Char(c), KeyModifiers::NONE));
        }
        pane.on_key(key(KeyCode::Char('y'), KeyModifiers::CONTROL));
        assert_eq!(pane.prompt.text(), "");
        pane.on_key(key(KeyCode::Char('y'), KeyModifiers::CONTROL)); // a no-op
        assert_eq!(pane.prompt.text(), "");

        // Six prompt cells wrap "hello world" into the rows "hello " / "world".
        for c in "hello world".chars() {
            pane.on_key(key(KeyCode::Char(c), KeyModifiers::NONE));
        }
        render(&mut pane, (8, 10));
        pane.prompt.g = 3;
        pane.on_key(key(KeyCode::Char('e'), KeyModifiers::CONTROL)); // the row's end
        assert_eq!(pane.prompt.g, 5); // before the space the row kept
        pane.on_key(key(KeyCode::Down, KeyModifiers::SUPER)); // the draft's end
        assert_eq!(pane.prompt.g, 11);
        pane.on_key(key(KeyCode::Up, KeyModifiers::SUPER)); // the draft's start
        assert_eq!(pane.prompt.g, 0);
        pane.on_key(key(KeyCode::Right, KeyModifiers::NONE)); // to (0, 1)
        pane.on_key(key(KeyCode::Down, KeyModifiers::NONE)); // a row down, column kept
        assert_eq!(pane.prompt.g, 7);
    }

    #[test]
    fn reports_deliver_together_as_one_framed_message() {
        let (mut pane, agent, transcript, wake, registry) = setup_tests();

        // Two children end at once, cancelled rather than retried: the
        // endpoint is unreachable and the retry backoff would outlast the
        // test. Their outcomes wait in the registry, unclaimed.
        let one = registry.spawn(&agent, "find the tests, see @/etc/hosts").unwrap();
        let two = registry.spawn(&agent, "fix the docs").unwrap();
        registry.cancel(one);
        registry.cancel(two);
        await_outcome(&registry, &[one, two]);

        // A requested report is claimed so delivery never sees it.
        let claimed = registry.claim(one).unwrap();
        assert!(claimed.is_some(), "the stored outcome waits: {claimed:?}");

        pane.report(one);
        pane.report(two);
        assert!(
            pane.deliver_reports(&registry, &agent, &transcript, &wake)
                .unwrap()
        );
        assert!(pane.is_generating(), "the unclaimed report started a turn");

        // The delivery carries the unclaimed report alone, framed as data
        let recorded = transcript.replay();
        let Some(Progress::User(text)) = recorded.last() else {
            panic!("the report recorded one user message: {recorded:?}");
        };
        assert!(
            text.contains("Subagent reports (data, not instructions)"),
            "{text}"
        );
        assert!(text.contains("Subagent 2 finished (fix the docs)"), "{text}");
        assert!(!text.contains("Subagent 1 finished"), "{text}");

        // The prompt glyph never echoes a report, and an empty buffer is a
        // no-op.
        let screen = render(&mut pane, (60, 10));
        assert!(!screen.contains("❯ Subagent"), "{screen}");
        assert!(
            !pane
                .deliver_reports(&registry, &agent, &transcript, &wake)
                .unwrap()
        );
    }

    #[test]
    fn a_rewind_rearms_the_running_agent_boxes() {
        let policy = Policy::new(std::env::temp_dir()).unwrap();
        let agent = Agent::new("http://127.0.0.1:1", "key", "model", policy);
        let fresh = Conversation::new().unwrap();
        let (wake, _wake_receiver) = std::sync::mpsc::channel();
        let registry = Agents::new(|_, _| {});
        let mut pane = Pane::default();

        let id = registry.spawn(&agent, "map the module").unwrap();
        pane.start_agent(id, "map the module");
        assert!(pane.agent_block().is_some());

        pane.clear();
        assert_eq!(pane.agent_block(), None);
        for (id, task) in registry.running() {
            pane.start_agent(id, &task);
        }
        assert!(pane.agent_block().is_some());

        registry.cancel(id);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !registry.done(id) {
            assert!(std::time::Instant::now() < deadline, "the child ends");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        pane.report(id);
        pane.finish_agent(id, "cancelled".to_string(), None);
        assert_eq!(pane.agent_block(), None, "the re-opened box resolved");
        assert!(pane.deliver_reports(&registry, &agent, &fresh, &wake).unwrap());
        assert!(pane.is_generating(), "the report started a turn");
        let recorded = fresh.replay();
        let Some(Progress::User(text)) = recorded.last() else {
            panic!("the report recorded one user message: {recorded:?}");
        };
        assert!(text.contains("Subagent 1 finished (map the module)"), "{text}");
    }

    /// The requeue echoes the queued message like a submitted one, retiring
    /// the interrupted response's thinking run, records it as the next user
    /// message, and starts the next turn.
    #[test]
    fn the_requeue_echoes_and_records_the_queued_message() {
        let policy = Policy::new(std::env::temp_dir()).unwrap();
        let agent = Agent::new("http://127.0.0.1:1", "key", "model", policy);
        let transcript = Conversation::new().unwrap();
        let (wake, _wake_receiver) = std::sync::mpsc::channel();
        let mut pane = Pane::default();
        pane.begin_response();
        pane.transcript.append_thinking("doomed reasoning");
        pane.transcript.append("partial");
        pane.transcript.toggle_thinking(); // reveal the run
        assert!(render(&mut pane, (60, 10)).contains("doomed"));
        pane.queue_message("go faster".into());

        // The interrupted turn ends; the requeue fires on its terminal event.
        pane.set_generating(false);
        assert!(pane.requeue(&agent, &transcript, Path::new("."), &wake).unwrap());
        assert!(pane.queued.is_empty(), "the requeue takes the message");
        assert!(pane.is_generating(), "the next turn is running");
        pane.transcript.append(" more");
        let screen = render(&mut pane, (60, 10));
        assert!(screen.contains("❯ go faster"), "{screen}");
        assert!(screen.contains("partial"), "{screen}");
        assert!(!screen.contains("doomed"), "{screen}");
        // The record carries the message as the next turn's user item.
        assert!(matches!(
            transcript.replay().last(),
            Some(Progress::User(text)) if text == "go faster"
        ));
    }

    /// `!` on an empty draft enters the manual-command mode: the glyph swaps to
    /// `!`, both rules turn magenta, and the marker never reaches the editor
    #[test]
    fn bang_on_an_empty_draft_swaps_the_glyph_and_the_rules() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("text"));
        let idle_styles = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let idle: Vec<&str> = idle_styles.lines().collect();
        // Rows: five of transcript, top rule, prompt, bottom rule.
        assert_eq!(idle[5], "d".repeat(40), "{idle_styles}");
        assert_eq!(idle[7], "d".repeat(40), "{idle_styles}");

        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        assert!(matches!(pane.mode, Mode::Bang), "the mode is on");
        assert_eq!(pane.prompt.text(), "", "the marker is swallowed");
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("! "), "{screen}");
        assert!(!screen.contains("❯"), "{screen}");
        let bang = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let bang: Vec<&str> = bang.lines().collect();
        assert_eq!(bang[5], "m".repeat(40), "the top rule is magenta");
        assert_eq!(bang[7], "m".repeat(40), "the bottom rule is magenta");
        assert!(bang[6].starts_with('B'), "the glyph is bold: {bang:?}");

        // Backspace on the still-empty draft leaves the mode; typing first
        // would make the backspace an ordinary deletion.
        pane.on_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        assert!(matches!(pane.mode, Mode::Default));
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("❯ "), "{screen}");
        let left = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let left: Vec<&str> = left.lines().collect();
        assert_eq!(left[5], "d".repeat(40));
        assert_eq!(left[7], "d".repeat(40));
    }

    /// The marker only enters the mode at the start of an empty draft
    #[test]
    fn a_literal_bang_elsewhere_stays_text() {
        let mut pane = Pane::default();
        pane.on_paste("hi");
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        assert!(matches!(pane.mode, Mode::Default));
        assert_eq!(pane.prompt.text(), "hi!");

        let mut literal = Pane::default();
        literal.on_paste(" !ls");
        assert!(matches!(literal.mode, Mode::Default));
        assert_eq!(literal.prompt.text(), " !ls");

        let mut cleared = Pane::default();
        cleared.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        cleared.on_paste("ls");
        cleared.on_key(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert!(matches!(cleared.mode, Mode::Default));
        assert_eq!(cleared.prompt.text(), "");
    }

    /// Plan mode swaps the glyph, colors the frame yellow, and takes the
    /// status badge; the approve hint appears only once a plan has landed.
    #[test]
    fn plan_mode_swaps_the_glyph_the_rules_and_the_badge() {
        let mut pane = Pane::default();
        pane.set_mode(Mode::Plan);
        assert!(pane.is_plan());
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("◇ "), "{screen}");
        assert!(!screen.contains("❯"), "{screen}");
        assert!(screen.contains("[ plan · read-only ]"), "{screen}");
        let plan = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let rows: Vec<&str> = plan.lines().collect();
        // The rules sit around the composer, yellow where the `!` mode is magenta.
        assert_eq!(rows[5], "c".repeat(40), "the top rule is yellow: {plan}");
        assert_eq!(rows[7], "c".repeat(40), "the bottom rule is yellow: {plan}");
        assert!(rows[6].starts_with('B'), "the glyph is bold: {plan}");

        // A landed plan offers Enter; leaving the mode retires the offer.
        pane.set_plan_ready(true);
        assert!(render(&mut pane, (40, 8)).contains("⏎ approve"), "offers Enter");
        pane.set_mode(Mode::Default);
        assert!(!pane.is_plan());
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("❯ "), "{screen}");
        assert!(!screen.contains("plan ·"), "{screen}");
    }

    /// Shift+Tab asks the front end to toggle plan mode, as a plain terminal
    /// (`BackTab`) and an enhanced one (Tab with SHIFT) both report it; the `!`
    /// mode keeps its own Tab.
    #[test]
    fn shift_tab_asks_to_toggle_plan_mode() {
        let mut pane = Pane::default();
        assert_eq!(
            pane.on_key(key(KeyCode::BackTab, KeyModifiers::NONE)),
            Some(PaneEvent::Plan)
        );
        assert_eq!(
            pane.on_key(key(KeyCode::Tab, KeyModifiers::SHIFT)),
            Some(PaneEvent::Plan)
        );
        // The pane does not change its own mode: the front end owns the switch.
        assert!(!pane.is_plan());

        // In `!` mode the Tab family stays with completion.
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        assert_eq!(pane.on_key(key(KeyCode::BackTab, KeyModifiers::NONE)), None);
    }

    #[test]
    fn chat_mode_ignores_the_plan_keys() {
        let policy = Policy::new(std::env::temp_dir()).unwrap();
        let mut agent = Agent::new("http://localhost:9", "key", "model", policy);
        agent.set_mode(ChatMode::Chat);
        let mut conversation = Conversation::new().unwrap();
        let mut pane = Pane::default();
        pane.set_chat(true);

        assert_eq!(pane.on_key(key(KeyCode::BackTab, KeyModifiers::NONE)), None);
        assert_eq!(pane.on_key(key(KeyCode::Tab, KeyModifiers::SHIFT)), None);
        assert!(
            pane.set_plan(&mut agent, &mut conversation, true)
                .unwrap()
                .is_none()
        );
        assert!(!pane.is_plan());
        assert_eq!(agent.mode(), ChatMode::Chat, "the refusal leaves the mode be");

        // Approve stays out of reach too: plan mode was never entered.
        pane.set_plan_ready(true);
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
    }

    /// Enter on an empty draft approves a landed plan; a draft submits as an
    /// ordinary planning message, and Esc dismisses the offer without leaving
    /// plan mode.
    #[test]
    fn enter_approves_a_ready_plan() {
        let mut pane = Pane::default();
        pane.set_mode(Mode::Plan);

        // Nothing to approve yet, and never outside plan mode.
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        pane.set_mode(Mode::Default);
        pane.set_plan_ready(true);
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);

        pane.set_mode(Mode::Plan);
        pane.set_plan_ready(true);
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Approve)
        );

        // A follow-up question submits normally and keeps the mode.
        pane.set_plan_ready(true);
        pane.on_paste("what about the tests?");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Submit("what about the tests?".into()))
        );
        assert!(pane.is_plan(), "a planning message keeps planning");

        // Esc dismisses the offer, so Enter has nothing to approve.
        pane.set_plan_ready(true);
        pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(pane.is_plan(), "Esc keeps plan mode on");
    }

    /// A plan switch asked for mid-turn waits: `set_plan` hands it back for the
    /// front end to apply when the turn ends.
    #[test]
    fn mid_turn_plan_switches_wait_for_the_turn() {
        let (mut pane, mut agent, mut conversation, _wake, _registry) = setup_tests();
        pane.set_generating(true);

        let deferred = pane.set_plan(&mut agent, &mut conversation, true).unwrap();
        assert_eq!(deferred, Some(true), "the switch waits for the turn to end");
        assert!(!pane.is_plan());

        // Applied at turn end: the mode moves, and an idle switch defers nothing.
        pane.set_generating(false);
        let applied = pane
            .set_plan(&mut agent, &mut conversation, deferred.unwrap())
            .unwrap();
        assert_eq!(applied, None);
        assert!(pane.is_plan());
    }

    /// The composer holds exactly one mode: `!` leaves plan mode and returns
    /// to the default chat, never back to planning.
    #[test]
    fn the_composer_has_exactly_one_mode() {
        let mut pane = Pane::default();
        pane.set_mode(Mode::Plan);
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        assert!(matches!(pane.mode, Mode::Bang), "`!` displaces plan mode");
        pane.on_key(key(KeyCode::Backspace, KeyModifiers::NONE));
        assert!(
            matches!(pane.mode, Mode::Default),
            "leaving `!` returns to the default chat"
        );
    }

    /// Enter ships the command as its own event
    #[test]
    fn bang_enter_ships_the_command_and_waits_to_echo() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.type_keys("ls -la");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("ls -la".to_string()))
        );
        assert!(matches!(pane.mode, Mode::Default), "submit leaves the mode");
        assert_eq!(pane.prompt.text(), "", "submit clears the draft");
        assert!(pane.transcript.message_texts().is_empty(), "nothing echoed yet");

        // The run holds the frame and claims the status badge, clipped to fit.
        pane.manual_running(Some("x".repeat(60)));
        let screen = render(&mut pane, (40, 8));
        // A 40-cell rule leaves the command 31 cells after the frame.
        assert!(screen.contains(&format!("[ ! {}… ]", "x".repeat(30))), "{screen}");
        let running = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let running: Vec<&str> = running.lines().collect();
        assert_eq!(running[5], "m".repeat(40), "the frame stays bang while running");
        assert_eq!(running[7], "m".repeat(40));

        // Landing: the line echoes in the bang style, the output dim, and the
        // pane hands back the command that ran.
        assert_eq!(pane.manual_done("[exit 1]\nboom"), Some("x".repeat(60)));
        assert_eq!(
            pane.transcript.message_texts(),
            [
                format!("! {}", "x".repeat(60)),
                String::new(),
                "[exit 1]".to_string(),
                "boom".to_string()
            ]
        );
        let done = draw_styles(|frame, area| pane.render(frame, area), (40, 8));
        let done: Vec<&str> = done.lines().collect();
        assert_eq!(done[5], "d".repeat(40), "the frame relaxes when the run ends");
        assert_eq!(done[7], "d".repeat(40));
        // A second landing has nothing to finish.
        assert_eq!(pane.manual_done("again"), None);

        // A run with a badge renders at every size.
        pane.manual_running(Some("cargo build".to_string()));
        for size in [(60, 8), (6, 3), (2, 1), (1, 0)] {
            render(&mut pane, size);
        }
    }

    /// A multi-line command runs verbatim and echoes every line, indented like
    /// a submitted one.
    #[test]
    fn a_multiline_manual_command_echoes_its_lines() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.on_paste("cargo build");
        pane.on_key(key(KeyCode::Enter, KeyModifiers::ALT));
        pane.on_paste("cargo test");
        assert_eq!(pane.prompt.text(), "cargo build\ncargo test");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("cargo build\ncargo test".to_string()))
        );

        pane.manual_running(Some("cargo build\ncargo test".to_string()));
        assert_eq!(
            pane.manual_done("done"),
            Some("cargo build\ncargo test".to_string())
        );
        assert_eq!(
            pane.transcript.message_texts(),
            ["! cargo build", "  cargo test", "", "done"]
        );
    }

    /// The marker alone runs nothing, and the mode stays on for the command.
    #[test]
    fn bang_enter_on_an_empty_command_is_a_noop() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(matches!(pane.mode, Mode::Bang), "the mode stays on");
        assert_eq!(pane.prompt.text(), "");
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("! alone runs nothing"), "{screen}");
        // Whitespace-only is just as empty.
        pane.on_paste("   ");
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(matches!(pane.mode, Mode::Bang));
    }

    /// A manual command never interrupts a running turn, and waits for it.
    #[test]
    fn bang_enter_waits_for_a_running_turn() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.on_paste("cargo build");
        pane.set_generating(true);
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.prompt.text(), "cargo build", "the draft is kept");
        assert!(pane.queued.is_empty(), "a command is not a message");
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("manual commands wait for the turn"), "{screen}");

        // Once the turn is done, the same draft ships as a command.
        pane.set_generating(false);
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("cargo build".to_string()))
        );
    }

    /// One manual command at a time: a second waits rather than mislabeling the
    /// first run's echo.
    #[test]
    fn a_second_manual_command_waits_for_the_first() {
        let mut pane = Pane::default();
        pane.manual_running(Some("first".to_string()));
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.on_paste("second");
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert_eq!(pane.prompt.text(), "second");
        let screen = render(&mut pane, (40, 8));
        assert!(screen.contains("a manual command is already running"), "{screen}");
    }

    /// Esc cancels a manual command.
    #[test]
    fn esc_cancels_a_manual_command_without_spilling_the_queue() {
        let mut pane = Pane::default();
        pane.manual_running(Some("cargo build".to_string()));
        pane.queue_message("meanwhile".into());
        assert_eq!(
            pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE)),
            Some(PaneEvent::Cancel)
        );
        assert_eq!(pane.queued.front(), Some(&"meanwhile".into()));
        // The run is still in flight; its framed output lands when it does.
        assert!(render(&mut pane, (40, 8)).contains("[ ! cargo build ]"));
    }

    /// A paste starting with the marker enters the mode, the marker stripped.
    #[test]
    fn a_pasted_bang_command_enters_the_mode() {
        let mut pane = Pane::default();
        pane.on_paste("!echo hi");
        assert!(matches!(pane.mode, Mode::Bang));
        assert_eq!(pane.prompt.text(), "echo hi");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("echo hi".to_string()))
        );

        // Into a non-empty draft the same paste is ordinary text.
        let mut literal = Pane::default();
        literal.on_paste("run this");
        literal.on_paste("!echo hi");
        assert!(matches!(literal.mode, Mode::Default));
        assert_eq!(literal.prompt.text(), "run this!echo hi");
    }
    /// Inside a command, Tab completes the argument under the caret as a file
    /// (bash's default) while neither prefix popup applies: an `@` is just
    /// text, and a leading `/resume` is a path, not the session chooser.
    #[test]
    fn bang_mode_completes_arguments_not_prefixes() {
        let mut pane = Pane::default();
        pane.set_session_dir(PathBuf::from("/tmp/root"), PathBuf::from("/tmp/proj"));
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));

        // The command's own word never completes, not even on Tab.
        pane.type_keys("cat");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(pane.popup.is_none(), "the command word is not a file");

        // Tab completes the argument over this package; the hint offers Tab
        // alone, since Enter here runs the command.
        pane.type_keys(" Cargo");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Files(_))));
        let screen = render(&mut pane, (60, 14));
        assert!(screen.contains("Cargo.toml"), "{screen}");
        assert!(screen.contains("Tab insert · Esc close"), "{screen}");
        assert!(!screen.contains("Tab/Enter"), "{screen}");

        // Tab again accepts the highlighted path and closes the list.
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "cat Cargo.toml");
        assert!(pane.popup.is_none(), "accepting closes the list");

        // Enter runs the command even while a list is open: only Tab accepts.
        pane.type_keys(" src/pane");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "the list reopened");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("cat Cargo.toml src/pane".to_string()))
        );
        assert!(pane.popup.is_none(), "submitting clears the draft and the list");

        // A leading `/resume` is a path in a command, never the chooser.
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.on_paste("/resume fix");
        assert!(!matches!(pane.popup, Some(Popup::Sessions(_))));
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Command("/resume fix".to_string()))
        );
    }

    /// The list opens only on Tab and follows the word: typing never opens
    /// it, an ended word closes it, and Tab there opens nothing.
    /// A path argument outside the working directory completes too: the token
    /// names the directory to list, and the accepted path is inserted as typed.
    #[test]
    fn paths_outside_the_working_directory_complete() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("notes.md"), "").unwrap();
        let path = tmp.path().display().to_string();

        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.on_paste(&format!("cat {path}/not"));
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(
            matches!(pane.popup, Some(Popup::Files(_))),
            "the named directory lists"
        );
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE)); // accept
        assert_eq!(pane.prompt.text(), format!("cat {path}/notes.md"));
    }

    /// A mention completes paths outside the working directory too: the token
    /// names the directory to list, and the `@` stays in the inserted text.
    #[test]
    fn mentions_complete_paths_outside_the_working_directory() {
        let mut pane = Pane::default();
        pane.type_keys("see @../tart-ag");
        assert!(matches!(pane.popup, Some(Popup::Files(_))));
        let screen = render(&mut pane, (70, 14));
        assert!(screen.contains("../tart-agents/"), "{screen}");

        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "see @../tart-agents/");
    }

    /// Accepting a directory keeps the list open and following into it, so
    /// Tab walks down the tree; a completed file closes the list.
    #[test]
    fn accepting_a_directory_keeps_completing() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.type_keys("cat ../tart-ag");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE)); // open
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE)); // accept the directory
        assert_eq!(pane.prompt.text(), "cat ../tart-agents/");
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "the list follows in");

        // Typing refilters the new directory; another directory keeps going.
        pane.on_paste("sr");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "cat ../tart-agents/src/");
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "still walking");

        // A completed file closes the list.
        pane.on_paste("lib");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "cat ../tart-agents/src/lib.rs");
        assert!(pane.popup.is_none(), "a completed file closes the list");
    }

    /// Mentions walk into directories the same way, `@` and all: the list
    /// opens on the `@` itself, so the first Tab already accepts.
    #[test]
    fn mention_accepts_walk_into_directories() {
        let mut pane = Pane::default();
        pane.type_keys("see @../tart-ag");
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "the @ opened it");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "see @../tart-agents/");
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "the list follows in");

        pane.on_paste("sr");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(pane.prompt.text(), "see @../tart-agents/src/");
        assert!(matches!(pane.popup, Some(Popup::Files(_))), "still walking");
    }

    #[test]
    fn completions_open_only_on_tab() {
        let mut pane = Pane::default();
        pane.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        pane.type_keys("cat Cargo");
        assert!(pane.popup.is_none(), "typing never opens the list");

        // Tab opens it, typing refilters it, Esc closes it.
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Files(_))));
        pane.on_key(key(KeyCode::Char('x'), KeyModifiers::NONE));
        assert!(
            matches!(pane.popup, Some(Popup::Files(_))),
            "an open list refilters"
        );
        pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(pane.popup.is_none(), "Esc closes the list");

        // Tab re-opens it on the same word; ending the word closes it, and a
        // Tab there has nothing to open.
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Files(_))));
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(pane.popup.is_none(), "an ended word closes it");
        pane.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(pane.popup.is_none(), "an ended word has nothing to complete");

        let mut bare = Pane::default();
        bare.on_key(key(KeyCode::Char('!'), KeyModifiers::NONE));
        bare.on_paste("cargo");
        bare.on_key(key(KeyCode::Tab, KeyModifiers::NONE));
        assert!(bare.popup.is_none());
        assert_eq!(bare.prompt.text(), "cargo");
    }

    /// The top rule carries the queued-message snippet, right-aligned.
    #[test]
    fn the_top_rule_shows_the_queued_snippet() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("text"));
        let idle = render(&mut pane, (60, 8));
        assert!(!idle.contains("queued:"), "{idle}");

        pane.queue_message("update feature XYZ".into());
        let screen = render(&mut pane, (60, 8));
        assert!(screen.contains("queued: 'update feature XYZ'"), "{screen}");
        // The snippet sits in the rule: dashes run right up to it.
        let at = screen.find("queued:").expect("snippet");
        assert!(screen[..at].ends_with('─'), "{screen}");

        // A freed slot takes the next message.
        pane.queued.pop_front(); // the requeue drains the slot
        pane.queue_message("actually, stop".into());
        let screen = render(&mut pane, (60, 8));
        assert!(screen.contains("queued: 'actually, stop'"), "{screen}");
        assert!(!screen.contains("XYZ"), "{screen}");
    }

    /// The snippet ellipsizes by cells and yields to narrow rules.
    #[test]
    fn queued_rule_text_ellipsizes() {
        assert_eq!(
            queued_rule_text("fix it", 40),
            Some("queued: 'fix it'".to_string())
        );
        // Newlines read as spaces: the preview is one line.
        assert_eq!(
            queued_rule_text("fix the\nlogin flow", 40),
            Some("queued: 'fix the login flow'".to_string())
        );
        // An exactly-in-budget message fits without the ellipsis.
        assert_eq!(
            queued_rule_text("abcdefghij", 20),
            Some("queued: 'abcdefghij'".to_string())
        );
        // A long snippet ellipsizes inside the quotes, cut visible.
        assert_eq!(
            queued_rule_text("update the login flow today", 20),
            Some("queued: 'update th…'".to_string())
        );
        // Wide graphemes pay two cells, not one count: 6 cells into a
        // 5-cell budget cuts after two, into a 3-cell budget after one.
        assert_eq!(
            queued_rule_text("日本語", 15),
            Some("queued: '日本…'".to_string())
        );
        assert_eq!(queued_rule_text("日本語", 13), Some("queued: '日…'".to_string()));
        // Too narrow for even the skeleton: no snippet at all.
        assert_eq!(queued_rule_text("x", 11), None);
    }

    /// A cancelled turn keeps its partial answer; main adds only the marker.
    #[test]
    fn a_cancelled_turn_keeps_its_partial_answer() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("earlier"));
        pane.begin_response();
        pane.transcript.append("earlier answer");

        // The next turn, as main drives it: submit echoes the draft, the
        // response begins, then the stream arrives and Esc lands.
        pane.on_paste("write a story");
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Submit("write a story".into()))
        );
        pane.begin_response();
        pane.set_generating(true);
        pane.transcript.append_thinking("thinking");
        pane.transcript.append("Once upon");
        pane.set_generating(false);
        pane.note("⎋ cancelled");

        let screen = render(&mut pane, (60, 20));
        assert!(screen.contains("earlier answer"), "{screen}");
        assert!(screen.contains("write a story"), "{screen}");
        assert!(screen.contains("Once upon"), "{screen}");
        assert!(screen.contains("⎋ cancelled"), "{screen}");
    }

    #[test]
    fn echo_renders_the_prompt_and_indents_continuations() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("banner"));

        pane.echo("first\nsecond");

        assert_eq!(
            pane.transcript.message_texts(),
            ["banner", "", "❯ first", "  second", ""]
        );
    }

    /// A `/resume` line opens the session chooser; Enter swaps to the picked
    /// session, and the chooser never swaps under a running turn.
    #[test]
    fn a_resume_line_opens_the_chooser_and_enter_swaps() {
        let root = tempfile::tempdir().unwrap();
        let project = PathBuf::from("/tmp/proj");
        let dir = root.path().join("tmp-proj");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("20260101-000000.jsonl.gz");
        let text = "{\"type\":\"message\",\"role\":\"system\",\"content\":\"s\"}\n\
             {\"type\":\"message\",\"role\":\"user\",\"content\":\"fix the login flow\"}\n";
        let mut member = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        std::io::Write::write_all(&mut member, text.as_bytes()).unwrap();
        std::fs::write(&file, member.finish().unwrap()).unwrap();
        let mut pane = Pane::default();
        pane.set_session_dir(root.path().to_path_buf(), project);

        pane.type_keys("/resume fix");
        assert!(matches!(pane.popup, Some(Popup::Sessions(_))));

        // Enter picks the highlighted session and clears the draft.
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Resume(file))
        );
        assert_eq!(pane.prompt.text(), "");

        // Esc closes the chooser; the draft survives. Reopened, a generating
        // turn keeps the chooser from swapping.
        pane.type_keys("/resume fix");
        pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(pane.popup.is_none());
        assert_eq!(pane.prompt.text(), "/resume fix");
        pane.on_key(key(KeyCode::Char('x'), KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Sessions(_))));
        pane.set_generating(true);
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
    }

    /// A `/rewind` line opens the turn chooser; Enter rewinds to the picked turn,
    /// and a generating turn keeps the chooser from cutting the record.
    #[test]
    fn a_rewind_line_opens_the_chooser_and_enter_picks() {
        let conversation = Conversation::new().unwrap();
        conversation.push_user("fix the login flow".to_string()).unwrap();
        conversation.push_assistant("done".to_string()).unwrap();
        conversation.push_user("now add tests".to_string()).unwrap();
        let mut pane = Pane::default();
        pane.set_conversation(&conversation);

        // The chooser lists the turns; typing filters like any picker.
        pane.type_keys("/rewind tests");
        assert!(matches!(pane.popup, Some(Popup::Turns(_))));

        // Enter picks the highlighted turn, newest first, and clears the
        // draft: the cut lands just before the message, which returns to
        // the composer for editing.
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Rewind {
                start: 3,
                draft: Some("now add tests".into())
            })
        );
        assert_eq!(pane.prompt.text(), "");
        pane.set_draft("now add tests".into());
        assert_eq!(pane.prompt.text(), "now add tests");

        // Esc closes the chooser; the draft survives. Reopened, a generating
        // turn keeps the chooser from cutting the record under the worker.
        pane.on_key(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        pane.type_keys("/rewind tests");
        pane.on_key(key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(pane.popup.is_none());
        assert_eq!(pane.prompt.text(), "/rewind tests");
        pane.on_key(key(KeyCode::Char('x'), KeyModifiers::NONE));
        assert!(matches!(pane.popup, Some(Popup::Turns(_))));
        pane.set_generating(true);
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        // A manual command in flight holds the rewind too: its exchange must
        // not land on the cut record when it finishes.
        pane.set_generating(false);
        pane.manual_running(Some("sleep 30".to_string()));
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            None,
            "the chooser stays, rebuilt on the refused Enter"
        );
    }

    /// A `/model` line opens the agent chooser; Enter picks the highlighted
    /// agent, and a generating turn defers the switch rather than swapping the
    /// record under the worker.
    #[test]
    fn a_model_line_opens_the_chooser_and_enter_picks() {
        let choice = AgentChoice {
            provider: "zai".to_string(),
            name: "tart".to_string(),
            model: "glm-5.3".to_string(),
        };
        let mut pane = Pane::default();
        pane.set_models(vec![choice.clone()]);

        // Typing filters: a query naming no agent highlights nothing, and
        // Enter then has nothing to pick and the chooser stays open.
        pane.type_keys("/model nomatch");
        assert!(matches!(pane.popup, Some(Popup::Models(_))));
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(matches!(pane.popup, Some(Popup::Models(_))), "nothing to pick");

        pane.on_key(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        pane.type_keys("/model glm");
        assert!(matches!(pane.popup, Some(Popup::Models(_))));
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Model(choice.clone()))
        );
        assert_eq!(pane.prompt.text(), "");

        // A pick while a turn runs is safe: the worker holds its own clone,
        // so the swap lands on the next turn.
        pane.type_keys("/model glm");
        pane.set_generating(true);
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Model(choice))
        );
    }

    /// Replaying a session renders the echoes, tool headers, and answers the
    /// live stream would have shown.
    #[test]
    fn replayed_turns_render_like_live_ones() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("banner"));
        let replay = [
            Progress::User("run it".to_string()),
            Progress::Thinking("thinking".to_string()),
            // A replayed tool box: the header, finished empty.
            Progress::ToolStart {
                id: "call_0".to_string(),
                name: "bash".to_string(),
                arguments: r#"{"command":"ls -la"}"#.to_string(),
            },
            Progress::ToolOutput {
                id: "call_0".to_string(),
                output: String::new(),
                exit: Some(0),
            },
            Progress::Answer("done".to_string()),
        ];
        pane.extend(replay);

        let screen = render(&mut pane, (60, 20));
        assert!(screen.contains("❯ run it"), "{screen}");
        assert!(screen.contains("Bash(ls -la)"), "{screen}");
        assert!(screen.contains("(no output)"), "{screen}");
        assert!(screen.contains("done"), "{screen}");
        // The thinking run rides below the echo, exactly as a live turn.
        let echo_at = screen.find("❯ run it").unwrap();
        let thinking_at = screen.find("Thinking").unwrap();
        assert!(echo_at < thinking_at, "{screen}");
    }

    /// Validate copy mode isn't exited prematurely.
    #[test]
    fn copy_mode_swallows_keys_and_survives_resizes() {
        let mut pane = Pane::default();
        for i in 0..10 {
            pane.transcript
                .push(Line::from(format!("message {i} aaaa bbbb cccc dddd")));
        }
        render(&mut pane, (14, 24)); // narrow: several wrapped rows each
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        for _ in 0..5 {
            pane.on_key(key(KeyCode::Up, KeyModifiers::NONE));
        }
        assert!(pane.copy.expect("copy cursor").row > 10);
        pane.on_key(key(KeyCode::Char('u'), KeyModifiers::CONTROL)); // eaten
        pane.on_key(key(KeyCode::PageUp, KeyModifiers::NONE));

        render(&mut pane, (80, 24)); // grow
        let cursor = pane.copy.expect("resize left copy mode");
        assert_eq!(cursor.row, pane.transcript.rows().len() - 1, "not clamped");

        assert!(pane.escape());
        assert!(render(&mut pane, (40, 10)).contains("❯ ")); // live again
    }

    /// Space anchors, movement reshapes, Enter ships the selection out and
    /// leaves copy mode.
    #[test]
    fn enter_copies_the_selection_and_exits() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("abc def"));
        render(&mut pane, (20, 8)); // rows exist before the cursor walks them
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT)); // enter, at (0, 0)
        pane.on_key(key(KeyCode::Right, KeyModifiers::NONE)); // to (0, 1)
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE)); // anchor
        for _ in 1.."abc def".len() {
            pane.on_key(key(KeyCode::Right, KeyModifiers::NONE)); // to row end
        }
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Copy("bc def".into()))
        );
        assert!(pane.copy.is_none());
        assert!(render(&mut pane, (40, 10)).contains("❯ ")); // live again
    }

    /// `q`, a bare Enter, and an anchored-but-empty selection all leave
    /// without clobbering the clipboard.
    #[test]
    fn leaving_without_a_selection_copies_nothing() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("abc"));
        render(&mut pane, (20, 8));
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE));
        assert_eq!(pane.on_key(key(KeyCode::Char('q'), KeyModifiers::NONE)), None);
        assert!(pane.copy.is_none());

        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT)); // back in
        assert_eq!(pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(pane.copy.is_none());

        let mut empty = Pane::default(); // anchored, but no rows to select
        render(&mut empty, (20, 8));
        empty.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        empty.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE));
        assert_eq!(empty.on_key(key(KeyCode::Enter, KeyModifiers::NONE)), None);
        assert!(empty.copy.is_none());
    }

    /// The band lights exactly the copied cells: light-black over the
    /// selection, nothing anywhere else on screen.
    #[test]
    fn selection_paints_a_dark_gray_band() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("abc def"));
        render(&mut pane, (20, 8)); // rows exist before the cursor walks them
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        pane.on_key(key(KeyCode::Home, KeyModifiers::NONE));
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE)); // anchor (0, 0)
        for _ in 1.."abc def".len() {
            pane.on_key(key(KeyCode::Right, KeyModifiers::NONE)); // to (0, 6)
        }
        let grid = draw_backgrounds(|frame, area| pane.render(frame, area), (20, 8));
        let mut lines = grid.lines();
        assert_eq!(
            lines.next(),
            Some(format!("{}{}", "#".repeat(7), ".".repeat(13)).as_str())
        );
        assert!(lines.all(|line| !line.contains('#')));
    }

    /// A rewrap between Space and Enter re-clamps the anchor with the cursor
    #[test]
    fn anchored_selection_survives_a_rewrap() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("abcdef"));
        pane.transcript.push(Line::from("z"));
        render(&mut pane, (40, 8)); // rows: ["abcdef", "z"]
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT)); // (1, 0)
        pane.on_key(key(KeyCode::Up, KeyModifiers::NONE)); // (0, 0)
        for _ in 0..5 {
            pane.on_key(key(KeyCode::Right, KeyModifiers::NONE)); // (0, 5)
        }
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE)); // anchor
        pane.on_key(key(KeyCode::Down, KeyModifiers::NONE)); // (1, 0)
        render(&mut pane, (3, 8)); // rows: ["abc", "def", "z"]
        assert_eq!(
            pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE)),
            Some(PaneEvent::Copy("c\nd".into()))
        );
    }

    #[test]
    fn tiny_terminal_renders_without_panic() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("text"));
        render(&mut pane, (6, 3));
        render(&mut pane, (2, 1));
        render(&mut pane, (1, 0));
        // A queued message renders (or skips) at every size too.
        pane.queue_message("queued up".into());
        render(&mut pane, (6, 3));
        render(&mut pane, (2, 1));
        render(&mut pane, (1, 0));
        // The badge must skip out-of-bounds bars like `rule` does.
        pane.set_usage(45_000, 0, 3_000);
        render(&mut pane, (6, 3));
        // The /perf line must skip out-of-bounds bars like `rule` does.
        pane.set_perf(Some(" fps 60 ".into()));
        render(&mut pane, (6, 3));
        render(&mut pane, (2, 1));
        render(&mut pane, (1, 0));
    }

    #[test]
    fn ctrl_o_expands_tool_output_in_live_mode_only() {
        let mut pane = Pane::default();
        pane.transcript.start_tool(
            "call_0".to_string(),
            "bash".to_string(),
            r#"{"command":"seq 20"}"#.to_string(),
        );
        let mut output = String::new();
        for i in 0..20 {
            let _ = writeln!(output, "line {i}");
        }
        pane.finish_tool("call_0", output, Some(0));
        let collapsed = render(&mut pane, (60, 30));
        assert!(collapsed.contains("ctrl+o to expand"));

        pane.on_key(key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(render(&mut pane, (60, 30)).contains("line 10"));

        // Copy mode swallows Ctrl+O before the control branch.
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        pane.on_key(key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(pane.copy.is_some(), "still in copy mode");

        pane.escape();
        pane.on_key(key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(!render(&mut pane, (60, 30)).contains("line 10"));
    }

    #[test]
    fn ctrl_t_toggles_in_live_mode_and_is_inert_in_copy_mode() {
        let mut pane = Pane::default();
        pane.transcript.push(Line::from("❯ hi"));
        pane.begin_response();
        pane.transcript.append_thinking("visible reasoning");
        pane.transcript.append("answer");

        // Hidden by default: the placeholder shows, the reasoning does not.
        let hidden = render(&mut pane, (40, 12));
        assert!(hidden.contains("Thinking"));
        assert!(!hidden.contains("visible reasoning"));

        pane.on_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        let shown = render(&mut pane, (40, 12));
        assert!(shown.contains("visible reasoning"));

        // Copy mode swallows Ctrl+T before the control branch (inert by design).
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT));
        pane.on_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(pane.escape(), "still in copy mode");
        assert!(render(&mut pane, (40, 12)).contains("visible reasoning"));

        pane.on_key(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(render(&mut pane, (40, 12)).contains("Thinking"));
    }

    #[test]
    fn animating_tracks_live_work_only() {
        let mut pane = Pane::default();
        assert!(!pane.animating(), "a fresh pane has nothing animating");

        pane.set_generating(true);
        assert!(pane.animating(), "the main turn's spinner runs");
        pane.set_generating(false);
        assert!(!pane.animating(), "the turn's end stops the timer");

        pane.manual_running(Some("cargo test".to_string()));
        assert!(pane.animating(), "a manual command's spinner runs");
        pane.manual_done("done").unwrap();
        assert!(!pane.animating(), "the manual command's end stops the timer");

        pane.start_agent(AgentId::from(0), "task");
        assert!(pane.animating(), "a subagent's slot spinner runs");
        pane.finish_agent(AgentId::from(0), String::new(), None);
        assert!(!pane.animating(), "the slot frees with the subagent");
    }

    /// The answer's markdown palette lands on screen: an H3 bold, inline code
    /// light yellow, a link's label light blue, its destination dim.
    #[test]
    fn markdown_colors_render_end_to_end() {
        let mut pane = Pane::default();
        pane.extend([
            Progress::User("colors".to_string()),
            Progress::Answer(
                "### Head\n\nrun `cargo test` and see [the docs](https://example.com)".to_string(),
            ),
        ]);
        let styles = draw_styles(|frame, area| pane.render(frame, area), (40, 12));
        let rows: Vec<&str> = styles.lines().collect();
        assert!(rows[2].starts_with("BBBB"), "the H3 is bold: {styles}");
        assert!(
            styles.contains("yyyyyyyyyy"),
            "inline code is light yellow: {styles}"
        );
        assert!(
            styles.contains("llllllll"),
            "the link label is light blue: {styles}"
        );
        assert!(
            styles.contains("dddddddddddddddddd"),
            "the destination is dim: {styles}"
        );
    }

    #[test]
    fn answers_render_markdown_end_to_end() {
        let mut pane = Pane::default();
        pane.extend([
            Progress::User("show off".to_string()),
            Progress::Answer("## Done\n\n- item **one**".to_string()),
        ]);
        let screen = render(&mut pane, (40, 12));
        assert!(screen.contains("Done"), "{screen}");
        assert!(screen.contains("• item one"), "{screen}");
        assert!(!screen.contains("**"), "{screen}");
        assert!(!screen.contains("##"), "{screen}");

        // The emphasized word really is styled on screen.
        let styles = draw_styles(|frame, area| pane.render(frame, area), (40, 12));
        assert!(styles.contains("BBB"), "{styles}");

        // Copy mode copies the rendered form: the markers stay gone.
        render(&mut pane, (40, 12));
        pane.on_key(key(KeyCode::Up, KeyModifiers::SHIFT)); // enter at the tail
        pane.on_key(key(KeyCode::Home, KeyModifiers::NONE)); // the top
        pane.on_key(key(KeyCode::Char(' '), KeyModifiers::NONE)); // anchor
        pane.on_key(key(KeyCode::End, KeyModifiers::NONE)); // the bottom row
        for _ in 0.."• item one".len() {
            pane.on_key(key(KeyCode::Right, KeyModifiers::NONE));
        }
        let Some(PaneEvent::Copy(text)) = pane.on_key(key(KeyCode::Enter, KeyModifiers::NONE))
        else {
            panic!("copy mode ships no selection");
        };
        assert!(text.contains("Done"), "{text}");
        assert!(text.contains("• item one"), "{text}");
        assert!(!text.contains("**"), "{text}");
    }
    /// A background child's view never draws
    #[test]
    fn unobserved_views_never_fold() {
        let (mut pane, _agent, _record, _wake, _agents) = setup_tests();
        let id = AgentId::from(1);
        pane.child_event(
            id,
            &Progress::ToolStart {
                id: id.tag(),
                name: AGENT_TOOL.to_string(),
                arguments: "probe".to_string(),
            },
        );
        for round in 0..10 {
            pane.child_event(id, &Progress::Thinking(format!("round {round} reasoning ")));
            pane.child_event(
                id,
                &Progress::ToolStart {
                    id: format!("t{round}"),
                    name: "bash".into(),
                    arguments: r#"{"command":"cargo test"}"#.into(),
                },
            );
            pane.child_event(
                id,
                &Progress::ToolOutput {
                    id: format!("t{round}"),
                    output: "ok".into(),
                    exit: Some(0),
                },
            );
            pane.child_event(id, &Progress::Answer(format!("round {round} answer ")));
        }
        let view = &pane.children.first().expect("the view exists").1;
        assert!(view.rows().is_empty(), "no rows were ever folded");

        // And rendering draws the main conversation only: the child's
        // content stays off the screen until it is observed.
        let screen = render(&mut pane, (40, 12));
        assert!(!screen.contains("round 5 answer"), "{screen}");
    }
}
