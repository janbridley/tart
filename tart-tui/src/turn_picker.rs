//! Rewind-point picker, triggered via `/rewind`.

use tart_agents::{ImageAttachment, Transcript as Conversation};

use crate::file_mentions::Picker;
use crate::pane::{ONE_LINE_CAP, clip_line};
use crate::recorded::synthetic;

/// One turn's row: its number, counted from the session's first, beside its
/// opening line capped with an ellipsis.
///
/// The numbers keep rows unique where two messages open alike, which is how
/// [`Picker::selected`] recovers the pick behind a row; they join the fuzzy
/// query too, so digits alone find their turn.
fn label(number: usize, text: &str) -> String {
    format!("{number}  {}", clip_line(text, ONE_LINE_CAP))
}

/// Open the rewind chooser over `conversation`'s user turns, filtered by `query`.
///
/// Newest messages are at the top, then the start of the session, with each pick
/// holding a numeric tag for its turn index.
pub(crate) fn rewind_picker(
    conversation: &Conversation,
    query: String,
) -> Option<Picker<(usize, Option<String>)>> {
    let turns = conversation.user_turns();
    // The record's first user message sits just past the system prompt, so
    // rewinding there empties the conversation: a `/clear` into a fresh file.
    let start_row = (turns.first()?.0, None);
    let mut picks: Vec<_> = turns
        .into_iter()
        .enumerate()
        .filter(|(_, (_, text))| !synthetic(text))
        .map(|(number, (start, text))| {
            let label = if text.trim().is_empty() {
                label(
                    number + 1,
                    &ImageAttachment::describe("", conversation.user_image_count(start)),
                )
            } else {
                label(number + 1, &text)
            };
            ((start, Some(text)), label)
        })
        .collect();
    // Newest first: the closest rewind point leads the unfiltered list.
    picks.reverse();
    picks.push((start_row, "(start of session)".to_string()));
    Some(Picker::from_picks(picks, query))
}
