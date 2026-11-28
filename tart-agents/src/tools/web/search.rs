//! The search tool: ddgs's argv, its results file, and the rendering the model reads.

use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

use crate::backends::Tool;
use crate::tools::{
    ToolOutput, combined_output, command_text, landed_kill, parse_arguments, string_field,
    timeout_text, tool,
};

use super::{run_cli, tool_binary, web_command, web_scratch};

/// Give ddgs time to try multiple search backends.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(60);

/// Results returned when the model does not ask for a number.
const DEFAULT_SEARCH_RESULTS: u64 = 8;

/// Most results one search may return.
const MAX_SEARCH_RESULTS: u64 = 25;

/// The search tool's definition, offered only when a ddgs CLI is installed.
fn search_definition() -> Tool {
    tool(
        "search",
        "Search the web and return ranked results (title, url, snippet). \
        Runs ddgs outside the sandbox, so it has network access but \
        cannot read or write files",
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for"},
                "max_results": {
                    "type": "integer",
                    "description": "Results to return, 1-25; default 8"
                },
                "timelimit": {
                    "type": "string",
                    "description": "Only results from the past d(ay), w(eek), m(onth), or y(ear)"
                },
                "news": {
                    "type": "boolean",
                    "description": "Search news articles instead of web pages"
                }
            },
            "required": ["query"]
        }),
    )
}

/// Offer the search tool when the ddgs executable is available.
#[must_use]
pub(crate) fn search() -> Option<Tool> {
    tool_binary("TART_SEARCH_BIN", "ddgs").map(|_| search_definition())
}

/// One parsed search tool call.
#[derive(Debug)]
pub(in crate::tools) struct Search {
    /// The query, passed to ddgs as a single argv element.
    query: String,
    /// Results to return, clamped to 1-25.
    max_results: u64,
    /// Recency window, one of the letters ddgs understands; `None` is any time.
    timelimit: Option<String>,
    /// Search news articles rather than web pages.
    news: bool,
}

/// Parse search arguments with bounds and defaults suitable for ddgs.
pub(in crate::tools) fn parse_search(arguments: &str) -> anyhow::Result<Search> {
    let args = parse_arguments(arguments)?;
    Ok(Search {
        query: string_field(&args, "search", "query")?,
        max_results: args["max_results"]
            .as_u64()
            .unwrap_or(DEFAULT_SEARCH_RESULTS)
            .clamp(1, MAX_SEARCH_RESULTS),
        timelimit: args["timelimit"]
            .as_str()
            .filter(|limit| matches!(*limit, "d" | "w" | "m" | "y"))
            .map(str::to_string),
        news: args["news"].as_bool().unwrap_or(false),
    })
}

/// Pass the query as one ddgs argument and request JSON in the scratch file.
fn ddgs_args(search: &Search, results: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        if search.news { "news" } else { "text" }.into(),
        "-q".into(),
        search.query.as_str().into(),
        "-m".into(),
        search.max_results.to_string().into(),
    ];
    if let Some(timelimit) = &search.timelimit {
        args.push("-t".into());
        args.push(timelimit.as_str().into());
    }
    args.push("-o".into());
    args.push(results.as_os_str().to_owned());
    args
}

/// Render ddgs results, falling back to CLI output when the JSON is unavailable.
pub(in crate::tools) fn run_search(search: &Search) -> ToolOutput {
    let Some(binary) = tool_binary("TART_SEARCH_BIN", "ddgs") else {
        return ToolOutput::new(
            "search: no ddgs CLI found; install one with `uv tool install ddgs` \
             or point TART_SEARCH_BIN at it"
                .to_string(),
            None,
        );
    };
    let scratch = match web_scratch() {
        Ok(scratch) => scratch,
        Err(error) => return ToolOutput::io_error(&error),
    };
    let results = scratch.path().join("results.json");
    let outcome = run_cli(
        web_command(&binary).args(ddgs_args(search, &results)),
        SEARCH_TIMEOUT,
    );
    if let Ok(json) = std::fs::read_to_string(results)
        && let Some(text) = render_results(search, &json)
    {
        return ToolOutput::new(text, Some(0));
    }
    match outcome {
        Ok(run) => {
            let text = combined_output(&run.output);
            let status = run.output.status;
            let text = if landed_kill(run.killed, status).is_some() {
                timeout_text(&text, SEARCH_TIMEOUT)
            } else {
                command_text(&text, status, false, false)
            };
            ToolOutput::new(text, status.code())
        }
        Err(error) => ToolOutput::io_error(&error),
    }
}

/// Get a trimmed, nonempty string from a result record if the key exists.
fn field<'a>(
    record: &'a serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Option<&'a str> {
    record
        .get(name)
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Turn ddgs's results file into the numbered list the model reads, or `None`.
fn render_results(search: &Search, json: &str) -> Option<String> {
    let records: Vec<serde_json::Map<String, serde_json::Value>> =
        serde_json::from_str(json).ok()?;
    if records.is_empty() {
        return Some(format!("no results for {:?}", search.query));
    }
    let mut rendered = format!(
        "{} results for {:?} (ddgs {})\n",
        records.len(),
        search.query,
        if search.news { "news" } else { "text" }
    );
    for (index, record) in records.iter().enumerate() {
        rendered.push_str(&render_result(index + 1, record));
    }
    Some(rendered)
}

/// One result: the title, an indented url, an indented date for news records,
/// and the snippet. Text records carry their address as `href`, news ones as `url`.
fn render_result(index: usize, record: &serde_json::Map<String, serde_json::Value>) -> String {
    let url = field(record, "href").or_else(|| field(record, "url"));
    let mut lines = vec![format!(
        "{index}. {}",
        field(record, "title").unwrap_or("(untitled)")
    )];
    for line in [url, field(record, "date"), field(record, "body")]
        .into_iter()
        .flatten()
    {
        lines.push(format!("   {line}"));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test assertions")]

    use super::*;
    use crate::backends::openai_responses::WireTool;

    #[test]
    fn search_definition_requires_query() {
        let tool = serde_json::to_value(WireTool::Function(search_definition())).unwrap();

        assert_eq!(tool["type"], "function");
        assert_eq!(tool["name"], "search");
        assert_eq!(tool["parameters"]["required"][0], "query");
    }

    #[test]
    fn search_arguments_map_to_ddgs() {
        let results = Path::new("/tmp/tart-search.json");
        for (input, expected) in [
            (
                r#"{"query":"rust web","max_results":5}"#,
                &["text", "-q", "rust web", "-m", "5"][..],
            ),
            (
                r#"{"query":"q","news":true,"timelimit":"d"}"#,
                &["news", "-q", "q", "-m", "8", "-t", "d"],
            ),
            (
                r#"{"query":"q","max_results":9000,"timelimit":"century","news":true}"#,
                &["news", "-q", "q", "-m", "25"],
            ),
            (
                r#"{"query":"q","max_results":0,"timelimit":"w"}"#,
                &["text", "-q", "q", "-m", "1", "-t", "w"],
            ),
        ] {
            let search = parse_search(input).unwrap();
            let args = ddgs_args(&search, results);
            assert_eq!(args[..args.len() - 2], *expected);
            assert_eq!(args[args.len() - 2..], ["-o", "/tmp/tart-search.json"]);
        }
        let error = parse_search(r#"{"timelimit":"d"}"#).unwrap_err().to_string();
        assert!(
            error.contains("The required parameter `query` is missing"),
            "{error}"
        );
    }

    #[test]
    fn render_results_formats_text_and_news_records() {
        let search = parse_search(r#"{"query":"rust"}"#).unwrap();
        let json = r#"[
            {"title":"Rust","href":"https://www.rust-lang.org","body":"  A systems language  "},
            {"title":"News","url":"https://example.com/n","date":"2026-08-01","body":"Today"}
        ]"#;

        let rendered = render_results(&search, json).unwrap();

        assert!(
            rendered.starts_with("2 results for \"rust\" (ddgs text)\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("1. Rust\n   https://www.rust-lang.org\n   A systems language\n")
        );
        assert!(rendered.contains("2. News\n   https://example.com/n\n   2026-08-01\n   Today\n"));
    }

    #[test]
    fn render_results_reports_no_results_and_rejects_non_json() {
        let search = parse_search(r#"{"query":"q"}"#).unwrap();

        assert!(render_results(&search, "[]").unwrap().contains("no results"));
        // ddgs's own failure mode: nothing written, its error on stdout.
        assert!(render_results(&search, "RatelimitException: ...").is_none());
        // The contract is an array; anything else is not ours to interpret.
        assert!(render_results(&search, r#"{"results":[]}"#).is_none());
    }
}
