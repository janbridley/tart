//! Search with ddgs and fetch web pages or PDFs outside the shell sandbox.

use std::fs::Permissions;
use std::io::{Read as _, Write as _};
use std::iter::successors;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::Context as _;
use reqwest::Url;
use reqwest::blocking::Client;
use reqwest::redirect::Policy as Redirects;

use crate::backends::Tool;

use super::{
    CancelToken, ToolOutput, bounded, combined_output, parse_arguments, run_watched, string_field,
    tool,
};

/// The destination policy for requests.
mod egress;
mod preprocessing;
mod search;

use egress::{PublicDns, check_destination};
pub(crate) use search::search;
pub(super) use search::{parse_search, run_search};

use dom_query::Document;
use preprocessing::math_to_text;

/// The total budget for a fetch's connection, redirects, and body.
const FETCH_TIMEOUT: Duration = Duration::from_secs(40);
/// Hops one fetch will follow before giving up.
const MAX_REDIRECTS: usize = 5;
/// The maximum downloaded response size in bytes.
const DOWNLOAD_CAP: usize = 32 * 1024 * 1024;
/// The maximum response size accepted for article extraction.
const EXTRACT_CAP: usize = 5 * 1024 * 1024;
/// Bytes of a non-PDF body handed back inline.
const RAW_MAX_BYTES: usize = 2_000_000;
/// Maximum tag-nesting depth before a body is rejected as pathological.
const NESTING_CAP: usize = 1_000;
/// Maximum `colspan` or `rowspan` accepted for article extraction.
const TABLE_SPAN_CAP: usize = 1_000;

/// Pages one fetch will read from a PDF.
const PDF_MAX_PAGES: usize = 60;
/// Bytes of PDF text returned to the model, keeping whole pages where they fit.
const PDF_MAX_BYTES: usize = 120_000;
/// Maximum number of pages with thin text layers to process with OCR.
const PDF_OCR_PAGES: usize = 20;
/// Fewer alphanumerics than this in a page's text layer marks it scanned.
const PDF_MIN_ALNUM: usize = 40;
/// Bytes searched for the `%PDF-` header, matching Poppler's search window.
const PDF_HEADER_WINDOW: usize = 1024;
/// The time budget for each Poppler or Tesseract invocation.
const PDF_TIMEOUT: Duration = Duration::from_secs(150);

/// Safari user agent from <https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/User-Agent>.
const USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 \
     (KHTML, like Gecko) Version/17.4 Safari/605.1.15";

/// The fetch tool's definition; the transport is in-process, so it is always offered.
pub(crate) fn fetch() -> Tool {
    tool(
        "fetch",
        "Read one web page as markdown, extracted automatically by the \
        built-in reader (article body, without boilerplate).\
        An empty extraction \
        usually means the page needs JavaScript: retry with raw=true, which fetches \
        the URL directly and suits JSON or plain-text endpoints. PDF urls (papers, \
        product datasheets, scanned documents) are detected and read natively instead.\
        GitHub file, pull, and issue urls are fetched through their plain-text\
        and API views automatically.\
        Runs outside the sandbox, so it has network \
        access but cannot read or write files; refuses non-public hosts",
        serde_json::json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The absolute http(s) URL to read"},
                "raw": {
                    "type": "boolean",
                    "description": "Fetch the URL directly with no extraction; default false"
                }
            },
            "required": ["url"]
        }),
    )
}

/// One parsed fetch tool call.
#[derive(Debug)]
pub(super) struct Fetch {
    /// The URL to read, validated before anything runs.
    url: String,
    /// Fetch the URL directly with no local extraction.
    raw: bool,
}

/// Parse a fetch request, defaulting to article extraction.
pub(super) fn parse_fetch(arguments: &str) -> anyhow::Result<Fetch> {
    let args = parse_arguments(arguments)?;
    Ok(Fetch {
        url: string_field(&args, "fetch", "url")?,
        raw: args["raw"].as_bool().unwrap_or(false),
    })
}

/// Find a CLI in the current override, the uv install directory, or PATH, in that order.
fn tool_binary(override_var: &str, name: &str) -> Option<PathBuf> {
    let pinned = std::env::var_os(override_var).map(PathBuf::from);
    let installed =
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(format!(".local/bin/{name}")));
    pinned
        .into_iter()
        .chain(installed)
        .find(|path| is_executable(path))
        .or_else(|| find_on_path(name))
}

/// The first executable `name` on `PATH`, if any.
fn find_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| is_executable(candidate))
}

/// Whether `path` is a file any user may execute.
fn is_executable(path: &Path) -> bool {
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111) != 0)
}

/// Build a CLI command with only HOME, TMPDIR, and PATH from the parent environment.
fn web_command(binary: &Path) -> Command {
    let mut command = Command::new(binary);
    command.env_clear();
    for name in ["HOME", "TMPDIR", "PATH"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
}

/// Pool connections and vet DNS answers before connecting.
/// Use this blocking client on plain threads, outside async runtimes.
static FETCH_CLIENT: LazyLock<Result<Client, String>> = LazyLock::new(|| {
    // Register a cryptography backend, otherwise reqwest rustls-no-provider panics.
    let _ = rustls::crypto::ring::default_provider().install_default();
    Client::builder()
        .user_agent(USER_AGENT)
        .redirect(redirect_policy())
        .dns_resolver(Arc::new(PublicDns))
        .connect_timeout(Duration::from_secs(10))
        .timeout(FETCH_TIMEOUT)
        .no_proxy()
        .build()
        .map_err(|error| format!("error: {:#}", anyhow::Error::new(error)))
});

/// Limit redirects and apply the original destination policy to each hop.
fn redirect_policy() -> Redirects {
    Redirects::custom(|attempt| {
        if let Err(refusal) = check_destination(attempt.url()) {
            // The sentence names the hop; the reason follows without its prefix.
            let reason = refusal.to_string();
            let reason = reason.strip_prefix("fetch: ").unwrap_or(&reason);
            let url = attempt.url().to_string();
            attempt.error(format!(
                "fetch: refusing redirect to non-public host {url}: {reason}"
            ))
        } else if attempt.previous().len() >= MAX_REDIRECTS {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

/// Whether a body starts like a PDF, in poppler's own header-search window.
fn is_pdf(body: &[u8]) -> bool {
    body[..body.len().min(PDF_HEADER_WINDOW)]
        .windows(5)
        .any(|window| window == b"%PDF-")
}

/// Map GitHub blobs to raw file URLs and pull requests and issues to API URLs.
fn github_text_view(url: &Url) -> Option<Url> {
    if url.scheme() != "https" || url.host_str()? != "github.com" {
        return None;
    }
    let segments = url.path_segments()?.collect::<Vec<_>>();
    let view = match segments.as_slice() {
        // A blob names a file: the raw host serves its bytes verbatim, query
        // and fragment dropped, path segments kept percent-encoded as parsed.
        [owner, repo, "blob", reference, path @ ..] if !path.is_empty() => format!(
            "https://raw.githubusercontent.com/{owner}/{repo}/{reference}/{}",
            path.join("/")
        ),
        [owner, repo, kind @ ("pull" | "issues"), number] if number.parse::<u64>().is_ok() => {
            format!(
                "https://api.github.com/repos/{owner}/{repo}/{}/{number}",
                if *kind == "pull" { "pulls" } else { "issues" }
            )
        }
        _ => return None,
    };
    Url::parse(&view).ok()
}

/// Response bytes and the URL reached after redirects.
#[derive(Debug)]
struct DownloadedBody {
    /// The response bytes, verified under [`DOWNLOAD_CAP`].
    bytes: Vec<u8>,
    /// The URL the response actually landed on after redirects.
    final_url: Url,
}

impl DownloadedBody {
    /// Download a bounded response from a URL already admitted by [`check_destination`].
    fn try_download(client: &Client, url: &Url) -> Result<Self, String> {
        let response = client
            .get(url.clone())
            .send()
            .and_then(reqwest::blocking::Response::error_for_status)
            .map_err(|error| format!("error: {:#}", anyhow::Error::new(error)))?;
        let final_url = response.url().clone();
        let mut bytes = Vec::new();
        response
            .take(DOWNLOAD_CAP as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("error: {error}"))?;
        if bytes.len() > DOWNLOAD_CAP {
            return Err(format!("error: body over {DOWNLOAD_CAP} bytes"));
        }
        Ok(Self { bytes, final_url })
    }

    /// Route PDFs to the PDF reader and other bodies to raw text or article extraction.
    fn read(&self, raw: bool) -> String {
        if is_pdf(&self.bytes) {
            return pdf_from_body(&self.bytes);
        }
        if raw {
            return bounded(&String::from_utf8_lossy(&self.bytes), RAW_MAX_BYTES);
        }
        extract_markdown(&self.bytes, &self.final_url)
    }
}

/// Guard the decoded HTML before extracting a bounded article body.
fn extract_markdown(body: &[u8], url: &Url) -> String {
    if body.len() > EXTRACT_CAP {
        return raw_hint(&format!("body over {EXTRACT_CAP} bytes"));
    }
    let html = std::str::from_utf8(body).map_or_else(
        |_| std::borrow::Cow::Owned(rs_trafilatura::encoding::transcode_to_utf8(body)),
        std::borrow::Cow::Borrowed,
    );
    let doc = Document::from(html.as_ref());
    // The reader's DOM traversal and table expansion need bounded input.
    let too_deep = successors(Some(doc.select("body").first()), |level| {
        let children = level.children();
        (!children.is_empty()).then_some(children)
    })
    .nth(NESTING_CAP)
    .is_some();
    if too_deep {
        return raw_hint(&format!("page nesting exceeds {NESTING_CAP} tags"));
    }
    // Large spans can make the reader allocate excessive memory during table expansion.
    if doc.select("[colspan], [rowspan]").iter().any(|cell| {
        ["colspan", "rowspan"].into_iter().any(|attr| {
            cell.attr(attr)
                .and_then(|value| value.trim().parse::<usize>().ok())
                .is_some_and(|value| value > TABLE_SPAN_CAP)
        })
    }) {
        return raw_hint(&format!("table colspan/rowspan exceeds {TABLE_SPAN_CAP}"));
    }
    let options = rs_trafilatura::Options {
        output_markdown: true,
        include_links: true,
        url: Some(url.to_string()),
        ..rs_trafilatura::Options::default()
    };
    let prepared = math_to_text(&doc);
    let extracted =
        std::panic::catch_unwind(|| rs_trafilatura::extract_with_options(&prepared, &options));
    if let Ok(Ok(result)) = extracted {
        let text = extraction_text(result.content_markdown, result.content_text);
        if !text.trim().is_empty() {
            return bounded(&text, RAW_MAX_BYTES);
        }
    }
    raw_hint("no content extracted; the page may need JavaScript or have no article body")
}

/// Stage the downloaded bytes privately for Poppler.
fn pdf_from_body(body: &[u8]) -> String {
    let extract = || -> std::io::Result<String> {
        let mut pdf = tempfile::Builder::new().suffix(".pdf").tempfile()?;
        pdf.write_all(body)?;
        Ok(pdf_text(pdf.path()))
    };
    extract().unwrap_or_else(|error| format!("error: {error}"))
}

/// The model-facing text of one extraction result.
fn extraction_text(markdown: Option<String>, text: String) -> String {
    markdown.filter(|md| !md.trim().is_empty()).unwrap_or(text)
}

/// Explain why extraction stopped and show how to request the raw response.
fn raw_hint(reason: &str) -> String {
    format!("fetch: {reason}; use `raw=true` for the unprocessed response")
}

/// Create an owner-only scratch directory that cleans up on drop.
fn web_scratch() -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .permissions(Permissions::from_mode(0o700))
        .tempdir()
}

/// Run a web helper under the shared process watchdog.
fn run_cli(command: &mut Command, timeout: Duration) -> std::io::Result<super::WatchedRun> {
    run_watched(command, Some(timeout), &CancelToken::new())
}

/// Run one PDF processing stage with the per-command timeout.
fn pdf_cli(command: &mut Command) -> Option<std::process::Output> {
    run_cli(command, PDF_TIMEOUT).ok().map(|run| run.output)
}

/// Read the total page count from pdfinfo when available.
fn page_count(pdf: &Path) -> Option<usize> {
    let output = pdf_cli(web_command(&find_on_path("pdfinfo")?).arg(pdf))?;
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|line| line.strip_prefix("Pages:")?.trim().parse().ok())
}

/// Render a single PDF page to a scratch PNG and read it with Tesseract.
fn ocr_page(pdf: &Path, page: usize, pdftoppm: &Path, tesseract: &Path) -> Option<String> {
    let scratch = web_scratch().ok()?;
    let prefix = scratch.path().join("page");
    let page = page.to_string();
    let render = pdf_cli(
        web_command(pdftoppm)
            .args(["-singlefile", "-f", &page, "-l", &page, "-r", "200", "-png"])
            .arg(pdf)
            .arg(&prefix),
    )?;
    if !render.status.success() {
        return None;
    }
    let ocr = pdf_cli(
        web_command(tesseract)
            .arg(prefix.with_extension("png"))
            .arg("stdout"),
    )?;
    ocr.status
        .success()
        .then(|| String::from_utf8_lossy(&ocr.stdout).trim().to_string())
}

/// Extract and label PDF pages, using OCR for pages with little embedded text.
fn pdf_text(path: &Path) -> String {
    let Some(pdftotext) = find_on_path("pdftotext") else {
        return "fetch: PDF detected but pdftotext is not on PATH; install poppler \
                (brew install poppler)"
            .to_string();
    };
    let Some(output) = pdf_cli(
        web_command(&pdftotext)
            .args(["-enc", "UTF-8", "-l", &PDF_MAX_PAGES.to_string()])
            .arg(path)
            .arg("-"),
    ) else {
        return "fetch: pdftotext could not be run".to_string();
    };
    if !output.status.success() {
        return format!("fetch: pdftotext failed:\n{}", combined_output(&output));
    }
    let mut texts: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .split('\u{c}')
        .map(|page| page.trim().to_string())
        .collect();
    // One form feed after the last page leaves one trailing empty chunk.
    texts.pop_if(|page| page.is_empty());
    let mut pages = Pages::new(&mut texts);
    pages.ocr_thin(path);
    if let Some(total) = page_count(path) {
        pages.total = total;
    }
    pages.render()
}

/// Text and OCR outcomes for the processed pages of a PDF.
struct Pages<'a> {
    /// The page texts in order, empty where nothing was extracted.
    text: &'a mut [String],
    /// The page count pdfinfo reported, or the pages held when it did not.
    total: usize,
    /// Thin pages the OCR ladder recovered.
    ocr: usize,
    /// Thin pages the OCR ladder failed on.
    failed: usize,
    /// Thin pages never attempted: no stack installed, or the cap reached.
    skipped: usize,
}

impl<'a> Pages<'a> {
    /// Wrap pages straight out of pdftotext, totals still unrefined.
    const fn new(text: &'a mut [String]) -> Self {
        Self {
            total: text.len(),
            text,
            ocr: 0,
            failed: 0,
            skipped: 0,
        }
    }

    /// OCR the pages the text layer left thin, in place.
    fn ocr_thin(&mut self, pdf: &Path) {
        let stack = find_on_path("pdftoppm").zip(find_on_path("tesseract"));
        for (index, page) in self.text.iter_mut().enumerate() {
            if page.chars().filter(|c| c.is_alphanumeric()).count() >= PDF_MIN_ALNUM {
                continue;
            }
            if let Some((pdftoppm, tesseract)) = stack.as_ref()
                && self.ocr + self.failed < PDF_OCR_PAGES
            {
                if let Some(text) = ocr_page(pdf, index + 1, pdftoppm, tesseract) {
                    *page = text;
                    self.ocr += 1;
                } else {
                    self.failed += 1;
                }
            } else {
                self.skipped += 1;
            }
        }
    }

    /// The pages the text layer left thin, whatever happened to them after.
    const fn scanned(&self) -> usize {
        self.ocr + self.failed + self.skipped
    }

    /// The page-marked, bounded rendering: a `[pdf: ...]` header carrying the
    /// status, then `--- page N ---` bodies the model can cite.
    fn render(&self) -> String {
        let mut parts = vec![match (self.scanned(), self.ocr + self.failed) {
            (0, _) => "embedded text".to_string(),
            (_, 0) => "no text layer; install tesseract (brew) to OCR it".to_string(),
            _ if self.scanned() == self.text.len() => {
                format!("scanned: {} pages OCR'd", self.ocr)
            }
            _ => {
                format!(
                    "embedded text on {}, {} OCR'd",
                    self.text.len() - self.scanned(),
                    self.ocr
                )
            }
        }];
        if self.failed > 0 {
            parts.push(format!("({} OCR failed)", self.failed));
        }
        // Leftover pages only count against the cap when a stack ran at all;
        // with none installed, the source line already says so.
        if self.skipped > 0 && self.ocr + self.failed > 0 {
            parts.push(format!("({} scanned pages left: OCR cap)", self.skipped));
        }
        let mut body = String::new();
        let mut shown = 0;
        let mut cut = false;
        // The 160 reserves the header line's own budget, which the cap forgets.
        let budget = PDF_MAX_BYTES.saturating_sub(160);
        for (index, page) in self.text.iter().enumerate() {
            let text = if page.is_empty() {
                "(no text extracted)"
            } else {
                page.as_str()
            };
            let marked = format!("\n--- page {} ---\n{text}", index + 1);
            // Keep whole pages while they fit; a first page too big for the
            // whole budget is cut on a character boundary rather than dropped.
            if body.len() + marked.len() > budget {
                if shown == 0 {
                    body.push_str(&bounded(&marked, budget));
                    shown = 1;
                    cut = true;
                }
                break;
            }
            body.push_str(&marked);
            shown += 1;
        }
        let note = if cut || shown < self.text.len() {
            format!("; first {shown} of {} pages shown (byte cap)", self.total)
        } else if shown < self.total {
            format!("; first {shown} of {} pages shown (page cap)", self.total)
        } else {
            String::new()
        };
        format!("[pdf: {} pages, {}{note}]\n{body}", self.total, parts.join(" "))
    }
}

/// Return the fetched content or a readable transport or policy error.
pub(super) fn run_fetch(fetch: &Fetch) -> ToolOutput {
    match fetch_url(fetch) {
        Ok(text) => ToolOutput::new(text, Some(0)),
        Err(text) => ToolOutput::new(text, None),
    }
}

/// Admit the URL and prefer a plain-text GitHub view when available.
fn fetch_url(fetch: &Fetch) -> Result<String, String> {
    let url = Url::parse(fetch.url.trim())
        .with_context(|| format!("fetch: cannot parse url {:?}", fetch.url))
        .and_then(|url| {
            check_destination(&url)?;
            Ok(url)
        })
        .map_err(|refusal| refusal.to_string())?;
    let client = FETCH_CLIENT.as_ref().map_err(String::clone)?;
    if !fetch.raw
        && let Some(view) = github_text_view(&url)
        && check_destination(&view).is_ok()
        && let Ok(body) = DownloadedBody::try_download(client, &view)
    {
        return Ok(body.read(true));
    }
    DownloadedBody::try_download(client, &url).map(|body| body.read(fetch.raw))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test assertions")]

    use super::*;
    use crate::backends::openai_responses::WireTool;
    use crate::sandbox::skip_unless_live;
    use crate::tools::tests::{TestSetup, call, execute_recorded};
    use macro_rules_attribute::apply;

    /// The [`skip_unless_live!`] guard, for the one live test whose need is the
    /// network the sandbox denies rather than `sandbox-exec` itself.
    macro_rules! skip_unless_networked {
        (
            $(#[$meta:meta])*
            $vis:vis fn $name:ident () { $($body:tt)* }
        ) => {
            $(#[$meta])*
            $vis fn $name() {
                if let Err(why) = $crate::sandbox::live::probe() {
                    use std::io::Write as _;
                    let current = std::thread::current();
                    let name = current.name().unwrap_or("<unnamed>");
                    let mut stderr = std::io::stderr().lock();
                    let _ = writeln!(
                        stderr,
                        "note: skipping live test {name} (needs network the sandbox denies): {why}"
                    );
                    return;
                }
                $($body)*
            }
        };
    }

    fn recorded(name: &str, arguments: &str) -> String {
        let rig = TestSetup::new(std::env::temp_dir());
        let (text, display, exit) = execute_recorded(&call(name, arguments.into()), &rig.tools());
        assert_eq!(exit, Some(0), "{text}");
        assert_eq!(display, bounded(&text, super::super::CONTENT_CAP));
        text
    }

    #[test]
    fn fetch_definition_requires_url() {
        let tool = serde_json::to_value(WireTool::Function(fetch())).unwrap();

        assert_eq!(tool["type"], "function");
        assert_eq!(tool["name"], "fetch");
        assert_eq!(tool["parameters"]["required"][0], "url");
    }

    #[test]
    fn parse_fetch_reads_the_url_and_defaults_to_the_reader() {
        let fetch = parse_fetch(r#"{"url":"https://example.com"}"#).unwrap();

        assert_eq!(fetch.url, "https://example.com");
        assert!(!fetch.raw);

        let raw = parse_fetch(r#"{"url":"https://api.example.com/v1","raw":true}"#).unwrap();
        assert!(raw.raw);
    }

    #[test]
    fn parse_fetch_rejects_a_missing_url() {
        let error = parse_fetch(r#"{"raw":true}"#).unwrap_err().to_string();

        assert!(
            error.contains("The required parameter `url` is missing"),
            "{error}"
        );
    }

    #[test]
    fn http_client_builds() {
        assert!(FETCH_CLIENT.is_ok(), "{:?}", FETCH_CLIENT.as_ref().err());
    }

    /// Serve `response` once on an ephemeral loopback port and get its address.
    fn serve_once(response: String) -> std::net::SocketAddr {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut request = [0; 4_096];
                let _ = stream.read(&mut request);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        address
    }

    /// Live: needs the loopback socket a nested sandbox denies.
    #[apply(skip_unless_live!)]
    #[test]
    fn download_reads_bodies_statuses_and_refuses_private_redirects() {
        let client = FETCH_CLIENT.clone().unwrap();

        let address = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".to_string());
        let body = DownloadedBody::try_download(
            &client,
            &Url::parse(&format!("http://{address}/x")).unwrap(),
        )
        .unwrap();
        assert_eq!(body.bytes, b"hello");

        let address = serve_once("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_string());
        let error = DownloadedBody::try_download(
            &client,
            &Url::parse(&format!("http://{address}/gone")).unwrap(),
        )
        .unwrap_err();
        assert!(error.contains("404"), "{error}");

        // The policy refusal happens on the hop, before any connection is
        // made to the private address, and its text survives reqwest's
        // error wrapper.
        let address = serve_once(
            "HTTP/1.1 302 Found\r\nLocation: http://10.0.0.5/x\r\nContent-Length: 0\r\n\r\n"
                .to_string(),
        );
        let error = DownloadedBody::try_download(
            &client,
            &Url::parse(&format!("http://{address}/hop")).unwrap(),
        )
        .unwrap_err();
        assert!(error.contains("refusing redirect"), "{error}");
        assert!(error.contains("10.0.0.5"), "{error}");
    }

    #[test]
    fn github_text_views_rewrite_only_supported_github_urls() {
        for (input, output) in [
            (
                "https://github.com/o/r/blob/main/a%20b/c.toml?plain=1",
                "https://raw.githubusercontent.com/o/r/main/a%20b/c.toml",
            ),
            (
                "https://github.com/o/r/pull/67",
                "https://api.github.com/repos/o/r/pulls/67",
            ),
            (
                "https://github.com/o/r/issues/68#issuecomment-1",
                "https://api.github.com/repos/o/r/issues/68",
            ),
        ] {
            let view = github_text_view(&Url::parse(input).unwrap()).unwrap();
            assert_eq!(view.as_str(), output);
            check_destination(&view).unwrap();
        }
        for input in [
            "https://github.com/o/r",
            "https://github.com/o/r/tree/main/src",
            "https://github.com/o/r/pull/67/files",
            "https://github.com/o/r/pull/67.diff",
            "https://github.com/o/r/pulls",
            "https://github.com/o/r/pull/not-a-number",
            "https://github.com/o/r/blob/trunk",
            "https://raw.githubusercontent.com/o/r/main/f",
            "https://api.github.com/repos/o/r",
            "https://gitlab.com/o/r/blob/main/f",
            "https://github.com/o/r/wiki",
            "http://github.com/o/r/blob/main/f",
            "https://github.com.evil.example/o/r/blob/main/f",
            "https://github.com./o/r/blob/main/f",
        ] {
            assert!(github_text_view(&Url::parse(input).unwrap()).is_none(), "{input}");
        }
    }

    #[test]
    fn is_pdf_sniffs_the_magic_bytes() {
        assert!(is_pdf(b"%PDF-1.7\nrest is opaque\n"));
        assert!(!is_pdf(b"<html>not a pdf</html>"));
        // A damaged-but-readable file may pad junk before the header, as long
        // as the header still starts inside poppler's 1024-byte search window.
        assert!(is_pdf(b"junk-before-header\n%PDF-1.4\n"));
        let mut junky = vec![b'x'; PDF_HEADER_WINDOW - 5];
        junky.extend_from_slice(b"%PDF-");
        assert!(is_pdf(&junky));
        junky.insert(0, b'x');
        assert!(!is_pdf(&junky));
        assert!(!is_pdf(b""));
    }

    #[test]
    fn render_pdf_marks_pages_and_reports_status() {
        let mut text = vec!["Dell PowerConnect 5548".to_string(), "Page two".to_string()];
        let extracted = Pages {
            total: 2,
            text: &mut text,
            ocr: 0,
            failed: 0,
            skipped: 0,
        };
        let rendered = extracted.render();

        assert_eq!(rendered.lines().next().unwrap(), "[pdf: 2 pages, embedded text]");
        assert!(rendered.contains("\n--- page 1 ---\nDell PowerConnect 5548"));
        assert!(rendered.contains("\n--- page 2 ---\nPage two"));

        // All pages thin, none OCR'd: the honest install hint, not silence.
        let mut empty = vec![String::new(), String::new()];
        let thin = Pages {
            total: 2,
            text: &mut empty,
            ocr: 0,
            failed: 0,
            skipped: 2,
        };
        let rendered = thin.render();
        assert!(rendered.contains("no text layer; install tesseract"));
        assert!(rendered.contains("--- page 1 ---\n(no text extracted)"));

        // Scanned and OCR'd, one page left over the cap.
        let mut scanned = vec!["scanned".to_string(); 4];
        let scanned = Pages {
            total: 4,
            text: &mut scanned,
            ocr: 3,
            failed: 0,
            skipped: 1,
        };
        let rendered = scanned.render();
        assert!(rendered.contains("scanned: 3 pages OCR'd (1 scanned pages left: OCR cap)"));

        // Truncation is page-aligned and said so in the header.
        let mut big = vec!["x".repeat(6_000); 30];
        let big = Pages {
            total: 30,
            text: &mut big,
            ocr: 0,
            failed: 0,
            skipped: 0,
        };
        let rendered = big.render();
        assert!(rendered.contains("; first 19 of 30 pages shown (byte cap)"));
        assert!(!rendered.contains("--- page 20 ---"));
    }

    /// One of the real PDFs dropped in the workspace root, when present.
    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(name)
    }

    #[test]
    fn pdf_text_extracts_the_dell_guide_text_layer() {
        let pdf = fixture(
            "all-products_esuprt_ser_stor_net_esuprt_powerconnect_powerconnect-5548_setup%20guide2_en-us.pdf",
        );
        if !pdf.is_file() || find_on_path("pdftotext").is_none() {
            return;
        }

        let text = pdf_text(&pdf);

        assert!(text.starts_with("[pdf: 14 pages, embedded text]"), "{text}");
        assert!(text.contains("--- page 1 ---"), "{text}");
        assert!(text.contains("PowerConnect"), "{text}");
        assert!(text.contains("CAUTION"), "{text}");
    }

    /// Whether tesseract can actually load its language data, so the OCR test
    /// runs only where OCR can.
    fn ocr_ready() -> bool {
        let Some(tesseract) = find_on_path("tesseract") else {
            return false;
        };
        let mut probe = web_command(&tesseract);
        probe.arg("--list-langs");
        run_watched(&mut probe, Some(Duration::from_secs(10)), &CancelToken::new())
            .is_ok_and(|run| run.output.status.success())
    }

    /// Live: OCRs eight scanned pages, so it needs tesseract with its language
    /// data and the patience for ~20 seconds.
    #[test]
    fn pdf_text_ocrs_the_scanned_mailing() {
        let pdf = fixture("PublicWaterMassMailing.pdf");
        if !pdf.is_file() || !ocr_ready() {
            return;
        }

        let text = pdf_text(&pdf);

        assert!(
            text.starts_with("[pdf: 8 pages, scanned: 8 pages OCR'd]"),
            "{}",
            text.chars().take(400).collect::<String>()
        );
        assert!(
            text.contains("Missouri"),
            "{}",
            text.chars().take(400).collect::<String>()
        );
        assert!(text.contains("--- page 8 ---"));
    }

    #[test]
    fn html_extraction_checks_size_depth_and_table_spans() {
        let url = Url::parse("https://example.com").unwrap();
        let big = vec![b'<'; EXTRACT_CAP + 1];
        let mut deep = format!("<body>{}</body>", "<div>".repeat(NESTING_CAP + 1)).into_bytes();
        deep.push(0xff);
        for (html, reason) in [
            (big.as_slice(), format!("body over {EXTRACT_CAP} bytes")),
            (
                deep.as_slice(),
                format!("page nesting exceeds {NESTING_CAP} tags"),
            ),
            (
                b"<table><tr><td COLSPAN=&#49;001>Wide</td></tr></table>",
                format!("table colspan/rowspan exceeds {TABLE_SPAN_CAP}"),
            ),
        ] {
            assert_eq!(extract_markdown(html, &url), raw_hint(&reason));
        }
        assert!(!extract_markdown(b"<body>caf\xe9</body>", &url).contains("page nesting"));
    }

    #[test]
    fn blank_markdown_falls_back_to_text() {
        for (markdown, plain, expected) in [
            (Some("# Title"), "plain", "# Title"),
            (Some(""), "plain", "plain"),
            (Some("  \n"), "plain", "plain"),
            (None, "plain", "plain"),
            (None, "", ""),
        ] {
            assert_eq!(
                extraction_text(markdown.map(str::to_owned), plain.to_owned()),
                expected
            );
        }
    }

    #[apply(skip_unless_networked!)]
    #[test]
    fn run_search_returns_rendered_results() {
        if search().is_none() {
            return;
        }
        let output = recorded(
            "search",
            r#"{"query":"rust programming language","max_results":3}"#,
        );
        assert!(
            output.contains("results for \"rust programming language\""),
            "{output}"
        );
        assert!(output.contains("1. "), "{output}");
    }

    #[apply(skip_unless_networked!)]
    #[test]
    fn run_fetch_returns_raw_and_extracted_pages() {
        let raw = recorded("fetch", r#"{"url":"https://example.com","raw":true}"#);
        assert!(raw.contains("Example Domain"), "{raw}");
        let extracted = recorded("fetch", r#"{"url":"https://example.com"}"#);
        assert!(
            !extracted.contains("<html") && !extracted.contains("<body"),
            "{extracted}"
        );
        assert!(
            extracted.contains("domain") && extracted.len() > 50,
            "{extracted}"
        );
    }

    #[apply(skip_unless_networked!)]
    #[test]
    fn run_fetch_extracts_a_pdf_url_natively() {
        if find_on_path("pdftotext").is_none() {
            return;
        }
        let output = recorded(
            "fetch",
            r#"{"url":"https://dl.dell.com/manuals/all-products/esuprt_ser_stor_net/esuprt_powerconnect/powerconnect-5548_setup%20guide2_en-us.pdf"}"#,
        );
        assert!(output.starts_with("[pdf: 14 pages, embedded text]"), "{output}");
        assert!(
            output.contains("--- page 2 ---") && output.contains("CAUTION"),
            "{output}"
        );
    }
}
