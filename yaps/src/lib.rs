//! Yet Another Process Sandbox for running cli tools through macOS Seatbelt.
//!
//! # Sandbox policies
//!
//! A [`Policy`] describes the files and system resources a command and its children
//! can use. `yaps` applies the policy to each command via `/usr/bin/sandbox-exec`.
//! The calling process keeps its permissions.
//!
//! # Run a program
//!
//! Use [`workspace`](Policy::workspace) to run a program in a project directory, with
//! write access to the project and the shared temporary directories.
//! Files and directories named `.git` stay read-only by default.
//!
//! Call [`command`](Policy::command) with the program name and pass each
//! argument separately. For example, list the files in the current directory.
//!
//! ```no_run
//! use yaps::Policy;
//! # fn main() -> anyhow::Result<()> {
//! let policy = Policy::workspace(".")?;
//! let output = policy.command("ls").arg("-A").output()?;
//! assert!(output.status.success());
//! # Ok(())
//! # }
//! ```
//!
//! Both [`command`](Policy::command) and [`bash`](Policy::bash) return a [`Command`].
//! Check the exit status to find out whether the program ran successfully.
//!
//! ## Rust tools
//!
//! To sandbox a Rust function, call it from a helper binary or a subcommand
//! of your own program. Launch the trusted executable with [`command`](Policy::command)
//! and pass the tool's input through arguments or standard input. The function
//! runs in the child process without a shell. Use
//! [`add_read_only_file`](Policy::add_read_only_file) if the policy does not
//! already allow reading the executable.
//!
//! ## Bash scripts
//!
//! Use [`bash`](Policy::bash) for a pipeline or redirection. Pass the names with
//! [`args`](std::process::Command::args) and quote `"$@"` to keep each name intact.
//! [`read_only`](Policy::read_only) protects the project while leaving scratch space
//! available.
//!
//! ```no_run
//! use yaps::Policy;
//! # fn main() -> anyhow::Result<()> {
//! let policy = Policy::workspace(".")?.read_only();
//! let output = policy
//!     .bash(r#"printf '%s\n' "$@" | sort"#)
//!     .args(["red fox", "blue jay"])
//!     .output()?;
//!
//! assert!(output.status.success());
//! // Names are now in sorted order.
//! assert_eq!(output.stdout, b"blue jay\nred fox\n");
//! # Ok(())
//! # }
//! ```
//!
//! # Custom policies
//!
//! Use [`new`](Policy::new) to grant writes to one directory, adding other directories
//! explicitly. For example, give a tool a temporary output directory and read-only
//! access to the source tree. This example uses [`tempfile`] to clean up the output
//! directory when it goes out of scope:
//!
//! ```
//! use yaps::Policy;
//! # fn main() -> anyhow::Result<()> {
//! let build = tempfile::tempdir()?;
//! let policy = Policy::new(build.path())?
//!     .add_read_only_root("src")?
//!     .exclude("archive")?;
//! # Ok(())
//! # }
//! ```
//!
//! The tool can write to the output directory except under `archive`. Call
//! [`add_scratch_root`](Policy::add_scratch_root) if it also needs a
//! temporary directory that stays writable after [`read_only`](Policy::read_only).
//!
//! To share one file without sharing its directory, start with [`Policy::no_access`]
//! and call [`add_read_only_file`](Policy::add_read_only_file). See [`Policy`] for
//! the system files, tools, and device permissions that accompany these grants.
//!
//! # Platform requirements
//!
//! `yaps` requires macOS and `/usr/bin/sandbox-exec`. macOS typically refuses nested
//! sandboxes, so ensure the the calling process is not already sandboxed.
//! Apple has [deprecated the interface for custom sandbox profiles], but the interface
//! is still widely used so it's likely fine.
//!
//! [`tempfile`]: https://docs.rs/tempfile/latest/tempfile/fn.tempdir.html
//! [deprecated the interface for custom sandbox profiles]: https://developer.apple.com/forums/thread/777509

#![cfg(target_os = "macos")]
#![warn(missing_docs)]

use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result};

/// Hardcoded path to the sandbox executable
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// The only variables the child environment is seeded with after clearing.
const SANDBOXED_PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin";

/// The `PATH` seeded into the sandboxed child.
///
/// Homebrew leads the system baseline when installed. The rustup shims in
/// `~/.cargo/bin` are at the end, also only when present.
fn sandboxed_path() -> OsString {
    let mut path = OsString::new();
    if Path::new("/opt/homebrew/bin").is_dir() {
        path.push("/opt/homebrew/bin:");
    }
    path.push(SANDBOXED_PATH);
    if let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) {
        append_if_dir(&mut path, &Path::new(&home).join(".cargo/bin"));
    }
    path
}

/// Append `:/dir` to a seeded `PATH` when `dir` exists.
fn append_if_dir(path: &mut OsString, dir: &Path) {
    if dir.is_dir() {
        path.push(":");
        path.push(dir);
    }
}

// Vendored from openai/codex `codex-rs/sandboxing/src` at commit
// be6e8eac029b183056b7e4402879f15d2c85f61b (v0.147.0), Apache-2.0
const BASE_POLICY: &str = include_str!("sbpl/seatbelt_base_policy.sbpl");
const PLATFORM_DEFAULTS: &str = include_str!("sbpl/restricted_read_only_platform_defaults.sbpl");

// tart's own additions, merged into every profile
const EXTRAS: &str = include_str!("sbpl/extras.sbpl");

// The GPU grants, rendered only under Policy::allow_gpu: what Metal compute
// on Apple Silicon needs beyond the baseline.
const GPU: &str = include_str!("sbpl/gpu.sbpl");

// The secret denies, appended last to ensure they are not overwritten.
const SECRETS: &str = include_str!("sbpl/secrets.sbpl");

/// Set the permissions for a command and its child processes.
///
/// Start with [`workspace`](Self::workspace) for a project, [`new`](Self::new)
/// for one writable directory, or [`no_access`](Self::no_access) to build a
/// policy one grant at a time. Chain method calls to configure the policy.
///
/// # Directory access
///
/// Each root is an existing directory. `yaps` resolves symbolic links when
/// you add the root. [`read_only`](Self::read_only) changes the permissions
/// of the roots you have already added.
///
/// | Root | Initial access | After `read_only` |
/// | --- | --- | --- |
/// | [Writable](Self::add_writable_root) | Read and write | Read |
/// | [Read-only](Self::add_read_only_root) | Read | Read |
/// | [Scratch](Self::add_scratch_root) | Read and write | Read and write |
///
/// A read-only directory stays protected even inside a scratch directory.
/// Use [`exclude`](Self::exclude) to protect a path inside a writable root.
/// Use [`add_read_only_file`](Self::add_read_only_file) to grant access to
/// one existing file without granting access to its siblings.
///
/// These rules apply to the sandboxed process. Files the caller opens and
/// passes to the child can give it additional access.
///
/// # System access
///
/// Granting a file or directory also enables access to system programs, libraries,
/// and selected developer tools. A path grant alone does not grant
/// permission to map executable code.
///
/// * Under `/opt/homebrew`, the profile allows binaries and libraries in
///   `bin`, `opt`, `Cellar`, `lib`, and `Frameworks`. It leaves out the
///   Homebrew runtime, so `brew` itself cannot run by default.
/// * For home directories directly under `/Users`, the profile allows
///   access to the user's Cargo, rustup, and uv installations, the uv
///   cache, and `~/.config/git/ignore`.
///
/// The profile denies access to selected credential paths such as `.ssh` and
/// `.env` even under granted roots. These checks use file names. Keep other
/// sensitive data outside the directories you grant.
///
/// The policy blocks network access except for the local syslog socket.
/// It denies access to `/dev/tty`, numbered `/dev/ttys*` terminals, and
/// `/dev/ptmx`. Call [`allow_gpu`](Self::allow_gpu) to enable Metal compute.
///
/// # Example
///
/// Keep one policy for editing and derive another for inspecting the same project:
///
/// ```
/// use yaps::Policy;
/// # fn main() -> anyhow::Result<()> {
/// let edit = Policy::workspace(".")?.exclude("fixtures")?;
/// let inspect = edit.clone().read_only();
///
/// assert_eq!(edit.writable_roots().len(), 1);
/// assert!(inspect.writable_roots().is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Paths that are *writable* in the sandboxed environment.
    writable: Vec<PathBuf>,
    read_only: Vec<PathBuf>,
    read_only_files: Vec<PathBuf>,
    /// Subpaths (e.g. `.git`) that are kept read-only inside every writable root.
    excluded: Vec<PathBuf>,
    cwd: Option<PathBuf>,
    scratch: Vec<PathBuf>,
    /// Whether the GPU grants from `sbpl/gpu.sbpl` (Metal compute) render.
    ///
    /// Kernel-reachable surface, so opt-in via [`Policy::allow_gpu`].
    gpu: bool,
}

/// The rendered profile plus its `-D` parameter bindings.
#[derive(Debug)]
struct CompiledPolicy {
    text: String,
    params: Vec<OsString>,
}

impl CompiledPolicy {
    fn bind(&mut self, name: &str, path: &Path) {
        let mut arg = OsString::from(format!("-D{name}="));
        arg.push(path);
        self.params.push(arg);
    }

    fn rule(&mut self, action: &str, filter: &str, name: &str) {
        let _ = writeln!(self.text, r#"({action} ({filter} (param "{name}")))"#);
    }
}

impl Policy {
    /// Create a policy for working in a project.
    ///
    /// Commands start in `root` and can read and write files there.
    /// The policy calls [`exclude_git`](Self::exclude_git) and shares
    /// the caller's [temporary directory](std::env::temp_dir) (`$TMPDIR`),
    /// `/tmp`, and `/var/tmp` with other processes. Call [`new`](Self::new)
    /// to choose your own scratch directories.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::workspace(".")?;
    /// let mut git = policy.command("git");
    /// git.args(["status", "--short"]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `root` or any scratch directory fails the checks
    /// in [`new`](Self::new), or if `TMPDIR` is relative.
    #[inline]
    pub fn workspace<P: AsRef<Path>>(root: P) -> Result<Self> {
        let mut policy = Self::new(root)?.exclude_git();
        policy.cwd = policy.writable.first().cloned();
        let temp = std::env::temp_dir();
        anyhow::ensure!(temp.is_absolute(), "TMPDIR must be an absolute path");
        policy
            .add_scratch_root(temp)?
            .add_scratch_root("/tmp")?
            .add_scratch_root("/var/tmp")
    }

    /// Create a policy with one writable directory.
    ///
    /// Commands inherit the caller's working directory. Use
    /// [`current_dir`](std::process::Command::current_dir) to change it.
    /// Add [scratch space](Self::add_scratch_root) and
    /// [Git protection](Self::exclude_git) explicitly as needed.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::new(".")?;
    /// assert!(policy.scratch_roots().next().is_none());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `root` cannot be resolved to an existing directory,
    /// is the filesystem root, or is the user's home directory or one of its
    /// ancestors. Writable grants also require the user's
    /// [home directory](std::env::home_dir) to be an absolute path that
    /// resolves to an existing directory.
    #[inline]
    pub fn new<P: AsRef<Path>>(root: P) -> Result<Self> {
        Self::no_access().add_writable_root(root)
    }

    /// Grant read and write access to a scratch directory.
    ///
    /// Scratch space stays writable after [`read_only`](Self::read_only).
    /// Read-only files, read-only roots, and [exclusions](Self::exclude)
    /// take precedence inside scratch space. The first directory returned by
    /// [`scratch_roots`](Self::scratch_roots) supplies `TMPDIR` and the
    /// cache paths for Clang and Matplotlib.
    ///
    /// The caller manages the directory's lifetime. Keep it alive until the
    /// command finishes.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let scratch = tempfile::tempdir()?;
    /// let policy = Policy::new(".")?
    ///     .add_scratch_root(scratch.path())?
    ///     .read_only();
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `root` fails the checks in [`new`](Self::new).
    #[inline]
    pub fn add_scratch_root<P: AsRef<Path>>(mut self, root: P) -> Result<Self> {
        push_unique(&mut self.scratch, writable_root(root.as_ref())?);
        Ok(self)
    }

    /// Grant read and write access to another directory.
    ///
    /// [`read_only`](Self::read_only) protects this directory along with the
    /// other writable roots.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let output = tempfile::tempdir()?;
    /// let policy = Policy::new(".")?.add_writable_root(output.path())?;
    /// assert_eq!(policy.writable_roots().len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `root` fails the checks in [`new`](Self::new)
    /// or overlaps a read-only root. Overlap includes either directory
    /// containing the other.
    #[inline]
    pub fn add_writable_root<P: AsRef<Path>>(mut self, root: P) -> Result<Self> {
        let root = writable_root(root.as_ref())?;
        check_overlap(&root, &self.read_only)?;
        push_unique(&mut self.writable, root);
        Ok(self)
    }

    /// Grant read access to a directory and deny writes to it.
    ///
    /// You can protect a directory inside a [scratch root](Self::add_scratch_root).
    /// To protect part of a writable project, use [`exclude`](Self::exclude).
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let build = tempfile::tempdir()?;
    /// let policy = Policy::new(build.path())?.add_read_only_root("src")?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `root` cannot be resolved to an existing directory
    /// or overlaps a [writable root](Self::add_writable_root).
    #[inline]
    pub fn add_read_only_root<P: AsRef<Path>>(mut self, root: P) -> Result<Self> {
        let root = canonicalize_dir(root.as_ref(), "sandbox root")?;
        check_overlap(&root, &self.writable)?;
        push_unique(&mut self.read_only, root);
        Ok(self)
    }

    /// Grant read access to one file and deny writes to it.
    ///
    /// `yaps` resolves symbolic links when you add the file. The grant applies
    /// to the resolved path, even inside a writable or scratch directory.
    /// Other files in the directory keep their existing permissions.
    /// The [credential restrictions](Self#system-access) still apply.
    ///
    /// # Example
    ///
    /// Let a command read the package manifest without sharing the source tree.
    ///
    /// ```no_run
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::no_access().add_read_only_file("Cargo.toml")?;
    /// let output = policy.command("/bin/cat").arg("Cargo.toml").output()?;
    /// assert!(output.status.success());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be resolved to an existing regular file.
    #[inline]
    pub fn add_read_only_file<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        let path = path.as_ref();
        let file = path
            .canonicalize()
            .with_context(|| format!("failed to canonicalize sandbox file: {}", path.display()))?;
        anyhow::ensure!(file.is_file(), "expected a regular file: {}", file.display());
        push_unique(&mut self.read_only_files, file);
        Ok(self)
    }

    /// Deny writes to a relative path under every root.
    ///
    /// For example, excluding `src/generated` protects that directory and
    /// its contents under each root, including roots you add later. The
    /// path may be a file or directory and need not exist yet. When building
    /// a command, `yaps` protects both the given path and the target of any
    /// symbolic links it can resolve.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::new(".")?.exclude("src/generated")?;
    /// assert!(policy.exclude("../settings").is_err());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is empty, absolute, contains a `..`
    /// component, or refers to the root itself (for example, `.`).
    #[inline]
    pub fn exclude<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        use std::path::Component;
        let path = path.as_ref();
        anyhow::ensure!(!path.as_os_str().is_empty(), "exclusion path is empty");
        anyhow::ensure!(path.is_relative(), "exclusion {} is absolute", path.display());
        let mut relative = PathBuf::new();
        path.components().try_for_each(|component| {
            match component {
                Component::Normal(name) => relative.push(name),
                Component::CurDir => {}
                _ => anyhow::bail!("exclusion {} contains a parent component", path.display()),
            }
            Ok(())
        })?;
        anyhow::ensure!(
            !relative.as_os_str().is_empty(),
            "exclusion {} resolves to a writable root itself",
            path.display()
        );
        push_unique(&mut self.excluded, relative);
        Ok(self)
    }

    /// Make all current writable roots read-only.
    ///
    /// [Scratch directories](Self::add_scratch_root) remain writable outside
    /// the protected paths. You can still grant write access to a disjoint
    /// directory with [`add_writable_root`](Self::add_writable_root).
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::workspace(".")?.read_only();
    /// assert!(policy.writable_roots().is_empty());
    /// assert!(policy.scratch_roots().next().is_some());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn read_only(mut self) -> Self {
        self.read_only.append(&mut self.writable);
        self
    }

    /// Create a policy with no grants.
    ///
    /// The empty policy denies even program execution. Grant access to a file
    /// or directory to enable the [system access](Self#system-access) needed
    /// to run a command.
    ///
    /// # Example
    ///
    /// Grant read access to the current directory without adding any writable
    /// or scratch roots.
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::no_access().add_read_only_root(".")?;
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub const fn no_access() -> Self {
        Self {
            writable: Vec::new(),
            read_only: Vec::new(),
            read_only_files: Vec::new(),
            excluded: Vec::new(),
            cwd: None,
            scratch: Vec::new(),
            gpu: false,
        }
    }

    /// Protect Git metadata from writes.
    ///
    /// This protects `.git` files and directories at every depth, including
    /// nested repositories, with case-insensitive matching.
    /// [`workspace`](Self::workspace) already enables this protection.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::new(".")?.exclude_git();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn exclude_git(mut self) -> Self {
        push_unique(&mut self.excluded, PathBuf::from(".git"));
        self
    }

    /// Enable GPU access for Metal compute on Apple silicon.
    ///
    /// This grants access to the GPU driver, the Metal compiler service, and
    /// the compiler's cache directories. The cache grants allow writes even
    /// when the project is [read-only](Self::read_only).
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::workspace(".")?.allow_gpu();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub const fn allow_gpu(mut self) -> Self {
        self.gpu = true;
        self
    }

    /// Toggle [GPU access](Self::allow_gpu) and return the new setting.
    ///
    /// Returns `true` when enabled. The change applies to commands you build
    /// after this call.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let mut policy = Policy::new(".")?;
    /// assert!(policy.toggle_gpu());
    /// assert!(!policy.toggle_gpu());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn toggle_gpu(&mut self) -> bool {
        self.gpu = !self.gpu;
        self.gpu
    }

    /// Return the Seatbelt profile in Sandbox Profile Language (SBPL).
    ///
    /// This is the text passed to `sandbox-exec -p`. The profile refers to
    /// granted paths by parameter name. [`command`](Self::command) passes
    /// their values separately as `-DNAME=value` arguments.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::new(".")?;
    /// let profile = policy.render();
    /// assert!(profile.contains(r#"(param "WRITABLE_ROOT_0")"#));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn render(&self) -> String {
        self.compile().text
    }

    /// Build a command that runs a Bash script.
    ///
    /// The command runs `/bin/bash` with `--noprofile` and `--norc`.
    /// Bash interprets `script` as code. Pass variable data separately with
    /// [`arg`](Command::arg) or [`args`](Command::args). The first argument
    /// becomes `$1`, the second becomes `$2`, and `"$@"` expands to all of them.
    ///
    /// # Example
    ///
    /// Keep the redirection inside the script so Seatbelt checks the file
    /// when Bash opens it.
    ///
    /// ```no_run
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let dir = tempfile::tempdir()?;
    /// let policy = Policy::workspace(dir.path())?;
    /// let output = policy
    ///     .bash(r#"printf '%s\n' "$1" > "$2""#)
    ///     .args(["Ready for review", "release notes.txt"])
    ///     .output()?;
    ///
    /// assert!(output.status.success());
    /// let text = std::fs::read_to_string(dir.path().join("release notes.txt"))?;
    /// assert_eq!(text, "Ready for review\n");
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn bash<S: AsRef<OsStr>>(&self, script: S) -> Command {
        let mut cmd = self.command("/bin/bash");
        cmd.args(["--noprofile", "--norc", "-c", "--"])
            .arg(script)
            .arg("/bin/bash");
        cmd
    }

    /// Build a sandboxed command for a program.
    ///
    /// Pass arguments literally with [`arg`](Command::arg) or
    /// [`args`](Command::args). Use [`bash`](Self::bash) for shell syntax.
    ///
    /// The returned [`Command`] launches `/usr/bin/sandbox-exec`. Call
    /// [`output`](Command::output), [`status`](Command::status), or
    /// [`spawn`](Command::spawn) to run it. Check the exit status even when
    /// these calls succeed. The launcher can start and then fail to apply the
    /// policy or execute the program.
    ///
    /// # Environment
    ///
    /// Standard input defaults to [`Stdio::null`]. The command starts with a
    /// fresh environment. `PATH` includes the system directories, with
    /// `/opt/homebrew/bin` first and `$HOME/.cargo/bin` last when present.
    /// The command keeps a nonempty `HOME` and disables Git's global and
    /// system configuration. The first [scratch root](Self::scratch_roots)
    /// supplies `TMPDIR`, `MPLCONFIGDIR`, and `CLANG_MODULE_CACHE_PATH`.
    ///
    /// Only trusted code should change the environment, working directory,
    /// or inherited file descriptors. The caller manages timeouts and
    /// cancellation. Detached processes can outlive the command.
    ///
    /// # Example
    ///
    /// Pass a wildcard as a literal argument to `printf`.
    ///
    /// ```no_run
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::new(".")?;
    /// let output = policy.command("printf").args(["%s", "*.rs"]).output()?;
    ///
    /// assert!(output.status.success());
    /// assert_eq!(output.stdout, b"*.rs");
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn command<S: AsRef<OsStr>>(&self, program: S) -> Command {
        let compiled = self.compile();
        let mut cmd = Command::new(SANDBOX_EXEC);
        cmd.arg("-p")
            .arg(compiled.text)
            .args(compiled.params)
            .arg("--")
            .arg(program);

        if let Some(cwd) = &self.cwd {
            cmd.current_dir(cwd);
        }
        cmd.env_clear().env("PATH", sandboxed_path()).stdin(Stdio::null());
        cmd.env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1");
        if let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) {
            cmd.env("HOME", home);
        }
        if let Some(temp) = self.scratch_roots().next() {
            cmd.env("TMPDIR", temp);
            // matplotlib needs a writable config dir; home is unreadable.
            cmd.env("MPLCONFIGDIR", temp.join("matplotlib"));
            cmd.env("CLANG_MODULE_CACHE_PATH", temp.join("clang"));
        }
        cmd
    }

    /// Return the writable project directories in the order you added them.
    ///
    /// Each canonical path appears once. See [`scratch_roots`](Self::scratch_roots)
    /// for scratch directories. [Exclusions](Self::exclude) can protect paths
    /// within a writable root.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let policy = Policy::workspace(".")?;
    /// assert_eq!(policy.writable_roots(), &[std::fs::canonicalize(".")?]);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub fn writable_roots(&self) -> &[PathBuf] {
        &self.writable
    }

    /// Iterate over the scratch directories in the order you added them.
    ///
    /// Each canonical path appears once. The iterator omits directories
    /// at or below a read-only root. The first remaining directory supplies
    /// `TMPDIR`. [Exclusions](Self::exclude) can still deny writes there,
    /// so membership alone does not guarantee write access.
    ///
    /// # Example
    ///
    /// ```
    /// use yaps::Policy;
    /// # fn main() -> anyhow::Result<()> {
    /// let temp = std::env::temp_dir();
    /// let policy = Policy::new(".")?.add_scratch_root(&temp)?;
    /// let expected = temp.canonicalize()?;
    /// assert_eq!(policy.scratch_roots().next(), Some(expected.as_path()));
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn scratch_roots(&self) -> impl Iterator<Item = &Path> {
        self.scratch
            .iter()
            .map(PathBuf::as_path)
            .filter(|dir| !self.read_only.iter().any(|root| dir.starts_with(root)))
    }

    fn compile(&self) -> CompiledPolicy {
        if self.writable.is_empty()
            && self.read_only.is_empty()
            && self.read_only_files.is_empty()
            && self.scratch.is_empty()
        {
            return CompiledPolicy {
                text: format!("(version 1)\n(deny default)\n{SECRETS}"),
                params: Vec::new(),
            };
        }

        let mut profile = CompiledPolicy {
            text: [
                BASE_POLICY,
                PLATFORM_DEFAULTS,
                EXTRAS,
                if self.gpu { GPU } else { "" },
                "",
            ]
            .join("\n"),
            params: Vec::new(),
        };
        if let Some(home) = std::env::home_dir()
            && let Ok(home) = home.canonicalize()
            && home.parent() == Some(Path::new("/Users"))
        {
            profile.bind("HOME", &home);
            profile.text.push_str(include_str!("sbpl/home.sbpl"));
        }
        let mut protected = Vec::new();
        let writable = self.writable.iter().map(PathBuf::as_path);
        let scratch = self
            .scratch_roots()
            .filter(|root| !self.writable.iter().any(|p| p == root));
        let grants = writable
            .chain(scratch)
            .enumerate()
            .map(|(i, root)| (root, format!("WRITABLE_ROOT_{i}"), "allow file-write*"));
        let reads =
            self.read_only.iter().enumerate().map(|(i, root)| {
                (root.as_path(), format!("READABLE_ROOT_{i}"), "deny file-write*")
            });
        for (root, name, writes) in grants.chain(reads) {
            profile.bind(&name, root);
            profile.rule("allow file-read*", "subpath", &name);
            profile.rule(writes, "subpath", &name);
            for (j, path) in self.resolve_exclusions(root).iter().enumerate() {
                let excluded = format!("{name}_EXCLUDED_{j}");
                profile.bind(&excluded, path);
                protected.push(excluded);
            }
        }

        self.read_only_files.iter().enumerate().for_each(|(i, file)| {
            let name = format!("READABLE_FILE_{i}");
            profile.bind(&name, file);
            profile.rule("allow file-read*", "literal", &name);
            profile.rule("deny file-write*", "literal", &name);
        });
        for name in protected {
            profile.rule("deny file-write*", "subpath", &name);
        }
        if self.excluded.iter().any(|path| path == Path::new(".git")) {
            profile.text.push_str(
                r#"(deny file-write* (regex #"(^|/)\.[gG][iI][tT](/|$)"))
"#,
            );
        }
        if let Some(temp) = self.scratch_roots().next() {
            profile.bind("SCREEN_DIR", &temp.join(".screen"));
            profile.rule("deny file-write*", "subpath", "SCREEN_DIR");
        }
        profile.text.push_str(include_str!("sbpl/terminal.sbpl"));
        profile.text.push_str(SECRETS);
        profile
    }

    fn resolve_exclusions(&self, root: &Path) -> Vec<PathBuf> {
        let mut excluded = Vec::new();
        for spec in &self.excluded {
            let candidate = root.join(spec);
            push_unique(&mut excluded, candidate.clone());
            for ancestor in candidate.ancestors().take_while(|p| *p != root) {
                if let Ok(mut resolved) = ancestor.canonicalize() {
                    resolved
                        .extend(candidate.strip_prefix(ancestor).expect("ancestor").components());
                    push_unique(&mut excluded, resolved);
                    break;
                }
            }
        }
        excluded
    }
}

fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}

fn check_overlap(root: &Path, other: &[PathBuf]) -> Result<()> {
    if let Some(conflict) = other.iter().find(|p| root.starts_with(p) || p.starts_with(root)) {
        anyhow::bail!(
            "sandbox root {} overlaps conflicting root {}",
            root.display(),
            conflict.display()
        );
    }
    Ok(())
}

#[inline]
fn canonicalize_dir(path: &Path, name: &str) -> Result<PathBuf> {
    let dir = path
        .canonicalize()
        .with_context(|| format!("failed to canonicalize {name}: {}", path.display()))?;
    anyhow::ensure!(dir.is_dir(), "{name} must be a directory: {}", dir.display());
    Ok(dir)
}

fn writable_root(path: &Path) -> Result<PathBuf> {
    let root = canonicalize_dir(path, "sandbox root")?;
    anyhow::ensure!(
        root != Path::new("/"),
        "refusing to grant writes to the filesystem root"
    );
    check_home(&root, std::env::home_dir().as_deref())?;
    Ok(root)
}

fn check_home(root: &Path, home: Option<&Path>) -> Result<()> {
    let home = home.context("could not determine the user's home directory")?;
    anyhow::ensure!(home.is_absolute(), "$HOME must be an absolute path");
    let home = canonicalize_dir(home, "$HOME")?;
    anyhow::ensure!(
        !home.starts_with(root),
        "refusing to grant writes in or above $HOME"
    );
    Ok(())
}

/// Test support for the live tests, which reach `sandbox-exec` through
/// [`Policy::command`].
///
/// macOS refuses to nest seatbelt sandboxes, so those tests fail with
/// `sandbox-exec: sandbox_apply: Operation not permitted` whenever the suite
/// itself runs inside one: for example, when the agent runs `cargo test`
/// through the bash tool. Rather than parse that out of each failure, the
/// [`skip_unless_live!`] guard probes once, up front, with the exact capability
/// the tests need: applying a trivial allow-all profile.
#[cfg(any(test, feature = "live-tests"))]
#[doc(hidden)]
pub mod live {
    use std::process::Command;
    use std::sync::OnceLock;

    /// Whether this process can still apply a sandbox profile, probed once and
    /// shared by every [`skip_unless_live!`](crate::skip_unless_live!) guard.
    ///
    /// The `Err` message is written for a model reading test output: it says
    /// the environment cannot run the test, not that the code is broken.
    #[inline]
    pub fn probe() -> Result<(), String> {
        static NESTING: OnceLock<Result<(), String>> = OnceLock::new();
        NESTING.get_or_init(probe_once).clone()
    }

    /// Run `/usr/bin/true` under a fresh allow-all profile.
    ///
    /// Unsandboxed, this succeeds; inside any seatbelt sandbox, applying the
    /// profile fails with `Operation not permitted` before anything executes,
    /// so the probe has no side effects in either case.
    fn probe_once() -> Result<(), String> {
        let output = Command::new(super::SANDBOX_EXEC)
            .arg("-p")
            .arg("(version 1)(allow default)")
            .arg("--")
            .arg("/usr/bin/true")
            .output()
            .map_err(|error| format!("sandbox-exec unavailable: {error}"))?;
        if output.status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if stderr.contains("sandbox_apply") {
            Err(format!(
                "the enclosing sandbox denies nesting ({stderr}); \
                 rerun the suite outside the sandbox"
            ))
        } else {
            Err(format!("sandbox-exec failed: {stderr}"))
        }
    }

    /// Skip the decorated test when [`probe`] fails, for tests that reach
    /// `sandbox-exec` through [`Policy::command`](super::Policy::command).
    ///
    /// Written for `#[apply(skip_unless_live!)]` above `#[test]`: the macro
    /// consumes the function, injects the guard as its first statement, and
    /// re-emits everything else (documents, `#[test]`, the body) untouched.
    #[doc(hidden)]
    #[macro_export]
    macro_rules! skip_unless_live {
        (
            $(#[$meta:meta])*
            $vis:vis fn $name:ident () { $($body:tt)* }
        ) => {
            $(#[$meta])*
            $vis fn $name() {
                if let Err(why) = $crate::live::probe() {
                    use std::io::Write as _;
                    let current = std::thread::current();
                    let name = current.name().unwrap_or("<unnamed>");
                    let mut stderr = std::io::stderr().lock();
                    let _ = writeln!(
                        stderr,
                        "note: skipping live test {name} (reaches sandbox-exec): {why}"
                    );
                    return;
                }
                $($body)*
            }
        };
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test assertions")]

    use std::ffi::OsStr;

    use super::*;
    use macro_rules_attribute::apply;

    /// The rendered profile opens with the base policy and ends with the sbpl defaults.
    #[test]
    fn render_embeds_base_policy_and_platform_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let rendered = Policy::new(dir.path()).unwrap().render();
        assert!(rendered.starts_with("(version 1)"));
        assert!(rendered.contains("(deny default)"));
        assert!(rendered.contains(r#"(subpath "/opt/homebrew/lib")"#));
    }

    /// A writable root without exclusions gets one plain read allow and one plain write.
    #[test]
    fn writable_root_emits_unguarded_read_and_write_allows() {
        let dir = tempfile::tempdir().unwrap();
        let rendered = Policy::new(dir.path()).unwrap().render();
        assert!(rendered.contains(r#"(allow file-read* (subpath (param "WRITABLE_ROOT_0")))"#));
        assert!(rendered.contains(r#"(allow file-write* (subpath (param "WRITABLE_ROOT_0")))"#));
    }

    #[test]
    fn excluded_subpath_stays_readable_but_not_writable() {
        let dir = tempfile::tempdir().unwrap();
        // `.git` is deliberately not created: the exclusion must still bind.
        let policy = Policy::new(dir.path()).unwrap().exclude_git();
        let rendered = policy.render();
        let write = rendered.rfind("(allow file-write*").unwrap();
        let deny = rendered
            .find(r#"(deny file-write* (subpath (param "WRITABLE_ROOT_0_EXCLUDED_0")))"#)
            .unwrap();
        assert!(deny > write);
        assert!(rendered.contains(r#"(allow file-read* (subpath (param "WRITABLE_ROOT_0")))"#));

        // Lexical fallback: the binding names <root>/.git before it exists.
        let expected = OsString::from(format!(
            "-DWRITABLE_ROOT_0_EXCLUDED_0={}",
            std::fs::canonicalize(dir.path()).unwrap().join(".git").display()
        ));
        let cmd = policy.command("sh");
        assert!(cmd.get_args().any(|arg| arg == expected.as_os_str()));
    }

    /// The profile denies raw terminal devices.
    #[test]
    fn render_denies_terminal_devices() {
        let dir = tempfile::tempdir().unwrap();
        let rendered = Policy::workspace(dir.path()).unwrap().render();
        assert!(rendered.contains(
            r#"(deny file-read-data file-write-data file-ioctl (regex #"^/dev/ttys[0-9]+$"))"#
        ));
        assert!(
            rendered.contains(
                r#"(deny file-read-data file-write-data file-ioctl (literal "/dev/tty"))"#
            )
        );
        assert!(
            rendered.contains(r#"(deny file-read* file-write* file-ioctl (literal "/dev/ptmx"))"#)
        );
        assert!(rendered.contains(r"^/(private/)?tmp/(\.screen|tmux-[0-9]+)(/|$)"));
        assert!(rendered.contains(r#"(deny file-write* (subpath (param "SCREEN_DIR")))"#));
    }

    #[test]
    fn paths_never_become_profile_source() {
        let dir = tempfile::Builder::new()
            .prefix("odd \"(x)\\\n=")
            .tempdir()
            .unwrap();
        let path = dir.path().canonicalize().unwrap();
        let policy = Policy::new(&path)
            .unwrap()
            .add_scratch_root(&path)
            .unwrap()
            .exclude("a\"(b)")
            .unwrap();
        let profile = policy.render();
        assert!(!profile.contains("odd "));
        assert!(!profile.contains("a\"(b)"));
        let expected = format!("-DSCREEN_DIR={}", path.join(".screen").display());
        let command = policy.command("sh");
        assert!(command.get_args().any(|arg| arg == OsStr::new(&expected)));
    }

    #[test]
    fn read_only_file_requires_an_existing_regular_file() {
        let dir = tempfile::tempdir().unwrap();
        for path in [
            dir.path().to_owned(),
            dir.path().join("missing"),
            "/dev/null".into(),
        ] {
            assert!(Policy::no_access().add_read_only_file(&path).is_err(), "{path:?}");
        }
    }

    #[test]
    fn read_only_file_binds_one_canonical_literal() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("odd \"(file)\n=");
        std::fs::write(&file, "data").unwrap();
        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink(&file, &alias).unwrap();
        let policy = Policy::no_access()
            .add_read_only_file(alias)
            .unwrap()
            .add_read_only_file(&file)
            .unwrap();
        assert_eq!(policy.writable_roots(), [] as [PathBuf; 0]);
        assert!(policy.scratch_roots().next().is_none());
        let profile = policy.compile();
        assert!(!profile.text.contains("odd "));
        assert!(
            profile
                .text
                .contains(r#"(allow file-read* (literal (param "READABLE_FILE_0")))"#)
        );
        assert!(
            profile
                .text
                .contains(r#"(deny file-write* (literal (param "READABLE_FILE_0")))"#)
        );
        assert!(!profile.text.contains("READABLE_FILE_1"));
        let expected = format!("-DREADABLE_FILE_0={}", file.canonicalize().unwrap().display());
        assert!(profile.params.contains(&OsString::from(expected)));
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn read_only_file_grants_no_siblings_and_respects_secret_denies() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("Mail Cache");
        let sibling = dir.path().join("Mail Cache-wal");
        let secret = dir.path().join(".env");
        for path in [&file, &sibling, &secret] {
            std::fs::write(path, "data").unwrap();
        }
        let policy = Policy::no_access()
            .add_read_only_file(&file)
            .unwrap()
            .add_read_only_file(&secret)
            .unwrap();
        let read = |path: &Path| policy.command("/bin/cat").arg(path).output().unwrap();
        let output = read(&file);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"data");
        for path in [&sibling, &secret] {
            let output = read(path);
            assert!(!output.status.success(), "{path:?}");
            assert!(String::from_utf8_lossy(&output.stderr).contains("Operation not permitted"));
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn read_only_file_overrides_writable_and_scratch_roots() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("protected");
        let other = dir.path().join("other");
        std::fs::write(&file, "original").unwrap();
        for policy in [
            Policy::new(dir.path())
                .unwrap()
                .add_read_only_file(&file)
                .unwrap(),
            Policy::no_access()
                .add_read_only_file(&file)
                .unwrap()
                .add_scratch_root(dir.path())
                .unwrap(),
        ] {
            let copy = |from: &Path, to: &Path| {
                policy.command("/bin/cp").arg(from).arg(to).output().unwrap()
            };
            let allowed = copy(&file, &other);
            assert!(
                allowed.status.success(),
                "{}",
                String::from_utf8_lossy(&allowed.stderr)
            );
            std::fs::write(&other, "changed").unwrap();
            let denied = copy(&other, &file);
            assert!(!denied.status.success());
            assert!(String::from_utf8_lossy(&denied.stderr).contains("Operation not permitted"));
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "original");
        }
    }

    #[test]
    fn explicit_roots_in_scratch_get_final_write_denies() {
        let repo = tempfile::tempdir().unwrap();
        let readonly = tempfile::tempdir().unwrap();
        let base = Policy::workspace(repo.path())
            .unwrap()
            .add_read_only_root(readonly.path())
            .unwrap();
        let plan = base.read_only();
        assert_eq!(plan, plan.clone().read_only());
        assert_eq!(plan.writable_roots(), [] as [PathBuf; 0]);
        assert_eq!(
            plan.scratch_roots().next(),
            Some(std::env::temp_dir().canonicalize().unwrap().as_path())
        );
        let profile = plan.render();
        for i in 0..2 {
            let name = format!(r#"(subpath (param "READABLE_ROOT_{i}"))"#);
            assert!(profile.contains(&format!("(allow file-read* {name})")));
            let deny = profile.find(&format!("(deny file-write* {name})")).unwrap();
            assert!(deny > profile.rfind("(allow file-write*").unwrap());
        }
    }

    #[test]
    fn explicit_temp_is_demoted_in_either_grant_order() {
        let repo = tempfile::tempdir().unwrap();
        let temp = std::env::temp_dir().canonicalize().unwrap();
        for base in [
            Policy::workspace(&temp).unwrap(),
            Policy::workspace(repo.path())
                .unwrap()
                .add_writable_root(&temp)
                .unwrap(),
            Policy::new(repo.path())
                .unwrap()
                .read_only()
                .add_read_only_root(&temp)
                .unwrap()
                .add_scratch_root(&temp)
                .unwrap(),
        ] {
            let plan = base.read_only();
            assert_eq!(plan.writable_roots(), [] as [PathBuf; 0]);
            assert!(plan.read_only.contains(&temp));
            assert!(!plan.scratch_roots().any(|path| path == temp));
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn read_only_beats_shared_scratch_grants() {
        for parent in [std::env::temp_dir(), "/tmp".into(), "/var/tmp".into()] {
            let scratch = tempfile::tempdir_in(&parent).unwrap();
            let project = tempfile::tempdir_in(scratch.path()).unwrap();
            let data = project.path().join("data");
            std::fs::write(&data, "original").unwrap();
            let alias = scratch.path().join("alias");
            std::os::unix::fs::symlink(project.path(), &alias).unwrap();
            let workspace = Policy::workspace(project.path()).unwrap();
            let other = tempfile::tempdir().unwrap();
            let extra = Policy::workspace(other.path())
                .unwrap()
                .add_read_only_root(&alias)
                .unwrap();
            for policy in [workspace.read_only(), extra] {
                let out = policy
                    .bash(r#"cat "$1/data" && printf ok > "$2""#)
                    .arg(project.path())
                    .arg(scratch.path().join("ok"))
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{parent:?}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                assert_eq!(out.stdout, b"original");
                for script in [
                    r#"echo changed > "$1/data""#,
                    r#"touch "$1/new""#,
                    r#"rm "$1/data""#,
                ] {
                    let out = policy.bash(script).arg(&alias).output().unwrap();
                    assert!(!out.status.success(), "{parent:?}: {script}");
                    assert!(
                        String::from_utf8_lossy(&out.stderr).contains("Operation not permitted")
                    );
                }
                assert_eq!(std::fs::read_to_string(&data).unwrap(), "original");
            }
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn temp_as_workspace_is_read_only_in_plan_mode() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let policy = Policy::workspace(std::env::temp_dir()).unwrap().read_only();
        let out = policy
            .bash(r#"echo changed > "$1""#)
            .arg(file.path())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("Operation not permitted"));
        assert_eq!(file.as_file().metadata().unwrap().len(), 0);
    }

    /// Roots are canonicalized, so a symlinked root grants the real path.
    #[test]
    fn roots_are_canonicalized_through_symlinks() {
        let real = tempfile::tempdir().unwrap();
        let holder = tempfile::tempdir().unwrap();
        let link = holder.path().join("link");
        std::os::unix::fs::symlink(real.path(), &link).unwrap();
        let policy = Policy::new(&link).unwrap();
        let canonical = std::fs::canonicalize(real.path()).unwrap();
        assert_eq!(policy.writable_roots()[0], canonical);
        let binding = OsString::from(format!("-DWRITABLE_ROOT_0={}", canonical.display()));
        let cmd = policy.command("sh");
        assert!(cmd.get_args().any(|arg| arg == binding.as_os_str()));
    }

    #[test]
    fn writable_roots_require_a_resolvable_home_directory() {
        let dir = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir_in(dir.path()).unwrap();
        let root = root.path().canonicalize().unwrap();
        let missing = dir.path().join("missing");
        let file = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        for home in [
            None,
            Some(Path::new(".")),
            Some(missing.as_path()),
            Some(file.path()),
        ] {
            assert!(check_home(&root, home).is_err(), "{home:?}");
        }
    }

    #[test]
    fn writable_roots_protect_home_and_its_ancestors_through_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir_in(dir.path()).unwrap();
        let project = tempfile::tempdir_in(home.path()).unwrap();
        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink(home.path(), &alias).unwrap();
        for root in [dir.path(), home.path()] {
            assert!(check_home(&root.canonicalize().unwrap(), Some(&alias)).is_err());
        }
        check_home(&project.path().canonicalize().unwrap(), Some(&alias)).unwrap();
    }

    #[test]
    fn custom_policies_only_grant_explicit_scratch() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let policy = Policy::new(dir.path()).unwrap().add_writable_root(&root).unwrap();
        assert_eq!(policy.writable_roots(), std::slice::from_ref(&root));
        assert_eq!(policy.scratch_roots().count(), 0);
        assert!(!policy.render().contains("WRITABLE_ROOT_1"));
        assert!(!policy.command("sh").get_envs().any(|(k, _)| k == "TMPDIR"));
        let scratch = tempfile::tempdir().unwrap();
        let policy = policy
            .add_scratch_root(scratch.path())
            .unwrap()
            .add_scratch_root(scratch.path())
            .unwrap();
        assert_eq!(policy.scratch_roots().count(), 1);
        assert_eq!(policy.read_only().scratch_roots().count(), 1);
    }

    /// Roots that do not exist are rejected at construction, naming the path.
    #[test]
    fn nonexistent_roots_are_rejected_at_construction() {
        let missing = std::env::temp_dir().join("tart-sandbox-does-not-exist");
        let err = Policy::new(&missing).unwrap_err().to_string();
        assert!(err.contains("tart-sandbox-does-not-exist"));
        let dir = tempfile::tempdir().unwrap();
        assert!(
            Policy::new(dir.path())
                .unwrap()
                .add_writable_root(&missing)
                .is_err()
        );
        assert!(
            Policy::new(dir.path())
                .unwrap()
                .add_read_only_root(&missing)
                .is_err()
        );
    }

    #[test]
    fn every_profile_ends_with_the_secret_denies() {
        let dir = tempfile::tempdir().unwrap();
        let rendered = Policy::new(dir.path()).unwrap().render();

        assert!(
            rendered.ends_with(SECRETS),
            "the secret denies must be the profile's final section: {rendered}"
        );
        assert!(!SECRETS.contains("(allow"), "secrets.sbpl holds only denies");
        // ends_with(SECRETS) above already proves every rule renders verbatim.
        let rules = SECRETS.lines().filter(|line| line.starts_with("(deny"));
        assert_eq!(
            SECRETS
                .matches("(deny file-read* file-write* file-test-existence")
                .count(),
            rules.count(),
            "every secret deny blocks reads, writes, and existence probes"
        );
        for rule in SECRETS.split("(deny").skip(1) {
            let head = rule.split("(regex").next().unwrap_or_default();
            assert!(
                !head.contains("(require-not") || head.contains("(require-all"),
                "a require-not outside require-all would deny everything the \
                 rule's other filters match: {rule}"
            );
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn secrets_inside_a_writable_root_stay_inaccessible() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".ssh")).unwrap();
        std::fs::write(dir.path().join(".ssh/id_ed25519"), "secret\n").unwrap();
        let files = [
            ".env",
            "prod.env",
            "staging.EnV.local",
            "server.KEY",
            ".envrc",
            "id_rsa",
            "id_ed25519_sk",
            "cert.pem",
            ".netrc",
        ];
        for name in files {
            std::fs::write(dir.path().join(name), "secret\n").unwrap();
        }
        std::os::unix::fs::symlink(".ssh/id_ed25519", dir.path().join("key-link")).unwrap();
        let policy = Policy::new(dir.path()).unwrap();

        let mut targets: Vec<_> = files.iter().map(|name| dir.path().join(name)).collect();
        targets.push(dir.path().join(".ssh/id_ed25519"));
        targets.push(dir.path().join("key-link"));
        for target in &targets {
            for op in [r#"cat "$1""#, r#"echo x >> "$1""#] {
                let out = policy.bash(op).arg(target).output().unwrap();
                assert!(!out.status.success(), "unexpected access to {target:?} via {op}");
            }
        }

        std::fs::create_dir_all(dir.path().join("dev.env")).unwrap();
        std::fs::write(dir.path().join("dev.env/token"), "secret\n").unwrap();
        for extra in ["dev.env/token", ".ENV"] {
            let out = policy
                .command("/bin/cat")
                .arg(dir.path().join(extra))
                .output()
                .unwrap();
            assert!(!out.status.success(), "unexpected access to {extra}");
        }

        for probe in [r#"/bin/ls "$1""#, r#"test -e "$1""#] {
            let out = policy.bash(probe).arg(dir.path().join(".ssh")).output().unwrap();
            assert!(!out.status.success(), "unexpected access to .ssh via {probe}");
        }
    }

    /// The GPU grants render only under [`Policy::allow_gpu`], and even then
    /// before the secret denies: opting in must not reorder the profile.
    #[test]
    fn gpu_grants_render_only_when_allowed() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Policy::new(dir.path()).unwrap().render();
        assert!(!plain.contains("AGXDeviceUserClient"), "default: {plain}");
        assert!(!plain.contains("com.apple.metalfe"), "default: {plain}");
        assert!(!plain.contains("IOAccelerator"), "default: {plain}");
        let gpu = Policy::new(dir.path()).unwrap().allow_gpu().render();
        assert!(gpu.contains(r#"(iokit-user-client-class "AGXDeviceUserClient")"#));
        assert!(gpu.contains(r#"(iokit-user-client-class "IOSurfaceRootUserClient")"#));
        assert!(gpu.contains(r#"(iokit-connection "IOAccelerator")"#));
        assert!(gpu.contains(r#"(global-name "com.apple.MTLCompilerService")"#));
        // The cache-leaf grant is fixed text in gpu.sbpl, matched against the
        // OS's layout rather than resolved per host, and still lands ahead
        // of the secret denies.
        assert!(gpu.contains(r"(metalfe|metal|gpuarchiver)"), "{gpu}");
        assert_eq!(gpu.matches("file-issue-extension").count(), 2);
        assert!(!plain.contains("file-issue-extension"));
        assert!(gpu.ends_with(SECRETS), "secrets stay the final section");

        // Toggling flips the grants back off, and the read-only research
        // posture drops them even when left on.
        let mut policy = Policy::new(dir.path()).unwrap();
        assert!(policy.toggle_gpu());
        assert!(policy.render().contains("AGXDeviceUserClient"));
        assert!(!policy.toggle_gpu());
        assert!(!policy.render().contains("AGXDeviceUserClient"));
        // Plan mode inherits the grants: GPU probing is read-only research.
        assert!(policy.toggle_gpu());
        assert!(policy.read_only().render().contains("AGXDeviceUserClient"));
    }

    /// The cache leaves are writable under `allow_gpu`, and denied without it.
    #[apply(skip_unless_live!)]
    #[test]
    fn metal_caches_are_writable_only_under_gpu() {
        let reported = std::process::Command::new("/usr/bin/getconf")
            .arg("DARWIN_USER_CACHE_DIR")
            .output()
            .expect("getconf runs");
        let reported = String::from_utf8_lossy(&reported.stdout);
        let cache_root = reported.trim().trim_end_matches('/');
        let dir = tempfile::tempdir().unwrap();
        let gpu = Policy::new(dir.path()).unwrap().allow_gpu();
        let plain = Policy::new(dir.path()).unwrap();
        for leaf in ["com.apple.metalfe", "com.apple.metal", "com.apple.gpuarchiver"] {
            // Creating the probe directory also exercises the grant's
            // coverage of the leaves the frontend would create itself.
            let probe = PathBuf::from(cache_root)
                .join(leaf)
                .join(dir.path().file_name().unwrap());
            let op = r#"mkdir -p "$1" && echo ok > "$1/pcm""#;
            let out = gpu.bash(op).arg(&probe).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            std::fs::remove_dir_all(&probe).unwrap();
            let out = plain.bash(op).arg(&probe).output().unwrap();
            assert!(!out.status.success(), "the default policy must deny `{op}`");
        }
    }

    #[test]
    fn rendered_profiles_parse() {
        let dir = tempfile::tempdir().unwrap();
        for gpu in [false, true] {
            let mut policy = Policy::new(dir.path()).unwrap().exclude_git();
            if gpu {
                policy = policy.allow_gpu();
            }
            let out = policy.command("/usr/bin/true").output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() || stderr.contains("sandbox_apply"),
                "profile must parse (gpu={gpu}): {stderr}"
            );
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn shared_metal_events_need_the_iosurface_grants() {
        // MTLSharedEvent requires IOSurface/IOAccelerator grants: without
        // them the Metal device still opens but the event is nil, and MLX
        // fails at its first op. The probe drives the system frameworks
        // through the stock python3's ctypes, so it needs no venv or wheels.
        const PROBE: &str = "\
import ctypes, sys
metal = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
objc.sel_registerName.restype = ctypes.c_void_p
objc.sel_registerName.argtypes = [ctypes.c_char_p]
# objc_msgSend needs its argtypes spelled out: the arm64 libffi call
# segfaults without them.
msg = objc.objc_msgSend
msg.restype = ctypes.c_void_p
msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
device = metal.MTLCreateSystemDefaultDevice()
if not device:
    sys.exit('no Metal device')
event = msg(device, objc.sel_registerName(b'newSharedEvent'))
sys.exit(0 if event else 1)";
        let dir = tempfile::tempdir().unwrap();
        let probe = |policy: &Policy| {
            policy
                .command("/usr/bin/python3")
                .arg("-I")
                .arg("-c")
                .arg(PROBE)
                .current_dir(dir.path())
                .output()
                .unwrap()
        };
        // Disable the test on CI, as their gpus are sandboxed under another policy
        let agx = std::process::Command::new("/usr/sbin/ioreg")
            .args(["-r", "-c", "AGXAccelerator"])
            .output();
        if !agx.is_ok_and(|out| !out.stdout.is_empty()) {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr().lock(),
                "note: skipping live test shared_metal_events_need_the_iosurface_grants: \
                 no AGX GPU for the grants to cover"
            );
            return;
        }
        let out = probe(&Policy::new(dir.path()).unwrap().allow_gpu());
        assert!(
            out.status.success(),
            "gpu must allow a Metal shared event: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        // Without allow_gpu even the device is denied
        let out = probe(&Policy::new(dir.path()).unwrap());
        assert!(
            !out.status.success(),
            "the default policy must deny the GPU: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    #[test]
    fn tart_denies_follow_every_vendored_allow() {
        let dir = tempfile::tempdir().unwrap();
        let rendered = Policy::new(dir.path())
            .unwrap()
            .exclude_git()
            .allow_gpu()
            .render();
        let last = |needle: &str| rendered.rfind(needle).expect(needle);
        let tty_deny = r#"(deny file-read-data file-write-data file-ioctl (literal "/dev/tty"))"#;
        assert!(last("(allow file-write*") < last(tty_deny));
        assert!(last("AGXDeviceUserClient") < last(tty_deny));
        assert!(rendered.ends_with(SECRETS), "secrets stay the final section");
    }

    #[test]
    fn home_grants_are_bound_to_one_user() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::new(dir.path()).unwrap();
        let rendered = policy.render();
        assert!(!rendered.contains("/Users/[^/]+"));
        if let Some(home) = std::env::home_dir().and_then(|p| p.canonicalize().ok())
            && home.parent() == Some(Path::new("/Users"))
        {
            let expected = format!("-DHOME={}", home.display());
            assert!(
                policy
                    .command("sh")
                    .get_args()
                    .any(|arg| arg == OsStr::new(&expected))
            );
            for subpath in [
                ".local/share/uv",
                ".cache/uv",
                ".cargo",
                ".rustup",
                ".config/git/ignore",
            ] {
                assert!(
                    rendered.contains(&format!(r#"(string-append (param "HOME") "/{subpath}")"#))
                );
            }
        }
        assert!(rendered.contains(r#"(subpath "/opt/homebrew/bin")"#));
        assert!(rendered.contains(r#"(subpath "/opt/homebrew/Cellar")"#));
        for excluded in ["etc", "var", "share", "Caskroom", "Library", "Taps"] {
            assert!(
                !rendered.contains(&format!(r#"(subpath "/opt/homebrew/{excluded}")"#)),
                "/opt/homebrew/{excluded} must stay denied: {rendered}"
            );
        }
        assert!(
            !rendered.contains("git/config"),
            "the git config must stay denied: {rendered}"
        );
    }

    /// Empty, absolute, escaping, and root-identical exclusions are rejected.
    #[test]
    fn bad_exclusions_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let policy = || Policy::new(dir.path()).unwrap();
        for (path, needle) in [
            ("", "empty"),
            ("/", "absolute"),
            ("../elsewhere", "parent component"),
            ("a/../../x", "parent component"),
            ("a/../x", "parent component"),
            (".", "writable root itself"),
        ] {
            let err = policy().exclude(path).unwrap_err().to_string();
            assert!(err.contains(needle), "{path}: {err}");
        }
    }

    /// A read-only root overlapping a writable root in either direction is rejected
    /// instead of silently staying writable.
    #[test]
    fn overlapping_roots_are_rejected_in_both_grant_orders() {
        let outer = tempfile::tempdir().unwrap();
        let inner = tempfile::tempdir_in(outer.path()).unwrap();

        let err = Policy::new(outer.path())
            .unwrap()
            .add_read_only_root(inner.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlaps"));

        let err = Policy::new(inner.path())
            .unwrap()
            .add_read_only_root(outer.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlaps"));

        // The reverse grant order must be rejected too: a writable root over
        // an existing read-only grant. System paths stand in for the read-only
        // root because scratch dirs live under the temp writable root.
        let dir = tempfile::tempdir().unwrap();
        let err = Policy::new(dir.path())
            .unwrap()
            .add_read_only_root("/usr/local")
            .unwrap()
            .add_writable_root("/usr/local/bin")
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlaps"));
    }

    /// A symlinked exclusion binds both its name and its resolved target, so the deny
    /// survives unlinking and recreating the name.
    #[test]
    fn symlinked_exclusion_denies_name_and_target() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::os::unix::fs::symlink("target", dir.path().join(".git")).unwrap();
        let policy = Policy::new(dir.path()).unwrap().exclude_git();
        let canonical = std::fs::canonicalize(dir.path()).unwrap();
        let args: Vec<String> = policy
            .command("sh")
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        let name = format!(
            "-DWRITABLE_ROOT_0_EXCLUDED_0={}",
            canonical.join(".git").display()
        );
        let target = format!(
            "-DWRITABLE_ROOT_0_EXCLUDED_1={}",
            canonical.join("target").display()
        );
        assert!(args.contains(&name));
        assert!(args.contains(&target));
    }

    /// Exclusions bind to roots added before or after them, exactly once.
    #[test]
    fn exclusions_apply_to_roots_added_in_any_order() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let git_exclusions = |policy: &Policy| -> Vec<String> {
            policy
                .command("sh")
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .filter(|arg| arg.starts_with("-D") && arg.ends_with("/.git"))
                .collect()
        };
        let expected_a = std::fs::canonicalize(a.path())
            .unwrap()
            .join(".git")
            .display()
            .to_string();
        let expected_b = std::fs::canonicalize(b.path())
            .unwrap()
            .join(".git")
            .display()
            .to_string();

        let before = Policy::new(a.path())
            .unwrap()
            .exclude_git()
            .add_writable_root(b.path())
            .unwrap();
        let exclusions = git_exclusions(&before);
        assert_eq!(exclusions.len(), before.writable_roots().len());
        assert!(exclusions.iter().any(|ex| ex.ends_with(&expected_a)));
        assert!(exclusions.iter().any(|ex| ex.ends_with(&expected_b)));

        let after = Policy::new(b.path())
            .unwrap()
            .add_writable_root(a.path())
            .unwrap()
            .exclude_git();
        let exclusions = git_exclusions(&after);
        assert_eq!(exclusions.len(), after.writable_roots().len());
        assert!(exclusions.iter().any(|ex| ex.ends_with(&expected_a)));
        assert!(exclusions.iter().any(|ex| ex.ends_with(&expected_b)));

        // Re-excluding is a no-op.
        let again = before.exclude_git();
        assert_eq!(git_exclusions(&again).len(), again.writable_roots().len());
    }

    /// The built command is `sandbox-exec -p <policy> -D... -- program`.
    #[test]
    fn command_prefixes_sandbox_exec_policy_params_and_separator() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::new(dir.path()).unwrap().exclude_git();
        let cmd = policy.command("sh");
        assert_eq!(cmd.get_program(), OsStr::new("/usr/bin/sandbox-exec"));
        let args: Vec<&OsStr> = cmd.get_args().collect();
        assert_eq!(args[0], OsStr::new("-p"));
        let profile = policy.render();
        assert_eq!(args[1], OsStr::new(&profile));
        for arg in &args[2..args.len() - 2] {
            let binding = arg.to_string_lossy();
            let (name, _) = binding.strip_prefix("-D").unwrap().split_once('=').unwrap();
            assert!(profile.contains(&format!(r#"(param "{name}")"#)));
        }
        assert_eq!(args[args.len() - 2], OsStr::new("--"));
        assert_eq!(args[args.len() - 1], OsStr::new("sh"));
    }

    /// The child environment carries only the seeded variables.
    #[test]
    fn command_clears_the_environment() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::workspace(dir.path()).unwrap();
        let cmd = policy.command("sh");
        let vars: Vec<(&OsStr, &OsStr)> = cmd
            .get_envs()
            .filter_map(|(key, value)| value.map(|value| (key, value)))
            .collect();
        let home = std::env::var_os("HOME").filter(|home| !home.is_empty());
        assert_eq!(
            vars.len(),
            6 + usize::from(home.is_some()),
            "TMPDIR, MPLCONFIGDIR, and CLANG_MODULE_CACHE_PATH ride along with the temp root"
        );
        assert!(vars.contains(&(OsStr::new("PATH"), sandboxed_path().as_os_str())));
        assert!(vars.contains(&(OsStr::new("GIT_CONFIG_GLOBAL"), OsStr::new("/dev/null"))));
        assert!(vars.contains(&(OsStr::new("GIT_CONFIG_NOSYSTEM"), OsStr::new("1"))));
        if let Some(home) = &home {
            assert!(vars.contains(&(OsStr::new("HOME"), home.as_os_str())));
        }
        if let Some(temp) = policy.scratch_roots().next() {
            assert!(vars.contains(&(OsStr::new("TMPDIR"), temp.as_os_str())));
            assert!(
                vars.contains(&(OsStr::new("MPLCONFIGDIR"), temp.join("matplotlib").as_os_str()))
            );
            assert!(vars.contains(&(
                OsStr::new("CLANG_MODULE_CACHE_PATH"),
                temp.join("clang").as_os_str()
            )));
        }
    }

    #[test]
    fn sandboxed_path_leads_with_homebrew() {
        let mut expected = OsString::new();
        if Path::new("/opt/homebrew/bin").is_dir() {
            expected.push("/opt/homebrew/bin:");
        }
        expected.push(SANDBOXED_PATH);
        if let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) {
            let cargo_bin = Path::new(&home).join(".cargo/bin");
            if cargo_bin.is_dir() {
                expected.push(":");
                expected.push(cargo_bin.as_os_str());
            }
        }
        assert_eq!(sandboxed_path(), expected);
    }

    /// Callers extend the command with plain std methods, after `--`.
    #[test]
    fn command_composes_with_std_command_methods() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::new(dir.path()).unwrap();
        let mut cmd = policy.command("sh");
        cmd.arg("-c").arg("echo hi");
        let args: Vec<&OsStr> = cmd.get_args().collect();
        let separator = args.iter().position(|arg| *arg == OsStr::new("--")).unwrap();
        assert_eq!(&args[separator + 1..], &["sh", "-c", "echo hi"]);
    }

    #[test]
    fn bash_arguments_follow_the_script_and_argv_zero() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::workspace(dir.path()).unwrap();
        let mut cmd = policy.bash("-script");
        cmd.args(["-x", "a b", ""]);
        assert_eq!(
            cmd.get_current_dir(),
            Some(dir.path().canonicalize().unwrap().as_path())
        );
        let args: Vec<_> = cmd.get_args().skip_while(|&arg| arg != "--").collect();
        assert_eq!(
            args,
            [
                "--",
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                "--",
                "-script",
                "/bin/bash",
                "-x",
                "a b",
                ""
            ]
        );
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn bash_passes_data_literally_in_the_workspace() {
        let dir = tempfile::Builder::new()
            .prefix("project ' \" (v1) ")
            .tempdir()
            .unwrap();
        let policy = Policy::workspace(dir.path()).unwrap();
        let file = "-file with 'quotes' and spaces";
        let data = "a\nb $(echo expanded) \"' * ;";
        let out = policy
            .bash(r#"printf '%s' "$1" > "$2" && cat < "$2""#)
            .args([data, file])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.stdout, data.as_bytes());
        assert_eq!(std::fs::read_to_string(dir.path().join(file)).unwrap(), data);
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn write_outside_granted_roots_is_denied() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::new(dir.path()).unwrap();
        for parent in [
            std::env::temp_dir(),
            "/tmp".into(),
            "/var/tmp".into(),
            std::env::home_dir().unwrap(),
        ] {
            let sibling = tempfile::tempdir_in(parent).unwrap();
            let target = sibling.path().join("probe");
            let out = policy.bash(r#"echo x > "$1""#).arg(&target).output().unwrap();
            assert!(!out.status.success(), "unexpected write to {target:?}");
            assert!(String::from_utf8_lossy(&out.stderr).contains("Operation not permitted"));
            assert!(!target.exists());
        }
    }

    /// The no-access policy cannot even read the working directory: chat's
    /// commands would find nothing there, let alone write it. Live: reaching
    /// `sandbox-exec` is the only proof the zero-root profile applies cleanly.
    #[apply(skip_unless_live!)]
    #[test]
    fn no_access_denies_reading_the_working_directory() {
        let dir = tempfile::tempdir().unwrap();
        let probe = dir.path().join("probe");
        std::fs::write(&probe, "secret").unwrap();
        let out = Policy::no_access()
            .command("/bin/cat")
            .arg(&probe)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "cat read the file the policy never granted"
        );
    }

    /// An excluded `.git` stays readable but rejects writes.
    #[apply(skip_unless_live!)]
    #[test]
    fn excluded_git_is_read_only_but_readable() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::workspace(dir.path()).unwrap();
        for path in [".git", "nested/.git", "other/.GiT"] {
            let git = dir.path().join(path);
            std::fs::create_dir_all(&git).unwrap();
            let head = git.join("HEAD");
            std::fs::write(&head, "ref: refs/heads/main\n").unwrap();
            let read = policy.command("/bin/cat").arg(&head).output().unwrap();
            assert!(read.status.success(), "{}", String::from_utf8_lossy(&read.stderr));
            assert_eq!(read.stdout, b"ref: refs/heads/main\n");
            let write = policy
                .bash(r#"echo x > "$1""#)
                .arg(git.join("config"))
                .output()
                .unwrap();
            assert!(!write.status.success(), "{path}");
            assert!(String::from_utf8_lossy(&write.stderr).contains("Operation not permitted"));
        }
    }

    #[apply(skip_unless_live!)]
    #[test]
    fn exclusion_protects_a_missing_file_through_a_link_to_other_scratch() {
        let project = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), project.path().join("linked")).unwrap();
        let policy = Policy::workspace(project.path())
            .unwrap()
            .exclude("./linked//protected")
            .unwrap();
        let target = elsewhere.path().join("protected");
        for policy in [policy.clone(), policy.read_only()] {
            let write = policy.bash(r#"echo x > "$1""#).arg(&target).output().unwrap();
            assert!(!write.status.success());
            assert!(String::from_utf8_lossy(&write.stderr).contains("Operation not permitted"));
            assert!(!target.exists());
        }
    }

    /// Live: reaches `sandbox-exec` and `git`, so it only passes outside a nested
    /// sandbox or a machine without git.
    #[apply(skip_unless_live!)]
    #[test]
    fn git_reads_the_repository_but_cannot_write_it() {
        // Skip when no git is available at all (for example, no Xcode CLT).
        let probe = std::process::Command::new("git")
            .arg("--version")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        if !probe.status.success() {
            return;
        }

        // A fixture repository, built with the caller's own git.
        let repo = tempfile::tempdir().unwrap();
        let fixture = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(repo.path())
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_AUTHOR_NAME", "tart")
                .env("GIT_AUTHOR_EMAIL", "tart@localhost")
                .env("GIT_COMMITTER_NAME", "tart")
                .env("GIT_COMMITTER_EMAIL", "tart@localhost")
                .output()
                .unwrap()
        };
        std::fs::write(repo.path().join("file"), "contents\n").unwrap();
        for args in [
            &["init", "-q", "-b", "main"][..],
            &["add", "file"][..],
            &["commit", "-q", "-m", "fixture"][..],
        ] {
            let out = fixture(args);
            assert!(
                out.status.success(),
                "git {:?}: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        }

        let policy = Policy::workspace(repo.path()).unwrap();
        let read = policy
            .command("git")
            .args(["log", "--oneline", "-1"])
            .output()
            .unwrap();
        assert!(
            read.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&read.stderr)
        );
        assert!(
            String::from_utf8_lossy(&read.stdout).contains("fixture"),
            "stdout: {}",
            String::from_utf8_lossy(&read.stdout)
        );

        let write = policy.command("git").args(["branch", "denied"]).output().unwrap();
        assert!(!write.status.success());
        assert!(
            String::from_utf8_lossy(&write.stderr).contains("Operation not permitted"),
            "stderr: {}",
            String::from_utf8_lossy(&write.stderr)
        );
    }

    /// A read-only root outside the temp tree reads but rejects writes.
    #[apply(skip_unless_live!)]
    #[test]
    fn read_only_root_denies_writes() {
        let writable = tempfile::tempdir().unwrap();
        // Under HOME, outside the temp writable root, so only the read-only
        // grant makes it accessible.
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let readonly = tempfile::tempdir_in(&home).unwrap();
        let data = readonly.path().join("data");
        std::fs::write(&data, "contents\n").unwrap();
        let policy = Policy::new(writable.path())
            .unwrap()
            .add_read_only_root(readonly.path())
            .unwrap();

        let denied = policy
            .bash(r#"echo x > "$1""#)
            .arg(readonly.path().join("x"))
            .output()
            .unwrap();
        assert!(!denied.status.success());
        assert!(
            String::from_utf8_lossy(&denied.stderr).contains("Operation not permitted"),
            "stderr: {}",
            String::from_utf8_lossy(&denied.stderr)
        );

        let read = policy.command("/bin/cat").arg(&data).output().unwrap();
        assert!(
            read.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&read.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&read.stdout), "contents\n");

        let allowed = policy
            .bash(r#"echo x > "$1""#)
            .arg(writable.path().join("x"))
            .output()
            .unwrap();
        assert!(
            allowed.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&allowed.stderr)
        );
    }

    /// `/usr/bin/perl` links a versioned libperl.dylib outside the platform
    /// read baseline; the extras grant lets it run under every policy.
    ///
    /// Live: reaches `sandbox-exec`, so it only passes outside a nested sandbox.
    #[apply(skip_unless_live!)]
    #[test]
    fn perl_runs_under_the_default_grant() {
        let dir = tempfile::tempdir().unwrap();
        let out = Policy::new(dir.path())
            .unwrap()
            .command("/usr/bin/perl")
            .arg("-e")
            .arg("print qq[ok\\n]")
            .output()
            .unwrap();

        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), "ok\n");
    }

    /// `~/.cargo` is listable under the default grants, and its top-level
    /// files (for example `config.toml`) are readable. Registry tokens in the
    /// credentials file stay denied when that file exists.
    ///
    /// Live: reaches `sandbox-exec`, so it only passes outside a nested sandbox.
    #[apply(skip_unless_live!)]
    #[test]
    fn cargo_home_is_readable_but_credentials_are_not() {
        let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) else {
            return;
        };
        let cargo = PathBuf::from(home).join(".cargo");
        if !cargo.is_dir() {
            return;
        }
        let policy = Policy::new(std::env::temp_dir()).unwrap();

        let list = policy.command("/bin/ls").arg(&cargo).output().unwrap();
        assert!(
            list.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&list.stderr)
        );

        let config = cargo.join("config.toml");
        if config.is_file() {
            let read = policy.command("/bin/cat").arg(&config).output().unwrap();
            assert!(
                read.status.success(),
                "stderr: {}",
                String::from_utf8_lossy(&read.stderr)
            );
        }

        for credentials in ["credentials", "credentials.toml"] {
            let credentials = cargo.join(credentials);
            if !credentials.is_file() {
                continue;
            }
            let denied = policy.command("/bin/cat").arg(&credentials).output().unwrap();
            assert!(!denied.status.success());
            assert!(
                String::from_utf8_lossy(&denied.stderr).contains("Operation not permitted"),
                "stderr: {}",
                String::from_utf8_lossy(&denied.stderr)
            );
        }
    }

    /// The global gitignore grant exists so sandboxed git stays quiet: git
    /// defaults `core.excludesFile` to `$XDG_CONFIG_HOME/git/ignore` and warns
    /// `unable to access ... Operation not permitted` on every call when HOME
    /// is set but otherwise unreadable.
    ///
    /// Live: reaches `sandbox-exec` and `git`, so it skips in a nested sandbox
    /// or on a machine without git.
    #[apply(skip_unless_live!)]
    #[test]
    fn git_does_not_warn_about_the_global_ignore() {
        let probe = std::process::Command::new("git")
            .arg("--version")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        if !probe.status.success() {
            return;
        }
        let repo = tempfile::tempdir().unwrap();
        let policy = Policy::new(repo.path()).unwrap();
        let run = |args: &[&str]| {
            policy
                .command("git")
                .args(args)
                .current_dir(repo.path())
                .output()
                .unwrap()
        };
        let init = run(&["init", "-q", "-b", "main"]);
        assert!(
            init.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&init.stderr)
        );
        let status = run(&["status"]);
        assert!(
            status.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&status.stderr)
        );
        assert!(
            !String::from_utf8_lossy(&status.stderr).contains("unable to access"),
            "the ignore grant must keep git quiet: {}",
            String::from_utf8_lossy(&status.stderr)
        );
    }

    /// The uv directories are listable when present: the `(/|$)` anchor grants
    /// the directory itself, not just its contents.
    ///
    /// Live: reaches `sandbox-exec`, so it skips in a nested sandbox, and each
    /// directory is only probed when it exists.
    #[apply(skip_unless_live!)]
    #[test]
    fn uv_directories_are_listable_when_present() {
        let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) else {
            return;
        };
        let home = PathBuf::from(home);
        let policy = Policy::new(std::env::temp_dir()).unwrap();
        for dir in [home.join(".local/share/uv"), home.join(".cache/uv")] {
            if !dir.is_dir() {
                continue;
            }
            let list = policy.command("/bin/ls").arg(&dir).output().unwrap();
            assert!(
                list.status.success(),
                "{}: {}",
                dir.display(),
                String::from_utf8_lossy(&list.stderr)
            );
        }
    }

    /// A homebrew binary executes and loads its dylibs under the default
    /// grants; the first versioned tool found stands in for the prefix.
    ///
    /// The candidates must not read `~/.config` at startup: `gh` executes
    /// under the grants but exits nonzero because its config file stays
    /// denied, while `python3` and `node` load their dylibs through
    /// `/opt/homebrew/opt`, which is what the map-exec grant covers.
    ///
    /// Live: reaches `sandbox-exec`, so it skips in a nested sandbox or on a
    /// machine without any of the probed tools.
    #[apply(skip_unless_live!)]
    #[test]
    fn homebrew_binary_runs_under_the_default_grant() {
        let bin = [
            "/opt/homebrew/bin/python3",
            "/opt/homebrew/bin/jq",
            "/opt/homebrew/bin/node",
        ]
        .into_iter()
        .find(|bin| Path::new(bin).is_file());
        let Some(bin) = bin else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let out = Policy::new(dir.path())
            .unwrap()
            .command(bin)
            .arg("--version")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The exclusion half of the brew grant, live: `etc` stays unlistable and
    /// `brew` itself cannot run.
    ///
    /// Live: reaches `sandbox-exec`, so it skips in a nested sandbox; each
    /// probe is skipped when its target does not exist on this machine.
    #[apply(skip_unless_live!)]
    #[test]
    fn brew_exclusions_stay_denied() {
        let dir = tempfile::tempdir().unwrap();
        let policy = Policy::new(dir.path()).unwrap();
        for (cmd, present) in [
            ("ls /opt/homebrew/etc", Path::new("/opt/homebrew/etc").is_dir()),
            (
                "/opt/homebrew/bin/brew --version",
                Path::new("/opt/homebrew/bin/brew").is_file(),
            ),
        ] {
            if !present {
                continue;
            }
            let out = policy.bash(cmd).output().unwrap();
            assert!(
                !out.status.success()
                    && String::from_utf8_lossy(&out.stderr).contains("Operation not permitted"),
                "the sandbox must deny `{cmd}`: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
