use std::io::{IsTerminal as _, Write as _};
use std::os::unix::process::CommandExt as _;
use std::process::Stdio;

use anyhow::{Context as _, Result};
use tart_agents::sandbox::Policy;

const USAGE: &str = "usage: tart-sandbox [--read-only] -- PROGRAM [ARG ...]
       tart-sandbox [--read-only] -c SCRIPT [ARG ...]";

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    if args.next_if_eq("--help").is_some() {
        writeln!(std::io::stdout(), "{USAGE}")?;
        return Ok(());
    }
    let read_only = args.next_if_eq("--read-only").is_some();
    let mode = args.next().context(USAGE)?;
    let program = args.next().context(USAGE)?;
    let mut policy = Policy::workspace(".")?;
    if read_only {
        policy = policy.read_only();
    }
    let mut command = if mode == "-c" {
        policy.bash(program)
    } else if mode == "--" {
        policy.command(program)
    } else {
        anyhow::bail!(USAGE);
    };
    if !std::io::stdin().is_terminal() {
        command.stdin(Stdio::inherit());
    }
    Err(command.args(args).exec()).context("could not run sandbox-exec")
}
