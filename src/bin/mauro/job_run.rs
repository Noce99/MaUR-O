//! Runs a training as a job the terminal interface can watch, in the
//! foreground.
//!
//! ```text
//! mauro job run [--] <mauro subcommand and its arguments>
//! ```
//!
//! The terminal interface starts a training detached and watches it through
//! a folder ([`crate::jobs`]); a training started anywhere else — from a
//! shell, from a Slurm batch script on a cluster's GPU node — has no such
//! folder and is invisible to it. `mauro job run net photo train …` makes the
//! folder (under the same place the interface looks: `$MAURO_JOBS_DIR`, else
//! `$XDG_STATE_HOME/mauro/jobs`, else `~/.local/state/mauro/jobs`), writes in
//! it what is run, with which parameters, on which machine and in which Slurm
//! job (`$SLURM_JOB_ID`), and runs the command with `MAURO_JOB_DIR` naming
//! it. It waits for the command, and what the command prints goes both where
//! `mauro job run`'s own output goes (the batch job's log) and to the
//! folder's `output.log`.
//!
//! With the folder on a file system the machines share — a home directory on
//! a cluster usually is — the interface opened on the login node lists the
//! run in its jobs panel and draws its metrics as they come, as for a run it
//! started itself; pause and stop work through the same folder. Only the GPU
//! panel is not there: the run's GPU is on another machine, and the screen
//! says which. A paused Slurm job keeps its allocation, hours and all.
//!
//! Only a training (`net train`, `net photo train`) runs as a job. The
//! command is checked as `mauro` would check it before anything is made, so
//! a command which would not parse is a usage error here.
//!
//! A command which ended without saying so — killed by a signal, or crashed
//! before it could report — is written down as failed, with its exit code
//! or signal, so the interface shows it failed rather than lost. A job killed
//! together with `mauro job run` (Slurm's time limit, `scancel`) is shown as
//! lost.
//!
//! Exit codes: 0 success, 1 usage error, 2 the job could not be set up, or
//! the run could not be started, could not finish, or was killed.

use std::fs::File;
use std::io::{IsTerminal, Read, Write};
use std::path::Path;
use std::process::{Command, ExitCode, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use clap::Parser;

use maur_o::net::monitor::{State, Status, JOB_DIR_ENV};

use crate::jobs;

#[derive(Parser)]
#[command(
    name = "run",
    version,
    about = "Runs a training in the foreground as a job the terminal interface can watch.\n\n\
             Makes the job folder the interface lists its jobs from, runs the command with \
             MAURO_JOB_DIR naming it, and waits for it; what the command prints goes to this \
             command's output and to the folder's output.log. For a training started outside \
             the interface, in a Slurm batch script say: with the folder on a shared file \
             system, the interface on the login node watches it live."
)]
pub struct Args {
    /// The `mauro` command to run, without `mauro`: `net train …` or
    /// `net photo train …`. Put `--` before it if any of its options could be
    /// taken for `job run`'s own (`--help`, `--version`).
    #[arg(
        required = true,
        trailing_var_arg = true,
        allow_hyphen_values = true,
        value_name = "COMMAND"
    )]
    command: Vec<String>,
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => {
            "the job could not be set up, or the run could not be started, could not finish, \
              or was killed"
        }
        _ => return None,
    })
}

/// Runs `mauro job run`.
pub fn main(args: Args) -> ExitCode {
    let command = args.command;
    if jobs::kind_of(&command).is_none() {
        eprintln!(
            "Error: only a training runs as a job (net train, net photo train), not `{}`",
            jobs::command_line(&command)
        );
        return ExitCode::from(1);
    }
    // Checked before anything is made: a command line `mauro` would refuse
    // is a usage error, not a job which failed.
    if let Err(e) = crate::defaults::command()
        .try_get_matches_from(std::iter::once("mauro").chain(command.iter().map(String::as_str)))
    {
        e.print().ok();
        return ExitCode::from(if e.exit_code() == 0 { 0 } else { 1 });
    }
    let kind = jobs::kind_of(&command).unwrap_or(jobs::TRAINING);
    let code = match run(kind, &command) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("Error: {message}");
            2
        }
    };
    if let Some(meaning) = exit_meaning(code.into()) {
        eprintln!("[job] exit code {code}: {meaning}");
    }
    ExitCode::from(code)
}

/// Makes the job, runs it, and gives the exit code to end with.
fn run(kind: &str, command: &[String]) -> Result<u8, String> {
    let job = jobs::create(kind, command)?;
    eprintln!("[job] {}: {}", job.id, job.dir.display());
    let log = File::create(job.dir.join("output.log"))
        .map_err(|e| format!("cannot write the job's log: {e}"))?;
    let log = Arc::new(Mutex::new(log));

    let exe = std::env::current_exe().map_err(|e| format!("cannot find mauro: {e}"))?;
    let mut child = Command::new(exe);
    child
        .args(command)
        .env(JOB_DIR_ENV, &job.dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // The command's output now goes through a pipe: its progress bars are
    // kept live where they end up on a terminal all the same.
    if std::io::stderr().is_terminal() {
        child.env(maur_o::progress::LIVE_ENV, "1");
    }
    let mut child = match child.spawn() {
        Ok(child) => child,
        Err(e) => {
            let message = format!("cannot start mauro: {e}");
            give_up(&job.dir, &message);
            return Err(message);
        }
    };
    let copies: Vec<JoinHandle<()>> = [
        child
            .stdout
            .take()
            .map(|out| copy(out, std::io::stdout(), Arc::clone(&log))),
        child
            .stderr
            .take()
            .map(|err| copy(err, std::io::stderr(), Arc::clone(&log))),
    ]
    .into_iter()
    .flatten()
    .collect();
    let status = child.wait();
    for copy in copies {
        copy.join().ok();
    }
    let status = status.map_err(|e| format!("lost the run: {e}"))?;
    if !status.success() {
        give_up(&job.dir, &ended(status));
    }
    Ok(match status.code() {
        Some(code) => u8::try_from(code).unwrap_or(2),
        None => 2,
    })
}

/// Copies what `from` gives to `to` and to `log`, as it comes.
fn copy(
    mut from: impl Read + Send + 'static,
    mut to: impl Write + Send + 'static,
    log: Arc<Mutex<File>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buffer = [0u8; 8192];
        loop {
            let read = match from.read(&mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(read) => read,
            };
            to.write_all(&buffer[..read]).ok();
            to.flush().ok();
            if let Ok(mut log) = log.lock() {
                log.write_all(&buffer[..read]).ok();
            }
        }
    })
}

/// How a process which did not succeed ended, in words.
fn ended(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("the run exited with code {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return format!("the run was killed by signal {signal}");
        }
    }
    "the run ended without an exit code".to_string()
}

/// Writes the job down as failed with `message`, unless the run already
/// said how it ended: a run which failed says so itself, and this is for
/// one which could not.
fn give_up(dir: &Path, message: &str) {
    let mut status = Status::read(dir).unwrap_or_default();
    if status.state.ended() {
        return;
    }
    status.state = State::Failed;
    status.message = Some(message.to_string());
    status.updated = Status::default().updated;
    status.write(dir).ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_which_ended_without_a_word_is_written_down_as_failed() {
        let dir = tempfile::tempdir().unwrap();
        give_up(dir.path(), "the run was killed by signal 9");
        let status = Status::read(dir.path()).unwrap();
        assert_eq!(status.state, State::Failed);
        assert_eq!(
            status.message.as_deref(),
            Some("the run was killed by signal 9")
        );

        // One which said how it ended keeps its own word.
        let finished = Status {
            state: State::Finished,
            ..Status::default()
        };
        finished.write(dir.path()).unwrap();
        give_up(dir.path(), "something else");
        assert_eq!(Status::read(dir.path()).unwrap().state, State::Finished);
    }
}
