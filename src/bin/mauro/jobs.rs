//! Jobs that outlive the interface: started detached, found again by whoever
//! opens the interface next.
//!
//! A long job — a training, or a server — is not run on the job screen like
//! the rest: it is `mauro` started as a process of its own, in a group of its
//! own and with its output going to a file, the way a shell's trailing `&`
//! would, so closing the interface (or the terminal) leaves it running. What
//! ties the interface to it afterwards is a folder per job under
//! [`root`]:
//!
//! ```text
//! job         what was started: `kind=`, `command=`, `started=`, and where
//!             it is known `host=` (the machine it runs on) and `slurm=`
//!             (the Slurm job it runs in)
//! parameters  every option it was started with, given or defaulted, as of
//!             then: `given|default|unset`, the name and the value, a tab
//!             apart, one per line
//! output.log  what the process printed, both streams
//! status, losses, control
//!             the run's side of [`maur_o::net::monitor`]
//! ```
//!
//! The interface never needs the process itself, only those files, which is
//! why it cannot tell a run from another session's from its own — nor from
//! one started somewhere else entirely: `mauro job run` ([`crate::job_run`])
//! makes the same folder for a command it runs in the foreground, in a batch
//! script on a cluster's node say, and with the folder on a file system the
//! nodes share (a home directory usually is) the interface watches that run
//! from the login node as it would one of its own.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use maur_o::net::monitor::{Control, State, Status, JOB_DIR_ENV};

use crate::defaults::{Parameter, Source};

/// The file in a job's folder its parameters are written to.
const PARAMETERS_FILE: &str = "parameters";

/// What kind of job this is, which is the tab it is listed under.
pub const TRAINING: &str = "Training";

/// A server, which serves until it is stopped (`mauro net web`).
pub const SERVER: &str = "Server";

/// Every kind of job there is, in the order the tabs show them.
pub const KINDS: [&str; 2] = [TRAINING, SERVER];

/// Where the job folders live: the platform's state directory, or the
/// temporary one where there is none.
pub fn root() -> PathBuf {
    let base = std::env::var_os("MAURO_JOBS_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            if cfg!(windows) {
                std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("mauro"))
            } else {
                std::env::var_os("XDG_STATE_HOME")
                    .map(|p| PathBuf::from(p).join("mauro"))
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .map(|h| PathBuf::from(h).join(".local/state/mauro"))
                    })
            }
        })
        .unwrap_or_else(|| std::env::temp_dir().join("mauro"));
    if base.ends_with("jobs") {
        base
    } else {
        base.join("jobs")
    }
}

/// A job, as its folder describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    /// The folder's name: when it was started.
    pub id: String,
    /// Which tab it belongs under.
    pub kind: String,
    /// The command line it was started with.
    pub command: String,
    /// The machine it runs on, where it was written down.
    pub host: Option<String>,
    /// The Slurm job it runs in, if it does.
    pub slurm: Option<String>,
    /// Its folder.
    pub dir: PathBuf,
}

/// Where a job is, as far as an outsider can tell.
#[derive(Clone, Debug, PartialEq)]
pub enum Health {
    /// Heard from lately, in this state.
    Alive(State),
    /// Ended, in this state.
    Over(State),
    /// Not over and not heard from: the process died without a word, or the
    /// machine went down under it.
    Lost,
    /// Started, and has not reported yet.
    Waiting,
}

impl Job {
    /// The options it was started with, where it wrote them down (a job
    /// started before they were has none).
    pub fn parameters(&self) -> Option<Vec<Parameter>> {
        fs::read_to_string(self.dir.join(PARAMETERS_FILE))
            .ok()
            .map(|text| read_parameters(&text))
    }

    /// What the job last said of itself.
    pub fn status(&self) -> Option<Status> {
        Status::read(&self.dir)
    }

    /// Whether it is going, done, or gone.
    pub fn health(&self) -> Health {
        match self.status() {
            None => {
                if age(&self.dir).is_some_and(|secs| secs > 20) {
                    Health::Lost
                } else {
                    Health::Waiting
                }
            }
            Some(status) if status.state.ended() => Health::Over(status.state),
            Some(status) if status.alive() => Health::Alive(status.state),
            Some(_) => Health::Lost,
        }
    }

    /// A name to list it by: the run's folder name where it has one, a
    /// server's command line.
    pub fn title(&self) -> String {
        if self.kind == SERVER {
            return self
                .command
                .strip_prefix("mauro ")
                .unwrap_or(&self.command)
                .to_string();
        }
        self.status()
            .and_then(|s| s.run)
            .and_then(|run| run.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| self.id.clone())
    }

    /// Asks the job to pause, carry on or stop.
    pub fn ask(&self, control: Control) -> std::io::Result<()> {
        control.send(&self.dir)
    }

    /// The tail of what the process printed, for a failure to be explained by.
    pub fn output_tail(&self, lines: usize) -> Vec<String> {
        let text = fs::read_to_string(self.dir.join("output.log")).unwrap_or_default();
        let all: Vec<&str> = text.lines().collect();
        all[all.len().saturating_sub(lines)..]
            .iter()
            .map(|l| l.to_string())
            .collect()
    }

    /// Forgets a job which is over: its folder goes, the run's own folder
    /// (the weights, the metrics) does not.
    pub fn forget(&self) -> std::io::Result<()> {
        if matches!(self.health(), Health::Alive(_) | Health::Waiting) {
            return Ok(());
        }
        fs::remove_dir_all(&self.dir)
    }
}

/// Seconds since `path` was last changed.
fn age(path: &Path) -> Option<u64> {
    let modified = fs::metadata(path).ok()?.modified().ok()?;
    SystemTime::now()
        .duration_since(modified)
        .ok()
        .map(|d| d.as_secs())
}

/// Every job there is, newest first.
pub fn list() -> Vec<Job> {
    let Ok(entries) = fs::read_dir(root()) else {
        return Vec::new();
    };
    let mut jobs: Vec<Job> = entries
        .flatten()
        .filter_map(|entry| read(&entry.path()))
        .collect();
    jobs.sort_by(|a, b| b.id.cmp(&a.id));
    jobs
}

/// The job in `dir`, if it holds one.
fn read(dir: &Path) -> Option<Job> {
    let text = fs::read_to_string(dir.join("job")).ok()?;
    let field = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
            .map(str::to_string)
    };
    Some(Job {
        id: dir.file_name()?.to_string_lossy().into_owned(),
        kind: field("kind")?,
        command: field("command")?,
        host: field("host"),
        slurm: field("slurm"),
        dir: dir.to_path_buf(),
    })
}

/// `parameters` as [`PARAMETERS_FILE`] holds them.
fn write_parameters(parameters: &[Parameter]) -> String {
    parameters
        .iter()
        .map(|p| {
            let given = match p.source {
                Source::CommandLine => "given",
                Source::Default => "default",
                Source::Unset => "unset",
            };
            format!("{given}\t{}\t{}\n", p.name, p.value)
        })
        .collect()
}

/// What [`write_parameters`] wrote.
fn read_parameters(text: &str) -> Vec<Parameter> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.splitn(3, '\t');
            let given = match fields.next()? {
                "given" => Source::CommandLine,
                "default" => Source::Default,
                _ => Source::Unset,
            };
            Some(Parameter {
                name: fields.next()?.to_string(),
                value: fields.next().unwrap_or("").to_string(),
                source: given,
            })
        })
        .collect()
}

/// The kind of job `args` (a `mauro` command line, without `mauro`) is,
/// if it is one which runs as a job rather than on the job screen: what the
/// terminal interface's screen for it says (`Tool::background`), for
/// `mauro job run` to agree with.
pub fn kind_of(args: &[String]) -> Option<&'static str> {
    let words: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .take_while(|a| !a.starts_with('-'))
        .collect();
    match words.as_slice() {
        ["net", "train", ..]
        | ["net", "photo", "train", ..]
        | ["net", "overprint", "train", ..]
        | ["net", "terrain", "train", ..] => Some(TRAINING),
        ["net", "web", ..] => Some(SERVER),
        _ => None,
    }
}

/// Makes the folder of a new job of `kind`, which is to run `mauro` with
/// `args`: its description and its parameters, with no process behind it
/// yet. The job's own process is to be started with [`JOB_DIR_ENV`] naming
/// the folder, and its output going to `output.log` in it.
pub fn create(kind: &str, args: &[String]) -> Result<Job, String> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let id = format!("{secs:012}-{nanos:09}");
    let dir = root().join(&id);
    fs::create_dir_all(&dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let command = command_line(args);
    let mut description = format!("kind={kind}\ncommand={command}\nstarted={secs}\n");
    if let Some(host) = maur_o::net::monitor::hostname() {
        description.push_str(&format!("host={host}\n"));
    }
    if let Some(slurm) = std::env::var("SLURM_JOB_ID").ok().filter(|s| !s.is_empty()) {
        description.push_str(&format!("slurm={slurm}\n"));
    }
    let written = fs::write(dir.join("job"), description)
        .map_err(|e| format!("cannot write the job's description: {e}"))
        // Written now, since a default may change before the job is looked at.
        .and_then(|()| match crate::defaults::parameters(args) {
            Ok(parameters) => fs::write(dir.join(PARAMETERS_FILE), write_parameters(&parameters))
                .map_err(|e| format!("cannot write the job's parameters: {e}")),
            Err(_) => Ok(()),
        });
    if let Err(e) = written {
        fs::remove_dir_all(&dir).ok();
        return Err(e);
    }
    read(&dir).ok_or_else(|| "the job's folder is unreadable".to_string())
}

/// Starts `mauro` with `args` as a job of `kind`, detached.
pub fn start(kind: &str, args: &[String]) -> Result<Job, String> {
    let job = create(kind, args)?;
    let dir = job.dir.clone();
    let log = fs::File::create(dir.join("output.log"))
        .map_err(|e| format!("cannot write the job's log: {e}"))?;
    let log_err = log
        .try_clone()
        .map_err(|e| format!("cannot write the job's log: {e}"))?;
    let exe = std::env::current_exe().map_err(|e| format!("cannot find mauro: {e}"))?;
    let mut child = Command::new(exe);
    child
        .args(args)
        .env(JOB_DIR_ENV, &dir)
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err);
    detach(&mut child);
    let spawned = child.spawn();
    match spawned {
        // Not waited for: the job is not this process's to reap, and the
        // handle going away does not touch the process.
        Ok(_) => Ok(job),
        Err(e) => {
            fs::remove_dir_all(&dir).ok();
            Err(format!("cannot start mauro: {e}"))
        }
    }
}

/// `args` as a `mauro` command line, quoted where a shell would need it.
pub fn command_line(args: &[String]) -> String {
    let mut line = String::from("mauro");
    for arg in args {
        line.push(' ');
        let plain = !arg.is_empty()
            && arg
                .chars()
                .all(|c| c.is_alphanumeric() || "-_./,:=+@%".contains(c));
        if plain {
            line.push_str(arg);
        } else {
            line.push('\'');
            line.push_str(&arg.replace('\'', r"'\''"));
            line.push('\'');
        }
    }
    line
}

/// Puts the child out of the reach of this terminal: its own process group
/// on unix, so that a Ctrl-C or a hang-up aimed at the interface misses it,
/// and no console of its own on Windows.
fn detach(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_folder_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("000000000001-000000000");
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("job"),
            "kind=Training\ncommand=mauro net train data\nstarted=1\nhost=node7\nslurm=42\n",
        )
        .unwrap();
        let job = read(&folder).unwrap();
        assert_eq!(job.kind, TRAINING);
        assert_eq!(job.command, "mauro net train data");
        assert_eq!(job.host.as_deref(), Some("node7"));
        assert_eq!(job.slurm.as_deref(), Some("42"));
        assert_eq!(job.health(), Health::Waiting);
        assert!(read(dir.path()).is_none());
        assert_eq!(job.parameters(), None, "started before they were written");
    }

    #[test]
    fn command_lines_quote_what_needs_it() {
        let args = ["render", "my map.omap", "-r", "3", "it's.png"].map(String::from);
        assert_eq!(
            command_line(&args),
            r"mauro render 'my map.omap' -r 3 'it'\''s.png'"
        );
    }

    #[test]
    fn a_training_is_a_job_and_the_rest_are_not() {
        let kind = |line: &str| kind_of(&line.split(' ').map(str::to_string).collect::<Vec<_>>());
        assert_eq!(kind("net train data"), Some(TRAINING));
        assert_eq!(
            kind("net photo train --gpu 0 photos trainings"),
            Some(TRAINING)
        );
        assert_eq!(
            kind("net overprint train dataset trainings"),
            Some(TRAINING)
        );
        assert_eq!(kind("net terrain train dataset trainings"), Some(TRAINING));
        assert_eq!(kind("net overprint show dataset"), None);
        assert_eq!(kind("net terrain image-to-mask run out maps"), None);
        assert_eq!(kind("net web --port 8765"), Some(SERVER));
        assert_eq!(kind("net --help"), None);
        assert_eq!(kind("net dataset a.omap out"), None);
        assert_eq!(kind("render map.omap"), None);
        assert_eq!(kind("job run net train data"), None);
    }

    #[test]
    fn the_parameters_read_back_as_written() {
        let args: Vec<String> = ["net", "train", "my data", "--crop", "128"]
            .map(str::to_string)
            .to_vec();
        let parameters = crate::defaults::parameters(&args).unwrap();
        let text = write_parameters(&parameters);
        assert!(text.starts_with("given\t<dataset>\tmy data\n"), "{text}");
        assert_eq!(read_parameters(&text), parameters);
    }
}
