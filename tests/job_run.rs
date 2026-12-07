//! `mauro job run`: what it refuses, and the job folder it leaves for a run
//! which fails. A run which trains to the end through it is in
//! `tests/net_photo_train.rs`, beside the dataset it needs.

mod common;

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use predicates::str::contains;

/// `mauro`, keeping its job folders under `jobs`.
fn mauro(jobs: &Path) -> Command {
    let mut command = common::mauro().unwrap();
    command.env("MAURO_JOBS_DIR", jobs);
    command
}

/// The one job folder under `jobs`.
fn job_of(jobs: &Path) -> PathBuf {
    let folders: Vec<PathBuf> = std::fs::read_dir(jobs)
        .expect("the jobs folder")
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(folders.len(), 1, "{folders:?}");
    folders[0].clone()
}

#[test]
fn no_command_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    mauro(dir.path()).args(["job", "run"]).assert().code(1);
}

#[test]
fn only_a_training_runs_as_a_job_and_nothing_is_made_for_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = dir.path().join("jobs");
    mauro(&jobs)
        .args(["job", "run", "render", "map.omap"])
        .assert()
        .code(1)
        .stderr(contains("only a training"));
    mauro(&jobs)
        .args(["job", "run", "--", "net", "train", "--no-such-option"])
        .assert()
        .code(1)
        .stderr(contains("--no-such-option"));
    assert!(!jobs.exists());
}

#[test]
fn a_run_which_fails_leaves_a_job_saying_so_with_its_output() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = dir.path().join("jobs");
    let missing = dir.path().join("no-photos-here");
    mauro(&jobs)
        .env("SLURM_JOB_ID", "4711")
        .args(["job", "run", "--", "net", "photo", "train"])
        .arg(&missing)
        .arg(dir.path().join("trainings"))
        .assert()
        .code(2)
        // The run's own words still reach the caller (a batch job's log).
        .stderr(contains("no-photos-here"));

    let job = job_of(&jobs);
    let description = std::fs::read_to_string(job.join("job")).unwrap();
    assert!(description.contains("kind=Training\n"), "{description}");
    assert!(
        description.contains("command=mauro net photo train "),
        "{description}"
    );
    assert!(description.contains("slurm=4711\n"), "{description}");
    let parameters = std::fs::read_to_string(job.join("parameters")).unwrap();
    assert!(parameters.starts_with("given\t<dataset>\t"), "{parameters}");
    let status = std::fs::read_to_string(job.join("status")).unwrap();
    assert!(status.contains("state=failed\n"), "{status}");
    let log = std::fs::read_to_string(job.join("output.log")).unwrap();
    assert!(log.contains("no-photos-here"), "{log}");
}
