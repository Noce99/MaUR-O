//! Trains the overprint network: is a course printed on this map? (see
//! [`maur_o::net::overprint`]).
//!
//! ```text
//! mauro net overprint train [OPTIONS] [dataset] [trainings]
//! ```
//!
//! The dataset is the folder OrMaI's `overprint-v1.zip` unpacks to, split
//! into train, val and test by the ground the maps show. The network trains
//! on the training maps, whole, and on each clean one again with a course
//! drawn onto it, a new course in a new look every epoch (as `mauro net
//! overprint show` draws them). It answers with a heat map at a sixteenth of
//! the map, pooled into the map's chance by a soft maximum (`--sharpness`);
//! the heat map is learnt from too, where the answer is known: the drawn
//! courses' masks, and nought everywhere on a real clean map.
//!
//! Maps go through whole, in batches of maps of about one size, at most
//! `--batch-size` of them and `--batch-pixels` pixels with their padding; a
//! map larger than `--max-pixels` is scaled down to it. Each training batch is
//! scaled by a factor between `--min-scale` and `--max-scale`, turned and
//! mirrored, its brightness and contrast varied by `--color-jitter`. A real
//! map with a course counts `--course-weight` times in the loss, a cell of a
//! drawn course `--positive-cell-weight` times in the heat map's, which
//! counts `--cell-loss-weight` against the map's.
//!
//! Each epoch reports the loss and, over the real maps, the accuracy at an
//! even chance, the AUC and the average precision. The run keeps the epoch
//! with the lowest validation loss (`best.bpk`) and stops after `--patience`
//! epochs without a lower one (`0` never). It then reads the validation and
//! test maps with it, chooses the threshold which finds `--recall` of the
//! validation courses, and scores the test at it: `evaluation.json`,
//! `scores.csv`, `mistakes.csv` and `mistakes/<key>.png` (the heat map over
//! each test map it got wrong).
//!
//! The backend is the one `mauro` was built with, and `--gpu` picks the GPU,
//! as for `mauro net train`. Started from the terminal interface, a run is
//! detached and reports through `MAURO_JOB_DIR`.
//!
//! Exit codes: 0 success, 1 usage error, 2 the run could not be started or
//! could not finish.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use maur_o::net::monitor::Monitor;
use maur_o::net::overprint::training::{train, OverprintTrainingConfig};

use crate::net_train::{device, BACKEND};

#[derive(Parser)]
#[command(
    about = "Trains the overprint network: is a course printed on this map?\n\n\
             The dataset is the folder overprint-v1.zip unpacks to. The network trains on the \
             training maps, whole, and on each clean one again with a course drawn onto it, new \
             every epoch; it answers with a heat map, pooled into the map's chance. The best \
             epoch is then scored: the threshold chosen on the validation maps, the test maps \
             scored at it, its mistakes written down."
)]
pub struct Args {
    /// The dataset folder: labels.csv, images/, courses.json, own/.
    dataset: PathBuf,

    /// The training folder, which holds one timestamped folder per run. Made
    /// if it is not there.
    trainings: PathBuf,

    /// Which GPU to train on, by its index, as for mauro net train. The flex
    /// backend runs on the CPU and ignores it.
    #[arg(long, value_name = "INDEX")]
    gpu: usize,

    /// How many passes over the training maps.
    #[arg(short = 'e', long, value_name = "COUNT")]
    epochs: usize,

    /// At most this many maps in one step.
    #[arg(short = 'b', long, value_name = "MAPS")]
    batch_size: usize,

    /// At most this many pixels in one step, the padding included: what
    /// decides how much the GPU holds.
    #[arg(long, value_name = "PIXELS")]
    batch_pixels: usize,

    /// A map larger than this many pixels is scaled down to it, in training
    /// and when it is read afterwards.
    #[arg(long, value_name = "PIXELS")]
    max_pixels: usize,

    /// The peak learning rate: warmed up to, then annealed down from.
    #[arg(short = 'l', long, value_name = "RATE")]
    learning_rate: f64,

    /// AdamW's weight decay. Nought turns it off.
    #[arg(long, value_name = "SHARE")]
    weight_decay: f64,

    /// The smallest a training batch is scaled to.
    #[arg(long, value_name = "FACTOR")]
    min_scale: f64,

    /// The largest a training batch is scaled to.
    #[arg(long, value_name = "FACTOR")]
    max_scale: f64,

    /// How far a training map's brightness and contrast are varied, each by
    /// up to this share either way.
    #[arg(long, value_name = "SHARE")]
    color_jitter: f32,

    /// What a real map with a course counts for in the loss, against one for
    /// any other map.
    #[arg(long, value_name = "WEIGHT")]
    course_weight: f32,

    /// What a cell of a drawn course counts for in the heat map's loss,
    /// against one for any other cell.
    #[arg(long, value_name = "WEIGHT")]
    positive_cell_weight: f32,

    /// What the heat map's loss counts for against the map's. Nought learns
    /// from the maps' answers alone.
    #[arg(long, value_name = "WEIGHT")]
    cell_loss_weight: f32,

    /// How close pooling the heat map is to its maximum: near nought a mean,
    /// large the maximum.
    #[arg(long, value_name = "SHARPNESS")]
    sharpness: f64,

    /// The share of the validation maps' courses the threshold is chosen to
    /// find.
    #[arg(long, value_name = "SHARE")]
    recall: f64,

    /// How many epochs without a lower validation loss the run carries on
    /// for before it stops. Nought never stops early.
    #[arg(long, value_name = "EPOCHS")]
    patience: usize,

    /// How many threads read maps and draw courses ahead of the arithmetic.
    #[arg(short = 'w', long, value_name = "COUNT")]
    workers: usize,

    /// What the courses, the looks and the variations come out of. The same
    /// seed gives the same run.
    #[arg(short = 's', long)]
    seed: u64,

    /// Show a live terminal dashboard of the metrics in place of the plain,
    /// scrolling log.
    #[arg(long)]
    dashboard: bool,
}

/// A usage error.
fn usage(message: String) -> (ExitCode, String) {
    (ExitCode::from(1), format!("Error: {message}"))
}

fn run(args: Args) -> Result<(), (ExitCode, String)> {
    for (value, name) in [
        (args.epochs, "--epochs"),
        (args.batch_size, "--batch-size"),
        (args.batch_pixels, "--batch-pixels"),
        (args.max_pixels, "--max-pixels"),
    ] {
        if value == 0 {
            return Err(usage(format!(
                "Invalid value for {name}: it must be greater than zero."
            )));
        }
    }
    for (value, name) in [
        (args.learning_rate, "--learning-rate"),
        (args.min_scale, "--min-scale"),
        (args.max_scale, "--max-scale"),
        (args.sharpness, "--sharpness"),
    ] {
        if value.is_nan() || value <= 0.0 {
            return Err(usage(format!(
                "Invalid value for {name}: it must be greater than zero."
            )));
        }
    }
    if args.min_scale > args.max_scale {
        return Err(usage(
            "Invalid value for --min-scale: it is larger than --max-scale.".to_string(),
        ));
    }
    if !(args.recall > 0.0 && args.recall <= 1.0) {
        return Err(usage(
            "Invalid value for --recall: it is a share, above nought and at most one.".to_string(),
        ));
    }
    if !(0.0..1.0).contains(&args.color_jitter) {
        return Err(usage(
            "Invalid value for --color-jitter: it must be at least nought and below one."
                .to_string(),
        ));
    }
    for (value, name) in [
        (args.course_weight, "--course-weight"),
        (args.positive_cell_weight, "--positive-cell-weight"),
        (args.cell_loss_weight, "--cell-loss-weight"),
    ] {
        if value.is_nan() || value < 0.0 {
            return Err(usage(format!(
                "Invalid value for {name}: it cannot be negative."
            )));
        }
    }
    if args.weight_decay.is_nan() || args.weight_decay < 0.0 {
        return Err(usage(
            "Invalid value for --weight-decay: it cannot be negative. Nought turns it off."
                .to_string(),
        ));
    }

    let config = OverprintTrainingConfig::new()
        .with_epochs(args.epochs)
        .with_batch_size(args.batch_size)
        .with_batch_pixels(args.batch_pixels)
        .with_max_pixels(args.max_pixels)
        .with_workers(args.workers)
        .with_learning_rate(args.learning_rate)
        .with_weight_decay(args.weight_decay)
        .with_min_scale(args.min_scale)
        .with_max_scale(args.max_scale)
        .with_color_jitter(args.color_jitter)
        .with_course_weight(args.course_weight)
        .with_positive_cell_weight(args.positive_cell_weight)
        .with_cell_loss_weight(args.cell_loss_weight)
        .with_sharpness(args.sharpness)
        .with_recall(args.recall)
        .with_patience(args.patience)
        .with_seed(args.seed);
    println!(
        "{BACKEND}: the overprint network, at a peak rate of {}",
        args.learning_rate
    );

    let monitor = Monitor::from_env();
    let result = train(
        &args.dataset,
        &args.trainings,
        config,
        device(args.gpu),
        args.dashboard,
        monitor.clone(),
    )
    .map(|_| ());
    if let Some(monitor) = &monitor {
        monitor.end(&result);
    }
    result.map_err(|e| (ExitCode::from(2), format!("Error: {e}")))
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the run could not be started or could not finish",
        _ => return None,
    })
}

/// Runs `mauro net overprint train`.
pub fn main(args: Args) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::from(0),
        Err((code, message)) => {
            if !message.is_empty() {
                eprintln!("{message}");
            }
            crate::net_train::report_refusal(&message);
            code
        }
    }
}
