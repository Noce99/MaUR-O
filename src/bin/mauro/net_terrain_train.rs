//! Trains the terrain network: which pixels of a picture of a map are its
//! terrain? (see [`maur_o::net::terrain`]).
//!
//! ```text
//! mauro net terrain train [OPTIONS] [dataset] [trainings]
//! ```
//!
//! The dataset is the folder OrMaI's `mask-v<N>.zip` unpacks to. The network
//! (`terrain/is_terrain`, a U-Net of five halvings) trains on the maps of
//! `--train-split`, each read `--samples-per-map` times a pass and changed
//! every time by a random recipe, as `mauro net terrain show` draws them (a
//! new sheet, boxes, a course, a description table, turns, a tilt, a crop, a
//! print), at 0.8 to 1.25 times `--long-side`, `--batch-size` samples a
//! step. It is watched on the maps of `--valid-split`, only resized. Where
//! the two splits are the same, its maps are divided by the ground they
//! show, `--valid-share` of it watched.
//!
//! **Training on the test split** (`--train-split test --valid-split test`)
//! makes a first network to propose masks with (`mauro net terrain
//! image-to-mask`), while the training split has none drawn yet: its scores
//! are not an evaluation, and the run says so.
//!
//! The loss is a binary cross-entropy plus `--dice-weight` times a Dice
//! loss; each epoch reports it, the pixel accuracy, the IoU of terrain and
//! of what is not, and their mean. The run keeps the epoch with the lowest
//! validation loss (`best.bpk`) and stops after `--patience` epochs without
//! a lower one (`0` never). It then reads the validation maps with it, and
//! the test maps where it did not train on them: `evaluation.json` (the IoU
//! of terrain, and the share of the masks' borders the answer's runs within
//! 1 mm of paper of), `scores.csv` and `errors/<key>.png`.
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
use maur_o::net::overprint::data::Split;
use maur_o::net::terrain::training::{train, TerrainTrainingConfig};

use crate::net_overprint_show::SplitArg;
use crate::net_train::{device, BACKEND};

#[derive(Parser)]
#[command(
    about = "Trains the terrain network: which pixels of a picture of a map are its terrain?\n\n\
             The dataset is the folder mask-v1.zip unpacks to. Each training map is changed \
             by a new random recipe every time it is read (a new sheet, boxes, a course, a \
             description table, turns, a tilt, a crop, a print). Training on the test split \
             makes a first network to propose masks with, not one to be scored. The best \
             epoch is then scored on the maps it never trained on."
)]
pub struct Args {
    /// The dataset folder: labels.csv, images/, masks/.
    dataset: PathBuf,

    /// The training folder, which holds one timestamped folder per run. Made
    /// if it is not there.
    trainings: PathBuf,

    /// Which GPU to train on, by its index, as for mauro net train. The flex
    /// backend runs on the CPU and ignores it.
    #[arg(long, value_name = "INDEX")]
    gpu: usize,

    /// How many passes.
    #[arg(short = 'e', long, value_name = "COUNT")]
    epochs: usize,

    /// How many samples of each training map one pass is, each changed by
    /// its own recipe.
    #[arg(long, value_name = "COUNT")]
    samples_per_map: usize,

    /// How many samples in one step.
    #[arg(short = 'b', long, value_name = "SAMPLES")]
    batch_size: usize,

    /// The long side a map is read at, in pixels: a training sample's is 0.8
    /// to 1.25 times it.
    #[arg(long, value_name = "PIXELS")]
    long_side: u32,

    /// The peak learning rate: warmed up to, then annealed down from.
    #[arg(short = 'l', long, value_name = "RATE")]
    learning_rate: f64,

    /// AdamW's weight decay. Nought turns it off.
    #[arg(long, value_name = "SHARE")]
    weight_decay: f64,

    /// What the Dice loss counts for against the cross-entropy. Nought
    /// learns from the cross-entropy alone.
    #[arg(long, value_name = "WEIGHT")]
    dice_weight: f32,

    /// The split trained on. The test split makes a first network to propose
    /// masks with, whose scores are not an evaluation.
    #[arg(long, value_name = "SPLIT")]
    train_split: SplitArg,

    /// The split watched while training.
    #[arg(long, value_name = "SPLIT")]
    valid_split: SplitArg,

    /// Where the two splits are the same, the share of its ground (its maps'
    /// groups) watched instead of trained on.
    #[arg(long, value_name = "SHARE")]
    valid_share: f64,

    /// How many epochs without a lower validation loss the run carries on
    /// for before it stops. Nought never stops early.
    #[arg(long, value_name = "EPOCHS")]
    patience: usize,

    /// How many threads make samples ahead of the arithmetic.
    #[arg(short = 'w', long, value_name = "COUNT")]
    workers: usize,

    /// What the samples and the division of a split come out of. The same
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
        (args.samples_per_map, "--samples-per-map"),
        (args.batch_size, "--batch-size"),
    ] {
        if value == 0 {
            return Err(usage(format!(
                "Invalid value for {name}: it must be greater than zero."
            )));
        }
    }
    if args.long_side < 64 {
        return Err(usage(
            "Invalid value for --long-side: it must be at least 64 pixels.".to_string(),
        ));
    }
    if args.learning_rate.is_nan() || args.learning_rate <= 0.0 {
        return Err(usage(
            "Invalid value for --learning-rate: it must be greater than zero.".to_string(),
        ));
    }
    if args.weight_decay.is_nan() || args.weight_decay < 0.0 {
        return Err(usage(
            "Invalid value for --weight-decay: it cannot be negative. Nought turns it off."
                .to_string(),
        ));
    }
    if args.dice_weight.is_nan() || args.dice_weight < 0.0 {
        return Err(usage(
            "Invalid value for --dice-weight: it cannot be negative.".to_string(),
        ));
    }
    if !(args.valid_share > 0.0 && args.valid_share < 1.0) {
        return Err(usage(
            "Invalid value for --valid-share: it is a share, above nought and below one."
                .to_string(),
        ));
    }

    let (train_split, valid_split) = (Split::from(args.train_split), Split::from(args.valid_split));
    let config = TerrainTrainingConfig::new()
        .with_epochs(args.epochs)
        .with_samples_per_map(args.samples_per_map)
        .with_batch_size(args.batch_size)
        .with_long_side(args.long_side)
        .with_workers(args.workers)
        .with_learning_rate(args.learning_rate)
        .with_weight_decay(args.weight_decay)
        .with_dice_weight(args.dice_weight)
        .with_train_split(train_split.as_str().to_string())
        .with_valid_split(valid_split.as_str().to_string())
        .with_valid_share(args.valid_share)
        .with_patience(args.patience)
        .with_seed(args.seed);
    println!(
        "{BACKEND}: the terrain network, trained on the {} split, at a peak rate of {}",
        train_split.as_str(),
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

/// Runs `mauro net terrain train`.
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
