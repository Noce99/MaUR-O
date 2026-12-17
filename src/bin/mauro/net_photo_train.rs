//! Trains a network to read aerial photos into a simplified map: a U-Net
//! whose encoder is a ResNet pretrained on ImageNet, answering for every
//! pixel which of a dataset's classes of ground it is (see
//! [`maur_o::net::photo`]).
//!
//! ```text
//! mauro net photo train [OPTIONS] <dataset> [trainings]
//! ```
//!
//! The dataset is a folder of frames, one folder each (`00001/`, …), each
//! holding its photos (those `metadata.json` lists in `photos[]`, as
//! `foto-<source>.jpg`, or one `foto.jpg`), the classes of its pixels
//! (`classi.png`, or `classi-<id>.png` — `--labels <id>` picks which where a
//! frame has several), optionally OpenStreetMap's idea of the same classes
//! (`osm-classi.png`), and `metadata.json`, which says where the frame is.
//! Beside them,
//! `classes.json` names the classes; `--classes <file>` gives it for a folder
//! which has none, and without either the classes are numbered. A folder
//! still being written is read as far as it is finished.
//!
//! The frames are split into a training and a validation half **by place**:
//! the ground is cut into squares of `--split-block` metres, `--valid-share`
//! of the frames go to validation square by square, and a frame whose
//! ground reaches into a square of the other half is left out of both. Frames
//! drawn at random over the same ground overlap, so a split of the frames
//! themselves would validate on ground the run trained on.
//!
//! The encoder starts from `--backbone-weights`, the ImageNet weights of the
//! `--backbone` (ResNet-34 by default, or ResNet-18) as a `.safetensors`,
//! such as timm's:
//!
//! ```bash
//! curl -L -o resnet34.safetensors \
//!     https://huggingface.co/timm/resnet34.a1_in1k/resolve/main/model.safetensors
//! mauro net photo train --backbone-weights resnet34.safetensors dataset trainings
//! ```
//!
//! Without it the encoder starts from random weights, which works and reads
//! photos far worse. It learns at `--encoder-lr-share` of the decoder's
//! `--learning-rate`. The loss is a cross-entropy with each class weighted
//! by how rare it is in the training half; each epoch reports the loss, the
//! pixel accuracy, the mean IoU and the IoU of every class. The training
//! photos are varied in brightness, contrast and saturation by up to
//! `--color-jitter`, blurred with a chance of `--blur-chance`, and mirrored
//! half the time unless `--no-flip`; `--crop` trains on random squares of the
//! frames instead of whole ones.
//!
//! Each epoch reads one photo of each frame, drawn anew (`--photo-sources`
//! keeps only some sources, `--source-weight <source>=<w>` draws a source
//! more or less often than the others); validation always reads the same
//! one.
//!
//! Where the frames have OpenStreetMap's classes the network reads them too
//! (`--no-osm` not to), through a branch of its own added to the photo's
//! features at every size. So that it does not just copy them, a training
//! sample has OpenStreetMap off with `--osm-dropout`, else its photo off with
//! `--photo-dropout` (never both), and OpenStreetMap is spoilt with
//! `--osm-corruption` (a class erased, holes, edges eaten into or grown, the
//! grid moved by up to `--osm-shift` pixels). Validation reads every frame
//! three times — both inputs, the photo alone, OpenStreetMap alone — and
//! reports each mode's loss and IoUs apart (`[photo] Mean IoU`, …); before
//! the run, `osm_baseline.json` scores OpenStreetMap copied as it is.
//!
//! `--warm-start <run>` starts from another run's best weights instead of
//! `--backbone-weights`: one whose backbone, full resolution branch, decoder,
//! pyramid pooling and classes are this run's (else a usage error), given a
//! new OpenStreetMap branch, which changes nothing it answers until it
//! learns, where it had none.
//!
//! The run folder is laid out as `mauro net train`'s is: `training.json`,
//! `architecture.txt`, `classes.json`, `checkpoint/`, `train/` and `valid/`
//! with every epoch's metrics, `experiment.log`, and `best.bpk`, the weights
//! of the epoch with the lowest validation loss; `scores_by_source.csv`, that
//! epoch's scores on every validation photo by photo source and mode; and
//! `osm_baseline.json` where it reads OpenStreetMap. A run stops early after
//! `--patience` epochs without a lower one (`0` never).
//!
//! The backend is the one `mauro` was built with, and `--gpu` picks the GPU,
//! as for `mauro net train`. Started from the terminal interface, a run is
//! detached and reports through `MAURO_JOB_DIR`.
//!
//! Exit codes: 0 success, 1 usage error, 2 the run could not be started or
//! could not finish.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};

use maur_o::net::monitor::Monitor;
use maur_o::net::photo::data::{dataset_has_osm, PhotoClasses, SourceWeights, CLASSES_FILE};
use maur_o::net::photo::resnet::{Backbone, REDUCTIONS};
use maur_o::net::photo::training::{train, warm_start_problem, PhotoTrainingConfig};

use crate::net_train::{device, BACKEND};

/// Which ResNet the encoder is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum BackboneArg {
    /// ResNet-34: 21 million weights, the default.
    Resnet34,
    /// ResNet-18: 11 million, for a smaller GPU or a quicker run.
    Resnet18,
}

impl From<BackboneArg> for Backbone {
    fn from(arg: BackboneArg) -> Backbone {
        match arg {
            BackboneArg::Resnet34 => Backbone::ResNet34,
            BackboneArg::Resnet18 => Backbone::ResNet18,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "train",
    version,
    about = "Trains a network to read aerial photos into a simplified map: a U-Net on a ResNet \
             pretrained on ImageNet, a class of ground for every pixel.\n\n\
             The dataset is a folder of frames (their photos, classi.png or classi-<id>.png, \
             optionally osm-classi.png, metadata.json in each) and a classes.json naming the \
             classes. It is split into a training and a validation half by place, so that no \
             ground is in both. Where the frames have OpenStreetMap's classes the network reads \
             them beside the photo, and is trained to read either alone too."
)]
pub struct Args {
    /// The dataset folder: a folder per frame, and classes.json.
    dataset: PathBuf,

    /// The training folder, which holds one timestamped folder per run. Made
    /// if it is not there.
    trainings: PathBuf,

    /// Which GPU to train on, by its index, as for mauro net train. The flex
    /// backend runs on the CPU and ignores it.
    #[arg(long, value_name = "INDEX")]
    gpu: usize,

    /// What the classes are, for a dataset folder with no classes.json in
    /// it. Without either, the classes are numbered, as many as the labels
    /// use.
    #[arg(long, value_name = "FILE")]
    classes: Option<PathBuf>,

    /// Which set of classes to train on, where the frames keep several side
    /// by side: the `<id>` of their `classi-<id>.png`. Needed only then.
    #[arg(long, value_name = "ID")]
    labels: Option<String>,

    /// Which ResNet the encoder is.
    #[arg(long, value_enum)]
    backbone: BackboneArg,

    /// The ImageNet weights the encoder starts from: a .safetensors of a
    /// ResNet of --backbone's depth, such as timm's resnet34.a1_in1k from
    /// Hugging Face. Without it the encoder starts from random weights,
    /// which reads photos far worse.
    #[arg(long, value_name = "FILE")]
    backbone_weights: Option<PathBuf>,

    /// The width of the full resolution branch, which keeps what the
    /// encoder's first halvings lose: footpaths, streams, narrow roads.
    #[arg(long, value_name = "CHANNELS")]
    full_channels: usize,

    /// How many passes over the training half.
    #[arg(short = 'e', long, value_name = "COUNT")]
    epochs: usize,

    /// How many photos in one step.
    #[arg(short = 'b', long, value_name = "PHOTOS")]
    batch_size: usize,

    /// Train on a random square of this many pixels out of each frame
    /// instead of the whole frame. Must divide by 32. Validation is always on
    /// whole frames.
    #[arg(short = 'c', long, value_name = "PIXELS")]
    crop: Option<usize>,

    /// The decoder's learning rate at its peak: warmed up to, then annealed
    /// down from.
    #[arg(short = 'l', long, value_name = "RATE")]
    learning_rate: f64,

    /// The encoder's learning rate as a share of the decoder's. Pretrained,
    /// it wants to move less than the decoder does.
    #[arg(long, value_name = "SHARE")]
    encoder_lr_share: f64,

    /// AdamW's weight decay. Nought turns it off.
    #[arg(long, value_name = "SHARE")]
    weight_decay: f64,

    /// The side of the squares the ground is cut into for the split, in
    /// metres. Larger squares lose fewer frames at their borders and give a
    /// coarser split.
    #[arg(long, value_name = "METRES")]
    split_block: f64,

    /// The share of the frames kept for validation.
    #[arg(long, value_name = "SHARE")]
    valid_share: f64,

    /// How far brightness, contrast and saturation of a training photo are
    /// varied, each by up to this share either way. Nought leaves them be.
    #[arg(long, value_name = "SHARE")]
    color_jitter: f32,

    /// How often a training photo is blurred, from nought to one.
    #[arg(long, value_name = "CHANCE")]
    blur_chance: f64,

    /// Do not mirror half the training photos.
    #[arg(long)]
    no_flip: bool,

    /// How many epochs without a lower validation loss the run carries on
    /// for before it stops. Nought never stops early.
    #[arg(long, value_name = "EPOCHS")]
    patience: usize,

    /// How many threads read and vary photos ahead of the arithmetic.
    #[arg(short = 'w', long, value_name = "COUNT")]
    workers: usize,

    /// What the split, the crops and the variations come out of. The same
    /// seed gives the same run.
    #[arg(short = 's', long)]
    seed: u64,

    /// Do not read OpenStreetMap's classes (osm-classi.png) beside the
    /// photos, where the frames have them: train on the photos alone.
    #[arg(long)]
    no_osm: bool,

    /// The chance a training sample has OpenStreetMap switched off, so that
    /// the network learns to read the photo alone.
    #[arg(long, value_name = "CHANCE")]
    osm_dropout: f64,

    /// The chance a training sample which keeps OpenStreetMap has its photo
    /// switched off, so that the network learns to read OpenStreetMap alone.
    /// A sample never has both off.
    #[arg(long, value_name = "CHANCE")]
    photo_dropout: f64,

    /// The chance a training sample which keeps OpenStreetMap has it
    /// spoilt: a class erased, holes cut, a class's edges eaten into or
    /// grown, the grid moved.
    #[arg(long, value_name = "CHANCE")]
    osm_corruption: f64,

    /// The most OpenStreetMap is moved by in spoiling it, pixels on each
    /// axis. Nought never moves it.
    #[arg(long, value_name = "PIXELS")]
    osm_shift: usize,

    /// Read only the photos of these sources, e.g. google,it-bologna-2026
    /// (as metadata.json names them). Frames with none of them are left out.
    #[arg(long, value_delimiter = ',', value_name = "SOURCES")]
    photo_sources: Vec<String>,

    /// How often a source's photos are drawn against a frame's others,
    /// which weigh one: e.g. google=0.5. A list, or given several times.
    #[arg(long, value_delimiter = ',', value_name = "SOURCE=WEIGHT")]
    source_weight: Vec<String>,

    /// Start from the best weights of this run instead of
    /// --backbone-weights. Its backbone, full resolution branch, decoder,
    /// pyramid pooling and classes must be this run's; a run without an
    /// OpenStreetMap branch is given a new one, which changes nothing until it
    /// learns.
    #[arg(long, value_name = "RUN")]
    warm_start: Option<PathBuf>,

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
        (args.full_channels, "--full-channels"),
    ] {
        if value == 0 {
            return Err(usage(format!(
                "Invalid value for {name}: it must be greater than zero."
            )));
        }
    }
    if let Some(crop) = args.crop {
        if crop == 0 || !crop.is_multiple_of(1 << REDUCTIONS) {
            return Err(usage(format!(
                "Invalid value for --crop: {crop} does not divide by {}, which is what the \
                 encoder halves the picture by.",
                1 << REDUCTIONS
            )));
        }
    }
    for (value, name) in [
        (args.learning_rate, "--learning-rate"),
        (args.encoder_lr_share, "--encoder-lr-share"),
        (args.split_block, "--split-block"),
    ] {
        if value.is_nan() || value <= 0.0 {
            return Err(usage(format!(
                "Invalid value for {name}: it must be greater than zero."
            )));
        }
    }
    if !(args.valid_share > 0.0 && args.valid_share < 1.0) {
        return Err(usage(
            "Invalid value for --valid-share: it must be above zero and below one.".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&args.blur_chance) {
        return Err(usage(
            "Invalid value for --blur-chance: it is a chance, from nought to one.".to_string(),
        ));
    }
    if !(0.0..1.0).contains(&args.color_jitter) {
        return Err(usage(
            "Invalid value for --color-jitter: it must be at least nought and below one."
                .to_string(),
        ));
    }
    for (value, name) in [
        (args.osm_dropout, "--osm-dropout"),
        (args.photo_dropout, "--photo-dropout"),
        (args.osm_corruption, "--osm-corruption"),
    ] {
        if !(0.0..=1.0).contains(&value) {
            return Err(usage(format!(
                "Invalid value for {name}: it is a chance, from nought to one."
            )));
        }
    }
    let mut source_weights = SourceWeights::default();
    for text in &args.source_weight {
        let (source, weight) = SourceWeights::parse_one(text)
            .map_err(|e| usage(format!("Invalid value for --source-weight: {e}.")))?;
        source_weights.0.insert(source, weight);
    }
    if args.weight_decay.is_nan() || args.weight_decay < 0.0 {
        return Err(usage(
            "Invalid value for --weight-decay: it cannot be negative. Nought turns it off."
                .to_string(),
        ));
    }

    let backbone = Backbone::from(args.backbone);
    let config = PhotoTrainingConfig::new()
        .with_backbone(backbone)
        .with_backbone_weights(args.backbone_weights)
        .with_full_channels(args.full_channels)
        .with_labels(args.labels)
        .with_epochs(args.epochs)
        .with_batch_size(args.batch_size)
        .with_workers(args.workers)
        .with_learning_rate(args.learning_rate)
        .with_encoder_lr_share(args.encoder_lr_share)
        .with_weight_decay(args.weight_decay)
        .with_crop(args.crop)
        .with_split_block(args.split_block)
        .with_valid_share(args.valid_share)
        .with_color_jitter(args.color_jitter)
        .with_blur_chance(args.blur_chance)
        .with_flip(!args.no_flip)
        .with_patience(args.patience)
        .with_seed(args.seed)
        .with_osm(!args.no_osm && dataset_has_osm(&args.dataset))
        .with_osm_dropout(args.osm_dropout)
        .with_photo_dropout(args.photo_dropout)
        .with_osm_corruption(args.osm_corruption)
        .with_osm_shift(args.osm_shift)
        .with_photo_sources(args.photo_sources)
        .with_source_weights(source_weights.0)
        .with_warm_start(args.warm_start);
    if let Some(warm) = &config.warm_start {
        // What can be told before the dataset is read: the network's shape,
        // and the classes where the dataset names them.
        let named = args
            .classes
            .clone()
            .or_else(|| Some(args.dataset.join(CLASSES_FILE)).filter(|f| f.is_file()));
        let classes = match named {
            Some(file) => Some(PhotoClasses::read(&file).map_err(usage)?),
            None => None,
        };
        warm_start_problem(warm, &config, classes.as_ref()).map_err(usage)?;
    }
    println!(
        "{BACKEND}: a U-Net on a {} encoder, the decoder at a peak rate of {} and the encoder at \
         {} of it",
        backbone.name(),
        args.learning_rate,
        args.encoder_lr_share,
    );

    let monitor = Monitor::from_env();
    let result = train(
        &args.dataset,
        &args.trainings,
        config,
        args.classes.as_deref(),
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

/// Runs `mauro net photo train`.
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
