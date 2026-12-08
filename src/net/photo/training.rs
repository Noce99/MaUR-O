//! What the photo network is scored on, and the loop which trains it.
//!
//! # The loss
//!
//! A cross-entropy over the classes, each pixel weighted by its class
//! ([`crate::net::photo::data::class_weights`], median frequency balancing
//! over the training half) and the pixels to ignore weighing nothing: the
//! sum of the weighted losses over the sum of the weights, as PyTorch's
//! weighted cross-entropy has it, so a batch heavy in a rare class is not a
//! larger step than one which is not.
//!
//! # What is reported
//!
//! The counting happens on the device and what crosses to the metrics is a
//! handful of numbers a step (see [`PhotoOutput`]):
//!
//! * **Loss**;
//! * **Pixel accuracy** — the share of the pixels to learn from given the
//!   right class. Dominated by the commonest classes, so read it beside
//!   the IoUs;
//! * **Mean IoU** — the intersection over union of each class, averaged
//!   over the classes: of the pixels which either the network or the label
//!   put in the class, the share both did. The figure segmentation is
//!   usually judged by, and one a network which answers "open land"
//!   everywhere scores low on however common open land is;
//! * **IoU \<class\>** — the same for each class on its own, so a run shows
//!   which classes it reads and which it does not.
//!
//! Each IoU is the epoch's, not the mean of its batches': the intersections
//! and unions are summed over the epoch before they are divided.
//!
//! # The learning rates
//!
//! The encoder arrives trained and the decoder does not, so they do not
//! learn at the same rate: the encoder at
//! [`PhotoTrainingConfig::encoder_lr_share`] of the decoder's, a tenth by
//! default, which lets the decoder catch up with the encoder before the
//! encoder moves far from what ImageNet taught it. Both follow the same
//! warmup and cosine ([`WarmupCosine`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::config::Config;
use burn::data::dataloader::DataLoaderBuilder;
use burn::grad_clipping::GradientClippingConfig;
use burn::lr_scheduler::module_lr_scheduler::ModuleLrScheduler;
use burn::module::{extract_type_name, ParamGroup};
use burn::optim::AdamWConfig;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, ExecutionError, Tensor, TensorReadError};
use burn::train::checkpoint::{
    ComposedCheckpointingStrategy, KeepLastNCheckpoints, MetricCheckpointingStrategy,
};
use burn::train::metric::state::{FormatOptions, NumericMetricState};
use burn::train::metric::store::{Aggregate, Direction, EventStoreClient, Split};
use burn::train::metric::{
    Adaptor, ItemLazy, LossInput, LossMetric, Metric, MetricAttributes, MetricMetadata, MetricName,
    Numeric, NumericAttributes, NumericEntry, SerializedEntry,
};
use burn::train::renderer::tui::TuiMetricsRendererWrapper;
use burn::train::renderer::CliMetricsRenderer;
use burn::train::{
    EarlyStoppingStrategy, InferenceStep, Learner, MetricEarlyStoppingStrategy, StoppingCondition,
    SupervisedTraining, TrainOutput, TrainStep,
};

use crate::net::data::Pass;
use crate::net::monitor::{Gated, Monitor};
use crate::net::photo::data::{
    class_counts, class_weights, load_frames, split_by_place, Augment, Frame, LabelChoice,
    PhotoBatch, PhotoBatcher, PhotoClasses, PhotoDataset, CLASSES_FILE,
};
use crate::net::photo::resnet::{Backbone, REDUCTIONS};
use crate::net::photo::unet::{
    PhotoUNet, PhotoUNetConfig, DECODER_CHANNELS, DEFAULT_FULL_CHANNELS, FIRST_DECODER_CHANNELS,
};
use crate::net::predict::save_weights;
use crate::net::training::{
    best_epoch, group_checkpoints, number_epochs, run_directory, PixelAccuracyMetric, PixelInput,
    QuietFileLogger, WarmupCosine, BEST_WEIGHTS, GRADIENT_NORM, KEPT_CHECKPOINTS,
};

/// The decoder's learning rate at its peak.
pub const DEFAULT_LEARNING_RATE: f64 = 5.0e-4;

/// The encoder's, as a share of the decoder's.
pub const DEFAULT_ENCODER_LR_SHARE: f64 = 0.1;

/// How hard AdamW pulls the weights back towards nothing: the usual figure
/// for fine-tuning a pretrained network, which is a much smaller one than a
/// network trained from nothing gets.
pub const DEFAULT_WEIGHT_DECAY: f64 = 1.0e-4;

/// How many epochs without a lower validation loss a run puts up with.
pub const DEFAULT_PATIENCE: usize = 8;

/// The side of the squares the ground is split into, metres — see
/// [`split_by_place`].
pub const DEFAULT_SPLIT_BLOCK: f64 = 2000.0;

/// The share of the frames kept for validation.
pub const DEFAULT_VALID_SHARE: f64 = 0.15;

/// What a photo network's run is to be.
#[derive(Config, Debug)]
pub struct PhotoTrainingConfig {
    /// How many classes the network answers with, the background's
    /// included: [`train`] fills it in from the dataset.
    #[config(default = 0)]
    pub classes: usize,
    /// Which ResNet the encoder is.
    #[config(default = "Backbone::ResNet34")]
    pub backbone: Backbone,
    /// The ImageNet weights the encoder starts from: a `.safetensors` of a
    /// ResNet of [`PhotoTrainingConfig::backbone`]'s depth. `None` starts it
    /// from random weights, which is a much weaker network.
    #[config(default = "None")]
    pub backbone_weights: Option<PathBuf>,
    /// The width of the full resolution branch.
    #[config(default = "DEFAULT_FULL_CHANNELS")]
    pub full_channels: usize,
    /// The widths of the decoder's five steps, deepest first. A run from
    /// before they were recorded had [`FIRST_DECODER_CHANNELS`] — see
    /// [`PhotoTrainingConfig::from_json`].
    #[config(default = "DECODER_CHANNELS")]
    pub decoder_channels: [usize; 5],
    /// Whether pyramid pooling sits between the encoder and the decoder; a
    /// run from before it was recorded had none.
    #[config(default = true)]
    pub pyramid: bool,
    /// Which file of a frame holds its classes — see [`LabelChoice`]: the
    /// id of `classi-<id>.png`, or `None` for whichever there is.
    #[config(default = "None")]
    pub labels: Option<String>,
    /// How many passes over the training half.
    #[config(default = 30)]
    pub epochs: usize,
    /// How many photos a step.
    #[config(default = 8)]
    pub batch_size: usize,
    /// How many threads read and augment photos ahead of the arithmetic.
    #[config(default = 4)]
    pub workers: usize,
    /// The decoder's peak learning rate.
    #[config(default = "DEFAULT_LEARNING_RATE")]
    pub learning_rate: f64,
    /// The encoder's learning rate as a share of the decoder's.
    #[config(default = "DEFAULT_ENCODER_LR_SHARE")]
    pub encoder_lr_share: f64,
    /// AdamW's weight decay.
    #[config(default = "DEFAULT_WEIGHT_DECAY")]
    pub weight_decay: f64,
    /// The side of a random square cut out of each training frame, pixels;
    /// `None` trains on whole frames. Must divide by `2^REDUCTIONS`.
    /// Validation is always on whole frames.
    #[config(default = "None")]
    pub crop: Option<usize>,
    /// The side of the squares the ground is split into, metres.
    #[config(default = "DEFAULT_SPLIT_BLOCK")]
    pub split_block: f64,
    /// The share of the frames kept for validation.
    #[config(default = "DEFAULT_VALID_SHARE")]
    pub valid_share: f64,
    /// How far brightness, contrast and saturation are varied, each by up
    /// to this share either way. Nought leaves the colours alone.
    #[config(default = 0.2)]
    pub color_jitter: f32,
    /// How often a training photo is blurred.
    #[config(default = 0.3)]
    pub blur_chance: f64,
    /// Whether half the training photos are mirrored.
    #[config(default = true)]
    pub flip: bool,
    /// How many epochs without a lower validation loss the run puts up with
    /// before it stops. Nought never stops early.
    #[config(default = "DEFAULT_PATIENCE")]
    pub patience: usize,
    /// What the split, the crops and the augmentation come out of.
    #[config(default = 0)]
    pub seed: u64,
    /// The weight of each class in the loss, the background's first:
    /// [`train`] fills it in from the training half.
    #[config(default = "Vec::new()")]
    pub class_weights: Vec<f32>,
    /// How much ground a pixel of the frames is, metres: the median over
    /// the training half, which [`train`] fills in. A photo is resampled to
    /// it before a trained network reads it (see
    /// [`crate::net::photo::predict`]). `None` in a run from before it was
    /// recorded.
    #[config(default = "None")]
    pub ground_resolution: Option<f64>,
}

impl PhotoTrainingConfig {
    /// The network this run trains.
    pub fn network(&self) -> PhotoUNetConfig {
        PhotoUNetConfig::new(self.classes)
            .with_backbone(self.backbone)
            .with_full_channels(self.full_channels)
            .with_decoder_channels(self.decoder_channels)
            .with_pyramid(self.pyramid)
    }

    /// A run's `training.json`, read back. A run written before the decoder
    /// was widened and given its pyramid pooling names neither, and was
    /// built as [`FIRST_DECODER_CHANNELS`] without one: that is what it is
    /// read as, rather than as today's defaults, so its weights still load.
    pub fn from_json(text: &str) -> Result<PhotoTrainingConfig, serde_json::Error> {
        let mut value: serde_json::Value = serde_json::from_str(text)?;
        if let Some(fields) = value.as_object_mut() {
            if !fields.contains_key("pyramid") && !fields.contains_key("decoder_channels") {
                fields.insert("pyramid".to_string(), false.into());
                fields.insert(
                    "decoder_channels".to_string(),
                    FIRST_DECODER_CHANNELS.to_vec().into(),
                );
            }
        }
        serde_json::from_value(value)
    }

    /// What is done to the training photos.
    pub fn augment(&self) -> Augment {
        Augment {
            brightness: self.color_jitter,
            contrast: self.color_jitter,
            saturation: self.color_jitter,
            blur_chance: self.blur_chance,
            flip: self.flip,
            ..Augment::default()
        }
    }
}

/// What one step came to, counted on the device.
pub struct PhotoOutput {
    /// The loss.
    pub loss: Tensor<1>,
    /// How many pixels to learn from were given the right class.
    pub correct: Tensor<1>,
    /// How many pixels there were to learn from.
    pub pixels: Tensor<1>,
    /// Per class, how many pixels both the network and the label put in it.
    pub intersection: Tensor<1>,
    /// Per class, how many pixels either put in it.
    pub union: Tensor<1>,
}

impl ItemLazy for PhotoOutput {
    fn sync(self) -> Result<Self, ExecutionError> {
        self.loss.device().flush()?;
        Ok(PhotoOutput {
            loss: self.loss.without_autodiff(),
            correct: self.correct.without_autodiff(),
            pixels: self.pixels.without_autodiff(),
            intersection: self.intersection.without_autodiff(),
            union: self.union.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for PhotoOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.loss.clone())
    }
}

impl Adaptor<PixelInput> for PhotoOutput {
    fn adapt(&self) -> PixelInput {
        PixelInput {
            correct: self.correct.clone(),
            pixels: self.pixels.clone(),
        }
    }
}

/// What the IoU metrics are fed: each class's intersection and union.
pub struct IouInput {
    pub(crate) intersection: Tensor<1>,
    pub(crate) union: Tensor<1>,
}

impl Adaptor<IouInput> for PhotoOutput {
    fn adapt(&self) -> IouInput {
        IouInput {
            intersection: self.intersection.clone(),
            union: self.union.clone(),
        }
    }
}

/// A tensor's numbers.
fn numbers(tensor: &Tensor<1>) -> Result<Vec<f64>, TensorReadError> {
    Ok(tensor
        .clone()
        .try_into_data_as::<f64>()?
        .iter::<f64>()
        .collect())
}

/// The IoU of one class, over the epoch.
///
/// A batch's IoU weighted by its union is the epoch's intersection over the
/// epoch's union, which is what [`NumericMetricState`]'s weighted mean then
/// gives. A class no pixel of an epoch was or was said to be has no IoU,
/// and shows as not a number.
#[derive(Clone)]
pub struct ClassIouMetric {
    name: MetricName,
    class: usize,
    state: NumericMetricState,
}

impl ClassIouMetric {
    /// The metric of class `class`, called `IoU <name>`.
    pub fn new(class: usize, name: &str) -> ClassIouMetric {
        ClassIouMetric {
            name: Arc::new(format!("IoU {name}")),
            class,
            state: NumericMetricState::default(),
        }
    }

    fn format(&self) -> FormatOptions {
        FormatOptions::new(self.name.clone()).unit("%").precision(1)
    }
}

impl Metric for ClassIouMetric {
    type Input = IouInput;

    fn name(&self) -> MetricName {
        self.name.clone()
    }

    fn attributes(&self) -> MetricAttributes {
        NumericAttributes {
            unit: Some("%".to_string()),
            higher_is_better: true,
        }
        .into()
    }

    fn update(
        &mut self,
        input: &IouInput,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        let intersection = numbers(&input.intersection)?;
        let union = numbers(&input.union)?;
        let (i, u) = (
            intersection.get(self.class).copied().unwrap_or(0.0),
            union.get(self.class).copied().unwrap_or(0.0),
        );
        let iou = if u > 0.0 { 100.0 * i / u } else { 0.0 };
        self.state.update(iou, u as usize);
        Ok(self.state.compute_update(self.format()))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self.state.compute_final(self.format()))
    }

    fn clear(&mut self) {
        self.state.reset()
    }
}

impl Numeric for ClassIouMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(self.state.current_value())
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Some(self.state.running_value())
    }

    fn final_value(&self) -> NumericEntry {
        self.state.final_value()
    }
}

/// The mean over the classes of each class's IoU, each over the epoch so
/// far. The classes no pixel of the epoch was or was said to be are left
/// out of the mean rather than counted as nought.
#[derive(Clone)]
pub struct MeanIouMetric {
    name: MetricName,
    intersection: Vec<f64>,
    union: Vec<f64>,
    current: f64,
    pixels: usize,
}

impl Default for MeanIouMetric {
    fn default() -> MeanIouMetric {
        MeanIouMetric {
            name: Arc::new("Mean IoU".to_string()),
            intersection: Vec::new(),
            union: Vec::new(),
            current: f64::NAN,
            pixels: 0,
        }
    }
}

impl MeanIouMetric {
    /// Creates the metric.
    pub fn new() -> MeanIouMetric {
        MeanIouMetric::default()
    }

    /// The mean IoU of these intersections and unions, in per cent.
    pub fn mean(intersection: &[f64], union: &[f64]) -> f64 {
        let ious: Vec<f64> = intersection
            .iter()
            .zip(union)
            .filter(|(_, &u)| u > 0.0)
            .map(|(&i, &u)| i / u)
            .collect();
        if ious.is_empty() {
            0.0
        } else {
            100.0 * ious.iter().sum::<f64>() / ious.len() as f64
        }
    }

    fn running(&self) -> f64 {
        MeanIouMetric::mean(&self.intersection, &self.union)
    }

    fn entry(&self, running: f64, final_entry: bool) -> SerializedEntry {
        let serialized = if final_entry {
            NumericEntry::Final(running).serialize()
        } else {
            NumericEntry::Aggregated {
                aggregated_value: self.current,
                count: 1,
            }
            .serialize()
        };
        SerializedEntry::new(
            format!("epoch {running:.1} % - batch {:.1} %", self.current),
            serialized,
        )
    }
}

impl Metric for MeanIouMetric {
    type Input = IouInput;

    fn name(&self) -> MetricName {
        self.name.clone()
    }

    fn attributes(&self) -> MetricAttributes {
        NumericAttributes {
            unit: Some("%".to_string()),
            higher_is_better: true,
        }
        .into()
    }

    fn update(
        &mut self,
        input: &IouInput,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        let intersection = numbers(&input.intersection)?;
        let union = numbers(&input.union)?;
        if self.intersection.len() < intersection.len() {
            self.intersection.resize(intersection.len(), 0.0);
            self.union.resize(union.len(), 0.0);
        }
        for (class, (i, u)) in intersection.iter().zip(&union).enumerate() {
            self.intersection[class] += i;
            self.union[class] += u;
        }
        self.current = MeanIouMetric::mean(&intersection, &union);
        self.pixels += 1;
        Ok(self.entry(self.running(), false))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self.entry(self.running(), true))
    }

    fn clear(&mut self) {
        *self = MeanIouMetric::default();
    }
}

impl Numeric for MeanIouMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Aggregated {
            aggregated_value: self.current,
            count: 1,
        })
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Aggregated {
            aggregated_value: self.running(),
            count: self.pixels,
        })
    }

    fn final_value(&self) -> NumericEntry {
        NumericEntry::Final(self.running())
    }
}

impl PhotoUNet {
    /// One forward pass scored against a batch.
    pub fn forward_step(&self, batch: PhotoBatch) -> PhotoOutput {
        let logits = self.forward(batch.image);
        let [size, classes, height, width] = logits.dims();
        let class = batch.class;

        // The weighted cross-entropy: each pixel's log-probability of its
        // own class, weighted, over the sum of the weights.
        let picked = log_softmax(logits.clone(), 1)
            .gather(1, class.clone().reshape([size, 1, height, width]))
            .reshape([size, height, width]);
        let weight_total = batch.weight.clone().sum().clamp_min(1e-6);
        let loss = picked.mul(batch.weight).sum().neg().div(weight_total);

        // The counts the metrics divide, out of the answer and the label,
        // the pixels to ignore left out of both.
        let pixels = size * height * width;
        let predicted = logits.detach().argmax(1).reshape([pixels]);
        let wanted = class.reshape([pixels]);
        let valid = batch.valid.reshape([pixels, 1]);
        let correct = predicted
            .clone()
            .equal(wanted.clone())
            .float()
            .reshape([pixels, 1])
            .mul(valid.clone())
            .sum();
        let said = predicted.one_hot::<2>(classes).float().mul(valid.clone());
        let truth = wanted.one_hot::<2>(classes).float().mul(valid.clone());
        let both = said.clone().mul(truth.clone());
        let intersection = both.clone().sum_dim(0).reshape([classes]);
        let union = said.add(truth).sub(both).sum_dim(0).reshape([classes]);

        PhotoOutput {
            loss,
            correct,
            pixels: valid.sum(),
            intersection,
            union,
        }
    }
}

impl TrainStep for PhotoUNet {
    type Input = PhotoBatch;
    type Output = PhotoOutput;

    fn step(&self, batch: PhotoBatch) -> TrainOutput<PhotoOutput> {
        let output = self.forward_step(batch);
        TrainOutput::new(self, output.loss.backward(), output)
    }
}

impl InferenceStep for PhotoUNet {
    type Input = PhotoBatch;
    type Output = PhotoOutput;

    fn step(&self, batch: PhotoBatch) -> PhotoOutput {
        self.forward_step(batch)
    }
}

/// What burn's once-an-epoch hook does for a photo run: moves the training
/// half on to the next pass (new crops, new augmentation), stops the run
/// when the validation loss has not improved for long enough, and hands
/// the device's idle memory back (see the U-Net's own hook in
/// [`crate::net::training`] for why).
#[derive(Clone)]
struct EpochHook {
    pass: Pass,
    stopping: Option<MetricEarlyStoppingStrategy>,
    patience: usize,
    device: Device,
}

impl EarlyStoppingStrategy for EpochHook {
    fn should_stop(&mut self, epoch: usize, store: &EventStoreClient) -> bool {
        self.pass.set(epoch);
        let stop = self
            .stopping
            .as_mut()
            .is_some_and(|stopping| stopping.should_stop(epoch, store));
        self.device.memory_cleanup();
        if stop {
            println!(
                "no lower validation loss in the last {} epochs: the run stops at epoch {epoch}",
                self.patience,
            );
        }
        stop
    }
}

/// The median of the metres a pixel of each frame is: its side over the
/// `width` pixels every frame has.
fn median_ground_resolution(frames: &[Frame], width: u32) -> Option<f64> {
    let mut sizes: Vec<f64> = frames
        .iter()
        .map(|frame| frame.side_m / f64::from(width))
        .filter(|size| size.is_finite() && *size > 0.0)
        .collect();
    if sizes.is_empty() {
        return None;
    }
    sizes.sort_by(f64::total_cmp);
    Some(sizes[sizes.len() / 2])
}

/// Trains a photo network on the dataset in `dataset`, writing the run into
/// a folder of its own under `into`, and returning that folder.
///
/// The run folder holds what a U-Net run's does (see
/// [`crate::net::training::train`]): `training.json` (with the classes'
/// weights and the backbone the run had), `architecture.txt`,
/// `checkpoint/`, `train/` and `valid/` with every epoch's metrics,
/// `experiment.log` and `best.bpk`; and `classes.json`, which says what each
/// of the network's classes is.
pub fn train(
    dataset: &Path,
    into: &Path,
    config: PhotoTrainingConfig,
    classes_file: Option<&Path>,
    device: Device,
    dashboard: bool,
    monitor: Option<Monitor>,
) -> Result<PathBuf, String> {
    let mut config = config;
    if let Some(crop) = config.crop {
        if crop == 0 || !crop.is_multiple_of(1 << REDUCTIONS) {
            return Err(format!(
                "a crop of {crop} pixels does not divide by {}, which is what the encoder halves \
                 the picture by",
                1 << REDUCTIONS,
            ));
        }
    }
    if let Some(weights) = &config.backbone_weights {
        if !weights.is_file() {
            return Err(format!(
                "{} is not a file: --backbone-weights wants a {} .safetensors",
                weights.display(),
                config.backbone.name(),
            ));
        }
    }

    // Everything the dataset decides, before the run's folder is made.
    let choice = match &config.labels {
        Some(id) => LabelChoice::Id(id.clone()),
        None => LabelChoice::Only,
    };
    let (frames, skipped) = load_frames(dataset, &choice)?;
    let total = frames.len();
    let split = split_by_place(frames, config.split_block, config.valid_share, config.seed);
    if split.train.is_empty() || split.valid.is_empty() {
        return Err(format!(
            "{} cannot be split by place into a training and a validation half with squares of \
             {} m: {} frames to train on, {} to validate against. Use smaller squares \
             (--split-block).",
            dataset.display(),
            config.split_block,
            split.train.len(),
            split.valid.len(),
        ));
    }
    let named = match classes_file {
        Some(file) => Some(PhotoClasses::read(file)?),
        None if dataset.join(CLASSES_FILE).is_file() => {
            Some(PhotoClasses::read(&dataset.join(CLASSES_FILE))?)
        }
        None => None,
    };
    println!(
        "{}: {total} frames{}; ground cut into {} squares of {} m, {} of them kept for \
         validation: {} frames to train on, {} to validate against, {} left out for crossing \
         from one half into the other",
        dataset.display(),
        if skipped > 0 {
            format!(" ({skipped} unfinished folders passed over)")
        } else {
            String::new()
        },
        split.blocks.0,
        config.split_block,
        split.blocks.1,
        split.train.len(),
        split.valid.len(),
        split.dropped,
    );

    // The classes: as many as are named, or as the labels use, whichever
    // is more; and their weights, out of the training half alone.
    let mut size = None;
    let counts = class_counts(
        &split.train,
        named.as_ref().map_or(0, PhotoClasses::len),
        &mut size,
    )?;
    class_counts(&split.valid, 0, &mut size)?;
    let classes = named
        .unwrap_or_else(|| PhotoClasses::numbered(0))
        .at_least(counts.len().max(2));
    let (width, height) = size.expect("a frame");
    if !(width as usize).is_multiple_of(1 << REDUCTIONS)
        || !(height as usize).is_multiple_of(1 << REDUCTIONS)
    {
        return Err(format!(
            "the frames are {width}×{height}, and both sides have to divide by {}",
            1 << REDUCTIONS
        ));
    }
    if let Some(crop) = config.crop {
        if crop > width.min(height) as usize {
            return Err(format!(
                "a crop of {crop} pixels is larger than the {width}×{height} frames"
            ));
        }
    }
    config.classes = classes.len();
    config.ground_resolution = median_ground_resolution(&split.train, width);
    config.class_weights = class_weights(&counts);
    config.class_weights.resize(classes.len(), 1.0);

    let run = run_directory(into, extract_type_name::<PhotoUNet>())?;
    config
        .save(run.join("training.json"))
        .map_err(|e| format!("cannot write the configuration: {e}"))?;
    classes.write(&run.join(CLASSES_FILE))?;
    if let Some(monitor) = &monitor {
        monitor.set_run(&run);
    }
    println!("{}: the run", run.display());
    let total_pixels: u64 = counts.iter().sum::<u64>().max(1);
    for (index, name) in classes.names.iter().enumerate() {
        println!(
            "  class {index} {name}: {:.1}% of the training pixels, weighted {:.2}",
            100.0 * counts.get(index).copied().unwrap_or(0) as f64 / total_pixels as f64,
            config.class_weights[index],
        );
    }

    let network = config.network();
    let autodiff = device.clone().autodiff();
    let model = match &config.backbone_weights {
        Some(weights) => {
            let model = network.init_pretrained(weights, &autodiff)?;
            println!(
                "{}: the {} weights the encoder starts from",
                weights.display(),
                config.backbone.name()
            );
            model
        }
        None => {
            println!(
                "Warning: no --backbone-weights, so the encoder starts from random weights; a \
                 pretrained one reads photos far better"
            );
            network.init(&autodiff)
        }
    };
    let architecture = run.join("architecture.txt");
    std::fs::write(&architecture, format!("{model}\n"))
        .map_err(|e| format!("cannot write {}: {e}", architecture.display()))?;

    let train_frames = split.train.len();
    let train = PhotoDataset::new(split.train, config.seed)
        .with_crop(config.crop)
        .with_augment(config.augment());
    let valid = PhotoDataset::new(split.valid, config.seed);
    let pass = train.pass();
    let gate = monitor.as_ref().map(Monitor::gate).unwrap_or_default();
    let batcher = PhotoBatcher::new(config.class_weights.clone());
    let train_loader = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .num_workers(config.workers)
        .shuffle(config.seed)
        .build(Gated::new(train, gate.clone()));
    let valid_loader = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .num_workers(config.workers)
        .build(Gated::new(valid, gate));

    // The decoder at the full rate, the encoder at its share of it, both
    // warmed up and annealed over the whole run.
    let steps = config.epochs * train_frames.div_ceil(config.batch_size).max(1);
    let encoder = ParamGroup::ids_from_module(model.encoder().clone());
    let scheduler = ModuleLrScheduler::new(WarmupCosine::new(config.learning_rate, steps))
        .with_group(
            encoder,
            WarmupCosine::new(config.learning_rate * config.encoder_lr_share, steps),
        );
    let learner = Learner::new(
        model,
        AdamWConfig::new()
            .with_weight_decay(config.weight_decay as f32)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(GRADIENT_NORM)))
            .init(),
        scheduler,
    );

    let mut training = SupervisedTraining::new(&run, train_loader, valid_loader)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_train_numeric(PixelAccuracyMetric::new())
        .metric_valid_numeric(PixelAccuracyMetric::new())
        .metric_train_numeric(MeanIouMetric::new())
        .metric_valid_numeric(MeanIouMetric::new());
    for (index, name) in classes.names.iter().enumerate() {
        training = training
            .metric_train_numeric(ClassIouMetric::new(index, name))
            .metric_valid_numeric(ClassIouMetric::new(index, name));
    }
    let stopping = (config.patience > 0).then(|| {
        MetricEarlyStoppingStrategy::new(
            &LossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            Split::Valid,
            StoppingCondition::NoImprovementSince {
                n_epochs: config.patience,
            },
        )
    });
    let training = training
        .with_default_checkpointers()
        .with_checkpointing_strategy(
            ComposedCheckpointingStrategy::builder()
                .add(KeepLastNCheckpoints::new(KEPT_CHECKPOINTS))
                .add(MetricCheckpointingStrategy::new(
                    &LossMetric::new(),
                    Aggregate::Mean,
                    Direction::Lowest,
                    Split::Valid,
                ))
                .build(),
        )
        .num_epochs(config.epochs)
        .early_stopping(EpochHook {
            pass,
            stopping,
            patience: config.patience,
            device: device.clone(),
        })
        .with_application_logger(Some(Box::new(QuietFileLogger(run.join("experiment.log")))))
        .summary();
    let training = if let Some(monitor) = &monitor {
        monitor.watch(training.interrupter());
        training.renderer(Box::new(monitor.renderer()))
    } else if dashboard {
        let interrupter = training.interrupter();
        training.renderer(Box::new(TuiMetricsRendererWrapper::new(interrupter, None)))
    } else {
        training.renderer(Box::new(CliMetricsRenderer::new()))
    };

    let result = training.launch(learner);
    if let Some(error) = &result.error {
        return Err(format!("the run failed: {error}"));
    }
    let trained = result.model;

    let best = best_epoch(&run);
    let width = config.epochs.to_string().len();
    group_checkpoints(&run.join("checkpoint"), width)?;
    for split in ["train", "valid"] {
        let folder = run.join(split);
        if folder.is_dir() {
            number_epochs(&folder, width)?;
        }
    }
    let weights = run.join(BEST_WEIGHTS).with_extension("bpk");
    let kept = best
        .map(|epoch| {
            let from = run
                .join("checkpoint")
                .join(format!("{epoch:0width$}"))
                .join("model.bpk");
            (epoch, from)
        })
        .filter(|(_, from)| from.is_file());
    match kept {
        Some((epoch, from)) => {
            std::fs::copy(&from, &weights).map_err(|e| {
                format!(
                    "cannot copy {} to {}: {e}",
                    from.display(),
                    weights.display()
                )
            })?;
            println!(
                "{}: the weights of epoch {epoch}, which validated best",
                weights.display()
            );
        }
        None => {
            save_weights(trained, &run.join(BEST_WEIGHTS))?;
            println!(
                "{}: the weights of the last epoch, there being no best epoch's checkpoint to \
                 take them from",
                weights.display()
            );
        }
    }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::photo::data::PhotoItem;
    use burn::data::dataloader::batcher::Batcher;

    #[test]
    fn the_mean_iou_leaves_out_the_classes_nobody_saw() {
        let mean = MeanIouMetric::mean(&[5.0, 0.0, 2.0], &[10.0, 0.0, 8.0]);
        assert!((mean - 100.0 * (0.5 + 0.25) / 2.0).abs() < 1e-9);
        assert_eq!(MeanIouMetric::mean(&[0.0], &[0.0]), 0.0);
    }

    /// A run from before the decoder was widened reads back as the network
    /// it trained, and a run of today's as itself.
    #[test]
    fn an_old_run_reads_as_the_network_it_trained() {
        // A `training.json` as such a run wrote it: today's fields but the
        // two which came after it.
        let mut old = serde_json::to_value(
            PhotoTrainingConfig::new()
                .with_classes(7)
                .with_full_channels(16),
        )
        .unwrap();
        let fields = old.as_object_mut().unwrap();
        fields.remove("pyramid");
        fields.remove("decoder_channels");
        let config = PhotoTrainingConfig::from_json(&old.to_string()).unwrap();
        assert!(!config.pyramid);
        assert_eq!(config.decoder_channels, FIRST_DECODER_CHANNELS);
        assert_eq!(config.full_channels, 16);

        let new = PhotoTrainingConfig::new().with_classes(7);
        let config = PhotoTrainingConfig::from_json(&serde_json::to_string(&new).unwrap()).unwrap();
        assert!(config.pyramid);
        assert_eq!(config.decoder_channels, DECODER_CHANNELS);
        assert_eq!(config.full_channels, DEFAULT_FULL_CHANNELS);
    }

    /// A step's counts are what the pixels say: the right ones, and each
    /// class's intersection and union, with the pixels to ignore in none of
    /// them; and its loss is finite and positive.
    #[test]
    fn a_step_counts_the_pixels_it_should() {
        let device = Device::flex();
        let net = PhotoUNetConfig::new(3)
            .with_backbone(Backbone::ResNet18)
            .init(&device);
        let size = 32;
        let labels: Vec<u8> = (0..size * size)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => crate::net::photo::data::IGNORE,
            })
            .collect();
        let item = PhotoItem {
            image: vec![0.1; 3 * size * size],
            labels,
            size,
        };
        let batch = PhotoBatcher::new(vec![1.0, 2.0, 0.5]).batch(vec![item], &device);
        let output = net.forward_step(batch);
        let loss: f32 = output.loss.into_scalar();
        assert!(loss.is_finite() && loss > 0.0, "{loss}");
        let pixels: f32 = output.pixels.into_scalar();
        assert_eq!(pixels, (size * size * 3 / 4) as f32);
        let union: Vec<f32> = output.union.into_data().try_to_vec::<f32>().unwrap();
        let intersection: Vec<f32> = output.intersection.into_data().try_to_vec::<f32>().unwrap();
        // Every pixel to learn from is in the union of its own class and of
        // the class it was given, which is one class when they agree.
        let correct: f32 = output.correct.into_scalar();
        assert_eq!(intersection.iter().sum::<f32>(), correct);
        assert_eq!(union.iter().sum::<f32>(), 2.0 * pixels - correct);
    }
}
