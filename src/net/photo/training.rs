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
//!
//! # OpenStreetMap
//!
//! A run with [`PhotoTrainingConfig::osm`] reads OpenStreetMap's classes
//! beside the photo (see [`crate::net::photo::osm`]), and is held to
//! reading either alone too:
//!
//! * in training an input is now and then switched off, and OpenStreetMap
//!   spoilt ([`crate::net::photo::osm_augment`]);
//! * the validation half is **every frame three times**, with both inputs,
//!   with the photo alone and with OpenStreetMap alone. The modes being
//!   equally many, the validation loss the best epoch and the patience go
//!   by is about the mean of the three, and each mode has its own loss,
//!   mean IoU and IoU of every class besides (`[photo+osm] Mean IoU`, …:
//!   [`ModeMetric`]);
//! * before the run, OpenStreetMap is scored as it is against the
//!   validation half's classes, and written to `osm_baseline.json`: what
//!   the network has to beat with both inputs. A run which only matches it
//!   has learnt to copy.
//!
//! After every run, the best epoch reads every photo of every validation
//! frame, with OpenStreetMap and without where the run reads it, and the
//! scores go to `scores_by_source.csv`, a line per photo source and mode:
//! which sources read worse.
//!
//! `--warm-start` starts from another run's best weights (see
//! [`warm_start_problem`]), with a new OpenStreetMap branch where that run
//! had none: one which changes nothing it answers until it learns.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::config::Config;
use burn::data::dataloader::DataLoaderBuilder;
use burn::grad_clipping::GradientClippingConfig;
use burn::lr_scheduler::module_lr_scheduler::ModuleLrScheduler;
use burn::module::{extract_type_name, ParamGroup};
use burn::optim::AdamWConfig;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, ExecutionError, Tensor, TensorData, TensorReadError};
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
    class_counts, class_weights, keep_sources, load_frames, read_labels, source_counts,
    split_by_place, Augment, Frame, Inputs, LabelChoice, PhotoBatch, PhotoBatcher, PhotoClasses,
    PhotoDataset, SourceWeights, BACKGROUND, CLASSES_FILE, IGNORE, OSM_PREFIX,
};
use crate::net::photo::osm_augment::OsmAugment;
use crate::net::photo::resnet::{Backbone, REDUCTIONS};
use crate::net::photo::unet::{
    PhotoUNet, PhotoUNetConfig, DECODER_CHANNELS, DEFAULT_FULL_CHANNELS, FIRST_DECODER_CHANNELS,
};
use crate::net::predict::{load_weights, save_weights};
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
    /// Whether the network reads OpenStreetMap's classes beside the photo
    /// (see [`crate::net::photo::osm`]); a run from before it was recorded
    /// did not.
    #[config(default = false)]
    pub osm: bool,
    /// The chance a training sample has OpenStreetMap off.
    #[config(default = 0.30)]
    pub osm_dropout: f64,
    /// The chance a training sample which keeps OpenStreetMap has its photo
    /// off.
    #[config(default = 0.15)]
    pub photo_dropout: f64,
    /// The chance a training sample which keeps OpenStreetMap has it
    /// spoilt.
    #[config(default = 0.5)]
    pub osm_corruption: f64,
    /// The most OpenStreetMap is moved by in spoiling it, pixels.
    #[config(default = 2)]
    pub osm_shift: usize,
    /// The photo sources the run reads, all where empty.
    #[config(default = "Vec::new()")]
    pub photo_sources: Vec<String>,
    /// How often a source's photos are drawn against a frame's others, one
    /// for a source not named — see [`SourceWeights`].
    #[config(default = "BTreeMap::new()")]
    pub source_weights: BTreeMap<String, f64>,
    /// The run whose best weights this one starts from, if any.
    #[config(default = "None")]
    pub warm_start: Option<PathBuf>,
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
            .with_osm(self.osm)
    }

    /// How often the training half switches an input off and spoils
    /// OpenStreetMap.
    pub fn osm_augment(&self) -> OsmAugment {
        OsmAugment {
            osm_dropout: self.osm_dropout,
            photo_dropout: self.photo_dropout,
            corruption: self.osm_corruption,
            max_shift: self.osm_shift,
        }
    }

    /// How often each photo source is drawn.
    pub fn source_weights(&self) -> SourceWeights {
        SourceWeights(self.source_weights.clone())
    }

    /// A run's `training.json`, read back. A run written before the decoder
    /// was widened and given its pyramid pooling names neither, and was
    /// built as [`FIRST_DECODER_CHANNELS`] without one: that is what it is
    /// read as, rather than as today's defaults, so its weights still load.
    /// Any other field it was written without (it came later) is the
    /// default: no OpenStreetMap, for one, which is what such a run had.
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
            if let serde_json::Value::Object(defaults) =
                serde_json::to_value(PhotoTrainingConfig::new())?
            {
                for (key, default) in defaults {
                    fields.entry(key).or_insert(default);
                }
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
    /// The same counts for the samples of each mode, in the order of
    /// [`Inputs::ALL`]; empty where they were not asked for.
    pub modes: Vec<ModeCounts>,
}

/// What one step came to for the samples of one mode.
#[derive(Clone)]
pub struct ModeCounts {
    /// The sum of their pixels' weighted losses.
    pub loss: Tensor<1>,
    /// The sum of their pixels' weights.
    pub weight: Tensor<1>,
    /// Per class, how many of their pixels both the network and the label
    /// put in it.
    pub intersection: Tensor<1>,
    /// Per class, how many either put in it.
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
            modes: self
                .modes
                .into_iter()
                .map(|mode| ModeCounts {
                    loss: mode.loss.without_autodiff(),
                    weight: mode.weight.without_autodiff(),
                    intersection: mode.intersection.without_autodiff(),
                    union: mode.union.without_autodiff(),
                })
                .collect(),
        })
    }
}

/// What the metrics of one mode are fed: each mode's counts.
pub struct ModeInput {
    pub(crate) modes: Vec<ModeCounts>,
}

impl Adaptor<ModeInput> for PhotoOutput {
    fn adapt(&self) -> ModeInput {
        ModeInput {
            modes: self.modes.clone(),
        }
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

/// Which of a mode's figures a [`ModeMetric`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeFigure {
    /// The weighted cross-entropy.
    Loss,
    /// The mean over the classes of their IoU, in per cent.
    MeanIou,
    /// One class's IoU, in per cent.
    ClassIou(usize),
}

/// A figure of the samples of one mode alone (both inputs, the photo
/// alone, OpenStreetMap alone), over the epoch: its numerators and
/// denominators summed before they are divided, as the other IoUs here.
/// Called `[<mode>] Loss`, `[<mode>] Mean IoU`, `[<mode>] IoU <class>`:
/// the mode first, so that nothing takes it for the run's own loss or a
/// class.
#[derive(Clone)]
pub struct ModeMetric {
    name: MetricName,
    mode: usize,
    figure: ModeFigure,
    numerator: Vec<f64>,
    denominator: Vec<f64>,
    current: f64,
    count: usize,
}

impl ModeMetric {
    /// `figure` of the samples with `inputs`; `class` names the class of a
    /// [`ModeFigure::ClassIou`].
    pub fn new(inputs: Inputs, figure: ModeFigure, class: &str) -> ModeMetric {
        let what = match figure {
            ModeFigure::Loss => "Loss".to_string(),
            ModeFigure::MeanIou => "Mean IoU".to_string(),
            ModeFigure::ClassIou(_) => format!("IoU {class}"),
        };
        ModeMetric {
            name: Arc::new(format!("[{}] {what}", inputs.name())),
            mode: Inputs::ALL
                .iter()
                .position(|&mode| mode == inputs)
                .expect("a mode"),
            figure,
            numerator: Vec::new(),
            denominator: Vec::new(),
            current: f64::NAN,
            count: 0,
        }
    }

    /// The figure of these sums, or `None` where there is nothing to divide
    /// by.
    fn figure_of(&self, numerator: &[f64], denominator: &[f64]) -> Option<f64> {
        match self.figure {
            ModeFigure::Loss => {
                let (n, d) = (numerator.first()?, denominator.first()?);
                (*d > 0.0).then(|| n / d)
            }
            ModeFigure::MeanIou => denominator
                .iter()
                .any(|&d| d > 0.0)
                .then(|| MeanIouMetric::mean(numerator, denominator)),
            ModeFigure::ClassIou(class) => {
                let (n, d) = (numerator.get(class)?, denominator.get(class)?);
                (*d > 0.0).then(|| 100.0 * n / d)
            }
        }
    }

    fn running(&self) -> f64 {
        self.figure_of(&self.numerator, &self.denominator)
            .unwrap_or(f64::NAN)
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
        let unit = if self.figure == ModeFigure::Loss {
            ""
        } else {
            " %"
        };
        SerializedEntry::new(
            format!("epoch {running:.3}{unit} - batch {:.3}{unit}", self.current),
            serialized,
        )
    }
}

impl Metric for ModeMetric {
    type Input = ModeInput;

    fn name(&self) -> MetricName {
        self.name.clone()
    }

    fn attributes(&self) -> MetricAttributes {
        NumericAttributes {
            unit: (self.figure != ModeFigure::Loss).then(|| "%".to_string()),
            higher_is_better: self.figure != ModeFigure::Loss,
        }
        .into()
    }

    fn update(
        &mut self,
        input: &ModeInput,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        self.absorb(input)?;
        Ok(self.entry(self.running(), false))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self.entry(self.running(), true))
    }

    fn clear(&mut self) {
        self.numerator.clear();
        self.denominator.clear();
        self.current = f64::NAN;
        self.count = 0;
    }
}

impl ModeMetric {
    /// Adds a step's counts of the mode to the epoch's.
    fn absorb(&mut self, input: &ModeInput) -> Result<(), TensorReadError> {
        if let Some(counts) = input.modes.get(self.mode) {
            let (numerator, denominator) = match self.figure {
                ModeFigure::Loss => (numbers(&counts.loss)?, numbers(&counts.weight)?),
                _ => (numbers(&counts.intersection)?, numbers(&counts.union)?),
            };
            if self.numerator.len() < numerator.len() {
                self.numerator.resize(numerator.len(), 0.0);
                self.denominator.resize(denominator.len(), 0.0);
            }
            for (i, (n, d)) in numerator.iter().zip(&denominator).enumerate() {
                self.numerator[i] += n;
                self.denominator[i] += d;
            }
            // A batch with no sample of the mode says what the epoch does.
            self.current = self
                .figure_of(&numerator, &denominator)
                .unwrap_or_else(|| self.running());
            self.count += 1;
        }
        Ok(())
    }
}

impl Numeric for ModeMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Aggregated {
            aggregated_value: self.current,
            count: 1,
        })
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Aggregated {
            aggregated_value: self.running(),
            count: self.count,
        })
    }

    fn final_value(&self) -> NumericEntry {
        NumericEntry::Final(self.running())
    }
}

impl PhotoUNet {
    /// One forward pass scored against a batch, and against each mode's
    /// samples apart where `per_mode` (see [`PhotoOutput::modes`]).
    pub fn forward_step(&self, batch: PhotoBatch, per_mode: bool) -> PhotoOutput {
        let device = batch.image.device();
        let inputs = batch.inputs;
        let logits = self.forward_with(batch.image, batch.osm, &inputs);
        let [size, classes, height, width] = logits.dims();
        let class = batch.class;
        let weight = batch.weight;

        // The weighted cross-entropy: each pixel's log-probability of its
        // own class, weighted, over the sum of the weights.
        let picked = log_softmax(logits.clone(), 1)
            .gather(1, class.clone().reshape([size, 1, height, width]))
            .reshape([size, height, width]);
        let weighted = picked.mul(weight.clone());
        let weight_total = weight.clone().sum().clamp_min(1e-6);
        let loss = weighted.clone().sum().neg().div(weight_total);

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
        let either = said.add(truth).sub(both.clone());
        let intersection = both.clone().sum_dim(0).reshape([classes]);
        let union = either.clone().sum_dim(0).reshape([classes]);

        let modes = if per_mode {
            let plane = height * width;
            let sample_loss = weighted
                .detach()
                .reshape([size, plane])
                .sum_dim(1)
                .reshape([size])
                .neg();
            let sample_weight = weight.reshape([size, plane]).sum_dim(1).reshape([size]);
            Inputs::ALL
                .iter()
                .map(|&mode| {
                    let mask: Vec<f32> = inputs
                        .iter()
                        .map(|&own| if own == mode { 1.0 } else { 0.0 })
                        .collect();
                    let mask: Tensor<1> = Tensor::from_data(TensorData::new(mask, [size]), &device);
                    let per_pixel = mask
                        .clone()
                        .reshape([size, 1])
                        .repeat_dim(1, plane)
                        .reshape([pixels, 1]);
                    ModeCounts {
                        loss: sample_loss.clone().mul(mask.clone()).sum(),
                        weight: sample_weight.clone().mul(mask).sum(),
                        intersection: both
                            .clone()
                            .mul(per_pixel.clone())
                            .sum_dim(0)
                            .reshape([classes]),
                        union: either.clone().mul(per_pixel).sum_dim(0).reshape([classes]),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        PhotoOutput {
            loss,
            correct,
            pixels: valid.sum(),
            intersection,
            union,
            modes,
        }
    }
}

impl TrainStep for PhotoUNet {
    type Input = PhotoBatch;
    type Output = PhotoOutput;

    fn step(&self, batch: PhotoBatch) -> TrainOutput<PhotoOutput> {
        let output = self.forward_step(batch, false);
        TrainOutput::new(self, output.loss.backward(), output)
    }
}

impl InferenceStep for PhotoUNet {
    type Input = PhotoBatch;
    type Output = PhotoOutput;

    /// Validation: each mode apart too, where the network reads
    /// OpenStreetMap.
    fn step(&self, batch: PhotoBatch) -> PhotoOutput {
        let per_mode = self.reads_osm();
        self.forward_step(batch, per_mode)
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

/// How a set of answers compares with the labels, pixel by pixel: each
/// class's intersection and union, and how many pixels were right.
#[derive(Clone, Debug, PartialEq)]
pub struct Confusion {
    /// Per class, how many pixels both the answer and the label put in it.
    pub intersection: Vec<f64>,
    /// Per class, how many pixels either put in it.
    pub union: Vec<f64>,
    /// How many pixels the answer had right.
    pub correct: f64,
    /// How many pixels were counted.
    pub pixels: f64,
    /// How many samples (frames, photos) went into it.
    pub samples: usize,
}

impl Confusion {
    /// Nothing counted yet, of `classes` classes.
    pub fn new(classes: usize) -> Confusion {
        Confusion {
            intersection: vec![0.0; classes],
            union: vec![0.0; classes],
            correct: 0.0,
            pixels: 0.0,
            samples: 0,
        }
    }

    /// Counts one pixel the answer put in `said` and the label in `truth`,
    /// both below the number of classes.
    pub fn add(&mut self, said: usize, truth: usize) {
        if said == truth {
            self.intersection[truth] += 1.0;
            self.union[truth] += 1.0;
            self.correct += 1.0;
        } else {
            self.union[said] += 1.0;
            self.union[truth] += 1.0;
        }
        self.pixels += 1.0;
    }

    /// The share of the pixels right, in per cent.
    pub fn pixel_accuracy(&self) -> f64 {
        if self.pixels > 0.0 {
            100.0 * self.correct / self.pixels
        } else {
            f64::NAN
        }
    }

    /// The mean over the classes seen of their IoU, in per cent.
    pub fn mean_iou(&self) -> f64 {
        MeanIouMetric::mean(&self.intersection, &self.union)
    }

    /// The IoU of `class`, in per cent, or `None` where neither the answer
    /// nor the label has it.
    pub fn iou(&self, class: usize) -> Option<f64> {
        let union = *self.union.get(class)?;
        (union > 0.0).then(|| 100.0 * self.intersection[class] / union)
    }

    /// As JSON, the classes named.
    fn to_json(&self, classes: &PhotoClasses) -> serde_json::Value {
        let iou: serde_json::Map<String, serde_json::Value> = classes
            .names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), self.iou(i).into()))
            .collect();
        serde_json::json!({
            "frames": self.samples,
            "pixel_accuracy": self.pixel_accuracy(),
            "mean_iou": self.mean_iou(),
            "iou": iou,
        })
    }
}

/// OpenStreetMap's classes taken as the answer, against the labels of
/// `frames` (those which have them): what a network which only copied
/// OpenStreetMap would score. A pixel to ignore is not counted, and one of
/// OpenStreetMap's of no class there is counts as the background.
pub fn osm_baseline(frames: &[Frame], classes: usize) -> Result<Confusion, String> {
    let mut confusion = Confusion::new(classes);
    for frame in frames {
        let Some(path) = &frame.osm else { continue };
        let (labels, osm) = (read_labels(&frame.labels)?, read_labels(path)?);
        if labels.dimensions() != osm.dimensions() {
            return Err(format!(
                "{} is {:?} and its classes {:?}",
                path.display(),
                osm.dimensions(),
                labels.dimensions()
            ));
        }
        for (&truth, &said) in labels.as_raw().iter().zip(osm.as_raw()) {
            if truth == IGNORE || usize::from(truth) >= classes {
                continue;
            }
            let said = if usize::from(said) < classes {
                said
            } else {
                BACKGROUND
            };
            confusion.add(usize::from(said), usize::from(truth));
        }
        confusion.samples += 1;
    }
    Ok(confusion)
}

/// What keeps `run` from being a warm start for a run of `config` with
/// `classes` (`None` where they are not known yet): its `training.json`
/// and `classes.json` unreadable, or a network another shape — another
/// backbone, full resolution branch, decoder, pyramid pooling or classes.
/// Whether either reads OpenStreetMap does not matter: a branch is added or
/// left out.
pub fn warm_start_problem(
    run: &Path,
    config: &PhotoTrainingConfig,
    classes: Option<&PhotoClasses>,
) -> Result<(), String> {
    let file = run.join("training.json");
    let text = std::fs::read_to_string(&file).map_err(|e| {
        format!(
            "--warm-start {}: cannot read {}: {e}; a warm start is a `mauro net photo train` run              folder",
            run.display(),
            file.display()
        )
    })?;
    let warm = PhotoTrainingConfig::from_json(&text).map_err(|e| {
        format!(
            "--warm-start {}: cannot read {}: {e}",
            run.display(),
            file.display()
        )
    })?;
    let mut differ = Vec::new();
    if warm.backbone != config.backbone {
        differ.push(format!(
            "the backbone ({} there, {} here)",
            warm.backbone.name(),
            config.backbone.name()
        ));
    }
    if warm.full_channels != config.full_channels {
        differ.push(format!(
            "the full resolution branch ({} channels there, {} here)",
            warm.full_channels, config.full_channels
        ));
    }
    if warm.decoder_channels != config.decoder_channels {
        differ.push(format!(
            "the decoder ({:?} there, {:?} here)",
            warm.decoder_channels, config.decoder_channels
        ));
    }
    if warm.pyramid != config.pyramid {
        differ.push(format!(
            "the pyramid pooling ({} there, {} here)",
            if warm.pyramid { "on" } else { "off" },
            if config.pyramid { "on" } else { "off" },
        ));
    }
    if let Some(classes) = classes {
        let classes_file = run.join(CLASSES_FILE);
        let names = if classes_file.is_file() {
            PhotoClasses::read(&classes_file)?
        } else {
            PhotoClasses::numbered(warm.classes)
        }
        .at_least(warm.classes)
        .names;
        if names != classes.names {
            differ.push(format!(
                "the classes ({} there, {} here)",
                names.join(", "),
                classes.names.join(", ")
            ));
        }
    }
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "--warm-start {}: its network is not this one's, in {}",
            run.display(),
            differ.join("; ")
        ))
    }
}

/// The best epoch of `run` reading every photo of every frame of `frames`,
/// with OpenStreetMap and without where the run reads it, scored by photo
/// source and mode and written to `scores_by_source.csv`, which is
/// returned.
fn score_by_source(
    run: &Path,
    config: &PhotoTrainingConfig,
    frames: Vec<Frame>,
    classes: &PhotoClasses,
    device: &Device,
) -> Result<PathBuf, String> {
    let model = load_weights(config.network().init(device), &run.join(BEST_WEIGHTS))?;
    let data = PhotoDataset::new(frames, config.seed)
        .with_osm(config.osm)
        .with_every_photo();
    println!(
        "the best epoch reads every validation photo, {} readings, to score each source",
        data.len()
    );
    let loader = DataLoaderBuilder::new(PhotoBatcher::new(config.class_weights.clone()))
        .batch_size(config.batch_size)
        .num_workers(config.workers)
        .set_device(device.clone())
        .build(data);
    let read = |tensor: TensorData| -> Result<Vec<i64>, String> {
        tensor
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(|e| format!("cannot read the answers back: {e:?}"))
    };
    let mut scores: BTreeMap<(String, Inputs), Confusion> = BTreeMap::new();
    for batch in loader.iter() {
        let batch = batch.map_err(|e| format!("cannot read a validation photo: {e}"))?;
        let logits = model.forward_with(batch.image, batch.osm, &batch.inputs);
        let said = read(logits.argmax(1).into_data())?;
        let truth = read(batch.class.into_data())?;
        let valid = read(batch.valid.into_data())?;
        let plane = said.len() / batch.inputs.len().max(1);
        for (b, (&inputs, source)) in batch.inputs.iter().zip(&batch.sources).enumerate() {
            let confusion = scores
                .entry((source.clone(), inputs))
                .or_insert_with(|| Confusion::new(classes.len()));
            for i in b * plane..(b + 1) * plane {
                if valid[i] > 0 {
                    confusion.add(said[i] as usize, truth[i] as usize);
                }
            }
            confusion.samples += 1;
        }
    }

    let name = |text: &str| text.replace([',', '\n'], " ");
    let mut csv = String::from("source,mode,photos,pixel_accuracy,mean_iou");
    for class in &classes.names {
        csv.push_str(&format!(",iou {}", name(class)));
    }
    csv.push('\n');
    let number = |value: Option<f64>| value.map_or(String::new(), |v| format!("{v:.2}"));
    for ((source, inputs), confusion) in &scores {
        csv.push_str(&format!(
            "{},{},{},{:.2},{:.2}",
            name(source),
            inputs.name(),
            confusion.samples,
            confusion.pixel_accuracy(),
            confusion.mean_iou()
        ));
        for class in 0..classes.len() {
            csv.push(',');
            csv.push_str(&number(confusion.iou(class)));
        }
        csv.push('\n');
        println!(
            "  {source:<28} {:<10} {:>6} photos: mean IoU {:5.1} %, pixel accuracy {:5.1} %",
            inputs.name(),
            confusion.samples,
            confusion.mean_iou(),
            confusion.pixel_accuracy()
        );
    }
    let file = run.join("scores_by_source.csv");
    std::fs::write(&file, csv).map_err(|e| format!("cannot write {}: {e}", file.display()))?;
    Ok(file)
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
/// `experiment.log` and `best.bpk`; `classes.json`, which says what each
/// of the network's classes is; `scores_by_source.csv`, the best epoch's
/// scores by photo source; and, where the network reads OpenStreetMap,
/// `osm_baseline.json`, OpenStreetMap's own score.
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
    let (frames, without_sources) = keep_sources(frames, &config.photo_sources);
    if frames.is_empty() {
        return Err(format!(
            "no frame of {} has a photo of {} (--photo-sources)",
            dataset.display(),
            config.photo_sources.join(", ")
        ));
    }
    let with_osm = frames.iter().filter(|frame| frame.osm.is_some()).count();
    if config.osm && with_osm == 0 {
        return Err(format!(
            "no frame of {} has OpenStreetMap's classes ({OSM_PREFIX} and the name of the \
             classes' file) for the network to read: train it without them (--no-osm)",
            dataset.display()
        ));
    }
    let sources = source_counts(&frames);
    for source in config.source_weights.keys() {
        if !sources.contains_key(source) {
            println!("Warning: no photo is of {source}, which --source-weight weighs");
        }
    }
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
    println!(
        "photos by source: {}{}; {with_osm} of the {total} frames with OpenStreetMap's classes, {}",
        sources
            .iter()
            .map(|(source, count)| format!("{source} {count}"))
            .collect::<Vec<_>>()
            .join(", "),
        if without_sources > 0 {
            format!(" ({without_sources} frames left out for having none of --photo-sources)")
        } else {
            String::new()
        },
        if config.osm {
            "which the network reads"
        } else {
            "which the network does not read"
        },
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
    if let Some(warm) = &config.warm_start {
        warm_start_problem(warm, &config, Some(&classes))?;
    }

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
    let model = match (&config.warm_start, &config.backbone_weights) {
        (Some(warm), _) => {
            let (model, _, _) = crate::net::photo::predict::load(warm, None, &autodiff)?;
            println!(
                "{}: the run whose best weights this one starts from{}",
                warm.display(),
                if config.osm && !model.reads_osm() {
                    ", with a new OpenStreetMap branch which changes nothing until it learns"
                } else {
                    ""
                }
            );
            model.with_osm_branch(&network, &autodiff)
        }
        (None, Some(weights)) => {
            let model = network.init_pretrained(weights, &autodiff)?;
            println!(
                "{}: the {} weights the encoder starts from",
                weights.display(),
                config.backbone.name()
            );
            model
        }
        (None, None) => {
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

    if config.osm {
        let baseline = osm_baseline(&split.valid, classes.len())?;
        let file = run.join("osm_baseline.json");
        let text = serde_json::to_string_pretty(&baseline.to_json(&classes))
            .map_err(|e| format!("cannot write the baseline: {e}"))?;
        std::fs::write(&file, text).map_err(|e| format!("cannot write {}: {e}", file.display()))?;
        println!(
            "{}: OpenStreetMap copied as it is, on the {} validation frames with it: mean IoU \
             {:.1} %, pixel accuracy {:.1} %; what the network has to beat with both inputs",
            file.display(),
            baseline.samples,
            baseline.mean_iou(),
            baseline.pixel_accuracy(),
        );
        for (index, name) in classes.names.iter().enumerate() {
            if let Some(iou) = baseline.iou(index) {
                println!("  class {index} {name}: IoU {iou:.1} %");
            }
        }
    }

    let train_frames = split.train.len();
    let valid_frames = split.valid.clone();
    let train = PhotoDataset::new(split.train, config.seed)
        .with_crop(config.crop)
        .with_augment(config.augment())
        .with_osm(config.osm)
        .with_osm_augment(config.osm_augment())
        .with_source_weights(config.source_weights());
    let valid = PhotoDataset::new(split.valid, config.seed)
        .with_osm(config.osm)
        .with_fixed_photo()
        .with_every_mode();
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
    if config.osm {
        for inputs in Inputs::ALL {
            training = training
                .metric_valid_numeric(ModeMetric::new(inputs, ModeFigure::Loss, ""))
                .metric_valid_numeric(ModeMetric::new(inputs, ModeFigure::MeanIou, ""));
            for (index, name) in classes.names.iter().enumerate() {
                training = training.metric_valid_numeric(ModeMetric::new(
                    inputs,
                    ModeFigure::ClassIou(index),
                    name,
                ));
            }
        }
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
    match score_by_source(&run, &config, valid_frames, &classes, &device) {
        Ok(file) => println!("{}: the scores of each photo source", file.display()),
        Err(e) => println!("Warning: the photo sources were not scored: {e}"),
    }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::photo::data::PhotoItem;
    use burn::data::dataloader::batcher::Batcher;
    use image::GrayImage;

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
        fields.remove("osm");
        let config = PhotoTrainingConfig::from_json(&old.to_string()).unwrap();
        assert!(!config.pyramid);
        assert!(!config.osm && !config.network().osm);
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
        let item = PhotoItem::of_photo(vec![0.1; 3 * size * size], labels, size);
        let batch = PhotoBatcher::new(vec![1.0, 2.0, 0.5]).batch(vec![item], &device);
        let output = net.forward_step(batch, false);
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

    /// Scored mode by mode, the counts of the three modes add up to the
    /// batch's, and each mode's loss is its own samples'.
    #[test]
    fn the_modes_add_up_to_the_batch() {
        let device = Device::flex();
        let net = PhotoUNetConfig::new(3)
            .with_backbone(Backbone::ResNet18)
            .with_osm(true)
            .init(&device);
        let size = 32;
        let labels: Vec<u8> = (0..size * size).map(|i| (i % 3) as u8).collect();
        let item = |inputs: Inputs| PhotoItem {
            osm: if inputs.osm() {
                labels.clone()
            } else {
                Vec::new()
            },
            inputs,
            ..PhotoItem::of_photo(vec![0.1; 3 * size * size], labels.clone(), size)
        };
        let batcher = PhotoBatcher::new(vec![1.0, 2.0, 0.5]);
        let items: Vec<PhotoItem> = [Inputs::Both, Inputs::Photo, Inputs::Osm, Inputs::Photo]
            .into_iter()
            .map(item)
            .collect();
        let output = net.forward_step(batcher.batch(items.clone(), &device), true);
        assert_eq!(output.modes.len(), 3);
        let scalar = |t: &Tensor<1>| -> f32 { t.clone().into_scalar() };
        let vector =
            |t: &Tensor<1>| -> Vec<f32> { t.clone().into_data().try_to_vec::<f32>().unwrap() };
        let weights: f32 = output.modes.iter().map(|m| scalar(&m.weight)).sum();
        let pixels: f32 = scalar(&output.pixels);
        // Each pixel weighs its class's weight: a third each of 1, 2, 0.5.
        assert!(
            (weights - pixels * 3.5 / 3.0).abs() < 1.0,
            "{weights} {pixels}"
        );
        let mut intersection = vec![0.0f32; 3];
        for mode in &output.modes {
            for (sum, v) in intersection.iter_mut().zip(vector(&mode.intersection)) {
                *sum += v;
            }
        }
        assert_eq!(intersection, vector(&output.intersection));
        // The photo-alone mode holds two samples, the others one each.
        assert!(
            (scalar(&output.modes[1].weight) - 2.0 * scalar(&output.modes[0].weight)).abs() < 1e-3
        );
        // The batch's loss is the modes' losses over their weights.
        let loss: f32 = output.modes.iter().map(|m| scalar(&m.loss)).sum::<f32>() / weights;
        assert!((loss - scalar(&output.loss)).abs() < 1e-4);
        // Not asked, there are none.
        assert!(net
            .forward_step(batcher.batch(items, &device), false)
            .modes
            .is_empty());
    }

    #[test]
    fn a_mode_metric_divides_the_sums_of_the_epoch() {
        let device = Device::flex();
        let counts = |i: [f32; 2], u: [f32; 2]| ModeCounts {
            loss: Tensor::from_data(TensorData::new(vec![i[0]], [1]), &device),
            weight: Tensor::from_data(TensorData::new(vec![u[0]], [1]), &device),
            intersection: Tensor::from_data(TensorData::new(i.to_vec(), [2]), &device),
            union: Tensor::from_data(TensorData::new(u.to_vec(), [2]), &device),
        };
        let input = |both: ModeCounts| ModeInput {
            modes: vec![
                both,
                counts([0.0, 0.0], [0.0, 0.0]),
                counts([0.0, 0.0], [0.0, 0.0]),
            ],
        };
        let mut class = ModeMetric::new(Inputs::Both, ModeFigure::ClassIou(1), "water");
        let mut photo = ModeMetric::new(Inputs::Photo, ModeFigure::MeanIou, "");
        let mut loss = ModeMetric::new(Inputs::Both, ModeFigure::Loss, "");
        for batch in [
            counts([1.0, 1.0], [2.0, 4.0]),
            counts([3.0, 2.0], [2.0, 4.0]),
        ] {
            class.absorb(&input(batch.clone())).unwrap();
            photo.absorb(&input(batch.clone())).unwrap();
            loss.absorb(&input(batch)).unwrap();
        }
        assert_eq!(class.name().as_str(), "[photo+osm] IoU water");
        assert!((class.running() - 100.0 * 3.0 / 8.0).abs() < 1e-9);
        assert!((loss.running() - 4.0 / 4.0).abs() < 1e-9);
        // A mode with no sample has nothing to say.
        assert!(photo.running().is_nan());
    }

    /// Copying OpenStreetMap scores what it is: perfectly where it is the
    /// labels, and not at all on a frame where it is all background.
    #[test]
    fn the_baseline_scores_openstreetmap_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let frame = |name: &str, osm: &GrayImage| {
            let labels = GrayImage::from_fn(4, 4, |x, _| image::Luma([1 + (x % 2) as u8]));
            let (l, o) = (
                dir.path().join(format!("{name}.png")),
                dir.path().join(format!("{name}-osm.png")),
            );
            labels.save(&l).unwrap();
            osm.save(&o).unwrap();
            Frame {
                photos: Vec::new(),
                labels: l,
                osm: Some(o),
                epsg: 32632,
                easting: 0.0,
                northing: 0.0,
                side_m: 2.0,
            }
        };
        let same = frame(
            "a",
            &GrayImage::from_fn(4, 4, |x, _| image::Luma([1 + (x % 2) as u8])),
        );
        let confusion = osm_baseline(std::slice::from_ref(&same), 3).unwrap();
        assert_eq!(confusion.mean_iou(), 100.0);
        assert_eq!(confusion.samples, 1);
        let empty = frame("b", &GrayImage::new(4, 4));
        let confusion = osm_baseline(&[same, empty], 3).unwrap();
        assert_eq!(confusion.pixel_accuracy(), 50.0);
        assert_eq!(confusion.iou(0), Some(0.0));
        assert_eq!(confusion.iou(1), Some(50.0));
    }

    /// A warm start wants the same network: another backbone, or other
    /// classes, are refused; whether either reads OpenStreetMap is not.
    #[test]
    fn a_warm_start_wants_the_same_network() {
        let dir = tempfile::tempdir().unwrap();
        let warm = PhotoTrainingConfig::new().with_classes(3);
        warm.save(dir.path().join("training.json")).unwrap();
        let classes = PhotoClasses::numbered(3);
        classes.write(&dir.path().join(CLASSES_FILE)).unwrap();

        let same = PhotoTrainingConfig::new().with_classes(3).with_osm(true);
        assert!(warm_start_problem(dir.path(), &same, Some(&classes)).is_ok());
        let other = PhotoTrainingConfig::new().with_backbone(Backbone::ResNet18);
        let problem = warm_start_problem(dir.path(), &other, None).unwrap_err();
        assert!(problem.contains("backbone"), "{problem}");
        let problem =
            warm_start_problem(dir.path(), &same, Some(&PhotoClasses::numbered(4))).unwrap_err();
        assert!(problem.contains("classes"), "{problem}");
        assert!(warm_start_problem(&dir.path().join("nothing"), &same, None).is_err());
    }
}
