//! What the terrain network is scored on, and the loop which trains it.
//!
//! # The loss
//!
//! Over the pixels of the pictures (never the padding), a binary
//! cross-entropy plus [`TerrainTrainingConfig::dice_weight`] times a Dice
//! loss, `1 − 2·|said ∩ terrain| / (|said| + |terrain|)` with the network's
//! chances, each picture's own and then averaged: the cross-entropy learns
//! every pixel, the Dice the shape as a whole, whatever share of the picture
//! the terrain is.
//!
//! # What is reported
//!
//! The loss, the share of pixels right (**Pixel accuracy**), the IoU of
//! terrain and of what is not (**IoU terrain**, **IoU not terrain**) and
//! their mean (**Mean IoU**), each over the epoch's pixels at an even
//! chance. The best epoch is the one with the lowest validation loss.
//!
//! # Which maps
//!
//! [`TerrainTrainingConfig::train_split`] is trained on, the validation
//! split watched (see [`super::batches::choose_maps`]). Training on the test
//! split makes a first network for proposing masks, not one to be scored:
//! the run says so, and [`super::evaluate`] scores no test map it trained
//! on.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::config::Config;
use burn::data::dataloader::DataLoaderBuilder;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::extract_type_name;
use burn::optim::AdamWConfig;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, ExecutionError, Tensor};
use burn::train::checkpoint::{
    ComposedCheckpointingStrategy, KeepLastNCheckpoints, MetricCheckpointingStrategy,
};
use burn::train::metric::store::{Aggregate, Direction, EventStoreClient, Split as MetricSplit};
use burn::train::metric::{Adaptor, ItemLazy, LossInput, LossMetric};
use burn::train::renderer::tui::TuiMetricsRendererWrapper;
use burn::train::renderer::CliMetricsRenderer;
use burn::train::{
    EarlyStoppingStrategy, InferenceStep, Learner, MetricEarlyStoppingStrategy, StoppingCondition,
    SupervisedTraining, TrainOutput, TrainStep,
};

use super::batches::{
    choose_maps, load_all, TerrainBatch, TerrainBatchSettings, TerrainBatcher, TerrainSamples,
};
use super::data::TerrainDataset;
use super::evaluate::{evaluate, EVALUATION_FILE};
use super::net::{IsTerrain, IsTerrainConfig, BASE_CHANNELS, DEPTH, MAX_CHANNELS};
use crate::net::data::Pass;
use crate::net::monitor::{Gated, Monitor};
use crate::net::overprint::data::Split;
use crate::net::photo::training::{ClassIouMetric, IouInput, MeanIouMetric};
use crate::net::predict::save_weights;
use crate::net::training::{
    best_epoch, group_checkpoints, number_epochs, run_directory, PixelAccuracyMetric, PixelInput,
    QuietFileLogger, WarmupCosine, BEST_WEIGHTS, GRADIENT_NORM, KEPT_CHECKPOINTS,
};

/// The two classes, in the order the IoU metrics count them.
pub const CLASSES: [&str; 2] = ["not terrain", "terrain"];

/// What a terrain network's run is to be.
#[derive(Config, Debug)]
pub struct TerrainTrainingConfig {
    /// How many times the network halves the picture.
    #[config(default = "DEPTH")]
    pub depth: usize,
    /// Its first level's width.
    #[config(default = "BASE_CHANNELS")]
    pub base_channels: usize,
    /// No level of it is wider than this.
    #[config(default = "MAX_CHANNELS")]
    pub max_channels: usize,
    /// The long side a map is read at, in pixels: a training sample's is
    /// 0.8 to 1.25 times it.
    #[config(default = 1024)]
    pub long_side: u32,
    /// How many passes.
    #[config(default = 60)]
    pub epochs: usize,
    /// How many samples of each training map one pass is.
    #[config(default = 8)]
    pub samples_per_map: usize,
    /// How many samples a step.
    #[config(default = 4)]
    pub batch_size: usize,
    /// How many threads make samples ahead of the arithmetic.
    #[config(default = 4)]
    pub workers: usize,
    /// The peak learning rate.
    #[config(default = 1.0e-3)]
    pub learning_rate: f64,
    /// AdamW's weight decay.
    #[config(default = 1.0e-4)]
    pub weight_decay: f64,
    /// What the Dice loss counts for against the cross-entropy.
    #[config(default = 1.0)]
    pub dice_weight: f32,
    /// The split trained on: `train`, `val` or `test`.
    #[config(default = "String::from(\"train\")")]
    pub train_split: String,
    /// The split watched.
    #[config(default = "String::from(\"val\")")]
    pub valid_split: String,
    /// Where the two splits are the same, the share of its groups watched.
    #[config(default = 0.2)]
    pub valid_share: f64,
    /// How many epochs without a lower validation loss the run puts up with.
    /// Nought never stops early.
    #[config(default = 15)]
    pub patience: usize,
    /// What the samples and the division of a split come out of.
    #[config(default = 0)]
    pub seed: u64,
}

impl TerrainTrainingConfig {
    /// The network.
    pub fn network(&self) -> IsTerrainConfig {
        IsTerrainConfig::new()
            .with_depth(self.depth)
            .with_base_channels(self.base_channels)
            .with_max_channels(self.max_channels)
    }

    /// The split a word of the configuration names.
    fn split(word: &str) -> Result<Split, String> {
        Split::parse(word).ok_or_else(|| format!("\"{word}\" is not a split: train, val or test"))
    }

    /// How the batches are made.
    pub fn batches(&self) -> Result<TerrainBatchSettings, String> {
        Ok(TerrainBatchSettings {
            long_side: self.long_side,
            samples_per_map: self.samples_per_map,
            train_split: Self::split(&self.train_split)?,
            valid_split: Self::split(&self.valid_split)?,
            valid_share: self.valid_share,
            seed: self.seed,
            multiple: self.network().multiple(),
        })
    }

    /// Whether the run trains on the fixed test set: a first network for
    /// proposing masks, never to be scored.
    pub fn bootstrap(&self) -> bool {
        self.train_split == Split::Test.as_str()
    }
}

/// The network a run trains, and how it is scored: what a step needs.
#[derive(burn::module::Module, Debug)]
pub struct Trained {
    /// The network.
    pub net: IsTerrain,
    /// What the Dice loss counts for.
    pub dice_weight: f32,
}

/// What one step came to, counted on the device.
pub struct TerrainOutput {
    /// The loss.
    pub loss: Tensor<1>,
    /// How many pixels were answered right, at an even chance.
    pub correct: Tensor<1>,
    /// How many pixels there were.
    pub pixels: Tensor<1>,
    /// For not terrain and terrain, the pixels both the network and the mask
    /// put there.
    pub intersection: Tensor<1>,
    /// For each, the pixels either put there.
    pub union: Tensor<1>,
}

impl ItemLazy for TerrainOutput {
    fn sync(self) -> Result<Self, ExecutionError> {
        self.loss.device().flush()?;
        Ok(TerrainOutput {
            loss: self.loss.without_autodiff(),
            correct: self.correct.without_autodiff(),
            pixels: self.pixels.without_autodiff(),
            intersection: self.intersection.without_autodiff(),
            union: self.union.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for TerrainOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.loss.clone())
    }
}

impl Adaptor<PixelInput> for TerrainOutput {
    fn adapt(&self) -> PixelInput {
        PixelInput {
            correct: self.correct.clone(),
            pixels: self.pixels.clone(),
        }
    }
}

impl Adaptor<IouInput> for TerrainOutput {
    fn adapt(&self) -> IouInput {
        IouInput {
            intersection: self.intersection.clone(),
            union: self.union.clone(),
        }
    }
}

/// `log(1 + e^(−|z|)) + max(z, 0) − y·z`: the binary cross-entropy of logit
/// `z` against `y`, without overflow either way.
pub fn cross_entropy<const D: usize>(z: Tensor<D>, y: Tensor<D>) -> Tensor<D> {
    let softplus = z.clone().abs().neg().exp().log1p() + z.clone().clamp_min(0.0);
    softplus - y * z
}

/// The loss of `logits` against `target`, over the pixels `valid` says are
/// a picture's (all `[B, 1, H, W]`): the mean cross-entropy, plus
/// `dice_weight` times the mean over the pictures of each one's Dice loss.
pub fn loss(logits: Tensor<4>, target: Tensor<4>, valid: Tensor<4>, dice_weight: f32) -> Tensor<1> {
    let [batch, _, h, w] = logits.dims();
    let pixels = valid.clone().sum().clamp_min(1.0);
    let bce = cross_entropy(logits.clone(), target.clone())
        .mul(valid.clone())
        .sum()
        .div(pixels);
    if dice_weight == 0.0 {
        return bce;
    }
    let p = sigmoid(logits).mul(valid.clone()).reshape([batch, h * w]);
    let t = target.mul(valid).reshape([batch, h * w]);
    let both = p.clone().mul(t.clone()).sum_dim(1);
    let either = p.sum_dim(1) + t.sum_dim(1);
    let dice = ((both * 2.0 + 1.0) / (either + 1.0)).neg() + 1.0;
    bce + dice.mean() * dice_weight
}

impl Trained {
    /// One forward pass scored against a batch.
    pub fn forward_step(&self, batch: TerrainBatch) -> TerrainOutput {
        let logits = self.net.forward(batch.image);
        let loss = loss(
            logits.clone(),
            batch.target.clone(),
            batch.valid.clone(),
            self.dice_weight,
        );

        let valid = batch.valid;
        let said = logits
            .detach()
            .greater_equal_elem(0.0)
            .float()
            .mul(valid.clone());
        let truth = batch.target.mul(valid.clone());
        let not_said = valid.clone() - said.clone();
        let not_truth = valid.clone() - truth.clone();
        let terrain_both = said.clone().mul(truth.clone()).sum();
        let terrain_either = (said.clone() + truth.clone()).sum() - terrain_both.clone();
        let other_both = not_said.clone().mul(not_truth.clone()).sum();
        let other_either = (not_said + not_truth).sum() - other_both.clone();
        TerrainOutput {
            loss,
            correct: terrain_both.clone() + other_both.clone(),
            pixels: valid.sum(),
            intersection: Tensor::cat(vec![other_both, terrain_both], 0),
            union: Tensor::cat(vec![other_either, terrain_either], 0),
        }
    }
}

impl TrainStep for Trained {
    type Input = TerrainBatch;
    type Output = TerrainOutput;

    fn step(&self, batch: TerrainBatch) -> TrainOutput<TerrainOutput> {
        let output = self.forward_step(batch);
        TrainOutput::new(self, output.loss.backward(), output)
    }
}

impl InferenceStep for Trained {
    type Input = TerrainBatch;
    type Output = TerrainOutput;

    fn step(&self, batch: TerrainBatch) -> TerrainOutput {
        self.forward_step(batch)
    }
}

/// burn's once-an-epoch hook: moves the training samples on to the next
/// pass, stops the run when the validation loss has not improved for long
/// enough, and hands the device's idle memory back.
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

/// Trains a terrain network on the dataset in `dataset`, writing the run
/// into a folder of its own under `into`, evaluating its best epoch, and
/// returning the folder.
///
/// The run folder holds what an overprint run's does: `training.json`,
/// `architecture.txt`, `checkpoint/`, `train/` and `valid/` with every
/// epoch's metrics, `experiment.log` and `best.bpk`; and what [`evaluate`]
/// writes: `evaluation.json`, `scores.csv` and `masks/`.
pub fn train(
    dataset: &Path,
    into: &Path,
    config: TerrainTrainingConfig,
    device: Device,
    dashboard: bool,
    monitor: Option<Monitor>,
) -> Result<PathBuf, String> {
    let data = TerrainDataset::open(dataset).map_err(|e| e.to_string())?;
    let settings = config.batches()?;
    let (train_maps, valid_maps) = choose_maps(&data, &settings);
    if train_maps.is_empty() {
        return Err(format!(
            "{}: no map to train on in the {} split",
            dataset.display(),
            settings.train_split.as_str()
        ));
    }
    if valid_maps.is_empty() {
        return Err(format!(
            "{}: no map to validate against in the {} split{}",
            dataset.display(),
            settings.valid_split.as_str(),
            if settings.train_split == settings.valid_split {
                " (its maps all show one ground: they cannot be divided)"
            } else {
                ""
            }
        ));
    }
    if config.bootstrap() {
        println!(
            "the run trains on the test split, the fixed test set: it makes a first network to \
             propose masks with, and none of its scores is an evaluation"
        );
    }

    // Everything is changed at twice the size it ends at, then brought down.
    let work = config.long_side.saturating_mul(2);
    println!(
        "{}: reading {} maps to train on and {} to validate against",
        dataset.display(),
        train_maps.len(),
        valid_maps.len()
    );
    let train_loaded = Arc::new(load_all(&data, &train_maps, work, config.seed)?);
    let valid_loaded = Arc::new(load_all(&data, &valid_maps, work, config.seed)?);
    let train_set = TerrainSamples::training(train_loaded, settings.clone());
    let valid_set = TerrainSamples::validation(valid_loaded, settings.clone());
    let canvas = TerrainSamples::training_canvas(&settings);
    println!(
        "{} samples a pass ({} of each map, on {canvas}×{canvas} canvases, {} a step); \
         {} maps validated at a long side of {}",
        train_set.maps() * config.samples_per_map.max(1),
        config.samples_per_map.max(1),
        config.batch_size,
        valid_set.maps(),
        config.long_side
    );

    let run = run_directory(into, extract_type_name::<IsTerrain>())?;
    config
        .save(run.join("training.json"))
        .map_err(|e| format!("cannot write the configuration: {e}"))?;
    if let Some(monitor) = &monitor {
        monitor.set_run(&run);
    }
    println!("{}: the run", run.display());

    let autodiff = device.clone().autodiff();
    let model = Trained {
        net: config.network().init(&autodiff),
        dice_weight: config.dice_weight,
    };
    let architecture = run.join("architecture.txt");
    std::fs::write(&architecture, format!("{}\n", model.net))
        .map_err(|e| format!("cannot write {}: {e}", architecture.display()))?;

    let multiple = settings.multiple;
    let steps_per_epoch =
        (train_set.maps() * config.samples_per_map.max(1)).div_ceil(config.batch_size.max(1));
    let steps = config.epochs * steps_per_epoch.max(1);
    let pass = train_set.pass();
    let gate = monitor.as_ref().map(Monitor::gate).unwrap_or_default();
    let train_loader = DataLoaderBuilder::new(TerrainBatcher::new(multiple))
        .batch_size(config.batch_size.max(1))
        .num_workers(config.workers)
        .shuffle(config.seed)
        .build(Gated::new(train_set, gate.clone()));
    // One map a step: each is its own size.
    let valid_loader =
        DataLoaderBuilder::new(TerrainBatcher::cleaning_each_pass(multiple, pass.clone()))
            .batch_size(1)
            .num_workers(config.workers)
            .build(Gated::new(valid_set, gate));

    let learner = Learner::new(
        model,
        AdamWConfig::new()
            .with_weight_decay(config.weight_decay as f32)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(GRADIENT_NORM)))
            .init(),
        WarmupCosine::new(config.learning_rate, steps),
    );
    let mut training = SupervisedTraining::new(&run, train_loader, valid_loader)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_train_numeric(PixelAccuracyMetric::new())
        .metric_valid_numeric(PixelAccuracyMetric::new())
        .metric_train_numeric(MeanIouMetric::new())
        .metric_valid_numeric(MeanIouMetric::new());
    for (index, name) in CLASSES.iter().enumerate() {
        training = training
            .metric_train_numeric(ClassIouMetric::new(index, name))
            .metric_valid_numeric(ClassIouMetric::new(index, name));
    }
    let stopping = (config.patience > 0).then(|| {
        MetricEarlyStoppingStrategy::new(
            &LossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            MetricSplit::Valid,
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
                    MetricSplit::Valid,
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

    let evaluation = evaluate(&run, &data, &config, &weights, &device)?;
    for part in &evaluation.parts {
        println!(
            "{}: {} {} maps: IoU of terrain {:.1}% (mean over the maps {:.1}%), border within \
             {} mm {:.1}%",
            run.join(EVALUATION_FILE).display(),
            part.maps,
            part.name,
            100.0 * part.iou,
            100.0 * part.mean_map_iou,
            evaluation.border_mm,
            100.0 * part.border,
        );
    }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_perfect_answer_costs_next_to_nothing_and_padding_nothing() {
        let device = Device::flex();
        // One picture of two pixels and two of padding.
        let target = Tensor::<4>::from_floats([[[[1.0, 0.0, 1.0, 1.0]]]], &device);
        let valid = Tensor::<4>::from_floats([[[[1.0, 1.0, 0.0, 0.0]]]], &device);
        let right = Tensor::<4>::from_floats([[[[20.0, -20.0, -20.0, -20.0]]]], &device);
        let wrong = Tensor::<4>::from_floats([[[[-20.0, 20.0, -20.0, -20.0]]]], &device);
        let good: f32 = loss(right, target.clone(), valid.clone(), 1.0).into_scalar();
        let bad: f32 = loss(wrong, target, valid, 1.0).into_scalar();
        assert!(good < 0.01, "{good}");
        assert!(bad > 10.0, "{bad}");
    }

    #[test]
    fn the_counts_are_of_the_picture_only() {
        let device = Device::flex();
        let model = Trained {
            net: IsTerrainConfig::new().init(&device),
            dice_weight: 1.0,
        };
        let batch = TerrainBatch {
            image: Tensor::zeros([1, 3, 32, 32], &device),
            target: Tensor::ones([1, 1, 32, 32], &device),
            valid: Tensor::zeros([1, 1, 32, 32], &device).slice_assign(
                [0..1, 0..1, 0..32, 0..16],
                Tensor::ones([1, 1, 32, 16], &device),
            ),
        };
        let out = model.forward_step(batch);
        let pixels: f32 = out.pixels.into_scalar();
        assert_eq!(pixels, 512.0);
        let union: Vec<f32> = out.union.into_data().iter::<f32>().collect();
        // Every pixel of the picture is terrain, so the terrain's union is
        // all of it, whatever the network said.
        assert_eq!(union[1], 512.0);
    }

    #[test]
    fn a_bootstrap_run_trains_on_the_test_split() {
        let config = TerrainTrainingConfig::new()
            .with_train_split("test".to_string())
            .with_valid_split("test".to_string());
        assert!(config.bootstrap());
        assert!(!TerrainTrainingConfig::new().bootstrap());
        assert!(TerrainTrainingConfig::new()
            .with_train_split("nope".to_string())
            .batches()
            .is_err());
    }
}
