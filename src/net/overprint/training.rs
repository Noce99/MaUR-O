//! What the overprint network is scored on, and the loop which trains it.
//!
//! # The loss
//!
//! Two binary cross-entropies, added:
//!
//! * **the map's**: its answer against the heat map pooled into one logit
//!   ([`super::net::pool`]), each map weighted (a real map with a course
//!   counts [`OverprintTrainingConfig::course_weight`] times, being the
//!   rarest and the realest);
//! * **the heat map's**, times [`OverprintTrainingConfig::cell_loss_weight`]:
//!   each cell against its target where it is known (see
//!   [`super::batches`]), a cell of a drawn course weighing
//!   [`OverprintTrainingConfig::positive_cell_weight`].
//!
//! # What is reported
//!
//! The loss; and over the epoch's real maps only (the synthetic ones would
//! flatter it), the share answered right at an even chance (**Accuracy**),
//! the area under the ROC curve (**AUC**) and the average precision
//! (**AP**): how well the maps with a course are put above the clean ones,
//! whatever threshold is chosen afterwards. The best epoch is the one with
//! the lowest validation loss.
//!
//! # After the run
//!
//! [`super::evaluate`] reads the validation and test maps with the best
//! epoch's weights, chooses the threshold on validation and scores the test
//! at it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::config::Config;
use burn::data::dataloader::DataLoaderBuilder;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::extract_type_name;
use burn::optim::AdamWConfig;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, ExecutionError, Tensor, TensorReadError};
use burn::train::checkpoint::{
    ComposedCheckpointingStrategy, KeepLastNCheckpoints, MetricCheckpointingStrategy,
};
use burn::train::metric::store::{Aggregate, Direction, EventStoreClient, Split as MetricSplit};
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

use super::batches::{
    BatchSettings, OverprintBatch, OverprintBatcher, OverprintBatches, MAX_BATCH_PIXELS,
};
use super::data::{Answer, OverprintDataset, Split};
use super::evaluate::{evaluate, EVALUATION_FILE};
use super::net::{pool, HasCourse, HasCourseConfig, BLOCKS, CHANNELS};
use crate::net::data::Pass;
use crate::net::monitor::{Gated, Monitor};
use crate::net::predict::save_weights;
use crate::net::training::{
    best_epoch, group_checkpoints, number_epochs, run_directory, QuietFileLogger, WarmupCosine,
    BEST_WEIGHTS, GRADIENT_NORM, KEPT_CHECKPOINTS,
};

/// What an overprint network's run is to be.
#[derive(Config, Debug)]
pub struct OverprintTrainingConfig {
    /// The stem's width, then each stage's.
    #[config(default = "CHANNELS")]
    pub channels: [usize; 4],
    /// How many residual blocks each stage has.
    #[config(default = "BLOCKS")]
    pub blocks: usize,
    /// How many passes over the training maps.
    #[config(default = 40)]
    pub epochs: usize,
    /// At most this many maps a batch.
    #[config(default = 6)]
    pub batch_size: usize,
    /// At most this many pixels a batch, the padding included.
    #[config(default = 6_000_000)]
    pub batch_pixels: usize,
    /// A map larger than this many pixels is scaled down to it, in training
    /// and when read.
    #[config(default = 5_000_000)]
    pub max_pixels: usize,
    /// How many threads read and draw maps ahead of the arithmetic.
    #[config(default = 4)]
    pub workers: usize,
    /// The peak learning rate.
    #[config(default = 1.0e-3)]
    pub learning_rate: f64,
    /// AdamW's weight decay.
    #[config(default = 1.0e-4)]
    pub weight_decay: f64,
    /// The smallest a training batch is scaled to.
    #[config(default = 0.8)]
    pub min_scale: f64,
    /// The largest.
    #[config(default = 1.1)]
    pub max_scale: f64,
    /// How far brightness and contrast are varied, either way.
    #[config(default = 0.1)]
    pub color_jitter: f32,
    /// What a real map with a course counts for, against one for any other.
    #[config(default = 2.0)]
    pub course_weight: f32,
    /// What a cell of a drawn course counts for in the heat map's loss.
    #[config(default = 5.0)]
    pub positive_cell_weight: f32,
    /// What the heat map's loss counts for against the map's.
    #[config(default = 1.0)]
    pub cell_loss_weight: f32,
    /// How close the pooling is to the maximum (see [`pool`]).
    #[config(default = 8.0)]
    pub sharpness: f64,
    /// The share of the validation maps with a course the threshold is
    /// chosen to find.
    #[config(default = 0.98)]
    pub recall: f64,
    /// How many epochs without a lower validation loss the run puts up with.
    /// Nought never stops early.
    #[config(default = 10)]
    pub patience: usize,
    /// What the courses, the looks and the variations come out of.
    #[config(default = 0)]
    pub seed: u64,
}

impl OverprintTrainingConfig {
    /// The network.
    pub fn network(&self) -> HasCourseConfig {
        HasCourseConfig::new()
            .with_channels(self.channels)
            .with_blocks(self.blocks)
    }

    /// How the batches are made.
    pub fn batches(&self) -> BatchSettings {
        BatchSettings {
            batch_size: self.batch_size,
            batch_pixels: self.batch_pixels,
            max_pixels: self.max_pixels,
            scale: (self.min_scale, self.max_scale),
            color_jitter: self.color_jitter,
            course_weight: self.course_weight,
            positive_cell_weight: self.positive_cell_weight,
            seed: self.seed,
        }
    }
}

/// The network a run trains, and how it is scored: what a step needs.
#[derive(burn::module::Module, Debug)]
pub struct Trained {
    /// The network.
    pub net: HasCourse,
    /// How close the pooling is to the maximum.
    pub sharpness: f64,
    /// What the heat map's loss counts for.
    pub cell_loss_weight: f32,
}

/// What one step came to.
pub struct OverprintOutput {
    /// The loss.
    pub loss: Tensor<1>,
    /// Each map's chance of a course, `[B]`.
    pub probability: Tensor<1>,
    /// Each map's answer, `[B]`.
    pub label: Tensor<1>,
    /// One for a real map, `[B]`.
    pub real: Tensor<1>,
}

impl ItemLazy for OverprintOutput {
    fn sync(self) -> Result<Self, ExecutionError> {
        self.loss.device().flush()?;
        Ok(OverprintOutput {
            loss: self.loss.without_autodiff(),
            probability: self.probability.without_autodiff(),
            label: self.label.without_autodiff(),
            real: self.real.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for OverprintOutput {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.loss.clone())
    }
}

/// What the ranking metrics are fed: each map's chance, answer and whether
/// it is real.
pub struct ScoreInput {
    probability: Tensor<1>,
    label: Tensor<1>,
    real: Tensor<1>,
}

impl Adaptor<ScoreInput> for OverprintOutput {
    fn adapt(&self) -> ScoreInput {
        ScoreInput {
            probability: self.probability.clone(),
            label: self.label.clone(),
            real: self.real.clone(),
        }
    }
}

/// `log(1 + e^(−|z|)) + max(z, 0) − y·z`: the binary cross-entropy of logit
/// `z` against `y`, without overflow either way.
fn cross_entropy<const D: usize>(z: Tensor<D>, y: Tensor<D>) -> Tensor<D> {
    let softplus = z.clone().abs().neg().exp().log1p() + z.clone().clamp_min(0.0);
    softplus - y * z
}

impl Trained {
    /// One forward pass scored against a batch.
    pub fn forward_step(&self, batch: OverprintBatch) -> OverprintOutput {
        let logits = self.net.forward(batch.image);
        let map = pool(logits.clone(), batch.valid, self.sharpness);

        let weight_total = batch.weight.clone().sum().clamp_min(1.0e-6);
        let map_loss = cross_entropy(map.clone(), batch.label.clone())
            .mul(batch.weight)
            .sum()
            .div(weight_total);
        let cell_total = batch.cell_weight.clone().sum().clamp_min(1.0);
        let cell_loss = cross_entropy(logits, batch.cell_target)
            .mul(batch.cell_weight)
            .sum()
            .div(cell_total);
        let loss = map_loss + cell_loss * self.cell_loss_weight;

        OverprintOutput {
            loss,
            probability: sigmoid(map.detach()),
            label: batch.label,
            real: batch.real,
        }
    }
}

impl TrainStep for Trained {
    type Input = OverprintBatch;
    type Output = OverprintOutput;

    fn step(&self, batch: OverprintBatch) -> TrainOutput<OverprintOutput> {
        let output = self.forward_step(batch);
        TrainOutput::new(self, output.loss.backward(), output)
    }
}

impl InferenceStep for Trained {
    type Input = OverprintBatch;
    type Output = OverprintOutput;

    fn step(&self, batch: OverprintBatch) -> OverprintOutput {
        self.forward_step(batch)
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

/// The area under the ROC curve of `scored` (a chance and whether it is a
/// course): the chance that a course is put above a clean map, ties counting
/// half. Not a number without both.
pub fn auc(scored: &[(f64, bool)]) -> f64 {
    let mut sorted: Vec<(f64, bool)> = scored.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let positives = sorted.iter().filter(|s| s.1).count() as f64;
    let negatives = sorted.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return f64::NAN;
    }
    // The ranks, ties sharing their mean rank.
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && sorted[j].0 == sorted[i].0 {
            j += 1;
        }
        let mean_rank = (i + 1 + j) as f64 / 2.0;
        rank_sum += sorted[i..j].iter().filter(|s| s.1).count() as f64 * mean_rank;
        i = j;
    }
    (rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
}

/// The average precision of `scored`: the precision at each course, the
/// maps ranked from the likeliest down, averaged over the courses. Not a
/// number without a course.
pub fn average_precision(scored: &[(f64, bool)]) -> f64 {
    let mut sorted: Vec<(f64, bool)> = scored.to_vec();
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
    let positives = sorted.iter().filter(|s| s.1).count();
    if positives == 0 {
        return f64::NAN;
    }
    let mut found = 0;
    let mut total = 0.0;
    for (rank, (_, course)) in sorted.iter().enumerate() {
        if *course {
            found += 1;
            total += found as f64 / (rank + 1) as f64;
        }
    }
    total / positives as f64
}

/// Which ranking figure a [`RankingMetric`] reports.
#[derive(Clone, Copy, Debug)]
pub enum Ranking {
    /// The share answered right at an even chance.
    Accuracy,
    /// The area under the ROC curve.
    Auc,
    /// The average precision.
    Ap,
}

/// A figure over the epoch's real maps so far.
#[derive(Clone)]
pub struct RankingMetric {
    name: MetricName,
    ranking: Ranking,
    scored: Vec<(f64, bool)>,
}

impl RankingMetric {
    /// The metric reporting `ranking`.
    pub fn new(ranking: Ranking) -> RankingMetric {
        let name = match ranking {
            Ranking::Accuracy => "Accuracy",
            Ranking::Auc => "AUC",
            Ranking::Ap => "AP",
        };
        RankingMetric {
            name: Arc::new(name.to_string()),
            ranking,
            scored: Vec::new(),
        }
    }

    fn value(&self) -> f64 {
        match self.ranking {
            Ranking::Accuracy => {
                if self.scored.is_empty() {
                    f64::NAN
                } else {
                    let right = self
                        .scored
                        .iter()
                        .filter(|(p, course)| (*p >= 0.5) == *course)
                        .count();
                    100.0 * right as f64 / self.scored.len() as f64
                }
            }
            Ranking::Auc => 100.0 * auc(&self.scored),
            Ranking::Ap => 100.0 * average_precision(&self.scored),
        }
    }

    fn entry(&self, final_entry: bool) -> SerializedEntry {
        let value = self.value();
        let serialized = if final_entry {
            NumericEntry::Final(value).serialize()
        } else {
            NumericEntry::Aggregated {
                aggregated_value: value,
                count: 1,
            }
            .serialize()
        };
        SerializedEntry::new(format!("{value:.1} %"), serialized)
    }
}

impl Metric for RankingMetric {
    type Input = ScoreInput;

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
        input: &ScoreInput,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        let probability = numbers(&input.probability)?;
        let label = numbers(&input.label)?;
        let real = numbers(&input.real)?;
        for ((p, l), r) in probability.into_iter().zip(label).zip(real) {
            if r > 0.5 {
                self.scored.push((p, l > 0.5));
            }
        }
        Ok(self.entry(false))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        Ok(self.entry(true))
    }

    fn clear(&mut self) {
        self.scored.clear();
    }
}

impl Numeric for RankingMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Aggregated {
            aggregated_value: RankingMetric::value(self),
            count: 1,
        })
    }

    fn running_value(&self) -> Option<NumericEntry> {
        Numeric::value(self)
    }

    fn final_value(&self) -> NumericEntry {
        NumericEntry::Final(RankingMetric::value(self))
    }
}

/// burn's once-an-epoch hook: moves the training maps on to the next pass
/// (new courses, new looks), stops the run when the validation loss has not
/// improved for long enough, and hands the device's idle memory back.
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

/// Trains an overprint network on the dataset in `dataset`, writing the run
/// into a folder of its own under `into`, evaluating its best epoch on the
/// validation and test maps, and returning the folder.
///
/// The run folder holds what a U-Net run's does (see
/// [`crate::net::training::train`]): `training.json`, `architecture.txt`,
/// `checkpoint/`, `train/` and `valid/` with every epoch's metrics,
/// `experiment.log` and `best.bpk`; and what [`evaluate`] writes:
/// `evaluation.json`, `scores.csv`, `mistakes.csv` and `mistakes/`.
pub fn train(
    dataset: &Path,
    into: &Path,
    config: OverprintTrainingConfig,
    device: Device,
    dashboard: bool,
    monitor: Option<Monitor>,
) -> Result<PathBuf, String> {
    let data = Arc::new(OverprintDataset::open(dataset).map_err(|e| e.to_string())?);
    let counts = data.counts();
    let count = |split, answer| counts.get(&(split, answer)).copied().unwrap_or(0);
    for split in [Split::Train, Split::Val] {
        if count(split, Answer::Course) == 0 || count(split, Answer::Clean) == 0 {
            return Err(format!(
                "{}: the {} split needs maps with a course and clean ones",
                dataset.display(),
                split.as_str()
            ));
        }
    }
    let settings = config.batches();
    let train_set = OverprintBatches::training(data.clone(), settings.clone());
    let valid_set = OverprintBatches::real(data.clone(), Split::Val, settings.clone());
    let largest = train_set
        .plan()
        .iter()
        .chain(valid_set.plan())
        .map(|b| b.canvas.0 * b.canvas.1 * b.slots)
        .max()
        .unwrap_or(0);
    if largest > MAX_BATCH_PIXELS {
        return Err(format!(
            "a batch of {largest} pixels is more than the {MAX_BATCH_PIXELS} a GPU's convolution \
             can take: lower --batch-pixels, or --max-pixels (the largest maps are laid on a \
             canvas of their own, rounded up)"
        ));
    }
    println!(
        "{}: {} maps, {} of them with a course; {} to train on ({} with a course) and a course \
         drawn onto each of the {} clean ones, in {} batches; {} to validate against ({} with a \
         course) in {} batches",
        dataset.display(),
        data.maps.len(),
        data.maps
            .iter()
            .filter(|m| m.answer == Answer::Course)
            .count(),
        count(Split::Train, Answer::Course) + count(Split::Train, Answer::Clean),
        count(Split::Train, Answer::Course),
        count(Split::Train, Answer::Clean),
        train_set.plan().len(),
        count(Split::Val, Answer::Course) + count(Split::Val, Answer::Clean),
        count(Split::Val, Answer::Course),
        valid_set.plan().len(),
    );

    let run = run_directory(into, extract_type_name::<HasCourse>())?;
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
        sharpness: config.sharpness,
        cell_loss_weight: config.cell_loss_weight,
    };
    let architecture = run.join("architecture.txt");
    std::fs::write(&architecture, format!("{}\n", model.net))
        .map_err(|e| format!("cannot write {}: {e}", architecture.display()))?;

    let steps = config.epochs * train_set.plan().len().max(1);
    let pass = train_set.pass();
    let gate = monitor.as_ref().map(Monitor::gate).unwrap_or_default();
    // One item is one batch, already grouped by size.
    let train_loader = DataLoaderBuilder::new(OverprintBatcher::default())
        .batch_size(1)
        .num_workers(config.workers)
        .shuffle(config.seed)
        .build(Gated::new(train_set, gate.clone()));
    let valid_loader = DataLoaderBuilder::new(OverprintBatcher::cleaning_each_pass(pass.clone()))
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
        .metric_valid_numeric(LossMetric::new());
    for ranking in [Ranking::Accuracy, Ranking::Auc, Ranking::Ap] {
        training = training
            .metric_train_numeric(RankingMetric::new(ranking))
            .metric_valid_numeric(RankingMetric::new(ranking));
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
    println!(
        "{}: threshold {:.3} (chosen on validation to find {:.0}% of its courses); test: recall \
         {:.1}%, precision {:.1}%, AP {:.1}%, AUC {:.1}%, {} mistakes",
        run.join(EVALUATION_FILE).display(),
        evaluation.threshold,
        100.0 * config.recall,
        100.0 * evaluation.test.recall,
        100.0 * evaluation.test.precision,
        100.0 * evaluation.test.average_precision,
        100.0 * evaluation.test.auc,
        evaluation.test.false_negatives + evaluation.test.false_positives,
    );
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_and_ap_count_what_they_should() {
        let perfect = [(0.9, true), (0.8, true), (0.2, false), (0.1, false)];
        assert_eq!(auc(&perfect), 1.0);
        assert_eq!(average_precision(&perfect), 1.0);
        let swapped = [(0.9, false), (0.8, true), (0.2, true), (0.1, false)];
        assert_eq!(auc(&swapped), 0.5);
        // Courses at ranks 2 and 3: (1/2 + 2/3) / 2.
        assert!((average_precision(&swapped) - (0.5 + 2.0 / 3.0) / 2.0).abs() < 1e-12);
        let tied = [(0.5, true), (0.5, false)];
        assert_eq!(auc(&tied), 0.5);
        assert!(auc(&[(0.5, true)]).is_nan());
    }

    #[test]
    fn the_cross_entropy_is_finite_far_out_and_right_near_nought() {
        let device = Device::flex();
        let z = Tensor::<1>::from_floats([0.0, 100.0, -100.0], &device);
        let y = Tensor::<1>::from_floats([1.0, 1.0, 1.0], &device);
        let loss: Vec<f32> = cross_entropy(z, y).into_data().iter::<f32>().collect();
        assert!((loss[0] - std::f32::consts::LN_2).abs() < 1e-6);
        assert!(loss[1].abs() < 1e-6);
        assert!((loss[2] - 100.0).abs() < 1e-3);
    }
}
