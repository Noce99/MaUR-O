//! A trained overprint network put to the maps it never trained on: the
//! threshold chosen on the validation maps, the test maps scored at it.
//!
//! A course the network misses leaves a map dirty for every later step, and
//! a clean map it flags only costs a look, so the threshold is the highest
//! which still finds [`OverprintTrainingConfig::recall`] of the validation
//! maps' courses. The test maps are then scored at it, once, and what it got
//! wrong is written down to be looked at:
//!
//! ```text
//! evaluation.json        the threshold, and the scores of both splits
//! scores.csv             every validation and test map: its answer, its chance
//! mistakes.csv           the test maps the threshold got wrong
//! mistakes/<key>.png     each of them, with the heat map over it in red
//! ```

use std::fmt::Write as _;
use std::path::Path;

use burn::config::Config;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use image::imageops::{self, FilterType};
use image::RgbImage;
use serde::Serialize;

use super::batches::{canvas_up, fit_scale, landscape, normalize, CELL, PAPER};
use super::data::{Answer, OverprintDataset, Split};
use super::net::pool;
use super::training::{auc, average_precision, OverprintTrainingConfig, Trained};
use crate::net::predict::load_weights;

/// The scores of a run, beside its other files.
pub const EVALUATION_FILE: &str = "evaluation.json";

/// Every map's chance.
pub const SCORES_FILE: &str = "scores.csv";

/// The test maps the threshold got wrong.
pub const MISTAKES_FILE: &str = "mistakes.csv";

/// Their pictures, the heat map over each.
pub const MISTAKES_DIR: &str = "mistakes";

/// How long the long side of a mistake's picture is at most.
const MISTAKE_SIDE: u32 = 1600;

/// What one map was read as.
pub struct Reading {
    /// The chance that a course is printed on it.
    pub probability: f64,
    /// The chance of a course in each cell of the heat map, row by row.
    pub heat: Vec<f32>,
    /// How many cells across and down.
    pub cells: (usize, usize),
    /// The size the map was read at, in pixels.
    pub size: (u32, u32),
}

/// A run folder's configuration and network, with the weights in `weights`.
pub fn load_run(
    run: &Path,
    weights: &Path,
    device: &Device,
) -> Result<(Trained, OverprintTrainingConfig), String> {
    let file = run.join("training.json");
    let config = OverprintTrainingConfig::load(&file)
        .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let model = Trained {
        net: config.network().init(device),
        sharpness: config.sharpness,
        cell_loss_weight: config.cell_loss_weight,
    };
    Ok((load_weights(model, weights)?, config))
}

/// Reads `image` with `model`, scaled down to at most `max_pixels` first (and
/// to a canvas a GPU can take, see [`fit_scale`]) and
/// turned to lie landscape, as training reads maps: the heat map is of the
/// map turned so.
pub fn read_map(model: &Trained, image: &RgbImage, max_pixels: usize, device: &Device) -> Reading {
    let (w, h) = image.dimensions();
    let s = fit_scale(w, h, max_pixels, 1.0);
    let scaled;
    let image = if s < 1.0 {
        scaled = imageops::resize(
            image,
            ((w as f64 * s).round() as u32).max(1),
            ((h as f64 * s).round() as u32).max(1),
            FilterType::Triangle,
        );
        &scaled
    } else {
        image
    };
    // Landscape, on a canvas whose sides are whole steps, as in training:
    // a GPU meets a few shapes of tensor rather than one a map.
    let (image, _) = landscape(image.clone(), None);
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (width, height) = (canvas_up(w), canvas_up(h));
    let plane = width * height;
    let mut values = vec![PAPER; 3 * plane];
    for (x, y, pixel) in image.enumerate_pixels() {
        for c in 0..3 {
            values[c * plane + y as usize * width + x as usize] = normalize(pixel.0[c]);
        }
    }
    let (cw, ch) = (width / CELL, height / CELL);
    let valid: Vec<f32> = (0..ch)
        .flat_map(|cy| (0..cw).map(move |cx| (cx * CELL < w && cy * CELL < h) as u8 as f32))
        .collect();
    let input = Tensor::<4>::from_data(TensorData::new(values, [1, 3, height, width]), device);
    let valid_t = Tensor::<4>::from_data(TensorData::new(valid.clone(), [1, 1, ch, cw]), device);
    let logits = model.net.forward(input);
    let map: f32 = sigmoid(pool(logits.clone(), valid_t, model.sharpness)).into_scalar();
    let heat: Vec<f32> = sigmoid(logits)
        .into_data()
        .iter::<f32>()
        .zip(&valid)
        .map(|(p, v)| p * v)
        .collect();
    Reading {
        probability: f64::from(map),
        heat,
        cells: (cw, ch),
        size: (w as u32, h as u32),
    }
}

/// How a split fared at a threshold.
#[derive(Clone, Debug, Serialize)]
pub struct Scores {
    /// How many maps.
    pub maps: usize,
    /// How many of them have a course.
    pub courses: usize,
    /// Courses found.
    pub true_positives: usize,
    /// Clean maps flagged.
    pub false_positives: usize,
    /// Clean maps passed.
    pub true_negatives: usize,
    /// Courses missed.
    pub false_negatives: usize,
    /// The share of the courses found.
    pub recall: f64,
    /// The share of the maps flagged which have a course.
    pub precision: f64,
    /// The share answered right.
    pub accuracy: f64,
    /// The area under the ROC curve, whatever the threshold.
    pub auc: f64,
    /// The average precision, whatever the threshold.
    pub average_precision: f64,
}

/// A threshold, and how both splits fared at it.
#[derive(Clone, Debug, Serialize)]
pub struct Evaluation {
    /// A map is said to have a course from this chance up.
    pub threshold: f64,
    /// The share of the validation courses it was chosen to find.
    pub recall_target: f64,
    /// The weights read.
    pub weights: String,
    /// The validation maps'.
    pub val: Scores,
    /// The test maps'.
    pub test: Scores,
}

/// The highest threshold which finds `recall` of the courses in `scored`
/// (a chance and whether it is a course); an even chance without courses.
pub fn choose_threshold(scored: &[(f64, bool)], recall: f64) -> f64 {
    let mut courses: Vec<f64> = scored.iter().filter(|s| s.1).map(|s| s.0).collect();
    if courses.is_empty() {
        return 0.5;
    }
    courses.sort_by(|a, b| b.total_cmp(a));
    let needed = ((recall * courses.len() as f64).ceil() as usize).clamp(1, courses.len());
    courses[needed - 1]
}

/// How `scored` fares at `threshold`.
pub fn scores(scored: &[(f64, bool)], threshold: f64) -> Scores {
    let count = |flagged: bool, course: bool| {
        scored
            .iter()
            .filter(|(p, c)| (*p >= threshold) == flagged && *c == course)
            .count()
    };
    let (tp, fp, tn, fn_) = (
        count(true, true),
        count(true, false),
        count(false, false),
        count(false, true),
    );
    let share = |a: usize, b: usize| {
        if a + b == 0 {
            f64::NAN
        } else {
            a as f64 / (a + b) as f64
        }
    };
    Scores {
        maps: scored.len(),
        courses: tp + fn_,
        true_positives: tp,
        false_positives: fp,
        true_negatives: tn,
        false_negatives: fn_,
        recall: share(tp, fn_),
        precision: share(tp, fp),
        accuracy: share(tp + tn, fp + fn_),
        auc: auc(scored),
        average_precision: average_precision(scored),
    }
}

/// The map, smaller and landscape as it was read, with the heat map over it
/// in red.
fn heat_picture(image: &RgbImage, reading: &Reading) -> RgbImage {
    let (image, _) = landscape(image.clone(), None);
    let image = &image;
    let (w, h) = image.dimensions();
    let s = (f64::from(MISTAKE_SIDE) / f64::from(w.max(h))).min(1.0);
    let (nw, nh) = (
        ((f64::from(w) * s).round() as u32).max(1),
        ((f64::from(h) * s).round() as u32).max(1),
    );
    let mut out = imageops::resize(image, nw, nh, FilterType::Triangle);
    let (cw, ch) = reading.cells;
    let (rw, rh) = (f64::from(reading.size.0), f64::from(reading.size.1));
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let cx = ((f64::from(x) + 0.5) / f64::from(nw) * rw / CELL as f64) as usize;
        let cy = ((f64::from(y) + 0.5) / f64::from(nh) * rh / CELL as f64) as usize;
        let heat = reading.heat[cy.min(ch - 1) * cw + cx.min(cw - 1)];
        let a = 0.7 * heat;
        let red = [255.0, 0.0, 0.0];
        for (value, ink) in pixel.0.iter_mut().zip(red) {
            *value = (f32::from(*value) * (1.0 - a) + ink * a).round() as u8;
        }
    }
    out
}

/// Reads every validation and test map with the weights in `weights`,
/// chooses the threshold on validation, scores both splits at it, and writes
/// what it found into `run` (see the module's documentation).
pub fn evaluate(
    run: &Path,
    dataset: &OverprintDataset,
    config: &OverprintTrainingConfig,
    weights: &Path,
    device: &Device,
) -> Result<Evaluation, String> {
    let model = load_weights(
        Trained {
            net: config.network().init(device),
            sharpness: config.sharpness,
            cell_loss_weight: config.cell_loss_weight,
        },
        weights,
    )?;
    let mut read = Vec::new();
    for map in dataset
        .maps
        .iter()
        .filter(|m| matches!(m.split, Split::Val | Split::Test))
    {
        let image = dataset.image(map).map_err(|e| e.to_string())?;
        let reading = read_map(&model, &image, config.max_pixels, device);
        read.push((map, reading));
    }
    let scored = |split: Split| -> Vec<(f64, bool)> {
        read.iter()
            .filter(|(m, _)| m.split == split)
            .map(|(m, r)| (r.probability, m.answer == Answer::Course))
            .collect()
    };
    let threshold = choose_threshold(&scored(Split::Val), config.recall);
    let evaluation = Evaluation {
        threshold,
        recall_target: config.recall,
        weights: weights.display().to_string(),
        val: scores(&scored(Split::Val), threshold),
        test: scores(&scored(Split::Test), threshold),
    };

    let write = |name: &str, text: String| {
        let path = run.join(name);
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    };
    write(
        EVALUATION_FILE,
        serde_json::to_string_pretty(&evaluation).map_err(|e| e.to_string())? + "\n",
    )?;
    let mut all = String::from("split,key,answer,probability,flagged\n");
    let mut mistakes = String::from("key,answer,probability\n");
    let pictures = run.join(MISTAKES_DIR);
    for (map, reading) in &read {
        let flagged = reading.probability >= threshold;
        writeln!(
            all,
            "{},{},{},{:.6},{}",
            map.split.as_str(),
            map.key,
            map.answer.as_str(),
            reading.probability,
            flagged
        )
        .ok();
        if map.split == Split::Test && flagged != (map.answer == Answer::Course) {
            writeln!(
                mistakes,
                "{},{},{:.6}",
                map.key,
                map.answer.as_str(),
                reading.probability
            )
            .ok();
            std::fs::create_dir_all(&pictures)
                .map_err(|e| format!("cannot make {}: {e}", pictures.display()))?;
            let image = dataset.image(map).map_err(|e| e.to_string())?;
            let path = pictures.join(format!("{}.png", map.key));
            heat_picture(&image, reading)
                .save(&path)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        }
    }
    write(SCORES_FILE, all)?;
    write(MISTAKES_FILE, mistakes)?;
    Ok(evaluation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threshold_finds_the_share_of_courses_asked_for() {
        let scored = [
            (0.9, true),
            (0.7, false),
            (0.6, true),
            (0.3, true),
            (0.2, false),
            (0.1, true),
        ];
        assert_eq!(choose_threshold(&scored, 0.5), 0.6);
        assert_eq!(choose_threshold(&scored, 0.75), 0.3);
        assert_eq!(choose_threshold(&scored, 1.0), 0.1);
        let at = scores(&scored, 0.3);
        assert_eq!((at.true_positives, at.false_positives), (3, 1));
        assert_eq!((at.true_negatives, at.false_negatives), (1, 1));
        assert_eq!(at.recall, 0.75);
        assert_eq!(at.precision, 0.75);
        assert_eq!(choose_threshold(&[(0.4, false)], 0.98), 0.5);
    }
}
