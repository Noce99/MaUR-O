//! A trained terrain network put to maps it never trained on, and the one
//! way a map is read ([`read_mask`]), shared with [`super::predict`].
//!
//! Each map is read at the run's long side, its answer brought back to the
//! map's own size and cut at an even chance, and scored against its mask:
//!
//! * the **IoU of terrain**, over all the maps' pixels together and as the
//!   mean of each map's;
//! * the **border**: the share of the mask's border which the answer's runs
//!   within [`BORDER_MM`] of paper of. A hand drawn border is itself only
//!   good to about a millimetre, so this, not the IoU, is what says whether
//!   an answer would need correcting.
//!
//! The maps scored are the validation maps, then the test maps where the
//! run did not train on them.
//!
//! ```text
//! evaluation.json        the scores of each part
//! scores.csv             every map: its part, its IoU, its border, the shares of terrain
//! errors/<key>.png       each map, red where terrain was missed, blue where it was made up
//! ```

use std::fmt::Write as _;
use std::path::Path;

use burn::config::Config;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use image::imageops::{self, FilterType};
use image::{GrayImage, Luma, Rgb, RgbImage};
use serde::Serialize;

use super::augment::TERRAIN;
use super::batches::{choose_maps, round_up};
use super::data::{TerrainDataset, TerrainMap};
use super::training::{TerrainTrainingConfig, Trained};
use crate::net::overprint::batches::{normalize, PAPER};
use crate::net::overprint::data::Split;
use crate::net::predict::load_weights;

/// The scores of a run, beside its other files.
pub const EVALUATION_FILE: &str = "evaluation.json";

/// Every map's scores.
pub const SCORES_FILE: &str = "scores.csv";

/// Each map's errors drawn over it.
pub const ERRORS_DIR: &str = "errors";

/// How far from the mask's border the answer's may run and count, in mm of
/// paper.
pub const BORDER_MM: f64 = 1.0;

/// The paper resolution assumed for a map whose own is unknown, in pixels
/// per mm: the middle of what training picks at random.
pub const UNKNOWN_PX_PER_MM: f64 = 5.0;

/// How long the long side of an error picture is at most.
const ERROR_SIDE: u32 = 1600;

/// A run folder's configuration and network, with the weights in `weights`.
pub fn load_run(
    run: &Path,
    weights: &Path,
    device: &Device,
) -> Result<(Trained, TerrainTrainingConfig), String> {
    let file = run.join("training.json");
    let config = TerrainTrainingConfig::load(&file)
        .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let model = Trained {
        net: config.network().init(device),
        dice_weight: config.dice_weight,
    };
    Ok((load_weights(model, weights)?, config))
}

/// The chance of terrain at every pixel of `image`, as a grey image of its
/// size (255 sure terrain): [`read_chances`], brought back up.
pub fn read_mask(
    model: &Trained,
    image: &RgbImage,
    long_side: u32,
    multiple: usize,
    device: &Device,
) -> GrayImage {
    let (w, h) = image.dimensions();
    let small = read_chances(model, image, long_side, multiple, device);
    if small.dimensions() == (w, h) {
        small
    } else {
        imageops::resize(&small, w, h, FilterType::Triangle)
    }
}

/// The chance of terrain at every pixel of `image` read at `long_side` on
/// its long side, on a canvas whose sides divide by `multiple`: a grey image
/// of the size it was read at (255 sure terrain).
pub fn read_chances(
    model: &Trained,
    image: &RgbImage,
    long_side: u32,
    multiple: usize,
    device: &Device,
) -> GrayImage {
    let (w, h) = image.dimensions();
    let long = w.max(h).max(1);
    let factor = long_side as f64 / long as f64;
    let (sw, sh) = (
        ((w as f64 * factor).round() as u32).max(1),
        ((h as f64 * factor).round() as u32).max(1),
    );
    let filter = if factor < 1.0 {
        FilterType::Triangle
    } else {
        FilterType::CatmullRom
    };
    let scaled = imageops::resize(image, sw, sh, filter);
    let (width, height) = (
        round_up(sw as usize, multiple),
        round_up(sh as usize, multiple),
    );
    let plane = width * height;
    let mut values = vec![PAPER; 3 * plane];
    for (x, y, pixel) in scaled.enumerate_pixels() {
        let at = y as usize * width + x as usize;
        for c in 0..3 {
            values[c * plane + at] = normalize(pixel.0[c]);
        }
    }
    let input = Tensor::<4>::from_data(TensorData::new(values, [1, 3, height, width]), device);
    let chances: Vec<f32> = sigmoid(model.net.forward(input))
        .into_data()
        .iter::<f32>()
        .collect();
    GrayImage::from_fn(sw, sh, |x, y| {
        let p = chances[y as usize * width + x as usize];
        Luma([(p.clamp(0.0, 1.0) * 255.0).round() as u8])
    })
}

/// A chance mask cut at an even chance: [`TERRAIN`] or nought.
pub fn cut(chances: &GrayImage) -> GrayImage {
    let mut mask = chances.clone();
    for p in mask.pixels_mut() {
        p.0[0] = if p.0[0] >= 128 { TERRAIN } else { 0 };
    }
    mask
}

/// The pixels of `mask` which are terrain beside one which is not (or the
/// other way round), four-connected; the image's edge is no border.
pub fn border(mask: &GrayImage) -> Vec<bool> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let at = |x: usize, y: usize| mask.get_pixel(x as u32, y as u32).0[0] == TERRAIN;
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let me = at(x, y);
            out[y * w + x] = (x > 0 && at(x - 1, y) != me)
                || (x + 1 < w && at(x + 1, y) != me)
                || (y > 0 && at(x, y - 1) != me)
                || (y + 1 < h && at(x, y + 1) != me);
        }
    }
    out
}

/// How far each pixel is from the nearest of `seeds`, in pixels, by a
/// chamfer of 1 and √2 in two passes (within a few per cent of the true
/// distance). Infinite where there is no seed.
pub fn distance_to(seeds: &[bool], width: usize, height: usize) -> Vec<f32> {
    let diagonal = std::f32::consts::SQRT_2;
    let mut d: Vec<f32> = seeds
        .iter()
        .map(|&s| if s { 0.0 } else { f32::INFINITY })
        .collect();
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let mut best = d[i];
            if x > 0 {
                best = best.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                best = best.min(d[i - width] + 1.0);
                if x > 0 {
                    best = best.min(d[i - width - 1] + diagonal);
                }
                if x + 1 < width {
                    best = best.min(d[i - width + 1] + diagonal);
                }
            }
            d[i] = best;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let i = y * width + x;
            let mut best = d[i];
            if x + 1 < width {
                best = best.min(d[i + 1] + 1.0);
            }
            if y + 1 < height {
                best = best.min(d[i + width] + 1.0);
                if x + 1 < width {
                    best = best.min(d[i + width + 1] + diagonal);
                }
                if x > 0 {
                    best = best.min(d[i + width - 1] + diagonal);
                }
            }
            d[i] = best;
        }
    }
    d
}

/// How one map was answered.
#[derive(Clone, Debug, Serialize)]
pub struct MapScore {
    /// The map.
    pub key: String,
    /// Pixels both the answer and the mask say are terrain.
    pub both: u64,
    /// Pixels either says are terrain.
    pub either: u64,
    /// The share of the mask's border the answer's runs near; `None` where
    /// the mask has no border.
    pub border: Option<f64>,
    /// The mask's share of terrain.
    pub terrain_true: f64,
    /// The answer's.
    pub terrain_said: f64,
}

impl MapScore {
    /// The map's IoU of terrain: one where neither has any.
    pub fn iou(&self) -> f64 {
        if self.either == 0 {
            1.0
        } else {
            self.both as f64 / self.either as f64
        }
    }
}

/// `said` scored against `truth`, the border allowed `near` pixels.
pub fn score(key: &str, said: &GrayImage, truth: &GrayImage, near: f64) -> MapScore {
    let (w, h) = (truth.width() as usize, truth.height() as usize);
    let (mut both, mut either, mut true_n, mut said_n) = (0u64, 0u64, 0u64, 0u64);
    for (s, t) in said.pixels().zip(truth.pixels()) {
        let (s, t) = (s.0[0] == TERRAIN, t.0[0] == TERRAIN);
        both += u64::from(s && t);
        either += u64::from(s || t);
        true_n += u64::from(t);
        said_n += u64::from(s);
    }
    let true_border = border(truth);
    let wanted = true_border.iter().filter(|&&b| b).count();
    let border_share = (wanted > 0).then(|| {
        let distance = distance_to(&border(said), w, h);
        let found = true_border
            .iter()
            .zip(&distance)
            .filter(|(&b, &d)| b && f64::from(d) <= near)
            .count();
        found as f64 / wanted as f64
    });
    let pixels = (w * h).max(1) as f64;
    MapScore {
        key: key.to_string(),
        both,
        either,
        border: border_share,
        terrain_true: true_n as f64 / pixels,
        terrain_said: said_n as f64 / pixels,
    }
}

/// The scores of one part of the maps.
#[derive(Clone, Debug, Serialize)]
pub struct PartScore {
    /// `validation` or `test`.
    pub name: String,
    /// How many maps.
    pub maps: usize,
    /// The IoU of terrain over all their pixels together.
    pub iou: f64,
    /// The mean of each map's IoU.
    pub mean_map_iou: f64,
    /// The share of their borders, all together, found within
    /// [`BORDER_MM`]; not a number where none has a border.
    pub border: f64,
}

impl PartScore {
    fn of(name: &str, scores: &[(MapScore, usize)]) -> PartScore {
        let both: u64 = scores.iter().map(|(s, _)| s.both).sum();
        let either: u64 = scores.iter().map(|(s, _)| s.either).sum();
        let mean = scores.iter().map(|(s, _)| s.iou()).sum::<f64>() / scores.len().max(1) as f64;
        let (found, wanted) = scores
            .iter()
            .filter_map(|(s, wanted)| s.border.map(|b| (b * *wanted as f64, *wanted as f64)))
            .fold((0.0, 0.0), |(f, w), (a, b)| (f + a, w + b));
        PartScore {
            name: name.to_string(),
            maps: scores.len(),
            iou: if either == 0 {
                1.0
            } else {
                both as f64 / either as f64
            },
            mean_map_iou: mean,
            border: if wanted > 0.0 {
                found / wanted
            } else {
                f64::NAN
            },
        }
    }
}

/// What [`evaluate`] found.
#[derive(Clone, Debug, Serialize)]
pub struct Evaluation {
    /// How near the border counts, in mm of paper.
    pub border_mm: f64,
    /// Whether the run trained on the test split, so that its scores are
    /// not an evaluation.
    pub bootstrap: bool,
    /// The validation maps' scores, then the test maps'.
    pub parts: Vec<PartScore>,
}

/// The map drawn darker where it is right, red where terrain was missed,
/// blue where it was made up, at most [`ERROR_SIDE`] on its long side.
fn errors(image: &RgbImage, said: &GrayImage, truth: &GrayImage) -> RgbImage {
    let mut out = image.clone();
    for ((p, s), t) in out.pixels_mut().zip(said.pixels()).zip(truth.pixels()) {
        let (s, t) = (s.0[0] == TERRAIN, t.0[0] == TERRAIN);
        let [r, g, b] = p.0;
        *p = match (s, t) {
            (false, true) => Rgb([230, (g / 4), (b / 4)]),
            (true, false) => Rgb([(r / 4), (g / 4), 230]),
            (true, true) => p.to_owned(),
            (false, false) => Rgb([r / 2 + 64, g / 2 + 64, b / 2 + 64]),
        };
    }
    let (w, h) = out.dimensions();
    let long = w.max(h);
    if long > ERROR_SIDE {
        let f = ERROR_SIDE as f64 / long as f64;
        out = imageops::resize(
            &out,
            ((w as f64 * f).round() as u32).max(1),
            ((h as f64 * f).round() as u32).max(1),
            FilterType::Triangle,
        );
    }
    out
}

/// Reads the run's validation maps, and its test maps where it did not
/// train on them, with the weights in `weights`, and writes what it found
/// into `run` (see the module's documentation).
pub fn evaluate(
    run: &Path,
    dataset: &TerrainDataset,
    config: &TerrainTrainingConfig,
    weights: &Path,
    device: &Device,
) -> Result<Evaluation, String> {
    let (model, _) = load_run(run, weights, device)?;
    let settings = config.batches()?;
    let (_, valid) = choose_maps(dataset, &settings);
    let mut parts: Vec<(&str, Vec<&TerrainMap>)> = vec![("validation", valid)];
    let trained_on_test = settings.train_split == Split::Test;
    if !trained_on_test && settings.valid_split != Split::Test {
        parts.push(("test", dataset.split(Split::Test).collect()));
    }

    let errors_dir = run.join(ERRORS_DIR);
    std::fs::create_dir_all(&errors_dir).map_err(|e| format!("{}: {e}", errors_dir.display()))?;
    let mut csv = String::from("part,key,iou,border,terrain_true,terrain_said\n");
    let mut scored = Vec::new();
    for (name, maps) in &parts {
        let mut scores = Vec::with_capacity(maps.len());
        for map in maps {
            let image = dataset.image(map).map_err(|e| e.to_string())?;
            let truth = dataset.mask(map).map_err(|e| e.to_string())?;
            let truth = cut(&truth);
            let said = cut(&read_mask(
                &model,
                &image,
                config.long_side,
                config.network().multiple(),
                device,
            ));
            let px_per_mm = map.px_per_mm.unwrap_or(UNKNOWN_PX_PER_MM);
            let s = score(&map.key, &said, &truth, BORDER_MM * px_per_mm);
            let wanted = border(&truth).iter().filter(|&&b| b).count();
            let _ = writeln!(
                csv,
                "{name},{},{:.4},{},{:.4},{:.4}",
                s.key,
                s.iou(),
                s.border.map_or(String::new(), |b| format!("{b:.4}")),
                s.terrain_true,
                s.terrain_said
            );
            let picture = errors_dir.join(format!("{}.png", map.key));
            errors(&image, &said, &truth)
                .save(&picture)
                .map_err(|e| format!("{}: {e}", picture.display()))?;
            scores.push((s, wanted));
        }
        scored.push(PartScore::of(name, &scores));
    }

    let evaluation = Evaluation {
        border_mm: BORDER_MM,
        bootstrap: trained_on_test,
        parts: scored,
    };
    let json = serde_json::to_string_pretty(&evaluation).map_err(|e| e.to_string())?;
    for (file, text) in [(EVALUATION_FILE, json), (SCORES_FILE, csv)] {
        let path = run.join(file);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(evaluation)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(w: u32, h: u32, from: u32, to: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            Luma([if (from..to).contains(&x) && (from..to).contains(&y) {
                TERRAIN
            } else {
                0
            }])
        })
    }

    #[test]
    fn the_same_mask_scores_full_marks() {
        let mask = square(40, 40, 10, 30);
        let s = score("k", &mask, &mask, 1.0);
        assert_eq!(s.iou(), 1.0);
        assert_eq!(s.border, Some(1.0));
        assert_eq!(s.terrain_true, 0.25);
    }

    #[test]
    fn a_border_a_little_off_is_found_only_within_reach() {
        let truth = square(40, 40, 10, 30);
        let said = square(40, 40, 12, 32);
        let near = score("k", &said, &truth, 3.0);
        let far = score("k", &said, &truth, 1.0);
        assert_eq!(near.border, Some(1.0));
        assert!(far.border.unwrap() < 0.6, "{:?}", far.border);
        assert!((near.iou() - 324.0 / 476.0).abs() < 1e-9);
    }

    #[test]
    fn all_terrain_has_no_border_to_find() {
        let all = GrayImage::from_pixel(8, 8, Luma([TERRAIN]));
        let s = score("k", &all, &all, 1.0);
        assert_eq!(s.border, None);
        assert_eq!(s.iou(), 1.0);
    }

    #[test]
    fn distances_are_near_the_true_ones() {
        let mut seeds = vec![false; 21 * 21];
        seeds[10 * 21 + 10] = true;
        let d = distance_to(&seeds, 21, 21);
        assert_eq!(d[10 * 21 + 15], 5.0);
        let corner = d[0];
        let truth = (200.0f32).sqrt();
        assert!((corner - truth).abs() / truth < 0.1, "{corner}");
    }

    #[test]
    fn a_part_pools_its_pixels() {
        let a = MapScore {
            key: "a".into(),
            both: 10,
            either: 10,
            border: Some(1.0),
            terrain_true: 0.5,
            terrain_said: 0.5,
        };
        let b = MapScore {
            key: "b".into(),
            both: 0,
            either: 30,
            border: Some(0.0),
            terrain_true: 0.5,
            terrain_said: 0.0,
        };
        let part = PartScore::of("validation", &[(a, 10), (b, 30)]);
        assert_eq!(part.iou, 0.25);
        assert_eq!(part.mean_map_iou, 0.5);
        assert_eq!(part.border, 0.25);
    }
}
