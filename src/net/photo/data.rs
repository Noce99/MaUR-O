//! A dataset of aerial photos and the map classes under them, as batches.
//!
//! # The folder
//!
//! One folder per frame — a square of the ground — numbered (`00001/`,
//! `00002/`, …), each holding:
//!
//! * `foto.jpg`, the photo of it;
//! * the classes of its pixels, one byte each: `0` the background (none of
//!   the classes is there), `1` to `254` the classes in the order
//!   `classes.json` lists them, `255` a pixel to learn nothing from (off the
//!   map). Named `classi.png`, or `classi-<id>.png` where the dataset keeps
//!   the classes of several sets of classes side by side — `<id>` naming
//!   which (see [`LabelChoice`]);
//! * `metadata.json`, where the frame is: its centre in UTM
//!   (`center.utm.easting`, `.northing`, `.epsg`) and its side in metres
//!   (`side_m`), which is all that is read of it — see [`split_by_place`].
//!
//! Beside the frames, `classes.json` says what each class is: its name and
//! its colour. A dataset without one (a folder of frames which was never
//! zipped) is still read, given the file with `--classes`, or failing that
//! with the classes named by number, as many as the labels use.
//!
//! The photo and its classes lie on each other pixel for pixel: they were
//! drawn on the same grid of the ground, and the frame was turned before
//! either was, so a frame is already at a random angle and nothing here
//! turns it again.
//!
//! # An item
//!
//! A [`PhotoItem`] is one frame, or a random square of one when the run
//! crops ([`PhotoDataset::with_crop`]), with what the training half does to
//! it to make it look like a photo it has not seen ([`Augment`]): a mirror
//! image half the time, brighter or darker, more or less contrast and
//! colour, and now and then out of focus. The photo is then normalized as
//! ImageNet's were ([`normalize`]), which is what the encoder's weights
//! expect.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Device, Int, Tensor, TensorData};
use image::{GrayImage, RgbImage};
use serde::Deserialize;

use crate::net::data::Pass;
use crate::net::photo::resnet::{IMAGENET_MEAN, IMAGENET_STD};
use crate::random::Random;

/// A frame's photo.
pub const PHOTO_FILE: &str = "foto.jpg";

/// A frame's classes, where the dataset keeps one set of them.
pub const LABEL_FILE: &str = "classi.png";

/// What the classes of a frame are called where there are several sets:
/// `classi-<id>.png`.
pub const LABEL_PREFIX: &str = "classi-";

/// A frame's metadata.
pub const METADATA_FILE: &str = "metadata.json";

/// What the classes are, beside the frames.
pub const CLASSES_FILE: &str = "classes.json";

/// The class of a pixel in none of the classes.
pub const BACKGROUND: u8 = 0;

/// The value of a pixel not to be learnt from.
pub const IGNORE: u8 = 255;

/// The classes of a dataset: a name and a colour each, the background's
/// first.
#[derive(Clone, Debug, PartialEq)]
pub struct PhotoClasses {
    /// The name of class `i`, `names[0]` the background's.
    pub names: Vec<String>,
    /// What class `i` is drawn in, as RGB.
    pub colors: Vec<[u8; 3]>,
}

/// One class as `classes.json` writes it.
#[derive(Deserialize)]
struct ClassEntry {
    index: usize,
    name: String,
    #[serde(default)]
    color: Option<String>,
}

/// `classes.json`, as much of it as is read.
#[derive(Deserialize)]
struct ClassesFile {
    #[serde(default)]
    background: Option<ClassEntry>,
    classes: Vec<ClassEntry>,
}

/// `#rrggbb` as RGB.
fn parse_color(text: &str) -> Option<[u8; 3]> {
    let hex = text.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let value = u32::from_str_radix(hex, 16).ok()?;
    Some([(value >> 16) as u8, (value >> 8) as u8, value as u8])
}

/// A colour for class `index` where nothing says which: well apart from its
/// neighbours, the background white.
fn fallback_color(index: usize) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 10] = [
        [255, 255, 255],
        [228, 26, 28],
        [55, 126, 184],
        [77, 175, 74],
        [152, 78, 163],
        [255, 127, 0],
        [255, 255, 51],
        [166, 86, 40],
        [247, 129, 191],
        [153, 153, 153],
    ];
    PALETTE[index % PALETTE.len()]
}

impl PhotoClasses {
    /// Reads `classes.json`.
    pub fn read(path: &Path) -> Result<PhotoClasses, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let file: ClassesFile = serde_json::from_str(&text)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let count = file.classes.iter().map(|c| c.index).max().unwrap_or(0) + 1;
        if count > usize::from(IGNORE) {
            return Err(format!(
                "{} has a class numbered {}: at most {} classes fit in a byte beside the \
                 background and the pixels to ignore",
                path.display(),
                count - 1,
                IGNORE - 1,
            ));
        }
        let mut classes = PhotoClasses::numbered(count);
        if let Some(background) = &file.background {
            classes.names[0] = background.name.clone();
            if let Some(color) = background.color.as_deref().and_then(parse_color) {
                classes.colors[0] = color;
            }
        }
        for class in &file.classes {
            if class.index == 0 {
                return Err(format!(
                    "{} numbers a class 0, which is the background's",
                    path.display()
                ));
            }
            classes.names[class.index] = class.name.clone();
            if let Some(color) = class.color.as_deref().and_then(parse_color) {
                classes.colors[class.index] = color;
            }
        }
        Ok(classes)
    }

    /// `count` classes with no names but their numbers: the background, then
    /// `class 1`, `class 2`, …
    pub fn numbered(count: usize) -> PhotoClasses {
        PhotoClasses {
            names: (0..count)
                .map(|i| {
                    if i == 0 {
                        "background".to_string()
                    } else {
                        format!("class {i}")
                    }
                })
                .collect(),
            colors: (0..count).map(fallback_color).collect(),
        }
    }

    /// How many there are, the background's included.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether there are none at all, not even the background.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// These, with classes numbered up to `count - 1` added where the labels
    /// use more than they name.
    pub fn at_least(mut self, count: usize) -> PhotoClasses {
        for index in self.len()..count {
            self.names.push(if index == 0 {
                "background".to_string()
            } else {
                format!("class {index}")
            });
            self.colors.push(fallback_color(index));
        }
        self
    }

    /// Writes them as `classes.json` is written, for a run folder.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let hex = |c: [u8; 3]| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
        let value = serde_json::json!({
            "background": { "index": 0, "name": self.names[0], "color": hex(self.colors[0]) },
            "ignore": { "index": IGNORE, "name": "ignore" },
            "classes": (1..self.len()).map(|i| serde_json::json!({
                "index": i, "name": self.names[i], "color": hex(self.colors[i]),
            })).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&value)
            .map_err(|e| format!("cannot write the classes: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }
}

/// Which file of a frame holds its classes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabelChoice {
    /// `classi-<id>.png`.
    Id(String),
    /// Whichever there is: `classi.png`, or the one `classi-<id>.png` every
    /// frame has.
    Only,
}

/// One frame of the dataset: its files, and where it is.
#[derive(Clone, Debug)]
pub struct Frame {
    /// The photo.
    pub photo: PathBuf,
    /// The classes of its pixels.
    pub labels: PathBuf,
    /// The EPSG code of the UTM zone its centre is given in.
    pub epsg: i64,
    /// Its centre's easting, metres.
    pub easting: f64,
    /// Its centre's northing, metres.
    pub northing: f64,
    /// The side of the square of ground it covers, metres.
    pub side_m: f64,
}

/// `metadata.json`, as much of it as is read.
#[derive(Deserialize)]
struct Metadata {
    center: Center,
    side_m: f64,
}

#[derive(Deserialize)]
struct Center {
    utm: Utm,
}

#[derive(Deserialize)]
struct Utm {
    easting: f64,
    northing: f64,
    epsg: i64,
}

/// The ids of the `classi-<id>.png` files in `folder`.
fn label_ids(folder: &Path) -> BTreeSet<String> {
    std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            Some(
                name.strip_prefix(LABEL_PREFIX)?
                    .strip_suffix(".png")?
                    .to_string(),
            )
        })
        .collect()
}

/// The frames of `dataset`, in the order their folders sort in, and how
/// many folders were passed over for lacking a file — a dataset still being
/// written has a last frame which is not finished yet.
///
/// An error for a folder which holds no frame at all, and for one whose
/// frames keep several sets of classes when `labels` does not say which.
pub fn load_frames(dataset: &Path, labels: &LabelChoice) -> Result<(Vec<Frame>, usize), String> {
    let mut folders: Vec<PathBuf> = std::fs::read_dir(dataset)
        .map_err(|e| format!("cannot read {}: {e}", dataset.display()))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.join(PHOTO_FILE).is_file() || path.join(METADATA_FILE).is_file())
        .collect();
    folders.sort();
    if folders.is_empty() {
        return Err(format!(
            "{} holds no frames: no folder in it has a {PHOTO_FILE} or a {METADATA_FILE}",
            dataset.display()
        ));
    }

    // Which file the classes are in, settled once for the whole dataset.
    let file = match labels {
        LabelChoice::Id(id) => format!("{LABEL_PREFIX}{id}.png"),
        LabelChoice::Only => {
            if folders.iter().any(|f| f.join(LABEL_FILE).is_file()) {
                LABEL_FILE.to_string()
            } else {
                let ids: BTreeSet<String> = folders.iter().flat_map(|f| label_ids(f)).collect();
                match ids.len() {
                    0 => {
                        return Err(format!(
                            "the frames of {} have no classes: no {LABEL_FILE} and no \
                             {LABEL_PREFIX}<id>.png",
                            dataset.display()
                        ))
                    }
                    1 => format!("{LABEL_PREFIX}{}.png", ids.iter().next().expect("one id")),
                    _ => {
                        return Err(format!(
                            "the frames of {} keep the classes of {} sets of classes ({}): say \
                             which with --labels",
                            dataset.display(),
                            ids.len(),
                            ids.into_iter().collect::<Vec<_>>().join(", "),
                        ))
                    }
                }
            }
        }
    };

    let mut frames = Vec::with_capacity(folders.len());
    let mut skipped = 0;
    for folder in folders {
        let (photo, labels, metadata) = (
            folder.join(PHOTO_FILE),
            folder.join(&file),
            folder.join(METADATA_FILE),
        );
        if !(photo.is_file() && labels.is_file() && metadata.is_file()) {
            skipped += 1;
            continue;
        }
        let text = std::fs::read_to_string(&metadata)
            .map_err(|e| format!("cannot read {}: {e}", metadata.display()))?;
        let Ok(read) = serde_json::from_str::<Metadata>(&text) else {
            // Half written, most likely: the frame after it is still being made.
            skipped += 1;
            continue;
        };
        frames.push(Frame {
            photo,
            labels,
            epsg: read.center.utm.epsg,
            easting: read.center.utm.easting,
            northing: read.center.utm.northing,
            side_m: read.side_m,
        });
    }
    if frames.is_empty() {
        return Err(format!(
            "{} holds no whole frame: each wants {PHOTO_FILE}, {file} and {METADATA_FILE}",
            dataset.display()
        ));
    }
    Ok((frames, skipped))
}

/// What [`split_by_place`] made of a dataset.
#[derive(Debug)]
pub struct PlaceSplit {
    /// The frames to train on.
    pub train: Vec<Frame>,
    /// The frames to validate against.
    pub valid: Vec<Frame>,
    /// How many frames were left out of either for reaching across into a
    /// block of the other.
    pub dropped: usize,
    /// How many blocks the frames fell in, and how many of them are the
    /// validation half's.
    pub blocks: (usize, usize),
}

/// Splits `frames` into a training half and a validation half **by
/// place**: the ground is cut into squares `block_m` metres on a side, and
/// every frame goes with the square its centre is in.
///
/// Splitting the frames themselves at random would not do. A dataset's
/// frames are drawn at random over the same ground, so they overlap — a few
/// thousand frames of 256 metres over a city cover most of it several times
/// — and a random half of them is a validation half whose every pixel was
/// also trained on, in a frame turned another way. Its score is then how
/// well the network remembers, which is not the question.
///
/// Squares are drawn into the validation half, in an order `seed` shuffles
/// them into, until it holds `valid_share` of the frames. Then the frames
/// near a border are dropped: a frame whose ground (as far as its corners
/// reach, at whatever angle it was turned) crosses into a square of the
/// other half would share ground with that half's frames. Larger squares
/// lose fewer frames this way and give a coarser split.
pub fn split_by_place(frames: Vec<Frame>, block_m: f64, valid_share: f64, seed: u64) -> PlaceSplit {
    let block_of = |epsg: i64, e: f64, n: f64| -> (i64, i64, i64) {
        (
            epsg,
            (e / block_m).floor() as i64,
            (n / block_m).floor() as i64,
        )
    };
    let mut counts: BTreeMap<(i64, i64, i64), usize> = BTreeMap::new();
    for frame in &frames {
        *counts
            .entry(block_of(frame.epsg, frame.easting, frame.northing))
            .or_default() += 1;
    }

    // The blocks in an order of the seed's, and the validation half the
    // first of them as far as the share asks — at least one, and never all.
    let mut order: Vec<((i64, i64, i64), usize)> = counts.into_iter().collect();
    let key = |block: &(i64, i64, i64)| {
        let mixed = seed
            ^ (block.0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (block.1 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (block.2 as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
        Random::from_seed(mixed).next_u64()
    };
    order.sort_by_key(|(block, _)| key(block));
    let wanted = (frames.len() as f64 * valid_share.clamp(0.0, 1.0)).round() as usize;
    let mut valid_blocks = BTreeSet::new();
    let mut held = 0;
    for (block, count) in &order {
        if held >= wanted.max(1) || valid_blocks.len() + 1 >= order.len() {
            break;
        }
        valid_blocks.insert(*block);
        held += count;
    }

    let (mut train, mut valid, mut dropped) = (Vec::new(), Vec::new(), 0);
    for frame in frames {
        let home = block_of(frame.epsg, frame.easting, frame.northing);
        let in_valid = valid_blocks.contains(&home);
        // How far the frame's corners reach from its centre, at any angle.
        let reach = frame.side_m * std::f64::consts::FRAC_1_SQRT_2;
        let (low, high) = (
            block_of(frame.epsg, frame.easting - reach, frame.northing - reach),
            block_of(frame.epsg, frame.easting + reach, frame.northing + reach),
        );
        let crosses = (low.1..=high.1).any(|x| {
            (low.2..=high.2).any(|y| valid_blocks.contains(&(frame.epsg, x, y)) != in_valid)
        });
        if crosses {
            dropped += 1;
        } else if in_valid {
            valid.push(frame);
        } else {
            train.push(frame);
        }
    }
    PlaceSplit {
        train,
        valid,
        dropped,
        blocks: (order.len(), valid_blocks.len()),
    }
}

/// Reads a frame's classes, which must be one byte a pixel.
pub fn read_labels(path: &Path) -> Result<GrayImage, String> {
    match image::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))? {
        image::DynamicImage::ImageLuma8(labels) => Ok(labels),
        other => Err(format!(
            "{} is not one byte a pixel but {:?}",
            path.display(),
            other.color()
        )),
    }
}

/// How many pixels of each class `frames` hold, the background's first, as
/// many entries as the highest class they use and no fewer than `at_least`;
/// the pixels to ignore are not counted. The size of every frame is checked
/// on the way, against `size`, which the first sets where it is `None`.
pub fn class_counts(
    frames: &[Frame],
    at_least: usize,
    size: &mut Option<(u32, u32)>,
) -> Result<Vec<u64>, String> {
    let mut counts = vec![0u64; 256];
    for frame in frames {
        let labels = read_labels(&frame.labels)?;
        let dims = labels.dimensions();
        match size {
            Some(expected) if *expected != dims => {
                return Err(format!(
                    "{} is {}×{} and the frames before it {}×{}: every frame of a dataset \
                     has to be the same size",
                    frame.labels.display(),
                    dims.0,
                    dims.1,
                    expected.0,
                    expected.1,
                ))
            }
            Some(_) => {}
            None => *size = Some(dims),
        }
        for &value in labels.as_raw() {
            counts[usize::from(value)] += 1;
        }
    }
    counts[usize::from(IGNORE)] = 0;
    let used = counts
        .iter()
        .rposition(|&count| count > 0)
        .map_or(0, |i| i + 1);
    counts.truncate(used.max(at_least));
    Ok(counts)
}

/// The weight of each class in the loss, out of how many pixels of it the
/// training half holds: **median frequency balancing** (Eigen and Fergus,
/// 2015), each class's weight the median class frequency over its own.
///
/// A class as common as the median counts one; one ten times rarer, ten;
/// one ten times commoner, a tenth. Without it the commonest classes — open
/// land, the background — are what a pixel is when in doubt, and the small
/// ones a map is most read for (buildings, water) are what the network gives
/// up on. Clamped to `[1/MAX_CLASS_WEIGHT, MAX_CLASS_WEIGHT]`, so that a
/// class with a handful of pixels does not turn every batch which shows it
/// into a step about nothing else. A class with no pixel at all weighs one,
/// which it never uses.
pub fn class_weights(counts: &[u64]) -> Vec<f32> {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return vec![1.0; counts.len()];
    }
    let mut present: Vec<f64> = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| c as f64 / total as f64)
        .collect();
    present.sort_by(f64::total_cmp);
    let median = if present.len() % 2 == 1 {
        present[present.len() / 2]
    } else {
        (present[present.len() / 2 - 1] + present[present.len() / 2]) / 2.0
    };
    counts
        .iter()
        .map(|&count| {
            if count == 0 {
                1.0
            } else {
                let share = count as f64 / total as f64;
                (median / share).clamp(1.0 / MAX_CLASS_WEIGHT, MAX_CLASS_WEIGHT) as f32
            }
        })
        .collect()
}

/// The most a class may weigh in the loss, and one over the least.
pub const MAX_CLASS_WEIGHT: f64 = 10.0;

/// The photo's pixels on `[0, 1]`, normalized as ImageNet's were —
/// `(value - mean) / std` per channel — and laid out `[3, h, w]`.
pub fn normalize(photo: &RgbImage) -> Vec<f32> {
    let (w, h) = (photo.width() as usize, photo.height() as usize);
    let mut out = vec![0.0f32; 3 * w * h];
    for (i, pixel) in photo.pixels().enumerate() {
        for c in 0..3 {
            out[c * w * h + i] = (f32::from(pixel[c]) / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    out
}

/// What the training half does to a photo so that the network does not
/// learn one camera, one day and one season.
///
/// The ground is not moved: a frame was already turned to a random angle
/// when it was made. What changes is how it looks — and its mirror image,
/// which no turning gives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Augment {
    /// How far the brightness is scaled either way: `0.2` is `×0.8` to `×1.2`.
    pub brightness: f32,
    /// How far the contrast is, about the photo's mean grey.
    pub contrast: f32,
    /// How far the saturation is, about each pixel's grey.
    pub saturation: f32,
    /// How often a photo is blurred.
    pub blur_chance: f64,
    /// The most a blur spreads a pixel, as a standard deviation in pixels.
    pub blur_sigma: f32,
    /// Whether half the photos are mirrored left to right.
    pub flip: bool,
}

impl Default for Augment {
    fn default() -> Augment {
        Augment {
            brightness: 0.2,
            contrast: 0.2,
            saturation: 0.2,
            blur_chance: 0.3,
            blur_sigma: 1.5,
            flip: true,
        }
    }
}

impl Augment {
    /// Nothing done to a photo at all.
    pub fn none() -> Augment {
        Augment {
            brightness: 0.0,
            contrast: 0.0,
            saturation: 0.0,
            blur_chance: 0.0,
            blur_sigma: 0.0,
            flip: false,
        }
    }

    /// Does it to `rgb`, `[3, h, w]` on `[0, 1]`, and to `labels`, `[h, w]`,
    /// where it mirrors.
    fn apply(&self, random: &mut Random, rgb: &mut [f32], labels: &mut [u8], w: usize, h: usize) {
        let plane = w * h;
        if self.flip && random.chance(0.5) {
            for y in 0..h {
                labels[y * w..(y + 1) * w].reverse();
                for c in 0..3 {
                    rgb[c * plane + y * w..c * plane + (y + 1) * w].reverse();
                }
            }
        }

        let factor =
            |random: &mut Random, spread: f32| 1.0 + random.symmetric(f64::from(spread)) as f32;
        let (brightness, contrast, saturation) = (
            factor(random, self.brightness),
            factor(random, self.contrast),
            factor(random, self.saturation),
        );
        // In the order torchvision's ColorJitter has them, less the hue.
        let grey = |rgb: &[f32], i: usize| {
            0.299 * rgb[i] + 0.587 * rgb[plane + i] + 0.114 * rgb[2 * plane + i]
        };
        for value in rgb.iter_mut() {
            *value *= brightness;
        }
        let mean = (0..plane).map(|i| grey(rgb, i)).sum::<f32>() / plane.max(1) as f32;
        for value in rgb.iter_mut() {
            *value = mean + (*value - mean) * contrast;
        }
        for i in 0..plane {
            let g = grey(rgb, i);
            for c in 0..3 {
                let v = &mut rgb[c * plane + i];
                *v = g + (*v - g) * saturation;
            }
        }
        for value in rgb.iter_mut() {
            *value = value.clamp(0.0, 1.0);
        }

        if self.blur_chance > 0.0 && random.chance(self.blur_chance) {
            let sigma = random.between(0.3, f64::from(self.blur_sigma.max(0.3))) as f32;
            for c in 0..3 {
                gaussian_blur(&mut rgb[c * plane..(c + 1) * plane], w, h, sigma);
            }
        }
    }
}

/// Blurs one channel, `[h, w]`, in place: a Gaussian of `sigma` pixels,
/// along the rows and then down the columns, the edges held.
fn gaussian_blur(channel: &mut [f32], w: usize, h: usize, sigma: f32) {
    let radius = (3.0 * sigma).ceil() as isize;
    let mut kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f32 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= total;
    }
    let pass = |data: &mut [f32], len: usize, stride: usize, lines: usize, step: usize| {
        let mut line = vec![0.0f32; len];
        for l in 0..lines {
            let start = l * step;
            for (i, out) in line.iter_mut().enumerate() {
                *out = kernel
                    .iter()
                    .enumerate()
                    .map(|(k, weight)| {
                        let at = (i as isize + k as isize - radius).clamp(0, len as isize - 1);
                        weight * data[start + at as usize * stride]
                    })
                    .sum();
            }
            for (i, value) in line.iter().enumerate() {
                data[start + i * stride] = *value;
            }
        }
    };
    pass(channel, w, 1, h, w);
    pass(channel, h, w, w, 1);
}

/// One frame, or a square of one, as a training step takes it.
#[derive(Clone, Debug)]
pub struct PhotoItem {
    /// The photo, `[3, size, size]`, normalized.
    pub image: Vec<f32>,
    /// The class of each pixel, `[size, size]`, [`IGNORE`] where there is
    /// none to learn.
    pub labels: Vec<u8>,
    /// Its side, pixels.
    pub size: usize,
}

/// The frames of one half of a dataset, as items.
pub struct PhotoDataset {
    frames: Vec<Frame>,
    /// The side of a square cut out of each frame, or `None` for the whole.
    crop: Option<usize>,
    augment: Augment,
    seed: u64,
    pass: Pass,
}

impl PhotoDataset {
    /// `frames`, whole and as they are.
    pub fn new(frames: Vec<Frame>, seed: u64) -> PhotoDataset {
        PhotoDataset {
            frames,
            crop: None,
            augment: Augment::none(),
            seed,
            pass: Pass::default(),
        }
    }

    /// A square of `crop` pixels cut out of each frame at random, instead
    /// of the whole of it.
    pub fn with_crop(mut self, crop: Option<usize>) -> PhotoDataset {
        self.crop = crop;
        self
    }

    /// What is done to each photo — see [`Augment`].
    pub fn with_augment(mut self, augment: Augment) -> PhotoDataset {
        self.augment = augment;
        self
    }

    /// What moves the crops and the augmentation on from one epoch to the
    /// next: see [`Pass`].
    pub fn pass(&self) -> Pass {
        self.pass.clone()
    }

    /// The frames.
    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    /// The item at `index`, or an error naming what could not be read.
    pub fn item(&self, index: usize) -> Result<PhotoItem, String> {
        let frame = self
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        let photo = image::open(&frame.photo)
            .map_err(|e| format!("cannot read {}: {e}", frame.photo.display()))?
            .to_rgb8();
        let labels = read_labels(&frame.labels)?;
        if photo.dimensions() != labels.dimensions() {
            return Err(format!(
                "{} is {:?} and its classes {:?}",
                frame.photo.display(),
                photo.dimensions(),
                labels.dimensions()
            ));
        }
        let (w, h) = (photo.width() as usize, photo.height() as usize);
        let mut random = Random::from_seed(
            self.seed
                .wrapping_add(index as u64)
                .wrapping_add((self.pass.get() as u64).wrapping_mul(0x0001_0000_0001)),
        );

        // The square to keep: a random one of `crop`, or the whole frame.
        let side = self.crop.unwrap_or(w.min(h)).min(w).min(h);
        let (left, top) = (random.below(w - side + 1), random.below(h - side + 1));
        let plane = side * side;
        let mut rgb = vec![0.0f32; 3 * plane];
        let mut kept = vec![0u8; plane];
        for y in 0..side {
            for x in 0..side {
                let pixel = photo.get_pixel((left + x) as u32, (top + y) as u32);
                for c in 0..3 {
                    rgb[c * plane + y * side + x] = f32::from(pixel[c]) / 255.0;
                }
                kept[y * side + x] = labels.get_pixel((left + x) as u32, (top + y) as u32)[0];
            }
        }
        self.augment
            .apply(&mut random, &mut rgb, &mut kept, side, side);
        for c in 0..3 {
            for value in &mut rgb[c * plane..(c + 1) * plane] {
                *value = (*value - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        Ok(PhotoItem {
            image: rgb,
            labels: kept,
            size: side,
        })
    }
}

impl Dataset<PhotoItem> for PhotoDataset {
    fn len(&self) -> usize {
        self.frames.len()
    }

    /// The `index`-th item. Past the end is the error burn reads as the end;
    /// a file which cannot be read mid-run panics, naming it, rather than
    /// cut the epoch short without a word.
    fn get(&self, index: usize) -> Result<PhotoItem, DatasetError> {
        if index >= self.frames.len() {
            return Err(DatasetError::new(std::io::Error::other("past the end")));
        }
        Ok(self
            .item(index)
            .unwrap_or_else(|e| panic!("cannot read a frame mid-run: {e}")))
    }
}

/// A batch of items, as the tensors a step takes.
#[derive(Clone, Debug)]
pub struct PhotoBatch {
    /// The photos, `[B, 3, size, size]`, normalized.
    pub image: Tensor<4>,
    /// The class of each pixel, `[B, size, size]`: a pixel to ignore is
    /// given class nought here, and a weight of nought.
    pub class: Tensor<3, Int>,
    /// What each pixel counts for in the loss, `[B, size, size]`: its
    /// class's weight, nought for a pixel to ignore.
    pub weight: Tensor<3>,
    /// One where a pixel is to be learnt from, nought where it is to be
    /// ignored, `[B, size, size]`.
    pub valid: Tensor<3>,
}

/// Stacks [`PhotoItem`]s into a [`PhotoBatch`], weighting each pixel by its
/// class.
#[derive(Clone)]
pub struct PhotoBatcher {
    weights: Arc<Vec<f32>>,
}

impl PhotoBatcher {
    /// A batcher weighting class `i` by `weights[i]`.
    pub fn new(weights: Vec<f32>) -> PhotoBatcher {
        PhotoBatcher {
            weights: Arc::new(weights),
        }
    }
}

impl Batcher<PhotoItem, PhotoBatch> for PhotoBatcher {
    fn batch(&self, items: Vec<PhotoItem>, device: &Device) -> PhotoBatch {
        let size = items.first().map_or(0, |item| item.size);
        let batch = items.len();
        let plane = size * size;
        let mut image = Vec::with_capacity(batch * 3 * plane);
        let mut class = Vec::with_capacity(batch * plane);
        let mut weight = Vec::with_capacity(batch * plane);
        let mut valid = Vec::with_capacity(batch * plane);
        for item in items {
            assert_eq!(item.size, size, "the items of a batch are all one size");
            image.extend_from_slice(&item.image);
            for &label in &item.labels {
                let known = label != IGNORE && usize::from(label) < self.weights.len();
                class.push(if known { i32::from(label) } else { 0 });
                weight.push(if known {
                    self.weights[usize::from(label)]
                } else {
                    0.0
                });
                valid.push(if known { 1.0f32 } else { 0.0 });
            }
        }
        PhotoBatch {
            image: Tensor::from_data(TensorData::new(image, [batch, 3, size, size]), device),
            class: Tensor::from_data(TensorData::new(class, [batch, size, size]), device),
            weight: Tensor::from_data(TensorData::new(weight, [batch, size, size]), device),
            valid: Tensor::from_data(TensorData::new(valid, [batch, size, size]), device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(e: f64, n: f64) -> Frame {
        Frame {
            photo: PathBuf::new(),
            labels: PathBuf::new(),
            epsg: 32632,
            easting: e,
            northing: n,
            side_m: 100.0,
        }
    }

    /// No frame of the validation half shares ground with one of the
    /// training half, and the share is about what was asked.
    #[test]
    fn the_halves_share_no_ground() {
        let mut random = Random::from_seed(3);
        let frames: Vec<Frame> = (0..4000)
            .map(|_| frame(random.between(0.0, 10_000.0), random.between(0.0, 10_000.0)))
            .collect();
        let split = split_by_place(frames, 2000.0, 0.15, 7);
        assert_eq!(split.blocks.0, 25);
        assert!(split.blocks.1 >= 1);
        let reach = 100.0 * std::f64::consts::FRAC_1_SQRT_2;
        // A validation frame's ground lies in validation squares and a
        // training frame's in training ones, so no two of them overlap.
        for v in &split.valid {
            for t in &split.train {
                assert!(
                    (v.easting - t.easting).abs() >= 2.0 * reach
                        || (v.northing - t.northing).abs() >= 2.0 * reach,
                    "{v:?} and {t:?} overlap",
                );
            }
        }
        let share = split.valid.len() as f64
            / (split.train.len() + split.valid.len() + split.dropped) as f64;
        assert!((0.05..0.3).contains(&share), "{share}");
        assert!(split.dropped < 1000, "{}", split.dropped);
    }

    #[test]
    fn the_split_is_the_same_for_the_same_seed() {
        let frames: Vec<Frame> = (0..100)
            .map(|i| frame(f64::from(i) * 500.0 + 250.0, 500.0))
            .collect();
        let a = split_by_place(frames.clone(), 1000.0, 0.2, 1);
        let b = split_by_place(frames, 1000.0, 0.2, 1);
        let eastings = |s: &PlaceSplit| s.valid.iter().map(|f| f.easting).collect::<Vec<_>>();
        assert_eq!(eastings(&a), eastings(&b));
        assert!(!a.train.is_empty() && !a.valid.is_empty());
    }

    #[test]
    fn a_class_as_common_as_the_median_weighs_one() {
        let weights = class_weights(&[1000, 100, 10, 0]);
        assert_eq!(weights[1], 1.0);
        assert!((weights[0] - 0.1).abs() < 1e-6);
        assert!((weights[2] - 10.0).abs() < 1e-6);
        assert_eq!(weights[3], 1.0);
        // And clamped.
        let weights = class_weights(&[1_000_000, 100, 1]);
        assert!((weights[2] - 10.0).abs() < 1e-6);
        assert!((weights[0] - 0.1).abs() < 1e-6);
    }

    /// The mirror image mirrors the classes with the photo, and changing
    /// how a photo looks leaves its classes as they were.
    #[test]
    fn the_augmentation_moves_the_classes_with_the_photo() {
        let (w, h) = (4, 2);
        let mut rgb: Vec<f32> = (0..3 * w * h).map(|i| i as f32 / 24.0).collect();
        let mut labels: Vec<u8> = (0..(w * h) as u8).collect();
        let flip = Augment {
            flip: true,
            ..Augment::none()
        };
        // Some seed flips; find one.
        let seed = (0..)
            .find(|&s| Random::from_seed(s).chance(0.5))
            .expect("a seed which flips");
        flip.apply(&mut Random::from_seed(seed), &mut rgb, &mut labels, w, h);
        assert_eq!(labels, [3, 2, 1, 0, 7, 6, 5, 4]);
        assert!((rgb[0] - 3.0 / 24.0).abs() < 1e-6);

        let mut rgb2 = vec![0.5f32; 3 * w * h];
        let mut labels2 = labels.clone();
        Augment {
            flip: false,
            blur_chance: 1.0,
            ..Augment::default()
        }
        .apply(&mut Random::from_seed(1), &mut rgb2, &mut labels2, w, h);
        assert_eq!(labels2, labels);
        assert!(rgb2.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn a_blur_keeps_a_flat_picture_flat_and_spreads_a_dot() {
        let mut flat = vec![0.25f32; 49];
        gaussian_blur(&mut flat, 7, 7, 1.0);
        assert!(flat.iter().all(|v| (v - 0.25).abs() < 1e-5));
        let mut dot = vec![0.0f32; 49];
        dot[24] = 1.0;
        gaussian_blur(&mut dot, 7, 7, 1.0);
        let total: f32 = dot.iter().sum();
        assert!((total - 1.0).abs() < 1e-3, "{total}");
        assert!(dot[24] < 0.5 && dot[23] > 0.0);
    }

    #[test]
    fn a_pixel_to_ignore_weighs_nothing() {
        let batcher = PhotoBatcher::new(vec![0.5, 2.0]);
        let item = PhotoItem {
            image: vec![0.0; 3 * 4],
            labels: vec![0, 1, IGNORE, 7],
            size: 2,
        };
        let batch = batcher.batch(vec![item], &Device::flex());
        let weight: Vec<f32> = batch.weight.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(weight, [0.5, 2.0, 0.0, 0.0]);
        let class: Vec<i32> = batch
            .class
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .unwrap();
        assert_eq!(class, [0, 1, 0, 0]);
    }

    #[test]
    fn classes_json_names_the_classes_and_a_missing_one_is_numbered() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(CLASSES_FILE);
        std::fs::write(
            &path,
            r##"{"background": {"index": 0, "name": "background", "color": "#ffffff"},
                "classes": [{"index": 1, "name": "buildings", "color": "#808080"},
                            {"index": 2, "name": "water", "color": "#1e90ff"}]}"##,
        )
        .unwrap();
        let classes = PhotoClasses::read(&path).unwrap().at_least(4);
        assert_eq!(
            classes.names,
            ["background", "buildings", "water", "class 3"]
        );
        assert_eq!(classes.colors[2], [0x1e, 0x90, 0xff]);
        let again = dir.path().join("again.json");
        classes.write(&again).unwrap();
        assert_eq!(PhotoClasses::read(&again).unwrap(), classes);
    }
}
