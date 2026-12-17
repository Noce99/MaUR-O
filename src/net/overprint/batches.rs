//! The overprint dataset as batches of whole maps.
//!
//! # What a run sees
//!
//! * **Real maps, always whole**, with the answer they were given. A crop of
//!   a map with a course may hold none of it, and then its answer is wrong.
//! * **Synthetic maps**: each clean training map with a course drawn on
//!   ([`super::synthetic`]), a new course and a new look every pass. The
//!   clean map stays a negative beside it, in the same batch, so what tells
//!   the two apart is the course and not the kind of map.
//!
//! Validation (and the test) holds real maps only, never varied.
//!
//! # The heat map's targets
//!
//! The network answers with a heat map at a sixteenth of the picture
//! ([`super::net`]); a cell of it is learnt from where its answer is known:
//!
//! * a synthetic map: one where the renderer's mask says the course is,
//!   nought elsewhere;
//! * a real clean map: nought everywhere — no course is anywhere on it;
//! * a real map with a course: not at all, since where its course is nobody
//!   drew. It is learnt from by its answer alone.
//!
//! # Sizes
//!
//! Every map is turned to lie landscape, and a batch is maps laid on one
//! canvas, padded with white paper: a canvas's sides are multiples of
//! [`CANVAS_STEP`], so that a GPU meets a few shapes of tensor rather than a
//! new one every batch. The padding's cells are left out of the pooling and
//! the loss. Maps larger than [`BatchSettings::max_pixels`] are scaled down
//! to it. The batches are made once, from the maps' sizes in `labels.csv`:
//! as many maps on a canvas as [`BatchSettings::batch_pixels`] allows, at most
//! [`BatchSettings::batch_size`], every batch of a canvas holding as many
//! (the last filled up with blank paper which counts for nothing); burn then
//! shuffles their order every pass.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Device, Tensor, TensorData};
use image::imageops::{self, FilterType};
use image::{GrayImage, RgbImage};

use super::data::{Answer, MapEntry, OverprintDataset, Split};
use super::net::REDUCTIONS;
use super::synthetic::{synthesize, CourseChoice};
use crate::net::data::Pass;
use crate::random::Random;

/// How many pixels a cell of the heat map is across.
pub const CELL: usize = 1 << REDUCTIONS;

/// A mask value at or above which a pixel holds the course.
pub const MASK_THRESHOLD: u8 = 128;

/// The value a pixel's channel `byte` is handed to the network as: paper
/// white is 2, ink black −2.
pub fn normalize(byte: u8) -> f32 {
    (f32::from(byte) / 255.0 - 0.5) * 4.0
}

/// What white paper is, normalized: what a batch is padded with.
pub const PAPER: f32 = 2.0;

/// How the batches are made and varied.
#[derive(Clone, Debug)]
pub struct BatchSettings {
    /// At most this many maps a batch.
    pub batch_size: usize,
    /// At most this many pixels a batch, the padding included.
    pub batch_pixels: usize,
    /// A map larger than this many pixels is scaled down to it.
    pub max_pixels: usize,
    /// The training maps are scaled by a factor between these, one a batch.
    pub scale: (f64, f64),
    /// How far a training map's brightness and contrast are varied, either
    /// way.
    pub color_jitter: f32,
    /// What a real map with a course counts for in the loss, against one for
    /// every other map.
    pub course_weight: f32,
    /// What a cell of a synthetic course counts for in the heat map's loss,
    /// against one for every other cell.
    pub positive_cell_weight: f32,
    /// What the pass's courses, looks and variations come out of.
    pub seed: u64,
}

impl Default for BatchSettings {
    fn default() -> BatchSettings {
        BatchSettings {
            batch_size: 6,
            batch_pixels: 6_000_000,
            max_pixels: 5_000_000,
            scale: (0.8, 1.1),
            color_jitter: 0.1,
            course_weight: 2.0,
            positive_cell_weight: 5.0,
            seed: 0,
        }
    }
}

/// One map of a batch, before it is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Planned {
    /// Which map of [`OverprintDataset::maps`].
    pub map: usize,
    /// With a course drawn on.
    pub synthetic: bool,
}

/// The scale a `width` by `height` map is read at: its own, scaled down to at
/// most `max_pixels`, and further where the canvas it would need when scaled
/// by `largest` on top would hold more than [`MAX_BATCH_PIXELS`].
pub fn fit_scale(width: u32, height: u32, max_pixels: usize, largest: f64) -> f64 {
    let pixels = f64::from(width) * f64::from(height);
    let mut s = if pixels > max_pixels as f64 {
        (max_pixels as f64 / pixels).sqrt()
    } else {
        1.0
    };
    let canvas = |s: f64| {
        let side = |v: u32| canvas_up((f64::from(v) * s * largest).ceil() as usize);
        side(width) * side(height)
    };
    while canvas(s) > MAX_BATCH_PIXELS && s > 0.05 {
        s *= 0.97;
    }
    s
}

/// The scale `map` is read at; see [`fit_scale`].
fn base_scale(map: &MapEntry, max_pixels: usize, largest: f64) -> f64 {
    fit_scale(map.width, map.height, max_pixels, largest)
}

/// `value` rounded up to a whole number of cells.
fn cells_up(value: usize) -> usize {
    value.div_ceil(CELL) * CELL
}

/// The step a canvas's sides are rounded up to. A GPU backend compiles and
/// tunes its kernels for every shape of tensor it meets; maps of every size
/// would give it a new shape every batch, so they are laid on a few canvases
/// instead.
pub const CANVAS_STEP: usize = 512;

/// The most pixels one batch may hold, maps and padding together. A
/// convolution runs on the GPU as a product of matrices with a row for every
/// pixel of the batch at half its size, and CUDA's grid holds at most
/// 65 535 blocks of 32 of them: about 8.4 million pixels at full size.
pub const MAX_BATCH_PIXELS: usize = 8_000_000;

/// `value` rounded up to a whole number of [`CANVAS_STEP`]s.
pub fn canvas_up(value: usize) -> usize {
    value.max(1).div_ceil(CANVAS_STEP) * CANVAS_STEP
}

/// A batch, planned: its canvas, how many maps it holds (`slots`, the same
/// for every batch on that canvas, so that every batch of a canvas is one
/// shape of tensor; a slot with no map is blank paper counting for nothing)
/// and its maps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedBatch {
    /// The canvas's width and height, in pixels.
    pub canvas: (usize, usize),
    /// How many maps a batch on this canvas holds.
    pub slots: usize,
    /// The maps.
    pub maps: Vec<Planned>,
}

/// Groups `items` into batches by canvas: each map turned to lie landscape,
/// read at `largest` times its own scale at most, on the smallest canvas
/// which holds it; as many maps a batch as [`BatchSettings::batch_pixels`]
/// allows on that canvas, at most [`BatchSettings::batch_size`].
pub fn group(
    dataset: &OverprintDataset,
    items: Vec<Planned>,
    settings: &BatchSettings,
    largest: f64,
) -> Vec<PlannedBatch> {
    let canvas = |p: &Planned| {
        let map = &dataset.maps[p.map];
        let s = base_scale(map, settings.max_pixels, largest) * largest;
        let (w, h) = (
            (map.width as f64 * s).ceil() as usize,
            (map.height as f64 * s).ceil() as usize,
        );
        (canvas_up(w.max(h)), canvas_up(w.min(h)))
    };
    let mut items = items;
    // A map and its synthetic twin land side by side.
    items.sort_by_key(|p| (canvas(p), p.map, p.synthetic));
    let mut batches: Vec<PlannedBatch> = Vec::new();
    for item in items {
        let at = canvas(&item);
        let slots = (settings.batch_pixels / (at.0 * at.1)).clamp(1, settings.batch_size.max(1));
        match batches.last_mut() {
            Some(last) if last.canvas == at && last.maps.len() < last.slots => last.maps.push(item),
            _ => batches.push(PlannedBatch {
                canvas: at,
                slots,
                maps: vec![item],
            }),
        }
    }
    batches
}

/// One map, read and made ready: what [`OverprintBatcher`] stacks.
#[derive(Clone, Debug)]
pub struct Prepared {
    /// The map, as it is to be seen.
    pub image: RgbImage,
    /// Where its course is, for a synthetic map.
    pub mask: Option<GrayImage>,
    /// One for a course, nought for none.
    pub label: f32,
    /// What the map counts for in the loss.
    pub weight: f32,
    /// Whether its heat map is learnt from: a synthetic map's by its mask, a
    /// real clean map's as nought everywhere.
    pub cells_known: bool,
    /// What a cell of its course counts for, against one for every other.
    pub positive_cell_weight: f32,
    /// A real map, not a synthetic one.
    pub real: bool,
    /// Its key.
    pub key: String,
}

/// A batch's maps, and the canvas and slots they are laid on.
#[derive(Clone, Debug)]
pub struct Item {
    /// The canvas's width and height, in pixels.
    pub canvas: (usize, usize),
    /// How many maps the batch holds, blank ones included.
    pub slots: usize,
    /// The maps.
    pub maps: Vec<Prepared>,
}

/// The maps of one split, in batches.
pub struct OverprintBatches {
    dataset: Arc<OverprintDataset>,
    batches: Vec<PlannedBatch>,
    settings: BatchSettings,
    /// Whether the maps are varied (training) or read as they are.
    vary: bool,
    /// The largest a map is scaled to on top of its own scale.
    largest: f64,
    pass: Pass,
}

impl OverprintBatches {
    /// The training split: every map, and every clean one again with a
    /// course drawn on.
    pub fn training(dataset: Arc<OverprintDataset>, settings: BatchSettings) -> OverprintBatches {
        let mut items = Vec::new();
        for (index, map) in dataset.maps.iter().enumerate() {
            if map.split != Split::Train {
                continue;
            }
            items.push(Planned {
                map: index,
                synthetic: false,
            });
            if map.answer == Answer::Clean {
                items.push(Planned {
                    map: index,
                    synthetic: true,
                });
            }
        }
        let largest = settings.scale.1.max(1.0);
        let batches = group(&dataset, items, &settings, largest);
        OverprintBatches {
            dataset,
            batches,
            settings,
            vary: true,
            largest,
            pass: Pass::default(),
        }
    }

    /// The real maps of `split`, as they are.
    pub fn real(
        dataset: Arc<OverprintDataset>,
        split: Split,
        settings: BatchSettings,
    ) -> OverprintBatches {
        let items = dataset
            .maps
            .iter()
            .enumerate()
            .filter(|(_, m)| m.split == split)
            .map(|(map, _)| Planned {
                map,
                synthetic: false,
            })
            .collect();
        let batches = group(&dataset, items, &settings, 1.0);
        OverprintBatches {
            dataset,
            batches,
            settings,
            vary: false,
            largest: 1.0,
            pass: Pass::default(),
        }
    }

    /// The pass the training split is on: moved on once an epoch, so every
    /// pass draws new courses.
    pub fn pass(&self) -> Pass {
        self.pass.clone()
    }

    /// How many maps, real and synthetic, the batches hold.
    pub fn maps(&self) -> usize {
        self.batches.iter().map(|b| b.maps.len()).sum()
    }

    /// The batches, as planned.
    pub fn plan(&self) -> &[PlannedBatch] {
        &self.batches
    }

    /// Reads batch `index`.
    pub fn read(&self, index: usize) -> Result<Item, String> {
        let plan = &self.batches[index];
        let pass = self.pass.get() as u64;
        let mut random = Random::from_seed(
            self.settings
                .seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add(pass.wrapping_mul(1_000_003))
                .wrapping_add(index as u64),
        );
        let scale = if self.vary {
            random.between(self.settings.scale.0, self.settings.scale.1)
        } else {
            1.0
        };
        // A map and its synthetic twin are read once.
        let mut read: HashMap<usize, RgbImage> = HashMap::new();
        let mut out = Vec::with_capacity(plan.maps.len());
        for planned in &plan.maps {
            let map = &self.dataset.maps[planned.map];
            if let std::collections::hash_map::Entry::Vacant(slot) = read.entry(planned.map) {
                slot.insert(self.dataset.image(map).map_err(|e| e.to_string())?);
            }
            let original = &read[&planned.map];
            let (image, mask) = if planned.synthetic {
                let drawn =
                    synthesize(&self.dataset, map, original, CourseChoice::Any, &mut random)
                        .map_err(|e| e.to_string())?
                        .drawn;
                (drawn.image, Some(drawn.mask))
            } else {
                (original.clone(), None)
            };
            let s = base_scale(map, self.settings.max_pixels, self.largest) * scale;
            let (image, mask) = resize(image, mask, s);
            let (mut image, mut mask) = landscape(image, mask);
            if self.vary {
                (image, mask) = turn(image, mask, &mut random);
                jitter(&mut image, self.settings.color_jitter, &mut random);
            }
            let course = map.answer == Answer::Course;
            out.push(Prepared {
                image,
                mask,
                label: if planned.synthetic || course {
                    1.0
                } else {
                    0.0
                },
                weight: if course && !planned.synthetic {
                    self.settings.course_weight
                } else {
                    1.0
                },
                cells_known: planned.synthetic || !course,
                positive_cell_weight: self.settings.positive_cell_weight,
                real: !planned.synthetic,
                key: map.key.clone(),
            });
        }
        Ok(Item {
            canvas: plan.canvas,
            slots: plan.slots,
            maps: out,
        })
    }
}

/// Scales a map and its mask by `s`.
fn resize(image: RgbImage, mask: Option<GrayImage>, s: f64) -> (RgbImage, Option<GrayImage>) {
    if (s - 1.0).abs() < 1.0e-3 {
        return (image, mask);
    }
    let (w, h) = image.dimensions();
    let (nw, nh) = (
        ((w as f64 * s).round() as u32).max(1),
        ((h as f64 * s).round() as u32).max(1),
    );
    let image = imageops::resize(&image, nw, nh, FilterType::Triangle);
    let mask = mask.map(|m| imageops::resize(&m, nw, nh, FilterType::Triangle));
    (image, mask)
}

/// Turns a map to lie landscape, as every map is read.
pub fn landscape(image: RgbImage, mask: Option<GrayImage>) -> (RgbImage, Option<GrayImage>) {
    if image.height() > image.width() {
        (
            imageops::rotate90(&image),
            mask.map(|m| imageops::rotate90(&m)),
        )
    } else {
        (image, mask)
    }
}

/// Half the time upside down, half the time mirrored: a course reads the
/// same any way up.
fn turn(
    mut image: RgbImage,
    mut mask: Option<GrayImage>,
    random: &mut Random,
) -> (RgbImage, Option<GrayImage>) {
    if random.chance(0.5) {
        imageops::rotate180_in_place(&mut image);
        if let Some(m) = &mut mask {
            imageops::rotate180_in_place(m);
        }
    }
    if random.chance(0.5) {
        imageops::flip_horizontal_in_place(&mut image);
        if let Some(m) = &mut mask {
            imageops::flip_horizontal_in_place(m);
        }
    }
    (image, mask)
}

/// Brighter or darker, more or less contrast, by up to `amount` either way.
fn jitter(image: &mut RgbImage, amount: f32, random: &mut Random) {
    if amount <= 0.0 {
        return;
    }
    let brightness = random.symmetric(f64::from(amount)) as f32 * 255.0;
    let contrast = 1.0 + random.symmetric(f64::from(amount)) as f32;
    for pixel in image.pixels_mut() {
        for c in &mut pixel.0 {
            let v = (f32::from(*c) - 128.0) * contrast + 128.0 + brightness;
            *c = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

impl Dataset<Item> for OverprintBatches {
    fn len(&self) -> usize {
        self.batches.len()
    }

    /// Batch `index`. Past the end is the error burn reads as the end; a map
    /// which cannot be read mid-run panics, naming it, rather than cut the
    /// epoch short without a word.
    fn get(&self, index: usize) -> Result<Item, DatasetError> {
        if index >= self.batches.len() {
            return Err(DatasetError::new(std::io::Error::other("past the end")));
        }
        Ok(self
            .read(index)
            .unwrap_or_else(|e| panic!("cannot read a map mid-run: {e}")))
    }
}

/// A batch, as the tensors a step takes.
#[derive(Clone, Debug)]
pub struct OverprintBatch {
    /// The maps, `[B, 3, H, W]`, normalized and padded with paper.
    pub image: Tensor<4>,
    /// One for a cell of a map, nought for one of padding, `[B, 1, H/16, W/16]`.
    pub valid: Tensor<4>,
    /// Each map's answer, one for a course, `[B]`.
    pub label: Tensor<1>,
    /// What each map counts for in the loss, `[B]`.
    pub weight: Tensor<1>,
    /// Each cell's target, `[B, 1, H/16, W/16]`.
    pub cell_target: Tensor<4>,
    /// What each cell counts for in the heat map's loss, nought where it is
    /// not known or is padding, `[B, 1, H/16, W/16]`.
    pub cell_weight: Tensor<4>,
    /// One for a real map, nought for a synthetic one, `[B]`.
    pub real: Tensor<1>,
}

/// Stacks a batch's maps into tensors (burn hands it one batch at a time).
#[derive(Clone, Debug, Default)]
pub struct OverprintBatcher {
    /// For the validation loader: the training's pass, and the last pass the
    /// device's idle memory was handed back at. See
    /// [`OverprintBatcher::cleaning_each_pass`].
    cleanup: Option<(Pass, Arc<AtomicUsize>)>,
}

/// The heat map's cells of one map: whether each is the map's, its target
/// and its weight, over a `cells_w` by `cells_h` grid.
fn cells(item: &Prepared, cells_w: usize, cells_h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (w, h) = (item.image.width() as usize, item.image.height() as usize);
    let n = cells_w * cells_h;
    let (mut valid, mut target, mut weight) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    for cy in 0..cells_h {
        for cx in 0..cells_w {
            let (x0, y0) = (cx * CELL, cy * CELL);
            if x0 >= w || y0 >= h {
                continue;
            }
            let i = cy * cells_w + cx;
            valid[i] = 1.0;
            if !item.cells_known {
                continue;
            }
            let course = item.mask.as_ref().is_some_and(|mask| {
                (y0..(y0 + CELL).min(h)).any(|y| {
                    (x0..(x0 + CELL).min(w))
                        .any(|x| mask.get_pixel(x as u32, y as u32).0[0] >= MASK_THRESHOLD)
                })
            });
            target[i] = if course { 1.0 } else { 0.0 };
            weight[i] = if course {
                item.positive_cell_weight
            } else {
                1.0
            };
        }
    }
    (valid, target, weight)
}

impl OverprintBatcher {
    /// A batcher which hands the device's idle memory back before its first
    /// batch of each of `pass`'s passes. The validation loader's: the
    /// memory pool still holds what the training's batches used, and the
    /// validation's maps, of other sizes, would be allocated on top of it
    /// (out of memory, on a 16 GB card).
    pub fn cleaning_each_pass(pass: Pass) -> Self {
        Self {
            cleanup: Some((pass, Arc::new(AtomicUsize::new(usize::MAX)))),
        }
    }

    /// Stacks `items` onto a canvas of `canvas` pixels (rounded up to whole
    /// cells, and at least as large as every map), `slots` of them, the
    /// slots with no map blank paper counting for nothing.
    pub fn stack(
        items: &[Prepared],
        canvas: (usize, usize),
        slots: usize,
        device: &Device,
    ) -> OverprintBatch {
        let width = cells_up(
            items
                .iter()
                .map(|i| i.image.width() as usize)
                .max()
                .unwrap_or(0)
                .max(canvas.0)
                .max(CELL),
        );
        let height = cells_up(
            items
                .iter()
                .map(|i| i.image.height() as usize)
                .max()
                .unwrap_or(0)
                .max(canvas.1)
                .max(CELL),
        );
        let (cw, ch) = (width / CELL, height / CELL);
        let batch = slots.max(items.len()).max(1);
        let plane = width * height;
        let cells_n = batch * cw * ch;
        let mut image = vec![PAPER; batch * 3 * plane];
        let (mut valid, mut target, mut weight) = (
            Vec::with_capacity(cells_n),
            Vec::with_capacity(cells_n),
            Vec::with_capacity(cells_n),
        );
        for (b, item) in items.iter().enumerate() {
            for (x, y, pixel) in item.image.enumerate_pixels() {
                let at = y as usize * width + x as usize;
                for c in 0..3 {
                    image[(b * 3 + c) * plane + at] = normalize(pixel.0[c]);
                }
            }
            let (v, t, w) = cells(item, cw, ch);
            valid.extend(v);
            target.extend(t);
            weight.extend(w);
        }
        valid.resize(cells_n, 0.0);
        target.resize(cells_n, 0.0);
        weight.resize(cells_n, 0.0);
        let per_map = |f: &dyn Fn(&Prepared) -> f32| -> Vec<f32> {
            let mut values: Vec<f32> = items.iter().map(f).collect();
            values.resize(batch, 0.0);
            values
        };
        let floats = |values: Vec<f32>| -> Tensor<1> {
            let n = values.len();
            Tensor::from_data(TensorData::new(values, [n]), device)
        };
        let grid = |values: Vec<f32>| -> Tensor<4> {
            Tensor::from_data(TensorData::new(values, [batch, 1, ch, cw]), device)
        };
        OverprintBatch {
            image: Tensor::from_data(TensorData::new(image, [batch, 3, height, width]), device),
            valid: grid(valid),
            label: floats(per_map(&|i| i.label)),
            weight: floats(per_map(&|i| i.weight)),
            cell_target: grid(target),
            cell_weight: grid(weight),
            real: floats(per_map(&|i| if i.real { 1.0 } else { 0.0 })),
        }
    }
}

impl Batcher<Item, OverprintBatch> for OverprintBatcher {
    fn batch(&self, items: Vec<Item>, device: &Device) -> OverprintBatch {
        if let Some((pass, cleaned)) = &self.cleanup {
            let now = pass.get();
            if cleaned.swap(now, Ordering::SeqCst) != now {
                device.memory_cleanup();
            }
        }
        // burn hands over one item at a time: one batch.
        let canvas = items.first().map_or((CELL, CELL), |i| i.canvas);
        let slots = items.iter().map(|i| i.slots).sum();
        let maps: Vec<Prepared> = items.into_iter().flat_map(|i| i.maps).collect();
        OverprintBatcher::stack(&maps, canvas, slots, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepared(w: u32, h: u32, mask: Option<GrayImage>, cells_known: bool) -> Prepared {
        Prepared {
            image: RgbImage::from_pixel(w, h, image::Rgb([0, 0, 0])),
            mask,
            label: 1.0,
            weight: 1.0,
            cells_known,
            positive_cell_weight: 5.0,
            real: false,
            key: String::new(),
        }
    }

    #[test]
    fn a_batch_is_padded_with_paper_and_its_cells_say_so() {
        let mut mask = GrayImage::new(40, 20);
        mask.put_pixel(35, 3, image::Luma([255]));
        let items = [
            prepared(40, 20, Some(mask), true),
            prepared(16, 16, None, false),
        ];
        let batch = OverprintBatcher::stack(&items, (0, 0), 2, &Device::flex());
        assert_eq!(batch.image.dims(), [2, 3, 32, 48]);
        assert_eq!(batch.valid.dims(), [2, 1, 2, 3]);
        let valid: Vec<f32> = batch.valid.into_data().iter::<f32>().collect();
        // The first map covers every cell (40×20 reaches into the third
        // column and the second row); the second only its first.
        assert_eq!(valid, [1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0.]);
        let target: Vec<f32> = batch.cell_target.into_data().iter::<f32>().collect();
        assert_eq!(&target[..6], [0., 0., 1., 0., 0., 0.]);
        let weight: Vec<f32> = batch.cell_weight.into_data().iter::<f32>().collect();
        assert_eq!(&weight[..6], [1., 1., 5., 1., 1., 1.]);
        // The second map's cells are not known: nothing to learn from.
        assert!(weight[6..].iter().all(|&w| w == 0.0));
        let image: Vec<f32> = batch.image.into_data().iter::<f32>().collect();
        assert_eq!(image[0], normalize(0));
        assert_eq!(image[47], PAPER);
    }

    #[test]
    fn a_batch_fills_its_slots_with_blank_paper_on_its_canvas() {
        let items = [prepared(40, 20, None, true)];
        let batch = OverprintBatcher::stack(&items, (64, 32), 3, &Device::flex());
        assert_eq!(batch.image.dims(), [3, 3, 32, 64]);
        let weight: Vec<f32> = batch.weight.into_data().iter::<f32>().collect();
        assert_eq!(weight, [1.0, 0.0, 0.0]);
        let valid: Vec<f32> = batch.valid.into_data().iter::<f32>().collect();
        assert_eq!(valid.iter().filter(|&&v| v > 0.0).count(), 3 * 2);
    }

    #[test]
    fn maps_are_grouped_by_canvas_and_each_canvas_holds_as_many() {
        let labels = (0..7)
            .map(|i| {
                let (w, h) = if i < 5 { (900, 1200) } else { (2000, 1000) };
                format!("{i},clean,train,{i},s,,d,,,{w},{h},{w},{h},5.9,paper,0")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let header = "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,\
                      orig_height,width,height,px_per_mm,resize,own_courses\n";
        let mut dataset = OverprintDataset::empty();
        dataset.maps = super::super::data::parse_labels(&format!("{header}{labels}")).unwrap();
        let items = (0..7)
            .map(|map| Planned {
                map,
                synthetic: false,
            })
            .collect();
        let settings = BatchSettings {
            batch_size: 4,
            batch_pixels: 3_200_000,
            ..BatchSettings::default()
        };
        let batches = group(&dataset, items, &settings, 1.0);
        // The portrait maps lie landscape on 1536×1024, two a batch, the last
        // with a blank slot; the others on 2048×1024, one a batch.
        let shapes: Vec<((usize, usize), usize, usize)> = batches
            .iter()
            .map(|b| (b.canvas, b.slots, b.maps.len()))
            .collect();
        assert_eq!(
            shapes,
            [
                ((1536, 1024), 2, 2),
                ((1536, 1024), 2, 2),
                ((1536, 1024), 2, 1),
                ((2048, 1024), 1, 1),
                ((2048, 1024), 1, 1),
            ]
        );
    }

    #[test]
    fn a_map_which_would_need_too_large_a_canvas_is_read_smaller() {
        // 4000×2000 at 5 Mpx would be 3163×1582, on a 3584×2048 canvas.
        let s = fit_scale(4000, 2000, 5_000_000, 1.1);
        let side = |v: u32| canvas_up((f64::from(v) * s * 1.1).ceil() as usize);
        assert!(side(4000) * side(2000) <= MAX_BATCH_PIXELS);
        assert!(s > 0.6, "{s}");
        assert_eq!(fit_scale(800, 600, 5_000_000, 1.1), 1.0);
    }

    #[test]
    fn turning_keeps_the_mask_on_the_course() {
        let mut image = RgbImage::from_pixel(10, 30, image::Rgb([255, 255, 255]));
        image.put_pixel(2, 25, image::Rgb([0, 0, 0]));
        let mut mask = GrayImage::new(10, 30);
        mask.put_pixel(2, 25, image::Luma([255]));
        for seed in 0..8 {
            let (i, m) = landscape(image.clone(), Some(mask.clone()));
            let (i, m) = turn(i, m, &mut Random::from_seed(seed));
            let m = m.unwrap();
            assert!(i.width() > i.height());
            for (x, y, p) in m.enumerate_pixels() {
                assert_eq!(p.0[0] == 255, i.get_pixel(x, y).0[0] == 0);
            }
        }
    }
}
