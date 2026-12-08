//! The terrain mask dataset as batches the network trains and is watched on.
//!
//! # What a run sees
//!
//! * **Training**: every item is a map of the training maps changed by a
//!   new random [`Recipe`] ([`augment`]), pieces of the other training maps
//!   pasted in: never the same sample twice. An epoch is
//!   [`TerrainBatchSettings::samples_per_map`] samples of each map, and the
//!   next epoch's are new ([`Pass`]).
//! * **Validation**: each map only resized ([`Recipe::plain`]), the same
//!   every epoch, so that one epoch's score can be put beside the next.
//!
//! # Which maps
//!
//! The training maps are those of one split, the validation maps those of
//! another ([`choose_maps`]). Where the two are the same split, the maps are
//! divided between them by the ground they show (their `group`), a share
//! [`TerrainBatchSettings::valid_share`] of the groups to validation: what a
//! first network, trained on the masks of the test split alone to propose
//! the training split's masks, is watched on.
//!
//! # Sizes
//!
//! Every map is read once, brought down to twice the long side it is read
//! at (what [`augment`] works at), and kept in memory. A training sample's
//! long side is 0.8 to 1.25 times [`TerrainBatchSettings::long_side`], and
//! every one is laid on the same square canvas, as large as the largest can
//! be, padded with white paper which counts for nothing: a GPU meets one
//! shape of tensor. A validation map's long side is the long side, and it is
//! read alone, on a canvas rounded up to
//! [`super::net::IsTerrainConfig::multiple`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Device, Tensor, TensorData};
use image::{GrayImage, RgbImage};

use super::augment::{augment, Recipe, Sample, TERRAIN};
use super::data::{TerrainDataset, TerrainMap};
use crate::net::data::Pass;
use crate::net::overprint::batches::{normalize, PAPER};
use crate::net::overprint::data::Split;
use crate::random::Random;

/// The paper resolution assumed for a map whose own is unknown, in pixels
/// per mm: one at random between these, as `mauro net terrain show` does.
pub const UNKNOWN_PX_PER_MM: (f64, f64) = (4.0, 6.0);

/// The largest a training sample's long side is, against the long side
/// asked for (see [`Recipe::random`]).
pub const LARGEST_SAMPLE: f64 = 1.25;

/// How the batches are made.
#[derive(Clone, Debug)]
pub struct TerrainBatchSettings {
    /// The long side a map is read at, in pixels.
    pub long_side: u32,
    /// How many samples of each training map an epoch is.
    pub samples_per_map: usize,
    /// The split the network trains on.
    pub train_split: Split,
    /// The split it is watched on.
    pub valid_split: Split,
    /// Where the two are the same: the share of its groups watched on.
    pub valid_share: f64,
    /// What the samples and the division come out of.
    pub seed: u64,
    /// What a picture's sides must divide by.
    pub multiple: usize,
}

/// `value` rounded up to a whole number of `multiple`s, at least one.
pub fn round_up(value: usize, multiple: usize) -> usize {
    value.max(1).div_ceil(multiple) * multiple
}

/// A number out of `seed` and `value` which looks random: how a group is
/// put on one side or the other, and an item's samples seeded.
fn mix(seed: u64, value: u64) -> u64 {
    let mut z = seed ^ value.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The hash of a word, for [`mix`].
fn word(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// The training maps and the validation maps, as `settings` says (see the
/// module's documentation): where the two splits are the same, its groups
/// are divided, at least one each side when there are two groups or more.
pub fn choose_maps<'a>(
    dataset: &'a TerrainDataset,
    settings: &TerrainBatchSettings,
) -> (Vec<&'a TerrainMap>, Vec<&'a TerrainMap>) {
    if settings.train_split != settings.valid_split {
        return (
            dataset.split(settings.train_split).collect(),
            dataset.split(settings.valid_split).collect(),
        );
    }
    let maps: Vec<&TerrainMap> = dataset.split(settings.train_split).collect();
    let mut groups: Vec<&str> = maps.iter().map(|m| m.group.as_str()).collect();
    groups.sort_unstable();
    groups.dedup();
    groups.sort_by_key(|g| mix(settings.seed, word(g)));
    let mut watched = (settings.valid_share * groups.len() as f64).round() as usize;
    if groups.len() >= 2 {
        watched = watched.clamp(1, groups.len() - 1);
    } else {
        watched = 0;
    }
    let valid_groups = &groups[..watched];
    let (valid, train) = maps
        .into_iter()
        .partition(|m| valid_groups.contains(&m.group.as_str()));
    (train, valid)
}

/// A map read and brought down to `work` pixels on its long side at most;
/// an unknown paper resolution is picked from `random`.
pub fn load(
    dataset: &TerrainDataset,
    map: &TerrainMap,
    work: u32,
    random: &mut Random,
) -> Result<Sample, String> {
    let image = dataset.image(map).map_err(|e| e.to_string())?;
    let mask = dataset.mask(map).map_err(|e| e.to_string())?;
    let px_per_mm = map
        .px_per_mm
        .unwrap_or_else(|| random.between(UNKNOWN_PX_PER_MM.0, UNKNOWN_PX_PER_MM.1));
    Ok(Sample::new(image, mask, px_per_mm).shrunk(work))
}

/// Every one of `maps` read ([`load`]) at `work` pixels, on as many threads
/// as the machine has, in order.
pub fn load_all(
    dataset: &TerrainDataset,
    maps: &[&TerrainMap],
    work: u32,
    seed: u64,
) -> Result<Vec<(String, Sample)>, String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(maps.len().max(1));
    let next = AtomicUsize::new(0);
    let mut loaded: Vec<Option<Result<Sample, String>>> = (0..maps.len()).map(|_| None).collect();
    let slots: Vec<std::sync::Mutex<&mut Option<Result<Sample, String>>>> =
        loaded.iter_mut().map(std::sync::Mutex::new).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= maps.len() {
                    break;
                }
                let mut random = Random::from_seed(mix(seed, word(&maps[i].key)));
                let sample = load(dataset, maps[i], work, &mut random);
                **slots[i].lock().unwrap() = Some(sample);
            });
        }
    });
    drop(slots);
    maps.iter()
        .zip(loaded)
        .map(|(map, sample)| {
            let sample = sample.expect("every map is loaded")?;
            Ok((map.key.clone(), sample))
        })
        .collect()
}

/// One sample: the picture and its mask, and the canvas it is to be laid on.
#[derive(Clone, Debug)]
pub struct Item {
    /// The picture.
    pub image: RgbImage,
    /// Its mask: [`TERRAIN`] where there is terrain.
    pub mask: GrayImage,
    /// The canvas it is laid on, at least: width and height.
    pub canvas: (usize, usize),
}

/// The maps of one side of a run, as items.
#[derive(Clone)]
pub struct TerrainSamples {
    maps: Arc<Vec<(String, Sample)>>,
    training: bool,
    settings: TerrainBatchSettings,
    pass: Pass,
}

impl TerrainSamples {
    /// The training samples of `maps` (read at twice the long side), each
    /// changed by a random recipe, pieces taken from the others.
    pub fn training(maps: Arc<Vec<(String, Sample)>>, settings: TerrainBatchSettings) -> Self {
        TerrainSamples {
            maps,
            training: true,
            settings,
            pass: Pass::default(),
        }
    }

    /// The validation samples of `maps`: each only resized.
    pub fn validation(maps: Arc<Vec<(String, Sample)>>, settings: TerrainBatchSettings) -> Self {
        TerrainSamples {
            maps,
            training: false,
            settings,
            pass: Pass::default(),
        }
    }

    /// The pass the samples are of: what moves the training samples on.
    pub fn pass(&self) -> Pass {
        self.pass.clone()
    }

    /// How many maps there are.
    pub fn maps(&self) -> usize {
        self.maps.len()
    }

    /// The side of the square canvas every training sample is laid on.
    pub fn training_canvas(settings: &TerrainBatchSettings) -> usize {
        round_up(
            (settings.long_side as f64 * LARGEST_SAMPLE).ceil() as usize,
            settings.multiple,
        )
    }

    /// Item `index`, as [`Dataset::get`] hands it.
    pub fn sample(&self, index: usize) -> Option<Item> {
        if index >= self.len() {
            return None;
        }
        let n = self.maps.len();
        let (_, sample) = &self.maps[index % n];
        if !self.training {
            let made = sample.with_long_side(self.settings.long_side);
            let canvas = (
                round_up(made.image.width() as usize, self.settings.multiple),
                round_up(made.image.height() as usize, self.settings.multiple),
            );
            return Some(Item {
                image: made.image,
                mask: made.mask,
                canvas,
            });
        }
        let seed = mix(
            self.settings.seed,
            ((self.pass.get() as u64) << 32) ^ index as u64,
        );
        let mut random = Random::from_seed(seed);
        let recipe = Recipe::random(self.settings.long_side, &mut random);
        let maps = &self.maps;
        let own = index % n;
        let mut donor = |random: &mut Random| {
            if n < 2 {
                return None;
            }
            // Any map but this one.
            let mut other = random.below(n - 1);
            if other >= own {
                other += 1;
            }
            let (key, sample) = &maps[other];
            Some((key.clone(), sample.clone()))
        };
        let made = augment(sample, &recipe, &mut donor, &mut random);
        let side = Self::training_canvas(&self.settings);
        Some(Item {
            image: made.sample.image,
            mask: made.sample.mask,
            canvas: (side, side),
        })
    }
}

impl Dataset<Item> for TerrainSamples {
    fn len(&self) -> usize {
        if self.training {
            self.maps.len() * self.settings.samples_per_map.max(1)
        } else {
            self.maps.len()
        }
    }

    /// Item `index`. Past the end is the error burn reads as the end.
    fn get(&self, index: usize) -> Result<Item, DatasetError> {
        self.sample(index)
            .ok_or_else(|| DatasetError::new(std::io::Error::other("past the end")))
    }
}

/// A batch: the pictures, their targets and where they are.
#[derive(Clone, Debug)]
pub struct TerrainBatch {
    /// The pictures, `[B, 3, H, W]`, normalized and padded with paper.
    pub image: Tensor<4>,
    /// One for terrain, `[B, 1, H, W]`.
    pub target: Tensor<4>,
    /// One for a pixel of a picture, nought for one of padding, `[B, 1, H, W]`.
    pub valid: Tensor<4>,
}

/// Stacks items into a batch, each in the top left corner of one canvas.
#[derive(Clone, Debug)]
pub struct TerrainBatcher {
    multiple: usize,
    /// For the validation loader: the training's pass, and the last pass the
    /// device's idle memory was handed back at (as the overprint network's
    /// batcher does).
    cleanup: Option<(Pass, Arc<AtomicUsize>)>,
}

impl TerrainBatcher {
    /// A batcher for pictures whose sides must divide by `multiple`.
    pub fn new(multiple: usize) -> Self {
        TerrainBatcher {
            multiple,
            cleanup: None,
        }
    }

    /// A batcher which hands the device's idle memory back before its first
    /// batch of each of `pass`'s passes: the validation loader's.
    pub fn cleaning_each_pass(multiple: usize, pass: Pass) -> Self {
        TerrainBatcher {
            multiple,
            cleanup: Some((pass, Arc::new(AtomicUsize::new(usize::MAX)))),
        }
    }

    /// Stacks `items` onto one canvas, as large as the largest asks for.
    pub fn stack(&self, items: &[Item], device: &Device) -> TerrainBatch {
        let width = items
            .iter()
            .map(|i| i.canvas.0.max(i.image.width() as usize))
            .max()
            .unwrap_or(1);
        let height = items
            .iter()
            .map(|i| i.canvas.1.max(i.image.height() as usize))
            .max()
            .unwrap_or(1);
        let (width, height) = (
            round_up(width, self.multiple),
            round_up(height, self.multiple),
        );
        let batch = items.len().max(1);
        let plane = width * height;
        let mut image = vec![PAPER; batch * 3 * plane];
        let mut target = vec![0f32; batch * plane];
        let mut valid = vec![0f32; batch * plane];
        for (b, item) in items.iter().enumerate() {
            for (x, y, pixel) in item.image.enumerate_pixels() {
                let at = y as usize * width + x as usize;
                for c in 0..3 {
                    image[(b * 3 + c) * plane + at] = normalize(pixel.0[c]);
                }
                valid[b * plane + at] = 1.0;
                if item.mask.get_pixel(x, y).0[0] == TERRAIN {
                    target[b * plane + at] = 1.0;
                }
            }
        }
        let grid = |values: Vec<f32>| -> Tensor<4> {
            Tensor::from_data(TensorData::new(values, [batch, 1, height, width]), device)
        };
        TerrainBatch {
            image: Tensor::from_data(TensorData::new(image, [batch, 3, height, width]), device),
            target: grid(target),
            valid: grid(valid),
        }
    }
}

impl Batcher<Item, TerrainBatch> for TerrainBatcher {
    fn batch(&self, items: Vec<Item>, device: &Device) -> TerrainBatch {
        if let Some((pass, cleaned)) = &self.cleanup {
            let now = pass.get();
            if cleaned.swap(now, Ordering::SeqCst) != now {
                device.memory_cleanup();
            }
        }
        self.stack(&items, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    fn sample(w: u32, h: u32) -> Sample {
        let mut image = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(w, h);
        for y in h / 4..h * 3 / 4 {
            for x in w / 4..w * 3 / 4 {
                image.put_pixel(x, y, Rgb([120, 180, 90]));
                mask.put_pixel(x, y, Luma([TERRAIN]));
            }
        }
        Sample::new(image, mask, 3.0)
    }

    fn settings() -> TerrainBatchSettings {
        TerrainBatchSettings {
            long_side: 96,
            samples_per_map: 3,
            train_split: Split::Train,
            valid_split: Split::Val,
            valid_share: 0.2,
            seed: 1,
            multiple: 32,
        }
    }

    #[test]
    fn a_training_sample_is_new_every_pass_and_fits_its_canvas() {
        let maps = Arc::new(vec![
            ("a".to_string(), sample(200, 150)),
            ("b".to_string(), sample(160, 220)),
        ]);
        let set = TerrainSamples::training(maps, settings());
        assert_eq!(set.len(), 6);
        let first = set.get(0).unwrap();
        assert_eq!(first.canvas, (128, 128));
        assert!(first.image.width() as usize <= 128 && first.image.height() as usize <= 128);
        assert_eq!(first.image.dimensions(), first.mask.dimensions());
        // The same item of the same pass is the same sample.
        assert_eq!(set.get(0).unwrap().image, first.image);
        let changed = (1..6).any(|pass| {
            set.pass().set(pass);
            set.get(0).unwrap().image != first.image
        });
        assert!(changed);
    }

    #[test]
    fn a_validation_map_is_only_resized() {
        let maps = Arc::new(vec![("a".to_string(), sample(200, 150))]);
        let set = TerrainSamples::validation(maps, settings());
        assert_eq!(set.len(), 1);
        let item = set.get(0).unwrap();
        assert_eq!(item.image.dimensions(), (96, 72));
        assert_eq!(item.canvas, (96, 96));
        assert!(set.get(1).is_err());
    }

    #[test]
    fn the_padding_counts_for_nothing() {
        let device = Device::flex();
        let maps = Arc::new(vec![("a".to_string(), sample(200, 150))]);
        let item = TerrainSamples::validation(maps, settings()).get(0).unwrap();
        let batch = TerrainBatcher::new(32).stack(&[item], &device);
        assert_eq!(batch.image.dims(), [1, 3, 96, 96]);
        let valid: f32 = batch.valid.sum().into_scalar();
        assert_eq!(valid, 96.0 * 72.0);
        let target: f32 = batch.target.sum().into_scalar();
        assert_eq!(target, 48.0 * 36.0);
    }

    #[test]
    fn one_split_is_divided_by_groups() {
        let line = |key: &str, group: &str| {
            format!("{key},course,test,{group},h,,d,10000,0.5,100,100,100,100,5.9,paper,0.5,1000")
        };
        let header = "key,answer,split,group,sha256,livelox_id,dir,scale,px_per_m,orig_width,\
                      orig_height,width,height,px_per_mm,resize,terrain,ms";
        let rows: Vec<String> = (0..10)
            .map(|i| line(&format!("k{i}"), &format!("g{}", i / 2)))
            .collect();
        let text = format!("{header}\n{}\n", rows.join("\n"));
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("labels.csv"), text).unwrap();
        let dataset = TerrainDataset::open(dir.path()).unwrap();
        let settings = TerrainBatchSettings {
            train_split: Split::Test,
            valid_split: Split::Test,
            ..settings()
        };
        let (train, valid) = choose_maps(&dataset, &settings);
        assert_eq!(train.len() + valid.len(), 10);
        assert_eq!(valid.len(), 2);
        // Maps of one ground stay together.
        for v in &valid {
            assert!(train.iter().all(|t| t.group != v.group));
        }
        // The same seed divides them the same way.
        let (_, again) = choose_maps(&dataset, &settings);
        let keys = |m: &[&TerrainMap]| m.iter().map(|m| m.key.clone()).collect::<Vec<_>>();
        assert_eq!(keys(&valid), keys(&again));
    }
}
