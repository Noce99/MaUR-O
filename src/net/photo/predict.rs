//! Reading an aerial photo with a trained photo network, and writing what
//! it read as a simplified map.
//!
//! The way there is the one [`crate::net::predict`] takes for a picture of a
//! map, with fewer steps in it: the photo is cut into tiles the network
//! reads one at a time ([`predict_photo`]), each pixel keeping the answer of
//! the tile which saw it furthest from its own edge; the class grid that
//! makes is vectorized ([`crate::vectorize::to_objects`]); and the regions
//! are written into a map whose symbols are the run's classes themselves —
//! one plain area symbol per class, in the class's own colour
//! ([`simplified_symbols`]), since a photo network's classes name kinds of
//! ground and not the symbols of any standard.
//!
//! # How much ground a pixel is
//!
//! A network trained on photos at half a metre a pixel has learnt what a
//! house looks like at half a metre a pixel. A photo at another density is
//! resampled to the run's ([`PhotoTrainingConfig::ground_resolution`],
//! which training records) before it is read; the map is laid out at the
//! photo's own, whichever was read, since the grid covers the same ground
//! either way.
//!
//! # OpenStreetMap
//!
//! A run which reads OpenStreetMap beside the photo (see
//! [`crate::net::photo::osm`]) is loaded with its branch, and reads a photo
//! here with OpenStreetMap off: the photo-only path of its network, which
//! it was trained to read too. Drawing OpenStreetMap for a photo's ground,
//! as the dataset did, is still to come (`mds/PhotoOsm.md`).

use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use image::RgbImage;

use crate::geometry::Rect;
use crate::ground_truth::{BACKGROUND, NO_ROTATION};
use crate::map::{AreaSymbol, Color, Symbol};
use crate::net::photo::data::{PhotoClasses, CLASSES_FILE};
use crate::net::photo::resnet::{IMAGENET_MEAN, IMAGENET_STD, REDUCTIONS};
use crate::net::photo::training::PhotoTrainingConfig;
use crate::net::photo::unet::PhotoUNet;
use crate::net::predict::{load_weights, BEST_WEIGHTS};
use crate::symbol_kinds::Entry;
use crate::vectorize::{to_objects, Placement, Simplify, SymbolGrid};
use crate::xml_reader::Fragment;
use crate::xml_writer::{color_element, symbol_element, MapFile};

/// The tile a photo is read in when nothing says otherwise: the size of
/// the frames a dataset is usually made of.
pub const DEFAULT_TILE: usize = 512;

/// The network a photo run folder holds, the configuration it was built
/// to, and what its classes are.
///
/// `weights` names the record to load, and is `<run>/best.bpk` where it is
/// `None`; a checkpoint's `model.bpk` may be named instead.
pub fn load(
    run: &Path,
    weights: Option<&Path>,
    device: &Device,
) -> Result<(PhotoUNet, PhotoTrainingConfig, PhotoClasses), String> {
    let configuration = run.join("training.json");
    let text = std::fs::read_to_string(&configuration).map_err(|e| {
        format!(
            "cannot read {}: {e}\nA photo run folder is what `mauro net photo train` wrote: its \
             training.json says how big the network it trained was.",
            configuration.display(),
        )
    })?;
    let config = PhotoTrainingConfig::from_json(&text).map_err(|e| {
        format!(
            "cannot read {}: {e}\nIs it a run of the photo network? A run of `mauro net train` \
             is read with `mauro net image-to-map`.",
            configuration.display(),
        )
    })?;
    if config.classes < 2 {
        return Err(format!(
            "{} says the network tells {} classes apart: it was written by a run which never \
             started",
            configuration.display(),
            config.classes,
        ));
    }
    let classes_file = run.join(CLASSES_FILE);
    let classes = if classes_file.is_file() {
        PhotoClasses::read(&classes_file)?
    } else {
        PhotoClasses::numbered(config.classes)
    }
    .at_least(config.classes);
    if classes.len() != config.classes {
        return Err(format!(
            "{} names {} classes and {} was written for {}",
            classes_file.display(),
            classes.len(),
            configuration.display(),
            config.classes,
        ));
    }

    let default = run.join(BEST_WEIGHTS);
    let model = load_weights(config.network().init(device), weights.unwrap_or(&default))?;
    Ok((model, config, classes))
}

/// The class of every pixel of a photo, as a network said it: `0` the
/// background, `1…` the classes of `classes.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassGrid {
    /// How many pixels across.
    pub width: usize,
    /// How many pixels down.
    pub height: usize,
    /// The class of each pixel, row by row.
    pub class: Vec<u8>,
}

impl ClassGrid {
    /// How many pixels of each of `count` classes there are.
    pub fn counts(&self, count: usize) -> Vec<usize> {
        let mut counts = vec![0; count];
        for &class in &self.class {
            if let Some(slot) = counts.get_mut(usize::from(class)) {
                *slot += 1;
            }
        }
        counts
    }

    /// The grid as [`crate::vectorize`] takes it: class `c` of the photo is
    /// place `c - 1` in the symbol list [`simplified_symbols`] makes, and
    /// the background is [`BACKGROUND`], which no object is written for.
    pub fn symbol_grid(&self) -> SymbolGrid {
        SymbolGrid {
            width: self.width,
            height: self.height,
            class: self
                .class
                .iter()
                .map(|&class| {
                    if class == 0 {
                        BACKGROUND
                    } else {
                        u16::from(class) - 1
                    }
                })
                .collect(),
            rotation: vec![NO_ROTATION; self.width * self.height],
        }
    }

    /// The grid as a picture, each class in its colour.
    pub fn picture(&self, classes: &PhotoClasses) -> RgbImage {
        RgbImage::from_fn(self.width as u32, self.height as u32, |x, y| {
            let class = self.class[y as usize * self.width + x as usize];
            image::Rgb(
                classes
                    .colors
                    .get(usize::from(class))
                    .copied()
                    .unwrap_or([0, 0, 0]),
            )
        })
    }
}

/// What the network says about a whole photo, tile by tile.
///
/// `tile` is the side of a tile in pixels, rounded up to what the encoder
/// can halve (`2^REDUCTIONS`) and no larger than the photo needs; `overlap`
/// is how much of each tile is shared with the one before it. Each pixel
/// takes the answer of the tile which saw it furthest from that tile's
/// edge, where the network had the most of its surroundings to go on. Past
/// the photo's edge a tile is filled with ImageNet's mean colour, which is
/// nought once normalized.
pub fn predict_photo(
    model: &PhotoUNet,
    photo: &RgbImage,
    tile: usize,
    overlap: usize,
    device: &Device,
) -> ClassGrid {
    let step = 1 << REDUCTIONS;
    let (width, height) = (photo.width() as usize, photo.height() as usize);
    let tile = round_up(tile.max(step).min(round_up(width.max(height), step)), step);
    let stride = tile.saturating_sub(overlap).max(1);
    let classes = model.classes();

    let mut grid = ClassGrid {
        width,
        height,
        class: vec![0; width * height],
    };
    // How far from its tile's edge each pixel's answer was found, plus one,
    // so that nought means no answer yet.
    let mut margin = vec![0u32; width * height];
    for top in starts(height.max(tile), tile, stride) {
        for left in starts(width.max(tile), tile, stride) {
            let input = tile_tensor(photo, left, top, tile, device);
            let values = model
                .forward(input)
                .into_data()
                .try_into_vec::<f32>()
                .expect("the head is a tensor of floats");
            let pixels = tile * tile;
            for row in 0..tile.min(height.saturating_sub(top)) {
                for column in 0..tile.min(width.saturating_sub(left)) {
                    let reach =
                        (column.min(tile - 1 - column)).min(row.min(tile - 1 - row)) as u32 + 1;
                    let at = (top + row) * width + left + column;
                    if reach <= margin[at] {
                        continue;
                    }
                    margin[at] = reach;
                    let of = |class: usize| values[class * pixels + row * tile + column];
                    let winner = (0..classes)
                        .max_by(|&a, &b| of(a).total_cmp(&of(b)))
                        .expect("at least one class");
                    grid.class[at] = winner as u8;
                }
            }
        }
    }
    grid
}

/// Where the tiles of a side `length` long start: every `stride`, and the
/// last slid back to end at the edge.
fn starts(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    let last = length.saturating_sub(tile);
    let mut starts: Vec<usize> = (0..=last).step_by(stride).collect();
    if starts.last() != Some(&last) {
        starts.push(last);
    }
    starts
}

/// `value` rounded up to a multiple of `step`.
fn round_up(value: usize, step: usize) -> usize {
    value.div_ceil(step) * step
}

/// One tile of the photo as the network takes it: `[1, 3, tile, tile]`,
/// normalized as [`crate::net::photo::data::normalize`] normalizes a
/// training frame, and nought (the mean colour) past the photo's edge.
fn tile_tensor(
    photo: &RgbImage,
    left: usize,
    top: usize,
    tile: usize,
    device: &Device,
) -> Tensor<4> {
    let (width, height) = (photo.width() as usize, photo.height() as usize);
    let pixels = tile * tile;
    let mut planes = vec![0.0f32; 3 * pixels];
    for row in 0..tile.min(height.saturating_sub(top)) {
        for column in 0..tile.min(width.saturating_sub(left)) {
            let pixel = photo.get_pixel((left + column) as u32, (top + row) as u32);
            for c in 0..3 {
                planes[c * pixels + row * tile + column] =
                    (f32::from(pixel[c]) / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    Tensor::from_data(TensorData::new(planes, [1, 3, tile, tile]), device)
}

/// The symbol set of a simplified map: a colour and a plain area symbol for
/// every class but the background, numbered from 1 in the classes' order.
///
/// The colours are in the classes' order too, which is the drawing order;
/// regions never overlap, so it decides nothing.
pub fn simplified_symbols(classes: &PhotoClasses) -> (Vec<Fragment>, Vec<Fragment>, Vec<Entry>) {
    let mut colors = Vec::new();
    let mut symbols = Vec::new();
    let mut entries = Vec::new();
    for (class, (name, rgb)) in classes
        .names
        .iter()
        .zip(&classes.colors)
        .enumerate()
        .skip(1)
    {
        let priority = class - 1;
        let color = Color {
            name: name.clone(),
            rgb: (
                f32::from(rgb[0]) / 255.0,
                f32::from(rgb[1]) / 255.0,
                f32::from(rgb[2]) / 255.0,
            ),
            ..Color::default()
        };
        colors.push(Fragment {
            id: -1,
            text: color_element(priority, &color),
        });
        let id = class as i32;
        let symbol = Symbol::Area(AreaSymbol {
            name: name.clone(),
            code: class.to_string(),
            color: priority as i32,
            ..AreaSymbol::new()
        });
        symbols.push(Fragment {
            id,
            text: symbol_element(id, &symbol),
        });
        entries.push(Entry {
            index: priority,
            id,
            code: class.to_string(),
            name: name.clone(),
            turns: false,
            symmetry: 1,
        });
    }
    (colors, symbols, entries)
}

/// What [`write_simplified_map`] wrote.
#[derive(Clone, Copy, Debug)]
pub struct SimplifiedMap {
    /// How many area objects.
    pub objects: usize,
    /// How many coordinates they hold between them.
    pub coords: usize,
}

/// Writes `grid` as a simplified map at `into`: its regions as area
/// objects of the classes' own symbols (see [`simplified_symbols`]), laid
/// over the ground `placement` says the grid covers.
pub fn write_simplified_map(
    grid: &ClassGrid,
    classes: &PhotoClasses,
    into: &Path,
    placement: &Placement,
    simplify: &Simplify,
    notes: &str,
) -> Result<SimplifiedMap, String> {
    let (colors, symbols, entries) = simplified_symbols(classes);
    if entries.is_empty() {
        return Err("the run has no class but the background: there is nothing to draw".into());
    }
    let objects = to_objects(&grid.symbol_grid(), &entries, placement, simplify)?;
    MapFile {
        scale_denominator: placement.scale_denominator,
        notes,
        colors: &colors,
        symbols: &symbols,
        objects: &objects,
        rotatable: false,
        georeferencing: None,
    }
    .write(into)?;
    Ok(SimplifiedMap {
        objects: objects.len(),
        coords: objects.iter().map(|object| object.coords.len()).sum(),
    })
}

/// The ground a photo `width` by `height` pixels covers at `metres_per_pixel`,
/// centred on the map's origin.
pub fn ground_of(width: u32, height: u32, metres_per_pixel: f64) -> Rect {
    let (w, h) = (
        f64::from(width) * metres_per_pixel,
        f64::from(height) * metres_per_pixel,
    );
    Rect::new(-w / 2.0, -h / 2.0, w, h)
}

/// The pixel size a world file gives, in its CRS's units, where it is a
/// plain north-up grid with square pixels: the first line, and the second
/// and third nought.
///
/// A world file says nothing of its CRS, so whether those are metres is the
/// caller's to judge; `mauro ortho` writes them in the map's own CRS, or in
/// EPSG:3857, both in metres, or in degrees (EPSG:4326).
pub fn world_file_pixel(text: &str) -> Option<f64> {
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|word| word.parse::<f64>())
        .collect::<Result<_, _>>()
        .ok()?;
    let [a, d, b, e, _, _] = values[..] else {
        return None;
    };
    let square = ((a.abs() - e.abs()) / a.abs()).abs() < 1e-3;
    (a > 0.0 && e < 0.0 && d == 0.0 && b == 0.0 && square).then_some(a)
}

/// The world file beside `photo`, where there is one: `name.jgw` for a
/// `name.jpg` (the first and last letters of its suffix and a `w`), or
/// `name.jpgw`, or `name.wld`.
pub fn world_file_of(photo: &Path) -> Option<std::path::PathBuf> {
    let suffix = photo.extension()?.to_str()?.to_ascii_lowercase();
    let mut chars = suffix.chars();
    let short = match (chars.next(), chars.last()) {
        (Some(first), Some(last)) => Some(format!("{first}{last}w")),
        _ => None,
    };
    short
        .into_iter()
        .chain([format!("{suffix}w"), "wld".to_string()])
        .map(|suffix| photo.with_extension(suffix))
        .find(|path| path.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::photo::resnet::Backbone;
    use crate::net::photo::unet::PhotoUNetConfig;

    fn classes() -> PhotoClasses {
        PhotoClasses {
            names: vec!["background".into(), "water".into(), "buildings".into()],
            colors: vec![[255, 255, 255], [30, 144, 255], [128, 128, 128]],
        }
    }

    /// Every pixel is answered, whatever the photo's size against the
    /// tile's, and with a class the network has.
    #[test]
    fn every_pixel_gets_a_class() {
        let device = Device::flex();
        let net = PhotoUNetConfig::new(3)
            .with_backbone(Backbone::ResNet18)
            .init(&device);
        for (w, h, tile) in [(40, 20, 32), (70, 33, 32), (10, 10, 512)] {
            let photo = RgbImage::from_pixel(w, h, image::Rgb([90, 120, 60]));
            let grid = predict_photo(&net, &photo, tile, 8, &device);
            assert_eq!((grid.width, grid.height), (w as usize, h as usize));
            assert_eq!(grid.class.len(), (w * h) as usize);
            assert!(grid.class.iter().all(|&c| c < 3));
        }
    }

    #[test]
    fn tiles_cover_the_side_and_end_at_its_edge() {
        assert_eq!(starts(100, 32, 24), vec![0, 24, 48, 68]);
        assert_eq!(starts(32, 32, 24), vec![0]);
    }

    /// The background is no symbol; each class is the one before it in the
    /// list, drawn in its own colour.
    #[test]
    fn the_classes_are_the_symbols() {
        let (colors, symbols, entries) = simplified_symbols(&classes());
        assert_eq!((colors.len(), symbols.len(), entries.len()), (2, 2, 2));
        assert!(
            colors[0].text.contains("name=\"water\""),
            "{}",
            colors[0].text
        );
        assert!(
            symbols[1].text.contains("name=\"buildings\""),
            "{}",
            symbols[1].text
        );
        assert_eq!((entries[1].index, entries[1].id), (1, 2));
        let grid = ClassGrid {
            width: 3,
            height: 1,
            class: vec![0, 1, 2],
        };
        assert_eq!(grid.symbol_grid().class, vec![BACKGROUND, 0, 1]);
        assert_eq!(grid.counts(3), vec![1, 1, 1]);
        assert_eq!(grid.picture(&classes()).get_pixel(2, 0).0, [128, 128, 128]);
    }

    /// A grid written out reads back as a map with an object per region,
    /// none for the background.
    #[test]
    fn a_grid_becomes_a_map_of_its_regions() {
        let folder = std::env::temp_dir().join(format!("maur-o-photo-map-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let into = folder.join("simple.omap");
        let mut class = vec![0u8; 20 * 10];
        for y in 2..8 {
            for x in 2..8 {
                class[y * 20 + x] = 1;
            }
            for x in 12..18 {
                class[y * 20 + x] = 2;
            }
        }
        let grid = ClassGrid {
            width: 20,
            height: 10,
            class,
        };
        let placement = Placement {
            ground: ground_of(20, 10, 0.5),
            scale_denominator: 5000,
        };
        let written = write_simplified_map(
            &grid,
            &classes(),
            &into,
            &placement,
            &Simplify::default(),
            "",
        )
        .unwrap();
        assert_eq!(written.objects, 2);
        let (map, _) = crate::xml_reader::read_xml_map(&into).unwrap();
        assert_eq!(map.symbols.len(), 2);
        assert_eq!(map.objects.len(), 2);
        std::fs::remove_dir_all(&folder).ok();
    }

    #[test]
    fn a_world_file_gives_its_pixel_only_when_it_is_a_plain_grid() {
        assert_eq!(
            world_file_pixel("0.5\n0\n0\n-0.5\n680000.25\n4930000.75\n"),
            Some(0.5)
        );
        assert_eq!(world_file_pixel("0.5\n0.1\n0\n-0.5\n0\n0\n"), None);
        assert_eq!(world_file_pixel("0.5\n0\n0\n-0.7\n0\n0\n"), None);
        assert_eq!(world_file_pixel("0.5\n0\n0\n"), None);
    }
}
