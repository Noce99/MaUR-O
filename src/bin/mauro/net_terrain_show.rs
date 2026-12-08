//! Draws samples of OrMaI's terrain mask dataset as the terrain network will
//! be trained on them, each changed by a random recipe, to look at first.
//!
//! ```text
//! mauro net terrain show [OPTIONS] <dataset> [into]
//! ```
//!
//! The dataset is the folder `mask-v1.zip` unpacks to (`labels.csv`,
//! `images/`, `masks/`, `shapes/`; see [`maur_o::net::terrain::data`]). Each
//! sample is a map of `--split`, picked at random, changed by a random
//! [`Recipe`] ([`maur_o::net::terrain::augment`]): a new sheet, boxes over
//! the terrain, a course, a description table, turns, a tilt, a crop, a print
//! — the mask changed with it. Pieces of other maps come from the same split
//! (training takes them from the training split only). `--plain` only
//! resizes, as a validation or test map is read; `--key` draws the maps
//! named instead, taking pieces from them.
//!
//! ```text
//! into/000_<key>.png          the sample
//! into/000_<key>_mask.png     its mask: white where there is terrain
//! into/000_<key>_overlay.png  the sample, red where there is none
//! into/samples.json           for every sample: the map, the recipe, the donors
//! ```
//!
//! The same `--seed` draws the same samples.
//!
//! Exit codes: 0 success, 1 usage error, 2 the dataset could not be read or
//! a sample could not be made or written.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use image::{Rgb, RgbImage};
use serde::Serialize;

use maur_o::net::overprint::data::Split;
use maur_o::net::terrain::augment::{augment, Recipe, Sample, TERRAIN};
use maur_o::net::terrain::data::{TerrainDataset, TerrainMap};
use maur_o::progress::Progress;
use maur_o::random::Random;

use crate::net_overprint_show::SplitArg;

/// The paper resolution assumed for a map whose own is unknown, in pixels
/// per mm.
const UNKNOWN_PX_PER_MM: (f64, f64) = (4.0, 6.0);

#[derive(Parser)]
#[command(
    about = "Draws samples of the terrain mask dataset as the terrain network will be trained \
             on them, to look at first.\n\n\
             Each sample is a map of the split changed by a random recipe: a new sheet, boxes \
             over the terrain, a course, a description table, turns, a tilt, a crop, a print; \
             the mask changed with it. Writes the sample, its mask, the two over each other, \
             and samples.json saying what was done."
)]
pub struct Args {
    /// The dataset folder: labels.csv, images/, masks/.
    dataset: PathBuf,

    /// Where the samples are written. Made if it is not there.
    into: PathBuf,

    /// How many samples to draw.
    #[arg(short = 'n', long, value_name = "COUNT")]
    count: usize,

    /// Which split's maps to draw, and take pieces from.
    #[arg(long, value_name = "SPLIT")]
    split: SplitArg,

    /// Draws these maps (by key) instead, whatever their split, taking pieces
    /// from them; each in turn, round again until there are --count samples.
    #[arg(long = "key", value_name = "KEY")]
    keys: Vec<String>,

    /// The long side the network reads, in pixels: a sample's is 0.8 to 1.25
    /// times it (exactly it with --plain).
    #[arg(long, value_name = "PIXELS")]
    long_side: u32,

    /// Only resizes, as a validation or test map is read.
    #[arg(long)]
    plain: bool,

    /// What the picks and the recipes come out of.
    #[arg(short = 's', long, value_name = "SEED")]
    seed: u64,
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the dataset could not be read, or a sample made or written",
        _ => return None,
    })
}

/// One sample, as `samples.json` has it.
#[derive(Serialize)]
struct Written<'a> {
    image: String,
    mask: String,
    overlay: String,
    key: &'a str,
    split: &'static str,
    answer: Option<&'static str>,
    width: u32,
    height: u32,
    px_per_mm: f64,
    terrain: f64,
    donors: Vec<String>,
    recipe: Recipe,
}

/// Runs `mauro net terrain show`.
pub fn main(args: Args) -> ExitCode {
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

/// A map read and brought down to `work` pixels on its long side at most.
fn load(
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

/// The sample, red where it has no terrain.
fn overlay(sample: &Sample) -> RgbImage {
    let mut out = sample.image.clone();
    for (p, m) in out.pixels_mut().zip(sample.mask.pixels()) {
        if m.0[0] != TERRAIN {
            let [r, g, b] = p.0;
            *p = Rgb([
                (r as u16 / 2 + 110) as u8,
                (g as u16 * 2 / 5) as u8,
                (b as u16 * 2 / 5) as u8,
            ]);
        }
    }
    out
}

fn run(args: &Args) -> Result<(), String> {
    let dataset = TerrainDataset::open(&args.dataset).map_err(|e| e.to_string())?;
    let maps: Vec<&TerrainMap> = if args.keys.is_empty() {
        dataset.split(Split::from(args.split)).collect()
    } else {
        args.keys
            .iter()
            .map(|k| {
                dataset
                    .map(k)
                    .ok_or_else(|| format!("no map has the key {k}"))
            })
            .collect::<Result<_, _>>()?
    };
    if maps.is_empty() {
        return Err(format!(
            "no map in the {} split",
            Split::from(args.split).as_str()
        ));
    }
    if args.long_side < 16 {
        return Err("--long-side is too small".to_string());
    }
    std::fs::create_dir_all(&args.into).map_err(|e| format!("{}: {e}", args.into.display()))?;

    // Everything is changed at twice the size it ends at, then brought down.
    let work = args.long_side.saturating_mul(2);
    let mut random = Random::from_seed(args.seed);
    let mut cache: HashMap<String, Sample> = HashMap::new();
    let mut written = Vec::with_capacity(args.count);
    let mut progress = Progress::new("Samples", args.count);
    for i in 0..args.count {
        let map = if args.keys.is_empty() {
            maps[random.below(maps.len())]
        } else {
            maps[i % maps.len()]
        };
        let sample = load(&dataset, map, work, &mut random)?;
        let recipe = if args.plain {
            Recipe::plain(args.long_side)
        } else {
            Recipe::random(args.long_side, &mut random)
        };
        let mut failure = None;
        let mut donor = |random: &mut Random| {
            let d = maps[random.below(maps.len())];
            if !cache.contains_key(&d.key) {
                match load(&dataset, d, work, random) {
                    Ok(s) => {
                        cache.insert(d.key.clone(), s);
                    }
                    Err(e) => {
                        failure = Some(e);
                        return None;
                    }
                }
            }
            Some((d.key.clone(), cache[&d.key].clone()))
        };
        let made = augment(&sample, &recipe, &mut donor, &mut random);
        if let Some(e) = failure {
            return Err(e);
        }
        let name = format!("{i:03}_{}", map.key);
        let files = [
            format!("{name}.png"),
            format!("{name}_mask.png"),
            format!("{name}_overlay.png"),
        ];
        let save = |file: &str, result: image::ImageResult<()>| {
            result.map_err(|e| format!("{}: {e}", args.into.join(file).display()))
        };
        save(&files[0], made.sample.image.save(args.into.join(&files[0])))?;
        save(&files[1], made.sample.mask.save(args.into.join(&files[1])))?;
        save(
            &files[2],
            overlay(&made.sample).save(args.into.join(&files[2])),
        )?;
        let [image, mask, overlay] = files;
        written.push(Written {
            image,
            mask,
            overlay,
            key: &map.key,
            split: map.split.as_str(),
            answer: map.answer.map(|a| a.as_str()),
            width: made.sample.image.width(),
            height: made.sample.image.height(),
            px_per_mm: made.sample.px_per_mm,
            terrain: made.sample.terrain_share(),
            donors: made.donors,
            recipe: made.recipe,
        });
        progress.tick();
    }
    progress.finish();
    let json = serde_json::to_string_pretty(&written).map_err(|e| e.to_string())?;
    let path = args.into.join("samples.json");
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    println!(
        "{} samples written to {}",
        written.len(),
        args.into.display()
    );
    Ok(())
}
