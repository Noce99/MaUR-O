//! Draws courses onto clean maps of OrMaI's overprint dataset, as the
//! overprint network will be trained on them, to look at first.
//!
//! ```text
//! mauro net overprint show [OPTIONS] <dataset> [into]
//! ```
//!
//! The dataset is the folder `overprint-v1.zip` unpacks to (`labels.csv`,
//! `images/`, `courses.json`, `own/`; see
//! [`maur_o::net::overprint::data`]). Each sample is a clean map of
//! `--split`, picked at random, with a course drawn onto it in a random look
//! ([`maur_o::overprint`]): the map's own course where it has one, three
//! times in four, and a library course placed at random otherwise;
//! `--course own` or `--course library` asks for one of them only. `--key`
//! draws onto the maps named instead, whatever their answer.
//!
//! ```text
//! into/000_<key>.png        the map with its course
//! into/000_<key>_mask.png   what was drawn on: white where the course is
//! into/samples.json         for every sample: the map, the course, the look
//! ```
//!
//! The same `--seed` draws the same samples.
//!
//! Exit codes: 0 success, 1 usage error, 2 the dataset could not be read or
//! a sample could not be drawn or written.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use serde::Serialize;

use maur_o::net::overprint::data::{Answer, MapEntry, OverprintDataset, Split};
use maur_o::net::overprint::synthetic::{synthesize, CourseChoice, CourseSource};
use maur_o::overprint::Look;
use maur_o::progress::Progress;
use maur_o::random::Random;

/// Which split to draw from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SplitArg {
    /// The maps the network trains on: the only ones it will see courses
    /// drawn on.
    Train,
    /// The maps it is watched on.
    Val,
    /// The maps it is scored on.
    Test,
}

impl From<SplitArg> for Split {
    fn from(arg: SplitArg) -> Split {
        match arg {
            SplitArg::Train => Split::Train,
            SplitArg::Val => Split::Val,
            SplitArg::Test => Split::Test,
        }
    }
}

/// Where the course comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CourseArg {
    /// The map's own three times in four where it has one, the library's
    /// otherwise: what training does.
    Any,
    /// The map's own only (maps without one are not picked).
    Own,
    /// The library's only, put anywhere on the map.
    Library,
}

impl From<CourseArg> for CourseChoice {
    fn from(arg: CourseArg) -> CourseChoice {
        match arg {
            CourseArg::Any => CourseChoice::Any,
            CourseArg::Own => CourseChoice::Own,
            CourseArg::Library => CourseChoice::Library,
        }
    }
}

#[derive(Parser)]
#[command(
    about = "Draws courses onto clean maps of the overprint dataset, as the overprint network \
             will be trained on them, to look at first.\n\n\
             Each sample is a clean map of the split with a course drawn on it in a random look: \
             the map's own course where it has one (three times in four), a library course put \
             anywhere otherwise. Writes the map, the mask of what was drawn, and samples.json \
             saying which course in which look."
)]
pub struct Args {
    /// The dataset folder: labels.csv, images/, courses.json, own/.
    dataset: PathBuf,

    /// Where the samples are written. Made if it is not there.
    into: PathBuf,

    /// How many samples to draw.
    #[arg(short = 'n', long, value_name = "COUNT")]
    count: usize,

    /// Which split's clean maps to draw onto.
    #[arg(long, value_name = "SPLIT")]
    split: SplitArg,

    /// Where the course comes from.
    #[arg(long, value_name = "FROM")]
    course: CourseArg,

    /// Draws onto these maps (by key) instead, whatever their split and
    /// answer; each in turn, round again until there are --count samples.
    #[arg(long = "key", value_name = "KEY")]
    keys: Vec<String>,

    /// What the picks and the looks come out of.
    #[arg(short = 's', long, value_name = "SEED")]
    seed: u64,
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the dataset could not be read, or a sample drawn or written",
        _ => return None,
    })
}

/// One sample, as `samples.json` has it.
#[derive(Serialize)]
struct Sample<'a> {
    image: String,
    mask: String,
    key: &'a str,
    split: &'static str,
    answer: &'static str,
    px_per_mm: f64,
    course: CourseSource,
    drawn_pixels: usize,
    look: Look,
}

/// Runs `mauro net overprint show`.
pub fn main(args: Args) -> ExitCode {
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &Args) -> Result<(), String> {
    let dataset = OverprintDataset::open(&args.dataset).map_err(|e| e.to_string())?;
    let choice = CourseChoice::from(args.course);
    let maps: Vec<&MapEntry> = if args.keys.is_empty() {
        let split = Split::from(args.split);
        dataset
            .split(split)
            .filter(|m| m.answer == Answer::Clean)
            .filter(|m| choice != CourseChoice::Own || m.own_courses > 0)
            .collect()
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
        return Err("no map to draw onto".to_string());
    }
    std::fs::create_dir_all(&args.into).map_err(|e| format!("{}: {e}", args.into.display()))?;

    let mut random = Random::from_seed(args.seed);
    let mut samples = Vec::with_capacity(args.count);
    let mut progress = Progress::new("Samples", args.count);
    for i in 0..args.count {
        let map = if args.keys.is_empty() {
            maps[random.below(maps.len())]
        } else {
            maps[i % maps.len()]
        };
        let image = dataset.image(map).map_err(|e| e.to_string())?;
        let synthetic =
            synthesize(&dataset, map, &image, choice, &mut random).map_err(|e| e.to_string())?;
        let name = format!("{i:03}_{}", map.key);
        let image_file = format!("{name}.png");
        let mask_file = format!("{name}_mask.png");
        let save = |what: &str, result: image::ImageResult<()>| {
            result.map_err(|e| format!("{}: {e}", args.into.join(what).display()))
        };
        save(
            &image_file,
            synthetic.drawn.image.save(args.into.join(&image_file)),
        )?;
        save(
            &mask_file,
            synthetic.drawn.mask.save(args.into.join(&mask_file)),
        )?;
        samples.push(Sample {
            image: image_file,
            mask: mask_file,
            key: &map.key,
            split: map.split.as_str(),
            answer: map.answer.as_str(),
            px_per_mm: synthetic.px_per_mm,
            course: synthetic.source,
            drawn_pixels: synthetic
                .drawn
                .mask
                .pixels()
                .filter(|p| p.0[0] >= 128)
                .count(),
            look: synthetic.look,
        });
        progress.tick();
    }
    progress.finish();
    let json = serde_json::to_string_pretty(&samples).map_err(|e| e.to_string())?;
    let path = args.into.join("samples.json");
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    println!(
        "{} samples written to {}",
        samples.len(),
        args.into.display()
    );
    Ok(())
}
