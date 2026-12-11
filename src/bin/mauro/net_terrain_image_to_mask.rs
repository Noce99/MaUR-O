//! Reads pictures of maps with a trained terrain network: where is each
//! map's terrain? The answer is written as OrMaI's shapes, to be proposed on
//! `/label/mask` and corrected by hand (see
//! [`maur_o::net::terrain::predict`]).
//!
//! ```text
//! mauro net terrain image-to-mask [OPTIONS] <run> <into> <inputs>...
//! ```
//!
//! `run` is a folder `mauro net terrain train` made; its `best.bpk` is read
//! (`--weights` names others). Each input is a picture, or a folder: of a
//! dataset (`labels.csv` and `images/`, as OrMaI's `overprint-v1.zip` and
//! `mask-v1.zip` unpack to), whose maps of `--split` are read, every one
//! without `--split`; or else of pictures (`.png`, `.jpg`, `.jpeg`), every
//! one of them. A map is read at the run's long side, its answer cut at an
//! even chance and traced into outlines, which are simplified to within
//! `--tolerance` pixels of that size, those enclosing less than `--min-area`
//! of its pixels left out (specks dropped, small holes filled).
//!
//! ```text
//! into/manifest.json        what read the maps (run, weights, long side,
//!                           tolerance, min area), the run's evaluation, when,
//!                           how many maps, and those that could not be read
//! into/<key>.json           the map's proposal: its size, the run, and the mask
//!                           as OrMaI keeps one ({"base", "ops": [{"op", "pts"}]}),
//!                           in pixels of the picture read
//! into/overlays/<key>.png   the picture, red where there is no terrain: of one
//!                           map in --overlay-every (0: none)
//! into/proposals.json       every map read: its key, picture and share of terrain
//! ```
//!
//! The mask a proposal draws is not written: it is its shapes, filled, and
//! can always be drawn again from `<key>.json`.
//!
//! A run can be stopped and started again into the same folder: a map whose
//! `<key>.json` is there is not read again, since that file is written
//! whole or not at all (to a `.tmp` beside it, then renamed). This holds
//! only for the same reading: if `manifest.json` names another run,
//! weights, long side, tolerance or min area, the folder is refused. A
//! picture that cannot be read is listed in `manifest.json` and the others
//! are read on; it is tried again the next time.
//!
//! A map's key is its file's name without the extension. The backend is the
//! one `mauro` was built with, and `--gpu` picks the GPU.
//!
//! Exit codes: 0 success, 1 usage error (also `into` holding another
//! reading), 2 the run or a dataset could not be read, or what was found
//! could not be written, 3 every other map read but some pictures could not
//! be (listed in `manifest.json`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use image::imageops::{self, FilterType};
use image::{GrayImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use maur_o::net::overprint::data::Split;
use maur_o::net::terrain::augment::TERRAIN;
use maur_o::net::terrain::evaluate::load_run;
use maur_o::net::terrain::predict::{keys_of_split, model_name, propose, terrain_share, Proposal};
use maur_o::net::terrain::shapes::ShapeSettings;
use maur_o::progress::Progress;

use crate::net_overprint_show::SplitArg;
use crate::net_train::{device, BACKEND};

/// How long the long side of an overlay is at most.
const OVERLAY_SIDE: u32 = 1600;

/// The extensions a folder's pictures have.
const PICTURES: [&str; 3] = ["png", "jpg", "jpeg"];

#[derive(Parser)]
#[command(
    about = "Reads pictures of maps with a trained terrain network, and writes where each \
             map's terrain is as OrMaI's shapes, to be proposed on /label/mask.\n\n\
             An input is a picture, a dataset folder (labels.csv, images/: its maps of --split) \
             or a folder of pictures. Writes each map's proposal (<key>.json), the mask it \
             draws, the picture red where there is no terrain, and proposals.json."
)]
pub struct Args {
    /// The run folder mauro net terrain train made.
    run: PathBuf,

    /// Where the proposals are written. Made if it is not there.
    into: PathBuf,

    /// The pictures: files, dataset folders or folders of pictures.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// The weights to read with, inside the run folder or anywhere.
    #[arg(long, value_name = "FILE")]
    weights: PathBuf,

    /// Of a dataset folder, read only the maps of this split.
    #[arg(long, value_name = "SPLIT")]
    split: Option<SplitArg>,

    /// How far a simplified outline may stray from the network's answer, in
    /// pixels of the size the map is read at.
    #[arg(long, value_name = "PIXELS")]
    tolerance: f64,

    /// Outlines enclosing fewer pixels than this, at the size the map is read
    /// at, are left out: specks of terrain dropped, small holes filled.
    #[arg(long, value_name = "PIXELS")]
    min_area: f64,

    /// Which GPU to read on, by its index. The flex backend runs on the CPU
    /// and ignores it.
    #[arg(long, value_name = "INDEX")]
    gpu: usize,

    /// Write the overlay (the picture, red where there is no terrain) of one
    /// map in this many, into overlays/; 0 writes none, 1 every map's.
    #[arg(long, value_name = "N")]
    overlay_every: usize,
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error, or the folder holds another reading",
        2 => "the run or a dataset could not be read, or what was found written",
        3 => "some pictures could not be read (listed in manifest.json), the rest were",
        _ => return None,
    })
}

/// One line of `proposals.json`.
#[derive(Serialize)]
struct Listed {
    key: String,
    image: String,
    terrain: f64,
    ops: usize,
}

/// What of a `<key>.json` already there `proposals.json` lists.
#[derive(Deserialize)]
struct Written {
    image: String,
    terrain: f64,
    mask: WrittenMask,
}

/// A written proposal's mask, as far as its shapes are counted.
#[derive(Deserialize)]
struct WrittenMask {
    ops: Vec<serde::de::IgnoredAny>,
}

/// What reads the maps: a folder holding proposals of another reading is
/// not added to.
#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
struct Reading {
    run: String,
    weights: String,
    model: String,
    long_side: u32,
    tolerance: f64,
    min_area: f64,
}

/// `manifest.json`.
#[derive(Serialize, Deserialize)]
struct Manifest {
    reading: Reading,
    /// How the shapes relate to the pictures.
    units: String,
    /// The run's `evaluation.json`, if it has one.
    evaluation: Option<serde_json::Value>,
    mauro_version: String,
    started: String,
    finished: Option<String>,
    maps: usize,
    failed: Vec<String>,
}

const UNITS: &str = "Each <key>.json's shapes are in pixels of the picture read (its width and \
                     height); scale them by the original image's size over those to put them on it.";

/// Runs `mauro net terrain image-to-mask`.
pub fn main(args: Args) -> ExitCode {
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, e)) => {
            eprintln!("error: {e}");
            ExitCode::from(code)
        }
    }
}

/// Whether `path` is a picture by its extension.
fn is_picture(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| PICTURES.contains(&e.to_ascii_lowercase().as_str()))
}

/// Every picture the inputs name, with its key.
fn pictures(inputs: &[PathBuf], split: Option<Split>) -> Result<Vec<(String, PathBuf)>, String> {
    let stem = |p: &Path| {
        p.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut found = Vec::new();
    for input in inputs {
        if input.is_file() {
            found.push((stem(input), input.clone()));
            continue;
        }
        if !input.is_dir() {
            return Err(format!("{}: no such file or folder", input.display()));
        }
        let images = input.join("images");
        if input.join("labels.csv").is_file() && images.is_dir() {
            let keys = match split {
                Some(split) => keys_of_split(input, split)?,
                None => {
                    let mut keys = Vec::new();
                    for split in Split::ALL {
                        keys.extend(keys_of_split(input, split)?);
                    }
                    keys
                }
            };
            for key in keys {
                let path = images.join(format!("{key}.png"));
                found.push((key, path));
            }
            continue;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(input)
            .map_err(|e| format!("{}: {e}", input.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && is_picture(p))
            .collect();
        files.sort();
        found.extend(files.into_iter().map(|p| (stem(&p), p)));
    }
    Ok(found)
}

/// The picture, red where `mask` has no terrain, at most [`OVERLAY_SIDE`] on
/// its long side.
fn overlay(image: &RgbImage, mask: &GrayImage) -> RgbImage {
    let mut out = image.clone();
    for (p, m) in out.pixels_mut().zip(mask.pixels()) {
        if m.0[0] != TERRAIN {
            let [r, g, b] = p.0;
            *p = Rgb([
                (r as u16 / 2 + 110) as u8,
                (g as u16 * 2 / 5) as u8,
                (b as u16 * 2 / 5) as u8,
            ]);
        }
    }
    let (w, h) = out.dimensions();
    let long = w.max(h);
    if long > OVERLAY_SIDE {
        let f = OVERLAY_SIDE as f64 / long as f64;
        out = imageops::resize(
            &out,
            ((w as f64 * f).round() as u32).max(1),
            ((h as f64 * f).round() as u32).max(1),
            FilterType::Triangle,
        );
    }
    out
}

fn run(args: &Args) -> Result<(), (u8, String)> {
    let usage = |e: String| (1u8, e);
    let failed = |e: String| (2u8, e);
    if args.tolerance.is_nan() || args.tolerance < 0.0 {
        return Err(usage(
            "invalid value for --tolerance: it cannot be negative".to_string(),
        ));
    }
    if args.min_area.is_nan() || args.min_area < 0.0 {
        return Err(usage(
            "invalid value for --min-area: it cannot be negative".to_string(),
        ));
    }
    let weights = if args.weights.is_absolute() || args.weights.is_file() {
        args.weights.clone()
    } else {
        args.run.join(&args.weights)
    };
    let found = pictures(&args.inputs, args.split.map(Split::from)).map_err(failed)?;
    if found.is_empty() {
        return Err(failed("no picture to read".to_string()));
    }
    let device = device(args.gpu);
    let (model, config) = load_run(&args.run, &weights, &device).map_err(failed)?;
    let model_name = model_name(&args.run, &weights);
    let reading = Reading {
        run: args.run.display().to_string(),
        weights: weights.display().to_string(),
        model: model_name.clone(),
        long_side: config.long_side,
        tolerance: args.tolerance,
        min_area: args.min_area,
    };
    std::fs::create_dir_all(&args.into)
        .map_err(|e| failed(format!("{}: {e}", args.into.display())))?;
    let manifest_path = args.into.join("manifest.json");
    // A folder this same reading wrote to before is gone on with; one
    // without a manifest is started anew, every map read again.
    let resuming = match std::fs::read_to_string(&manifest_path) {
        Ok(text) => {
            let before: Manifest = serde_json::from_str(&text)
                .map_err(|e| failed(format!("{}: {e}", manifest_path.display())))?;
            if !same_reading(&before.reading, &reading) {
                return Err(usage(format!(
                    "{} holds proposals of another reading ({}, long side {}, tolerance {}, \
                     min area {}): pick another folder",
                    args.into.display(),
                    before.reading.model,
                    before.reading.long_side,
                    before.reading.tolerance,
                    before.reading.min_area
                )));
            }
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Proposals with no manifest are of a reading nobody knows: once
            // the manifest is written they would pass as this one's.
            if let Some((key, _)) = found
                .iter()
                .find(|(key, _)| args.into.join(format!("{key}.json")).is_file())
            {
                return Err(usage(format!(
                    "{} holds proposals ({key}.json) but no manifest.json: pick another folder",
                    args.into.display()
                )));
            }
            false
        }
        Err(e) => return Err(failed(format!("{}: {e}", manifest_path.display()))),
    };
    let mut manifest = Manifest {
        reading,
        units: UNITS.to_string(),
        evaluation: std::fs::read_to_string(args.run.join("evaluation.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok()),
        mauro_version: env!("CARGO_PKG_VERSION").to_string(),
        started: now(),
        finished: None,
        maps: found.len(),
        failed: Vec::new(),
    };
    write_atomically(&manifest_path, &to_json(&manifest)).map_err(failed)?;
    let overlays = args.into.join("overlays");
    if args.overlay_every > 0 {
        std::fs::create_dir_all(&overlays)
            .map_err(|e| failed(format!("{}: {e}", overlays.display())))?;
    }

    let done = |key: &str| resuming && args.into.join(format!("{key}.json")).is_file();
    let to_read: Vec<usize> = (0..found.len()).filter(|&i| !done(&found[i].0)).collect();
    println!(
        "{BACKEND}: {} pictures read with {model_name}, at a long side of {}{}",
        to_read.len(),
        config.long_side,
        if resuming {
            format!(" ({} read before)", found.len() - to_read.len())
        } else {
            String::new()
        }
    );

    let settings = ShapeSettings {
        tolerance: args.tolerance,
        min_area: args.min_area,
    };
    let mut progress = Progress::new("Maps", to_read.len());
    for &i in &to_read {
        let (key, path) = &found[i];
        let image = match image::open(path) {
            Ok(image) => image.to_rgb8(),
            Err(e) => {
                manifest.failed.push(format!("{}: {e}", path.display()));
                progress.tick();
                continue;
            }
        };
        let (shapes, mask) = propose(&model, &config, &image, &settings, &device);
        // The overlay first: the proposal is what says the map was read.
        if args.overlay_every > 0 && i % args.overlay_every == 0 {
            let file = overlays.join(format!("{key}.png"));
            overlay(&image, &mask)
                .save(&file)
                .map_err(|e| failed(format!("{}: {e}", file.display())))?;
        }
        let proposal = Proposal {
            key: key.clone(),
            image: path.display().to_string(),
            width: image.width(),
            height: image.height(),
            model: model_name.clone(),
            terrain: terrain_share(&mask),
            mask: shapes,
        };
        let json = serde_json::to_string(&proposal).map_err(|e| failed(e.to_string()))?;
        write_atomically(&args.into.join(format!("{key}.json")), &json).map_err(failed)?;
        progress.tick();
    }
    progress.finish();

    // Every map the inputs name and has a proposal, read now or before.
    let mut listed = Vec::with_capacity(found.len());
    for (key, _) in &found {
        let file = args.into.join(format!("{key}.json"));
        let text = match std::fs::read_to_string(&file) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(failed(format!("{}: {e}", file.display()))),
        };
        let written: Written =
            serde_json::from_str(&text).map_err(|e| failed(format!("{}: {e}", file.display())))?;
        listed.push(Listed {
            key: key.clone(),
            image: written.image,
            terrain: written.terrain,
            ops: written.mask.ops.len(),
        });
    }
    write_atomically(&args.into.join("proposals.json"), &to_json(&listed)).map_err(failed)?;
    manifest.finished = Some(now());
    write_atomically(&manifest_path, &to_json(&manifest)).map_err(failed)?;
    println!("{} proposals in {}", listed.len(), args.into.display());
    if !manifest.failed.is_empty() {
        eprintln!("{} pictures could not be read:", manifest.failed.len());
        for f in &manifest.failed {
            eprintln!("  {f}");
        }
        return Err((
            3,
            format!("{} pictures could not be read", manifest.failed.len()),
        ));
    }
    Ok(())
}

/// Whether two readings are the same, the numbers to within their printing.
fn same_reading(a: &Reading, b: &Reading) -> bool {
    a.model == b.model
        && a.long_side == b.long_side
        && (a.tolerance - b.tolerance).abs() < 1e-9
        && (a.min_area - b.min_area).abs() < 1e-9
}

/// Now, as an RFC 3339 time in UTC.
fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// `value` as pretty JSON.
fn to_json(value: &impl Serialize) -> String {
    serde_json::to_string_pretty(value).expect("plain data serializes")
}

/// Writes `text` to `path` whole or not at all: to a `.tmp` beside it, then
/// renamed over it.
fn write_atomically(path: &Path, text: &str) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading() -> Reading {
        Reading {
            run: "trainings/a".to_string(),
            weights: "trainings/a/best.bpk".to_string(),
            model: "a/best.bpk".to_string(),
            long_side: 1024,
            tolerance: 1.0,
            min_area: 64.0,
        }
    }

    #[test]
    fn a_reading_is_the_same_wherever_its_run_is_found_from() {
        let a = reading();
        let mut b = reading();
        b.run = "/abs/trainings/a".to_string();
        b.weights = "/abs/trainings/a/best.bpk".to_string();
        assert!(same_reading(&a, &b));
        b.min_area = 65.0;
        assert!(!same_reading(&a, &b));
        let mut c = reading();
        c.model = "a/last.bpk".to_string();
        assert!(!same_reading(&a, &c));
    }

    #[test]
    fn a_file_written_atomically_is_whole_and_leaves_nothing_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("k.json");
        write_atomically(&path, "{}").unwrap();
        write_atomically(&path, "{\"a\": 1}").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\": 1}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_proposal_written_is_read_back_for_the_list() {
        let proposal = serde_json::json!({
            "key": "k", "image": "images/k.jpg", "width": 10, "height": 8,
            "model": "a/best.bpk", "terrain": 0.5,
            "mask": {"base": "none", "ops": [{"op": "add", "pts": [[0.0, 0.0]]}, {"op": "cut", "pts": []}]}
        });
        let written: Written = serde_json::from_value(proposal).unwrap();
        assert_eq!(written.image, "images/k.jpg");
        assert_eq!(written.mask.ops.len(), 2);
    }

    #[test]
    fn a_manifest_reads_back_as_written() {
        let manifest = Manifest {
            reading: reading(),
            units: UNITS.to_string(),
            evaluation: None,
            mauro_version: "0".to_string(),
            started: now(),
            finished: None,
            maps: 3,
            failed: vec!["x.jpg: bad".to_string()],
        };
        let back: Manifest = serde_json::from_str(&to_json(&manifest)).unwrap();
        assert_eq!(back.reading, manifest.reading);
        assert_eq!(back.failed, manifest.failed);
    }
}
