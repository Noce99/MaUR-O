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
//! into/<key>.json          the map's proposal: its size, the run, and the mask
//!                          as OrMaI keeps one ({"base", "ops": [{"op", "pts"}]}),
//!                          in pixels of the picture read
//! into/<key>_mask.png      the mask those shapes draw: white where there is terrain
//! into/<key>_overlay.png   the picture, red where there is none
//! into/proposals.json      every map read: its key, picture and share of terrain
//! ```
//!
//! A map's key is its file's name without the extension. The backend is the
//! one `mauro` was built with, and `--gpu` picks the GPU.
//!
//! Exit codes: 0 success, 1 usage error, 2 the run, a picture or a dataset
//! could not be read, or what was found could not be written.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use image::imageops::{self, FilterType};
use image::{GrayImage, Rgb, RgbImage};
use serde::Serialize;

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
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the run, a picture or a dataset could not be read, or what was found written",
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
    std::fs::create_dir_all(&args.into)
        .map_err(|e| failed(format!("{}: {e}", args.into.display())))?;
    println!(
        "{BACKEND}: {} pictures read with {model_name}, at a long side of {}",
        found.len(),
        config.long_side
    );

    let settings = ShapeSettings {
        tolerance: args.tolerance,
        min_area: args.min_area,
    };
    let mut listed = Vec::with_capacity(found.len());
    let mut progress = Progress::new("Maps", found.len());
    for (key, path) in &found {
        let image = image::open(path)
            .map_err(|e| failed(format!("{}: {e}", path.display())))?
            .to_rgb8();
        let (shapes, mask) = propose(&model, &config, &image, &settings, &device);
        let proposal = Proposal {
            key: key.clone(),
            image: path.display().to_string(),
            width: image.width(),
            height: image.height(),
            model: model_name.clone(),
            terrain: terrain_share(&mask),
            mask: shapes,
        };
        let write = |file: String, result: Result<(), String>| {
            result.map_err(|e| failed(format!("{}: {e}", args.into.join(file).display())))
        };
        let json = serde_json::to_string(&proposal).map_err(|e| failed(e.to_string()))?;
        let name = format!("{key}.json");
        write(
            name.clone(),
            std::fs::write(args.into.join(&name), json).map_err(|e| e.to_string()),
        )?;
        let name = format!("{key}_mask.png");
        write(
            name.clone(),
            mask.save(args.into.join(&name)).map_err(|e| e.to_string()),
        )?;
        let name = format!("{key}_overlay.png");
        write(
            name.clone(),
            overlay(&image, &mask)
                .save(args.into.join(&name))
                .map_err(|e| e.to_string()),
        )?;
        listed.push(Listed {
            key: key.clone(),
            image: proposal.image,
            terrain: proposal.terrain,
            ops: proposal.mask.ops.len(),
        });
        progress.tick();
    }
    progress.finish();
    let json = serde_json::to_string_pretty(&listed).map_err(|e| failed(e.to_string()))?;
    let path = args.into.join("proposals.json");
    std::fs::write(&path, json).map_err(|e| failed(format!("{}: {e}", path.display())))?;
    println!(
        "{} proposals written to {}",
        listed.len(),
        args.into.display()
    );
    Ok(())
}
