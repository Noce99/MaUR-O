//! Reads an aerial photo into a simplified map, with a trained photo
//! network (see [`maur_o::net::photo`]).
//!
//! ```text
//! mauro net photo image-to-map [OPTIONS] <run-folder> <photo> [map-file]
//! ```
//!
//! The network of a `mauro net photo train` run says which of its classes
//! of ground — buildings, water, paved ground, … — each pixel of the photo
//! is; the regions those pixels form are vectorized as in `mauro net
//! image-to-map` and written as the area objects of an `.omap`. The map's
//! symbols are the run's classes themselves: one plain area symbol per
//! class, named and coloured as the run's `classes.json` has it. The
//! background, which is none of the classes, is left empty.
//!
//! ```text
//! mauro net photo image-to-map trainings/PhotoUNet_2026_12_07__18_12_23 ortho.jpg simple.omap
//! ```
//!
//! The photo is read in tiles of `--tile` pixels, overlapping by
//! `--overlap` (a quarter of a tile by default), each pixel taking the
//! answer of the tile which saw it furthest from its own edge.
//!
//! # How much ground a pixel is
//!
//! It is taken, first to last, from `--pixel-size` in metres; from a world
//! file beside the photo (`photo.jgw` for `photo.jpg`, `.pgw` for a PNG,
//! `.tfw` for a TIFF, or `.wld`), as `mauro ortho` writes one, where it is a
//! plain north-up grid in metres; or else it is taken to be what the run
//! was trained at. A photo at another density than the run's is resampled to
//! the run's before it is read; the map is laid out at the photo's own. A
//! run from before training recorded its density reads every photo as it
//! is, and then wants the photo's density from one of the first two.
//!
//! The map is written in local coordinates at `--scale`, centred on the
//! photo's middle: it is not placed on the earth. `--classes-image` also
//! writes what the network said, pixel by pixel, as a PNG in the classes'
//! colours, at the photo's own size.
//!
//! Exit codes: 0 success, 1 usage error, 2 the map could not be made.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use maur_o::differences::open_image;
use maur_o::net::photo::predict::{
    ground_of, load, predict_photo, world_file_of, world_file_pixel, write_simplified_map,
};
use maur_o::net::photo::resnet::REDUCTIONS;
use maur_o::net::predict::resample;
use maur_o::vectorize::{Placement, Simplify};

use crate::net_train::{device, BACKEND};

#[derive(Parser)]
#[command(
    name = "image-to-map",
    version,
    about = "Reads an aerial photo into a simplified map, with the network of a `mauro net \
             photo train` run.\n\n\
             The network says which class of ground each pixel is; the regions those pixels \
             form become the area objects of an .omap, one plain area symbol per class in the \
             class's own colour."
)]
pub struct Args {
    /// A photo run folder under trainings/: its training.json, classes.json
    /// and weights.
    run: PathBuf,

    /// The aerial photo to read.
    photo: PathBuf,

    /// The map to be written. Defaults to the photo's name with a .omap
    /// suffix, beside it.
    map_file: Option<PathBuf>,

    /// The weights to use. Defaults to best.bpk in the run folder; a
    /// checkpoint/007/model.bpk may be named instead.
    #[arg(short = 'w', long, value_name = "FILE")]
    weights: Option<PathBuf>,

    /// How many metres of ground a pixel of the photo is. Defaults to what
    /// a world file beside the photo says, else to what the run was trained
    /// at.
    #[arg(short = 'p', long, value_name = "METRES")]
    pixel_size: Option<f64>,

    /// The scale to write the map at.
    #[arg(short = 's', long, value_name = "DENOMINATOR")]
    scale: i32,

    /// How many pixels square a tile of the photo is. Rounded up to a
    /// multiple of 32, which is what the encoder halves it by.
    #[arg(short = 'c', long, value_name = "PIXELS")]
    tile: usize,

    /// How much of each tile is shared with the one before it, in pixels.
    /// Defaults to a quarter of the tile.
    #[arg(short = 'o', long, value_name = "PIXELS")]
    overlap: Option<usize>,

    /// How far a boundary may be moved to be rid of a node, in pixels of
    /// the photo as the network read it. Nought keeps every step of the
    /// pixel staircase.
    #[arg(short = 't', long, value_name = "PIXELS")]
    tolerance: f64,

    /// Also write the classes the network gave each pixel, as a PNG in the
    /// classes' colours at the photo's size.
    #[arg(long, value_name = "IMAGE")]
    classes_image: Option<PathBuf>,

    /// Which GPU to run on, by its index, as for mauro net train. The flex
    /// backend runs on the CPU and ignores it.
    #[arg(long, value_name = "INDEX")]
    gpu: usize,
}

/// A usage error.
fn usage(message: String) -> (ExitCode, String) {
    (ExitCode::from(1), format!("Error: {message}"))
}

/// The map could not be made.
fn failed(message: String) -> (ExitCode, String) {
    (ExitCode::from(2), format!("Error: {message}"))
}

fn run(args: Args) -> Result<(), (ExitCode, String)> {
    if args.scale <= 0 {
        return Err(usage(format!(
            "Invalid value for --scale: {} is not a map scale.",
            args.scale
        )));
    }
    if args.tile == 0 {
        return Err(usage(
            "Invalid value for --tile: it must be greater than zero.".to_string(),
        ));
    }
    if !(args.tolerance.is_finite() && args.tolerance >= 0.0) {
        return Err(usage(format!(
            "Invalid value for --tolerance: {} cannot be less than nothing.",
            args.tolerance
        )));
    }
    if let Some(size) = args.pixel_size {
        if !(size.is_finite() && size > 0.0) {
            return Err(usage(format!(
                "Invalid value for --pixel-size: {size} is not metres."
            )));
        }
    }
    let step = 1usize << REDUCTIONS;
    let tile = args.tile.div_ceil(step) * step;
    let overlap = args.overlap.unwrap_or(tile / 4);
    if overlap >= tile {
        return Err(usage(format!(
            "Invalid value for --overlap: {overlap} pixels of a {tile}-pixel tile would leave \
             the tiles standing still."
        )));
    }

    let device = device(args.gpu);
    let (model, config, classes) =
        load(&args.run, args.weights.as_deref(), &device).map_err(failed)?;
    let photo = open_image(&args.photo).map_err(failed)?;
    let (width, height) = (photo.width(), photo.height());

    // How much ground a pixel of the photo is, and of the network's.
    let world = world_file_of(&args.photo);
    let from_world = world.as_ref().and_then(|path| {
        let text = std::fs::read_to_string(path).ok()?;
        let size = world_file_pixel(&text);
        match size {
            // Degrees, not metres: a world file in geographic coordinates.
            Some(size) if size < 1e-3 => {
                eprintln!(
                    "Warning: {} gives a pixel of {size}, which is degrees rather than metres; \
                     it is not used",
                    path.display()
                );
                None
            }
            Some(size) => Some((size, path.display().to_string())),
            None => {
                eprintln!(
                    "Warning: {} is not a plain north-up grid of square pixels; it is not used",
                    path.display()
                );
                None
            }
        }
    });
    let trained = config.ground_resolution;
    let (pixel, said_by) = match (args.pixel_size, from_world, trained) {
        (Some(size), _, _) => (size, "--pixel-size".to_string()),
        (None, Some((size, from)), _) => (size, from),
        (None, None, Some(size)) => (size, "the run, as it was trained".to_string()),
        (None, None, None) => {
            return Err(usage(format!(
                "how much ground a pixel of {} is cannot be told: give --pixel-size, or a world \
                 file beside it. {} is a run from before training recorded its own.",
                args.photo.display(),
                args.run.display(),
            )))
        }
    };

    println!(
        "{BACKEND}: a {}x{} photo through a {} U-Net of {} classes",
        width,
        height,
        config.backbone.name(),
        classes.len(),
    );
    println!("  a pixel is {pixel:.3} m, from {said_by}");
    let resampled = trained.and_then(|network| resample(&photo, 1.0 / pixel, 1.0 / network));
    let read = match &resampled {
        Some(resampled) => {
            println!(
                "  resampled to {}x{} pixels of {:.3} m, which the run was trained at",
                resampled.width(),
                resampled.height(),
                trained.expect("a density to resample to"),
            );
            resampled
        }
        None => &photo,
    };
    let grid = predict_photo(&model, read, tile, overlap, &device);

    let total = grid.class.len().max(1);
    for (class, count) in grid.counts(classes.len()).iter().enumerate() {
        println!(
            "  {:>5.1}%  {}",
            100.0 * *count as f64 / total as f64,
            classes.names[class]
        );
    }

    if let Some(path) = &args.classes_image {
        let mut picture = grid.picture(&classes);
        if resampled.is_some() {
            picture = image::imageops::resize(
                &picture,
                width,
                height,
                image::imageops::FilterType::Nearest,
            );
        }
        picture
            .save(path)
            .map_err(|e| failed(format!("cannot write {}: {e}", path.display())))?;
        println!("{}: the classes, pixel by pixel", path.display());
    }

    let map_path = args
        .map_file
        .clone()
        .unwrap_or_else(|| args.photo.with_extension("omap"));
    let placement = Placement {
        ground: ground_of(width, height, pixel),
        scale_denominator: args.scale,
    };
    let simplify = Simplify {
        tolerance: args.tolerance,
        same_angle: f32::INFINITY,
    };
    let notes = format!(
        "Read off {} by the photo network of {}.",
        args.photo
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        args.run
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
    );
    let written = write_simplified_map(&grid, &classes, &map_path, &placement, &simplify, &notes)
        .map_err(failed)?;
    println!(
        "{}: {} areas, {} coordinates, at 1:{}",
        map_path.display(),
        written.objects,
        written.coords,
        args.scale,
    );
    Ok(())
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the map could not be made",
        _ => return None,
    })
}

/// Runs `mauro net photo image-to-map`.
pub fn main(args: Args) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::from(0),
        Err((code, message)) => {
            eprintln!("{message}");
            code
        }
    }
}
