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
//! `.tfw` for a TIFF, or `.wld`) and the `.prj` beside it (`photo.prj`, the
//! coordinate system as WKT), as `mauro ortho` writes them; from the world
//! file alone, where it is a plain north-up grid in metres; or else it is
//! taken to be what the run was trained at. A photo at another density than the run's is resampled to
//! the run's before it is read; the map is laid out at the photo's own. A
//! run from before training recorded its density reads every photo as it
//! is, and then wants the photo's density from one of the first two.
//!
//! The map is written in local coordinates at `--scale`, centred on the
//! photo's middle: it is not placed on the earth. `--classes-image` also
//! writes what the network said, pixel by pixel, as a PNG in the classes'
//! colours, at the photo's own size.
//!
//! # OpenStreetMap
//!
//! A run trained with OpenStreetMap (`mauro net photo train` on frames with
//! `osm-classi.png`) reads it beside the photo where it is given, by one of:
//!
//! - `--osm <file.osm>`: OpenStreetMap data of the photo's ground;
//! - `--osm-download`: the same, asked of the Overpass API
//!   (`--overpass-url`) for the photo's box and 50 m round it, kept in
//!   `--osm-save` where that is given; an answer with no data at all (as
//!   busy public mirrors give now and then) is a failed download;
//! - `--osm-grid <png>`: OpenStreetMap already drawn in the run's classes,
//!   one byte a pixel at the photo's size (a frame's `osm-classi.png`).
//!
//! The first two draw it in the run's classes as the dataset did
//! (`maur_o::osm_classes`), which wants the photo placed on the earth: a
//! world file and a `.prj` beside it, and the run's `classes.json` with its
//! symbol set and each class's OpenStreetMap rules (a dataset's own, copied
//! in by training). `--no-photo` reads OpenStreetMap alone, the photo giving
//! only the grid; `--osm-image` writes OpenStreetMap as it was read, in the
//! classes' colours at the photo's size. Without any of them the run reads
//! the photo alone, as it was trained to as well.
//!
//! Exit codes: 0 success, 1 usage error, 2 the map could not be made, or
//! the OpenStreetMap data read, 3 OpenStreetMap could not be downloaded.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use maur_o::differences::open_image;
use maur_o::net::photo::data::Inputs;
use maur_o::net::photo::predict::{
    draw_osm, ground_of, load, predict_photo_with, world_file_of, world_file_pixel,
    write_simplified_map, ClassGrid,
};
use maur_o::net::photo::resnet::REDUCTIONS;
use maur_o::net::predict::resample;
use maur_o::osm::{read_osm_str, OsmData};
use maur_o::osm_classes::OsmClasses;
use maur_o::osm_download::MAX_AREA_KM2;
use maur_o::vectorize::{Placement, Simplify};
use maur_o::world_file::{prj_of, RasterPlace};

/// How far round the photo OpenStreetMap is downloaded, in metres: a
/// feature only just off it still has its whole outline.
const OSM_MARGIN_M: f64 = 50.0;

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

    /// OpenStreetMap data (.osm XML) of the photo's ground, for a run that
    /// reads OpenStreetMap beside the photo. Wants a world file and a .prj
    /// beside the photo.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["osm_download", "osm_grid"])]
    osm: Option<PathBuf>,

    /// Download the OpenStreetMap data of the photo's ground from the
    /// Overpass API, for a run that reads OpenStreetMap beside the photo.
    /// Wants a world file and a .prj beside the photo.
    #[arg(long, conflicts_with = "osm_grid")]
    osm_download: bool,

    /// Where to keep the OpenStreetMap data --osm-download got.
    #[arg(long, requires = "osm_download", value_name = "FILE")]
    osm_save: Option<PathBuf>,

    /// The Overpass API server --osm-download asks.
    #[arg(long, requires = "osm_download", value_name = "URL")]
    overpass_url: String,

    /// OpenStreetMap already drawn in the run's classes: a PNG of one byte
    /// a pixel, the photo's size (a dataset frame's osm-classi.png).
    #[arg(long, value_name = "IMAGE")]
    osm_grid: Option<PathBuf>,

    /// Read OpenStreetMap alone, not the photo, which gives only the grid.
    /// Wants --osm, --osm-download or --osm-grid.
    #[arg(long)]
    no_photo: bool,

    /// Also write OpenStreetMap as the network read it, as a PNG in the
    /// classes' colours at the photo's size.
    #[arg(long, value_name = "IMAGE")]
    osm_image: Option<PathBuf>,
}

/// Where the OpenStreetMap the network reads comes from.
enum OsmSource<'a> {
    File(&'a PathBuf),
    Download,
    Grid(&'a PathBuf),
}

impl Args {
    fn osm_source(&self) -> Option<OsmSource<'_>> {
        match (&self.osm, self.osm_download, &self.osm_grid) {
            (Some(file), _, _) => Some(OsmSource::File(file)),
            (None, true, _) => Some(OsmSource::Download),
            (None, false, Some(grid)) => Some(OsmSource::Grid(grid)),
            (None, false, None) => None,
        }
    }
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

    let source = args.osm_source();
    if source.is_none() && (args.no_photo || args.osm_image.is_some()) {
        return Err(usage(format!(
            "{} wants OpenStreetMap to read: give --osm, --osm-download or --osm-grid.",
            if args.no_photo {
                "--no-photo"
            } else {
                "--osm-image"
            }
        )));
    }

    let device = device(args.gpu);
    let (model, config, classes) =
        load(&args.run, args.weights.as_deref(), &device).map_err(failed)?;
    if source.is_some() && !model.reads_osm() {
        return Err(usage(format!(
            "{} was trained without OpenStreetMap, so it cannot read it: leave out --osm, \
             --osm-download and --osm-grid.",
            args.run.display()
        )));
    }
    let draws = matches!(source, Some(OsmSource::File(_) | OsmSource::Download));
    let osm_classes = if draws {
        let symbol_set = classes
            .symbol_set
            .as_deref()
            .filter(|_| classes.draws_osm());
        let symbol_set = symbol_set.ok_or_else(|| {
            usage(format!(
                "{}'s classes.json does not say how OpenStreetMap is drawn in its classes (its \
                 symbol_set and each class's osm): copy in the classes.json of the dataset it \
                 was trained on, or give --osm-grid.",
                args.run.display()
            ))
        })?;
        Some(
            OsmClasses::new(symbol_set, &classes.osm)
                .map_err(|e| usage(format!("{}'s classes.json: {e}", args.run.display())))?,
        )
    } else {
        None
    };

    let photo = open_image(&args.photo).map_err(failed)?;
    let (width, height) = (photo.width(), photo.height());

    // Where the photo is on the earth: its world file and its .prj.
    let world = world_file_of(&args.photo);
    let prj = prj_of(&args.photo);
    let place = match (&world, prj.is_file()) {
        (Some(world), true) => match RasterPlace::read(world, &prj) {
            Ok(place) => Some(place),
            Err(e) if draws => return Err(usage(e)),
            Err(e) => {
                eprintln!("Warning: {e}; the photo is not placed on the earth");
                None
            }
        },
        _ => None,
    };
    if draws && place.is_none() {
        return Err(usage(format!(
            "OpenStreetMap is drawn where the photo is on the earth, and {} has {}: a world \
             file ({}) and a .prj ({}) beside it say where. Or give --osm-grid.",
            args.photo.display(),
            match (&world, prj.is_file()) {
                (None, false) => "neither a world file nor a .prj",
                (None, true) => "no world file",
                _ => "no .prj",
            },
            world_file_of_name(&args.photo),
            prj.display(),
        )));
    }

    // How much ground a pixel of the photo is, and of the network's.
    let from_place = place.map(|place| {
        (
            place.pixel_m(width, height),
            format!(
                "{} and {} ({})",
                world.as_ref().expect("a world file").display(),
                prj.display(),
                place.crs.describe()
            ),
        )
    });
    let from_world = from_place.or_else(|| {
        world.as_ref().and_then(|path| {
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
        })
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

    // OpenStreetMap, on the grid the photo is read on.
    let osm_grid = match source {
        None => None,
        Some(OsmSource::Grid(path)) => {
            let picture = image::open(path)
                .map_err(|e| failed(format!("cannot read {}: {e}", path.display())))?
                .to_luma8();
            if picture.dimensions() != (width, height) {
                return Err(usage(format!(
                    "{} is {}x{} pixels and the photo {width}x{height}: OpenStreetMap's grid is \
                     the photo's",
                    path.display(),
                    picture.width(),
                    picture.height()
                )));
            }
            println!("  OpenStreetMap from {}", path.display());
            Some(
                ClassGrid::from_luma(&picture)
                    .resized(read.width() as usize, read.height() as usize),
            )
        }
        Some(OsmSource::File(_) | OsmSource::Download) => {
            let place = place.expect("the photo placed on the earth");
            let data = osm_data(&args, &source, &place, width, height)?;
            let grid = draw_osm(
                osm_classes
                    .as_ref()
                    .expect("the classes' OpenStreetMap rules"),
                &[&data],
                &place,
                (width, height),
                (read.width(), read.height()),
                pixel,
            );
            Some(grid)
        }
    };
    if let Some(osm) = &osm_grid {
        let total = osm.class.len().max(1);
        let drawn = osm.class.iter().filter(|&&c| c != 0).count();
        println!(
            "  OpenStreetMap has a class at {:.1}% of the pixels",
            100.0 * drawn as f64 / total as f64
        );
        if let Some(path) = &args.osm_image {
            let picture = image::imageops::resize(
                &osm.picture(&classes),
                width,
                height,
                image::imageops::FilterType::Nearest,
            );
            picture
                .save(path)
                .map_err(|e| failed(format!("cannot write {}: {e}", path.display())))?;
            println!("{}: OpenStreetMap, as the network read it", path.display());
        }
    }
    let inputs = match (&osm_grid, args.no_photo) {
        (None, _) => Inputs::Photo,
        (Some(_), false) => Inputs::Both,
        (Some(_), true) => Inputs::Osm,
    };
    println!("  reading {}", inputs.name());
    let grid = predict_photo_with(
        &model,
        read,
        osm_grid.as_ref(),
        inputs,
        tile,
        overlap,
        &device,
    );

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

/// The OpenStreetMap data of the photo's ground: read from `--osm`, or
/// downloaded for the photo's box (exit code 3 where it cannot be).
fn osm_data(
    args: &Args,
    source: &Option<OsmSource>,
    place: &RasterPlace,
    width: u32,
    height: u32,
) -> Result<OsmData, (ExitCode, String)> {
    let text = match source {
        Some(OsmSource::File(path)) => std::fs::read_to_string(path)
            .map_err(|e| failed(format!("cannot read {}: {e}", path.display())))?,
        _ => {
            let area = place.bbox(width, height, OSM_MARGIN_M);
            if area.area_km2() > MAX_AREA_KM2 {
                return Err(usage(format!(
                    "the photo covers {:.1} km² with its margin, more than the {MAX_AREA_KM2} \
                     km² asked of Overpass at once: download its OpenStreetMap data in parts \
                     (mauro osm --download --save-osm) and give it with --osm.",
                    area.area_km2()
                )));
            }
            let text = crate::osm::download(&args.overpass_url, &area, false)?;
            if let Some(path) = &args.osm_save {
                std::fs::write(path, &text)
                    .map_err(|e| failed(format!("cannot write {}: {e}", path.display())))?;
                println!("{}: the OpenStreetMap data", path.display());
            }
            text
        }
    };
    let data = read_osm_str(&text).map_err(|e| failed(format!("OpenStreetMap: {e}")))?;
    if data.ways.is_empty() && data.relations.is_empty() {
        match source {
            // Some public Overpass mirrors, when busy, answer with a valid
            // document holding nothing: read as such it would be
            // OpenStreetMap saying nothing is mapped there.
            Some(OsmSource::Download) => {
                return Err((
                    ExitCode::from(3),
                    format!(
                        "Error: {} answered with no OpenStreetMap data at all for the photo's \
                         box, which a busy server does now and then: try again, or another \
                         --overpass-url. Where nothing is mapped there indeed, leave \
                         OpenStreetMap out and the photo is read alone.",
                        args.overpass_url
                    ),
                ));
            }
            _ => eprintln!(
                "Warning: the OpenStreetMap data has no ways nor relations: the network reads \
                 that nothing is mapped on the photo's ground"
            ),
        }
    }
    println!(
        "  OpenStreetMap: {} ways, {} relations",
        data.ways.len(),
        data.relations.len()
    );
    Ok(data)
}

/// The world file a photo would have, for a message: `photo.jgw` for
/// `photo.jpg`.
fn world_file_of_name(photo: &std::path::Path) -> String {
    let suffix = photo
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut chars = suffix.chars();
    let short = match (chars.next(), chars.last()) {
        (Some(first), Some(last)) => format!("{first}{last}w"),
        _ => "wld".to_string(),
    };
    photo.with_extension(short).display().to_string()
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the map could not be made, or the OpenStreetMap data read",
        3 => "OpenStreetMap could not be downloaded",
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
