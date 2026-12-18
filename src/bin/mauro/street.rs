//! Downloads the street-level photos of a map's ground, or of an area, from
//! Mapillary, each with when it was taken, where, and which way the camera
//! looked: a dataset for the networks (`mds/Mapillary.md`).
//!
//! ```text
//! mauro street [--margin M] [options] <map-file>
//! mauro street (--bbox min_lon,min_lat,max_lon,max_lat | --around lat,lon [--size 1km]) [options]
//!
//! options: [--out DIR] [--image-size 256|1024|2048|original] [--list]
//!          [--since DATE] [--until DATE] [--pano include|exclude|only]
//!          [--min-spacing M] [--min-quality SCORE] [--max N]
//!          [--views N] [--fov DEGREES] [--pitch DEGREES] [--keep-original]
//! ```
//!
//! The area is the box round a georeferenced Mapper map's objects (`.omap`
//! or `.xmap`), `--margin` meters (50 by default) wider on every side, or
//! one given in degrees: `--bbox`, or `--around` a point (latitude first, as
//! a map app copies one) with a square `--size` (1 km by default) on a side.
//!
//! Mapillary's API wants an access token, a client token from
//! <https://www.mapillary.com/dashboard/developers> (`MLY|…`; neither the
//! client secret nor the authorization URL). It is never an option, which a
//! command line would show to anyone: it is read from
//! `$MAPILLARY_ACCESS_TOKEN`, else from `config/secrets.toml`
//! (`[mapillary] access_token = "MLY|…"`, git-ignored; `$MAURO_SECRETS`
//! names another file), which the terminal interface's screen writes.
//!
//! Every photo in the area is found, then kept or not by `--since` and
//! `--until` (`YYYY`, `YYYY-MM` or `YYYY-MM-DD`, both whole: `--until 2023`
//! keeps 2023), `--pano` and `--min-quality` (Mapillary's quality score, 0
//! to 1). `--min-spacing` (5 m by default, 0 for all) keeps, along each
//! sequence, a photo only so far from the last one kept: a sequence shoots
//! every metre or two. `--max` keeps that many, spread over the area.
//!
//! The photos go into `--out` (`<map>_street/` beside the map, or `street/`
//! for an area), a folder each, named by the photo's Mapillary id, as
//! CluMaIn's frames are laid out:
//!
//! ```text
//! <id>/foto.jpg        a photo, rectified: level and free of its lens's
//!                      distortion, at its own heading
//! <id>/foto-090.jpg    a panorama, rectified: --views level views (4 by
//!                      default) --fov degrees wide (90), at headings from
//!                      north (foto-000.jpg, foto-090.jpg, ...), --pitch
//!                      degrees above the horizon (0)
//! <id>/original.jpg    the picture as downloaded, with --keep-original
//! <id>/metadata.json   when, where (lat, lon) and which way (heading, degrees
//!                      clockwise from true north), Mapillary's worked-out
//!                      position and heading where it has them (and which it
//!                      took), each picture's view (photos[]: heading, pitch,
//!                      fov), how it was rectified (rectified), the camera,
//!                      the author, and all Mapillary said
//! index.geojson        a point per photo, to look at them all in QGIS
//! ATTRIBUTION.txt      the licence and the authors
//! ```
//!
//! Pictures are downloaded at `--image-size` (2048 pixels on the long side
//! by default; `original` for the photo as uploaded) and rectified by the
//! camera Mapillary worked out for them (`maur_o::rectify`): its rotation
//! levels them, whichever way the camera leant, and its lens is undone. A
//! photo whose camera Mapillary does not say enough about is kept as
//! downloaded, and its record says why (`rectified.done` false); one with
//! no worked-out rotation is turned by its heading alone
//! (`rectified.levelled` false).
//!
//! A folder with its `metadata.json` is finished, and a second run skips
//! it (one written before rectification is rectified from its picture,
//! without downloading it again): an interrupted download is finished by running it again, and a
//! larger area adds folders beside those there. `--list` writes
//! `index.geojson` alone, to see what there is before downloading it.
//!
//! The photos are CC BY-SA 4.0: credit their authors (`ATTRIBUTION.txt`)
//! and share what is made of them alike.
//!
//! Exit codes: 0 success, 1 usage error, 2 the map could not be read, 3 the
//! map is not georeferenced (or has no objects), 4 a photo or a record could
//! not be written, 5 no photos in the area (after the filters), 6 Mapillary
//! could not be reached or answered with something else (photos not
//! downloaded are downloaded by running it again), 7 no access token, or
//! Mapillary refused it.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;

use clap::{Parser, ValueEnum};

use maur_o::mapillary::{
    attribution, feature_collection, index_feature, parse_date, spread, thin, Filter, Image,
    ImageSize, Panoramas, METADATA_FILE, SEARCH_LIMIT,
};
use maur_o::mapillary_download::{self, write_atomically, Client, Error, Event, Rectify};
use maur_o::orthophoto::{footprint, geographic_anchor, WGS84};
use maur_o::osm::BBox;
use maur_o::osm_download::{parse_center, parse_size};
use maur_o::progress::Progress;
use maur_o::stats::coordinate_bounds;
use maur_o::xml_reader::read_xml_map_str;

use crate::secrets::{self, Source};

/// The picture to download, as the option says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SizeArg {
    #[value(name = "256")]
    Px256,
    #[value(name = "1024")]
    Px1024,
    #[value(name = "2048")]
    Px2048,
    Original,
}

impl From<SizeArg> for ImageSize {
    fn from(size: SizeArg) -> Self {
        match size {
            SizeArg::Px256 => ImageSize::Px256,
            SizeArg::Px1024 => ImageSize::Px1024,
            SizeArg::Px2048 => ImageSize::Px2048,
            SizeArg::Original => ImageSize::Original,
        }
    }
}

/// Whether panoramas are kept, as the option says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PanoArg {
    Include,
    Exclude,
    Only,
}

impl From<PanoArg> for Panoramas {
    fn from(pano: PanoArg) -> Self {
        match pano {
            PanoArg::Include => Panoramas::Include,
            PanoArg::Exclude => Panoramas::Exclude,
            PanoArg::Only => Panoramas::Only,
        }
    }
}

#[derive(Parser)]
#[command(
    about = "Downloads the street-level photos of a map's ground, or an area, from Mapillary",
    long_about = "Downloads the street-level photos of a map's ground, or of an area, from \
             Mapillary: a folder each, with the picture and when, where and which way it was \
             taken. The access token comes from $MAPILLARY_ACCESS_TOKEN or config/secrets.toml, \
             never from the command line."
)]
pub struct Args {
    /// The georeferenced Mapper map (.omap or .xmap) whose ground to download
    /// the photos of.
    #[arg(
        required_unless_present_any = ["bbox", "around"],
        conflicts_with_all = ["bbox", "around"]
    )]
    map_file: Option<PathBuf>,

    /// The area: a square around this point, latitude first, as a map app
    /// copies one.
    #[arg(
        long,
        value_name = "LAT,LON",
        conflicts_with = "bbox",
        allow_hyphen_values = true
    )]
    around: Option<String>,

    /// The side of the --around square: 2km, 500m or meters.
    #[arg(long)]
    size: String,

    /// The area: a box in degrees.
    #[arg(
        long,
        value_name = "MIN_LON,MIN_LAT,MAX_LON,MAX_LAT",
        allow_hyphen_values = true
    )]
    bbox: Option<String>,

    /// How far beyond the map's objects to look, in meters on the ground.
    #[arg(long, value_name = "METERS")]
    margin: f64,

    /// The folder to download into. Defaults to `<map>_street/` beside the
    /// map, or `street/` for an area.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,

    /// The picture to download: so many pixels on its long side, or the
    /// photo as it was uploaded.
    #[arg(long, value_enum, alias = "image_size")]
    image_size: SizeArg,

    /// Only list the photos (index.geojson), downloading none.
    #[arg(long)]
    list: bool,

    /// Only photos taken from then on: YYYY, YYYY-MM or YYYY-MM-DD.
    #[arg(long, value_name = "DATE")]
    since: Option<String>,

    /// Only photos taken until then, all of it: YYYY, YYYY-MM or YYYY-MM-DD.
    #[arg(long, value_name = "DATE")]
    until: Option<String>,

    /// Whether 360° panoramas are kept.
    #[arg(long, value_enum)]
    pano: PanoArg,

    /// Along each sequence, keep a photo only this far from the last one
    /// kept, in meters (0 keeps them all).
    #[arg(long, value_name = "METERS", alias = "min_spacing")]
    min_spacing: f64,

    /// Only photos whose Mapillary quality score is at least this (0 to 1).
    #[arg(long, value_name = "SCORE", alias = "min_quality")]
    min_quality: Option<f64>,

    /// At most this many photos, spread over the area.
    #[arg(long, value_name = "N")]
    max: Option<usize>,

    /// How many level views a panorama is made into, at headings evenly
    /// round from north (4: north, east, south, west).
    #[arg(long, value_name = "N")]
    views: usize,

    /// How wide a panorama's views are, in degrees.
    #[arg(long, value_name = "DEGREES")]
    fov: f64,

    /// How far above the horizon a panorama's views look, in degrees
    /// (negative, below it).
    #[arg(long, value_name = "DEGREES", allow_negative_numbers = true)]
    pitch: f64,

    /// Keeps the picture as downloaded too, as original.jpg.
    #[arg(long, alias = "keep_original")]
    keep_original: bool,
}

/// A failure: the exit code and what to say.
type Failure = (ExitCode, String);

fn fail(code: u8, message: impl std::fmt::Display) -> Failure {
    (ExitCode::from(code), format!("Error: {message}"))
}

/// The area to look in and the folder to write to by default.
fn area(args: &Args) -> Result<(BBox, PathBuf), Failure> {
    let usage = |e: String| fail(1, e);
    if let Some(text) = &args.bbox {
        return Ok((BBox::parse(text).map_err(usage)?, PathBuf::from("street")));
    }
    if let Some(text) = &args.around {
        let center = parse_center(text).map_err(usage)?;
        let side = parse_size(&args.size).map_err(usage)?;
        return Ok((BBox::square(center, side), PathBuf::from("street")));
    }
    let map_file = args
        .map_file
        .as_ref()
        .expect("clap requires a map or an area");
    let ext = map_file.extension().unwrap_or_default().to_string_lossy();
    if !ext.eq_ignore_ascii_case("omap") && !ext.eq_ignore_ascii_case("xmap") {
        return Err(fail(
            2,
            format!(
                "{} is not a Mapper .omap/.xmap file (open an OCAD map in Mapper and save it as one first)",
                map_file.display()
            ),
        ));
    }
    let xml = std::fs::read_to_string(map_file)
        .map_err(|e| fail(2, format!("cannot read {}: {e}", map_file.display())))?;
    let (map, _) = read_xml_map_str(&xml)
        .map_err(|e| fail(2, format!("cannot read {}: {e}", map_file.display())))?;
    let anchor = geographic_anchor(&xml)
        .filter(|_| map.georeferencing.is_some())
        .ok_or_else(|| {
            fail(
                3,
                "the map is not georeferenced: it has no place on the earth (latitude and longitude)",
            )
        })?;
    if coordinate_bounds(&map).is_none() {
        return Err(fail(3, "the map has no objects to look for photos around"));
    }
    let b = footprint(&map, &anchor, WGS84, args.margin).map_err(|e| fail(3, e))?;
    let stem = map_file.file_stem().unwrap_or_default().to_string_lossy();
    Ok((
        BBox {
            min_lon: b.min_x,
            min_lat: b.min_y,
            max_lon: b.max_x,
            max_lat: b.max_y,
        },
        map_file.with_file_name(format!("{stem}_street")),
    ))
}

/// The filter the options ask for, in `area`.
fn filter(args: &Args, area: BBox) -> Result<Filter, Failure> {
    let date = |text: &Option<String>, end: bool| {
        text.as_deref()
            .map(|t| parse_date(t, end))
            .transpose()
            .map_err(|e| fail(1, e))
    };
    let since = date(&args.since, false)?;
    let until = date(&args.until, true)?;
    if let (Some(since), Some(until)) = (since, until) {
        if since >= until {
            return Err(fail(1, "--since must come before --until"));
        }
    }
    Ok(Filter {
        since,
        until,
        panoramas: args.pano.into(),
        min_quality: args.min_quality,
        area: Some(area),
    })
}

fn check_numbers(args: &Args) -> Result<(), Failure> {
    if !(args.margin.is_finite() && args.margin >= 0.0) {
        return Err(fail(
            1,
            "--margin must be zero or a positive number of meters",
        ));
    }
    if !(args.min_spacing.is_finite() && args.min_spacing >= 0.0) {
        return Err(fail(
            1,
            "--min-spacing must be zero or a positive number of meters",
        ));
    }
    if args.min_quality.is_some_and(|q| !(0.0..=1.0).contains(&q)) {
        return Err(fail(1, "--min-quality must be between 0 and 1"));
    }
    if args.max == Some(0) {
        return Err(fail(1, "--max must be at least 1"));
    }
    if !(1..=36).contains(&args.views) {
        return Err(fail(1, "--views must be from 1 to 36"));
    }
    if !(args.fov.is_finite() && (10.0..=160.0).contains(&args.fov)) {
        return Err(fail(1, "--fov must be from 10 to 160 degrees"));
    }
    if !(args.pitch.is_finite() && (-80.0..=80.0).contains(&args.pitch)) {
        return Err(fail(1, "--pitch must be from -80 to 80 degrees"));
    }
    Ok(())
}

fn run(args: Args) -> Result<(), Failure> {
    check_numbers(&args)?;
    let (area, default_out) = area(&args)?;
    let filter = filter(&args, area)?;
    let out = args.out.clone().unwrap_or(default_out);
    let size: ImageSize = args.image_size.into();

    let (token, source) = secrets::mapillary_token().ok_or_else(|| {
        fail(
            7,
            format!(
                "no Mapillary access token: set ${} or save one in {} \
                 ([mapillary] access_token = \"MLY|...\"; the terminal interface's street screen does it). \
                 It is the client token of https://www.mapillary.com/dashboard/developers",
                secrets::MAPILLARY_ENV,
                secrets::file()
                    .map_or("config/secrets.toml".into(), |p| p.display().to_string())
            ),
        )
    })?;
    let client = Client::new(token);
    let stopped = |e: Error| failure(e, &source);

    // Every photo of the area.
    eprintln!("Looking for Mapillary photos in {:.2} km²", area.area_km2());
    let bars = Bars::default();
    let found = client.search(&area, size, &bars).map_err(stopped)?;
    bars.finish();

    let total = found.len();
    let kept: Vec<Image> = found.into_iter().filter(|i| filter.keeps(i)).collect();
    let filtered = kept.len();
    let kept = thin(kept, args.min_spacing);
    let thinned = kept.len();
    let kept = match args.max {
        Some(max) => spread(kept, max),
        None => kept,
    };
    eprintln!(
        "{total} photos found, {filtered} wanted, {thinned} at least {} m apart{}",
        args.min_spacing,
        if kept.len() < thinned {
            format!(", {} of them spread over the area", kept.len())
        } else {
            String::new()
        }
    );
    if kept.is_empty() {
        return Err(fail(
            5,
            if total == 0 {
                "Mapillary has no photos in the area".to_string()
            } else {
                format!("none of the {total} photos in the area is wanted (see the filters)")
            },
        ));
    }

    std::fs::create_dir_all(&out)
        .map_err(|e| fail(4, format!("cannot make {}: {e}", out.display())))?;
    let write = |name: &str, text: String| {
        write_atomically(&out.join(name), text.as_bytes()).map_err(|e| fail(4, e))
    };
    if args.list {
        let features = kept.iter().map(|i| index_feature(i, None)).collect();
        write("index.geojson", feature_collection(features))?;
        println!(
            "{} photos listed in {}",
            kept.len(),
            out.join("index.geojson").display()
        );
        return Ok(());
    }

    let rectify = Rectify {
        views: args.views,
        fov: args.fov,
        pitch: args.pitch,
        keep_original: args.keep_original,
    };
    let report = client
        .download(&kept, &out, rectify, &bars)
        .map_err(stopped)?;
    bars.finish();
    // The index and the credits are of every photo downloaded, by this run
    // or by an earlier one.
    let done: Vec<&Image> = kept
        .iter()
        .filter(|i| out.join(&i.id).join(METADATA_FILE).is_file())
        .collect();
    let features = done
        .iter()
        .map(|i| index_feature(i, Some(i.id.as_str())))
        .collect();
    write("index.geojson", feature_collection(features))?;
    let credited: Vec<Image> = done.iter().map(|&i| i.clone()).collect();
    write("ATTRIBUTION.txt", attribution(&credited))?;

    let mut also = String::new();
    if report.upgraded > 0 {
        also.push_str(&format!(
            ", {} of an earlier run rectified now",
            report.upgraded
        ));
    }
    if report.no_picture > 0 {
        also.push_str(&format!(
            ", {} with no picture to download",
            report.no_picture
        ));
    }
    println!(
        "{} photos in {} ({} downloaded now, {} there already{also})",
        done.len(),
        out.display(),
        report.downloaded,
        report.already,
    );
    if let Some((id, why)) = report.not_rectified.first() {
        println!(
            "{} kept as downloaded, not rectified ({id}: {why})",
            report.not_rectified.len()
        );
    }
    println!("They are CC BY-SA 4.0: credit their authors (ATTRIBUTION.txt).");
    match report.failed.first() {
        Some((id, why)) => Err(fail(
            6,
            format!(
                "{} photos could not be downloaded (run it again to finish), {id} the first: {why}",
                report.failed.len()
            ),
        )),
        None => Ok(()),
    }
}

/// The exit code and the words for what stopped the search or the
/// download; a refused token says where it came from.
fn failure(error: Error, source: &Source) -> Failure {
    match error {
        Error::Write(why) => fail(4, why),
        Error::Refused(said) => {
            let from = match source {
                Source::Environment => format!("${}", secrets::MAPILLARY_ENV),
                Source::File(path) => path.display().to_string(),
            };
            fail(
                7,
                format!("Mapillary refused the access token (from {from}): {said}"),
            )
        }
        // Nothing here cancels: it is a failure like any other.
        error @ (Error::Unreachable(_) | Error::Cancelled) => fail(6, error),
    }
}

/// The progress bars of the search and of the download, and the notes on
/// the way, on the standard error.
#[derive(Default)]
struct Bars(Mutex<Option<Progress>>);

impl Bars {
    /// Ends the bar drawn, if there is one.
    fn finish(&self) {
        if let Some(bar) = self.0.lock().expect("no worker panics").take() {
            bar.finish();
        }
    }

    fn start(&self, label: &str, total: usize) {
        *self.0.lock().expect("no worker panics") = Some(Progress::new(label, total));
    }

    fn tick(&self) {
        if let Some(bar) = self.0.lock().expect("no worker panics").as_mut() {
            bar.tick();
        }
    }
}

impl mapillary_download::Listener for Bars {
    fn event(&self, event: Event<'_>) {
        match event {
            Event::Searching { boxes } => self.start("Searching", boxes),
            Event::Searched { .. } | Event::Fetched { .. } => self.tick(),
            Event::Quartered { error } => {
                eprintln!("\nMapillary: {error}; asking again in smaller boxes")
            }
            Event::Crowded { lon, lat } => eprintln!(
                "\nWarning: more than {SEARCH_LIMIT} photos within a few meters around \
                 {lat:.6},{lon:.6}: only {SEARCH_LIMIT} of them are taken"
            ),
            Event::SlowDown { wait } => eprintln!(
                "\nMapillary asks to slow down: waiting {} s",
                wait.as_secs()
            ),
            Event::Downloading { photos } => self.start("Downloading", photos),
        }
    }
}

/// What an exit code of this subcommand means, as the module's own
/// documentation lists them.
pub fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        0 => "success",
        1 => "usage error",
        2 => "the map could not be read",
        3 => "the map is not georeferenced, or has no objects",
        4 => "a photo or a record could not be written",
        5 => "no photos in the area (after the filters)",
        6 => "Mapillary could not be reached, or answered with something else (run it again to finish)",
        7 => "no Mapillary access token, or Mapillary refused it",
        _ => return None,
    })
}

/// Runs `mauro street`.
pub fn main(args: Args) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, message)) => {
            if !message.is_empty() {
                eprintln!("{message}");
            }
            code
        }
    }
}
