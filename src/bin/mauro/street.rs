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

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use clap::{Parser, ValueEnum};

use maur_o::mapillary::{
    api_error, attribution, feature_collection, index_feature, is_full, metadata, parse_date,
    parse_search, quarter, query_boxes, search_url, spread, thin, too_small_to_quarter, view_file,
    ApiError, Filter, Image, ImageSize, Panoramas, Picture, Rectification, METADATA_FILE,
    ORIGINAL_FILE, PICTURE_FILE, SEARCH_LIMIT,
};
use maur_o::orthophoto::{footprint, geographic_anchor, WGS84};
use maur_o::osm::BBox;
use maur_o::osm_download::{parse_center, parse_size};
use maur_o::progress::Progress;
use maur_o::rectify::{fit_view, panorama_views, render, Camera, Model};
use maur_o::stats::coordinate_bounds;
use maur_o::xml_reader::read_xml_map_str;

use crate::secrets::{self, Source};

/// How many photos are downloaded at once.
const WORKERS: usize = 4;

/// How many times a request is made before giving up.
const ATTEMPTS: usize = 5;

/// How long to wait before asking again after a failure.
const RETRY_DELAY: Duration = Duration::from_secs(2);

/// How long to wait first when Mapillary asks to slow down; doubled each time.
const RATE_DELAY: Duration = Duration::from_secs(15);

/// The largest answer read: far more than a search's or an original photo.
const MAX_RESPONSE: u64 = 128 << 20;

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

/// How the photos are rectified.
#[derive(Clone, Copy, Debug)]
struct Rectify {
    views: usize,
    fov: f64,
    pitch: f64,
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
    let api = Api {
        agent: ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(300)))
            .http_status_as_error(false)
            .user_agent(concat!("maur-o/", env!("CARGO_PKG_VERSION")))
            .build()
            .into(),
        token,
        source,
    };

    // Every photo of the area.
    let boxes = query_boxes(&area);
    eprintln!(
        "Looking for Mapillary photos in {:.2} km² ({} box{})",
        area.area_km2(),
        boxes.len(),
        if boxes.len() == 1 { "" } else { "es" }
    );
    let mut found: BTreeMap<String, Image> = BTreeMap::new();
    let mut progress = Progress::new("Searching", boxes.len());
    for b in &boxes {
        api.search(b, size, &mut found)?;
        progress.tick();
    }
    progress.finish();

    let total = found.len();
    let kept: Vec<Image> = found.into_values().filter(|i| filter.keeps(i)).collect();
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
    if args.list {
        let features = kept.iter().map(|i| index_feature(i, None)).collect();
        write_atomically(
            &out.join("index.geojson"),
            feature_collection(features).as_bytes(),
        )?;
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
    let report = download(&api.agent, &kept, &out, rectify)?;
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
    write_atomically(
        &out.join("index.geojson"),
        feature_collection(features).as_bytes(),
    )?;
    let credited: Vec<Image> = done.iter().map(|&i| i.clone()).collect();
    write_atomically(
        &out.join("ATTRIBUTION.txt"),
        attribution(&credited).as_bytes(),
    )?;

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

/// Mapillary's API, and the token to ask it with.
struct Api {
    agent: ureq::Agent,
    token: String,
    source: Source,
}

impl Api {
    /// Adds every photo in `b` to `found`, asking again in quarters where
    /// the answer is full, or an error a smaller box may not get.
    fn search(
        &self,
        b: &BBox,
        size: ImageSize,
        found: &mut BTreeMap<String, Image>,
    ) -> Result<(), Failure> {
        let url = search_url(b, SEARCH_LIMIT, size);
        let images = match self.get(&url)? {
            Ok(body) => parse_search(&body, size).map_err(|e| fail(6, format!("{url}: {e}")))?,
            Err(error) if !too_small_to_quarter(b) => {
                eprintln!("\nMapillary: {error}; asking again in smaller boxes");
                for q in quarter(b) {
                    self.search(&q, size, found)?;
                }
                return Ok(());
            }
            Err(error) => return Err(fail(6, format!("Mapillary answered: {error}"))),
        };
        let count = images.len();
        for image in images {
            found.insert(image.id.clone(), image);
        }
        if is_full(count, SEARCH_LIMIT) {
            if too_small_to_quarter(b) {
                eprintln!(
                    "\nWarning: more than {SEARCH_LIMIT} photos within a few meters around \
                     {:.6},{:.6}: only {SEARCH_LIMIT} of them are taken",
                    b.center().1,
                    b.center().0
                );
            } else {
                for q in quarter(b) {
                    self.search(&q, size, found)?;
                }
            }
        }
        Ok(())
    }

    /// GETs `url` with the token: its body, or the error Mapillary answered
    /// with. Waits and asks again where it asks to slow down, or where the
    /// request or the server fails; a refused token is exit code 7.
    fn get(&self, url: &str) -> Result<Result<String, ApiError>, Failure> {
        let mut rate_delay = RATE_DELAY;
        let mut last = fail(6, format!("{url}: no answer"));
        for _ in 0..ATTEMPTS {
            let response = self
                .agent
                .get(url)
                .header("Authorization", &format!("OAuth {}", self.token))
                .call();
            let mut response = match response {
                Ok(response) => response,
                Err(e) => {
                    last = fail(6, format!("cannot reach Mapillary: {e}"));
                    std::thread::sleep(RETRY_DELAY);
                    continue;
                }
            };
            let status = response.status().as_u16();
            let body = match response
                .body_mut()
                .with_config()
                .limit(MAX_RESPONSE)
                .read_to_string()
            {
                Ok(body) => body,
                Err(e) => {
                    last = fail(6, format!("{url}: {e}"));
                    std::thread::sleep(RETRY_DELAY);
                    continue;
                }
            };
            let error = api_error(&body);
            if status == 429 || error.as_ref().is_some_and(ApiError::is_rate_limit) {
                eprintln!(
                    "\nMapillary asks to slow down: waiting {} s",
                    rate_delay.as_secs()
                );
                std::thread::sleep(rate_delay);
                rate_delay *= 2;
                last = fail(6, "Mapillary kept asking to slow down: try again later");
                continue;
            }
            if status == 401 || status == 403 || error.as_ref().is_some_and(ApiError::is_token) {
                let from = match &self.source {
                    Source::Environment => format!("${}", secrets::MAPILLARY_ENV),
                    Source::File(path) => path.display().to_string(),
                };
                let said = error.map_or(format!("HTTP {status}"), |e| e.to_string());
                return Err(fail(
                    7,
                    format!("Mapillary refused the access token (from {from}): {said}"),
                ));
            }
            if status >= 500 {
                last = fail(6, format!("Mapillary answered HTTP {status}"));
                std::thread::sleep(RETRY_DELAY);
                continue;
            }
            if let Some(error) = error {
                return Ok(Err(error));
            }
            if !(200..300).contains(&status) {
                return Err(fail(6, format!("Mapillary answered HTTP {status}")));
            }
            return Ok(Ok(body));
        }
        Err(last)
    }
}

/// What a download did.
#[derive(Default)]
struct Report {
    downloaded: usize,
    upgraded: usize,
    already: usize,
    no_picture: usize,
    not_rectified: Vec<(String, String)>,
    failed: Vec<(String, String)>,
}

/// Downloads every photo of `images` not already in `out` into its folder,
/// [`WORKERS`] at once. A photo that cannot be downloaded is reported and
/// the rest go on; one that cannot be written stops it all (exit code 4).
fn download(
    agent: &ureq::Agent,
    images: &[Image],
    out: &Path,
    rectify: Rectify,
) -> Result<Report, Failure> {
    let next = AtomicUsize::new(0);
    let report = Mutex::new(Report::default());
    let fatal: Mutex<Option<Failure>> = Mutex::new(None);
    let progress = Mutex::new(Progress::new("Downloading", images.len()));
    std::thread::scope(|scope| {
        for _ in 0..WORKERS {
            scope.spawn(|| loop {
                if fatal.lock().expect("no worker panics").is_some() {
                    return;
                }
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some(image) = images.get(at) else { return };
                let result = download_one(agent, image, out, rectify);
                {
                    let mut report = report.lock().expect("no worker panics");
                    match result {
                        Ok(Outcome::Downloaded(rectification)) => {
                            report.downloaded += 1;
                            if let Rectification::Not(why) = rectification {
                                report.not_rectified.push((image.id.clone(), why));
                            }
                        }
                        Ok(Outcome::Upgraded(rectification)) => {
                            report.upgraded += 1;
                            if let Rectification::Not(why) = rectification {
                                report.not_rectified.push((image.id.clone(), why));
                            }
                        }
                        Ok(Outcome::Already) => report.already += 1,
                        Ok(Outcome::NoPicture) => report.no_picture += 1,
                        Err(Problem::Download(why)) => report.failed.push((image.id.clone(), why)),
                        Err(Problem::Write(failure)) => {
                            *fatal.lock().expect("no worker panics") = Some(failure);
                        }
                    }
                }
                progress.lock().expect("no worker panics").tick();
            });
        }
    });
    progress.into_inner().expect("no worker panics").finish();
    if let Some(failure) = fatal.into_inner().expect("no worker panics") {
        return Err(failure);
    }
    let mut report = report.into_inner().expect("no worker panics");
    report.failed.sort();
    report.not_rectified.sort();
    Ok(report)
}

enum Outcome {
    /// Downloaded and written, rectified or not.
    Downloaded(Rectification),
    /// There already from a run that did not rectify, and rectified now.
    Upgraded(Rectification),
    Already,
    NoPicture,
}

enum Problem {
    /// The picture could not be had: the rest go on.
    Download(String),
    /// It could not be written: everything stops.
    Write(Failure),
}

/// Whether the record at `path` is of a rectified folder: one written
/// before rectification has no `rectified`.
fn is_rectified(path: &Path) -> bool {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|record| record.get("rectified").is_some())
}

/// Downloads one photo into `out/<id>/` and rectifies it: its pictures
/// first, then its record, so that a folder with a record is a finished
/// one. A folder an earlier run left unrectified is rectified from the
/// picture it has, without downloading it again.
fn download_one(
    agent: &ureq::Agent,
    image: &Image,
    out: &Path,
    rectify: Rectify,
) -> Result<Outcome, Problem> {
    let folder = out.join(&image.id);
    let record = folder.join(METADATA_FILE);
    let earlier = record.is_file();
    if earlier && is_rectified(&record) {
        return Ok(Outcome::Already);
    }
    let local = if earlier {
        std::fs::read(folder.join(PICTURE_FILE)).ok()
    } else {
        None
    };
    let upgraded = local.is_some();
    let bytes = match local {
        Some(bytes) => bytes,
        None => {
            // The picture's URL is signed by itself: the token is not sent with it.
            let Some(url) = &image.picture_url else {
                return Ok(Outcome::NoPicture);
            };
            let mut last = String::new();
            let mut picture = None;
            for _ in 0..3 {
                match fetch_picture(agent, url) {
                    Ok(bytes) => {
                        picture = Some(bytes);
                        break;
                    }
                    Err(why) => {
                        last = why;
                        std::thread::sleep(RETRY_DELAY);
                    }
                }
            }
            picture.ok_or(Problem::Download(last))?
        }
    };
    std::fs::create_dir_all(&folder)
        .map_err(|e| Problem::Write(fail(4, format!("cannot make {}: {e}", folder.display()))))?;
    let (pictures, rectification) = rectify_into(&folder, image, &bytes, rectify)?;
    let text = serde_json::to_string_pretty(&metadata(image, &pictures, &rectification))
        .expect("a JSON value is always written");
    write_atomically(&record, text.as_bytes()).map_err(Problem::Write)?;
    Ok(if upgraded {
        Outcome::Upgraded(rectification)
    } else {
        Outcome::Downloaded(rectification)
    })
}

/// Writes a photo's pictures into `folder` from `bytes`, its picture as
/// downloaded: a panorama's level views (`foto-<heading>.jpg`, the picture
/// as downloaded removed), a photo's level, undistorted view (`foto.jpg`),
/// or, where it cannot be rectified, the picture as it is (`foto.jpg`).
fn rectify_into(
    folder: &Path,
    image: &Image,
    bytes: &[u8],
    rectify: Rectify,
) -> Result<(Vec<Picture>, Rectification), Problem> {
    let write = |name: &str, content: &[u8]| {
        write_atomically(&folder.join(name), content).map_err(Problem::Write)
    };
    let decoded = match image::load_from_memory(bytes) {
        Ok(decoded) => decoded.to_rgb8(),
        Err(e) => return Err(Problem::Download(format!("not a picture: {e}"))),
    };
    let (width, height) = decoded.dimensions();
    if rectify.keep_original {
        write(ORIGINAL_FILE, bytes)?;
    }
    let as_downloaded = |why: String| -> Result<(Vec<Picture>, Rectification), Problem> {
        write(PICTURE_FILE, bytes)?;
        Ok((
            vec![Picture {
                file: PICTURE_FILE.into(),
                width,
                height,
                view: None,
            }],
            Rectification::Not(why),
        ))
    };
    let camera = match Camera::of(image) {
        Ok(camera) => camera,
        Err(why) => return as_downloaded(why),
    };
    let views = if camera.model == Model::Spherical {
        panorama_views(
            &camera,
            width,
            height,
            rectify.views,
            rectify.fov,
            rectify.pitch,
        )
    } else {
        match fit_view(&camera, width, height) {
            Some(view) => vec![view],
            None => {
                return as_downloaded(
                    "it looks too far up or down for a level view to fit in it".into(),
                )
            }
        }
    };
    let mut pictures = Vec::with_capacity(views.len());
    for view in views {
        let file = if camera.model == Model::Spherical {
            view_file(view.heading)
        } else {
            PICTURE_FILE.to_string()
        };
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 92)
            .encode_image(&render(&decoded, &camera, &view))
            .map_err(|e| Problem::Write(fail(4, format!("cannot encode {file}: {e}"))))?;
        write(&file, &jpeg)?;
        pictures.push(Picture {
            file,
            width: view.width,
            height: view.height,
            view: Some(view),
        });
    }
    if camera.model == Model::Spherical {
        // The equirectangular picture an earlier run left, now in views.
        std::fs::remove_file(folder.join(PICTURE_FILE)).ok();
    }
    Ok((
        pictures,
        Rectification::Done {
            model: camera.model,
            levelled: camera.levelled,
        },
    ))
}

/// GETs a picture: its bytes, where it is a JPEG.
fn fetch_picture(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>, String> {
    let mut response = agent.get(url).call().map_err(|e| e.to_string())?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}"));
    }
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let body = response
        .body_mut()
        .with_config()
        .limit(MAX_RESPONSE)
        .read_to_vec()
        .map_err(|e| e.to_string())?;
    if !content_type.starts_with("image/") && !body.starts_with(&[0xFF, 0xD8]) {
        return Err(format!("answered with {content_type} instead of a picture"));
    }
    Ok(body)
}

/// Writes `path` all at once: to a temporary file beside it, then renamed
/// over it, so a failure halfway never leaves half a file.
fn write_atomically(path: &Path, content: &[u8]) -> Result<(), Failure> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.street.tmp"));
    std::fs::write(&temporary, content)
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|e| {
            std::fs::remove_file(&temporary).ok();
            fail(4, format!("cannot write {}: {e}", path.display()))
        })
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
