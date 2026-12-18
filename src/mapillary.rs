//! Street-level photos of an area from Mapillary: what to ask its API for,
//! and what its answers say. It never touches the network itself:
//! `mapillary_download` does the HTTP, for `mauro street` and anyone else
//! (see `mds/Mapillary.md`).
//!
//! Mapillary's image search (`GET https://graph.mapillary.com/images`)
//! takes a box in degrees smaller than [`MAX_BOX_AREA`] and answers with the
//! `limit` images nearest its centre, with no paging. So an area is asked
//! for in boxes ([`query_boxes`]), and a box whose answer is full
//! ([`is_full`]) is asked for again in quarters ([`quarter`]) until none is.
//! A filter on the search itself makes it give up after looking at 15 000
//! images, so nothing is filtered there: [`Filter`] does it here, on the
//! answers.
//!
//! Each answer entry becomes an [`Image`]: where the photo was taken and
//! which way the camera looked, preferring what Mapillary worked out by
//! structure from motion (`computed_geometry`, `computed_compass_angle`) to
//! what the camera said, and saying which it took. [`thin`] drops the
//! near-copies a sequence shoots every metre or two, [`spread`] picks a
//! given number over the area, and [`metadata`], [`index_feature`] and
//! [`attribution`] are what a downloaded photo's folder, the index of them
//! all and the credits say.
//!
//! The photos are CC BY-SA 4.0: whatever is made of them credits their
//! authors ([`attribution`]) and is shared alike.

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Datelike, NaiveDate};
use serde_json::{json, Map, Value};

use crate::osm::BBox;

/// The image search endpoint.
pub const SEARCH_URL: &str = "https://graph.mapillary.com/images";

/// The largest box the search takes, in square degrees: the API wants
/// boxes smaller than 0.01, and this keeps clear of the edge.
pub const MAX_BOX_AREA: f64 = 0.009;

/// How many images one search asks for. The API takes up to 5000; fewer
/// keep each answer quick, at the cost of a few more boxes.
pub const SEARCH_LIMIT: usize = 2000;

/// The smallest side a box is quartered down to, in degrees (about 10 m):
/// a box still full at that size has more photos in it than anyone will
/// want, and is taken as it is.
pub const MIN_BOX_SIDE: f64 = 1e-4;

/// The licence Mapillary's images are under.
pub const LICENSE: &str = "CC BY-SA 4.0";

/// The fields asked for of every image, but its picture's URL
/// ([`ImageSize::field`]).
pub const FIELDS: &[&str] = &[
    "id",
    "captured_at",
    "compass_angle",
    "computed_compass_angle",
    "geometry",
    "computed_geometry",
    "altitude",
    "computed_altitude",
    "computed_rotation",
    "camera_type",
    "camera_parameters",
    "exif_orientation",
    "width",
    "height",
    "make",
    "model",
    "is_pano",
    "quality_score",
    "on_foot",
    "sequence",
    "creator",
];

/// Which of Mapillary's pictures of a photo to download.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSize {
    /// 256 pixels on the long side.
    Px256,
    /// 1024 pixels.
    Px1024,
    /// 2048 pixels.
    Px2048,
    /// The photo as it was uploaded.
    Original,
}

impl ImageSize {
    /// The field whose value is this picture's URL.
    pub fn field(self) -> &'static str {
        match self {
            ImageSize::Px256 => "thumb_256_url",
            ImageSize::Px1024 => "thumb_1024_url",
            ImageSize::Px2048 => "thumb_2048_url",
            ImageSize::Original => "thumb_original_url",
        }
    }
}

/// The boxes, each smaller than [`MAX_BOX_AREA`], that `area` is asked for
/// in: a grid of equal boxes covering it exactly.
pub fn query_boxes(area: &BBox) -> Vec<BBox> {
    let side = MAX_BOX_AREA.sqrt();
    let width = area.max_lon - area.min_lon;
    let height = area.max_lat - area.min_lat;
    let columns = ((width / side).ceil() as usize).max(1);
    let rows = ((height / side).ceil() as usize).max(1);
    let mut boxes = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for column in 0..columns {
            let at = |i: usize, n: usize, min: f64, length: f64| {
                if i == n {
                    min + length
                } else {
                    min + length * i as f64 / n as f64
                }
            };
            boxes.push(BBox {
                min_lon: at(column, columns, area.min_lon, width),
                min_lat: at(row, rows, area.min_lat, height),
                max_lon: at(column + 1, columns, area.min_lon, width),
                max_lat: at(row + 1, rows, area.min_lat, height),
            });
        }
    }
    boxes
}

/// `b` cut into four, south-west, south-east, north-west, north-east.
pub fn quarter(b: &BBox) -> [BBox; 4] {
    let (lon, lat) = b.center();
    [
        BBox {
            max_lon: lon,
            max_lat: lat,
            ..*b
        },
        BBox {
            min_lon: lon,
            max_lat: lat,
            ..*b
        },
        BBox {
            max_lon: lon,
            min_lat: lat,
            ..*b
        },
        BBox {
            min_lon: lon,
            min_lat: lat,
            ..*b
        },
    ]
}

/// Whether `b` is too small to be quartered again ([`MIN_BOX_SIDE`]).
pub fn too_small_to_quarter(b: &BBox) -> bool {
    (b.max_lon - b.min_lon) / 2.0 < MIN_BOX_SIDE || (b.max_lat - b.min_lat) / 2.0 < MIN_BOX_SIDE
}

/// Whether an answer of `count` images to a search for `limit` is full:
/// there may be more in the box than it gave.
pub fn is_full(count: usize, limit: usize) -> bool {
    count >= limit
}

/// The search for the images in `b`, up to `limit` of them, with every
/// field of [`FIELDS`] and the URL of the `size` picture. The token is not
/// in it: it goes in the `Authorization: OAuth <token>` header.
pub fn search_url(b: &BBox, limit: usize, size: ImageSize) -> String {
    format!(
        "{SEARCH_URL}?bbox={:.7},{:.7},{:.7},{:.7}&limit={limit}&fields={},{}",
        b.min_lon,
        b.min_lat,
        b.max_lon,
        b.max_lat,
        FIELDS.join(","),
        size.field()
    )
}

/// Where a photo is on Mapillary's own site.
pub fn photo_page(id: &str) -> String {
    format!("https://www.mapillary.com/app/?pKey={id}")
}

/// An error the API answered with: `{"error": {"message", "code", …}}`.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    /// Its code, where it gave one.
    pub code: Option<i64>,
    /// What it said.
    pub message: String,
}

impl ApiError {
    /// Whether it says too many requests were made: ask again later.
    pub fn is_rate_limit(&self) -> bool {
        matches!(self.code, Some(4 | 17 | 32 | 613))
    }

    /// Whether it says the token is not one it takes.
    pub fn is_token(&self) -> bool {
        matches!(self.code, Some(102 | 190))
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self.code {
            Some(code) => write!(f, "{} (code {code})", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

/// What the API's answer `body` says is wrong, where it is an error.
pub fn api_error(body: &str) -> Option<ApiError> {
    let value: Value = serde_json::from_str(body).ok()?;
    let error = value.get("error")?;
    Some(ApiError {
        code: error.get("code").and_then(Value::as_i64),
        message: error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("no message")
            .to_string(),
    })
}

/// One photo, as the search answered with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    /// Mapillary's id for it.
    pub id: String,
    /// When it was taken, in milliseconds since 1970 (UTC).
    pub captured_at: Option<i64>,
    /// Where it was taken, `(lon, lat)` in degrees.
    pub position: Option<(f64, f64)>,
    /// Whether that is Mapillary's worked-out position rather than the
    /// camera's GPS.
    pub position_computed: bool,
    /// Which way the camera looked, in degrees clockwise from true north,
    /// in `[0, 360)`; for a panorama, its middle.
    pub heading: Option<f64>,
    /// Whether that is Mapillary's worked-out heading rather than the
    /// camera's compass.
    pub heading_computed: bool,
    /// Whether it is a 360° panorama.
    pub is_pano: bool,
    /// Mapillary's quality score, 0 to 1.
    pub quality_score: Option<f64>,
    /// The sequence it was taken in.
    pub sequence: Option<String>,
    /// Who took it (their Mapillary username).
    pub creator: Option<String>,
    /// The URL of the picture asked for. It is signed and may not last:
    /// download it, never keep it.
    pub picture_url: Option<String>,
    /// Every field the answer gave, but the pictures' URLs.
    pub fields: Map<String, Value>,
}

/// The images of a search's answer `body`, each with the URL of its `size`
/// picture, or what the API said was wrong.
pub fn parse_search(body: &str, size: ImageSize) -> Result<Vec<Image>, ApiError> {
    if let Some(error) = api_error(body) {
        return Err(error);
    }
    let value: Value = serde_json::from_str(body).map_err(|e| ApiError {
        code: None,
        message: format!("the answer is not JSON: {e}"),
    })?;
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError {
            code: None,
            message: "the answer has no data".into(),
        })?;
    Ok(data.iter().filter_map(|v| image(v, size)).collect())
}

/// One answer entry as an [`Image`]; `None` where it has no id.
fn image(value: &Value, size: ImageSize) -> Option<Image> {
    let object = value.as_object()?;
    let id = match object.get("id")? {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    let point = |key: &str| -> Option<(f64, f64)> {
        let coordinates = object.get(key)?.get("coordinates")?.as_array()?;
        let lon = coordinates.first()?.as_f64()?;
        let lat = coordinates.get(1)?.as_f64()?;
        (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
    };
    let number = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
    };
    let text = |key: &str| object.get(key).and_then(Value::as_str).map(str::to_string);
    let (position, position_computed) = match point("computed_geometry") {
        Some(p) => (Some(p), true),
        None => (point("geometry"), false),
    };
    let (heading, heading_computed) = match number("computed_compass_angle") {
        Some(h) => (Some(h), true),
        None => (number("compass_angle"), false),
    };
    let mut fields = object.clone();
    fields.retain(|key, _| !(key.starts_with("thumb_") && key.ends_with("_url")));
    Some(Image {
        id,
        captured_at: object.get("captured_at").and_then(Value::as_i64),
        position,
        position_computed,
        heading: heading.map(|h| h.rem_euclid(360.0)),
        heading_computed,
        is_pano: object
            .get("is_pano")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        quality_score: number("quality_score"),
        sequence: text("sequence"),
        creator: object
            .get("creator")
            .and_then(|c| c.get("username"))
            .and_then(Value::as_str)
            .map(str::to_string),
        picture_url: text(size.field()),
        fields,
    })
}

/// Whether panoramas are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Panoramas {
    /// Kept with the rest.
    #[default]
    Include,
    /// Left out.
    Exclude,
    /// Kept alone.
    Only,
}

/// Which of the images found are wanted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Filter {
    /// Taken at or after this, in ms since 1970.
    pub since: Option<i64>,
    /// Taken before this, in ms since 1970.
    pub until: Option<i64>,
    /// Whether panoramas are wanted.
    pub panoramas: Panoramas,
    /// Mapillary's quality score at least this.
    pub min_quality: Option<f64>,
    /// Taken inside this box.
    pub area: Option<BBox>,
}

impl Filter {
    /// Whether `image` is wanted. One with no position never is; one with
    /// no date is not where a date is asked for, nor one with no quality
    /// score where a score is.
    pub fn keeps(&self, image: &Image) -> bool {
        let Some(position) = image.position else {
            return false;
        };
        if self.area.is_some_and(|area| !area.contains(position)) {
            return false;
        }
        match self.panoramas {
            Panoramas::Exclude if image.is_pano => return false,
            Panoramas::Only if !image.is_pano => return false,
            _ => {}
        }
        if self.since.is_some() || self.until.is_some() {
            let Some(at) = image.captured_at else {
                return false;
            };
            if self.since.is_some_and(|since| at < since) || self.until.is_some_and(|u| at >= u) {
                return false;
            }
        }
        if let Some(min) = self.min_quality {
            if !image.quality_score.is_some_and(|q| q >= min) {
                return false;
            }
        }
        true
    }
}

/// A date given as `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, as ms since 1970 at
/// its start (UTC), or, `end` true, at the start of what follows it: so
/// `--until 2023` keeps the whole of 2023.
pub fn parse_date(text: &str, end: bool) -> Result<i64, String> {
    let bad = || format!("not a date: {text:?} (want YYYY, YYYY-MM or YYYY-MM-DD)");
    let parts: Vec<&str> = text.trim().split('-').collect();
    let number = |s: &str| s.parse::<u32>().map_err(|_| bad());
    let year = parts
        .first()
        .ok_or_else(bad)?
        .parse::<i32>()
        .map_err(|_| bad())?;
    let date = match parts[..] {
        [_] if end => NaiveDate::from_ymd_opt(year + 1, 1, 1),
        [_] => NaiveDate::from_ymd_opt(year, 1, 1),
        [_, month] => {
            let month = number(month)?;
            let first = NaiveDate::from_ymd_opt(year, month, 1);
            if end {
                first.and_then(|d| d.checked_add_months(chrono::Months::new(1)))
            } else {
                first
            }
        }
        [_, month, day] => {
            let date = NaiveDate::from_ymd_opt(year, number(month)?, number(day)?);
            if end {
                date.and_then(|d| d.succ_opt())
            } else {
                date
            }
        }
        _ => None,
    }
    .ok_or_else(bad)?;
    Ok(date
        .and_hms_opt(0, 0, 0)
        .expect("midnight is a time")
        .and_utc()
        .timestamp_millis())
}

/// Meters between two `(lon, lat)` points: on a sphere, flat over the few
/// kilometres it is used for.
pub fn distance((lon0, lat0): (f64, f64), (lon1, lat1): (f64, f64)) -> f64 {
    const EARTH_RADIUS: f64 = 6_371_008.8;
    let mean = ((lat0 + lat1) / 2.0).to_radians();
    let dx = (lon1 - lon0).to_radians() * mean.cos();
    let dy = (lat1 - lat0).to_radians();
    EARTH_RADIUS * dx.hypot(dy)
}

/// `images` less the near-copies: along each sequence, in the order it was
/// shot, a photo is kept only at least `min_spacing` meters from the last
/// one kept. A photo of no sequence is kept. In order of id.
pub fn thin(images: Vec<Image>, min_spacing: f64) -> Vec<Image> {
    if min_spacing <= 0.0 {
        return images;
    }
    let mut kept = Vec::new();
    let mut sequences: BTreeMap<String, Vec<Image>> = BTreeMap::new();
    for image in images {
        match image.sequence.clone() {
            Some(sequence) => sequences.entry(sequence).or_default().push(image),
            None => kept.push(image),
        }
    }
    for (_, mut sequence) in sequences {
        sequence.sort_by(|a, b| (a.captured_at, &a.id).cmp(&(b.captured_at, &b.id)));
        let mut last: Option<(f64, f64)> = None;
        for image in sequence {
            let Some(here) = image.position else { continue };
            if last.is_none_or(|last| distance(last, here) >= min_spacing) {
                last = Some(here);
                kept.push(image);
            }
        }
    }
    kept.sort_by(|a, b| a.id.cmp(&b.id));
    kept
}

/// `max` of `images`, spread over the ground they cover rather than the
/// first ones: in the order of a Z curve over their box, every
/// `len / max`-th. All of them where there are no more than `max`.
pub fn spread(mut images: Vec<Image>, max: usize) -> Vec<Image> {
    if images.len() <= max {
        return images;
    }
    let Some(area) = BBox::around(images.iter().filter_map(|i| i.position)) else {
        images.truncate(max);
        return images;
    };
    let scale = |v: f64, min: f64, max: f64| -> u32 {
        if max > min {
            (((v - min) / (max - min)) * 65535.0).round() as u32
        } else {
            0
        }
    };
    let key = |image: &Image| -> u64 {
        let (lon, lat) = image.position.unwrap_or((area.min_lon, area.min_lat));
        let (x, y) = (
            scale(lon, area.min_lon, area.max_lon),
            scale(lat, area.min_lat, area.max_lat),
        );
        (0..16).fold(0u64, |z, bit| {
            z | (u64::from((x >> bit) & 1) << (2 * bit))
                | (u64::from((y >> bit) & 1) << (2 * bit + 1))
        })
    };
    images.sort_by_cached_key(|image| (key(image), image.id.clone()));
    let count = images.len();
    let mut picked: Vec<Image> = (0..max).map(|i| images[i * count / max].clone()).collect();
    picked.sort_by(|a, b| a.id.cmp(&b.id));
    picked
}

/// `ms` since 1970 as an ISO 8601 time in UTC, `2023-05-01T10:00:00Z`.
pub fn iso_time(ms: i64) -> Option<String> {
    DateTime::from_timestamp_millis(ms).map(|t| t.format("%Y-%m-%dT%H:%M:%SZ").to_string())
}

/// The name of the picture in a photo's folder: the photo levelled and
/// freed of its lens's distortion, or as downloaded where it could not be.
pub const PICTURE_FILE: &str = "foto.jpg";

/// The name of a panorama's view at `heading` degrees in its folder:
/// `foto-090.jpg` looks east.
pub fn view_file(heading: f64) -> String {
    format!("foto-{:03}.jpg", heading.round() as i64 % 360)
}

/// The name of the picture as downloaded, where it is kept
/// (`--keep-original`).
pub const ORIGINAL_FILE: &str = "original.jpg";

/// One picture in a photo's folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// Its file's name.
    pub file: String,
    /// Its size, in pixels.
    pub width: u32,
    /// See `width`.
    pub height: u32,
    /// The view it is of the photo, where it was rectified.
    pub view: Option<crate::rectify::View>,
}

/// Whether a photo's pictures were rectified, and how.
#[derive(Clone, Debug, PartialEq)]
pub enum Rectification {
    /// Made into level views of this camera model; `levelled` false where
    /// the camera's rotation was not known, only its heading.
    Done {
        /// The camera's model.
        model: crate::rectify::Model,
        /// Whether its worked-out rotation levelled the views.
        levelled: bool,
    },
    /// Kept as downloaded, and why.
    Not(String),
}

/// The name of a photo's record in its folder.
pub const METADATA_FILE: &str = "metadata.json";

/// What a downloaded photo's folder says about it (`metadata.json`): laid
/// out as a CluMaIn frame's is where the two mean the same (`photos[]`,
/// with `file`, `source` and `years`, one a picture, each with the view it
/// is: `heading`, `pitch`, `fov`), with the street-level fields beside,
/// how it was rectified, and everything Mapillary said under `mapillary`.
pub fn metadata(image: &Image, pictures: &[Picture], rectification: &Rectification) -> Value {
    let (lon, lat) = image.position.unzip();
    let year = image
        .captured_at
        .and_then(DateTime::from_timestamp_millis)
        .map(|t| t.year());
    json!({
        "id": image.id,
        "source": "mapillary",
        "page": photo_page(&image.id),
        "captured_at": image.captured_at.and_then(iso_time),
        "captured_at_ms": image.captured_at,
        "lat": lat,
        "lon": lon,
        "position_from": if image.position_computed { "computed" } else { "camera" },
        "heading": image.heading,
        "heading_from": if image.heading_computed { "computed" } else { "camera" },
        "is_pano": image.is_pano,
        "sequence": image.sequence,
        "author": image.creator,
        "license": LICENSE,
        "photos": pictures.iter().map(|p| json!({
            "file": p.file,
            "source": "mapillary",
            "years": year.map(|y| vec![y]).unwrap_or_default(),
            "width": p.width,
            "height": p.height,
            "heading": p.view.map(|v| v.heading),
            "pitch": p.view.map(|v| v.pitch),
            "fov": p.view.map(|v| v.fov),
        })).collect::<Vec<_>>(),
        "rectified": match rectification {
            Rectification::Done { model, levelled } => json!({
                "done": true,
                "model": model.name(),
                "levelled": levelled,
            }),
            Rectification::Not(why) => json!({ "done": false, "why": why }),
        },
        "mapillary": image.fields,
    })
}

/// `image` as a point of the index (`index.geojson`): where, when, which
/// way, and its folder where it was downloaded into one.
pub fn index_feature(image: &Image, folder: Option<&str>) -> Value {
    let coordinates = image.position.map(|(lon, lat)| vec![lon, lat]);
    json!({
        "type": "Feature",
        "geometry": coordinates.map(|c| json!({"type": "Point", "coordinates": c})),
        "properties": {
            "id": image.id,
            "captured_at": image.captured_at.and_then(iso_time),
            "heading": image.heading,
            "is_pano": image.is_pano,
            "quality_score": image.quality_score,
            "sequence": image.sequence,
            "author": image.creator,
            "folder": folder,
        },
    })
}

/// The index of `features` ([`index_feature`]), as a GeoJSON text.
pub fn feature_collection(features: Vec<Value>) -> String {
    let collection = json!({ "type": "FeatureCollection", "features": features });
    serde_json::to_string_pretty(&collection).expect("a JSON value is always written")
}

/// The credits of `images` (`ATTRIBUTION.txt`): the licence and every
/// author, with how many of the photos are theirs.
pub fn attribution(images: &[Image]) -> String {
    let mut authors: BTreeMap<&str, usize> = BTreeMap::new();
    for image in images {
        *authors
            .entry(image.creator.as_deref().unwrap_or("(unknown)"))
            .or_default() += 1;
    }
    let sequences: BTreeSet<&str> = images
        .iter()
        .filter_map(|i| i.sequence.as_deref())
        .collect();
    let mut text = format!(
        "Street-level photos from Mapillary (https://www.mapillary.com), {LICENSE}\n\
         (https://creativecommons.org/licenses/by-sa/4.0/): credit their authors\n\
         and share what is made of them alike.\n\n\
         {} photos, {} sequences, by:\n",
        images.len(),
        sequences.len()
    );
    for (author, count) in authors {
        text.push_str(&format!("  {author} ({count})\n"));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: &str = include_str!("../tests/data/mapillary_images.json");

    fn area() -> BBox {
        BBox {
            min_lon: 11.0,
            min_lat: 44.0,
            max_lon: 11.25,
            max_lat: 44.1,
        }
    }

    fn images() -> Vec<Image> {
        parse_search(ANSWER, ImageSize::Px2048).unwrap()
    }

    fn by_id<'a>(images: &'a [Image], id: &str) -> &'a Image {
        images.iter().find(|i| i.id == id).unwrap()
    }

    #[test]
    fn boxes_are_small_enough_and_cover_the_area() {
        let a = area();
        let boxes = query_boxes(&a);
        assert!(boxes.len() > 1);
        let mut total = 0.0;
        for b in &boxes {
            let size = (b.max_lon - b.min_lon) * (b.max_lat - b.min_lat);
            assert!(size < 0.01, "{b:?} is {size} square degrees");
            assert!(b.min_lon >= a.min_lon && b.max_lon <= a.max_lon);
            assert!(b.min_lat >= a.min_lat && b.max_lat <= a.max_lat);
            total += size;
        }
        let whole = (a.max_lon - a.min_lon) * (a.max_lat - a.min_lat);
        assert!((total - whole).abs() < 1e-12);
        // The edges are the area's own, not a rounding off them.
        assert!(boxes
            .iter()
            .any(|b| b.max_lon == a.max_lon && b.max_lat == a.max_lat));
        // A small area is one box, itself.
        let small = BBox::square((11.3, 44.5), 1000.0);
        assert_eq!(query_boxes(&small), vec![small]);
    }

    #[test]
    fn a_quartered_box_is_its_four_corners() {
        let b = area();
        let q = quarter(&b);
        let size = |b: &BBox| (b.max_lon - b.min_lon) * (b.max_lat - b.min_lat);
        let sum: f64 = q.iter().map(size).sum();
        assert!((sum - size(&b)).abs() < 1e-12);
        assert_eq!((q[0].min_lon, q[0].min_lat), (b.min_lon, b.min_lat));
        assert_eq!((q[3].max_lon, q[3].max_lat), (b.max_lon, b.max_lat));
        assert!(!too_small_to_quarter(&b));
        assert!(too_small_to_quarter(&BBox::square((11.0, 44.0), 15.0)));
        assert!(is_full(2000, 2000) && !is_full(1999, 2000));
    }

    #[test]
    fn the_search_asks_for_every_field_and_one_picture() {
        let url = search_url(&area(), 2000, ImageSize::Px1024);
        assert!(url.starts_with(
            "https://graph.mapillary.com/images?bbox=11.0000000,44.0000000,11.2500000,44.1000000&limit=2000&fields=id,captured_at,"
        ));
        assert!(url.ends_with(",creator,thumb_1024_url"));
        assert!(!url.contains("token"));
    }

    #[test]
    fn an_answer_is_read_preferring_what_mapillary_worked_out() {
        let images = images();
        assert_eq!(images.len(), 6, "the entry with no id is left out");
        let a = by_id(&images, "1001");
        assert_eq!(a.position, Some((11.30005, 44.50005)));
        assert!(a.position_computed && a.heading_computed);
        assert_eq!(a.heading, Some(90.5));
        assert_eq!(a.captured_at, Some(1_682_935_200_000));
        assert_eq!(a.creator.as_deref(), Some("alice"));
        assert_eq!(a.sequence.as_deref(), Some("seqA"));
        assert_eq!(
            a.picture_url.as_deref(),
            Some("https://example.org/1001_2048.jpg")
        );
        // The URLs are not kept with the rest.
        assert!(a.fields.contains_key("camera_type"));
        assert!(!a.fields.keys().any(|k| k.starts_with("thumb_")));
        // No computed values: the camera's, said so; a heading turned into [0, 360).
        let c = by_id(&images, "1003");
        assert_eq!(c.position, Some((11.3002, 44.5)));
        assert!(!c.position_computed && !c.heading_computed);
        assert_eq!(c.heading, Some(350.0));
        // A numeric id is read as text.
        assert!(images.iter().any(|i| i.id == "2001"));
    }

    #[test]
    fn an_error_answer_says_what_and_whether_to_wait() {
        let limit = r#"{"error":{"message":"Application request limit reached","type":"OAuthException","code":4}}"#;
        let error = parse_search(limit, ImageSize::Px2048).unwrap_err();
        assert!(error.is_rate_limit() && !error.is_token());
        assert_eq!(
            error.to_string(),
            "Application request limit reached (code 4)"
        );
        let token = r#"{"error":{"message":"Invalid OAuth access token","code":190}}"#;
        assert!(api_error(token).unwrap().is_token());
        assert!(parse_search("<html>", ImageSize::Px2048).is_err());
        assert!(api_error(ANSWER).is_none());
    }

    #[test]
    fn dates_are_read_as_whole_years_months_and_days() {
        let ms = |y, m, d| {
            NaiveDate::from_ymd_opt(y, m, d)
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap()
                .and_utc()
                .timestamp_millis()
        };
        assert_eq!(parse_date("2023", false), Ok(ms(2023, 1, 1)));
        assert_eq!(parse_date("2023", true), Ok(ms(2024, 1, 1)));
        assert_eq!(parse_date("2023-12", true), Ok(ms(2024, 1, 1)));
        assert_eq!(parse_date("2023-02-28", true), Ok(ms(2023, 3, 1)));
        assert_eq!(parse_date(" 2023-05-01 ", false), Ok(ms(2023, 5, 1)));
        assert!(parse_date("2023-13", false).is_err());
        assert!(parse_date("May 2023", false).is_err());
        assert!(parse_date("2023-05-01-02", false).is_err());
    }

    #[test]
    fn the_filter_keeps_what_is_asked_for() {
        let images = images();
        let kept = |filter: Filter| -> Vec<String> {
            images
                .iter()
                .filter(|i| filter.keeps(i))
                .map(|i| i.id.clone())
                .collect()
        };
        // Everything with a position.
        assert_eq!(kept(Filter::default()).len(), 5);
        assert!(!kept(Filter::default()).contains(&"1005".to_string()));
        // 1004 is the panorama.
        let only = kept(Filter {
            panoramas: Panoramas::Only,
            ..Filter::default()
        });
        assert_eq!(only, ["1004"]);
        let without = kept(Filter {
            panoramas: Panoramas::Exclude,
            ..Filter::default()
        });
        assert!(!without.contains(&"1004".to_string()) && without.len() == 4);
        // 2001 is from 2019, the rest from 2023; 1004 has no date.
        let recent = kept(Filter {
            since: Some(parse_date("2020", false).unwrap()),
            ..Filter::default()
        });
        assert!(!recent.contains(&"2001".to_string()));
        assert!(!recent.contains(&"1004".to_string()));
        let old = kept(Filter {
            until: Some(parse_date("2019", true).unwrap()),
            ..Filter::default()
        });
        assert_eq!(old, ["2001"]);
        // A quality score, where one is asked for.
        let good = kept(Filter {
            min_quality: Some(0.5),
            ..Filter::default()
        });
        assert!(good.contains(&"1001".to_string()) && !good.contains(&"1002".to_string()));
        // Inside the box.
        let near = kept(Filter {
            area: Some(BBox {
                min_lon: 11.2999,
                min_lat: 44.4999,
                max_lon: 11.3001,
                max_lat: 44.5001,
            }),
            ..Filter::default()
        });
        assert_eq!(near, ["1001"]);
    }

    #[test]
    fn thinning_keeps_one_photo_every_so_many_meters_along_a_sequence() {
        let images: Vec<Image> = images()
            .into_iter()
            .filter(|i| i.position.is_some())
            .collect();
        // seqA: 1001, 1002 (about 6 m on), 1003 (about 16 m on from 1001).
        let thinned: Vec<String> = thin(images.clone(), 10.0)
            .into_iter()
            .map(|i| i.id)
            .collect();
        assert!(thinned.contains(&"1001".to_string()));
        assert!(!thinned.contains(&"1002".to_string()));
        assert!(thinned.contains(&"1003".to_string()));
        // Other sequences, and none, are not touched.
        assert!(thinned.contains(&"1004".to_string()) && thinned.contains(&"2001".to_string()));
        assert_eq!(thin(images.clone(), 0.0).len(), images.len());
        assert!((distance((11.3, 44.5), (11.3, 44.501)) - 111.2).abs() < 0.5);
    }

    #[test]
    fn spreading_picks_over_the_whole_area() {
        let many: Vec<Image> = (0..100)
            .map(|i| Image {
                id: format!("{i:03}"),
                captured_at: None,
                position: Some((
                    11.0 + f64::from(i % 10) * 0.01,
                    44.0 + f64::from(i / 10) * 0.01,
                )),
                position_computed: true,
                heading: None,
                heading_computed: false,
                is_pano: false,
                quality_score: None,
                sequence: None,
                creator: None,
                picture_url: None,
                fields: Map::new(),
            })
            .collect();
        let picked = spread(many.clone(), 4);
        assert_eq!(picked.len(), 4);
        // One in each quarter of the grid, not the first four.
        let quarters: BTreeSet<(bool, bool)> = picked
            .iter()
            .map(|i| {
                let (lon, lat) = i.position.unwrap();
                (lon >= 11.05, lat >= 44.05)
            })
            .collect();
        assert_eq!(quarters.len(), 4);
        assert_eq!(spread(many, 1000).len(), 100);
    }

    #[test]
    fn a_photo_says_what_a_frame_says_and_credits_its_author() {
        let images = images();
        let a = by_id(&images, "1001");
        let view = crate::rectify::View {
            heading: 90.5,
            pitch: 0.0,
            fov: 52.3,
            width: 2048,
            height: 1536,
        };
        let picture = Picture {
            file: PICTURE_FILE.into(),
            width: 2048,
            height: 1536,
            view: Some(view),
        };
        let done = Rectification::Done {
            model: crate::rectify::Model::Perspective,
            levelled: true,
        };
        let m = metadata(a, &[picture], &done);
        assert_eq!(m["source"], "mapillary");
        assert_eq!(m["captured_at"], "2023-05-01T10:00:00Z");
        assert_eq!(m["photos"][0]["file"], PICTURE_FILE);
        assert_eq!(m["photos"][0]["years"], json!([2023]));
        assert_eq!(m["photos"][0]["heading"], 90.5);
        assert_eq!(m["photos"][0]["fov"], 52.3);
        assert_eq!(m["rectified"]["model"], "perspective");
        assert_eq!(m["rectified"]["levelled"], true);
        let kept = metadata(a, &[], &Rectification::Not("no lens".into()));
        assert_eq!(kept["rectified"], json!({"done": false, "why": "no lens"}));
        assert_eq!(view_file(90.0), "foto-090.jpg");
        assert_eq!(view_file(359.6), "foto-000.jpg");
        assert_eq!(m["position_from"], "computed");
        assert_eq!(m["license"], LICENSE);
        assert_eq!(m["mapillary"]["camera_type"], "perspective");
        assert!(m.to_string().find("example.org").is_none());

        let feature = index_feature(a, Some("1001"));
        assert_eq!(
            feature["geometry"]["coordinates"],
            json!([11.30005, 44.50005])
        );
        assert_eq!(feature["properties"]["folder"], "1001");
        let text = feature_collection(vec![feature]);
        assert!(text.contains("FeatureCollection"));

        let credits = attribution(&images);
        assert!(credits.contains("CC BY-SA 4.0"));
        assert!(credits.contains("alice (3)"));
        assert!(credits.contains("(unknown) (1)"));
    }
}
