//! Where a raster is on the earth: its world file and its `.prj`.
//!
//! A world file (`photo.jgw` beside `photo.jpg`, as [`crate::orthophoto`]
//! writes one) is six numbers, an affine from the raster's pixels to a
//! coordinate system's x and y ([`WorldFile`]); it does not say which
//! system. The `.prj` beside it does: the coordinate system as WKT, as GDAL,
//! QGIS and ArcGIS write it ([`Crs::from_wkt`]). Together they place every
//! pixel on the earth ([`RasterPlace`]), which is what drawing OpenStreetMap
//! over a photo wants ([`crate::osm_classes`]).
//!
//! Only the coordinate systems this crate can project are read: longitude
//! and latitude, Web Mercator and UTM, on WGS 84 or a datum of the same
//! ellipsoid (ETRS89, RDN2008: GRS 1980, taken as WGS 84, under a metre
//! apart). A `.prj` is read by what it says rather than by its name: an EPSG
//! code of the whole system where it gives one that is known, else its
//! ellipsoid, projection method and parameters (a Transverse Mercator of
//! scale 0.9996 at a zone's central meridian, 500 km false easting, is UTM
//! whatever it is called). Anything else is refused, saying what was read.

use std::path::{Path, PathBuf};

use crate::mot::lat_lon;
use crate::orthophoto::web_mercator;
use crate::osm::BBox;
use crate::osm_convert::{utm, utm_inverse};

/// Metres of a degree of latitude, and of longitude at the equator: what a
/// small distance in degrees is on the ground, near enough for the size of
/// a pixel.
const METRES_PER_DEGREE: f64 = 111_319.49;

/// UTM's false northing south of the equator.
const SOUTH_FALSE_NORTHING: f64 = 10_000_000.0;

/// A coordinate system a raster can be in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Crs {
    /// Longitude and latitude, in degrees (EPSG:4326).
    LonLat,
    /// Web Mercator, in metres (EPSG:3857).
    WebMercator,
    /// UTM, in metres: its zone (1–60) and whether it is the southern
    /// hemisphere's grid.
    Utm {
        /// The zone, 1–60.
        zone: u32,
        /// The southern hemisphere's grid (10 000 km false northing).
        south: bool,
    },
}

impl Crs {
    /// The system of an EPSG code, where it is one this module projects.
    pub fn from_epsg(code: i64) -> Option<Crs> {
        let utm = |zone: i64, south: bool| Crs::Utm {
            zone: zone as u32,
            south,
        };
        Some(match code {
            // WGS 84, ETRS89, RDN2008: longitude and latitude.
            4326 | 4258 | 6706 => Crs::LonLat,
            3857 | 3785 | 900913 | 102100 | 102113 => Crs::WebMercator,
            32601..=32660 => utm(code - 32600, false),
            32701..=32760 => utm(code - 32700, true),
            // ETRS89 / UTM zones 28N–38N.
            25828..=25838 => utm(code - 25800, false),
            // ETRS89 / UTM zones 28N–37N with northing first.
            3040..=3049 => utm(code - 3040 + 28, false),
            // RDN2008 / UTM zones 32N–34N, northing first and not.
            6707..=6709 => utm(code - 6707 + 32, false),
            7791..=7793 => utm(code - 7791 + 32, false),
            _ => return None,
        })
    }

    /// The system a `.prj`'s WKT describes (see the module).
    pub fn from_wkt(text: &str) -> Result<Crs, String> {
        let root = parse_wkt(text)?;
        let root = match root.key().as_str() {
            "compdcs" | "compoundcrs" => root
                .nodes()
                .find(|n| is_crs(n))
                .ok_or("a compound system with no horizontal one")?,
            "boundcrs" => root
                .node("sourcecrs")
                .and_then(|s| s.nodes().find(|n| is_crs(n)))
                .ok_or("a bound system with no source system")?,
            _ => &root,
        };
        if let Some(crs) = root.epsg().and_then(Crs::from_epsg) {
            return Ok(crs);
        }
        let what = root.key();
        match what.as_str() {
            "projcs" | "projcrs" | "projectedcrs" => projected(root),
            "geogcs" | "geogcrs" | "geodcrs" | "geographiccrs" | "geodeticcrs" => {
                match ellipsoid(root) {
                    Some(Ellipsoid::Wgs84) => Ok(Crs::LonLat),
                    Some(Ellipsoid::Sphere) => {
                        Err("longitude and latitude on a sphere is not read".into())
                    }
                    None => Err(format!(
                        "longitude and latitude on {}, not on WGS 84's or GRS 1980's ellipsoid",
                        root.name().unwrap_or("an unnamed datum")
                    )),
                }
            }
            "geoccs" => Err("geocentric coordinates are not a map's".into()),
            _ => Err(format!("{} is not a coordinate system", root.keyword)),
        }
    }

    /// `(x, y)` in this system to `(lon, lat)` in degrees.
    pub fn to_lon_lat(self, (x, y): (f64, f64)) -> (f64, f64) {
        match self {
            Crs::LonLat => (x, y),
            Crs::WebMercator => {
                let (lat, lon) = lat_lon(x, y);
                (lon, lat)
            }
            Crs::Utm { zone, south } => {
                let northing = if south { y - SOUTH_FALSE_NORTHING } else { y };
                utm_inverse(zone, (x, northing))
            }
        }
    }

    /// `(lon, lat)` in degrees to `(x, y)` in this system.
    pub fn from_lon_lat(self, (lon, lat): (f64, f64)) -> (f64, f64) {
        match self {
            Crs::LonLat => (lon, lat),
            Crs::WebMercator => web_mercator(lat, lon),
            Crs::Utm { zone, south } => {
                let (e, n) = utm(zone, (lon, lat));
                (e, if south { n + SOUTH_FALSE_NORTHING } else { n })
            }
        }
    }

    /// Its EPSG code, on WGS 84.
    pub fn epsg(self) -> i64 {
        match self {
            Crs::LonLat => 4326,
            Crs::WebMercator => 3857,
            Crs::Utm { zone, south } => i64::from(zone) + if south { 32700 } else { 32600 },
        }
    }

    /// It as WKT, as GDAL writes a `.prj`: on WGS 84, with its EPSG code.
    pub fn to_wkt(self) -> String {
        const GEOGCS: &str = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]"#;
        let code = self.epsg();
        match self {
            Crs::LonLat => format!(r#"{GEOGCS},AUTHORITY["EPSG","{code}"]]"#),
            Crs::WebMercator => format!(
                r#"PROJCS["WGS 84 / Pseudo-Mercator",{GEOGCS},AUTHORITY["EPSG","4326"]],PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH],EXTENSION["PROJ4","+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs"],AUTHORITY["EPSG","{code}"]]"#
            ),
            Crs::Utm { zone, south } => format!(
                r#"PROJCS["WGS 84 / UTM zone {zone}{hemisphere}",{GEOGCS},AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",{meridian}],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",{northing}],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","{code}"]]"#,
                hemisphere = if south { "S" } else { "N" },
                meridian = 6 * i64::from(zone) - 183,
                northing = if south { 10_000_000 } else { 0 },
            ),
        }
    }

    /// What it is, for a message.
    pub fn describe(self) -> String {
        match self {
            Crs::LonLat => "longitude and latitude".into(),
            Crs::WebMercator => "Web Mercator".into(),
            Crs::Utm { zone, south } => {
                format!("UTM zone {zone}{}", if south { "S" } else { "N" })
            }
        }
    }
}

/// A raster's world file: `x = a·col + b·row + c`, `y = d·col + e·row + f`,
/// `(col, row)` a pixel's middle counted from the first's (so the first
/// pixel's middle is `(c, f)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldFile {
    /// x across a column.
    pub a: f64,
    /// y across a column.
    pub d: f64,
    /// x down a row.
    pub b: f64,
    /// y down a row.
    pub e: f64,
    /// x of the first pixel's middle.
    pub c: f64,
    /// y of the first pixel's middle.
    pub f: f64,
}

impl WorldFile {
    /// A world file's text: six numbers, in the order `a d b e c f`. `None`
    /// where it is not, or where its pixels have no area.
    pub fn parse(text: &str) -> Option<WorldFile> {
        let values: Vec<f64> = text
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .ok()?;
        let [a, d, b, e, c, f] = values[..] else {
            return None;
        };
        let world = WorldFile { a, d, b, e, c, f };
        (values.iter().all(|v| v.is_finite()) && world.det().abs() > 0.0).then_some(world)
    }

    fn det(&self) -> f64 {
        self.a * self.e - self.b * self.d
    }

    /// The point `(px, py)` of the raster, in pixels from its top left
    /// corner (a pixel's middle at `+ 0.5`), in the world file's system.
    pub fn to_world(&self, (px, py): (f64, f64)) -> (f64, f64) {
        let (col, row) = (px - 0.5, py - 0.5);
        (
            self.a * col + self.b * row + self.c,
            self.d * col + self.e * row + self.f,
        )
    }

    /// [`WorldFile::to_world`] the other way.
    pub fn to_pixel(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let (dx, dy) = (x - self.c, y - self.f);
        let det = self.det();
        let col = (self.e * dx - self.b * dy) / det;
        let row = (self.a * dy - self.d * dx) / det;
        (col + 0.5, row + 0.5)
    }
}

/// The `.prj` beside a raster: `photo.prj` for `photo.jpg`.
pub fn prj_of(raster: &Path) -> PathBuf {
    raster.with_extension("prj")
}

/// A raster placed on the earth: its world file and the system it is in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterPlace {
    /// Where its pixels are in `crs`.
    pub world: WorldFile,
    /// What the world file's numbers are in.
    pub crs: Crs,
}

impl RasterPlace {
    /// The world file at `world` and the `.prj` at `prj`, read: an error
    /// naming the file which cannot be read, or says what is not read.
    pub fn read(world: &Path, prj: &Path) -> Result<RasterPlace, String> {
        let text = std::fs::read_to_string(world)
            .map_err(|e| format!("cannot read {}: {e}", world.display()))?;
        let world_file = WorldFile::parse(&text).ok_or_else(|| {
            format!(
                "{} is not a world file: six numbers, its pixels of some size",
                world.display()
            )
        })?;
        let text = std::fs::read_to_string(prj)
            .map_err(|e| format!("cannot read {}: {e}", prj.display()))?;
        let crs = Crs::from_wkt(&text).map_err(|e| format!("{}: {e}", prj.display()))?;
        Ok(RasterPlace {
            world: world_file,
            crs,
        })
    }

    /// The point `(px, py)` of the raster (pixels from its top left
    /// corner) as `(lon, lat)` in degrees.
    pub fn lon_lat(&self, point: (f64, f64)) -> (f64, f64) {
        self.crs.to_lon_lat(self.world.to_world(point))
    }

    /// `(lon, lat)` as a point of the raster: [`RasterPlace::lon_lat`] the
    /// other way.
    pub fn pixel(&self, lon: f64, lat: f64) -> (f64, f64) {
        self.world.to_pixel(self.crs.from_lon_lat((lon, lat)))
    }

    /// How many metres of ground a pixel is, at the middle of a raster of
    /// `width` × `height` pixels: the mean of its two sides.
    pub fn pixel_m(&self, width: u32, height: u32) -> f64 {
        let middle = (f64::from(width) / 2.0, f64::from(height) / 2.0);
        let ground = |(lon, lat): (f64, f64), (lon1, lat1): (f64, f64)| {
            let east = (lon1 - lon) * lat.to_radians().cos();
            (east.hypot(lat1 - lat)) * METRES_PER_DEGREE
        };
        let here = self.lon_lat(middle);
        let across = ground(here, self.lon_lat((middle.0 + 1.0, middle.1)));
        let down = ground(here, self.lon_lat((middle.0, middle.1 + 1.0)));
        (across + down) / 2.0
    }

    /// The box in degrees round a raster of `width` × `height` pixels,
    /// `margin_m` metres more on every side.
    pub fn bbox(&self, width: u32, height: u32, margin_m: f64) -> BBox {
        let (w, h) = (f64::from(width), f64::from(height));
        let mut b = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        // The corners and the middles of the sides: a projected raster's
        // edges are not straight in degrees.
        for &(x, y) in &[
            (0.0, 0.0),
            (w / 2.0, 0.0),
            (w, 0.0),
            (w, h / 2.0),
            (w, h),
            (w / 2.0, h),
            (0.0, h),
            (0.0, h / 2.0),
        ] {
            let (lon, lat) = self.lon_lat((x, y));
            b = [b[0].min(lon), b[1].min(lat), b[2].max(lon), b[3].max(lat)];
        }
        let dlat = margin_m / METRES_PER_DEGREE;
        let middle = (b[1] + b[3]) / 2.0;
        let dlon = dlat / middle.to_radians().cos().max(1e-6);
        BBox {
            min_lon: b[0] - dlon,
            min_lat: b[1] - dlat,
            max_lon: b[2] + dlon,
            max_lat: b[3] + dlat,
        }
    }
}

/// A projected system: its ellipsoid, method and parameters.
fn projected(root: &Node) -> Result<Crs, String> {
    let name = root.name().unwrap_or("an unnamed system").to_string();
    let method = root
        .find("projection")
        .or_else(|| root.find("method"))
        .and_then(Node::name)
        .ok_or_else(|| format!("{name} says no projection"))?;
    let method_key = squash(method);
    let parameter = |names: &[&str]| -> Option<f64> {
        let mut found = None;
        root.walk(&mut |n| {
            if found.is_none() && n.key() == "parameter" {
                if let (Some(k), Some(v)) = (n.name(), n.number(1)) {
                    if names.contains(&squash(k).as_str()) {
                        found = Some(v);
                    }
                }
            }
        });
        found
    };
    let false_easting = parameter(&["falseeasting"]).unwrap_or(0.0);
    let false_northing = parameter(&["falsenorthing"]).unwrap_or(0.0);
    let central = parameter(&[
        "centralmeridian",
        "longitudeofnaturalorigin",
        "longitudeoforigin",
        "longitudeofcenter",
    ])
    .unwrap_or(0.0);
    let origin = parameter(&["latitudeoforigin", "latitudeofnaturalorigin"]).unwrap_or(0.0);
    let scale = parameter(&["scalefactor", "scalefactoratnaturalorigin"]).unwrap_or(1.0);
    if let Some(factor) = linear_unit(root) {
        if (factor - 1.0).abs() > 1e-9 {
            return Err(format!(
                "{name} is in units of {factor} m, and only metres are read"
            ));
        }
    }
    let ellipsoid = ellipsoid(root);
    let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
    match method_key.as_str() {
        "transversemercator" => {
            if ellipsoid != Some(Ellipsoid::Wgs84) {
                return Err(format!(
                    "{name} is a Transverse Mercator on another ellipsoid than WGS 84's or GRS \
                     1980's: not read"
                ));
            }
            let zone = (central + 183.0) / 6.0;
            let utm_like = near(scale, 0.9996)
                && near(origin, 0.0)
                && near(false_easting, 500_000.0)
                && (near(false_northing, 0.0) || near(false_northing, SOUTH_FALSE_NORTHING))
                && near(zone, zone.round())
                && (1.0..=60.0).contains(&zone.round());
            if !utm_like {
                return Err(format!(
                    "{name} is a Transverse Mercator but not UTM (central meridian {central}°, \
                     scale {scale}, false easting {false_easting} m, false northing \
                     {false_northing} m): only UTM is read"
                ));
            }
            Ok(Crs::Utm {
                zone: zone.round() as u32,
                south: near(false_northing, SOUTH_FALSE_NORTHING),
            })
        }
        "mercatorauxiliarysphere"
        | "popularvisualisationpseudomercator"
        | "popularvisualizationpseudomercator"
        | "mercator1sp"
        | "mercator"
        | "mercatorvarianta" => {
            let web = method_key.contains("auxiliary")
                || method_key.contains("popular")
                || ellipsoid == Some(Ellipsoid::Sphere);
            if web && near(false_easting, 0.0) && near(false_northing, 0.0) && near(central, 0.0) {
                Ok(Crs::WebMercator)
            } else {
                Err(format!(
                    "{name} is a Mercator projection, but not Web Mercator: not read"
                ))
            }
        }
        _ => Err(format!(
            "{name} is projected by {method}, which is not read: only longitude and latitude, \
             Web Mercator and UTM are"
        )),
    }
}

/// The ellipsoids told apart.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ellipsoid {
    /// WGS 84's, or GRS 1980's (a metre apart at most).
    Wgs84,
    /// A sphere of WGS 84's semi-major axis: Web Mercator's.
    Sphere,
}

/// The ellipsoid of a system, where it is one told apart.
fn ellipsoid(root: &Node) -> Option<Ellipsoid> {
    let node = root.find("spheroid").or_else(|| root.find("ellipsoid"))?;
    let (a, inverse_flattening) = (node.number(1)?, node.number(2)?);
    if (a - 6_378_137.0).abs() > 1.0 {
        return None;
    }
    if inverse_flattening == 0.0 {
        Some(Ellipsoid::Sphere)
    } else if (inverse_flattening - 298.257).abs() < 0.01 {
        Some(Ellipsoid::Wgs84)
    } else {
        None
    }
}

/// The factor of a projected system's linear unit to the metre, where it
/// says one: WKT 1's `UNIT` of the system, WKT 2's `LENGTHUNIT` of it or of
/// its axes.
fn linear_unit(root: &Node) -> Option<f64> {
    root.nodes()
        .find(|n| matches!(n.key().as_str(), "unit" | "lengthunit"))
        .or_else(|| {
            root.nodes()
                .filter(|n| n.key() == "axis")
                .find_map(|axis| axis.node("lengthunit"))
        })
        .and_then(|unit| unit.number(1))
}

/// Whether a node is a coordinate system of its own.
fn is_crs(n: &Node) -> bool {
    matches!(
        n.key().as_str(),
        "projcs"
            | "projcrs"
            | "projectedcrs"
            | "geogcs"
            | "geogcrs"
            | "geodcrs"
            | "geographiccrs"
            | "geodeticcrs"
    )
}

/// A name, lower case, without spaces, underscores or anything but letters
/// and digits.
fn squash(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// A WKT node: `KEYWORD[value, …]`.
#[derive(Debug)]
struct Node {
    keyword: String,
    values: Vec<Value>,
}

#[derive(Debug)]
enum Value {
    Text(String),
    Number(f64),
    /// A bare word, as `EAST` in `AXIS["x", EAST]`.
    Word(#[allow(dead_code)] String),
    Node(Node),
}

impl Node {
    fn key(&self) -> String {
        self.keyword.to_ascii_lowercase()
    }

    /// Its first value, where it is a text: what it is called.
    fn name(&self) -> Option<&str> {
        match self.values.first()? {
            Value::Text(t) => Some(t),
            _ => None,
        }
    }

    /// Its `i`-th value, where it is a number (or a text of one).
    fn number(&self, i: usize) -> Option<f64> {
        match self.values.get(i)? {
            Value::Number(v) => Some(*v),
            Value::Text(t) => t.trim().parse().ok(),
            _ => None,
        }
    }

    /// The nodes among its values.
    fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.values.iter().filter_map(|v| match v {
            Value::Node(n) => Some(n),
            _ => None,
        })
    }

    /// Its own node of `key`.
    fn node(&self, key: &str) -> Option<&Node> {
        self.nodes().find(|n| n.key() == key)
    }

    /// The first node of `key` at any depth, itself left out, breadth
    /// first: a system's own before those of the system it is based on.
    fn find(&self, key: &str) -> Option<&Node> {
        let mut level: Vec<&Node> = self.nodes().collect();
        while !level.is_empty() {
            if let Some(n) = level.iter().find(|n| n.key() == key) {
                return Some(n);
            }
            level = level.iter().flat_map(|n| n.nodes()).collect();
        }
        None
    }

    /// Every node under it, depth first.
    fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Node)) {
        for n in self.nodes() {
            f(n);
            n.walk(f);
        }
    }

    /// The EPSG code of the system itself: its own `AUTHORITY["EPSG", "n"]`
    /// (WKT 1) or `ID["EPSG", n]` (WKT 2).
    fn epsg(&self) -> Option<i64> {
        self.nodes()
            .filter(|n| matches!(n.key().as_str(), "authority" | "id"))
            .find(|n| n.name().is_some_and(|a| a.eq_ignore_ascii_case("epsg")))
            .and_then(|n| n.number(1))
            .filter(|v| v.fract() == 0.0)
            .map(|v| v as i64)
    }
}

/// A WKT text (1 or 2, brackets or parentheses) as its tree.
fn parse_wkt(text: &str) -> Result<Node, String> {
    let chars: Vec<char> = text.trim_start_matches('\u{feff}').chars().collect();
    let mut at = 0;
    let node = parse_node(&chars, &mut at)?;
    skip_space(&chars, &mut at);
    if at < chars.len() {
        return Err("not WKT: something after the coordinate system".into());
    }
    Ok(node)
}

fn skip_space(chars: &[char], at: &mut usize) {
    while *at < chars.len() && chars[*at].is_whitespace() {
        *at += 1;
    }
}

fn word(chars: &[char], at: &mut usize) -> String {
    let start = *at;
    while *at < chars.len() && (chars[*at].is_ascii_alphanumeric() || chars[*at] == '_') {
        *at += 1;
    }
    chars[start..*at].iter().collect()
}

fn parse_node(chars: &[char], at: &mut usize) -> Result<Node, String> {
    skip_space(chars, at);
    let keyword = word(chars, at);
    if keyword.is_empty() {
        return Err("not WKT: no keyword where a coordinate system begins".into());
    }
    skip_space(chars, at);
    let close = match chars.get(*at) {
        Some('[') => ']',
        Some('(') => ')',
        _ => return Err(format!("not WKT: {keyword} is not followed by a bracket")),
    };
    *at += 1;
    let mut values = Vec::new();
    loop {
        skip_space(chars, at);
        match chars.get(*at) {
            None => return Err(format!("not WKT: {keyword}'s bracket is never closed")),
            Some(&c) if c == close => {
                *at += 1;
                break;
            }
            Some(',') => {
                *at += 1;
                continue;
            }
            Some('"') => {
                *at += 1;
                let mut text = String::new();
                loop {
                    match chars.get(*at) {
                        None => return Err("not WKT: a quotation never closed".into()),
                        Some('"') if chars.get(*at + 1) == Some(&'"') => {
                            text.push('"');
                            *at += 2;
                        }
                        Some('"') => {
                            *at += 1;
                            break;
                        }
                        Some(&c) => {
                            text.push(c);
                            *at += 1;
                        }
                    }
                }
                values.push(Value::Text(text));
            }
            Some(&c) if c.is_ascii_digit() || c == '-' || c == '+' || c == '.' => {
                let start = *at;
                *at += 1;
                while *at < chars.len()
                    && (chars[*at].is_ascii_digit()
                        || matches!(chars[*at], '.' | 'e' | 'E' | '-' | '+'))
                {
                    *at += 1;
                }
                let text: String = chars[start..*at].iter().collect();
                let value = text
                    .parse()
                    .map_err(|_| format!("not WKT: {text} is not a number"))?;
                values.push(Value::Number(value));
            }
            Some(&c) if c.is_ascii_alphabetic() => {
                let start = *at;
                let name = word(chars, at);
                skip_space(chars, at);
                if matches!(chars.get(*at), Some('[') | Some('(')) {
                    *at = start;
                    values.push(Value::Node(parse_node(chars, at)?));
                } else {
                    values.push(Value::Word(name));
                }
            }
            Some(&c) => return Err(format!("not WKT: {c:?} inside {keyword}")),
        }
    }
    Ok(Node { keyword, values })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UTM 32N as ArcGIS and QGIS write a `.prj` (ESRI WKT, no EPSG code).
    const ESRI_UTM32: &str = r#"PROJCS["WGS_1984_UTM_Zone_32N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",9.0],PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]"#;

    /// RDN2008 / UTM 32N, Italy's regional orthophotos, as GDAL writes it.
    const RDN2008_UTM32: &str = r#"PROJCS["RDN2008 / UTM zone 32N",GEOGCS["RDN2008",DATUM["Rete_Dinamica_Nazionale_2008",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",9],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]"#;

    /// Web Mercator, as ArcGIS writes it.
    const ESRI_WEB_MERCATOR: &str = r#"PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mercator_Auxiliary_Sphere"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],PARAMETER["Standard_Parallel_1",0.0],PARAMETER["Auxiliary_Sphere_Type",0.0],UNIT["Meter",1.0]]"#;

    /// WKT 2, with its EPSG code.
    const WKT2_UTM33S: &str = r#"PROJCRS["WGS 84 / UTM zone 33S",
        BASEGEOGCRS["WGS 84", DATUM["World Geodetic System 1984",
            ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
            PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],
        CONVERSION["UTM zone 33S", METHOD["Transverse Mercator",ID["EPSG",9807]],
            PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],
            PARAMETER["Longitude of natural origin",15,ANGLEUNIT["degree",0.0174532925199433]],
            PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],
            PARAMETER["False easting",500000,LENGTHUNIT["metre",1]],
            PARAMETER["False northing",10000000,LENGTHUNIT["metre",1]]],
        CS[Cartesian,2],
            AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],
            AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],
        ID["EPSG",32733]]"#;

    #[test]
    fn a_prj_is_read_by_what_it_says() {
        let utm32 = Crs::Utm {
            zone: 32,
            south: false,
        };
        assert_eq!(Crs::from_wkt(ESRI_UTM32).unwrap(), utm32);
        assert_eq!(Crs::from_wkt(RDN2008_UTM32).unwrap(), utm32);
        assert_eq!(Crs::from_wkt(ESRI_WEB_MERCATOR).unwrap(), Crs::WebMercator);
        assert_eq!(
            Crs::from_wkt(WKT2_UTM33S).unwrap(),
            Crs::Utm {
                zone: 33,
                south: true
            }
        );
        // The same without its code: by its parameters.
        let without = WKT2_UTM33S.replace(",\n        ID[\"EPSG\",32733]", "");
        assert!(!without.contains("32733"));
        assert_eq!(
            Crs::from_wkt(&without).unwrap(),
            Crs::Utm {
                zone: 33,
                south: true
            }
        );
        let geographic = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#;
        assert_eq!(Crs::from_wkt(geographic).unwrap(), Crs::LonLat);
    }

    #[test]
    fn a_prj_of_a_system_not_projected_here_says_what_it_is() {
        // Monte Mario / Gauss-Boaga: Transverse Mercator, but not UTM.
        let gauss_boaga = r#"PROJCS["Monte Mario / Italy zone 1",GEOGCS["Monte Mario",DATUM["Monte_Mario",SPHEROID["International 1924",6378388,297]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",9],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",1500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
        let e = Crs::from_wkt(gauss_boaga).unwrap_err();
        assert!(e.contains("Monte Mario"), "{e}");
        let lambert = ESRI_UTM32.replace("Transverse_Mercator", "Lambert_Conformal_Conic");
        assert!(Crs::from_wkt(&lambert)
            .unwrap_err()
            .contains("Lambert_Conformal_Conic"));
        let feet = ESRI_UTM32.replace("UNIT[\"Meter\",1.0]", "UNIT[\"Foot_US\",0.3048006096]");
        assert!(Crs::from_wkt(&feet).unwrap_err().contains("only metres"));
        assert!(Crs::from_wkt("not a prj").is_err());
        assert!(Crs::from_wkt("PROJCS[\"x\"").is_err());
    }

    #[test]
    fn what_a_prj_is_written_as_is_read_back() {
        for crs in [
            Crs::LonLat,
            Crs::WebMercator,
            Crs::Utm {
                zone: 32,
                south: false,
            },
            Crs::Utm {
                zone: 19,
                south: true,
            },
        ] {
            let wkt = crs.to_wkt();
            assert_eq!(Crs::from_wkt(&wkt).unwrap(), crs, "{wkt}");
            // And by its parameters alone, its codes taken out.
            let bare = wkt.replace(&format!(r#",AUTHORITY["EPSG","{}"]"#, crs.epsg()), "");
            if crs != Crs::WebMercator {
                assert_eq!(Crs::from_wkt(&bare).unwrap(), crs, "{bare}");
            }
        }
    }

    #[test]
    fn a_world_file_goes_both_ways_turned_too() {
        let north_up = WorldFile::parse("0.5\n0\n0\n-0.5\n686000.25\n4931000.75\n").unwrap();
        // The first pixel's middle is (c, f); its top left corner half a
        // pixel off.
        assert_eq!(north_up.to_world((0.5, 0.5)), (686000.25, 4931000.75));
        assert_eq!(north_up.to_world((0.0, 0.0)), (686000.0, 4931001.0));
        let turned = WorldFile::parse("0.4 0.3 0.3 -0.4 1000 2000").unwrap();
        for p in [(0.0, 0.0), (10.5, 3.25), (512.0, 300.0)] {
            let back = turned.to_pixel(turned.to_world(p));
            assert!((back.0 - p.0).abs() < 1e-9 && (back.1 - p.1).abs() < 1e-9);
        }
        assert!(WorldFile::parse("1 0 0 0 5 5").is_none());
        assert!(WorldFile::parse("1 0 0 -1 5").is_none());
    }

    #[test]
    fn a_photo_in_utm_is_placed_on_the_earth() {
        // Frame 00001 of the photo dataset: its middle in UTM 32N.
        let (e, n) = (686_846.246_304_907_8, 4_930_166.866_797_387);
        let place = RasterPlace {
            world: WorldFile {
                a: 0.5,
                d: 0.0,
                b: 0.0,
                e: -0.5,
                c: e - 256.0 * 0.5 + 0.25,
                f: n + 256.0 * 0.5 - 0.25,
            },
            crs: Crs::Utm {
                zone: 32,
                south: false,
            },
        };
        let (lon, lat) = place.lon_lat((256.0, 256.0));
        assert!((lon - 11.350_346_890_577_786).abs() < 1e-8, "{lon}");
        assert!((lat - 44.500_637_136_507_75).abs() < 1e-8, "{lat}");
        let (x, y) = place.pixel(lon, lat);
        assert!(
            (x - 256.0).abs() < 1e-3 && (y - 256.0).abs() < 1e-3,
            "{x} {y}"
        );
        // Half a metre on the ground, within UTM's scale.
        assert!((place.pixel_m(512, 512) - 0.5).abs() < 0.002);
        let b = place.bbox(512, 512, 50.0);
        assert!(b.min_lon < lon && lon < b.max_lon && b.min_lat < lat && lat < b.max_lat);
        // 256 m and 50 m more on each side: about 356 m across.
        let across = (b.max_lat - b.min_lat) * METRES_PER_DEGREE;
        assert!((350.0..370.0).contains(&across), "{across}");
    }

    #[test]
    fn every_system_goes_to_the_earth_and_back() {
        let point = (11.35, 44.5);
        for crs in [
            Crs::LonLat,
            Crs::WebMercator,
            Crs::Utm {
                zone: 32,
                south: false,
            },
        ] {
            let (lon, lat) = crs.to_lon_lat(crs.from_lon_lat(point));
            // Within a centimetre.
            assert!(
                (lon - point.0).abs() < 1e-7 && (lat - point.1).abs() < 1e-7,
                "{crs:?}: {lon} {lat}"
            );
        }
        let south = Crs::Utm {
            zone: 33,
            south: true,
        };
        let (e, n) = south.from_lon_lat((15.0, -10.0));
        assert!((e - 500_000.0).abs() < 1e-6 && n > 8_000_000.0);
        let (lon, lat) = south.to_lon_lat((e, n));
        assert!((lon - 15.0).abs() < 1e-7 && (lat + 10.0).abs() < 1e-7);
        assert_eq!(Crs::from_epsg(25832), Crs::from_epsg(32632));
        assert_eq!(Crs::from_epsg(6707), Crs::from_epsg(32632));
        assert_eq!(Crs::from_epsg(2056), None);
    }
}
