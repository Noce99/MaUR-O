//! OpenStreetMap drawn in the classes of a dataset: each pixel the class of
//! the OpenStreetMap feature on top there, one byte a pixel.
//!
//! This is how CluMaIn drew `osm-classi.png` beside each frame of the photo
//! datasets (`CluMaIn/src/server/dataset/osm.rs`), moved here so that the
//! photo network reads at inference what it was trained on, drawn by the
//! same code. It has to stay pixel for pixel what the datasets have; the
//! ignored test `the_dataset_s_frames_are_drawn_again_to_the_pixel` checks
//! that against a dataset whose cells are at hand.
//!
//! Each feature is what `mauro osm` draws it as in the classes' standard
//! ([`OrienteeringStyle`]: an area of a closed way or a multipolygon, a
//! line, or a strip as wide as the street), by one of its rules
//! ([`crate::osm_orienteering::OSM_RULES`]), and takes the class that rule is
//! in (`classes.json`: each class's `osm`). An area whose rule is in no class
//! is drawn too, as [`BACKGROUND`], over what lies under it; a line of no
//! class and the points are left out. What lies on top is decided by the
//! order of the colours of the symbols the features are drawn with
//! ([`SymbolTable`]), lines are as wide as their symbols on the ground at the
//! scale of the standard's reference map, and nothing is antialiased.
//!
//! Where the pixels are on the earth is the caller's: [`OsmClasses::draw`]
//! takes a function from longitude and latitude to the canvas, so the same
//! drawing serves a dataset's turned Web Mercator frames and a north-up
//! photo in any CRS.

use std::collections::{HashMap, HashSet};

use tiny_skia::{FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::mot_symbols::{SymbolKind, SymbolTable};
use crate::osm::{BBox, OsmData, Tags};
use crate::osm_orienteering::{OrienteeringStyle, Standard, OSM_RULES};
use crate::xml_reader::read_xml_map_str;

/// The value of a pixel where OpenStreetMap has nothing of any class.
pub const BACKGROUND: u8 = 0;

/// The side of a cell of the grid of degrees the datasets keep their
/// OpenStreetMap data in ([`cells_of`]): about a kilometre.
pub const CELL_DEG: f64 = 0.01;

/// A cell of the grid of degrees: `(column, row)`, its west and south edges
/// at `column * CELL_DEG` and `row * CELL_DEG`; its data is kept as
/// `<column>_<row>.osm`.
pub type Cell = (i32, i32);

/// The cells the box `[west, south, east, north]` (degrees) reaches into,
/// south to north and, in each row, west to east: the order a frame's cells
/// are drawn in.
pub fn cells_of(b: [f64; 4]) -> Vec<Cell> {
    let col = |lon: f64| (lon / CELL_DEG).floor() as i32;
    let row = |lat: f64| (lat / CELL_DEG).floor() as i32;
    let mut out = Vec::new();
    for r in row(b[1])..=row(b[3]) {
        for c in col(b[0])..=col(b[2]) {
            out.push((c, r));
        }
    }
    out
}

/// The box of a cell.
pub fn bbox_of((c, r): Cell) -> BBox {
    BBox {
        min_lon: f64::from(c) * CELL_DEG,
        min_lat: f64::from(r) * CELL_DEG,
        max_lon: f64::from(c + 1) * CELL_DEG,
        max_lat: f64::from(r + 1) * CELL_DEG,
    }
}

/// Where a point `(lon, lat)` falls on the canvas, in pixels from its top
/// left corner (a pixel's middle at `+ 0.5`).
pub type Place<'a> = &'a dyn Fn(f64, f64) -> (f64, f64);

/// A point `(lon, lat)` on the canvas, as tiny-skia takes it.
type Pixel<'a> = &'a dyn Fn(&(f64, f64)) -> (f32, f32);

/// How to draw OpenStreetMap in a set of classes.
pub struct OsmClasses {
    style: OrienteeringStyle,
    table: SymbolTable,
    /// Metres of ground a millimetre of the symbols' paper is.
    ground_per_mm: f64,
    /// The class of each rule, by its id.
    class_of: HashMap<String, u8>,
}

impl OsmClasses {
    /// The classes `osm[i]` lists the rules of (`osm[0]`, the background's,
    /// is left out), of the symbol set named `symbol_set` ("ISSprOM
    /// 2019-2"). An error for a set OpenStreetMap is not drawn in, a rule
    /// there is not, one in two classes, or no rules at all.
    pub fn new(symbol_set: &str, osm: &[Vec<String>]) -> Result<OsmClasses, String> {
        let standard = [Standard::Issprom, Standard::Isom]
            .into_iter()
            .find(|s| s.name() == symbol_set)
            .ok_or_else(|| format!("OpenStreetMap is not drawn in {symbol_set}"))?;
        let mut class_of = HashMap::new();
        for (class, rules) in osm.iter().enumerate().skip(1) {
            let value = u8::try_from(class).map_err(|_| format!("class {class} is too many"))?;
            for id in rules {
                if !OSM_RULES.iter().any(|r| r.id == id) {
                    return Err(format!(
                        "class {class}: there is no OpenStreetMap rule {id}"
                    ));
                }
                if class_of.insert(id.clone(), value).is_some() {
                    return Err(format!("the OpenStreetMap rule {id} is in two classes"));
                }
            }
        }
        if class_of.is_empty() {
            return Err(
                "no class has OpenStreetMap rules (classes.json: each class's osm), so \
                 OpenStreetMap cannot be drawn in them"
                    .to_string(),
            );
        }
        let table = SymbolTable::by_name(symbol_set).expect("a standard has its table");
        let (reference, _) =
            read_xml_map_str(table.reference()).expect("the shipped symbol sets are well-formed");
        Ok(OsmClasses {
            style: OrienteeringStyle::new(standard),
            table,
            ground_per_mm: f64::from(reference.scale_denominator) / 1000.0,
            class_of,
        })
    }

    /// The class of rule `id`, where it is in one.
    pub fn class_of(&self, id: &str) -> Option<u8> {
        self.class_of.get(id).copied()
    }

    /// The features of `data` (each set in turn, a feature in two of them
    /// drawn once, as the first has it) drawn on a canvas of `width` ×
    /// `height` pixels of `pixel_m` metres, `place` saying where each point
    /// is on it: one class a pixel, row by row, [`BACKGROUND`] where nothing
    /// of a class is.
    pub fn draw(
        &self,
        data: &[&OsmData],
        width: u32,
        height: u32,
        pixel_m: f64,
        place: Place,
    ) -> Vec<u8> {
        let px = |&(lon, lat): &(f64, f64)| {
            let (x, y) = place(lon, lat);
            (x as f32, y as f32)
        };
        let mut drawn = Vec::new();
        let mut seen = HashSet::new();
        for data in data {
            self.features(data, pixel_m, &px, &mut seen, &mut drawn);
        }
        // The lowest first: the higher the number, the lower the colour.
        drawn.sort_by(|a, b| {
            b.order
                .cmp(&a.order)
                .then(a.symbol.cmp(&b.symbol))
                .then(a.key.cmp(&b.key))
        });

        let mut out = vec![BACKGROUND; width as usize * height as usize];
        let Some(mut canvas) = Pixmap::new(width, height) else {
            return out;
        };
        for d in &drawn {
            let mut paint = Paint::default();
            paint.set_color_rgba8(d.value, 0, 0, 255);
            paint.anti_alias = false;
            let mut pb = PathBuilder::new();
            let parts: &[Vec<(f32, f32)>] = match &d.shape {
                Shape::Area(rings) => rings,
                Shape::Line(points, _) => std::slice::from_ref(points),
            };
            for part in parts {
                let Some(&(x, y)) = part.first() else {
                    continue;
                };
                pb.move_to(x, y);
                for &(x, y) in &part[1..] {
                    pb.line_to(x, y);
                }
                if matches!(d.shape, Shape::Area(_)) {
                    pb.close();
                }
            }
            let Some(path) = pb.finish() else { continue };
            match d.shape {
                Shape::Area(_) => {
                    canvas.fill_path(
                        &path,
                        &paint,
                        FillRule::EvenOdd,
                        Transform::identity(),
                        None,
                    );
                }
                Shape::Line(_, half) => {
                    let stroke = Stroke {
                        width: (2.0 * half).max(1.0),
                        line_cap: LineCap::Butt,
                        line_join: LineJoin::Round,
                        ..Stroke::default()
                    };
                    canvas.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        }
        for (value, rgba) in out.iter_mut().zip(canvas.data().as_chunks::<4>().0) {
            if rgba[3] != 0 {
                *value = rgba[0];
            }
        }
        out
    }

    /// The symbol of `code`, a deprecated one as the one it is now: its id,
    /// its order of colours, its kind, its half width on paper (mm, a
    /// line's).
    fn symbol(&self, code: &str) -> Option<(u16, i32, SymbolKind, f64)> {
        let table = &self.table;
        let id = table.id_of(code)?;
        let id = table.get(id)?.replaced_by.unwrap_or(id);
        let e = table.get(id)?;
        let (order, half) = match e.kind {
            SymbolKind::Area => (e.top.or(e.fill).or(e.paint), 0.0),
            SymbolKind::Line => (
                e.paint,
                if e.footprint > 0.0 {
                    e.footprint
                } else {
                    e.width / 2.0
                },
            ),
            _ => return None,
        };
        Some((id, order.unwrap_or(i32::MAX), e.kind, half))
    }

    /// The features of `data` to draw, those `seen` in another set left out.
    fn features(
        &self,
        data: &OsmData,
        pixel_m: f64,
        px: Pixel,
        seen: &mut HashSet<(u8, i64)>,
        drawn: &mut Vec<Drawn>,
    ) {
        let area = |drawn: &mut Vec<Drawn>,
                    key,
                    tags: &Tags,
                    multipolygon,
                    rings: &dyn Fn() -> Vec<Vec<(f64, f64)>>| {
            let Some((rule, code)) = self.style.area_rule(tags, multipolygon) else {
                return;
            };
            let Some((id, order, SymbolKind::Area, _)) = self.symbol(code) else {
                return;
            };
            drawn.push(Drawn {
                order,
                symbol: id,
                key,
                value: self.class_of(rule).unwrap_or(BACKGROUND),
                shape: Shape::Area(rings().iter().map(|r| r.iter().map(px).collect()).collect()),
            });
        };
        for r in &data.relations {
            if !r.tags.is("type", "multipolygon") || !seen.insert((0, r.id)) {
                continue;
            }
            area(drawn, (0, r.id), &r.tags, true, &|| {
                data.multipolygon_rings(r)
            });
        }
        for w in &data.ways {
            if !seen.insert((1, w.id)) {
                continue;
            }
            let Some(coords) = data.way_coords(w) else {
                continue;
            };
            if w.is_closed() && !w.tags.is("area", "no") {
                area(drawn, (1, w.id), &w.tags, false, &|| vec![coords.clone()]);
            }
            let points = || coords.iter().map(px).collect::<Vec<_>>();
            // A line of no class is left out: it would cut what it crosses.
            let line =
                self.style
                    .line_rule(&w.tags)
                    .and_then(|(rule, code)| match self.symbol(code) {
                        Some((id, order, SymbolKind::Line, half_mm)) => {
                            Some((id, order, half_mm, self.class_of(rule)?))
                        }
                        _ => None,
                    });
            if let Some((id, order, half_mm, value)) = line {
                drawn.push(Drawn {
                    order,
                    symbol: id,
                    key: (1, w.id),
                    value,
                    shape: Shape::Line(points(), (half_mm * self.ground_per_mm / pixel_m) as f32),
                });
            }
            // A street as wide as it is, a portico: an area's symbol along the way.
            let strip = self
                .style
                .strip_rule(&w.tags)
                .and_then(|(rule, code, width_m, _)| match self.symbol(code) {
                    Some((id, order, SymbolKind::Area, _)) => Some((id, order, rule, width_m)),
                    _ => None,
                });
            if let Some((id, order, rule, width_m)) = strip {
                drawn.push(Drawn {
                    order,
                    symbol: id,
                    key: (1, w.id),
                    value: self.class_of(rule).unwrap_or(BACKGROUND),
                    shape: Shape::Line(points(), (width_m / 2.0 / pixel_m) as f32),
                });
            }
        }
    }
}

/// A feature to draw: its order (the higher, the lower it lies), symbol,
/// which it is (to draw it once, and in the same order every time), value,
/// and shape on the canvas.
struct Drawn {
    order: i32,
    symbol: u16,
    key: (u8, i64),
    value: u8,
    shape: Shape,
}

enum Shape {
    /// Rings, filled even-odd.
    Area(Vec<Vec<(f32, f32)>>),
    /// A line and its half width, in pixels.
    Line(Vec<(f32, f32)>, f32),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orthophoto::web_mercator;
    use crate::osm::read_osm_str;

    /// The classes of the photo datasets (ISSprOM): buildings 1, open land
    /// 2, private 3, water 4, paved 5, vegetation 6.
    fn dataset_classes() -> OsmClasses {
        let osm: Vec<Vec<String>> = [
            &[][..],
            &["building", "building.roof", "canopy", "portico"],
            &["pitch", "grass", "park"],
            &["closed.residential"],
            &["water", "river", "stream"],
            &[
                "paved.square",
                "street.major",
                "street",
                "footway",
                "path.paved",
            ],
            &["wood", "wood.dense", "hedge"],
        ]
        .iter()
        .map(|rules| rules.iter().map(|r| r.to_string()).collect())
        .collect();
        OsmClasses::new("ISSprOM 2019-2", &osm).unwrap()
    }

    #[test]
    fn a_frame_takes_the_cells_it_reaches_into() {
        assert_eq!(cells_of([11.341, 44.491, 11.344, 44.494]), [(1134, 4449)]);
        let c = cells_of([11.339, 44.499, 11.341, 44.501]);
        assert_eq!(c, [(1133, 4449), (1134, 4449), (1133, 4450), (1134, 4450)]);
        let b = bbox_of((1134, 4449));
        assert!((b.min_lon - 11.34).abs() < 1e-9 && (b.max_lat - 44.50).abs() < 1e-9);
        assert_eq!(cells_of([-0.001, -0.001, 0.001, 0.001]).len(), 4);
    }

    #[test]
    fn a_rule_in_two_classes_or_none_at_all_is_refused() {
        let twice = vec![vec![], vec!["building".into()], vec!["building".into()]];
        assert!(OsmClasses::new("ISSprOM 2019-2", &twice)
            .err()
            .unwrap()
            .contains("two classes"));
        let unknown = vec![vec![], vec!["no.such.rule".into()]];
        assert!(OsmClasses::new("ISSprOM 2019-2", &unknown)
            .err()
            .unwrap()
            .contains("no.such.rule"));
        assert!(OsmClasses::new("ISSprOM 2019-2", &[vec![], vec![]])
            .err()
            .unwrap()
            .contains("no class"));
        assert!(OsmClasses::new("Somebody's set", &twice[..2])
            .err()
            .unwrap()
            .contains("not drawn"));
        // A sprint map's lines are 4 m a millimetre.
        assert_eq!(dataset_classes().ground_per_mm, 4.0);
    }

    #[test]
    fn each_feature_takes_the_class_of_what_mauro_osm_draws_it_as() {
        let data = read_osm_str(
            r#"<?xml version="1.0"?><osm version="0.6">
            <node id="1" lat="0" lon="0"/><node id="2" lat="0" lon="1"/>
            <node id="3" lat="1" lon="1"/><node id="4" lat="1" lon="0"/>
            <node id="5" lat="0.5" lon="2"/><node id="6" lat="0.5" lon="3"/>
            <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
              <tag k="building" v="yes"/></way>
            <way id="11"><nd ref="5"/><nd ref="6"/><tag k="highway" v="footway"/></way>
            <way id="12"><nd ref="5"/><nd ref="6"/><tag k="highway" v="residential"/></way>
            <way id="13"><nd ref="5"/><nd ref="6"/><tag k="barrier" v="fence"/></way>
            <way id="14"><nd ref="5"/><nd ref="6"/><tag k="highway" v="footway"/>
              <tag k="tunnel" v="yes"/></way>
        </osm>"#,
        )
        .unwrap();
        let classes = dataset_classes();
        let px = |&(lon, lat): &(f64, f64)| (lon as f32, lat as f32);
        let (mut seen, mut drawn) = (HashSet::new(), Vec::new());
        classes.features(&data, 0.5, &px, &mut seen, &mut drawn);
        let of = |way: i64| -> Vec<(String, u8)> {
            drawn
                .iter()
                .filter(|d| d.key == (1, way))
                .map(|d| (classes.table.get(d.symbol).unwrap().code.clone(), d.value))
                .collect()
        };
        // The building in class 1; a paved footpath and a street as wide as
        // it is (a paved area, ISSprOM's) in the paved class, 5.
        assert_eq!(of(10), [("521".to_string(), 1)]);
        assert_eq!(of(11), [("501.6".to_string(), 5)]);
        assert_eq!(of(12), [("501.5".to_string(), 5)]);
        // A fence is in no class: left out. Under the ground: nothing.
        assert!(of(13).is_empty());
        assert!(of(14).is_empty());
        // A street 9 m wide on 0.5 m pixels: 9 pixels on each side.
        let street = drawn.iter().find(|d| d.key == (1, 12)).unwrap();
        assert!(matches!(street.shape, Shape::Line(_, h) if (h - 9.0).abs() < 1e-3));
        // Seen in another set: not drawn again.
        let before = drawn.len();
        classes.features(&data, 0.5, &px, &mut seen, &mut drawn);
        assert_eq!(drawn.len(), before);
    }

    #[test]
    fn an_area_of_no_class_covers_what_lies_under_it_with_background() {
        // A wood (class 6) with a parking (no class here) in it.
        let data = read_osm_str(
            r#"<?xml version="1.0"?><osm version="0.6">
            <node id="1" lat="0" lon="0"/><node id="2" lat="0" lon="100"/>
            <node id="3" lat="100" lon="100"/><node id="4" lat="100" lon="0"/>
            <node id="5" lat="40" lon="40"/><node id="6" lat="40" lon="60"/>
            <node id="7" lat="60" lon="60"/><node id="8" lat="60" lon="40"/>
            <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
              <tag k="landuse" v="forest"/></way>
            <way id="11"><nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="8"/><nd ref="5"/>
              <tag k="amenity" v="parking"/></way>
        </osm>"#,
        )
        .unwrap();
        let classes = dataset_classes();
        let place = |lon: f64, lat: f64| (lon, 100.0 - lat);
        let grid = classes.draw(&[&data], 100, 100, 0.5, &place);
        assert_eq!(grid[10 * 100 + 10], 6);
        assert_eq!(grid[50 * 100 + 50], BACKGROUND);
    }

    #[test]
    fn a_frame_is_drawn_turned_where_its_features_are() {
        let (lat, lon) = (44.4949, 11.3426);
        // A building 40 m square at the middle, a street 55 m north of it.
        let (dlat, dlon) = (0.00018, 0.00025);
        let street = lat + 0.0005;
        let data = read_osm_str(&format!(
            r#"<?xml version="1.0"?><osm version="0.6">
            <node id="1" lat="{s}" lon="{w}"/><node id="2" lat="{s}" lon="{e}"/>
            <node id="3" lat="{n}" lon="{e}"/><node id="4" lat="{n}" lon="{w}"/>
            <node id="5" lat="{street}" lon="11.3405"/><node id="6" lat="{street}" lon="11.3447"/>
            <way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
              <tag k="building" v="yes"/></way>
            <way id="12"><nd ref="5"/><nd ref="6"/><tag k="highway" v="residential"/></way>
            </osm>"#,
            s = lat - dlat,
            n = lat + dlat,
            w = lon - dlon,
            e = lon + dlon,
        ))
        .unwrap();
        let (x, y) = web_mercator(lat, lon);
        let frame = frames::Frame::new(x, y, 30.0, 256.0, 256);
        let place = |lon: f64, lat: f64| {
            let (x, y) = web_mercator(lat, lon);
            frame.pixel_of(x, y)
        };
        let grid = dataset_classes().draw(&[&data], 256, 256, frame.pixel_m(), &place);
        let at = |lat: f64, lon: f64| {
            let (c, r) = place(lon, lat);
            grid[r as usize * 256 + c as usize]
        };
        // The building at the middle, in class 1; the street in the paved
        // class, 5, and as wide as it is: 9 m, so 4 m off its middle still
        // on it, 6 m not.
        assert_eq!(grid[128 * 256 + 128], 1);
        assert_eq!(at(street, lon), 5);
        assert_eq!(at(street + 4.0 / 111_320.0, lon), 5);
        assert_eq!(at(street + 6.0 / 111_320.0, lon), BACKGROUND);
        assert_eq!(grid[2 * 256 + 2], BACKGROUND);
        assert_eq!(grid[253 * 256 + 253], BACKGROUND);
        // A square 40 m on a side, turned with the frame: 1600 pixels of 1 m.
        let building = grid.iter().filter(|&&v| v == 1).count();
        assert!((1450..1750).contains(&building), "{building} pixels");
        assert_eq!(at(lat - dlat * 0.8, lon - dlon * 0.8), 1);
        assert_eq!(at(lat + dlat * 1.3, lon + dlon * 1.3), BACKGROUND);
    }

    #[test]
    fn a_deprecated_symbol_is_the_one_it_is_now() {
        let classes = dataset_classes();
        let (id, _, kind, _) = classes.symbol("501.8").unwrap();
        assert_eq!(kind, SymbolKind::Line);
        assert_eq!(classes.table.get(id).unwrap().code, "501.6");
        assert!(classes.symbol("999").is_none());
    }

    /// The frames of a photo dataset drawn again from the cells their
    /// OpenStreetMap layer was drawn from, against its `osm-classi.png`:
    /// `MAURO_OSM_DATASET=<dataset folder, with osm/<col>_<row>.osm>
    /// [MAURO_OSM_FRAMES=<how many>] cargo test --release --lib
    /// the_dataset_s_frames -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn the_dataset_s_frames_are_drawn_again_to_the_pixel() {
        frames::check_dataset();
    }

    /// The geometry of a dataset's frames, as CluMaIn lays them out
    /// (`CluMaIn/src/dataset.rs`): a square on the ground in Web Mercator,
    /// turned, its scale `1 / cos(latitude)` taken at its middle.
    mod frames {
        use std::path::{Path, PathBuf};

        use super::super::*;
        use crate::mot::lat_lon;
        use crate::orthophoto::web_mercator;
        use crate::osm::read_osm;

        #[derive(Clone, Copy)]
        pub struct Frame {
            x: f64,
            y: f64,
            angle: f64,
            side_m: f64,
            pixels: u32,
            scale: f64,
        }

        impl Frame {
            pub fn new(x: f64, y: f64, angle: f64, side_m: f64, pixels: u32) -> Frame {
                let (lat, _) = lat_lon(x, y);
                Frame {
                    x,
                    y,
                    angle,
                    side_m,
                    pixels,
                    scale: 1.0 / lat.to_radians().cos(),
                }
            }

            pub fn pixel_m(&self) -> f64 {
                self.side_m / f64::from(self.pixels)
            }

            fn at(&self, col: f64, row: f64) -> (f64, f64) {
                let half = f64::from(self.pixels) / 2.0;
                let (u, v) = ((col - half) * self.pixel_m(), (half - row) * self.pixel_m());
                let (s, c) = self.angle.to_radians().sin_cos();
                let east = u * c + v * s;
                let north = -u * s + v * c;
                (self.x + self.scale * east, self.y + self.scale * north)
            }

            pub fn pixel_of(&self, x: f64, y: f64) -> (f64, f64) {
                let (east, north) = ((x - self.x) / self.scale, (y - self.y) / self.scale);
                let (s, c) = self.angle.to_radians().sin_cos();
                let u = east * c - north * s;
                let v = east * s + north * c;
                let half = f64::from(self.pixels) / 2.0;
                (u / self.pixel_m() + half, half - v / self.pixel_m())
            }

            /// West, south, east, north, in Mercator metres.
            fn bounds(&self) -> [f64; 4] {
                let n = f64::from(self.pixels);
                [(0.0, 0.0), (n, 0.0), (n, n), (0.0, n)]
                    .iter()
                    .map(|&(c, r)| self.at(c, r))
                    .fold(
                        [
                            f64::INFINITY,
                            f64::INFINITY,
                            f64::NEG_INFINITY,
                            f64::NEG_INFINITY,
                        ],
                        |a, (x, y)| [a[0].min(x), a[1].min(y), a[2].max(x), a[3].max(y)],
                    )
            }
        }

        fn frame_of(folder: &Path) -> Frame {
            let m: serde_json::Value =
                serde_json::from_slice(&std::fs::read(folder.join("metadata.json")).unwrap())
                    .unwrap();
            let xy = m["center"]["mercator"].as_array().expect("center.mercator");
            Frame::new(
                xy[0].as_f64().unwrap(),
                xy[1].as_f64().unwrap(),
                m["rotation_deg"].as_f64().unwrap(),
                m["side_m"].as_f64().unwrap(),
                m["pixels"].as_u64().unwrap() as u32,
            )
        }

        pub fn check_dataset() {
            let dataset = PathBuf::from(
                std::env::var("MAURO_OSM_DATASET")
                    .expect("MAURO_OSM_DATASET, a dataset folder with osm/"),
            );
            let wanted: usize = std::env::var("MAURO_OSM_FRAMES")
                .ok()
                .map_or(30, |n| n.parse().unwrap());
            // classes.json read here, not by the photo network's reader, so
            // that the test builds without the `net` feature.
            let classes: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dataset.join("classes.json")).unwrap())
                    .unwrap();
            let entries = classes["classes"].as_array().unwrap();
            let count = entries
                .iter()
                .map(|c| c["index"].as_u64().unwrap())
                .max()
                .unwrap();
            let mut rules = vec![Vec::new(); count as usize + 1];
            for c in entries {
                rules[c["index"].as_u64().unwrap() as usize] = c["osm"]
                    .as_array()
                    .map(|r| {
                        r.iter()
                            .map(|id| id.as_str().unwrap().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
            }
            let osm =
                OsmClasses::new(classes["symbol_set"]["name"].as_str().unwrap(), &rules).unwrap();
            let mut frames: Vec<PathBuf> = std::fs::read_dir(&dataset)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.join("osm.json").is_file())
                .collect();
            frames.sort();
            let step = (frames.len() / wanted.max(1)).max(1);
            let (mut checked, mut wrong_frames, mut wrong_pixels) = (0, 0, 0u64);
            for folder in frames.iter().step_by(step).take(wanted) {
                let frame = frame_of(folder);
                let b = frame.bounds();
                let (south, west) = lat_lon(b[0], b[1]);
                let (north, east) = lat_lon(b[2], b[3]);
                let data: Vec<OsmData> = cells_of([west, south, east, north])
                    .into_iter()
                    .map(|(c, r)| {
                        let path = dataset.join("osm").join(format!("{c}_{r}.osm"));
                        read_osm(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
                    })
                    .collect();
                let refs: Vec<&OsmData> = data.iter().collect();
                let place = |lon: f64, lat: f64| {
                    let (x, y) = web_mercator(lat, lon);
                    frame.pixel_of(x, y)
                };
                let n = frame.pixels;
                let grid = osm.draw(&refs, n, n, frame.pixel_m(), &place);
                let truth = image::open(folder.join("osm-classi.png"))
                    .unwrap()
                    .to_luma8();
                let wrong = grid
                    .iter()
                    .zip(truth.as_raw())
                    .filter(|(a, b)| a != b)
                    .count();
                checked += 1;
                if wrong > 0 {
                    wrong_frames += 1;
                    wrong_pixels += wrong as u64;
                    println!("{}: {wrong} pixels differ", folder.display());
                    let out = std::env::temp_dir().join(format!(
                        "osm-classes-{}.png",
                        folder.file_name().unwrap().to_string_lossy()
                    ));
                    image::GrayImage::from_raw(n, n, grid)
                        .unwrap()
                        .save(&out)
                        .unwrap();
                    println!("  drawn here: {}", out.display());
                }
            }
            println!("{checked} frames, {wrong_frames} with differences ({wrong_pixels} pixels)");
            assert!(
                checked > 0,
                "no frame with osm.json in {}",
                dataset.display()
            );
            assert_eq!(wrong_frames, 0);
        }
    }
}
