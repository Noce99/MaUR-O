//! The symbol table of a MOT layer.
//!
//! A layer is one world map drawn with one symbol set, and the set is defined
//! once, here, instead of in every map. An object in a tile carries only the
//! id of its symbol in this table. See `mds/MOT-Format.md`.
//!
//! Ids are an index into the table, assigned once and never renumbered: a new
//! edition of a standard only appends symbols (or marks some deprecated), so
//! stored objects and their history stay valid. Every symbol also keeps its
//! standard code ("101", "302.1"), which is how another edition's, or another
//! standard's, symbols are matched to it: [`SymbolTable::closest`].
//!
//! Each symbol also carries the rules that say how it is generalised for the
//! zoom levels coarser than the stored detail: [`ZoomRule`]. The world cannot
//! be drawn whole at once, so what is kept at each zoom is the symbol's
//! business, not the converter's.
//!
//! The tables are ISOM 2017-2 and ISSprOM 2019-2, each built from the reference
//! map the crate already ships; its ids are the order of that map's symbols.
//! This is provisional until the tables are frozen as files of their own.

use std::collections::HashMap;

use crate::map::{fill_pattern_type, symbol_leaves, Map, Symbol};
use crate::osm_orienteering::Standard;
use crate::xml_reader::read_xml_map_str;

/// What a symbol draws.
///
/// A combined symbol is several symbols drawn over one object, and what it
/// draws is what its parts draw: an area if any part fills one (a paved area
/// with its border), a line otherwise (a railway's rails and sleepers). That,
/// and not how the symbol is built, is what says whether one symbol can stand
/// in for another: an open line given a symbol that fills would be drawn as
/// the polygon it outlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolKind {
    /// A symbol for a single position.
    Point,
    /// A symbol for a line.
    Line,
    /// A symbol for an area.
    Area,
    /// A symbol for text.
    Text,
}

impl SymbolKind {
    /// What `symbol`, one of `map`'s, draws.
    pub fn of(symbol: &Symbol, map: &Map) -> SymbolKind {
        match symbol {
            Symbol::Point(_) => SymbolKind::Point,
            Symbol::Line(_) => SymbolKind::Line,
            Symbol::Area(_) => SymbolKind::Area,
            Symbol::Text(_) => SymbolKind::Text,
            Symbol::Combined(_) => {
                let mut leaves = Vec::new();
                symbol_leaves(symbol, map, &mut leaves);
                if leaves.iter().any(|leaf| matches!(leaf, Symbol::Area(_))) {
                    SymbolKind::Area
                } else {
                    SymbolKind::Line
                }
            }
        }
    }
}

/// How a symbol is generalised for the zoom levels coarser than the finest one
/// stored, where everything is kept as drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoomRule {
    /// The coarsest zoom the symbol appears at: an object of it is left out of
    /// every level below this one.
    pub min_zoom: u8,
    /// The size, in pixels of a 256 pixel tile, below which an object is
    /// dropped as too small to see: its longer side for an area, its length for
    /// a line. 0 keeps every object, as for a point.
    pub min_size_px: f32,
    /// How far, in the same pixels, a line or an area may be moved to have fewer
    /// nodes. 0 leaves the geometry alone.
    pub simplify_px: f32,
}

/// The rule of a symbol with this code and kind.
///
/// Provisional, like the table: what matters at a zoom is what a reader can
/// still tell at a glance at that scale, so the large land covers and the roads
/// come first, then the contours and the buildings, and the small features only
/// at the finest zoom. By the family of the code, `302.1` being `302`'s.
fn zoom_rule(code: &str, kind: SymbolKind) -> ZoomRule {
    let family = code.split('.').next().unwrap_or("");
    let number: u32 = family.parse().unwrap_or(0);
    let min_zoom = match number {
        // Water, marsh.
        301 => 11,
        302 | 304 | 306 | 307 => 12,
        308 => 13,
        // Vegetation and cultivation, the large areas.
        401..=415 => 12,
        416 => 13,
        // Roads, tracks, paths, railways.
        501..=503 | 509 | 511 => 12,
        504 | 505 | 510 | 512 => 13,
        // Areas that shall not be entered, buildings.
        520 => 12,
        521 | 522 => 13,
        // Contours, cliffs, stony and bare ground.
        102 => 12,
        101 | 201 | 210..=212 => 13,
        // The north lines of a map.
        601 => 12,
        _ => match kind {
            SymbolKind::Area => 13,
            _ => 14,
        },
    };
    let (min_size_px, simplify_px) = match kind {
        SymbolKind::Area => (4.0, 0.5),
        SymbolKind::Line => (8.0, 0.5),
        SymbolKind::Point | SymbolKind::Text => (0.0, 0.0),
    };
    ZoomRule {
        min_zoom,
        min_size_px,
        simplify_px,
    }
}

/// Whether a symbol lays things out along the whole of a line: dashes, a
/// dashed border, or point symbols at its start, along it or at its end.
fn lays_out_along(symbol: &Symbol, map: &Map) -> bool {
    spaces_out(symbol, map, true)
}

/// [`lays_out_along`], with dashed borders counted or not.
pub(crate) fn spaces_out(symbol: &Symbol, map: &Map, borders: bool) -> bool {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves.iter().any(|leaf| match leaf {
        Symbol::Line(s) => {
            let drawn = |p: &Option<Box<crate::map::PointSymbol>>| {
                p.as_deref().is_some_and(|p| !p.is_empty())
            };
            // `dash_length` and `break_length` are set on a solid line too, and mean
            // nothing there: it is `dashed` which says it is dashed.
            s.dashed
                || (borders && (s.border.dashed || s.right_border.dashed))
                || drawn(&s.start_symbol)
                || drawn(&s.mid_symbol)
                || drawn(&s.end_symbol)
                || drawn(&s.dash_symbol)
        }
        _ => false,
    })
}

/// One symbol of a table.
#[derive(Clone, Debug)]
pub struct SymbolEntry {
    /// The symbol's standard code, e.g. "302.1".
    pub code: String,
    /// What the standard calls it.
    pub name: String,
    /// What it draws.
    pub kind: SymbolKind,
    /// How it is generalised for the coarser zoom levels.
    pub rule: ZoomRule,
    /// For a point, whether an object's own rotation turns it (a cliff's tag,
    /// a boulder field's triangle); false for one always drawn up the paper
    /// (a knoll, a prominent landform feature) and for anything else.
    pub rotatable: bool,
    /// Whether an object of it is kept whole in a tile instead of cut: its
    /// symbol lays dashes or symbols out along the *whole* line, and how Mapper
    /// spaces them depends on that length, so a piece of the line would not
    /// meet its neighbour's.
    pub whole: bool,
    /// Whether it lays dashes or symbols out along the middle of the line: as
    /// [`whole`](Self::whole), dashed borders left out. A piece of such a
    /// line would have them anew; a piece of a road with dashed borders only
    /// is still the road.
    pub spaced: bool,
    /// The width of the widest line it draws, in millimetres; 0 for none. What
    /// tells a [`SymbolMap`] which of a road's or a stairway's footprints a
    /// symbol is.
    pub width: f64,
    /// Half the width it draws a line, its borders out to their outer edges,
    /// in the units of [`width`](Self::width); 0 for none. How much of an area
    /// a line of it drawn under the area shows through a cut
    /// ([`crate::mot_cut`]).
    pub footprint: f64,
    /// The priority, in the standard's colour order, of the topmost colour its
    /// areas are filled with (lower is drawn on top); `None` for no plain fill.
    pub fill: Option<i32>,
    /// The priority of the topmost colour an area of it shows, its patterns'
    /// too (the dots of open land with scattered trees).
    pub top: Option<i32>,
    /// The priority of the topmost colour it paints solid, fill or line.
    pub paint: Option<i32>,
    /// The priority of the bottommost colour it shows, fills, patterns, lines
    /// and points alike: an area of a colour above it hides some of it.
    pub bottom: Option<i32>,
    /// The colours it paints solid, fills, lines and their borders: each one's
    /// priority and colour. A road's infill and its outline need not be next
    /// to each other in the colour order: a paved area may lie between.
    pub solid: Vec<(i32, (f32, f32, f32))>,
    /// For a line, which side of it the symbol draws on, in mm: positive to the
    /// right of the line's direction, 0 for both alike
    /// ([`crate::mot_adapt::line_side`]). For a point, which side of where it
    /// stands, along its own `y` ([`crate::mot_adapt::point_side`]).
    pub side: f64,
    /// For a line, whether it paints its middle in a colour (a road's infill),
    /// not only borders or symbols along it (a stairway's outline and steps).
    pub body: bool,
    /// For a line, the colour its middle is painted in.
    pub body_rgb: Option<(f32, f32, f32)>,
    /// For a line, whether it draws an outline: a border on either side.
    pub edged: bool,
    /// For a plain area (one colour, no patterns), that colour.
    pub fill_rgb: Option<(f32, f32, f32)>,
    /// Whether it draws a line as well as what it fills: an area with its own
    /// outline (a building, a paved area with its border).
    pub outlined: bool,
    /// For an area, the side in mm of the smallest square it may be drawn as,
    /// its patterns laid out from the square's middle: as large as its
    /// minimum area, and showing at least [`FEWEST_DOTS`] of the symbols its
    /// patterns repeat. What a point the standard has only as an area becomes
    /// ([`crate::mot_adapt`]).
    pub least_side: Option<f64>,
    /// Whether it is not a symbol of the standard but one the standard
    /// accepts without defining it ([`accepted`]): matched only where a
    /// [`SymbolMap`] says so, and to be shown as not standard wherever the
    /// symbols are.
    pub accepted: bool,
    /// Whether it is kept only for the objects stored with it before
    /// ([`deprecated`]): drawn as it always was, but no symbol of a map becomes
    /// it, and it is not offered to draw with.
    pub deprecated: bool,
    /// For a line, whether each object of it is drawn at a width of its own,
    /// [`TileObject::width`](crate::mot::TileObject::width): a stairway, which
    /// ISSprOM draws "in a generalized manner" and as wide as it is, 0.4 mm at
    /// least, with no widths of its own (`free_width`). The symbol draws the
    /// narrowest, [`width`](Self::width); [`SymbolTable::widened_xml`] the others.
    /// ISSprOM's footpaths too, paved and not ([`FOOTPATHS`]), which it gives a
    /// minimum width only.
    pub free_width: bool,
    /// For a symbol drawn at each object's own width, the widest it is drawn at, in
    /// millimetres: [`FOOTPATH_WIDEST`] for a footpath; `None` for a stairway, as
    /// wide as it is, and for any other symbol.
    pub max_width: Option<f64>,
    /// For a line, whether its borders are dashed (an unpaved footpath's): with
    /// the colour of its middle, what tells the footpaths apart where a
    /// [`SymbolMap`] offers them all at any width.
    pub dashed: bool,
    /// For a deprecated symbol, the one it is now (`replaced_by`): Mapper's
    /// footprints of a stairway or of a path are the stairway or the path, drawn
    /// as wide as they were. A map's symbol of its code becomes that one.
    pub replaced_by: Option<u16>,
    /// Whether it is a work symbol ([`work`]): what the mappers draw for themselves
    /// while they make the map (a gauge dot, a line to survey the contours by), not
    /// part of it. Its objects are stored, but it is hidden in the set, so never
    /// drawn, and a symbol of a map becomes it only by its code, in a map of the
    /// set's own, or where a [`SymbolMap`] says so.
    pub work: bool,
}

impl SymbolEntry {
    /// The width an object drawn `width` µm wide is stored at, in µm
    /// ([`TileObject::width`](crate::mot::TileObject::width)): for a symbol drawn at
    /// each object's own width, `width`, no narrower than its own and no wider than
    /// its [`max_width`](Self::max_width), 0 where that is its own; 0 for any other.
    pub fn stored_width(&self, width: u32) -> u32 {
        if !self.free_width {
            return 0;
        }
        let own = micrometres(self.width);
        let mut width = width.max(own);
        if let Some(max) = self.max_width {
            width = width.min(micrometres(max));
        }
        if width == own {
            0
        } else {
            width
        }
    }

    /// How far, in mm, a line `width` mm wide is from the widths it draws: from its
    /// own, or for a symbol drawn at each object's own width from the nearest
    /// between its own and its [`max_width`](Self::max_width) (none for a width
    /// between).
    fn off_width(&self, width: f64) -> f64 {
        if !self.free_width {
            return (self.width - width).abs();
        }
        let max = self.max_width.unwrap_or(f64::INFINITY);
        (self.width - width).max(width - max).max(0.0)
    }
}

/// Whether a code is one of the symbols a set ships beside the standard's,
/// which the standard accepts without defining them (a boundary line wider
/// than its minimum, a club's drawing of a stairway): a code of three parts,
/// the last 90 or more (`520.1.90`), which no standard uses. They are at the
/// end of the set, their names say they are not standard, and they are kept
/// as few as can be (`maps/tools/issprom_2019_2.py`).
pub fn accepted(code: &str) -> bool {
    let parts: Vec<&str> = code.split('.').collect();
    parts.len() == 3 && parts[2].parse::<u32>().is_ok_and(|n| n >= 90)
}

/// Whether a symbol named `name` is a work symbol ([`SymbolEntry::work`]): its name
/// says so, `[WORK: not on the map]` (`maps/tools/work_symbols.py`, Ori to-do #14).
pub fn work(name: &str) -> bool {
    name.contains("[WORK")
}

/// Whether a symbol named `name` is kept only for the objects stored with it
/// before: its name says so, `[DEPRECATED: ...]`, as the symbols the standard
/// only accepts say `[NOT STANDARD: ...]`. Its id stays, since ids are never
/// taken back (see the module's doc).
pub fn deprecated(name: &str) -> bool {
    name.contains("[DEPRECATED")
}

/// Whether the symbol `code` of the standard `which` is drawn at each object's own
/// width ([`SymbolEntry::free_width`]): ISSprOM's stairways (532 and the club's
/// 532.6.90). ISSprOM 2019-2 gives 532 a minimum width only (0.4 mm), and maps
/// draw their stairways as wide as they are, at as many widths as they like (one of
/// the club's at five); Mapper's set had four footprints of its own, 532.6 to 532.9,
/// which no map's widths need be.
///
/// And ISSprOM's footpaths ([`FOOTPATHS`]): 505 has a minimum width only (0.35 mm)
/// and "the same colour as for the symbol Paved area (501)", whose browns say how
/// much traffic there is, and maps draw their paths and roads as wide as they are;
/// Mapper's set had footprints of its own (1.4, 2, 3 and 4 m), 501.6 to 501.9,
/// 501.16 to 501.19, 505.1 and 505.2, which no map's widths need be.
fn free_width(which: Standard, code: &str) -> bool {
    which == Standard::Issprom
        && (code == "532" || code.starts_with("532.") || FOOTPATHS.contains(&code))
}

/// ISSprOM's footpaths, each drawn at each object's own width from 0.35 mm to
/// [`FOOTPATH_WIDEST`] ([`SymbolEntry::free_width`]), one for each brown and
/// border: paved in the brown of light traffic and of heavy traffic, then unpaved
/// (dashed borders) in the same two. An editor offers them as one, the brown and
/// the border to choose.
pub const FOOTPATHS: [&str; 4] = ["501.6", "501.16", "505", "505.11"];

/// The widest a footpath ([`FOOTPATHS`]) is drawn, in mm: a footprint of 10 m at
/// the set's 1:4000. A wider way is a paved area (501).
pub const FOOTPATH_WIDEST: f64 = 2.5;

/// [`SymbolEntry::max_width`] of the symbol `code` of the standard `which`.
fn max_width(which: Standard, code: &str) -> Option<f64> {
    (which == Standard::Issprom && FOOTPATHS.contains(&code)).then_some(FOOTPATH_WIDEST)
}

/// The code of the symbol a deprecated one of the standard `which` is now
/// ([`SymbolEntry::replaced_by`]): Mapper's footprints of ISSprOM's stairway and
/// paths, which are the one symbol each, drawn as wide as they are
/// ([`free_width`]).
fn replaced_by(which: Standard, code: &str) -> Option<&'static str> {
    if which != Standard::Issprom {
        return None;
    }
    Some(match code {
        "532.7" | "532.8" | "532.9" => "532",
        "501.7" | "501.8" | "501.9" => "501.6",
        "501.17" | "501.18" | "501.19" => "501.16",
        "505.2" => "505",
        _ => return None,
    })
}

/// The `<symbol>` element `xml` (a line symbol, as a Mapper file spells it, `width`
/// micrometres wide) drawn `to` micrometres wide instead, with the file id `id`: its
/// line that wide, and every element of the symbols along it (a stairway's steps,
/// the bar across its start) as much farther from the line's middle on each side,
/// so that they meet its borders as they did. Named with its width, as Mapper
/// shows it.
pub fn at_width(xml: &str, width: u32, to: u32, id: i32) -> String {
    let half = (f64::from(to) - f64::from(width)) / 2.0;
    let millimetres = crate::xml_writer::qt_number(f64::from(to) / 1000.0, 6);
    let mut out = String::with_capacity(xml.len() + 32);
    let head_end = xml.find('>').map_or(xml.len(), |i| i + 1);
    let head = &xml[..head_end];
    let attr = |head: &str, name: &str, value: &dyn Fn(&str) -> String| -> String {
        let key = format!(" {name}=\"");
        match head.find(&key) {
            Some(at) => {
                let start = at + key.len();
                let end = start + head[start..].find('"').unwrap_or(0);
                format!(
                    "{}{}{}",
                    &head[..start],
                    value(&head[start..end]),
                    &head[end..]
                )
            }
            None => head.to_string(),
        }
    };
    let head = attr(head, "id", &|_| id.to_string());
    let head = attr(&head, "name", &|name| {
        format!("{name}, {millimetres} mm wide")
    });
    out.push_str(&head);
    let mut rest = &xml[head_end..];
    // The symbol's own line: the first <line_symbol>, before any inside it.
    if let Some(at) = rest.find("<line_symbol ") {
        let end = at + rest[at..].find('>').unwrap_or(0);
        out.push_str(&rest[..at]);
        out.push_str(&attr(&rest[at..end], "line_width", &|_| to.to_string()));
        rest = &rest[end..];
    }
    // The elements along it: every node moved off the middle by `half`.
    while let Some(at) = rest.find("<coords") {
        let Some(open) = rest[at..].find('>').map(|i| at + i + 1) else {
            break;
        };
        let Some(close) = rest[open..].find("</coords>").map(|i| open + i) else {
            break;
        };
        out.push_str(&rest[..open]);
        let nodes: Vec<String> = rest[open..close]
            .split(';')
            .map(|node| {
                let mut parts: Vec<String> = node.split_whitespace().map(str::to_string).collect();
                if let Some(y) = parts.get(1).and_then(|y| y.parse::<f64>().ok()) {
                    if y != 0.0 {
                        parts[1] = ((y + half * y.signum()).round() as i64).to_string();
                    }
                }
                parts.join(" ")
            })
            .collect();
        out.push_str(&nodes.join(";"));
        rest = &rest[close..];
    }
    out.push_str(rest);
    out
}

/// The fewest dots an area of dots shows: ISSprOM's broken ground (113) and
/// stony ground (210) have three at least.
pub const FEWEST_DOTS: usize = 3;

/// [`SymbolEntry::least_side`] of `symbol`, one of `map`'s.
fn least_side(symbol: &Symbol) -> Option<f64> {
    let Symbol::Area(area) = symbol else {
        return None;
    };
    // The middles of what the point patterns draw round the origin: an element
    // whose middle is inside is drawn whole by the patterns the standards use.
    let mut dots: Vec<f64> = Vec::new();
    for pattern in &area.patterns {
        let Some(point) = pattern.point.as_deref() else {
            continue;
        };
        if pattern.pattern_type != fill_pattern_type::POINT
            || pattern.line_spacing <= 0.0
            || pattern.point_distance <= 0.0
        {
            continue;
        }
        let mut middles: Vec<(f64, f64)> = point
            .elements
            .iter()
            .filter_map(|e| e.object.coords.first().map(|c| (c.x, c.y)))
            .collect();
        if point.inner_radius > 0.0 && point.inner_color >= 0 {
            middles.push((0.0, 0.0));
        }
        let (sin, cos) = pattern.angle.sin_cos();
        for i in -3..=3 {
            for j in -3..=3 {
                // Along the lines and across them, turned by the angle (y down).
                let along = pattern.offset_along_line + f64::from(i) * pattern.point_distance;
                let across = pattern.line_offset + f64::from(j) * pattern.line_spacing;
                let (lx, ly) = (along * cos + across * sin, -along * sin + across * cos);
                for &(x, y) in &middles {
                    dots.push((lx + x).abs().max((ly + y).abs()));
                }
            }
        }
    }
    dots.sort_by(f64::total_cmp);
    // Just past the farthest of the fewest dots, so that its middle is inside.
    let dotted = dots.get(FEWEST_DOTS - 1).map_or(0.0, |&d| 2.0 * d + 0.02);
    let least = (f64::from(area.minimum_area) / 1000.0).sqrt();
    Some(dotted.max(least)).filter(|&s| s > 0.0)
}

/// A symbol of a table drawn at each object's own width
/// ([`SymbolEntry::free_width`]), at any width: [`SymbolTable::widener`].
#[derive(Clone, Debug)]
pub struct Widener {
    reference: &'static str,
    code: String,
    /// Its own width, in micrometres.
    width: u32,
}

impl Widener {
    /// Its `<symbol>` element, as the reference map spells it, drawn `width`
    /// micrometres wide ([`at_width`]) with the file id `file_id`. `None` for a
    /// width of 0, which is its own.
    pub fn xml(&self, width: u32, file_id: i32) -> Option<String> {
        if width == 0 {
            return None;
        }
        let fragments = crate::xml_reader::read_fragments_str(self.reference).ok()?;
        let code = format!(" code=\"{}\"", self.code);
        let fragment = fragments.symbols.iter().find(|f| {
            f.text
                .find('>')
                .is_some_and(|end| f.text[..end].contains(&code))
        })?;
        Some(at_width(&fragment.text, self.width, width, file_id))
    }

    /// [`xml`](Self::xml) as a symbol of the reference map (its colours are the
    /// reference map's): what a renderer draws such an object with.
    pub fn symbol(&self, width: u32) -> Option<Symbol> {
        let xml = self.xml(width, 0)?;
        let fragments = crate::xml_reader::read_fragments_str(self.reference).ok()?;
        let colors: String = fragments.colors.iter().map(|c| c.text.as_str()).collect();
        let file = format!(
            r#"<map><colors count="{}">{colors}</colors><symbols count="1">{xml}</symbols><parts count="1" current="0"><part name="default"><objects count="0"></objects></part></parts></map>"#,
            fragments.colors.len()
        );
        let (map, _) = read_xml_map_str(&file).ok()?;
        map.symbols.into_iter().next()
    }
}

/// Millimetres as whole micrometres, as Mapper stores a length.
fn micrometres(mm: f64) -> u32 {
    (mm * 1000.0).round().max(0.0) as u32
}

/// The widest line `symbol`, one of `map`'s, draws, in millimetres.
pub(crate) fn widest_line(symbol: &Symbol, map: &Map) -> f64 {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Line(s) => Some(s.line_width),
            _ => None,
        })
        .fold(0.0, f64::max)
}

/// How [`SymbolTable::closest`] found a symbol, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Match {
    /// The same code.
    Code,
    /// The code of the symbol this one is a variant of ("302" for "302.1").
    Parent,
    /// The same name, of the same kind.
    Name,
    /// A line of the table's [`SymbolMap`].
    Table,
    /// Chosen for the map ([`SymbolTable::with_choices`]).
    Chosen,
}

/// The symbol of the table one of a map's symbols is to be drawn as, chosen for
/// that map (by whoever sent it): before anything else, the symbol map too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The map's symbol, an index into [`Map::symbols`].
    pub index: usize,
    /// Its code, as the map has it: a choice for another symbol than the one
    /// at `index` is not taken.
    pub code: String,
    /// The table's code it is drawn as; `None` to leave it out.
    pub to: Option<String>,
}

/// A [`Choice`] as a table keeps it: for the symbols of that code and name.
struct Chosen {
    code: String,
    name: String,
    /// `None` for a symbol left out.
    target: Option<u16>,
}

/// A cross-reference table: which symbol of a standard each symbol of a
/// family of maps is, for maps whose codes mean something other than the
/// standard's (an older edition, an older standard, a club's own set). Read
/// from a text file:
///
/// ```text
/// # The symbols of our maps, in ISSprOM 2019-2
/// [ISSprOM 2019-2]
/// 501.2                501.2 512.3      # an area becomes 512.3, a line 501.2
/// 501.0.5 "Traffico"   501.16
/// 501.0.5              501.6 501.16 505 505.11
/// 602                  -
/// ```
///
/// A section names the standard of the lines that follow. A line is a code of
/// the maps' own, optionally a name in quotes, and the codes of the standard it
/// becomes, or `-` for a symbol to leave out. Of those codes, the ones that
/// draw the same [kind](SymbolKind) of thing count, and of them the one whose
/// widest line is closest in width to the map's symbol's: a road becomes the
/// footprint it is drawn at. A symbol drawn at each object's own width
/// ([`SymbolEntry::free_width`]) is as close as can be at any width it draws;
/// of several as close, the one that looks like the map's: its borders dashed
/// as the map's are or not, then its middle of the closest colour (a path
/// paved or not, of light traffic or heavy). Where none is of the right kind, the symbol is
/// matched as if the line were not there. A name says the line is for the
/// symbols of that code whose name starts with it (ignoring case), and comes
/// before a line for the code alone. A map drawn to the standard itself, as it
/// says, is matched by its codes only.
#[derive(Clone, Debug, Default)]
pub struct SymbolMap {
    rules: Vec<MapRule>,
}

#[derive(Clone, Debug)]
struct MapRule {
    /// The line of the file, for messages.
    line: usize,
    standard: String,
    code: String,
    /// Lower case.
    name: Option<String>,
    /// Empty for a symbol left out.
    targets: Vec<String>,
}

impl SymbolMap {
    /// Reads a table from the text of its file.
    pub fn parse(text: &str) -> Result<SymbolMap, String> {
        let standards = [Standard::Isom, Standard::Issprom].map(|s| s.name());
        let mut rules = Vec::new();
        let mut standard: Option<&str> = None;
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            let err = |what: &str| format!("line {line}: {what}");
            // A comment runs from a `#` outside quotes to the end of the line.
            let mut quoted = false;
            let end = raw
                .char_indices()
                .find(|&(_, c)| {
                    if c == '"' {
                        quoted = !quoted;
                    }
                    c == '#' && !quoted
                })
                .map_or(raw.len(), |(at, _)| at);
            let text = raw[..end].trim();
            if text.is_empty() {
                continue;
            }
            if let Some(section) = text.strip_prefix('[') {
                let name = section
                    .strip_suffix(']')
                    .ok_or_else(|| err("a section is a standard's name in brackets"))?
                    .trim();
                standard = Some(
                    standards
                        .into_iter()
                        .find(|s| s.eq_ignore_ascii_case(name))
                        .ok_or_else(|| {
                            err(&format!(
                                "{name:?} is not a standard (one of {})",
                                standards.join(", ")
                            ))
                        })?,
                );
                continue;
            }
            let standard = standard.ok_or_else(|| err("a line before any [standard] section"))?;
            let (code, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
            let mut rest = rest.trim_start();
            let mut name = None;
            if let Some(quoted) = rest.strip_prefix('"') {
                let (inside, after) = quoted
                    .split_once('"')
                    .ok_or_else(|| err("a name without its closing quote"))?;
                name = Some(inside.trim().to_lowercase());
                rest = after;
            }
            let targets: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
            let targets = match targets.as_slice() {
                [] => return Err(err("no symbol to become (or `-` to leave it out)")),
                [dash] if dash == "-" => Vec::new(),
                _ if targets.iter().any(|t| t == "-") => {
                    return Err(err("`-` is a line's only target"))
                }
                _ => targets,
            };
            rules.push(MapRule {
                line,
                standard: standard.to_string(),
                code: code.to_string(),
                name,
                targets,
            });
        }
        Ok(SymbolMap { rules })
    }

    /// Whether the table has no lines.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

/// The symbols of a layer.
pub struct SymbolTable {
    /// The standard the table is, e.g. "ISOM 2017-2".
    pub standard: &'static str,
    which: Standard,
    entries: Vec<SymbolEntry>,
    by_code: HashMap<String, u16>,
    crossref: Vec<CrossRule>,
    chosen: Vec<Chosen>,
}

/// A line of a [`SymbolMap`], for one table.
struct CrossRule {
    line: usize,
    code: String,
    name: Option<String>,
    /// Ids of the table; empty for a symbol left out.
    targets: Vec<u16>,
}

impl SymbolTable {
    /// The ISOM 2017-2 table.
    pub fn isom() -> SymbolTable {
        SymbolTable::new(Standard::Isom)
    }

    /// The ISSprOM 2019-2 table.
    pub fn issprom() -> SymbolTable {
        SymbolTable::new(Standard::Issprom)
    }

    /// The table of a standard.
    pub fn new(which: Standard) -> SymbolTable {
        let (map, _) =
            read_xml_map_str(which.reference()).expect("the shipped symbol sets are well-formed");
        let mut entries = Vec::new();
        let mut by_code = HashMap::new();
        for symbol in &map.symbols {
            let code = symbol.code();
            // The first symbol with a code is the standard's; a later one with
            // the same code is a helper.
            if code.is_empty() || symbol.is_helper_symbol() || by_code.contains_key(code) {
                continue;
            }
            by_code.insert(code.to_string(), entries.len() as u16);
            let kind = SymbolKind::of(symbol, &map);
            entries.push(SymbolEntry {
                code: code.to_string(),
                name: symbol.name().to_string(),
                kind,
                rule: zoom_rule(code, kind),
                rotatable: matches!(symbol, Symbol::Point(p) if p.is_rotatable),
                whole: lays_out_along(symbol, &map),
                spaced: spaces_out(symbol, &map, false),
                width: widest_line(symbol, &map),
                footprint: crate::mot_cut::footprint_half(symbol, &map),
                fill: crate::mot_cut::fill_priority(symbol, &map),
                top: crate::mot_cut::top_priority(symbol, &map),
                paint: crate::mot_cut::paint_priority(symbol, &map),
                bottom: crate::mot_cut::bottom_priority(symbol, &map),
                solid: crate::mot_cut::solid_colors(symbol, &map)
                    .into_iter()
                    .filter_map(|p| map.color(p).map(|c| (p, c.rgb)))
                    .collect(),
                side: match kind {
                    SymbolKind::Line => crate::mot_adapt::line_side(symbol, &map),
                    SymbolKind::Point => crate::mot_adapt::point_side(symbol),
                    _ => 0.0,
                },
                body: crate::mot_adapt::body(symbol, &map).is_some(),
                body_rgb: crate::mot_adapt::body(symbol, &map)
                    .and_then(|(color, _, _)| map.color(color))
                    .map(|c| c.rgb),
                edged: crate::mot_adapt::edged(symbol, &map),
                fill_rgb: match symbol {
                    Symbol::Area(a) if a.color >= 0 && a.patterns.is_empty() => {
                        map.color(a.color).map(|c| c.rgb)
                    }
                    _ => None,
                },
                outlined: kind == SymbolKind::Area && crate::mot_cut::draws_a_line(symbol, &map),
                least_side: least_side(symbol),
                accepted: accepted(code),
                deprecated: deprecated(symbol.name()),
                free_width: kind == SymbolKind::Line
                    && free_width(which, code)
                    && !deprecated(symbol.name()),
                max_width: if kind == SymbolKind::Line && !deprecated(symbol.name()) {
                    max_width(which, code)
                } else {
                    None
                },
                dashed: kind == SymbolKind::Line && crate::mot_adapt::dashed_edge(symbol, &map),
                replaced_by: None,
                work: work(symbol.name()),
            });
        }
        for entry in &mut entries {
            entry.replaced_by = replaced_by(which, &entry.code)
                .filter(|_| entry.deprecated)
                .and_then(|code| by_code.get(code).copied());
        }
        SymbolTable {
            standard: which.name(),
            which,
            entries,
            by_code,
            crossref: Vec::new(),
            chosen: Vec::new(),
        }
    }

    /// The table, matching a map's symbols by the lines of `symbols` for this
    /// standard before anything else. An error names a line whose code is not
    /// one of the standard's.
    pub fn with_symbol_map(mut self, symbols: &SymbolMap) -> Result<SymbolTable, String> {
        for rule in symbols.rules.iter().filter(|r| r.standard == self.standard) {
            let targets = rule
                .targets
                .iter()
                .map(|code| {
                    self.id_of(code).ok_or_else(|| {
                        format!(
                            "line {}: {code} is not a symbol of {}",
                            rule.line, self.standard
                        )
                    })
                })
                .collect::<Result<Vec<u16>, String>>()?;
            self.crossref.push(CrossRule {
                line: rule.line,
                code: rule.code.clone(),
                name: rule.name.clone(),
                targets,
            });
        }
        Ok(self)
    }

    /// The table for one map, `map`, its symbols drawn as `choices` say before
    /// anything else (the symbol map too): a symbol chosen to be one of another
    /// kind is not drawn, except a point as an area. A choice that is not taken
    /// (no such symbol in the map, or not of that code; a code the table has
    /// not) is said, one message each.
    pub fn with_choices(mut self, map: &Map, choices: &[Choice]) -> (SymbolTable, Vec<String>) {
        let mut not_taken = Vec::new();
        for c in choices {
            let Some(symbol) = map.symbols.get(c.index).filter(|s| s.code() == c.code) else {
                not_taken.push(format!(
                    "the symbol chosen for {} (#{}) is not taken: the map has no such symbol",
                    c.code, c.index
                ));
                continue;
            };
            let target = match &c.to {
                None => None,
                Some(code) => match self.id_of(code) {
                    Some(id) => Some(id),
                    None => {
                        not_taken.push(format!(
                            "the symbol chosen for {}, {code}, is not taken: it is not a symbol of {}",
                            c.code, self.standard
                        ));
                        continue;
                    }
                },
            };
            self.chosen
                .retain(|k| !(k.code == symbol.code() && k.name == symbol.name()));
            self.chosen.push(Chosen {
                code: symbol.code().to_string(),
                name: symbol.name().to_string(),
                target,
            });
        }
        (self, not_taken)
    }

    /// The choice for `symbol` ([`with_choices`](Self::with_choices)), if any.
    fn chosen_for(&self, symbol: &Symbol) -> Option<&Chosen> {
        self.chosen
            .iter()
            .find(|c| c.code == symbol.code() && c.name == symbol.name())
    }

    /// Whether what `symbol` is drawn as was chosen for its map.
    pub fn is_chosen(&self, symbol: &Symbol) -> bool {
        self.chosen_for(symbol).is_some()
    }

    /// The line of the [`SymbolMap`] for `symbol`, one of `map`'s.
    fn crossref_for(&self, symbol: &Symbol, map: &Map) -> Option<&CrossRule> {
        let code = symbol.code();
        // A map drawn in the table's own set means by a code the set has what
        // the set does; one the set has not is a symbol its mappers added (a
        // club's rock pillar as an area), which the symbol map is for.
        if self.own_set(map) && self.id_of(code).is_some() {
            return None;
        }
        let name = symbol.name().trim().to_lowercase();
        let of_code = || self.crossref.iter().filter(move |r| r.code == code);
        of_code()
            .find(|r| r.name.as_deref().is_some_and(|n| name.starts_with(n)))
            .or_else(|| of_code().find(|r| r.name.is_none()))
    }

    /// Whether `map` is drawn in the table's own symbol set, whose codes the
    /// [`SymbolMap`] is not for: only those the set has not.
    fn own_set(&self, map: &Map) -> bool {
        map.symbol_set
            .as_deref()
            .is_some_and(|set| set.trim().eq_ignore_ascii_case(self.standard))
    }

    /// Whether `symbol`, one of `map`'s, becomes a work symbol
    /// ([`SymbolEntry::work`]), shown in the map or hidden.
    pub fn is_work(&self, symbol: &Symbol, map: &Map) -> bool {
        self.closest(symbol, map)
            .and_then(|(id, _)| self.get(id))
            .is_some_and(|e| e.work)
    }

    /// Whether the table's [`SymbolMap`] says to leave `symbol`, one of `map`'s,
    /// out.
    pub fn left_out(&self, symbol: &Symbol, map: &Map) -> bool {
        if let Some(c) = self.chosen_for(symbol) {
            return c.target.is_none();
        }
        self.crossref_for(symbol, map)
            .is_some_and(|r| r.targets.is_empty())
    }

    /// The line of the [`SymbolMap`] that matched `symbol`, for messages.
    pub fn crossref_line(&self, symbol: &Symbol, map: &Map) -> Option<usize> {
        if self.is_chosen(symbol) {
            return None;
        }
        self.crossref_for(symbol, map).map(|r| r.line)
    }

    /// The plain area of the table (one colour, no patterns) whose colour is
    /// closest to `rgb`, where one is close: what fills a middle which a symbol
    /// of the table leaves empty and a map's own symbol paints in that colour.
    pub fn closest_plain_area(&self, rgb: (f32, f32, f32)) -> Option<u16> {
        // Out of 1 in each of red, green and blue: about as far as one tint of a
        // standard's colour is from the next.
        const CLOSE: f32 = 0.1;
        let distance = |c: (f32, f32, f32)| {
            ((c.0 - rgb.0).powi(2) + (c.1 - rgb.1).powi(2) + (c.2 - rgb.2).powi(2)).sqrt()
        };
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.kind == SymbolKind::Area && !e.accepted)
            .filter_map(|(id, e)| Some((id, distance(e.fill_rgb?))))
            .filter(|&(_, d)| d <= CLOSE)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id as u16)
    }

    /// The table with this name ("ISOM 2017-2", "ISSprOM 2019-2"), as an archive
    /// records the layer it holds.
    pub fn by_name(name: &str) -> Option<SymbolTable> {
        [Standard::Isom, Standard::Issprom]
            .into_iter()
            .find(|s| s.name() == name)
            .map(SymbolTable::new)
    }

    /// The map the table's symbols are defined in, as the text of an `.omap`
    /// file: what a renderer draws the symbols from.
    pub fn reference(&self) -> &'static str {
        self.which.reference()
    }

    /// The width an object of `symbol`, one of `map`'s, is stored at once it is
    /// the table's `id` ([`TileObject::width`](crate::mot::TileObject::width)):
    /// for a symbol drawn at each object's own width, the width of the widest
    /// line `symbol` draws, in micrometres, as narrow as `id` draws at least and as
    /// wide as it draws at most ([`SymbolEntry::max_width`]); 0 where that is `id`'s
    /// own, and for any other symbol.
    pub fn object_width(&self, id: u16, symbol: &Symbol, map: &Map) -> u32 {
        let Some(entry) = self.get(id) else {
            return 0;
        };
        entry.stored_width(micrometres(widest_line(symbol, map)))
    }

    /// How wide, in mm, the table's `id` draws an object of `symbol`, one of `map`'s:
    /// as wide as its line is in the map for a symbol drawn at each object's own
    /// width ([`object_width`](Self::object_width)), else its own width.
    pub fn drawn_width(&self, id: u16, symbol: &Symbol, map: &Map) -> f64 {
        let Some(entry) = self.get(id) else {
            return 0.0;
        };
        match self.object_width(id, symbol, map) {
            0 => entry.width,
            width => f64::from(width) / 1000.0,
        }
    }

    /// Half the width, in mm, the table's `id` draws an object of `symbol`, one of
    /// `map`'s, its borders out to their outer edges: [`SymbolEntry::footprint`] at
    /// the width it is drawn ([`drawn_width`](Self::drawn_width)).
    pub fn drawn_footprint(&self, id: u16, symbol: &Symbol, map: &Map) -> f64 {
        let Some(entry) = self.get(id) else {
            return 0.0;
        };
        entry.footprint + (self.drawn_width(id, symbol, map) - entry.width).max(0.0) / 2.0
    }

    /// The `<symbol>` element of the table's `id`, as the reference map spells
    /// it, drawn `width` micrometres wide ([`at_width`]) with the file id
    /// `file_id`: what an object of it that has a width of its own is drawn
    /// with in a Mapper file. `None` for a symbol that is not drawn at each
    /// object's width, or a width of 0.
    pub fn widened_xml(&self, id: u16, width: u32, file_id: i32) -> Option<String> {
        self.widener(id)?.xml(width, file_id)
    }

    /// What draws the table's `id` at the widths of its objects, for a symbol
    /// drawn at each object's own width.
    pub fn widener(&self, id: u16) -> Option<Widener> {
        let entry = self.get(id).filter(|e| e.free_width)?;
        Some(Widener {
            reference: self.reference(),
            code: entry.code.clone(),
            width: micrometres(entry.width),
        })
    }

    /// Which standard a map is drawn to. What the map says it is, where it says;
    /// otherwise its scale, where only one standard has it: 1:7500 or smaller is
    /// ISOM, 1:5000 or larger ISSprOM. Between, or with no scale, the table whose
    /// symbols its objects use: a symbol with the code of a table's counts for it
    /// (`101.0`, as OCAD numbers the symbol a set has as `101`, as `101`), and
    /// again if the name is the same too, by the number of objects it has; a tie,
    /// 1:6000 or larger is sprint.
    ///
    /// The scale before the symbols: a forest map in a set of OCAD's has codes of
    /// either standard (a Swedish 1:15000's 11572 cliffs without tags, `202.1`, a
    /// line as ISSprOM's 202.1 is and ISOM's is not, made it a sprint map, drawn
    /// with ISSprOM's 1:4000 symbols: a quarter of their size on the ground).
    pub fn detect(map: &Map) -> Standard {
        if let Some(set) = &map.symbol_set {
            let set = set.to_ascii_lowercase();
            if set.contains("issprom") {
                return Standard::Issprom;
            }
            if set.contains("isom") {
                return Standard::Isom;
            }
        }
        match map.scale_denominator {
            s if s >= 7500 => return Standard::Isom,
            s if s > 0 && s <= 5000 => return Standard::Issprom,
            _ => {}
        }
        let mut objects = vec![0usize; map.symbols.len()];
        for o in &map.objects {
            if let Some(i) = o.symbol_index {
                objects[i] += 1;
            }
        }
        let score = |table: &SymbolTable| -> usize {
            let mut total = 0;
            for (i, symbol) in map.symbols.iter().enumerate() {
                if objects[i] == 0 || !symbol.is_visible() {
                    continue;
                }
                let kind = SymbolKind::of(symbol, map);
                let code = symbol.code();
                let id = table
                    .id_of(code)
                    .or_else(|| table.id_of(code.strip_suffix(".0")?));
                let Some(entry) = id.and_then(|id| table.get(id)) else {
                    continue;
                };
                if entry.kind != kind {
                    continue;
                }
                let same_name = entry.name.eq_ignore_ascii_case(symbol.name());
                total += objects[i] * (1 + usize::from(same_name));
            }
            total
        };
        let (isom, issprom) = (score(&SymbolTable::isom()), score(&SymbolTable::issprom()));
        match isom.cmp(&issprom) {
            std::cmp::Ordering::Greater => Standard::Isom,
            std::cmp::Ordering::Less => Standard::Issprom,
            std::cmp::Ordering::Equal
                if map.scale_denominator > 0 && map.scale_denominator <= 6000 =>
            {
                Standard::Issprom
            }
            std::cmp::Ordering::Equal => Standard::Isom,
        }
    }

    /// How many symbols the table has.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the table has no symbols.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The symbol with this id.
    pub fn get(&self, id: u16) -> Option<&SymbolEntry> {
        self.entries.get(usize::from(id))
    }

    /// The line that outlines an area of the table's `area` (an id of it) where
    /// the area does not draw its outline itself, as a line of its own: a line
    /// of the standard's coded as one of the area's (709.1 and 709.2 for 709),
    /// named its outline, boundary or border, and not deprecated (714.2, from
    /// when 714 was stored so: ISSprOM's 714 draws its own). Of several,
    /// the one dashed as `dashed` says, then the one whose width is nearest
    /// `width` (mm). `None` for an area that outlines itself, or has no such
    /// line.
    pub fn outline_of(&self, area: u16, dashed: bool, width: f64) -> Option<u16> {
        let entry = self.get(area)?;
        if entry.kind != SymbolKind::Area || entry.outlined {
            return None;
        }
        let prefix = format!("{}.", entry.code);
        let named = |name: &str| {
            let name = name.to_lowercase();
            [
                "outline",
                "boundary",
                "border line",
                "bank line",
                "bounding line",
            ]
            .iter()
            .any(|word| name.contains(word))
        };
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.kind == SymbolKind::Line
                    && !e.accepted
                    && !e.deprecated
                    && e.code.starts_with(&prefix)
                    && named(&e.name)
            })
            .min_by(|(_, a), (_, b)| {
                (a.spaced != dashed)
                    .cmp(&(b.spaced != dashed))
                    .then((a.width - width).abs().total_cmp(&(b.width - width).abs()))
            })
            .map(|(id, _)| id as u16)
    }

    /// The line that edges an area of the table's `area` (an id of it), as a
    /// line of its own: a line of the standard's coded under the area's own
    /// number (501 for 501.5), named an edge, not dashed and not deprecated;
    /// of several, the one coded first. ISSprOM's step or edge of paved area
    /// (501.1) for its paved areas (501.5, 501.11). `None` for an area that
    /// outlines itself, or has no such line (ISOM's paved area).
    pub fn edge_of(&self, area: u16) -> Option<u16> {
        let entry = self.get(area)?;
        if entry.kind != SymbolKind::Area || entry.outlined {
            return None;
        }
        let number = entry.code.split('.').next()?;
        let prefix = format!("{number}.");
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.kind == SymbolKind::Line
                    && !e.accepted
                    && !e.deprecated
                    && !e.spaced
                    && e.code.starts_with(&prefix)
                    && e.name.to_lowercase().contains("edge")
            })
            .min_by(|(_, a), (_, b)| a.code.cmp(&b.code))
            .map(|(id, _)| id as u16)
    }

    /// The coarsest zoom any symbol appears at: above it a tile has no objects,
    /// only coverage.
    pub fn min_object_zoom(&self) -> u8 {
        self.entries
            .iter()
            .map(|e| e.rule.min_zoom)
            .min()
            .unwrap_or(14)
    }

    /// The generalisation rule of the symbol with this id: the neutral one, which
    /// keeps everything from the finest zoom only, for an id the table lacks.
    pub fn rule(&self, id: u16) -> ZoomRule {
        self.get(id).map_or(
            ZoomRule {
                min_zoom: 14,
                min_size_px: 0.0,
                simplify_px: 0.0,
            },
            |e| e.rule,
        )
    }

    /// The id of the symbol with this code.
    pub fn id_of(&self, code: &str) -> Option<u16> {
        self.by_code.get(code).copied()
    }

    /// The symbol of this table that looks most like `symbol`, one of `map`'s,
    /// which is usually of another edition or another standard. In order: what
    /// the table's [`SymbolMap`] says; the same code; the code of the symbol
    /// this is a variant of ("302.1" is a variant of "302"); the same name.
    /// Each must draw the same [kind](SymbolKind) of thing. `None` where
    /// nothing is close, or the symbol map leaves it out, and the object has to
    /// be dropped.
    pub fn closest(&self, symbol: &Symbol, map: &Map) -> Option<(u16, Match)> {
        self.closest_of_kind(symbol, map, SymbolKind::of(symbol, map))
    }

    /// For a point symbol of `map`'s which the standard has no point for, the
    /// area the standard draws the same thing with (a single dot of broken
    /// ground is broken ground, 113), found as [`closest`](Self::closest) finds
    /// a symbol, but among the areas; `None` for any other symbol.
    pub fn area_for_point(&self, symbol: &Symbol, map: &Map) -> Option<(u16, Match)> {
        if SymbolKind::of(symbol, map) != SymbolKind::Point || self.closest(symbol, map).is_some() {
            return None;
        }
        if self.left_out(symbol, map) {
            return None;
        }
        self.closest_of_kind(symbol, map, SymbolKind::Area)
    }

    /// [`closest`](Self::closest), among the symbols of `kind`.
    fn closest_of_kind(
        &self,
        symbol: &Symbol,
        map: &Map,
        kind: SymbolKind,
    ) -> Option<(u16, Match)> {
        let fits = |id: u16| {
            self.get(id)
                .is_some_and(|e| e.kind == kind && !e.deprecated)
        };
        // A symbol the standard only accepts, or a work symbol, by a symbol map's
        // line alone, or by its code in a map of the set's own.
        let standard = |id: u16| self.get(id).is_some_and(|e| !e.accepted && !e.work);
        // A deprecated symbol another one is now (Mapper's 501.8, a path 3 m wide)
        // is that one (501.6, as wide as the map draws it).
        let now = |id: u16| self.get(id).and_then(|e| e.replaced_by).unwrap_or(id);

        // Chosen for the map: that or nothing.
        if let Some(c) = self.chosen_for(symbol) {
            return c
                .target
                .map(now)
                .filter(|&id| fits(id))
                .map(|id| (id, Match::Chosen));
        }
        if let Some(rule) = self.crossref_for(symbol, map) {
            if rule.targets.is_empty() {
                return None;
            }
            let width = widest_line(symbol, map);
            // The map's look, where several draw a line that wide (the footpaths,
            // at any width): borders dashed or not, then the colour of the middle.
            let dashed = crate::mot_adapt::dashed_edge(symbol, map);
            let body = crate::mot_adapt::body(symbol, map)
                .and_then(|(color, _, _)| map.color(color))
                .map(|c| c.rgb);
            let unlike = |e: &SymbolEntry| -> (bool, f32) {
                let colour = match (e.body_rgb, body) {
                    (Some(a), Some(b)) => {
                        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) + (a.2 - b.2).powi(2)).sqrt()
                    }
                    (None, None) => 0.0,
                    _ => f32::INFINITY,
                };
                (e.dashed != dashed, colour)
            };
            let nearest = rule
                .targets
                .iter()
                .copied()
                .map(now)
                .filter(|&id| fits(id))
                .min_by(|&a, &b| {
                    let (a, b) = (&self.entries[usize::from(a)], &self.entries[usize::from(b)]);
                    let (off_a, off_b) = (a.off_width(width), b.off_width(width));
                    if (off_a - off_b).abs() > 1e-9 {
                        return off_a.total_cmp(&off_b);
                    }
                    let (a, b) = (unlike(a), unlike(b));
                    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
                });
            if let Some(id) = nearest {
                return Some((id, Match::Table));
            }
        }

        // A map drawn in the table's own set has the symbols it accepts as the set
        // has them: one of them is itself (a piece of the maps sent back).
        let own = self.own_set(map);
        let mut code = symbol.code();
        if let Some(id) = self
            .id_of(code)
            .map(now)
            .filter(|&id| fits(id) && (standard(id) || own))
        {
            return Some((id, Match::Code));
        }
        while let Some(dot) = code.rfind('.') {
            code = &code[..dot];
            if let Some(id) = self.id_of(code).filter(|&id| fits(id) && standard(id)) {
                return Some((id, Match::Parent));
            }
        }
        let name = symbol.name();
        if !name.is_empty() {
            let found = self.entries.iter().position(|e| {
                e.kind == kind
                    && !e.accepted
                    && !e.work
                    && !e.deprecated
                    && e.name.eq_ignore_ascii_case(name)
            });
            if let Some(i) = found {
                return Some((i as u16, Match::Name));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{AreaSymbol, CombinedSymbol, LineSymbol, PartRef, PointSymbol};

    #[test]
    fn the_isom_table_has_the_standards_symbols() {
        let table = SymbolTable::isom();
        assert!(table.len() > 100, "{} symbols", table.len());
        let building = table.id_of("521").expect("buildings are symbol 521");
        assert_eq!(table.get(building).unwrap().kind, SymbolKind::Area);
    }

    /// Both sets have the club's work symbols (Ori to-do #14), hidden: a symbol of
    /// a map in another set becomes one only by the symbol map, never by its code
    /// or its name.
    #[test]
    fn both_sets_have_the_work_symbols_hidden() {
        for table in [SymbolTable::issprom(), SymbolTable::isom()] {
            let (reference, _) = read_xml_map_str(table.reference()).unwrap();
            for (code, kind) in [
                ("901", SymbolKind::Point),
                ("902", SymbolKind::Line),
                ("903", SymbolKind::Point),
            ] {
                let id = table.id_of(code).unwrap();
                let entry = table.get(id).unwrap();
                assert!(entry.work && !entry.accepted && !entry.deprecated, "{code}");
                assert_eq!(entry.kind, kind);
                let symbol = reference.symbols.iter().find(|s| s.code() == code).unwrap();
                assert!(symbol.is_hidden() && !symbol.is_visible());
                assert!(table.is_work(symbol, &reference));

                let (mut other, _) = read_xml_map_str(table.reference()).unwrap();
                other.symbol_set = Some("OCD".into());
                let symbol = other.symbols.iter().find(|s| s.code() == code).unwrap();
                assert!(!table.is_work(symbol, &other), "{code} by its code or name");
            }
            assert_eq!(table.entries.iter().filter(|e| e.work).count(), 3);
        }
    }

    #[test]
    fn a_table_is_found_by_its_name_and_has_its_own_symbols() {
        for name in ["ISOM 2017-2", "ISSprOM 2019-2"] {
            let table = SymbolTable::by_name(name).unwrap();
            assert_eq!(table.standard, name);
            assert!(table.len() > 100);
        }
        assert!(SymbolTable::by_name("ISOM 2000").is_none());
        assert_ne!(
            SymbolTable::isom().reference().len(),
            SymbolTable::issprom().reference().len()
        );
    }

    #[test]
    fn the_standard_of_a_map_is_what_it_says_or_what_its_symbols_are() {
        let (mut map, _) = read_xml_map_str(SymbolTable::issprom().reference()).unwrap();
        map.symbol_set = Some("ISSprOM 2019-2".into());
        assert_eq!(SymbolTable::detect(&map), Standard::Issprom);
        map.symbol_set = Some("ISOM 2017-2".into());
        assert_eq!(SymbolTable::detect(&map), Standard::Isom);
        // Saying nothing, a scale only one standard has decides, whatever its
        // symbols: ISSprOM's at 1:15000 are a forest map's, ISOM's at 1:4000 a
        // sprint map's.
        map.symbol_set = None;
        assert!(!map.objects.is_empty());
        map.scale_denominator = 15000;
        assert_eq!(SymbolTable::detect(&map), Standard::Isom);
        map.scale_denominator = 7500;
        assert_eq!(SymbolTable::detect(&map), Standard::Isom);
        let (mut isom, _) = read_xml_map_str(SymbolTable::isom().reference()).unwrap();
        isom.symbol_set = None;
        assert!(!isom.objects.is_empty());
        isom.scale_denominator = 4000;
        assert_eq!(SymbolTable::detect(&isom), Standard::Issprom);
        // Between, it is the symbols the objects use.
        map.scale_denominator = 6000;
        assert_eq!(SymbolTable::detect(&map), Standard::Issprom);
        isom.scale_denominator = 6000;
        assert_eq!(SymbolTable::detect(&isom), Standard::Isom);
        // With no objects either, it is the scale.
        map.objects.clear();
        map.scale_denominator = 6000;
        assert_eq!(SymbolTable::detect(&map), Standard::Issprom);
        map.scale_denominator = 0;
        assert_eq!(SymbolTable::detect(&map), Standard::Isom);
    }

    #[test]
    fn a_code_as_ocad_numbers_it_counts_for_the_symbol_it_is() {
        // ISOM's own symbols, numbered as OCAD's sets do (`101.0` for `101`), with
        // no scale to go by: they are ISOM's still.
        let text = SymbolTable::isom().reference();
        let mut ocad = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(at) = rest.find(" code=\"") {
            let start = at + " code=\"".len();
            let end = start + rest[start..].find('"').unwrap();
            ocad.push_str(&rest[..end]);
            if !rest[start..end].contains('.') {
                ocad.push_str(".0");
            }
            rest = &rest[end..];
        }
        ocad.push_str(rest);
        let (mut map, _) = read_xml_map_str(&ocad).unwrap();
        assert!(map.symbols.iter().any(|s| s.code() == "101.0"));
        map.symbol_set = None;
        map.scale_denominator = 0;
        assert_eq!(SymbolTable::detect(&map), Standard::Isom);
    }

    #[test]
    fn rules_put_the_large_and_the_important_first() {
        let table = SymbolTable::isom();
        let zoom = |code: &str| table.rule(table.id_of(code).unwrap()).min_zoom;
        // An index contour is read before a plain one, roads before paths, large
        // water before buildings, and a tree only at the finest zoom.
        assert!(zoom("102") < zoom("101"));
        assert!(zoom("503") < zoom("505"));
        assert!(zoom("301") < zoom("521"));
        assert_eq!(zoom("418"), 14);
        for id in 0..table.len() as u16 {
            let rule = table.rule(id);
            assert!((11..=14).contains(&rule.min_zoom), "{:?}", table.get(id));
            let kind = table.get(id).unwrap().kind;
            if matches!(kind, SymbolKind::Point | SymbolKind::Text) {
                assert_eq!((rule.min_size_px, rule.simplify_px), (0.0, 0.0));
            } else {
                assert!(rule.min_size_px > 0.0 && rule.simplify_px > 0.0);
            }
        }
    }

    #[test]
    fn dashed_lines_and_lines_with_symbols_along_them_are_kept_whole() {
        let table = SymbolTable::isom();
        let whole = |code: &str| table.get(table.id_of(code).unwrap()).unwrap().whole;
        // A contour is a plain line; a power line has its pylons along it, a
        // cliff its ticks, and a fence its dashes.
        assert!(!whole("101"));
        assert!(whole("510"));
        let wholes = (0..table.len() as u16)
            .filter(|&i| table.get(i).unwrap().whole)
            .count();
        assert!(wholes > 5 && wholes < table.len() / 2, "{wholes}");
    }

    #[test]
    fn a_variant_shares_the_rule_of_its_family() {
        assert_eq!(
            zoom_rule("301.1", SymbolKind::Area),
            zoom_rule("301", SymbolKind::Area)
        );
    }

    #[test]
    fn a_variant_falls_back_to_the_symbol_it_varies() {
        let table = SymbolTable::isom();
        let entry = table
            .entries
            .iter()
            .find(|e| e.kind == SymbolKind::Point && !e.code.contains('.'))
            .unwrap();
        let symbol = Symbol::Point(PointSymbol {
            code: format!("{}.77", entry.code),
            name: "no such name".into(),
            ..Default::default()
        });
        let (id, how) = table.closest(&symbol, &Map::default()).unwrap();
        assert_eq!(table.get(id).unwrap().code, entry.code);
        assert_eq!(how, Match::Parent);
    }

    #[test]
    fn the_same_code_of_the_wrong_kind_is_not_a_match() {
        let table = SymbolTable::isom();
        // 521 is an area; a point symbol with that code and no known name
        // must not become a building.
        let symbol = Symbol::Point(PointSymbol {
            code: "521".into(),
            name: "no such name".into(),
            ..Default::default()
        });
        assert!(table.closest(&symbol, &Map::default()).is_none());
    }

    #[test]
    fn the_isom_table_is_revision_6_of_2024() {
        let table = SymbolTable::isom();
        let name = |code: &str| table.get(table.id_of(code).unwrap()).unwrap().name.clone();
        assert_eq!(name("105.1"), "Earth wall");
        assert_eq!(name("105.2"), "Retaining earth wall");
        assert_eq!(name("203.1"), "Rocky pit or cave");
        assert_eq!(name("203.2"), "Dangerous pit");
        assert_eq!(name("513.1"), "Wall");
        assert_eq!(name("513.2"), "Retaining wall");
        assert_eq!(name("715"), "Continuing point after map exchange");
        // Renumbered, or of earlier editions (ISOM 2000, the first of 2017, the
        // striped 520): not in it.
        for code in [
            "105", "513", "411", "502.1", "520.2", "520.3", "104.9", "203.9",
        ] {
            assert!(table.id_of(code).is_none(), "{code}");
        }
    }

    /// A map in the table's own set, Mapper's ISOM 2017-2, with a symbol of its
    /// mappers' (a rock pillar drawn as an area, 202.4): the symbol map says
    /// what it is. For a code the set has, the set says.
    #[test]
    fn a_map_of_the_tables_own_set_has_its_own_symbols_from_the_symbol_map() {
        let table = SymbolTable::isom()
            .with_symbol_map(
                &SymbolMap::parse("[ISOM 2017-2]\n202.4 206\n212.1 \"Roccia\" 214\n202 -\n")
                    .unwrap(),
            )
            .unwrap();
        let own = Map {
            symbol_set: Some("ISOM 2017-2".into()),
            ..Map::default()
        };
        let pillar = area("202.4", "Pilastro di roccia o parete");
        assert_eq!(
            code_of(&table, &pillar, &own),
            Some(("206".into(), Match::Table))
        );
        let rock = area("212.1", "Roccia affiorante");
        assert_eq!(
            code_of(&table, &rock, &own),
            Some(("214".into(), Match::Table))
        );
        // Not named as the line says: the symbol it is a variant of.
        let stony = area("212.1", "Stony ground, fight, part");
        assert_eq!(
            code_of(&table, &stony, &own),
            Some(("212".into(), Match::Parent))
        );
        let cliff = line("202", "Cliff", 0.25);
        assert_eq!(
            code_of(&table, &cliff, &own),
            Some(("202".into(), Match::Code))
        );
    }

    #[test]
    fn something_unlike_everything_is_dropped() {
        let table = SymbolTable::isom();
        let symbol = Symbol::Point(PointSymbol {
            code: "9999".into(),
            name: "no such name".into(),
            ..Default::default()
        });
        assert!(table.closest(&symbol, &Map::default()).is_none());
    }

    #[test]
    fn a_combined_symbol_draws_an_area_if_any_part_fills_one() {
        // A paved area with its border: an area and a line.
        let mut map = Map::default();
        map.symbols.push(Symbol::Line(LineSymbol::default()));
        let paved = Symbol::Combined(CombinedSymbol {
            parts: vec![PartRef::Shared(0), PartRef::Private(0)],
            owned_parts: vec![Symbol::Area(AreaSymbol::default())],
            ..Default::default()
        });
        assert_eq!(SymbolKind::of(&paved, &map), SymbolKind::Area);
        // Rails and sleepers: lines only.
        let railway = Symbol::Combined(CombinedSymbol {
            parts: vec![PartRef::Shared(0), PartRef::Private(0)],
            owned_parts: vec![Symbol::Line(LineSymbol::default())],
            ..Default::default()
        });
        assert_eq!(SymbolKind::of(&railway, &map), SymbolKind::Line);
    }

    #[test]
    fn a_line_never_becomes_a_symbol_that_fills() {
        // ISSprOM's 501 is a paved area with its border, a combined symbol. A
        // map's own road line coded as a variant of it ("501.0.5") must not be
        // stored as 501, or each road would be drawn as the polygon it outlines.
        let table = SymbolTable::issprom();
        let paved = table.get(table.id_of("501").unwrap()).unwrap();
        assert_eq!(paved.kind, SymbolKind::Area);
        let road = Symbol::Line(LineSymbol {
            code: "501.0.5".into(),
            name: "Traffico".into(),
            ..Default::default()
        });
        let found = table.closest(&road, &Map::default());
        assert!(
            found.is_none_or(|(id, _)| table.get(id).unwrap().kind == SymbolKind::Line),
            "{:?}",
            found.map(|(id, _)| table.get(id).unwrap())
        );
        // An area of the same family still is one.
        let area = Symbol::Area(AreaSymbol {
            code: "501.0.1".into(),
            name: "Paved area, urban".into(),
            ..Default::default()
        });
        let (id, how) = table.closest(&area, &Map::default()).unwrap();
        assert_eq!(
            (table.get(id).unwrap().code.as_str(), how),
            ("501", Match::Parent)
        );
    }

    fn line(code: &str, name: &str, width: f64) -> Symbol {
        Symbol::Line(LineSymbol {
            code: code.into(),
            name: name.into(),
            line_width: width,
            ..Default::default()
        })
    }

    fn area(code: &str, name: &str) -> Symbol {
        Symbol::Area(AreaSymbol {
            code: code.into(),
            name: name.into(),
            ..Default::default()
        })
    }

    const CLUB: &str = "
        # a club's set
        [ISSprOM 2019-2]
        501.0.5 \"Traffico\"  501.16
        501.0.5             501.6 501.16 505 505.11   # by look, at any width
        501.0.9             501.6 501.7 501.8 501.9   # Mapper's old footprints
        501.2               512.3
        602                 -
        708                 710.1
        [ISOM 2017-2]
        501.0.5             501
    ";

    fn club_table() -> SymbolTable {
        SymbolTable::issprom()
            .with_symbol_map(&SymbolMap::parse(CLUB).unwrap())
            .unwrap()
    }

    fn code_of(table: &SymbolTable, symbol: &Symbol, map: &Map) -> Option<(String, Match)> {
        table
            .closest(symbol, map)
            .map(|(id, how)| (table.get(id).unwrap().code.clone(), how))
    }

    /// The club's paths (Bololecchio's): a paved one in brown 30% with solid
    /// borders, "Traffico" in brown 50% with none, an unpaved one in brown 30%
    /// with dashed borders, and the same in brown 50%; each `width` mm wide.
    fn club_paths(width: f64) -> Map {
        let w = (width * 1000.0).round() as i64;
        let line = |id: usize, name: &str, color: usize, border: &str| {
            format!(
                r#"<symbol type="2" id="{id}" code="501.0.5" name="{name}"><line_symbol color="{color}" line_width="{w}" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0">{border}</line_symbol></symbol>"#
            )
        };
        let solid = r#"<borders><border color="0" width="100" shift="50"/></borders>"#;
        let dashed = r#"<borders><border color="0" width="100" shift="50" dashed="true" dash_length="2000" break_length="250"/></borders>"#;
        let symbols = [
            line(0, "Paved road, footpath or track, urban", 1, solid),
            line(1, "Traffico", 2, ""),
            line(2, "Unpaved, footpath", 1, dashed),
            line(3, "Unpaved, footpath, heavy", 2, dashed),
        ];
        let xml = format!(
            r#"<map><colors count="3"><color priority="0" name="Nero" c="0" m="0" y="0" k="1" opacity="1"/><color priority="1" name="Marrone 30%" c="0" m="0.168" y="0.3" k="0.054" opacity="1"/><color priority="2" name="Marrone 50%" c="0" m="0.28" y="0.5" k="0.09" opacity="1"/></colors><symbols count="4">{}</symbols><parts count="1" current="0"><part name="default"><objects count="0"></objects></part></parts></map>"#,
            symbols.concat()
        );
        read_xml_map_str(&xml).unwrap().0
    }

    #[test]
    fn a_symbol_map_picks_the_footpath_that_looks_like_the_maps() {
        // All four are as wide as can be at any width from 0.35 to 2.5 mm: the
        // borders dashed or not, then the brown, say which.
        let table = club_table();
        for width in [0.35, 0.45, 0.7, 1.2, 2.5] {
            let map = club_paths(width);
            for (symbol, code) in map.symbols.iter().zip(["501.6", "501.16", "505", "505.11"]) {
                assert_eq!(
                    code_of(&table, symbol, &map),
                    Some((code.to_string(), Match::Table)),
                    "{} at {width}",
                    symbol.name()
                );
            }
        }
        // A footprint of Mapper's in a line is the path it is now.
        let road = line("501.0.9", "Paved road", 0.75);
        assert_eq!(
            code_of(&table, &road, &Map::default()),
            Some(("501.6".to_string(), Match::Table))
        );
    }

    #[test]
    fn a_symbol_map_picks_the_footprint_closest_in_width() {
        // Of symbols drawn at one width, the closest: the boundary of an area not
        // to enter, the standard's 0.1 mm or the 0.14 mm it accepts.
        let table = SymbolTable::issprom()
            .with_symbol_map(&SymbolMap::parse("[ISSprOM 2019-2]\n520.0 520.1 520.1.90\n").unwrap())
            .unwrap();
        let map = Map::default();
        for (width, code) in [(0.1, "520.1"), (0.15, "520.1.90")] {
            let boundary = line("520.0", "Boundary", width);
            assert_eq!(
                code_of(&table, &boundary, &map),
                Some((code.to_string(), Match::Table)),
                "{width}"
            );
        }
    }

    #[test]
    fn a_line_with_a_name_comes_before_the_code_alone() {
        let table = club_table();
        let road = line("501.0.5", "traffico intenso", 0.7);
        assert_eq!(
            code_of(&table, &road, &Map::default()),
            Some(("501.16".to_string(), Match::Table))
        );
    }

    #[test]
    fn a_symbol_map_line_of_another_kind_falls_back_to_the_code() {
        let table = club_table();
        let map = Map::default();
        // An area 501.2 is the old multilevel; there is no line among the
        // targets, so a line 501.2 is the standard's own.
        assert_eq!(
            code_of(&table, &area("501.2", "Multilevel"), &map),
            Some(("512.3".to_string(), Match::Table))
        );
        assert_eq!(
            code_of(&table, &line("501.2", "Step", 0.1), &map),
            Some(("501.2".to_string(), Match::Code))
        );
        assert_eq!(
            code_of(&table, &line("708", "Uncrossable boundary", 1.0), &map),
            Some(("708".to_string(), Match::Code))
        );
    }

    #[test]
    fn a_symbol_the_standard_only_accepts_is_matched_by_a_symbol_map_alone() {
        let table = SymbolTable::issprom();
        let accepted: Vec<&str> = table
            .entries
            .iter()
            .filter(|e| e.accepted)
            .map(|e| e.code.as_str())
            .collect();
        assert_eq!(
            accepted,
            ["520.1.90", "532.6.90", "513.1.90", "113.1.90", "210.1.90", "505.1.90"]
        );
        // Its own code and its own name are not enough.
        let line_of = |code: &str| {
            let e = table.get(table.id_of(code).unwrap()).unwrap();
            line(code, &e.name, e.width)
        };
        let map = Map::default();
        assert_eq!(
            code_of(&table, &line_of("520.1.90"), &map),
            Some(("520.1".to_string(), Match::Parent))
        );
        let named = line(
            "999.9",
            &table.get(table.id_of("532.6.90").unwrap()).unwrap().name,
            0.4,
        );
        assert_eq!(code_of(&table, &named, &map), None);
        // In a map of the table's own set, its code is: the set has it.
        let own = Map {
            symbol_set: Some("ISSprOM 2019-2".into()),
            ..Map::default()
        };
        assert_eq!(
            code_of(&table, &line_of("520.1.90"), &own),
            Some(("520.1.90".to_string(), Match::Code))
        );
        assert_eq!(code_of(&table, &named, &own), None, "not by name");
        // A symbol map's line is.
        let mapped = SymbolTable::issprom()
            .with_symbol_map(
                &SymbolMap::parse("[ISSprOM 2019-2]\n520.1 \"Bordo\" 520.1.90\n").unwrap(),
            )
            .unwrap();
        assert_eq!(
            code_of(&mapped, &line("520.1", "Bordo privato", 0.14), &map),
            Some(("520.1.90".to_string(), Match::Table))
        );
        // The club's edge of an unpaved area (Ori to-do #74): 505's edge alone, not
        // the step of a paved area at a lower level.
        let edge = SymbolTable::issprom()
            .with_symbol_map(&SymbolMap::parse("[ISSprOM 2019-2]\n505.2 505.1.90\n").unwrap())
            .unwrap();
        assert_eq!(
            code_of(&edge, &line("505.2", "bordo sterrati", 0.1), &map),
            Some(("505.1.90".to_string(), Match::Table))
        );
    }

    #[test]
    fn a_symbol_map_can_leave_a_symbol_out() {
        let table = club_table();
        let mark = Symbol::Point(PointSymbol {
            code: "602".into(),
            name: "Registration mark".into(),
            ..Default::default()
        });
        assert!(table.closest(&mark, &Map::default()).is_none());
        assert!(table.left_out(&mark, &Map::default()));
        assert!(!table.left_out(&area("501.2", "Multilevel"), &Map::default()));
    }

    #[test]
    fn a_symbol_chosen_for_a_map_is_drawn_as_chosen_before_the_symbol_map() {
        let point = |code: &str, name: &str| {
            Symbol::Point(PointSymbol {
                code: code.into(),
                name: name.into(),
                ..Default::default()
            })
        };
        let map = Map {
            symbols: vec![
                line("106.0", "Earth bank", 0.25),
                area("501.2", "Multilevel"),
                point("602", "Registration mark"),
                point("999", "Something of ours"),
                point("998", "A spot"),
            ],
            ..Default::default()
        };
        let choice = |index: usize, code: &str, to: Option<&str>| Choice {
            index,
            code: code.into(),
            to: to.map(str::to_string),
        };
        let (table, not_taken) = club_table().with_choices(
            &map,
            &[
                choice(0, "106.0", Some("101")),
                choice(1, "501.2", None),
                choice(2, "602", Some("109")),
                choice(3, "999", Some("113")),
                choice(4, "997", Some("109")),
                choice(4, "998", Some("1234")),
            ],
        );
        assert_eq!(not_taken.len(), 2, "{not_taken:?}");
        assert!(not_taken[0].contains("no such symbol"), "{not_taken:?}");
        assert!(not_taken[1].contains("1234"), "{not_taken:?}");
        let s = &map.symbols;
        // Before the symbol map (501.2 is 512.3 there; 602 left out).
        assert_eq!(
            code_of(&table, &s[0], &map),
            Some(("101".into(), Match::Chosen))
        );
        assert_eq!(table.crossref_line(&s[0], &map), None);
        assert!(table.closest(&s[1], &map).is_none());
        assert!(table.left_out(&s[1], &map));
        assert_eq!(
            code_of(&table, &s[2], &map),
            Some(("109".into(), Match::Chosen))
        );
        assert!(!table.left_out(&s[2], &map));
        // A point chosen to be an area is the area.
        assert!(table.closest(&s[3], &map).is_none());
        let (id, how) = table.area_for_point(&s[3], &map).unwrap();
        assert_eq!(
            (table.get(id).unwrap().code.as_str(), how),
            ("113", Match::Chosen)
        );
        // Not chosen: as before.
        assert!(!table.is_chosen(&s[4]));
        // A symbol of the same code and another name is not.
        assert_eq!(
            code_of(&table, &area("501.2", "Multilevel, ours"), &map),
            Some(("512.3".into(), Match::Table))
        );
    }

    #[test]
    fn a_map_drawn_to_the_standard_is_matched_by_its_codes() {
        let table = club_table();
        let map = Map {
            symbol_set: Some("ISSprOM 2019-2".into()),
            ..Default::default()
        };
        assert_eq!(
            code_of(&table, &area("501.2", "Multilevel"), &map),
            Some(("501".to_string(), Match::Parent))
        );
    }

    #[test]
    fn a_symbol_map_section_is_for_its_standard_only() {
        let isom = SymbolTable::isom()
            .with_symbol_map(&SymbolMap::parse(CLUB).unwrap())
            .unwrap();
        let road = line("501.0.5", "Traffico", 0.7);
        assert_eq!(
            code_of(&isom, &road, &Map::default()).map(|(c, _)| c),
            isom.closest(&road, &Map::default())
                .map(|(id, _)| isom.get(id).unwrap().code.clone())
        );
        assert_ne!(
            code_of(&isom, &road, &Map::default()).map(|(_, how)| how),
            Some(Match::Table),
            "ISOM's 501 is an area, not a line"
        );
    }

    #[test]
    fn a_short_line_still_shows_its_dots_or_tags() {
        // Or a short passable wall is a plain line, a cliff its top line, an
        // uncrossable fence a wall.
        let (map, _) = read_xml_map_str(Standard::Issprom.reference()).unwrap();
        for code in ["104", "104.1", "201", "202.1", "513.1", "518"] {
            let symbol = map.symbols.iter().find(|s| s.code() == code).unwrap();
            let Symbol::Line(line) = symbol else {
                panic!("{code} is a line")
            };
            assert!(line.show_at_least_one_symbol, "{code}");
        }
    }

    #[test]
    fn a_paved_area_covers_the_outline_of_a_path_and_not_its_infill() {
        // A lower priority is drawn on top (Ori to-do #22). A path's infill
        // still covers the outline of another where two meet; the border of
        // 501 and the boundary of 520 stay above the paved areas.
        let (map, _) = read_xml_map_str(Standard::Issprom.reference()).unwrap();
        let symbol = |code: &str| map.symbols.iter().find(|s| s.code() == code).unwrap();
        let fill = |code: &str| match symbol(code) {
            Symbol::Area(a) => a.color,
            _ => panic!("{code} is an area"),
        };
        let line = |code: &str| match symbol(code) {
            Symbol::Line(l) => (l.color, l.border.color, l.right_border.color),
            _ => panic!("{code} is a line"),
        };
        let paved = fill("501.5").min(fill("501.11"));
        for code in [
            "501.6", "501.7", "501.8", "501.9", "501.16", "501.17", "501.18", "501.19", "505",
            "505.2", "505.11",
        ] {
            let (infill, left, right) = line(code);
            assert!(infill < paved, "{code}'s infill above the paved areas");
            assert!(left > fill("501.5") && left > fill("501.11"), "{code}");
            assert_eq!(left, right, "{code}");
            assert!(
                left < fill("520"),
                "{code}'s outline above an area not to enter"
            );
            assert!(left > infill, "{code}'s infill covers its outline");
        }
        for code in ["520.1", "520.1.90"] {
            assert!(line(code).0 < paved, "{code} above the paved areas");
        }
    }

    #[test]
    fn the_boundary_of_an_area_not_to_enter_covers_hedges_and_paths() {
        // Ori to-do #54: drawn in Black 100%, not in the road outline, so a
        // hedge or a path's infill along or across it does not cover it.
        let (map, _) = read_xml_map_str(Standard::Issprom.reference()).unwrap();
        let line = |code: &str| match map.symbols.iter().find(|s| s.code() == code) {
            Some(Symbol::Line(l)) => l.color,
            _ => panic!("{code} is a line"),
        };
        let black = line("513.1.90");
        for code in ["520.1", "520.1.90"] {
            let boundary = line(code);
            assert_eq!(boundary, black, "{code} in Black 100%");
            for over in ["411.1", "501.6", "501.16", "505", "505.11"] {
                assert!(boundary < line(over), "{over} covers {code}");
            }
        }
    }

    #[test]
    fn a_small_fountain_turns_as_it_stands() {
        // No north arrow beside 311 in ISSprOM 2019-2, unlike 313.
        let (map, _) = read_xml_map_str(Standard::Issprom.reference()).unwrap();
        let point = |code: &str| match map.symbols.iter().find(|s| s.code() == code) {
            Some(Symbol::Point(p)) => p.is_rotatable,
            _ => panic!("{code} is a point"),
        };
        assert!(point("311"));
        assert!(!point("313"));
    }

    #[test]
    fn a_bad_symbol_map_says_which_line() {
        for (text, says) in [
            ("501 501", "line 1: a line before any [standard] section"),
            (
                "[ISSprOM 2019]\n",
                "line 1: \"ISSprOM 2019\" is not a standard",
            ),
            ("[ISSprOM 2019-2]\n\n501.0.5", "line 3: no symbol to become"),
            (
                "[ISSprOM 2019-2]\n501 \"x 501",
                "line 2: a name without its closing quote",
            ),
            (
                "[ISSprOM 2019-2]\n501 - 501.5",
                "line 2: `-` is a line's only target",
            ),
        ] {
            let err = SymbolMap::parse(text).unwrap_err();
            assert!(err.starts_with(says), "{text:?}: {err}");
        }
        let unknown = SymbolMap::parse("[ISSprOM 2019-2]\n# none\n501.0.5 999.9").unwrap();
        let err = SymbolTable::issprom()
            .with_symbol_map(&unknown)
            .err()
            .unwrap();
        assert_eq!(err, "line 3: 999.9 is not a symbol of ISSprOM 2019-2");
    }

    #[test]
    fn a_stairway_is_one_symbol_drawn_as_wide_as_it_is() {
        let table = SymbolTable::issprom();
        let stairway = table.id_of("532").unwrap();
        let entry = table.get(stairway).unwrap();
        assert!(entry.free_width && !entry.deprecated);
        assert!((entry.width - 0.4).abs() < 1e-9, "{}", entry.width);
        // Mapper's other footprints stay for what was stored with them, and no
        // symbol becomes one: a map's 532.8 is a 532, as wide as the map draws it,
        // in a map of the set itself too.
        let map = Map::default();
        let own = Map {
            symbol_set: Some("ISSprOM 2019-2".into()),
            ..Map::default()
        };
        for code in ["532.7", "532.8", "532.9"] {
            let e = table.get(table.id_of(code).unwrap()).unwrap();
            assert!(e.deprecated && !e.free_width, "{code}");
            assert_eq!(e.replaced_by, Some(stairway), "{code}");
            let theirs = line(code, &e.name, e.width);
            for m in [&map, &own] {
                assert_eq!(
                    code_of(&table, &theirs, m),
                    Some(("532".to_string(), Match::Code)),
                    "{code}"
                );
            }
            assert_eq!(
                table.object_width(stairway, &theirs, &map),
                micrometres(e.width)
            );
        }
        // The narrowest is the symbol's own width, which an object does not keep;
        // a narrower one is drawn as narrow as the standard allows.
        for width in [0.4, 0.3] {
            assert_eq!(
                table.object_width(stairway, &line("532", "", width), &map),
                0
            );
        }
        assert_eq!(
            table.object_width(stairway, &line("532.3.1", "Scala largona", 1.4), &map),
            1400
        );
        // Any other symbol has the width it draws.
        let edge = table.id_of("501.1").unwrap();
        assert_eq!(table.object_width(edge, &line("501.1", "", 1.4), &map), 0);
        let isom = SymbolTable::isom();
        assert!(!isom.get(isom.id_of("532").unwrap()).unwrap().free_width);
    }

    #[test]
    fn a_stairway_drawn_wider_has_its_steps_as_far_into_its_borders() {
        let narrow = r#"<symbol type="2" id="150" code="532" name="Stairway"><line_symbol color="-1" line_width="400" end_length="50"><mid_symbol><symbol type="1" code="" name="Mid symbol"><point_symbol rotatable="true" elements="1"><element><symbol type="2" code=""><line_symbol color="4" line_width="100"/></symbol><object type="1"><coords count="2">0 250;0 -250;</coords></object></element></point_symbol></symbol></mid_symbol><borders><border color="4" width="100" shift="50"/></borders></line_symbol></symbol>"#;
        assert_eq!(
            at_width(narrow, 400, 1400, 9),
            r#"<symbol type="2" id="9" code="532" name="Stairway, 1.4 mm wide"><line_symbol color="-1" line_width="1400" end_length="50"><mid_symbol><symbol type="1" code="" name="Mid symbol"><point_symbol rotatable="true" elements="1"><element><symbol type="2" code=""><line_symbol color="4" line_width="100"/></symbol><object type="1"><coords count="2">0 750;0 -750;</coords></object></element></point_symbol></symbol></mid_symbol><borders><border color="4" width="100" shift="50"/></borders></line_symbol></symbol>"#
        );
        // The set's own, closed at its start too.
        let table = SymbolTable::issprom();
        for code in ["532", "532.6.90"] {
            let widener = table.widener(table.id_of(code).unwrap()).unwrap();
            assert!(widener.xml(0, 9).is_none());
            let xml = widener.xml(650, 9).unwrap();
            assert!(
                xml.starts_with(&format!(r#"<symbol type="2" id="9" code="{code}""#))
                    && xml.contains(", 0.65 mm wide"),
                "{xml}"
            );
            let Some(Symbol::Line(l)) = widener.symbol(650) else {
                panic!("{code} is a line");
            };
            assert!((l.line_width - 0.65).abs() < 1e-9, "{}", l.line_width);
        }
        assert!(table.widener(table.id_of("501.1").unwrap()).is_none());
    }

    #[test]
    fn a_footpath_is_one_symbol_for_each_brown_and_border_drawn_as_wide_as_it_is() {
        let table = SymbolTable::issprom();
        let map = Map::default();
        let own = Map {
            symbol_set: Some("ISSprOM 2019-2".into()),
            ..Map::default()
        };
        let looks: Vec<(bool, (f32, f32, f32))> = FOOTPATHS
            .iter()
            .map(|code| {
                let e = table.get(table.id_of(code).unwrap()).unwrap();
                assert!(e.free_width && !e.deprecated && !e.accepted, "{code}");
                assert_eq!(e.max_width, Some(FOOTPATH_WIDEST), "{code}");
                assert!((e.width - 0.35).abs() < 1e-9, "{code}: {}", e.width);
                (e.dashed, e.body_rgb.unwrap())
            })
            .collect();
        // Paved, then unpaved; light traffic, then heavy: two browns, two borders.
        assert_eq!(
            looks.iter().map(|l| l.0).collect::<Vec<_>>(),
            [false, false, true, true]
        );
        assert_eq!(looks[0].1, looks[2].1);
        assert_eq!(looks[1].1, looks[3].1);
        assert_ne!(looks[0].1, looks[1].1);
        // As wide as the map draws it, from 0.35 mm to 2.5 mm (a footprint of 10 m).
        let path = table.id_of("505").unwrap();
        for (width, stored) in [(0.3, 0), (0.35, 0), (0.55, 550), (2.5, 2500), (3.0, 2500)] {
            assert_eq!(
                table.object_width(path, &line("505.1.2", "", width), &map),
                stored,
                "{width}"
            );
        }
        assert!((table.drawn_width(path, &line("505.1.2", "", 3.0), &map) - 2.5).abs() < 1e-9);
        // Mapper's footprints, and its 505.1, are the path they are now, in a map
        // of the set itself too, as wide as they were.
        for (code, now) in [
            ("501.7", "501.6"),
            ("501.8", "501.6"),
            ("501.9", "501.6"),
            ("501.17", "501.16"),
            ("501.18", "501.16"),
            ("501.19", "501.16"),
            ("505.2", "505"),
        ] {
            let e = table.get(table.id_of(code).unwrap()).unwrap();
            assert!(
                e.deprecated && !e.free_width && e.max_width.is_none(),
                "{code}"
            );
            let theirs = line(code, &e.name, e.width);
            for m in [&map, &own] {
                assert_eq!(
                    code_of(&table, &theirs, m),
                    Some((now.to_string(), Match::Code)),
                    "{code}"
                );
            }
            let now = table.id_of(now).unwrap();
            assert_eq!(table.object_width(now, &theirs, &map), micrometres(e.width));
        }
        assert!(table.id_of("505.1").is_none());
        assert_eq!(
            code_of(
                &table,
                &line("505.1", "Unpaved footpath or track", 0.35),
                &map
            ),
            Some(("505".to_string(), Match::Parent))
        );
        // Drawn wider, the line is wider and its borders stay at its edges.
        let widener = table.widener(path).unwrap();
        let Some(Symbol::Line(l)) = widener.symbol(1200) else {
            panic!("505 is a line");
        };
        assert!((l.line_width - 1.2).abs() < 1e-9, "{}", l.line_width);
        assert!(
            l.border.dashed && (l.border.shift - 0.06).abs() < 1e-9,
            "{}",
            l.border.shift
        );
        // ISOM has none of it.
        let isom = SymbolTable::isom();
        assert!(!isom.get(isom.id_of("505").unwrap()).unwrap().free_width);
    }

    #[test]
    fn a_paved_area_is_edged_by_the_step_or_edge_of_paved_area() {
        let table = SymbolTable::issprom();
        let edge = table.id_of("501.1");
        assert!(edge.is_some());
        for area in ["501.5", "501.11"] {
            assert_eq!(table.edge_of(table.id_of(area).unwrap()), edge, "{area}");
        }
        // A building outlines itself; ISOM has no edge of paved area.
        assert_eq!(table.edge_of(table.id_of("521").unwrap()), None);
        let isom = SymbolTable::isom();
        assert_eq!(isom.edge_of(isom.id_of("501").unwrap()), None);
    }
}
