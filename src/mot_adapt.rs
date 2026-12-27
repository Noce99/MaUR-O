//! What a map's objects are made into before they are stored in a standard's
//! symbols, so that the standard draws them as the map drew them.
//!
//! A map drawn with its own symbols is stored with the standard's closest ones
//! ([`SymbolTable::closest`]), and where the two are not drawn alike the objects
//! are adapted to the standard's symbol, not stored as they are:
//!
//! - **Cut** ([`crate::mot_cut`]): where the two colour orders disagree, the
//!   areas and lines the standard would draw over what the map draws over them.
//!   Where a path the map hides under a building would show past the
//!   building's outline, the stretch is stored beside the building instead
//!   ([`crate::mot_cut::Beside`]): a paved area and the edge of paved area
//!   along its outer side.
//! - **Turned round**: a line symbol with something on one side only (a tunnel
//!   entrance's triangles, a fence's ticks, a one-sided border) is drawn on the
//!   side of the line's direction its symbol has it on. Where the map's symbol
//!   has it on the left and the standard's on the right, or the other way, the
//!   line is reversed: the standard then draws it on the side the map did.
//!   Which side a symbol draws on is worked out from the symbol itself
//!   ([`line_side`]), so no table has to say it.
//! - **Turned half round**: a point symbol which turns with its object and draws
//!   on one side of where it stands (the ticks of a cliff of minimum size) is
//!   drawn on the side of its own `y` its symbol has it on. Where the map's symbol
//!   has it at positive `y` and the standard's at negative, or the other way (the
//!   club's ticks hang down from the top line, ISSprOM's stand up from it), the
//!   point is turned 180°: the standard then draws it on the side the map did
//!   ([`point_side`]).
//! - **Moved aside**: a line which draws nothing along its middle, only symbols
//!   beside it (a tunnel entrance's triangles), where the standard's symbols
//!   stand further from the line or nearer to it than the map's (the club's
//!   triangles straddle the line, ISSprOM's stand on it): the line is moved
//!   sideways by the difference, so that the standard's symbols stand where the
//!   map's did. A line which draws its middle stays where it was drawn.
//! - **Made an area**: a line symbol of the map which paints only its middle,
//!   with no outline (the club's "Traffico", a dark brown band), stored as a
//!   standard symbol of the same colour which outlines it (ISSprOM's
//!   footprints of heavy traffic, with black borders), would gain an outline
//!   the map does not have. Such a line is stored as the area of its footprint
//!   instead, of the standard's plain area of the closest colour.
//! - **Made a small area**: a point symbol of the map which the standard has
//!   no point for, only an area of the same thing (Mapper's sets carry a
//!   single dot of broken ground or of stony ground; ISSprOM has the areas
//!   only, of three dots at least), is stored as the smallest square of that
//!   area the standard allows, round the point
//!   ([`SymbolEntry::least_side`](crate::mot_symbols::SymbolEntry::least_side)).
//!   Where a symbol map makes such a dot ISSprOM set's own single dot, not
//!   standard but accepted (113.1.90, 210.1.90), it stays the point it is.
//! - **Filled under**: a line symbol of the map which paints its middle in a
//!   colour (a stairway in a paved area's brown, with its steps on it), stored
//!   as a standard symbol which leaves the middle empty (ISSprOM's stairways,
//!   which are drawn over a paved area), would let what is under it show. Such
//!   a line gets an area under it, of its footprint: the standard's plain area
//!   whose colour is closest to the one the map's symbol paints
//!   ([`SymbolTable::closest_plain_area`]), where one is close. Again from the
//!   symbols alone.
//! - **Laid out as drawn, or made points** ([`crate::mot_patterns`], where each
//!   area keeps its map's pattern): an area whose pattern is not the
//!   standard's has the standard's laid out turned and shifted where that makes
//!   it the map's, or else, of randomly placed triangles or dots, each element
//!   the map draws stored as the standard's single triangle or dot.
//! - **Outlined apart**: an area symbol of the map which draws its own outline
//!   (a club's out-of-bounds area, its hatch and its border in one symbol),
//!   stored as a standard area which does not, its outline being a line of its
//!   own (709 and its boundaries 709.1 and 709.2), gets that line along its
//!   edge ([`SymbolTable::outline_of`]): where the area was cut
//!   ([`crate::mot_cut`]), only along what is left of its edge, so the outline
//!   shows where the map showed it and not along a building it went under.

use std::collections::BTreeMap;

use geo::algorithm::bool_ops::unary_union;
use geo::algorithm::buffer::{BufferStyle, LineCap};
use geo::{BooleanOps, Buffer, Coord as GeoCoord, LineString, MultiLineString, MultiPolygon};

use crate::geometry::flatten;
use crate::map::{
    cap_style, coord_flag, symbol_leaves, Coord, CoordList, Map, Object, ObjectKind, PathObject,
    PointSymbol, Symbol,
};
use crate::mot_convert::SymbolNote;
use crate::mot_cut::{
    area_coords, curved_area_coords, curved_line_coords, cut_hidden, joined, Beside, Curves,
};
use crate::mot_patterns::{as_drawn, PatternFit};
use crate::mot_symbols::{SymbolKind, SymbolTable};

/// How far, in mm, a symbol's one-sided parts must reach further on one side
/// than on the other for it to have a side.
const SIDED: f64 = 0.05;

/// What [`adapt`] made of a map's objects.
#[derive(Default)]
pub struct Adapted {
    /// The new coordinates of the objects cut or turned round, by index in
    /// [`Map::objects`]: empty for one taken away whole.
    pub coords: BTreeMap<usize, CoordList>,
    /// The new rotations, in radians, of the points turned half round, by index
    /// in [`Map::objects`].
    pub rotations: BTreeMap<usize, f64>,
    /// Objects stored as well as the map's: each with the id of its symbol in
    /// the table. Its `symbol_index` is the map's symbol it was made for.
    pub extras: Vec<(Object, u16)>,
    /// One line per symbol whose objects were adapted.
    pub warnings: Vec<String>,
    /// The same lines, each with the symbol it is about and what its objects
    /// became.
    pub notes: Vec<SymbolNote>,
    /// The map's symbols whose lines were filled under, by index in
    /// [`Map::symbols`]. They are not among the warnings: the conversion says
    /// it in the symbol's one warning, with what the symbol was stored as
    /// ([`Filled::text`]).
    pub filled: BTreeMap<usize, Filled>,
    /// How the standard's pattern is laid out to be the map's, by index in
    /// [`Map::symbols`]: for the map's area symbols whose pattern is the
    /// standard's turned or shifted ([`crate::mot_patterns`]), with
    /// [`crate::mot_convert::Options::own_patterns`] only.
    pub pattern_fits: BTreeMap<usize, PatternFit>,
}

/// The lines of one of the map's symbols filled under: an area put under each,
/// as the standard's symbol they are stored as leaves empty the middle the
/// map's symbol paints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filled {
    /// The standard's symbol the lines are stored as, an id of the table.
    pub line: u16,
    /// The standard's plain area put under them, an id of the table.
    pub area: u16,
    /// How many lines got one.
    pub objects: usize,
}

impl Filled {
    /// What was done, as a warning says it: "filled under with … : … leaves
    /// the middle the map's symbol paints empty".
    pub fn text(&self, table: &SymbolTable) -> String {
        let line = table.get(self.line).expect("an id of the table");
        let area = table.get(self.area).expect("an id of the table");
        format!(
            "filled under with {} \"{}\": {} \"{}\" leaves the middle the map's symbol \
             paints empty",
            area.code, area.name, line.code, line.name,
        )
    }
}

/// Says, as a warning and as a note, that the objects of the map's symbol `s`
/// (`n` of them) became `became`.
pub(crate) fn note(adapted: &mut Adapted, text: String, s: usize, became: Vec<u16>, n: usize) {
    adapted.warnings.push(text.clone());
    adapted.notes.push(SymbolNote {
        text,
        symbol: s,
        became,
        how: None,
        line: None,
        objects: n,
    });
}

/// Adapts `map`'s objects to `table`'s symbols. See the module's documentation.
pub fn adapt(map: &Map, table: &SymbolTable) -> Adapted {
    adapt_with(map, table, false)
}

/// [`adapt`], and where `own_patterns` (each area's pattern laid out as its map
/// lays it out: [`crate::mot_convert::Options::own_patterns`]), the areas whose
/// pattern is not the standard's looked at again ([`crate::mot_patterns`]):
/// the standard's laid out where it is the map's, or the elements the map draws
/// stored as points.
pub fn adapt_with(map: &Map, table: &SymbolTable, own_patterns: bool) -> Adapted {
    let cuts = cut_hidden(map, table);
    let mut adapted = Adapted {
        coords: cuts.coords,
        rotations: BTreeMap::new(),
        extras: Vec::new(),
        warnings: cuts.warnings,
        notes: Vec::new(),
        filled: BTreeMap::new(),
        pattern_fits: BTreeMap::new(),
    };
    store_beside(map, table, &cuts.beside, &mut adapted);
    outline_apart(map, table, &cuts.clips, &mut adapted);
    turn_round(map, table, &mut adapted);
    turn_points(map, table, &mut adapted);
    make_areas(map, table, &mut adapted);
    points_to_areas(map, table, &mut adapted);
    fill_under(map, table, &mut adapted);
    if own_patterns {
        match crate::xml_reader::read_xml_map_str(table.reference()) {
            Ok((template, _)) => as_drawn(map, table, &template, &mut adapted),
            Err(e) => adapted
                .warnings
                .push(format!("the set's own symbols could not be read: {e}")),
        }
    }
    adapted
}

/// Stores what takes the place of each stretch of a line taken away beside an
/// area with its own outline ([`Beside`]): its infill as the standard's plain
/// area of that colour, its sides as the line edging that area.
fn store_beside(map: &Map, table: &SymbolTable, beside: &[Beside], adapted: &mut Adapted) {
    // For each of the map's symbols: how many of its lines, and what they became.
    let mut made: BTreeMap<usize, (usize, u16, u16)> = BTreeMap::new();
    for stretch in beside {
        let object = &map.objects[stretch.object];
        let Some(s) = object.symbol_index else {
            continue;
        };
        let extra = |coords: CoordList| {
            let mut extra = Object::new(ObjectKind::Path(PathObject::default()));
            extra.symbol_id = object.symbol_id;
            extra.symbol_index = Some(s);
            extra.coords = coords;
            extra
        };
        // Worked out from flattened lines: tidied into curves where they bend.
        let none = Curves::of(&[]);
        let area = curved_area_coords(&stretch.shape, &none);
        if !area.is_empty() {
            adapted.extras.push((extra(area), stretch.area));
        }
        if !stretch.sides.0.is_empty() {
            adapted.extras.push((
                extra(curved_line_coords(&stretch.sides, &none)),
                stretch.edge,
            ));
        }
        made.entry(s).or_insert((0, stretch.area, stretch.edge)).0 += 1;
    }
    for (s, (n, area, edge)) in made {
        let symbol = &map.symbols[s];
        let (Some(a), Some(e)) = (table.get(area), table.get(edge)) else {
            continue;
        };
        let text = format!(
            "lines of symbol {} \"{}\" stored as {} \"{}\" edged by {} \"{}\" where they run \
             along or into an area with its own outline drawn above them in the map, below \
             them in {}, and their infill would show past its outline: {n} objects",
            symbol.code(),
            symbol.name(),
            a.code,
            a.name,
            e.code,
            e.name,
            table.standard,
        );
        note(adapted, text, s, vec![area, edge], n);
    }
}

/// The standard's symbol `symbol`, one of `map`'s, is stored as, where it is a
/// line both in the map and in the standard.
fn line_target(symbol: &Symbol, map: &Map, table: &SymbolTable) -> Option<u16> {
    if !symbol.is_visible() || SymbolKind::of(symbol, map) != SymbolKind::Line {
        return None;
    }
    let (id, _) = table.closest(symbol, map)?;
    (table.get(id)?.kind == SymbolKind::Line).then_some(id)
}

/// Reverses the lines whose symbol draws on the other side of the line from the
/// standard's.
fn turn_round(map: &Map, table: &SymbolTable, adapted: &mut Adapted) {
    let mut turned = vec![0usize; map.symbols.len()];
    // For each symbol: whether its lines are reversed, and how far they are
    // moved to the right of their (new) direction, in mm.
    let moves: Vec<(bool, f64)> = map
        .symbols
        .iter()
        .map(|symbol| {
            let Some(entry) = line_target(symbol, map, table).and_then(|id| table.get(id)) else {
                return (false, 0.0);
            };
            let own = line_side(symbol, map);
            if own.abs() < SIDED || entry.side.abs() < SIDED {
                return (false, 0.0);
            }
            let reverse = own * entry.side < 0.0;
            // Where the map's symbols stand, seen along the line as stored.
            let own = if reverse { -own } else { own };
            let aside = if entry.body || body(symbol, map).is_some() {
                0.0
            } else {
                own - entry.side
            };
            (reverse, if aside.abs() >= SIDED { aside } else { 0.0 })
        })
        .collect();
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let (reverse, aside) = moves[s];
        if !reverse && aside == 0.0 {
            continue;
        }
        let coords = adapted.coords.get(&index).unwrap_or(&object.coords);
        if coords.len() < 2 {
            continue;
        }
        let mut moved = if reverse {
            reversed(coords)
        } else {
            coords.clone()
        };
        if aside != 0.0 {
            moved = moved_aside(&moved, aside);
        }
        adapted.coords.insert(index, moved);
        turned[s] += 1;
    }
    for (s, n) in turned.into_iter().enumerate() {
        if n == 0 {
            continue;
        }
        let symbol = &map.symbols[s];
        let target = line_target(symbol, map, table)
            .and_then(|id| table.get(id))
            .expect("a symbol turned round has a target");
        let (reverse, aside) = moves[s];
        let what = match (reverse, aside != 0.0) {
            (true, true) => format!(
                "reversed and moved {:.2} mm aside: {} \"{}\" draws on the other side of the \
                 line, {:.2} mm from where the map's symbol does",
                aside.abs(),
                target.code,
                target.name,
                aside.abs()
            ),
            (true, false) => format!(
                "reversed: {} \"{}\" draws on the other side of the line",
                target.code, target.name
            ),
            _ => format!(
                "moved {:.2} mm aside: {} \"{}\" draws {:.2} mm from where the map's symbol does",
                aside.abs(),
                target.code,
                target.name,
                aside.abs()
            ),
        };
        let text = format!(
            "lines of symbol {} \"{}\" {what}: {n} objects",
            symbol.code(),
            symbol.name(),
        );
        note(
            adapted,
            text,
            s,
            line_target(symbol, map, table).into_iter().collect(),
            n,
        );
    }
}

/// Whether symbols drawing on the sides `a` and `b` ([`line_side`],
/// [`point_side`]) draw on opposite ones: each on one side, not the same.
fn opposite(a: f64, b: f64) -> bool {
    a.abs() >= SIDED && b.abs() >= SIDED && a * b < 0.0
}

/// Whether the objects of `own`, one of `map`'s symbols, are turned round when
/// stored as `standard`, one of `reference`'s: a line reversed, where both are
/// lines drawn on opposite sides of it; a point turned 180°, where both are
/// points which turn with their objects and draw on opposite sides of where
/// they stand. So that a picture of `standard` turned round shows what the
/// standard draws of `own`'s objects.
pub fn turned_round(own: &Symbol, map: &Map, standard: &Symbol, reference: &Map) -> bool {
    match (own, standard) {
        (Symbol::Point(a), Symbol::Point(b)) => {
            a.is_rotatable && b.is_rotatable && opposite(point_side(own), point_side(standard))
        }
        _ => {
            SymbolKind::of(own, map) == SymbolKind::Line
                && SymbolKind::of(standard, reference) == SymbolKind::Line
                && opposite(line_side(own, map), line_side(standard, reference))
        }
    }
}

/// Turns 180° the points whose symbol draws on the other side of where they
/// stand from the standard's.
fn turn_points(map: &Map, table: &SymbolTable, adapted: &mut Adapted) {
    // For each symbol, the standard's it is turned to match.
    let targets: Vec<Option<u16>> = map
        .symbols
        .iter()
        .map(|symbol| {
            let Symbol::Point(own) = symbol else {
                return None;
            };
            if !symbol.is_visible() || !own.is_rotatable {
                return None;
            }
            let (id, _) = table.closest(symbol, map)?;
            let entry = table.get(id)?;
            (entry.kind == SymbolKind::Point
                && entry.rotatable
                && opposite(point_side(symbol), entry.side))
            .then_some(id)
        })
        .collect();
    let mut turned = vec![0usize; map.symbols.len()];
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Point) = (object.symbol_index, &object.kind) else {
            continue;
        };
        if targets[s].is_none() || adapted.coords.contains_key(&index) {
            continue;
        }
        adapted
            .rotations
            .insert(index, object.rotation + std::f64::consts::PI);
        turned[s] += 1;
    }
    for (s, n) in turned.into_iter().enumerate() {
        let Some(id) = targets[s].filter(|_| n > 0) else {
            continue;
        };
        let symbol = &map.symbols[s];
        let target = table.get(id).expect("an id of the table");
        let text = format!(
            "points of symbol {} \"{}\" turned 180°: {} \"{}\" draws on the other side of \
             where it stands",
            symbol.code(),
            symbol.name(),
            target.code,
            target.name,
        );
        note(adapted, format!("{text}: {n} objects"), s, vec![id], n);
    }
}

/// `coords` moved `by` mm to the right of the line's direction (to its left
/// where negative): each point, curves' control points too, along the normal
/// there, as far again at a corner as keeps the sides `by` apart (up to twice).
pub fn moved_aside(coords: &CoordList, by: f64) -> CoordList {
    let mut out = coords.clone();
    let mut begin = 0;
    for i in 0..coords.len() {
        if !(coords[i].is_hole_point() || i + 1 == coords.len()) {
            continue;
        }
        let part = &coords[begin..=i];
        let n = part.len();
        let closed = n > 2 && part[n - 1].is_close_point();
        // The unit direction from `a` to `b`, if they are apart.
        let unit = |a: &Coord, b: &Coord| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len = dx.hypot(dy);
            (len > 1e-9).then(|| (dx / len, dy / len))
        };
        for j in 0..n {
            // The nearest neighbour apart from it on either side.
            let before = (0..j)
                .rev()
                .find_map(|k| unit(&part[k], &part[j]))
                .or_else(|| {
                    closed
                        .then(|| (0..n - 1).rev().find_map(|k| unit(&part[k], &part[n - 1])))
                        .flatten()
                });
            let after = (j + 1..n)
                .find_map(|k| unit(&part[j], &part[k]))
                .or_else(|| {
                    closed
                        .then(|| (1..n).find_map(|k| unit(&part[0], &part[k])))
                        .flatten()
                });
            let (tx, ty, stretch) = match (before, after) {
                (Some(a), Some(b)) => {
                    let (sx, sy) = (a.0 + b.0, a.1 + b.1);
                    let len = sx.hypot(sy);
                    if len < 1e-9 {
                        (b.0, b.1, 1.0)
                    } else {
                        // cos of half the turn: the sides of a corner are `by`
                        // apart when its point moves by / cos.
                        let cos = (len / 2.0).max(0.5);
                        (sx / len, sy / len, 1.0 / cos)
                    }
                }
                (Some(t), None) | (None, Some(t)) => (t.0, t.1, 1.0),
                (None, None) => continue,
            };
            // Paper `y` grows down: the right of (tx, ty) is (-ty, tx).
            out[begin + j].x += -ty * by * stretch;
            out[begin + j].y += tx * by * stretch;
        }
        begin = i + 1;
    }
    out
}

/// Puts an area under the lines whose symbol paints its middle where the
/// standard's leaves it empty.
fn fill_under(map: &Map, table: &SymbolTable, adapted: &mut Adapted) {
    // For each symbol: the area to put under its lines, and how wide and how
    // ended they are.
    let fills: Vec<Option<(u16, f64, i32)>> = map
        .symbols
        .iter()
        .map(|symbol| {
            let entry = table.get(line_target(symbol, map, table)?)?;
            if entry.body {
                return None;
            }
            let (color, width, cap) = body(symbol, map)?;
            // A footprint of the standard's of a like width (its widest may be
            // narrower than a map's widest): the middle it leaves empty is the
            // one the map's symbol fills. A symbol drawn at each object's own
            // width (a stairway) is as wide as the map's.
            if !entry.free_width && entry.width < 0.5 * width {
                return None;
            }
            let rgb = map.color(color)?.rgb;
            Some((table.closest_plain_area(rgb)?, width, cap))
        })
        .collect();
    let mut filled = vec![0usize; map.symbols.len()];
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let Some((area, width, cap)) = fills[s] else {
            continue;
        };
        let coords = adapted.coords.get(&index).unwrap_or(&object.coords);
        let Some(extra) = footprint_object(object, s, coords, width, cap) else {
            continue;
        };
        adapted.extras.push((extra, area));
        filled[s] += 1;
    }
    for (s, n) in filled.into_iter().enumerate() {
        let Some((area, _, _)) = fills[s].filter(|_| n > 0) else {
            continue;
        };
        let line =
            line_target(&map.symbols[s], map, table).expect("a symbol filled under has a target");
        adapted.filled.insert(
            s,
            Filled {
                line,
                area,
                objects: n,
            },
        );
    }
}

/// The line an area symbol of the map draws round its areas, of its visible
/// parts: whether it is dashed and how wide it is (mm). `None` for one which
/// draws no line.
fn own_outline(symbol: &Symbol, map: &Map) -> Option<(bool, f64)> {
    fn visible_leaves<'m>(symbol: &'m Symbol, map: &'m Map, out: &mut Vec<&'m Symbol>) {
        let Symbol::Combined(combined) = symbol else {
            out.push(symbol);
            return;
        };
        for part in &combined.parts {
            let part = match *part {
                crate::map::PartRef::Shared(i) => map.symbols.get(i),
                crate::map::PartRef::Private(i) => combined.owned_parts.get(i),
                crate::map::PartRef::None => None,
            };
            if let Some(part) = part.filter(|p| p.is_visible()) {
                visible_leaves(part, map, out);
            }
        }
    }
    let mut leaves = Vec::new();
    visible_leaves(symbol, map, &mut leaves);
    if !leaves.iter().any(|leaf| matches!(leaf, Symbol::Area(_))) {
        return None;
    }
    leaves.iter().find_map(|leaf| match leaf {
        Symbol::Line(l) if l.color >= 0 && l.line_width > 0.0 => Some((
            crate::mot_symbols::spaces_out(leaf, map, false),
            l.line_width,
        )),
        _ => None,
    })
}

/// Gives the areas whose symbol draws its outline, stored as a standard area
/// whose outline is a line of its own, that line: along the area's edge, less
/// what the area was cut by (`clips`, by index in [`Map::objects`]).
fn outline_apart(
    map: &Map,
    table: &SymbolTable,
    clips: &BTreeMap<usize, MultiPolygon>,
    adapted: &mut Adapted,
) {
    let outlines: Vec<Option<u16>> = map
        .symbols
        .iter()
        .map(|symbol| {
            if !symbol.is_visible() {
                return None;
            }
            let (dashed, width) = own_outline(symbol, map)?;
            let (area, _) = table.closest(symbol, map)?;
            table.outline_of(area, dashed, width)
        })
        .collect();
    let mut outlined = vec![0usize; map.symbols.len()];
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let Some(line) = outlines[s] else { continue };
        if object.coords.is_empty() {
            continue;
        }
        let coords = match clips.get(&index) {
            // Uncut: its own edge, curves and all.
            None => object.coords.clone(),
            Some(clip) => {
                let edge = MultiLineString::new(
                    flatten(&object.coords)
                        .iter()
                        .filter(|part| part.points.len() >= 2)
                        .map(|part| {
                            LineString::from(
                                part.points
                                    .iter()
                                    .map(|p| GeoCoord { x: p.x, y: p.y })
                                    .collect::<Vec<_>>(),
                            )
                        })
                        .collect(),
                );
                curved_line_coords(
                    &joined(clip.clip(&edge, true)),
                    &Curves::of(&[&object.coords]),
                )
            }
        };
        if coords.is_empty() {
            continue;
        }
        let mut extra = Object::new(ObjectKind::Path(PathObject::default()));
        extra.symbol_id = object.symbol_id;
        extra.symbol_index = Some(s);
        extra.coords = coords;
        adapted.extras.push((extra, line));
        outlined[s] += 1;
    }
    for (s, n) in outlined.into_iter().enumerate() {
        let Some(line) = outlines[s].filter(|_| n > 0) else {
            continue;
        };
        let symbol = &map.symbols[s];
        let entry = table.get(line).expect("an id of the table");
        let text = format!(
            "areas of symbol {} \"{}\" outlined apart with {} \"{}\": the map's symbol draws its \
             outline, the standard's area does not, so the outline is a line of its own, along \
             what is left of the edge where the area was cut: {n} objects",
            symbol.code(),
            symbol.name(),
            entry.code,
            entry.name.trim(),
        );
        note(adapted, text, s, vec![line], n);
    }
}

/// Stores as the area of their footprint the lines whose symbol paints only its
/// middle where the standard's, of the same colour, outlines it.
fn make_areas(map: &Map, table: &SymbolTable, adapted: &mut Adapted) {
    // Out of 1 in each of red, green and blue, as for the plain areas.
    const SAME: f32 = 0.1;
    let distance = |a: (f32, f32, f32), b: (f32, f32, f32)| {
        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) + (a.2 - b.2).powi(2)).sqrt()
    };
    // For each symbol: the area its lines become, and how wide and how ended
    // they are.
    let areas: Vec<Option<(u16, f64, i32)>> = map
        .symbols
        .iter()
        .map(|symbol| {
            let entry = table.get(line_target(symbol, map, table)?)?;
            if !entry.edged || edged(symbol, map) || spaced(symbol, map) {
                return None;
            }
            let (color, width, cap) = body(symbol, map)?;
            let rgb = map.color(color)?.rgb;
            // The same thing, outlined: a middle of the same colour.
            if distance(entry.body_rgb?, rgb) > SAME {
                return None;
            }
            Some((table.closest_plain_area(rgb)?, width, cap))
        })
        .collect();
    let mut made = vec![0usize; map.symbols.len()];
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let Some((area, width, cap)) = areas[s] else {
            continue;
        };
        let coords = adapted.coords.get(&index).unwrap_or(&object.coords);
        let extra = footprint_object(object, s, coords, width, cap);
        // The line itself is not stored: the area is what the map drew.
        adapted.coords.insert(index, CoordList::new());
        if let Some(extra) = extra {
            adapted.extras.push((extra, area));
        }
        made[s] += 1;
    }
    for (s, n) in made.into_iter().enumerate() {
        let Some((area, _, _)) = areas[s].filter(|_| n > 0) else {
            continue;
        };
        let symbol = &map.symbols[s];
        let target = line_target(symbol, map, table)
            .and_then(|id| table.get(id))
            .expect("a symbol made an area has a target");
        let area = table.get(area).expect("an id of the table");
        let text = format!(
            "lines of symbol {} \"{}\" stored as areas of {} \"{}\": {} \"{}\" outlines the \
             line, which the map's symbol does not: {n} objects",
            symbol.code(),
            symbol.name(),
            area.code,
            area.name,
            target.code,
            target.name,
        );
        let became = areas[s].map(|(a, _, _)| a);
        note(adapted, text, s, became.into_iter().collect(), n);
    }
}

/// Stores the points whose symbol the standard has as an area only as the
/// smallest square of that area, round each point. Squares of the same area
/// which overlap (single dots drawn close together, as a map draws an area of
/// them) are one area: as dense as the standard draws it, not three dots for
/// each of the map's.
fn points_to_areas(map: &Map, table: &SymbolTable, adapted: &mut Adapted) {
    let areas: Vec<Option<(u16, f64)>> = map
        .symbols
        .iter()
        .map(|symbol| {
            let (id, _) = table.area_for_point(symbol, map)?;
            Some((id, table.get(id)?.least_side?))
        })
        .collect();
    // By the area they become: the points (index of the object, where).
    let mut points: BTreeMap<u16, Vec<(usize, Coord)>> = BTreeMap::new();
    let mut made = vec![0usize; map.symbols.len()];
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Point) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let (Some((area, _)), Some(&at)) = (areas[s], object.coords.first()) else {
            continue;
        };
        points.entry(area).or_default().push((index, at));
        adapted.coords.insert(index, CoordList::new());
        made[s] += 1;
    }
    for (area, points) in points {
        let side = table
            .get(area)
            .and_then(|e| e.least_side)
            .expect("an area points are made into has a side");
        let h = side / 2.0;
        // Which group each point is in: those whose squares overlap, and so on.
        let mut group: Vec<usize> = (0..points.len()).collect();
        fn root(group: &mut [usize], mut i: usize) -> usize {
            while group[i] != i {
                group[i] = group[group[i]];
                i = group[i];
            }
            i
        }
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                let (a, b) = (points[i].1, points[j].1);
                if (a.x - b.x).abs() < side && (a.y - b.y).abs() < side {
                    let (ri, rj) = (root(&mut group, i), root(&mut group, j));
                    group[rj] = ri;
                }
            }
        }
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..points.len() {
            let r = root(&mut group, i);
            groups.entry(r).or_default().push(i);
        }
        for members in groups.values() {
            let squares: Vec<geo::Polygon> = members
                .iter()
                .map(|&i| {
                    let at = points[i].1;
                    geo::Rect::new(
                        GeoCoord {
                            x: at.x - h,
                            y: at.y - h,
                        },
                        GeoCoord {
                            x: at.x + h,
                            y: at.y + h,
                        },
                    )
                    .to_polygon()
                })
                .collect();
            let (index, first) = points[members[0]];
            let object = &map.objects[index];
            let mut extra = Object::new(ObjectKind::Path(PathObject {
                pattern_rotation: 0.0,
                // The patterns laid out from a point, as the side was worked
                // out: its square shows the fewest dots at least.
                pattern_origin: crate::map::Point::new(first.x, first.y),
            }));
            extra.symbol_id = object.symbol_id;
            extra.symbol_index = object.symbol_index;
            extra.coords = area_coords(&unary_union(squares.iter()));
            adapted.extras.push((extra, area));
        }
    }
    for (s, n) in made.into_iter().enumerate() {
        let Some((area, side)) = areas[s].filter(|_| n > 0) else {
            continue;
        };
        let symbol = &map.symbols[s];
        let area = table.get(area).expect("an id of the table");
        let text = format!(
            "points of symbol {} \"{}\" stored as areas of {} \"{}\", {side:.2} mm squares, \
             those which overlap as one: {} has no point symbol for them, only the area: {n} \
             objects",
            symbol.code(),
            symbol.name(),
            area.code,
            area.name,
            table.standard,
        );
        let became = areas[s].map(|(a, _)| a);
        note(adapted, text, s, became.into_iter().collect(), n);
    }
}

/// An area of the footprint of the line `coords` (of `object`, of the map's
/// symbol `symbol`), `width` wide and ended by `cap`: `None` for no area.
fn footprint_object(
    object: &Object,
    symbol: usize,
    coords: &CoordList,
    width: f64,
    cap: i32,
) -> Option<Object> {
    let style = match cap {
        cap_style::ROUND => BufferStyle::new(width / 2.0),
        cap_style::SQUARE => BufferStyle::new(width / 2.0).line_cap(LineCap::Square),
        _ => BufferStyle::new(width / 2.0).line_cap(LineCap::Butt),
    };
    let pieces: Vec<MultiPolygon> = flatten(coords)
        .iter()
        .filter(|part| part.points.len() >= 2)
        .map(|part| {
            LineString::from(
                part.points
                    .iter()
                    .map(|p| GeoCoord { x: p.x, y: p.y })
                    .collect::<Vec<_>>(),
            )
            .buffer_with_style(style.clone())
        })
        .collect();
    let footprint = curved_area_coords(&unary_union(pieces.iter()), &Curves::of(&[]));
    if footprint.is_empty() {
        return None;
    }
    let mut extra = Object::new(ObjectKind::Path(PathObject::default()));
    extra.symbol_id = object.symbol_id;
    extra.symbol_index = Some(symbol);
    extra.coords = footprint;
    Some(extra)
}

/// Whether a line `symbol`, one of `map`'s, draws an outline: a border on
/// either side.
pub(crate) fn edged(symbol: &Symbol, map: &Map) -> bool {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves.iter().any(|leaf| match leaf {
        Symbol::Line(l) => l.border.is_visible() || l.right_border.is_visible(),
        _ => false,
    })
}

/// Whether a line `symbol`, one of `map`'s, draws a dashed outline: a dashed
/// border on either side (an unpaved footpath's, ISSprOM's 505).
pub(crate) fn dashed_edge(symbol: &Symbol, map: &Map) -> bool {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves.iter().any(|leaf| match leaf {
        Symbol::Line(l) => [&l.border, &l.right_border]
            .iter()
            .any(|b| b.is_visible() && b.dashed),
        _ => false,
    })
}

/// Whether a line `symbol`, one of `map`'s, lays anything out along it: dashes,
/// or symbols at its ends or along it.
fn spaced(symbol: &Symbol, map: &Map) -> bool {
    crate::mot_symbols::spaces_out(symbol, map, true)
}

/// The middle of a line `symbol`, one of `map`'s, paints: the colour, width and
/// cap of its widest line in a colour. `None` for a symbol which paints none
/// (only borders, dashes or symbols along it).
pub(crate) fn body(symbol: &Symbol, map: &Map) -> Option<(i32, f64, i32)> {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Line(l) if l.color >= 0 && l.line_width > 0.0 => {
                Some((l.color, l.line_width, l.cap_style))
            }
            _ => None,
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Which side of the line `symbol`, one of `map`'s, draws on: in mm, the middle
/// of how far its one-sided parts reach on either side of the line, positive
/// to the right of the line's direction (paper `y` grows down: a line going
/// along `x` has its right at positive `y`), 0 for a symbol drawn alike on both
/// sides.
///
/// Its parts are the symbols along it (start, end, mid and dash symbols, in
/// their own frame, which turns with the line) and its borders. The middle line
/// is the same on both sides and is left out.
pub fn line_side(symbol: &Symbol, map: &Map) -> f64 {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    let mut reach: Option<(f64, f64)> = None;
    let mut add = |lo: f64, hi: f64| {
        reach = Some(match reach {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    };
    for leaf in leaves {
        let Symbol::Line(l) = leaf else { continue };
        let half = l.line_width / 2.0;
        // The first border is on the left, the second on the right.
        if l.border.is_visible() {
            let b = &l.border;
            add(
                -(half + b.shift + b.width / 2.0),
                -(half + b.shift - b.width / 2.0),
            );
        }
        if l.right_border.is_visible() {
            let b = &l.right_border;
            add(
                half + b.shift - b.width / 2.0,
                half + b.shift + b.width / 2.0,
            );
        }
        for point in [
            &l.start_symbol,
            &l.end_symbol,
            &l.mid_symbol,
            &l.dash_symbol,
        ]
        .into_iter()
        .flatten()
        {
            if let Some((lo, hi)) = point_reach(point) {
                add(lo, hi);
            }
        }
    }
    reach.map_or(0.0, |(lo, hi)| (lo + hi) / 2.0)
}

/// Which side of where it stands `symbol` draws on, for a point symbol: in mm,
/// the middle of how far it reaches either way along its own `y` (down the
/// paper, unturned), 0 for one drawn alike on both sides or for any other
/// symbol. A cliff of minimum size, its ticks hanging from its top line, draws
/// at positive `y`.
pub fn point_side(symbol: &Symbol) -> f64 {
    match symbol {
        Symbol::Point(p) => point_reach(p).map_or(0.0, |(lo, hi)| (lo + hi) / 2.0),
        _ => 0.0,
    }
}

/// How far a point symbol reaches across `y`, in its own frame: `(lowest,
/// highest)`, `None` where it draws nothing.
fn point_reach(point: &PointSymbol) -> Option<(f64, f64)> {
    let mut reach: Option<(f64, f64)> = None;
    let mut add = |lo: f64, hi: f64| {
        reach = Some(match reach {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    };
    let circle = point.inner_radius + point.outer_width;
    if (point.inner_color >= 0 || point.outer_color >= 0) && circle > 0.0 {
        add(-circle, circle);
    }
    for element in &point.elements {
        let ys = element.object.coords.iter().map(|c| c.y);
        let (Some(lo), Some(hi)) = (ys.clone().reduce(f64::min), ys.reduce(f64::max)) else {
            continue;
        };
        let grow = match &element.symbol {
            Symbol::Line(l) => l.line_width / 2.0,
            Symbol::Point(p) => p.inner_radius + p.outer_width,
            _ => 0.0,
        };
        add(lo - grow, hi + grow);
    }
    reach
}

/// `coords` the other way round: each part reversed, curves and all, so that the
/// line is the same but goes the other way.
pub fn reversed(coords: &CoordList) -> CoordList {
    let mut out = CoordList::with_capacity(coords.len());
    let mut begin = 0;
    for i in 0..coords.len() {
        if !(coords[i].is_hole_point() || i + 1 == coords.len()) {
            continue;
        }
        let part = &coords[begin..=i];
        // What stays with each point (a dash or a gap is where it is), and a
        // curve's start moving to the end it had: from there it now starts.
        let kept = coord_flag::DASH_POINT | coord_flag::GAP_POINT;
        let mut flags: Vec<i32> = part.iter().map(|c| c.flags & kept).collect();
        for (j, c) in part.iter().enumerate() {
            if c.is_curve_start() && j + 3 < part.len() {
                flags[j + 3] |= coord_flag::CURVE_START;
            }
        }
        // The part's end flags (closed, another part after it) stay at its end.
        let ends = part[part.len() - 1].flags & (coord_flag::CLOSE_POINT | coord_flag::HOLE_POINT);
        let n = out.len();
        for (j, c) in part.iter().enumerate().rev() {
            out.push(Coord::new(c.x, c.y, flags[j]));
        }
        let last = out.len() - 1;
        if last >= n {
            out[last].flags |= ends;
        }
        begin = i + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xml_reader::read_xml_map_str;

    /// A map of one colour and these symbols, as the XML of each `<symbol>`'s
    /// inside (with `{id}` for its id), and objects (symbol index, coordinates
    /// in mm).
    fn map(symbols: &[&str], objects: &[(usize, &[(f64, f64)])]) -> Map {
        let colors = r#"<colors count="2"><color priority="0" name="black" c="0" m="0" y="0" k="1" opacity="1"/><color priority="1" name="paved" c="0" m="0.168" y="0.3" k="0.054" opacity="1"/></colors>"#;
        let mut xml = format!("<map>{colors}<symbols count=\"{}\">", symbols.len());
        for (id, inside) in symbols.iter().enumerate() {
            xml += &inside.replace("{id}", &id.to_string());
        }
        xml += &format!(
            r#"</symbols><parts count="1" current="0"><part name="default"><objects count="{}">"#,
            objects.len()
        );
        for (symbol, points) in objects {
            let coords: Vec<String> = points
                .iter()
                .map(|(x, y)| format!("{} {}", (x * 1000.0) as i64, (y * 1000.0) as i64))
                .collect();
            xml += &format!(
                r#"<object type="1" symbol="{symbol}"><coords count="{}">{};</coords></object>"#,
                points.len(),
                coords.join(";")
            );
        }
        xml += "</objects></part></parts></map>";
        read_xml_map_str(&xml).unwrap().0
    }

    /// A line of no width with a filled triangle along it, its corners at
    /// `corners` (in 1/1000 mm, as a file has them).
    fn triangles(code: &str, corners: &str) -> String {
        format!(
            r#"<symbol type="2" id="{{id}}" code="{code}" name="s{{id}}"><line_symbol color="0" line_width="0" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="650" end_length="350" show_at_least_one_symbol="true" minimum_mid_symbol_count="0" minimum_mid_symbol_count_when_closed="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"><mid_symbol><symbol type="1" code="" name="m"><point_symbol rotatable="true" inner_radius="1000" inner_color="-1" outer_width="0" outer_color="-1" elements="1"><element><symbol type="4" code=""><area_symbol inner_color="0" min_area="0" patterns="0"/></symbol><object type="1"><coords count="3">{corners}</coords></object></element></point_symbol></symbol></mid_symbol></line_symbol></symbol>"#
        )
    }

    /// A stairway: a line of `color` (-1 for none) with steps across it.
    fn stairway(code: &str, color: i32) -> String {
        format!(
            r#"<symbol type="2" id="{{id}}" code="{code}" name="s{{id}}"><line_symbol color="{color}" line_width="400" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="500" end_length="35" show_at_least_one_symbol="true" minimum_mid_symbol_count="0" minimum_mid_symbol_count_when_closed="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"><mid_symbol><symbol type="1" code="" name="m"><point_symbol rotatable="true" inner_radius="1000" inner_color="-1" outer_width="0" outer_color="-1" elements="1"><element><symbol type="2" code=""><line_symbol color="0" line_width="100" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"/></symbol><object type="1"><coords count="2">0 220;0 -220;</coords></object></element></point_symbol></symbol></mid_symbol><borders><border color="0" width="100" shift="50"/></borders></line_symbol></symbol>"#
        )
    }

    #[test]
    fn a_symbol_drawn_on_one_side_has_that_side() {
        // Apex to the left of the line (negative y), base across it.
        let left = map(&[&triangles("512.1.2", "350 200;0 -400;-350 200;")], &[]);
        assert!(line_side(&left.symbols[0], &left) < -SIDED);
        // ISSprOM's: base on the line, apex to the right.
        let table = SymbolTable::issprom();
        let entry = table.get(table.id_of("512.1").unwrap()).unwrap();
        assert!(entry.side > SIDED, "{}", entry.side);
        // Steps across a stairway reach as far on both sides.
        let stairs = map(&[&stairway("532", 1)], &[]);
        assert!(line_side(&stairs.symbols[0], &stairs).abs() < 1e-9);
    }

    /// A cliff of minimum size: a top line 0.9 mm long with two ticks from it,
    /// towards `y` (in 1/1000 mm, as a file has them).
    fn small_cliff(code: &str, y: i32) -> String {
        let line = |coords: &str, width: i32| {
            format!(
                r#"<element><symbol type="2" code=""><line_symbol color="0" line_width="{width}" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"/></symbol><object type="1"><coords count="2">{coords}</coords></object></element>"#
            )
        };
        format!(
            r#"<symbol type="1" id="{{id}}" code="{code}" name="s{{id}}"><point_symbol rotatable="true" inner_radius="1000" inner_color="-1" outer_width="0" outer_color="-1" elements="3">{}{}{}</point_symbol></symbol>"#,
            line("-450 0;450 0;", 300),
            line(&format!("270 0;270 {y};"), 180),
            line(&format!("-270 0;-270 {y};"), 180),
        )
    }

    #[test]
    fn a_point_drawn_on_the_other_side_from_the_standard_is_turned_half_round() {
        // The club's ticks hang down (positive y), ISSprOM's 202.2 stand up.
        let xml = format!(
            r#"<map><colors count="1"><color priority="0" name="black" c="0" m="0" y="0" k="1" opacity="1"/></colors><symbols count="2">{}{}</symbols><parts count="1" current="0"><part name="default"><objects count="3"><object type="0" symbol="0" rotation="0.5"><coords count="1">0 0;</coords></object><object type="0" symbol="0" rotation="-1"><coords count="1">5000 0;</coords></object><object type="0" symbol="1" rotation="0.5"><coords count="1">9000 0;</coords></object></objects></part></parts></map>"#,
            small_cliff("202.2", 750).replace("{id}", "0"),
            small_cliff("202.2.1", -750).replace("{id}", "1"),
        );
        let m = read_xml_map_str(&xml).unwrap().0;
        assert!(point_side(&m.symbols[0]) > SIDED);
        assert!(point_side(&m.symbols[1]) < -SIDED);
        let table = SymbolTable::issprom();
        let entry = table.get(table.id_of("202.2").unwrap()).unwrap();
        assert!(entry.side < -SIDED, "{}", entry.side);

        let adapted = adapt(&m, &table);
        let pi = std::f64::consts::PI;
        assert!((adapted.rotations[&0] - (0.5 + pi)).abs() < 1e-9);
        assert!((adapted.rotations[&1] - (-1.0 + pi)).abs() < 1e-9);
        // Its ticks already stand up as the standard's do: left as it is.
        assert!(!adapted.rotations.contains_key(&2));
        assert_eq!(adapted.notes.len(), 1, "{:?}", adapted.warnings);
        let note = &adapted.notes[0];
        assert_eq!((note.symbol, note.objects), (0, 2));
        assert_eq!(note.became, vec![table.id_of("202.2").unwrap()]);
        assert!(
            note.text
                .starts_with("points of symbol 202.2 \"s0\" turned 180°: 202.2 ")
                && note.text.ends_with(": 2 objects"),
            "{}",
            note.text
        );
        assert!(turned_round(&m.symbols[0], &m, &m.symbols[1], &m));
        assert!(!turned_round(&m.symbols[0], &m, &m.symbols[0], &m));
    }

    #[test]
    fn a_line_drawn_on_the_other_side_from_the_standard_is_reversed() {
        let m = map(
            &[&triangles("512.1", "350 200;0 -400;-350 200;")],
            &[(0, &[(0.0, 0.0), (5.0, 0.0), (10.0, 2.0)])],
        );
        let adapted = adapt(&m, &SymbolTable::issprom());
        let back = &adapted.coords[&0];
        // The other way round (and moved a little aside, see below).
        let xs: Vec<f64> = back.iter().map(|c| c.x).collect();
        assert!(
            (xs[0] - 10.0).abs() < 0.3 && (xs[1] - 5.0).abs() < 0.3 && (xs[2] - 0.0).abs() < 0.3,
            "{xs:?}"
        );
        assert!(
            adapted.warnings.iter().any(|w| w.contains("reversed")),
            "{:?}",
            adapted.warnings
        );
    }

    #[test]
    fn triangles_straddling_the_line_are_moved_to_stand_where_they_were() {
        // The map's triangles reach from 0.2 right of the line to 0.4 left of
        // it (their middle 0.1 left), ISSprOM's from the line to 0.606 right of
        // it (0.303 right). Reversed, the map's middle is 0.1 right of the new
        // direction: the line moves 0.1 - 0.303 = -0.203 to its right, which is
        // 0.203 to its left.
        let m = map(
            &[&triangles("512.1", "350 200;0 -400;-350 200;")],
            &[(0, &[(0.0, 0.0), (10.0, 0.0)])],
        );
        let adapted = adapt(&m, &SymbolTable::issprom());
        let moved = &adapted.coords[&0];
        assert_eq!(moved[0].x, 10.0);
        // Going towards -x, the left is +y.
        assert!((moved[0].y - 0.203).abs() < 1e-3, "{}", moved[0].y);
        assert!((moved[1].y - 0.203).abs() < 1e-3, "{}", moved[1].y);
        assert!(
            adapted.warnings.iter().any(|w| w.contains("moved 0.20 mm")),
            "{:?}",
            adapted.warnings
        );
    }

    #[test]
    fn a_line_moved_aside_keeps_its_corners_apart() {
        let c = |x: f64, y: f64| Coord::new(x, y, 0);
        // Right along x, then down along y: the right is +y, then -x.
        let moved = moved_aside(&vec![c(0.0, 0.0), c(10.0, 0.0), c(10.0, 10.0)], 1.0);
        let got: Vec<(f64, f64)> = moved.iter().map(|c| (c.x, c.y)).collect();
        let near =
            |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9;
        assert!(near(got[0], (0.0, 1.0)), "{got:?}");
        assert!(near(got[1], (9.0, 1.0)), "{got:?}");
        assert!(near(got[2], (9.0, 10.0)), "{got:?}");
    }

    #[test]
    fn a_line_drawn_on_the_standards_side_is_left_as_it_is() {
        let m = map(
            &[&triangles("512.1", "-350 0;350 0;0 606;")],
            &[(0, &[(0.0, 0.0), (10.0, 0.0)])],
        );
        assert!(adapt(&m, &SymbolTable::issprom()).coords.is_empty());
    }

    #[test]
    fn a_reversed_curve_is_the_same_curve() {
        let c = |x: f64, y: f64, flags: i32| Coord::new(x, y, flags);
        let coords = vec![
            c(0.0, 0.0, coord_flag::CURVE_START),
            c(1.0, 1.0, 0),
            c(2.0, 1.0, 0),
            c(3.0, 0.0, coord_flag::DASH_POINT),
            c(4.0, 0.0, coord_flag::HOLE_POINT),
            c(10.0, 0.0, 0),
            c(11.0, 0.0, 0),
        ];
        let back = reversed(&coords);
        let got: Vec<(f64, i32)> = back.iter().map(|c| (c.x, c.flags)).collect();
        assert_eq!(
            got,
            vec![
                (4.0, 0),
                (3.0, coord_flag::CURVE_START | coord_flag::DASH_POINT),
                (2.0, 0),
                (1.0, 0),
                (0.0, coord_flag::HOLE_POINT),
                (11.0, 0),
                (10.0, 0),
            ]
        );
        assert_eq!(reversed(&back), coords);
    }

    #[test]
    fn a_stairway_the_map_fills_gets_a_paved_area_under_it() {
        // The map's stairway is filled with a paved brown; ISSprOM's leaves the
        // middle empty.
        let m = map(&[&stairway("532", 1)], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        let table = SymbolTable::issprom();
        let adapted = adapt(&m, &table);
        assert_eq!(adapted.extras.len(), 1, "{:?}", adapted.warnings);
        let (area, id) = &adapted.extras[0];
        assert!(
            table.get(*id).unwrap().code.starts_with("501"),
            "{}",
            table.get(*id).unwrap().code
        );
        // 10 long and 0.4 wide, ends flat.
        let shape = crate::mot_cut::area_shape(&area.coords);
        use geo::Area;
        assert!(
            (shape.unsigned_area() - 4.0).abs() < 1e-6,
            "{}",
            shape.unsigned_area()
        );
    }

    #[test]
    fn a_stairway_the_map_fills_is_filled_under_however_wide() {
        // Bololecchio's widest, 1.4 mm: the standard's stairway is as wide.
        let wide = stairway("532", 1).replace(r#"line_width="400""#, r#"line_width="1400""#);
        let m = map(&[&wide], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        let adapted = adapt(&m, &SymbolTable::issprom());
        assert_eq!(adapted.extras.len(), 1, "{:?}", adapted.warnings);
        let shape = crate::mot_cut::area_shape(&adapted.extras[0].0.coords);
        use geo::Area;
        assert!(
            (shape.unsigned_area() - 14.0).abs() < 1e-6,
            "{}",
            shape.unsigned_area()
        );
    }

    /// A plain line of `color`, 0.35 wide, with a border of `border` (-1 for
    /// none).
    fn road(code: &str, color: i32, border: i32) -> String {
        let borders = if border >= 0 {
            format!(r#"<borders><border color="{border}" width="100" shift="50"/></borders>"#)
        } else {
            String::new()
        };
        format!(
            r#"<symbol type="2" id="{{id}}" code="{code}" name="s{{id}}"><line_symbol color="{color}" line_width="350" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0">{borders}</line_symbol></symbol>"#
        )
    }

    #[test]
    fn a_road_the_map_draws_without_an_outline_is_stored_as_an_area() {
        // ISSprOM's 501.6 is a brown footprint with black borders; the map's
        // is the brown alone.
        let m = map(&[&road("501.6", 1, -1)], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        let table = SymbolTable::issprom();
        let adapted = adapt(&m, &table);
        assert!(adapted.coords[&0].is_empty(), "the line is not stored");
        assert_eq!(adapted.extras.len(), 1, "{:?}", adapted.warnings);
        let (area, id) = &adapted.extras[0];
        assert_eq!(table.get(*id).unwrap().code, "501.5");
        let shape = crate::mot_cut::area_shape(&area.coords);
        use geo::Area;
        assert!(
            (shape.unsigned_area() - 3.5).abs() < 1e-6,
            "{}",
            shape.unsigned_area()
        );
        assert!(adapted
            .warnings
            .iter()
            .any(|w| w.contains("stored as areas")));
    }

    #[test]
    fn a_road_the_map_outlines_too_stays_a_line() {
        let m = map(&[&road("501.6", 1, 0)], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        let adapted = adapt(&m, &SymbolTable::issprom());
        assert!(adapted.coords.is_empty() && adapted.extras.is_empty());
    }

    #[test]
    fn a_line_of_another_colour_than_the_standards_stays_a_line() {
        // Black, where 501.6's middle is brown: not the same thing outlined.
        let m = map(&[&road("501.6", 0, -1)], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        let adapted = adapt(&m, &SymbolTable::issprom());
        assert!(adapted.coords.is_empty() && adapted.extras.is_empty());
    }

    /// A symbol stored as another and filled under is one warning, which says
    /// both; one stored as itself and filled under has a warning of its own.
    #[test]
    fn a_stairway_filled_under_is_one_warning_with_what_it_is_stored_as() {
        use crate::map::Georeferencing;
        use crate::mot_convert::{convert, Options};
        use crate::mot_symbols::Match;
        use crate::orthophoto::GeographicAnchor;
        let line: &[(f64, f64)] = &[(0.0, 0.0), (10.0, 0.0)];
        let mut m = map(
            &[&stairway("532.1", 1), &stairway("532", 1)],
            &[(0, line), (0, line), (1, line)],
        );
        let anchor = GeographicAnchor {
            lat: 44.4938,
            lon: 11.343,
            declination: 0.0,
        };
        let (ref_point_x, ref_point_y) = crate::osm_convert::utm(32, (anchor.lon, anchor.lat));
        m.georeferencing = Some(Georeferencing {
            scale: 4000,
            epsg: 32632,
            ref_point_x,
            ref_point_y,
            ..Default::default()
        });
        let table = SymbolTable::issprom();
        let converted = convert(&m, &anchor, &table, 0, &Options::default()).unwrap();
        let about = |s: usize| -> Vec<&SymbolNote> {
            converted.notes.iter().filter(|n| n.symbol == s).collect()
        };
        let (stairway, paved) = (
            table.id_of("532").unwrap(),
            table
                .get(converted.notes[0].became.last().copied().unwrap())
                .unwrap(),
        );
        assert!(paved.code.starts_with("501"), "{}", paved.code);

        let variant = about(0);
        assert_eq!(variant.len(), 1, "{:?}", converted.notes);
        let variant = variant[0];
        assert_eq!(
            variant.became,
            vec![stairway, table.id_of(&paved.code).unwrap()]
        );
        assert_eq!((variant.how, variant.objects), (Some(Match::Parent), 2));
        assert!(
            variant
                .text
                .starts_with("symbol 532.1 \"s0\" stored as 532 ")
                && variant.text.contains(", its lines filled under with 501")
                && variant.text.ends_with(": 2 objects"),
            "{}",
            variant.text
        );

        let same = about(1);
        assert_eq!(same.len(), 1, "{:?}", converted.notes);
        assert_eq!((same[0].how, same[0].objects), (None, 1));
        assert!(
            same[0]
                .text
                .starts_with("lines of symbol 532 \"s1\" filled under with 501"),
            "{}",
            same[0].text
        );
        // One warning each, as the notes have them.
        let texts: Vec<&String> = converted.notes.iter().map(|n| &n.text).collect();
        assert_eq!(
            converted
                .warnings
                .iter()
                .filter(|w| w.contains("532"))
                .collect::<Vec<_>>(),
            texts
        );
    }

    #[test]
    fn a_stairway_the_map_leaves_empty_gets_nothing_under_it() {
        let m = map(&[&stairway("532", -1)], &[(0, &[(0.0, 0.0), (10.0, 0.0)])]);
        assert!(adapt(&m, &SymbolTable::issprom()).extras.is_empty());
    }

    #[test]
    fn a_single_dot_the_standard_has_as_an_area_only_is_the_smallest_area() {
        let dot = r#"<symbol type="1" id="{id}" code="113.1" name="Broken ground, single dot"><point_symbol inner_radius="150" inner_color="0" outer_width="0" outer_color="-1" elements="0"/></symbol>"#;
        let mut m = map(&[dot], &[]);
        let mut point = Object::new(ObjectKind::Point);
        point.symbol_index = Some(0);
        point.coords = vec![Coord::new(5.0, 7.0, 0)];
        m.objects.push(point);
        let table = SymbolTable::issprom();
        assert!(table.closest(&m.symbols[0], &m).is_none());
        let adapted = adapt(&m, &table);
        assert!(adapted.coords[&0].is_empty(), "the point is not stored");
        assert_eq!(adapted.extras.len(), 1, "{:?}", adapted.warnings);
        let (area, id) = &adapted.extras[0];
        let entry = table.get(*id).unwrap();
        assert_eq!(entry.code, "113");
        let side = entry.least_side.unwrap();
        assert!(side > 0.3 && side < 1.5, "{side}");
        let xs: Vec<f64> = area.coords.iter().map(|c| c.x).collect();
        assert!((xs.iter().cloned().fold(f64::MIN, f64::max) - (5.0 + side / 2.0)).abs() < 1e-9);
        assert!(adapted
            .warnings
            .iter()
            .any(|w| w.contains("stored as areas of 113")));
    }

    #[test]
    fn single_dots_drawn_close_together_are_one_area() {
        let dot = r#"<symbol type="1" id="{id}" code="210.1" name="Stony ground, single dot"><point_symbol inner_radius="125" inner_color="0" outer_width="0" outer_color="-1" elements="0"/></symbol>"#;
        let mut m = map(&[dot], &[]);
        for (x, y) in [(0.0, 0.0), (0.3, 0.1), (5.0, 5.0)] {
            let mut point = Object::new(ObjectKind::Point);
            point.symbol_index = Some(0);
            point.coords = vec![Coord::new(x, y, 0)];
            m.objects.push(point);
        }
        let adapted = adapt(&m, &SymbolTable::issprom());
        assert_eq!(adapted.extras.len(), 2, "{:?}", adapted.warnings);
        assert!((0..3).all(|i| adapted.coords[&i].is_empty()));
    }

    #[test]
    fn a_single_dot_a_symbol_map_names_stays_a_single_dot() {
        // ISSprOM's set carries a single dot of broken and of stony ground, not
        // standard but accepted (Ori to-do #62): a symbol map's line makes a map's
        // single dots them, each the point it was.
        let table = SymbolTable::issprom()
            .with_symbol_map(
                &crate::mot_symbols::SymbolMap::parse(
                    "[ISSprOM 2019-2]\n113.1 113.1.90\n210.2 210.1.90\n",
                )
                .unwrap(),
            )
            .unwrap();
        for (code, became) in [("113.1", "113.1.90"), ("210.2", "210.1.90")] {
            let dot = format!(
                r#"<symbol type="1" id="{{id}}" code="{code}" name="Single dot"><point_symbol inner_radius="100" inner_color="0" outer_width="0" outer_color="-1" elements="0"/></symbol>"#
            );
            let mut m = map(&[&dot], &[]);
            let mut point = Object::new(ObjectKind::Point);
            point.symbol_index = Some(0);
            point.coords = vec![Coord::new(5.0, 7.0, 0)];
            m.objects.push(point);
            let (id, _) = table.closest(&m.symbols[0], &m).expect(code);
            let entry = table.get(id).unwrap();
            assert_eq!(entry.code, became);
            assert_eq!(entry.kind, crate::mot_symbols::SymbolKind::Point);
            assert!(entry.accepted);
            let adapted = adapt(&m, &table);
            assert!(adapted.extras.is_empty(), "{:?}", adapted.warnings);
            assert!(!adapted.coords.contains_key(&0), "the point stays as it is");
        }
    }

    #[test]
    fn the_dotted_areas_have_a_smallest_square() {
        let table = SymbolTable::issprom();
        for code in ["113", "210"] {
            let side = table.get(table.id_of(code).unwrap()).unwrap().least_side;
            eprintln!("{code}: {side:?}");
            assert!(side.is_some_and(|s| s < 1.5), "{code}: {side:?}");
        }
    }

    /// A club's area of `code` drawn with its own border: its fill (`paved`)
    /// and its border (`paved`, 0.1 mm) in one symbol, the border hidden or
    /// not. With 714.0, a club's dehor.
    fn bordered(code: &str, hidden: bool) -> String {
        format!(
            r#"<symbol type="16" id="{{id}}" code="{code}" name="s{{id}}"><combined_symbol parts="2"><part private="true"><symbol type="4" code="714.0.1" name="fill"><area_symbol inner_color="1" min_area="0" patterns="0"/></symbol></part><part private="true"><symbol type="2" code="714.0.2" name="border" is_hidden="{hidden}"><line_symbol color="1" line_width="100" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"/></symbol></part></combined_symbol></symbol>"#
        )
    }

    /// A building: a black area.
    const BUILDING: &str = r#"<symbol type="4" id="{id}" code="521" name="s{id}"><area_symbol inner_color="0" min_area="0" patterns="0"/></symbol>"#;

    fn ring(x: f64, y: f64, side: f64) -> Vec<(f64, f64)> {
        vec![
            (x, y),
            (x + side, y),
            (x + side, y + side),
            (x, y + side),
            (x, y),
        ]
    }

    fn length(coords: &CoordList) -> f64 {
        flatten(coords)
            .iter()
            .flat_map(|part| part.points.windows(2).map(|w| (w[1] - w[0]).length()))
            .sum()
    }

    #[test]
    fn an_out_of_bounds_area_cut_by_a_building_keeps_its_outline_apart_but_along_the_building() {
        let m = map(
            &[&bordered("709.0", false), BUILDING],
            &[(0, &ring(0.0, 0.0, 10.0)), (1, &ring(8.0, -2.0, 4.0))],
        );
        let table = SymbolTable::issprom();
        let adapted = adapt(&m, &table);
        // The fill: cut where the building lies.
        let fill = crate::mot_cut::area_shape(&adapted.coords[&0]);
        use geo::Area;
        assert!(
            (fill.unsigned_area() - 96.0).abs() < 1e-6,
            "{}",
            fill.unsigned_area()
        );
        // Its outline, 709.1, a line of its own along the rest of its edge.
        assert_eq!(adapted.extras.len(), 1, "{:?}", adapted.warnings);
        let (outline, id) = &adapted.extras[0];
        assert_eq!(table.get(*id).unwrap().code, "709.1");
        assert_eq!(outline.symbol_index, Some(0));
        assert!(
            (length(&outline.coords) - 36.0).abs() < 1e-6,
            "{}",
            length(&outline.coords)
        );
        assert!(adapted
            .warnings
            .iter()
            .any(|w| w.contains("outlined apart")));
    }

    #[test]
    fn a_curved_out_of_bounds_area_cut_by_a_building_has_a_curved_outline() {
        // A round area of four curves, a building over its eastern end: what is
        // left of the outline is those curves, not the points they flatten to.
        let mut m = map(
            &[&bordered("709.0", false), BUILDING],
            &[(0, &ring(0.0, 0.0, 10.0)), (1, &ring(8.0, -2.0, 4.0))],
        );
        let k = 10.0 * 0.552_284_75;
        let curve = coord_flag::CURVE_START;
        m.objects[0].coords = [
            (10.0, 0.0, curve),
            (10.0, k, 0),
            (k, 10.0, 0),
            (0.0, 10.0, curve),
            (-k, 10.0, 0),
            (-10.0, k, 0),
            (-10.0, 0.0, curve),
            (-10.0, -k, 0),
            (-k, -10.0, 0),
            (0.0, -10.0, curve),
            (k, -10.0, 0),
            (10.0, -k, 0),
            (10.0, 0.0, coord_flag::CLOSE_POINT),
        ]
        .into_iter()
        .map(|(x, y, f)| Coord::new(x, y, f))
        .collect();
        let adapted = adapt(&m, &SymbolTable::issprom());
        let (outline, _) = &adapted.extras[0];
        let curves = outline.coords.iter().filter(|c| c.is_curve_start()).count();
        assert_eq!(
            (outline.coords.len(), curves),
            (14, 4),
            "{:?}",
            outline.coords
        );
    }

    #[test]
    fn an_out_of_bounds_area_uncut_keeps_its_whole_edge_as_its_outline() {
        let square = ring(0.0, 0.0, 10.0);
        let m = map(&[&bordered("709.0", false)], &[(0, &square)]);
        let adapted = adapt(&m, &SymbolTable::issprom());
        assert_eq!(adapted.extras.len(), 1);
        assert_eq!(adapted.extras[0].0.coords, m.objects[0].coords);
    }

    #[test]
    fn an_out_of_bounds_area_whose_border_is_hidden_has_no_outline() {
        let m = map(&[&bordered("709.0", true)], &[(0, &ring(0.0, 0.0, 10.0))]);
        assert!(adapt(&m, &SymbolTable::issprom()).extras.is_empty());
    }

    #[test]
    fn a_dehor_draws_its_own_outline_as_the_standards_714_does() {
        // ISSprOM's 714 is one symbol, its fill and its outline: nothing is
        // outlined apart, cut or not, the club's border shown or hidden.
        let table = SymbolTable::issprom();
        for hidden in [false, true] {
            let m = map(
                &[&bordered("714.0", hidden), BUILDING],
                &[(0, &ring(0.0, 0.0, 10.0)), (1, &ring(8.0, -2.0, 4.0))],
            );
            let adapted = adapt(&m, &table);
            assert!(adapted.extras.is_empty(), "{:?}", adapted.warnings);
            assert!(adapted.coords.contains_key(&0), "cut by the building");
        }
    }

    #[test]
    fn an_area_the_standard_outlines_itself_gets_no_outline_apart() {
        let table = SymbolTable::issprom();
        let area = |code: &str| table.id_of(code).unwrap();
        // Nor does its 714 any more: 714.2 is deprecated.
        assert!(table.get(area("714")).unwrap().outlined);
        assert_eq!(table.outline_of(area("714"), false, 0.1), None);
        assert!(table.get(area("714.2")).unwrap().deprecated);
        let dashed = table.outline_of(area("709"), true, 0.4).unwrap();
        assert_eq!(table.get(dashed).unwrap().code, "709.2");
        let solid = table.outline_of(area("709"), false, 0.4).unwrap();
        assert_eq!(table.get(solid).unwrap().code, "709.1");
        // ISSprOM's buildings draw their outline.
        assert!(table.get(area("521")).unwrap().outlined);
        assert_eq!(table.outline_of(area("521"), false, 0.14), None);
    }
}
