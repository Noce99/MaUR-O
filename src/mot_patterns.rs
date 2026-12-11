//! An area's fill pattern where the standard's is not its map's (Ori to-do #62).
//!
//! A map's area is stored with the standard's symbol, and the tiles draw the
//! standard's pattern; with [`Options::own_patterns`] they lay it out from the
//! area's own origin, turned as its map turns it. That is the map's pattern only
//! where the two are one pattern: the same lattice and the same elements on it,
//! at the two scales. Where they are not, which a map made with an older set
//! often is (Mapper's ISOM 2017 boulder field has nine triangles on a 3 by 3.33
//! mm lattice at 1:15000, its ISOM 2017-2 eight others on 4.5 by 4.5 mm at
//! 1:10000), the area is looked at again, symbol by symbol, against the
//! standard's:
//!
//! - **Laid out elsewhere** ([`PatternFit`]): where the standard's pattern turned
//!   and shifted is the map's (an offset along the lines, the elements drawn a
//!   little to one side of their point), the tiles lay it out so.
//! - **Made points**: where no turn and no shift makes it the map's, and the
//!   pattern is of randomly placed elements the standard has one of as a point
//!   symbol (the triangles of a boulder field, the dots of broken or of stony
//!   ground), each element its map draws is stored as that point, where it is and
//!   turned as it is, and the area is not stored: the tiles then show every
//!   triangle and every dot where the map showed it, the standard's own. Which
//!   ground the points are (208 or 209, 210 to 212) is told by how dense they are,
//!   as the standards have it of single elements.
//! - **Drawn with the standard's**: otherwise (a regular pattern, or an area with
//!   a fill of its own), as before, and a warning says so.
//!
//! [`Options::own_patterns`]: crate::mot_convert::Options::own_patterns

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

use crate::map::{
    coord_flag, fill_pattern_type, is_color, Coord, FillPattern, Map, Object, ObjectKind,
    PathObject, Point, PointSymbol, Symbol,
};
use crate::mot_adapt::{note, Adapted};
use crate::mot_convert::fill_patterns;
use crate::mot_lattice::keeps_its_map;
use crate::mot_symbols::SymbolTable;
use crate::renderer::{pattern_elements, PatternElement};

/// How far apart two elements, or two lattices, may be and be the same: mm on
/// the standard's paper (a centimetre at 1:10000).
const SAME: f64 = 0.01;

/// The point symbols of the standard each of its areas of randomly placed
/// elements is made of: an area's elements are stored as the one most like each.
/// Only the standard's own: a symbol it accepts without defining it (ISSprOM
/// set's single dots, 113.1.90 and 210.1.90) is one only by a symbol map's line,
/// so ISSprOM's broken and stony ground are not made dots.
const SINGLES: &[(&[&str], &[&str])] = &[
    (&["113", "114"], &["113.1"]),
    (&["208", "209"], &["208.1", "208.2"]),
    (&["210", "211", "212"], &["210.1"]),
];

/// How the standard's pattern is laid out to be the map's: turned by `turn`,
/// and moved as [`apply`](Self::apply) works out.
///
/// Mapper lays a pattern's lines out at its angle turned by the object's
/// pattern rotation, taken within half a turn, and its points along each line
/// one way or the other as that angle is: the lattice of a pattern turned is not
/// that of the pattern square to the paper turned, where the angle passes half a
/// turn. Its elements turn with the object all the same. So the move is worked
/// out for each turn, from how far the two lattices are offset and where the
/// standard's elements are on theirs.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternFit {
    /// Radians, as Mapper turns a pattern (an object's pattern rotation).
    pub turn: f64,
    /// Where the standard's elements are on their lattice less where the map's
    /// are on its, its pattern square to the paper: mm of the map's paper.
    pub elements: Point,
    /// Each of the map's patterns, with how far the standard's is from it.
    pub lattices: Vec<Lattice>,
}

/// One of the map's patterns, against the standard's it is laid out as
/// ([`PatternFit`]): mm of the map's paper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    /// The map's pattern's angle, radians.
    pub angle: f64,
    /// Its offset across its lines less the standard's.
    pub across: f64,
    /// The distance between the lines.
    pub spacing: f64,
    /// A pattern of points: its offset along its lines less the standard's, and
    /// the distance between the points.
    pub along: Option<(f64, f64)>,
}

impl PatternFit {
    /// The pattern rotation and origin, on the map's paper, which lay the
    /// standard's pattern out as the map's is where its own are `rotation` and
    /// `origin`.
    pub fn apply(&self, rotation: f64, origin: Point) -> (f64, Point) {
        (
            rotation + self.turn,
            origin + solve(&self.constraints(rotation)),
        )
    }

    /// What the move from the map's origin must be, the map's pattern turned by
    /// `rotation`: (unit vector `u`, value `v`, period `p`) for u·move = v, give
    /// or take periods `p`.
    fn constraints(&self, rotation: f64) -> Vec<(Point, f64, f64)> {
        // The standard's elements are where the map's are on a lattice moved by
        // this much (turned as Mapper turns them, by -rotation: y down).
        let (c, s) = (rotation.cos(), rotation.sin());
        let e = self.elements;
        let e = Point::new(e.x * c + e.y * s, e.y * c - e.x * s);
        let mut out = Vec::new();
        for l in &self.lattices {
            // As Mapper lays it out ([`crate::renderer`]): its lines' normal at
            // the angle within half a turn, its points along them one way.
            let r = (l.angle + rotation).rem_euclid(PI);
            let normal = Point::new(r.sin(), r.cos());
            let by = if l.along.is_some() { e } else { Point::ZERO };
            out.push((normal, l.across - normal.dot(by), l.spacing));
            if let Some((along, distance)) = l.along {
                let direction = along_lines(r);
                out.push((direction, along - direction.dot(by), distance));
            }
        }
        out
    }

    /// Whether it changes nothing: a move of less than a micrometre of the
    /// map's paper (a set's offset rounded to the micrometre at another scale)
    /// is none.
    fn is_none(&self) -> bool {
        const NONE: f64 = 0.001;
        self.turn == 0.0
            && self.elements.length() < NONE
            && self
                .lattices
                .iter()
                .all(|l| l.across.abs() < NONE && l.along.is_none_or(|(a, _)| a.abs() < NONE))
    }
}

/// The way Mapper lays a pattern's points out along its lines, the lines at
/// `r` (within half a turn): the way it follows each line from where it starts
/// on the edge of the area's box ([`crate::renderer`]).
fn along_lines(r: f64) -> Point {
    let t = Point::new(r.cos(), -r.sin());
    if (r - FRAC_PI_2).abs() < 0.0001 {
        Point::new(0.0, 1.0)
    } else if r.abs() < 0.0001 {
        Point::new(1.0, 0.0)
    } else if r < FRAC_PI_2 {
        -t
    } else {
        t
    }
}

/// `v` less whole periods: within half of one of nothing.
fn wrapped(v: f64, period: f64) -> f64 {
    if period <= 0.0 {
        return v;
    }
    let w = v - (v / period).round() * period;
    if w.abs() < 1e-9 {
        0.0
    } else {
        w
    }
}

/// Whether a move meets the constraints, within [`SAME`] of the standard's
/// paper (`k` times the map's).
fn meets(constraints: &[(Point, f64, f64)], by: Point, k: f64) -> bool {
    constraints
        .iter()
        .all(|&(u, v, period)| wrapped(u.dot(by) - v, period).abs() * k < SAME)
}

/// Looks at each of `map`'s area symbols with a pattern against the standard's
/// symbol it is stored as, in `template`, the set's own symbols: see the
/// module's documentation. Fits go to [`Adapted::pattern_fits`]; the points an
/// area is made of to its extras, the area itself emptied.
pub(crate) fn as_drawn(map: &Map, table: &SymbolTable, template: &Map, adapted: &mut Adapted) {
    // As the tiles draw them: every pattern turns with its object.
    let mut template = template.clone();
    fn rotatable(symbols: &mut [Symbol]) {
        for symbol in symbols {
            match symbol {
                Symbol::Area(a) => a.patterns.iter_mut().for_each(|p| p.rotatable = true),
                Symbol::Combined(c) => rotatable(&mut c.owned_parts),
                _ => {}
            }
        }
    }
    rotatable(&mut template.symbols);
    // mm of the map's paper to mm of the standard's: the same ground.
    let k = match (map.scale_denominator, template.scale_denominator) {
        (m, t) if m > 0 && t > 0 => f64::from(m) / f64::from(t),
        _ => 1.0,
    };
    let mut objects = vec![0usize; map.symbols.len()];
    for o in &map.objects {
        if let (Some(s), ObjectKind::Path(_)) = (o.symbol_index, &o.kind) {
            objects[s] += 1;
        }
    }
    for (s, symbol) in map.symbols.iter().enumerate() {
        if objects[s] == 0 || !symbol.is_visible() {
            continue;
        }
        let mut mine = Vec::new();
        fill_patterns(map, symbol, &mut mine);
        if mine.is_empty() {
            continue;
        }
        let Some((id, _)) = table.closest(symbol, map) else {
            continue;
        };
        let Some(entry) = table.get(id) else {
            continue;
        };
        if keeps_its_map(&entry.code) {
            continue;
        }
        let Some(t) = template
            .symbols
            .iter()
            .position(|x| x.code() == entry.code && !x.is_helper_symbol())
        else {
            continue;
        };
        let mut theirs = Vec::new();
        fill_patterns(&template, &template.symbols[t], &mut theirs);
        if theirs.is_empty() {
            continue;
        }
        // The map's elements on a square of some periods, square to the paper
        // and from its origin, in mm of the standard's paper.
        let side = test_side(&theirs);
        let elements: Vec<PatternElement> = if mine
            .iter()
            .any(|p| p.pattern_type == fill_pattern_type::POINT)
        {
            laid_out(map, s, side / k, 0.0, Point::ZERO)
                .iter()
                .map(|e| scaled(e, k))
                .collect()
        } else {
            Vec::new()
        };
        let n = objects[s];
        let what = format!("{} \"{}\"", symbol.code(), symbol.name());
        let standard = format!("{} \"{}\"", entry.code, entry.name);
        match fit(&mine, &theirs, &elements, map, s, &template, t, side, k) {
            Some(f) if f.is_none() => {}
            Some(f) => {
                let moved = f.apply(0.0, Point::ZERO).1.length();
                let text = format!(
                    "areas of symbol {what}: the pattern of {standard} laid out turned by \
                     {:.2}° and moved by {moved:.3} mm, where it is the map's: {n} objects",
                    f.turn.to_degrees(),
                );
                adapted.pattern_fits.insert(s, f);
                note(adapted, text, s, vec![id], n);
            }
            None => {
                let singles = singles(table, &template, &entry.code);
                let made = match symbol {
                    Symbol::Area(a)
                        if !is_color(a.color)
                            && mine
                                .iter()
                                .all(|p| p.pattern_type == fill_pattern_type::POINT)
                            && !elements.is_empty()
                            && elements
                                .iter()
                                .all(|e| single_for(e, &singles, 1.0).is_some()) =>
                    {
                        Some(made_points(map, s, &singles, k, adapted))
                    }
                    _ => None,
                };
                match made {
                    Some(made) => {
                        let points: Vec<String> = made
                            .iter()
                            .filter(|(_, n)| *n > 0)
                            .map(|(id, n)| {
                                let e = table.get(*id).expect("an id of the table");
                                format!("{n} of {} \"{}\"", e.code, e.name)
                            })
                            .collect();
                        let text = format!(
                            "areas of symbol {what} stored as the elements their pattern draws, \
                             {}: their pattern is not that of {standard}, and no turn or shift \
                             makes it so: {n} objects",
                            if points.is_empty() {
                                "none".to_string()
                            } else {
                                points.join(", ")
                            },
                        );
                        let became = made.iter().filter(|(_, n)| *n > 0).map(|(id, _)| *id);
                        note(adapted, text, s, became.collect(), n);
                    }
                    None => {
                        let text = format!(
                            "areas of symbol {what} drawn with the pattern of {standard}, which \
                             is not the map's, and no turn or shift makes it so: {n} objects"
                        );
                        note(adapted, text, s, vec![id], n);
                    }
                }
            }
        }
    }
}

/// The side, in mm of the standard's paper, of the square the two patterns are
/// laid out on to be compared: eight of the longest period, and the middle
/// half of it compared, two periods from its edge.
fn test_side(theirs: &[&FillPattern]) -> f64 {
    let period = theirs
        .iter()
        .map(|p| p.line_spacing.max(p.point_distance))
        .fold(0.0, f64::max);
    (8.0 * period).max(10.0)
}

/// The elements `map`'s symbol `s` draws on a square `side` mm across round the
/// paper's origin, its pattern turned by `turn` and laid out from `origin`.
fn laid_out(map: &Map, s: usize, side: f64, turn: f64, origin: Point) -> Vec<PatternElement> {
    let h = side / 2.0;
    let mut object = Object::new(ObjectKind::Path(PathObject {
        pattern_rotation: turn,
        pattern_origin: origin,
    }));
    object.symbol_index = Some(s);
    object.coords = vec![
        Coord::new(-h, -h, 0),
        Coord::new(h, -h, 0),
        Coord::new(h, h, 0),
        Coord::new(-h, h, 0),
        Coord::new(-h, -h, coord_flag::CLOSE_POINT),
    ];
    pattern_elements(map, &object)
}

/// Whether every element of `a` within `half` of the origin is one of `b`, and
/// the other way round.
fn same_within(a: &[PatternElement], b: &[PatternElement], half: f64) -> bool {
    let within = |e: &&PatternElement| e.middle().x.abs() <= half && e.middle().y.abs() <= half;
    let (ia, ib) = (Index::new(a), Index::new(b));
    a.iter().filter(within).all(|e| ib.has(e, Point::ZERO))
        && b.iter().filter(within).all(|e| ia.has(e, Point::ZERO))
}

/// `e` enlarged `k` times about the paper's origin.
fn scaled(e: &PatternElement, k: f64) -> PatternElement {
    match e {
        PatternElement::Polygon { corners, color } => PatternElement::Polygon {
            corners: corners.iter().map(|&p| p * k).collect(),
            color: *color,
        },
        PatternElement::Dot {
            middle,
            radius,
            color,
        } => PatternElement::Dot {
            middle: *middle * k,
            radius: radius * k,
            color: *color,
        },
        PatternElement::Other { at } => PatternElement::Other { at: *at * k },
    }
}

/// An angle in `(-π, π]`.
fn turn_of(a: f64) -> f64 {
    let r = a.rem_euclid(2.0 * PI);
    if r > PI {
        r - 2.0 * PI
    } else {
        r
    }
}

/// How the standard's patterns `theirs` (of the template's symbol `t`) are laid
/// out to be the map's `mine` (of `map`'s symbol `s`, `k` times smaller), whose
/// elements on a square of `side` (mm of the standard's paper) are `elements`:
/// `None` where no turn and no move does it. A fit is drawn at several turns of
/// the area, and its elements are compared, before it is taken.
#[allow(clippy::too_many_arguments)]
fn fit(
    mine: &[&FillPattern],
    theirs: &[&FillPattern],
    elements: &[PatternElement],
    map: &Map,
    s: usize,
    template: &Map,
    t: usize,
    side: f64,
    k: f64,
) -> Option<PatternFit> {
    let kind = |ps: &[&FillPattern], ty: i32| ps.iter().filter(|p| p.pattern_type == ty).count();
    if mine.len() != theirs.len()
        || kind(mine, fill_pattern_type::LINE) != kind(theirs, fill_pattern_type::LINE)
    {
        return None;
    }
    // The turns which put the first of the map's patterns on one of the
    // standard's: a lattice is the same turned half round, its elements not.
    let first = mine[0];
    let mut turns: Vec<f64> = Vec::new();
    for p in theirs
        .iter()
        .filter(|p| p.pattern_type == first.pattern_type)
    {
        for half in [0.0, PI] {
            let turn = turn_of(first.angle - p.angle + half);
            let turn = if turn.abs() < 1e-9 { 0.0 } else { turn };
            if !turns.iter().any(|&u| turn_of(u - turn).abs() < 1e-9) {
                turns.push(turn);
            }
        }
    }
    let points = kind(mine, fill_pattern_type::POINT) > 0;
    // Where the map's pattern turns with its object, a fit must hold at every
    // turn; where it does not, the tiles lay it out square to the paper.
    let turning = mine.iter().any(|p| p.rotatable);
    let period = mine
        .iter()
        .map(|p| p.line_spacing.max(p.point_distance))
        .fold(0.0, f64::max);
    for turn in turns {
        // Each of the map's patterns on one of the standard's: the same
        // lattice, at the same angle within half a turn.
        let mut lattices = Vec::new();
        let mut used = vec![false; theirs.len()];
        for m in mine {
            let found = theirs.iter().enumerate().find(|(i, p)| {
                !used[*i]
                    && p.pattern_type == m.pattern_type
                    && (m.line_spacing * k - p.line_spacing).abs() < SAME
                    && (m.pattern_type == fill_pattern_type::POINT
                        || (m.line_width * k - p.line_width).abs() < SAME)
                    && (m.pattern_type == fill_pattern_type::LINE
                        || (m.point_distance * k - p.point_distance).abs() < SAME)
                    && wrapped(m.angle - p.angle - turn, PI).abs() < 1e-6
            });
            let Some((i, p)) = found else {
                break;
            };
            used[i] = true;
            let spacing = p.line_spacing / k;
            lattices.push(Lattice {
                angle: m.angle,
                across: wrapped(m.line_offset - p.line_offset / k, spacing),
                spacing,
                along: (m.pattern_type == fill_pattern_type::POINT).then(|| {
                    let distance = p.point_distance / k;
                    (
                        wrapped(m.offset_along_line - p.offset_along_line / k, distance),
                        distance,
                    )
                }),
            });
        }
        if lattices.len() != mine.len() {
            continue;
        }
        let mut fit = PatternFit {
            turn,
            elements: Point::ZERO,
            lattices,
        };
        if !points {
            if verified(&fit, map, s, template, t, side, k, turning) {
                return Some(fit);
            }
            continue;
        }
        // Where the standard's points of the map's first lattice are, from the
        // map's origin: the map's elements there, the standard's moved by `d`.
        let first_points = PatternFit {
            lattices: fit
                .lattices
                .iter()
                .filter(|l| l.along.is_some())
                .copied()
                .take(1)
                .collect(),
            ..fit.clone()
        };
        let v = solve(&first_points.constraints(0.0));
        // The standard's elements laid out turned, moved by what puts one of them
        // on the map's element nearest the middle.
        let drawn = laid_out(template, t, side, turn, Point::ZERO);
        let Some(e0) = elements.iter().min_by(|a, b| {
            a.middle()
                .length()
                .partial_cmp(&b.middle().length())
                .unwrap_or(std::cmp::Ordering::Equal)
        }) else {
            continue;
        };
        let mut candidates: Vec<&PatternElement> = drawn
            .iter()
            .filter(|e| congruent(e0, e) && (e.middle() - e0.middle()).length() <= period * k)
            .collect();
        candidates.sort_by(|a, b| {
            let da = (a.middle() - e0.middle()).length();
            let db = (b.middle() - e0.middle()).length();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let index = Index::new(&drawn);
        let mine_index = Index::new(elements);
        let half = side / 4.0;
        let within = |p: Point| p.x.abs() <= half && p.y.abs() <= half;
        for c in candidates {
            // On the standard's paper: square to the paper, from its origin.
            let d = e0.middle() - c.middle();
            let alike = elements
                .iter()
                .filter(|e| within(e.middle()))
                .all(|e| index.has(e, d))
                && drawn
                    .iter()
                    .filter(|e| within(e.middle() + d))
                    .all(|e| mine_index.has(e, -d));
            if !alike {
                continue;
            }
            fit.elements = v - d / k;
            if verified(&fit, map, s, template, t, side, k, turning) {
                return Some(fit);
            }
        }
    }
    None
}

/// Whether `fit` lays the standard's pattern out as the map's is laid out, at
/// several turns (only square to the paper where the map's does not turn,
/// `turning`) and from an origin off the paper's: each lattice offset as it
/// says, and the elements of the two the same.
#[allow(clippy::too_many_arguments)]
fn verified(
    fit: &PatternFit,
    map: &Map,
    s: usize,
    template: &Map,
    t: usize,
    side: f64,
    k: f64,
    turning: bool,
) -> bool {
    let (rotations, origin): (&[f64], Point) = if turning {
        (&[0.0, 0.7, 2.0, -2.0, 1.3, -0.4], Point::new(0.37, -0.21))
    } else {
        (&[0.0], Point::ZERO)
    };
    let points = fit.lattices.iter().any(|l| l.along.is_some());
    rotations.iter().all(|&rotation| {
        let (turned, at) = fit.apply(rotation, origin);
        if !meets(&fit.constraints(rotation), at - origin, k) {
            return false;
        }
        if !points {
            return true;
        }
        let mine: Vec<PatternElement> = laid_out(map, s, side / k, rotation, origin)
            .iter()
            .map(|e| scaled(e, k))
            .collect();
        let theirs = laid_out(template, t, side, turned, at * k);
        same_within(&mine, &theirs, side / 4.0)
    })
}

/// A shift meeting the first two constraints not along one line (n·d = value),
/// or the first alone.
fn solve(constraints: &[(Point, f64, f64)]) -> Point {
    let Some(&(n1, v1, _)) = constraints.first() else {
        return Point::ZERO;
    };
    let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
    match constraints
        .iter()
        .find(|(n, _, _)| cross(n1, *n).abs() > 1e-6)
    {
        Some(&(n2, v2, _)) => {
            let det = cross(n1, n2);
            Point::new((v1 * n2.y - v2 * n1.y) / det, (n1.x * v2 - n2.x * v1) / det)
        }
        None => n1 * v1,
    }
}

/// Whether two elements are alike but for where they are.
fn congruent(a: &PatternElement, b: &PatternElement) -> bool {
    match (a, b) {
        (
            PatternElement::Polygon { corners: ca, .. },
            PatternElement::Polygon { corners: cb, .. },
        ) => {
            if ca.len() != cb.len() {
                return false;
            }
            let (ma, mb) = (a.middle(), b.middle());
            ca.iter()
                .all(|&p| cb.iter().any(|&q| ((p - ma) - (q - mb)).length() < SAME))
        }
        (PatternElement::Dot { radius: ra, .. }, PatternElement::Dot { radius: rb, .. }) => {
            (ra - rb).abs() < SAME
        }
        (PatternElement::Other { .. }, PatternElement::Other { .. }) => true,
        _ => false,
    }
}

/// Elements by where they are, to find one at a place.
struct Index<'a> {
    cells: HashMap<(i64, i64), Vec<&'a PatternElement>>,
}

impl<'a> Index<'a> {
    const CELL: f64 = 0.1;

    fn new(elements: &'a [PatternElement]) -> Index<'a> {
        let mut cells: HashMap<(i64, i64), Vec<&PatternElement>> = HashMap::new();
        for e in elements {
            cells.entry(Self::cell(e.middle())).or_default().push(e);
        }
        Index { cells }
    }

    fn cell(p: Point) -> (i64, i64) {
        (
            (p.x / Self::CELL).floor() as i64,
            (p.y / Self::CELL).floor() as i64,
        )
    }

    /// Whether one of the elements, moved by `by`, is `e`.
    fn has(&self, e: &PatternElement, by: Point) -> bool {
        let at = e.middle() - by;
        let (cx, cy) = Self::cell(at);
        (cx - 1..=cx + 1).any(|x| {
            (cy - 1..=cy + 1).any(|y| {
                self.cells.get(&(x, y)).is_some_and(|v| {
                    v.iter()
                        .any(|f| (f.middle() - at).length() < SAME && congruent(e, f))
                })
            })
        })
    }
}

/// What a point symbol draws, about where it is placed (mm of its paper).
#[derive(Clone, Debug)]
enum Single {
    /// One filled polygon of straight edges: its corners.
    Polygon(Vec<Point>),
    /// One filled dot: its radius.
    Dot(f64),
}

/// The point symbols of `table` an area of the standard's `code` is made of,
/// with what each draws (`template`'s symbols).
fn singles(table: &SymbolTable, template: &Map, code: &str) -> Vec<(u16, Single)> {
    let Some((_, points)) = SINGLES.iter().find(|(areas, _)| areas.contains(&code)) else {
        return Vec::new();
    };
    points
        .iter()
        .filter_map(|code| {
            let id = table.id_of(code)?;
            if table.get(id)?.accepted {
                return None;
            }
            let symbol = template
                .symbols
                .iter()
                .find(|s| s.code() == *code && !s.is_helper_symbol())?;
            let Symbol::Point(p) = symbol else {
                return None;
            };
            Some((id, single_of(p)?))
        })
        .collect()
}

/// What `point` draws, where it is one polygon or one dot.
fn single_of(point: &PointSymbol) -> Option<Single> {
    let ring = is_color(point.outer_color) && point.outer_width > 0.0;
    let dot = is_color(point.inner_color) && point.inner_radius > 0.0;
    if ring {
        return None;
    }
    match (dot, point.elements.as_slice()) {
        (true, []) => Some(Single::Dot(point.inner_radius)),
        (false, [element]) => match &element.symbol {
            Symbol::Area(a) if is_color(a.color) && a.patterns.is_empty() => {
                let coords = &element.object.coords;
                if coords
                    .iter()
                    .any(|c| c.flags & coord_flag::CURVE_START != 0)
                {
                    return None;
                }
                let mut corners: Vec<Point> = coords.iter().map(|c| c.pos()).collect();
                if corners.len() > 1 && corners.first() == corners.last() {
                    corners.pop();
                }
                (corners.len() >= 3).then_some(Single::Polygon(corners))
            }
            _ => None,
        },
        _ => None,
    }
}

/// A polygon's area.
fn area(corners: &[Point]) -> f64 {
    let n = corners.len();
    (0..n)
        .map(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        })
        .sum::<f64>()
        .abs()
        / 2.0
}

/// Of `singles`, the one most like `e`, an element on the map's paper (`k` times
/// smaller than the standard's): of its kind and corners, closest in size, and
/// within a factor of 1.4 of it.
fn single_for<'a>(
    e: &PatternElement,
    singles: &'a [(u16, Single)],
    k: f64,
) -> Option<&'a (u16, Single)> {
    let size = |s: &Single| -> Option<f64> {
        match (e, s) {
            (PatternElement::Polygon { corners, .. }, Single::Polygon(c))
                if corners.len() == c.len() =>
            {
                Some((area(corners) * k * k / area(c)).sqrt())
            }
            (PatternElement::Dot { radius, .. }, Single::Dot(r)) => Some(radius * k / r),
            _ => None,
        }
    };
    singles
        .iter()
        .filter_map(|s| Some((s, size(&s.1)?.ln().abs())))
        .filter(|(_, off)| *off <= 1.4f64.ln())
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(s, _)| s)
}

/// Where a point of `single` goes, and its rotation (an object's, as Mapper
/// keeps it), to draw as `e` (on the map's paper, `k` times smaller than the
/// standard's): a dot in its middle; a polygon turned and placed where its
/// corners come closest to the element's.
fn placed(e: &PatternElement, single: &Single, k: f64) -> (Point, f64) {
    let (PatternElement::Polygon { corners, .. }, Single::Polygon(c)) = (e, single) else {
        return (e.middle(), 0.0);
    };
    let n = c.len();
    let theirs: Vec<Point> = c.iter().map(|&p| p / k).collect();
    let mean = |ps: &[Point]| ps.iter().fold(Point::ZERO, |a, &p| a + p) / ps.len() as f64;
    let (me, mt) = (mean(corners), mean(&theirs));
    let rotate =
        |p: Point, a: f64| Point::new(p.x * a.cos() - p.y * a.sin(), p.x * a.sin() + p.y * a.cos());
    let mut best = (f64::MAX, 0.0);
    for backwards in [false, true] {
        for start in 0..n {
            let pair = |i: usize| {
                let j = if backwards {
                    (start + n - i) % n
                } else {
                    (start + i) % n
                };
                (theirs[j] - mt, corners[i] - me)
            };
            let (mut dot, mut cross) = (0.0, 0.0);
            for i in 0..n {
                let (a, b) = pair(i);
                dot += a.x * b.x + a.y * b.y;
                cross += a.x * b.y - a.y * b.x;
            }
            let angle = cross.atan2(dot);
            let off: f64 = (0..n)
                .map(|i| {
                    let (a, b) = pair(i);
                    (rotate(a, angle) - b).length().powi(2)
                })
                .sum();
            if off < best.0 {
                best = (off, angle);
            }
        }
    }
    let angle = best.1;
    // Drawn turned by -rotation (Mapper's renderer, y down).
    (me - rotate(mt, angle), turn_of(-angle))
}

/// Stores each element the objects of `map`'s symbol `s` draw as the point of
/// `singles` most like it, and empties the objects: how many points of each.
fn made_points(
    map: &Map,
    s: usize,
    singles: &[(u16, Single)],
    k: f64,
    adapted: &mut Adapted,
) -> Vec<(u16, usize)> {
    let mut made: Vec<(u16, usize)> = singles.iter().map(|(id, _)| (*id, 0)).collect();
    for (index, object) in map.objects.iter().enumerate() {
        if object.symbol_index != Some(s) || !matches!(object.kind, ObjectKind::Path(_)) {
            continue;
        }
        // As the map shows it: what is left of it where it was cut.
        let mut shown = object.clone();
        if let Some(coords) = adapted.coords.get(&index) {
            shown.coords = coords.clone();
        }
        let elements = if shown.coords.is_empty() {
            Vec::new()
        } else {
            pattern_elements(map, &shown)
        };
        for e in &elements {
            let Some((id, single)) = single_for(e, singles, k) else {
                continue;
            };
            let (at, rotation) = placed(e, single, k);
            let mut point = Object::new(ObjectKind::Point);
            point.symbol_id = object.symbol_id;
            point.symbol_index = Some(s);
            point.coords = vec![Coord::new(at.x, at.y, 0)];
            point.rotation = rotation;
            adapted.extras.push((point, *id));
            if let Some(m) = made.iter_mut().find(|(m, _)| m == id) {
                m.1 += 1;
            }
        }
        adapted.coords.insert(index, Vec::new());
    }
    made
}

/// Scales the patterns of `map`'s area symbol `s` by `f`, as a map at another
/// scale has them on its paper (1:15000 against ISOM's 1:10000: `f` is 2/3).
#[cfg(test)]
pub(crate) fn scale_patterns(map: &mut Map, s: usize, f: f64) {
    let Symbol::Area(a) = &mut map.symbols[s] else {
        panic!("not an area");
    };
    for p in &mut a.patterns {
        p.line_spacing *= f;
        p.line_offset *= f;
        p.offset_along_line *= f;
        p.point_distance *= f;
        p.line_width *= f;
        if let Some(point) = p.point.as_mut() {
            point.inner_radius *= f;
            point.outer_width *= f;
            for e in &mut point.elements {
                for c in &mut e.object.coords {
                    c.x *= f;
                    c.y *= f;
                }
                if let Symbol::Point(q) = &mut e.symbol {
                    q.inner_radius *= f;
                    q.outer_width *= f;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mot_adapt::adapt_with;
    use crate::xml_reader::read_xml_map_str;

    /// ISOM's set with nothing on it, as a 1:15000 map has it: every symbol
    /// two thirds the size of the set's on its paper, its patterns too.
    fn isom_15000() -> (Map, Map, SymbolTable) {
        let table = SymbolTable::isom();
        let (template, _) = read_xml_map_str(table.reference()).unwrap();
        let mut map = template.clone();
        map.objects.clear();
        map.scale_denominator = 15000;
        for s in 0..map.symbols.len() {
            if matches!(map.symbols[s], Symbol::Area(_)) {
                scale_patterns(&mut map, s, 1.0 / 1.5);
            }
        }
        (map, template, table)
    }

    fn index_of(map: &Map, code: &str) -> usize {
        map.symbols
            .iter()
            .position(|s| s.code() == code && !s.is_helper_symbol())
            .unwrap()
    }

    /// A square area of `map`'s symbol `s`, `side` mm across round the paper's
    /// origin, its pattern turned by `rotation` and laid out from `origin`.
    fn square(map: &Map, s: usize, side: f64, rotation: f64, origin: Point) -> Object {
        let mut o = laid_out_object(side);
        o.kind = ObjectKind::Path(PathObject {
            pattern_rotation: rotation,
            pattern_origin: origin,
        });
        o.symbol_index = Some(s);
        o.symbol_id = map.symbol_ids[s];
        o
    }

    fn laid_out_object(side: f64) -> Object {
        let h = side / 2.0;
        let mut o = Object::new(ObjectKind::Path(PathObject::default()));
        o.coords = vec![
            Coord::new(-h, -h, 0),
            Coord::new(h, -h, 0),
            Coord::new(h, h, 0),
            Coord::new(-h, h, 0),
            Coord::new(-h, -h, coord_flag::CLOSE_POINT),
        ];
        o
    }

    /// Turns `p` as Mapper turns a point drawn turned by `rotation` (y down).
    fn turned(p: Point, rotation: f64) -> Point {
        let (c, s) = (rotation.cos(), rotation.sin());
        Point::new(p.x * c - p.y * s, p.y * c + p.x * s)
    }

    /// A pattern which is the standard's turned and moved (its lattice turned
    /// with its elements, offset across its lines and along them) is laid out
    /// so: the map's elements are the standard's, however the area turns its
    /// pattern and wherever it lays it out from.
    #[test]
    fn the_standards_pattern_turned_and_moved_is_the_maps() {
        let (mut map, template, table) = isom_15000();
        let s = index_of(&map, "210");
        let turn = 0.25;
        if let Symbol::Area(a) = &mut map.symbols[s] {
            let p = &mut a.patterns[0];
            p.angle += turn;
            p.line_offset += 0.3;
            p.offset_along_line += 0.2;
            for e in &mut p.point.as_mut().unwrap().elements {
                for c in &mut e.object.coords {
                    let q = turned(c.pos(), -turn);
                    (c.x, c.y) = (q.x, q.y);
                }
            }
        }
        map.objects.push(square(&map, s, 30.0, 0.0, Point::ZERO));
        let adapted = adapt_with(&map, &table, true);
        let fit = adapted.pattern_fits[&s].clone();
        assert!((fit.turn - turn).abs() < 1e-9, "{fit:?}");
        assert!(adapted.extras.is_empty() && adapted.coords.is_empty());
        let t = index_of(&template, "210");
        for (rotation, origin) in [
            (0.0, Point::ZERO),
            (0.7, Point::new(1.234, -0.567)),
            (-2.0, Point::new(-3.0, 5.0)),
        ] {
            let mine: Vec<PatternElement> =
                pattern_elements(&map, &square(&map, s, 40.0, rotation, origin))
                    .iter()
                    .map(|e| scaled(e, 1.5))
                    .collect();
            let (r, o) = fit.apply(rotation, origin);
            let theirs = pattern_elements(&template, &square(&template, t, 60.0, r, o * 1.5));
            assert!(mine.len() > 100, "{}", mine.len());
            assert!(same_within(&mine, &theirs, 20.0), "turned {rotation}");
        }
    }

    /// The map's own pattern of the standard's is no fit: nothing changes.
    #[test]
    fn the_standards_own_pattern_changes_nothing() {
        let (mut map, _, table) = isom_15000();
        for code in ["209", "210", "211", "310", "408", "412", "709"] {
            let s = index_of(&map, code);
            map.objects
                .push(square(&map, s, 30.0, 0.3, Point::new(1.0, 2.0)));
        }
        let adapted = adapt_with(&map, &table, true);
        assert!(
            adapted.pattern_fits.is_empty(),
            "{:?}",
            adapted.pattern_fits
        );
        assert!(adapted.notes.is_empty(), "{:?}", adapted.warnings);
        assert!(adapted.extras.is_empty());
    }

    /// A boulder field whose triangles are not the standard's (its lattice
    /// longer one way, as an older set's 209 at 1:15000 is) is stored as its
    /// triangles: one of the standard's single triangle where each was, turned
    /// as it was, corner on corner; the area is not stored.
    #[test]
    fn a_boulder_field_not_the_standards_is_its_triangles() {
        let (mut map, template, table) = isom_15000();
        let s = index_of(&map, "209");
        if let Symbol::Area(a) = &mut map.symbols[s] {
            a.patterns[0].line_spacing *= 1.11;
        }
        let area = square(&map, s, 12.0, 0.4, Point::new(0.5, 0.5));
        map.objects.push(area.clone());
        let adapted = adapt_with(&map, &table, true);
        assert!(adapted.coords[&0].is_empty(), "the area is stored");
        assert!(adapted.pattern_fits.is_empty());
        let elements = pattern_elements(&map, &area);
        assert!(elements.len() > 50, "{}", elements.len());
        assert_eq!(adapted.extras.len(), elements.len());
        let id = table.id_of("208.1").unwrap();
        let Some(Single::Polygon(corners)) = template.symbols.iter().find_map(|x| match x {
            Symbol::Point(p) if p.code == "208.1" => single_of(p),
            _ => None,
        }) else {
            panic!("no triangle");
        };
        for ((point, made), e) in adapted.extras.iter().zip(&elements) {
            assert_eq!(*made, id);
            assert_eq!(point.symbol_index, Some(s));
            let PatternElement::Polygon {
                corners: theirs, ..
            } = e
            else {
                panic!("{e:?}");
            };
            let at = point.coords[0].pos();
            for &c in &corners {
                let drawn = turned(c / 1.5, -point.rotation) + at;
                let off = theirs
                    .iter()
                    .map(|&q| (q - drawn).length())
                    .fold(f64::MAX, f64::min);
                assert!(off < 0.002, "a corner {off} mm off");
            }
        }
        assert!(
            adapted.warnings.iter().any(|w| w.contains("208.1")),
            "{:?}",
            adapted.warnings
        );
    }

    /// Stony ground whose dots are not the standard's is its dots, each the
    /// standard's single dot where it was; an area too small for a dot of its
    /// lattice is none.
    #[test]
    fn stony_ground_not_the_standards_is_its_dots() {
        let (mut map, _, table) = isom_15000();
        let s = index_of(&map, "211");
        if let Symbol::Area(a) = &mut map.symbols[s] {
            a.patterns[0].point_distance *= 0.9;
        }
        let area = square(&map, s, 8.0, 0.0, Point::ZERO);
        map.objects.push(area.clone());
        let adapted = adapt_with(&map, &table, true);
        let dots = pattern_elements(&map, &area);
        assert!(!dots.is_empty());
        let id = table.id_of("210.1").unwrap();
        assert_eq!(adapted.extras.len(), dots.len());
        for ((point, made), e) in adapted.extras.iter().zip(&dots) {
            assert_eq!(*made, id);
            assert!((point.coords[0].pos() - e.middle()).length() < 1e-9);
        }
    }

    /// A regular pattern not the standard's (marsh's lines further apart), or
    /// one of an area with a fill of its own (rough open land's trees further
    /// apart), is drawn with the standard's as before, and a warning says so.
    #[test]
    fn a_regular_pattern_not_the_standards_is_drawn_with_it() {
        let (mut map, _, table) = isom_15000();
        for (code, spacing, distance) in [("308", 1.2, 1.0), ("404", 1.0, 1.2)] {
            let s = index_of(&map, code);
            if let Symbol::Area(a) = &mut map.symbols[s] {
                a.patterns[0].line_spacing *= spacing;
                a.patterns[0].point_distance *= distance;
            }
            map.objects.push(square(&map, s, 30.0, 0.0, Point::ZERO));
        }
        let adapted = adapt_with(&map, &table, true);
        assert!(adapted.coords.is_empty() && adapted.extras.is_empty());
        assert!(adapted.pattern_fits.is_empty());
        for code in ["308", "404"] {
            assert!(
                adapted
                    .warnings
                    .iter()
                    .any(|w| w.contains(code) && w.contains("which is not the map's")),
                "{code}: {:?}",
                adapted.warnings
            );
        }
    }

    /// Lines the standard's but offset across them are laid out moved: the
    /// standard's lines where the map's are, however the area turns them.
    #[test]
    fn lines_offset_from_the_standards_are_laid_out_moved() {
        let (mut map, _, table) = isom_15000();
        let s = index_of(&map, "308");
        let offset = 0.13;
        if let Symbol::Area(a) = &mut map.symbols[s] {
            a.patterns[0].line_offset += offset;
        }
        map.objects.push(square(&map, s, 30.0, 0.0, Point::ZERO));
        let adapted = adapt_with(&map, &table, true);
        let fit = &adapted.pattern_fits[&s];
        assert_eq!(fit.turn, 0.0);
        let Symbol::Area(a) = &map.symbols[s] else {
            panic!()
        };
        let p = &a.patterns[0];
        for rotation in [0.0, 0.5, 2.0, -1.0] {
            let origin = Point::new(0.4, -1.1);
            let (r, at) = fit.apply(rotation, origin);
            // The map's lines: n·(x - origin) = its offset; the standard's from
            // `at`, at its offset (the map's less `offset`).
            let angle = (p.angle + rotation).rem_euclid(PI);
            let n = Point::new(angle.sin(), angle.cos());
            let theirs = (p.line_offset - offset) + n.dot(at);
            let mine = p.line_offset + n.dot(origin);
            assert!(
                wrapped(theirs - mine, p.line_spacing).abs() < 1e-9,
                "{rotation}"
            );
            assert_eq!(r, rotation);
        }
    }

    /// Without own patterns, nothing of this is done.
    #[test]
    fn only_where_areas_keep_their_maps_pattern() {
        let (mut map, _, table) = isom_15000();
        let s = index_of(&map, "209");
        if let Symbol::Area(a) = &mut map.symbols[s] {
            a.patterns[0].line_spacing *= 1.11;
        }
        map.objects.push(square(&map, s, 12.0, 0.0, Point::ZERO));
        let adapted = adapt_with(&map, &table, false);
        assert!(adapted.coords.is_empty() && adapted.extras.is_empty());
    }
}
