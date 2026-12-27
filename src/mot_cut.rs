//! Keeps visible what a map draws over one of its areas when the standard it is
//! stored in draws it under that area.
//!
//! Mapper draws by colour: a colour higher in the table covers every lower one.
//! A standard's colour order is not every map's. A club's map may draw a planter
//! or a hedge on top of a paved area, with the greens above the paved browns,
//! where ISSprOM puts the paved browns above the greens: stored as is, the
//! planter is drawn and then covered. A map drawn to the standard would cut the
//! paved area round it, so that is what is done here: an area is cut by the
//! footprint of every object that the map draws above it and the standard draws
//! below it. An area's footprint is the area; a line's, the line at its width.
//! That is so too of a line the map draws wholly above the area and the standard
//! only in part, its outline under it: a club's paths on its paved area, which
//! is ISSprOM's 501.5, drawn over the outline of 501.6 (its infill above). Such a line cuts as wide as the standard draws it, so that its outline
//! shows whole.
//! Points cut nothing, and nor do objects of fills that are only patterns. What
//! an area shows is its fill and its patterns: open land with scattered trees,
//! of the same yellow as the open land over it, is cut for its trees' green,
//! which the standard draws above that yellow.
//!
//! Between areas, the map's order alone decides: an area is cut by every area
//! the map draws above it, with a plain fill of an opaque colour, wherever the
//! standard draws the two. No area then lies over another, and the map stays as
//! it looked whatever order its symbols are drawn in later, the standard's or
//! another symbol chosen for one of them. An area cuts by its fill alone: a
//! club's canopy, its fill under the club's dehor and its outline above it,
//! leaves the dehor whole and is cut by it (cut by the whole canopy for its
//! outline, the dehor would leave a hole of both where they overlap). A club's
//! dehor (714), under its buildings, is cut by them, though the standard draws
//! it above them; a club's paved area, under its buildings as the standard has
//! it, is cut by them too. Where the standard draws the area cut above the
//! outline of the area cutting it (a dehor's purple over a building's black),
//! it is cut as far past that area's edge as the outline is drawn, and its own
//! beside it: the two outlines show whole, side by side, as a map drawn to the
//! standard has them. A course symbol's area (a dehor, ISSprOM's 714) is cut
//! so by the lines the map draws over it as well, though it draws its own
//! outline: it hides no wall, fence or bank, its outline beside them. Not by
//! a contour, which the standard runs on through every symbol. Only the cuts
//! that the standard's order makes show are said in the warnings: the others
//! change nothing that is seen.
//!
//! An area that draws its own outline (a building, a paved area with its
//! border) is left whole by a line: a hedge along a building's wall would notch
//! it and outline the notch, where the map drew the hedge over its edge. A
//! course symbol's area is not (see above).
//!
//! The other way round, a map may draw an area over a line to hide a piece of
//! it, which the standard draws under the line: a club's maps cover the junctions
//! of their roads with a paved area in the roads' own infill colour, so that the
//! roads' outlines stop where they meet. Stored as is, the outlines come back
//! across the junction. So a line which the map draws wholly under an area and
//! the standard (at least partly) above it, in a colour other than the area's,
//! is cut where the area lies over it. A path whose infill is the paved area's
//! brown and whose outline the standard draws under the paved area is left whole:
//! the area hides its outline as the map's does.
//! Only a line with nothing laid out along its middle: a dashed one, or one with
//! dots or tags, would have them spaced anew on each piece (a road's dashed
//! borders start anew at the cut, which is still the road). It is cut where its middle
//! goes under the area. What the map drew of the pieces taken away does not all
//! lie under the area: a road running along the area's edge, or along a hole of
//! it, has half its width out of it, and where it meets the edge aslant one side
//! of its cut end sticks out. So the footprint of the pieces taken away, as wide
//! as the map draws the line (its borders too), is added to the area (which is
//! in a colour hiding the line's, so the line goes on as the area): taken away
//! alone, it would leave a strip or a notch that nothing covers. Less what the
//! area was cut by itself, which the map draws above both.
//!
//! An area with its own outline (a building, a canopy) is not grown so: it
//! would outline what it grew by. A club's path drawn along a building, or
//! ending in it, under it in the map, has its middle out of the building and
//! its infill over it (ISSprOM's 501.6 and 505, in the road infill's
//! brown, above the building's grey): stored as is, a strip of brown shows
//! along the wall, or a notch where it ends aslant, past the building's
//! outline (Ori to-do #60). So where a line the standard edges, painting its
//! middle in the colour of one of the standard's plain areas which has an
//! edge of its own (ISSprOM's paved area and its step or edge of paved area,
//! 501.1), would show past the outline of an area with its own outline that
//! the map draws over it, it is taken away where its middle is within that
//! reach of the area: as far as the line's infill is drawn less as far into
//! the area as its outline is. What it drew is stored in its place
//! ([`Beside`]): its infill out of the area as that plain area, and its sides
//! out of the area and its outline as that edge, where the line's outline was.
//! Not where the map hides that outline under an area over it, or under the
//! middle of another line (where two paths meet): there the map shows none.

use std::collections::{BTreeMap, BTreeSet};

use geo::algorithm::bool_ops::{unary_union, FillRule};
use geo::algorithm::buffer::{BufferStyle, LineCap, LineJoin};
use geo::{
    Area, BooleanOps, BoundingRect, Buffer, Coord as GeoCoord, LineString, MultiLineString,
    MultiPolygon, Polygon,
};
use rstar::primitives::{GeomWithData, Rectangle};
use rstar::{RTree, AABB};

use crate::curve_fit;
use crate::geometry::flatten;
use crate::map::{cap_style, coord_flag, symbol_leaves, Coord, CoordList, Map, ObjectKind, Symbol};
use crate::mot_symbols::{SymbolKind, SymbolTable};

/// The priority of the topmost colour an area of `symbol`, one of `map`'s, is
/// filled with (lower is drawn on top); `None` for a symbol with no plain fill.
pub(crate) fn fill_priority(symbol: &Symbol, map: &Map) -> Option<i32> {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Area(a) if a.color >= 0 => Some(a.color),
            _ => None,
        })
        .min()
}

/// The priority of the topmost colour an area of `symbol`, one of `map`'s, shows:
/// its plain fill or a colour of its patterns (the dots of open land with
/// scattered trees, which may be above the fill of the area over it where the
/// fills are not). `None` for a symbol with no plain fill.
pub(crate) fn top_priority(symbol: &Symbol, map: &Map) -> Option<i32> {
    fill_priority(symbol, map)?;
    shown_priority(symbol, map)
}

/// As [`top_priority`], for an area with a plain fill or with patterns only (a
/// marsh's lines): the topmost colour it shows. `None` where it shows none.
pub(crate) fn shown_priority(symbol: &Symbol, map: &Map) -> Option<i32> {
    fn point(p: &crate::map::PointSymbol, out: &mut Vec<i32>) {
        if p.inner_radius > 0.0 && p.inner_color >= 0 {
            out.push(p.inner_color);
        }
        if p.outer_width > 0.0 && p.outer_color >= 0 {
            out.push(p.outer_color);
        }
        for element in &p.elements {
            leaf(&element.symbol, out);
        }
    }
    fn leaf(symbol: &Symbol, out: &mut Vec<i32>) {
        match symbol {
            Symbol::Area(a) => {
                out.extend((a.color >= 0).then_some(a.color));
                for pattern in &a.patterns {
                    if pattern.line_color >= 0 && pattern.line_width > 0.0 {
                        out.push(pattern.line_color);
                    }
                    if let Some(p) = &pattern.point {
                        point(p, out);
                    }
                }
            }
            Symbol::Line(l) if l.color >= 0 && l.line_width > 0.0 => out.push(l.color),
            Symbol::Point(p) => point(p, out),
            _ => {}
        }
    }
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    let mut colors = Vec::new();
    // The areas' parts only: an outline (a building's) is the line's, which
    // goes round what lies on the area rather than under it.
    for symbol in leaves.into_iter().filter(|s| matches!(s, Symbol::Area(_))) {
        leaf(symbol, &mut colors);
    }
    colors.into_iter().min()
}

/// The priority of the bottommost colour `symbol`, one of `map`'s, shows at all:
/// its areas' fills and patterns, its lines with their borders and the symbols
/// along them, its points. What a colour above it would hide some of (the green
/// stripes of undergrowth under the white of the forest). `None` where it shows
/// none.
pub(crate) fn bottom_priority(symbol: &Symbol, map: &Map) -> Option<i32> {
    fn point(p: &crate::map::PointSymbol, out: &mut Vec<i32>) {
        if p.inner_radius > 0.0 && p.inner_color >= 0 {
            out.push(p.inner_color);
        }
        if p.outer_width > 0.0 && p.outer_color >= 0 {
            out.push(p.outer_color);
        }
        for element in &p.elements {
            leaf(&element.symbol, out);
        }
    }
    fn leaf(symbol: &Symbol, out: &mut Vec<i32>) {
        match symbol {
            Symbol::Area(a) => {
                out.extend((a.color >= 0).then_some(a.color));
                for pattern in &a.patterns {
                    if pattern.line_color >= 0 && pattern.line_width > 0.0 {
                        out.push(pattern.line_color);
                    }
                    if let Some(p) = &pattern.point {
                        point(p, out);
                    }
                }
            }
            Symbol::Line(l) => {
                if l.color >= 0 && l.line_width > 0.0 {
                    out.push(l.color);
                }
                for border in [&l.border, &l.right_border] {
                    if border.is_visible() {
                        out.push(border.color);
                    }
                }
                for p in [
                    &l.start_symbol,
                    &l.mid_symbol,
                    &l.end_symbol,
                    &l.dash_symbol,
                ]
                .into_iter()
                .flatten()
                {
                    point(p, out);
                }
            }
            Symbol::Point(p) => point(p, out),
            _ => {}
        }
    }
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    let mut colors = Vec::new();
    for symbol in leaves {
        leaf(symbol, &mut colors);
    }
    colors.into_iter().max()
}

/// The priority of the topmost colour `symbol`, one of `map`'s, paints solid: an
/// area's plain fill or a line. `None` where it paints only patterns or points.
pub(crate) fn paint_priority(symbol: &Symbol, map: &Map) -> Option<i32> {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Area(a) if a.color >= 0 => Some(a.color),
            Symbol::Line(l) if l.color >= 0 && l.line_width > 0.0 => Some(l.color),
            _ => None,
        })
        .min()
}

/// The colours `symbol`, one of `map`'s, paints solid, by priority: its areas'
/// plain fills, its lines and their borders. The largest is the bottommost: a
/// path's outline, which a standard may draw under a paved area while its
/// infill is above it.
pub(crate) fn solid_colors(symbol: &Symbol, map: &Map) -> Vec<i32> {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    let mut colors = Vec::new();
    for leaf in leaves {
        match leaf {
            Symbol::Area(a) if a.color >= 0 => colors.push(a.color),
            Symbol::Line(l) => {
                if l.color >= 0 && l.line_width > 0.0 {
                    colors.push(l.color);
                }
                for border in [&l.border, &l.right_border] {
                    if border.is_visible() {
                        colors.push(border.color);
                    }
                }
            }
            _ => {}
        }
    }
    colors
}

/// Half the width `symbol`, one of `map`'s, draws a line: its widest line with
/// the borders out to their outer edges.
pub(crate) fn footprint_half(symbol: &Symbol, map: &Map) -> f64 {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Line(l) => Some(
                [&l.border, &l.right_border]
                    .into_iter()
                    .filter(|b| b.is_visible())
                    .map(|b| l.line_width / 2.0 + b.shift + b.width / 2.0)
                    .fold(l.line_width / 2.0, f64::max),
            ),
            _ => None,
        })
        .fold(0.0, f64::max)
}

/// Whether `symbol`, one of `map`'s, draws any line.
pub(crate) fn draws_a_line(symbol: &Symbol, map: &Map) -> bool {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .any(|leaf| matches!(leaf, Symbol::Line(l) if l.color >= 0 && l.line_width > 0.0))
}

/// What [`cut_hidden`] found.
#[derive(Default)]
pub struct Cuts {
    /// The new coordinates of the areas cut, by index in [`Map::objects`]: empty
    /// for one covered whole.
    pub coords: BTreeMap<usize, CoordList>,
    /// One line per symbol whose areas were cut where it shows.
    pub warnings: Vec<String>,
    /// What each area cut was cut by, by index in [`Map::objects`]: the
    /// footprints of what lay over it. Only of the areas whose symbol draws a
    /// line (its outline, which may be stored apart: [`crate::mot_adapt`]).
    pub clips: BTreeMap<usize, MultiPolygon>,
    /// The stretches of lines taken away beside an area with its own outline,
    /// and what is stored in their place ([`Beside`]).
    pub beside: Vec<Beside>,
}

/// A stretch of a line which the map hides under an area with its own outline
/// (a path along a building, or ending in it), taken away where its infill
/// would show over the area past the area's outline, and what is stored in its
/// place: its infill out of the area, as the standard's plain area of that
/// colour, and its sides out of the area and its outline, as the line edging
/// that plain area, where the map showed the line's outline.
pub struct Beside {
    /// The line, by index in [`Map::objects`].
    pub object: usize,
    /// The plain area, an id of the table.
    pub area: u16,
    /// The line edging it, an id of the table.
    pub edge: u16,
    /// The infill out of the area, mm of paper.
    pub shape: MultiPolygon,
    /// The sides, mm of paper.
    pub sides: MultiLineString,
}

/// Where a symbol stands in both colour orders.
struct Order {
    /// In the map.
    own: i32,
    /// In the standard.
    standard: i32,
}

/// The areas of `map` to cut so that, stored in `table`'s standard, they do not
/// cover what the map draws above them. See the module's documentation.
pub fn cut_hidden(map: &Map, table: &SymbolTable) -> Cuts {
    // What each symbol fills (as an area to cut, and whether it is outlined) and
    // paints (as what cuts).
    let mut fills: Vec<Option<(Order, bool)>> = Vec::with_capacity(map.symbols.len());
    // What each area shows at the top, patterns too: what must not come out
    // above what the map draws over it.
    let mut tops: Vec<Option<Order>> = Vec::with_capacity(map.symbols.len());
    let mut paints: Vec<Option<(Order, SymbolKind)>> = Vec::with_capacity(map.symbols.len());
    // The bottommost colour each symbol paints solid, its borders too.
    let mut bottoms: Vec<Option<Order>> = Vec::with_capacity(map.symbols.len());
    // Half the width each symbol's lines are drawn in the standard: 0 for none.
    let mut drawn: Vec<f64> = Vec::with_capacity(map.symbols.len());
    // Each area symbol to cut by the areas the map draws above it: the topmost
    // colour it shows in the map, patterns too.
    let mut shown: Vec<Option<i32>> = Vec::with_capacity(map.symbols.len());
    // Each area symbol that covers what the map draws under it: its plain fill's
    // priority in the map, of an opaque colour.
    let mut covers: Vec<Option<i32>> = Vec::with_capacity(map.symbols.len());
    // Each symbol that is an area in the map and in the standard: what cuts
    // as one only by its fill (see the module's documentation).
    let mut areas: Vec<bool> = Vec::with_capacity(map.symbols.len());
    // Each such area whose standard symbol draws its own outline (a
    // building): what an area cut by it may have to keep off that outline.
    let mut outlines: Vec<bool> = Vec::with_capacity(map.symbols.len());
    // Each symbol stored as a course symbol of the standard's (7xx), drawn over
    // the map: an area of it is cut by the lines the map draws over it, its
    // own outline or not, so that it hides no wall, fence or bank.
    let mut course: Vec<bool> = Vec::with_capacity(map.symbols.len());
    // Each symbol stored as a contour (101, 102, 103), which the standard has
    // run on through every other symbol: it cuts no course area.
    let mut contour: Vec<bool> = Vec::with_capacity(map.symbols.len());
    for symbol in &map.symbols {
        let id = symbol
            .is_visible()
            .then(|| table.closest(symbol, map))
            .flatten()
            .map(|(id, _)| id);
        let Some((id, entry)) = id.and_then(|id| Some((id, table.get(id)?))) else {
            fills.push(None);
            tops.push(None);
            paints.push(None);
            bottoms.push(None);
            drawn.push(0.0);
            shown.push(None);
            covers.push(None);
            areas.push(false);
            outlines.push(false);
            course.push(false);
            contour.push(false);
            continue;
        };
        // A path drawn at its own width is drawn as wide as the map's.
        drawn.push(table.drawn_footprint(id, symbol, map));
        fills.push(match (entry.kind, fill_priority(symbol, map), entry.fill) {
            (SymbolKind::Area, Some(own), Some(standard)) => {
                Some((Order { own, standard }, entry.outlined))
            }
            _ => None,
        });
        tops.push(match (entry.kind, top_priority(symbol, map), entry.top) {
            (SymbolKind::Area, Some(own), Some(standard)) => Some(Order { own, standard }),
            _ => None,
        });
        let area =
            entry.kind == SymbolKind::Area && SymbolKind::of(symbol, map) == SymbolKind::Area;
        areas.push(area);
        outlines.push(area && entry.outlined);
        course.push(entry.code.starts_with('7'));
        contour.push(["101", "102", "103"].contains(&entry.code.as_str()));
        shown.push(shown_priority(symbol, map).filter(|_| area));
        covers.push(fill_priority(symbol, map).filter(|&fill| {
            area && entry.paint.is_some() && map.color(fill).is_some_and(|c| c.opacity >= 1.0)
        }));
        paints.push(
            match (entry.kind, paint_priority(symbol, map), entry.paint) {
                (SymbolKind::Area | SymbolKind::Line, Some(own), Some(standard)) => {
                    Some((Order { own, standard }, entry.kind))
                }
                _ => None,
            },
        );
        let own = solid_colors(symbol, map).into_iter().max();
        let standard = entry.solid.iter().map(|(p, _)| *p).max();
        bottoms.push(match (entry.kind, own, standard) {
            (SymbolKind::Area | SymbolKind::Line, Some(own), Some(standard)) => {
                Some(Order { own, standard })
            }
            _ => None,
        });
    }
    // For each symbol filling areas, the symbols the map draws above it which the
    // standard draws below it: wholly, or, drawn wholly above it in the map, in
    // part. A club's paved area under everything, its paths' outlines above it,
    // is ISSprOM's 501.5, which covers the outline of a path (its infill
    // above): the paved area is cut where the path lies, as a map drawn to the
    // standard would be, or the outline would go wherever the paved area is.
    let mut under: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    // Of those, the ones the standard's order would show: what the warnings say.
    let mut showing: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    // The symbols cutting an area as drawn wholly under it in the standard; the
    // others cut only so that their outline shows.
    let mut wholly_cutters = BTreeSet::new();
    for (a, &shown_a) in shown.iter().enumerate() {
        if shown_a.is_none() && fills[a].is_none() {
            continue;
        }
        for (b, paint) in paints.iter().enumerate() {
            let Some((paint, kind)) = paint else { continue };
            if a == b {
                continue;
            }
            // Under an area in the map: cut, whatever the standard's order.
            let covered = shown_a
                .zip(covers[b])
                .is_some_and(|(shown, fill)| shown > fill);
            let (mut wholly, mut in_part) = (false, false);
            if let (Some((_, outlined)), Some(top)) = (&fills[a], &tops[a]) {
                // An area cuts by its fill alone, as `covered` says: its
                // outline above, its fill below (a club's canopy under its
                // dehor), it would cut wholly the area it is itself cut by,
                // and leave nothing of either. A line cuts an area with its
                // own outline only if that is a course symbol's (a dehor
                // under a wall), and then not if it is a contour.
                let by_line = *kind == SymbolKind::Line && (!*outlined || course[a] && !contour[b]);
                if (by_line || *kind != SymbolKind::Line) && !areas[b] {
                    wholly = top.standard < paint.standard && top.own > paint.own;
                    in_part = bottoms[b].as_ref().is_some_and(|bottom| {
                        top.standard < bottom.standard && top.own > bottom.own
                    });
                }
            }
            if covered || wholly || in_part {
                under.entry(a).or_default().insert(b);
            }
            // An area over it shows where the standard draws it below `a`.
            let shows = areas[b]
                && covered
                && tops[a]
                    .as_ref()
                    .is_some_and(|top| top.standard < paint.standard);
            if wholly || in_part || shows {
                showing.entry(a).or_default().insert(b);
            }
            if wholly {
                wholly_cutters.insert(b);
            }
        }
    }
    let mut cuts = Cuts::default();
    // The lines first: what an area grows by where a line it hides is taken
    // away is part of it from then on, and cuts what the area cuts.
    let added = cut_lines_under_areas(map, table, &fills, &covers, &bottoms, &mut cuts);
    // What each area was cut by, by index in `map.objects`.
    let mut clips: BTreeMap<usize, MultiPolygon> = BTreeMap::new();
    if under.is_empty() {
        grow(map, added, &clips, &mut cuts);
        return cuts;
    }
    let cutting: BTreeSet<usize> = under.values().flatten().copied().collect();

    // The footprint of every object that may cut, with its box. An area's is
    // its shape, worked out again where it cuts: kept for every area of a large
    // map, the shapes would take gigabytes.
    let mut footprints: Vec<(usize, geo::Rect, Footprint)> = Vec::new();
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        if !cutting.contains(&s) || object.coords.is_empty() {
            continue;
        }
        let Some((_, kind)) = &paints[s] else {
            continue;
        };
        // An area grown: its own curves are those of its edge still.
        let curved = (*kind == SymbolKind::Area).then_some(index);
        let shape = match kind {
            SymbolKind::Area if !added.contains_key(&index) => {
                if let Some(rect) = coords_box(&object.coords) {
                    footprints.push((s, rect, Footprint::Area(index)));
                }
                continue;
            }
            SymbolKind::Area => added
                .get(&index)
                .into_iter()
                .flatten()
                .fold(area_shape(&object.coords), |shape, piece| {
                    shape.union(piece)
                }),
            _ => {
                // As wide as the line is drawn in the map, or in the standard
                // where that is narrower: cut wider than the standard's line,
                // the area would leave white along it (a club's 0.40 mm hedge
                // is ISSprOM's 0.25 mm 410.1). A line cutting only so that
                // its outline shows, as wide as the standard draws it: the
                // line covers what it cuts, and cut narrower, its outline would
                // be half under the area (a club's 0.9 mm path is ISSprOM's
                // 501.6, drawn 0.9 mm wide, its borders 1.1 mm).
                let mut half = footprint_half(&map.symbols[s], map);
                if drawn[s] > 0.0 {
                    half = if wholly_cutters.contains(&s) {
                        half.min(drawn[s])
                    } else {
                        drawn[s]
                    };
                }
                if half <= 0.0 {
                    continue;
                }
                // The line's own ends: past them it covers nothing.
                let style = match line_cap(&map.symbols[s], map) {
                    cap_style::ROUND => BufferStyle::new(half),
                    cap_style::SQUARE => BufferStyle::new(half).line_cap(LineCap::Square),
                    _ => BufferStyle::new(half).line_cap(LineCap::Butt),
                };
                // What is left of it where it was taken away under an area: there
                // it goes on as the area, which cuts what it cuts.
                let coords = cuts.coords.get(&index).unwrap_or(&object.coords);
                let lines: Vec<MultiPolygon> = flatten(coords)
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
                unary_union(lines.iter())
            }
        };
        if let Some(rect) = shape.bounding_rect() {
            footprints.push((s, rect, Footprint::Shape(shape, curved)));
        }
    }
    // The areas whose clip is kept: those whose symbol draws a line, and those
    // grown by the pieces of a line, which are grown less what they were cut by.
    let outlining: Vec<bool> = map.symbols.iter().map(|s| draws_a_line(s, map)).collect();

    // Found by their boxes: a map's areas may be tens of thousands, nearly every
    // one of them a cutter of another.
    let index = RTree::bulk_load(
        footprints
            .iter()
            .enumerate()
            .map(|(i, (_, r, _))| {
                GeomWithData::new(
                    Rectangle::from_corners([r.min().x, r.min().y], [r.max().x, r.max().y]),
                    i,
                )
            })
            .collect(),
    );

    // How far past its edge an area of symbol `b` cuts one of `a`: as far as
    // `b` draws its outline, where the map draws that outline over `a` and the
    // standard under it (a building's black, a dehor's purple), and as far
    // again as `a` draws its own, so that both outlines show whole, side by
    // side. Cut at its edge alone, the area would lie over half the outline.
    let flush = |a: usize, b: usize| -> f64 {
        let (Some(top), Some((paint, _))) = (&tops[a], &paints[b]) else {
            return 0.0;
        };
        if !outlines[b] || top.standard >= paint.standard || top.own <= paint.own {
            return 0.0;
        }
        drawn[b]
            + match fills[a] {
                Some((_, true)) => drawn[a],
                _ => 0.0,
            }
    };
    // As far again as an area of `a` draws its own outline, where it is cut by
    // a line of `b` the standard draws under it: its outline beside the line,
    // not over it (a dehor's purple beside a wall's black).
    let flush_line = |a: usize, b: usize| -> f64 {
        let (Some(top), Some((paint, SymbolKind::Line)), Some((_, true))) =
            (&tops[a], &paints[b], &fills[a])
        else {
            return 0.0;
        };
        if top.standard < paint.standard {
            drawn[a]
        } else {
            0.0
        }
    };
    // The farthest an area may be cut past the edge of another.
    let reach = 2.0 * drawn.iter().copied().fold(0.0, f64::max);

    // Each area cut by what lies over it.
    let mut cut_by: BTreeMap<usize, (usize, BTreeSet<usize>)> = BTreeMap::new();
    for (object_index, object) in map.objects.iter().enumerate() {
        let (Some(a), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let Some(over) = under.get(&a) else { continue };
        if object.coords.is_empty() {
            continue;
        }
        let shape = area_shape(&object.coords);
        let Some(rect) = shape.bounding_rect() else {
            continue;
        };
        // What may cut it past its own edge too.
        let rect = geo::Rect::new(
            GeoCoord {
                x: rect.min().x - reach,
                y: rect.min().y - reach,
            },
            GeoCoord {
                x: rect.max().x + reach,
                y: rect.max().y + reach,
            },
        );
        let envelope =
            AABB::from_corners([rect.min().x, rect.min().y], [rect.max().x, rect.max().y]);
        let mut found: Vec<usize> = index
            .locate_in_envelope_intersecting(&envelope)
            .map(|hit| hit.data)
            .collect();
        // In the order of the map's objects, whatever the tree's.
        found.sort_unstable();
        let hits: Vec<&(usize, geo::Rect, Footprint)> = found
            .into_iter()
            .map(|i| &footprints[i])
            .filter(|(s, r, _)| over.contains(s) && overlap(r, &rect))
            .collect();
        if hits.is_empty() {
            continue;
        }
        let shapes: Vec<std::borrow::Cow<MultiPolygon>> = hits
            .iter()
            .map(|(b, _, f)| {
                let shape = match f {
                    Footprint::Area(i) => {
                        std::borrow::Cow::Owned(area_shape(&map.objects[*i].coords))
                    }
                    Footprint::Shape(shape, _) => std::borrow::Cow::Borrowed(shape),
                };
                let by = match f {
                    Footprint::Shape(_, None) => flush_line(a, *b),
                    _ => flush(a, *b),
                };
                if by > 0.0 {
                    // Mitred, as the outline is drawn; a corner sharper than
                    // this (radians) cut off.
                    const SHARPEST: f64 = 1.0;
                    std::borrow::Cow::Owned(shape.buffer_with_style(
                        BufferStyle::new(by).line_join(LineJoin::Miter(SHARPEST)),
                    ))
                } else {
                    shape
                }
            })
            .collect();
        let clip = unary_union(shapes.iter().map(|shape| shape.as_ref()));
        // What lies over it, not what its area changes by: an area only
        // touching another along an edge would change by rounding (a building
        // along a canal by a ten-millionth of a mm²), and be stored again with
        // its curves flattened for nothing.
        let before = shape.unsigned_area();
        if shape.intersection(&clip).unsigned_area() <= covered_at_least(before) {
            continue;
        }
        let rest = shape.difference(&clip);
        // Its curves, and those of the areas over it, where its new edge runs
        // along theirs: a lake drawn over a private area leaves a hole of the
        // lake's curves, not of the hundreds of points they were flattened into.
        let mut sources = vec![&object.coords];
        sources.extend(hits.iter().filter_map(|(_, _, f)| match f {
            Footprint::Area(i) | Footprint::Shape(_, Some(i)) => Some(&map.objects[*i].coords),
            Footprint::Shape(_, None) => None,
        }));
        cuts.coords.insert(
            object_index,
            curved_area_coords(&rest, &Curves::of(&sources)),
        );
        if outlining[a] || added.contains_key(&object_index) {
            clips.insert(object_index, clip);
        }
        // Said where the standard's order would show it: where what it would
        // draw over the area cuts some of it.
        let shows: Vec<usize> = (0..hits.len())
            .filter(|&i| showing.get(&a).is_some_and(|by| by.contains(&hits[i].0)))
            .collect();
        if shows.is_empty() {
            continue;
        }
        let seen = unary_union(shows.iter().map(|&i| shapes[i].as_ref()));
        if shape.intersection(&seen).unsigned_area() <= covered_at_least(before) {
            continue;
        }
        let entry = cut_by.entry(a).or_default();
        entry.0 += 1;
        entry.1.extend(shows.iter().map(|&i| hits[i].0));
    }
    for (a, (count, by)) in cut_by {
        let by: Vec<String> = by
            .iter()
            .map(|&b| format!("{} \"{}\"", map.symbols[b].code(), map.symbols[b].name()))
            .collect();
        cuts.warnings.push(format!(
            "areas of symbol {} \"{}\" cut where {} lie on them (drawn above them in the map, below \
             them in {}): {count} objects",
            map.symbols[a].code(),
            map.symbols[a].name(),
            by.join(", "),
            table.standard,
        ));
    }
    grow(map, added, &clips, &mut cuts);
    cuts.clips = clips;
    cuts
}

/// How much of an area of `area` mm² must lie under another for it to be cut: a
/// millionth of it, and a square micrometre of paper.
fn covered_at_least(area: f64) -> f64 {
    area * 1e-6 + 1e-6
}

/// What an object that may cut an area covers.
enum Footprint {
    /// An area, by index in [`Map::objects`]: its shape.
    Area(usize),
    /// A shape worked out for it: a line's at its width, an area grown (by index
    /// in [`Map::objects`], whose curves its edge keeps where it is the area's).
    Shape(MultiPolygon, Option<usize>),
}

/// The box of a path's nodes, control points too: round its curves.
fn coords_box(coords: &CoordList) -> Option<geo::Rect> {
    let first = coords.first()?;
    let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x, first.y);
    for c in coords.iter() {
        (x0, x1) = (x0.min(c.x), x1.max(c.x));
        (y0, y1) = (y0.min(c.y), y1.max(c.y));
    }
    Some(geo::Rect::new(
        GeoCoord { x: x0, y: y0 },
        GeoCoord { x: x1, y: y1 },
    ))
}

/// Adds to each area the pieces of lines taken away under it (by index in
/// `map.objects`), on what it is after its own cuts and less what it was cut by
/// (`clips`).
fn grow(
    map: &Map,
    added: BTreeMap<usize, Vec<MultiPolygon>>,
    clips: &BTreeMap<usize, MultiPolygon>,
    cuts: &mut Cuts,
) {
    for (area, pieces) in added {
        let base = match cuts.coords.get(&area) {
            Some(coords) => area_shape(coords),
            None => area_shape(&map.objects[area].coords),
        };
        // One by one: `unary_union` fills by the winding of the first ring it is
        // given, and a buffer's rings may wind the other way from an area's.
        let mut shape = pieces
            .iter()
            .fold(base.clone(), |shape, piece| shape.union(piece));
        if let Some(clip) = clips.get(&area) {
            shape = shape.difference(clip);
        }
        // A footprint wholly under the area adds nothing but rounding, and the
        // area keeps its own coordinates (and curves).
        if shape.unsigned_area() > base.unsigned_area() * (1.0 + 1e-6) + 1e-4 {
            let coords = cuts.coords.get(&area).unwrap_or(&map.objects[area].coords);
            let curved = curved_area_coords(&shape, &Curves::of(&[coords]));
            cuts.coords.insert(area, curved);
        }
    }
}

/// Half the width of the widest line `symbol`, one of `map`'s, draws in a
/// colour above `priority` (lower is drawn on top): how far from its middle a
/// line of it hides what the map draws in that colour. 0 for none.
fn drawn_above(symbol: &Symbol, map: &Map, priority: i32) -> f64 {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Line(l) if l.color >= 0 && l.color < priority && l.line_width > 0.0 => {
                Some(l.line_width / 2.0)
            }
            _ => None,
        })
        .fold(0.0, f64::max)
}

/// The shortest side of a line stored beside an area that is edged, in mm: a
/// shorter one is where a side only grazes the area's outline.
const SHORTEST_EDGE: f64 = 0.05;

/// `line` moved `by` mm to the right of its direction (to its left where
/// negative), as [`crate::mot_adapt::moved_aside`] moves it.
fn aside(line: &LineString, by: f64) -> LineString {
    let coords =
        crate::mot_adapt::moved_aside(&line_coords(&MultiLineString::new(vec![line.clone()])), by);
    LineString::from(
        coords
            .iter()
            .map(|c| GeoCoord { x: c.x, y: c.y })
            .collect::<Vec<_>>(),
    )
}

/// Cuts the lines which the map hides under an area and the standard would draw
/// over it, where the area lies over them (see the module's documentation).
/// `fills` is what [`cut_hidden`] found each symbol to fill, `covers` each area
/// symbol that covers what the map draws under it and `bottoms` the bottommost
/// colour each symbol paints. Returns what each area (by index in
/// `map.objects`) grows by: the footprints of the pieces taken away under it.
fn cut_lines_under_areas(
    map: &Map,
    table: &SymbolTable,
    fills: &[Option<(Order, bool)>],
    covers: &[Option<i32>],
    bottoms: &[Option<Order>],
    cuts: &mut Cuts,
) -> BTreeMap<usize, Vec<MultiPolygon>> {
    // For each line symbol, the area symbols that hide it in the map and not in
    // the standard.
    let mut hidden_by: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let entry_of = |symbol: &Symbol| {
        symbol
            .is_visible()
            .then(|| table.closest(symbol, map))
            .flatten()
            .and_then(|(id, _)| table.get(id))
    };
    // The colour each area is filled with in the standard, where it is one.
    let fill_rgbs: Vec<Option<(f32, f32, f32)>> = fills
        .iter()
        .zip(&map.symbols)
        .map(|(fill, symbol)| fill.as_ref().and_then(|_| entry_of(symbol)?.fill_rgb))
        .collect();
    let same = |a: (f32, f32, f32), b: (f32, f32, f32)| {
        (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3 && (a.2 - b.2).abs() < 1e-3
    };
    for (l, symbol) in map.symbols.iter().enumerate() {
        let Some(entry) = entry_of(symbol) else {
            continue;
        };
        if entry.kind != SymbolKind::Line || entry.spaced {
            continue;
        }
        let Some(own) = paint_priority(symbol, map) else {
            continue;
        };
        for (a, fill) in fills.iter().enumerate() {
            let Some((fill, _)) = fill else { continue };
            // Wholly at or under the area in the map (the same colour is the
            // area's own), partly over it in the standard: in a colour that
            // shows. A path's infill in the paved area's own brown, its outline
            // under the paved area (ISSprOM's 501.6 on 501.5), looks in the
            // standard as the map draws it: cut, the outline of the pieces left
            // would no longer go along the area's edge where the map drew it.
            let shows = entry.solid.iter().any(|&(priority, rgb)| {
                priority < fill.standard && fill_rgbs[a].is_none_or(|area| !same(rgb, area))
            });
            if a != l && own >= fill.own && shows {
                hidden_by.entry(l).or_default().insert(a);
            }
        }
    }
    if hidden_by.is_empty() {
        return BTreeMap::new();
    }
    let hiding: BTreeSet<usize> = hidden_by.values().flatten().copied().collect();
    // Each area that hides a line: its symbol, its index and its shape.
    let mut areas: Vec<(usize, usize, geo::Rect, MultiPolygon)> = Vec::new();
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(a), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        if !hiding.contains(&a) || object.coords.is_empty() {
            continue;
        }
        let shape = area_shape(&object.coords);
        if let Some(rect) = shape.bounding_rect() {
            areas.push((a, index, rect, shape));
        }
    }
    // What is added to an area: the pieces of lines taken away under it.
    let mut added: BTreeMap<usize, Vec<MultiPolygon>> = BTreeMap::new();
    // For each line symbol, what a line of it is stored as beside an area with
    // its own outline: the standard's plain area of its infill and the line
    // edging that area, with half the width of the infill and of the edge.
    let beside_of: Vec<Option<(u16, u16, f64, f64)>> = map
        .symbols
        .iter()
        .map(|symbol| {
            let entry = entry_of(symbol)?;
            if entry.kind != SymbolKind::Line || !entry.body || !entry.edged {
                return None;
            }
            let area = table.closest_plain_area(entry.body_rgb?)?;
            let edge = table.edge_of(area)?;
            // A path drawn at its own width: its infill as wide as the map's.
            let (id, _) = table.closest(symbol, map)?;
            let width = table.drawn_width(id, symbol, map);
            Some((area, edge, width / 2.0, table.get(edge)?.width / 2.0))
        })
        .collect();
    // For each area symbol with its own outline in the standard, how far into an
    // area of it the outline reaches: half its width.
    let inner: Vec<f64> = map
        .symbols
        .iter()
        .map(|symbol| {
            entry_of(symbol)
                .filter(|e| e.outlined)
                .map_or(0.0, |e| e.width / 2.0)
        })
        .collect();
    // The areas of an opaque plain fill, which may hide a line's outline in the
    // map: their symbol, their index and their box.
    let covering: Vec<(usize, usize, geo::Rect)> = map
        .objects
        .iter()
        .enumerate()
        .filter_map(|(index, object)| {
            let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
                return None;
            };
            covers[s]?;
            Some((s, index, coords_box(&object.coords)?))
        })
        .collect();
    // The lines of the map, which may hide another line's outline under their
    // middle: their symbol, their index and their box.
    let lined: Vec<(usize, usize, geo::Rect)> = map
        .objects
        .iter()
        .enumerate()
        .filter_map(|(index, object)| {
            let (Some(s), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
                return None;
            };
            let symbol = &map.symbols[s];
            (symbol.is_visible() && SymbolKind::of(symbol, map) == SymbolKind::Line)
                .then_some(())?;
            Some((s, index, coords_box(&object.coords)?))
        })
        .collect();

    let mut cut_by: BTreeMap<usize, (usize, BTreeSet<usize>)> = BTreeMap::new();
    for (index, object) in map.objects.iter().enumerate() {
        let (Some(l), ObjectKind::Path(_)) = (object.symbol_index, &object.kind) else {
            continue;
        };
        let Some(by) = hidden_by.get(&l) else {
            continue;
        };
        // As wide as the map draws it, or the standard where that is wider: the
        // pieces left are drawn as the standard draws them.
        let half = table
            .closest(&map.symbols[l], map)
            .and_then(|(id, _)| table.get(id))
            .map_or(0.0, |e| e.width)
            .max(2.0 * footprint_half(&map.symbols[l], map))
            / 2.0;
        let lines = MultiLineString::new(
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
        let Some(rect) = lines.bounding_rect() else {
            continue;
        };
        let beside = beside_of[l];
        // Beside an area with its own outline, the line's infill shows over it
        // as far as it reaches past the outline: areas that far away count.
        let reach = beside.map_or(0.0, |(_, _, body, _)| body);
        let reached = geo::Rect::new(
            GeoCoord {
                x: rect.min().x - reach,
                y: rect.min().y - reach,
            },
            GeoCoord {
                x: rect.max().x + reach,
                y: rect.max().y + reach,
            },
        );
        let hits: Vec<&(usize, usize, geo::Rect, MultiPolygon)> = areas
            .iter()
            .filter(|(a, _, r, _)| by.contains(a) && overlap(r, &reached))
            .collect();
        if hits.is_empty() {
            continue;
        }
        let cover = unary_union(hits.iter().map(|(_, _, _, s)| s));
        let (outlined, plain): (Vec<_>, Vec<_>) = hits
            .iter()
            .copied()
            .partition(|(a, _, _, _)| fills[*a].as_ref().is_some_and(|(_, outlined)| *outlined));
        // The areas with their own outline, each grown by as far as the line's
        // infill shows past its outline: where the line's middle is in them, the
        // line is taken away and stored beside the area.
        let along = beside
            .filter(|_| !outlined.is_empty())
            .map(|(_, _, body, _)| {
                let grown: Vec<MultiPolygon> = outlined
                    .iter()
                    .map(|(a, _, _, s)| {
                        let by = body - inner[*a];
                        if by > 0.0 {
                            s.buffer(by)
                        } else {
                            s.clone()
                        }
                    })
                    .collect();
                unary_union(grown.iter())
            });
        let length = |m: &MultiLineString| -> f64 {
            m.0.iter()
                .flat_map(|l| l.lines())
                .map(|s| (s.end.x - s.start.x).hypot(s.end.y - s.start.y))
                .sum()
        };
        let before = length(&lines);
        let rest = match &along {
            Some(along) => joined(cover.union(along).clip(&lines, true)),
            None => joined(cover.clip(&lines, true)),
        };
        if (before - length(&rest)).abs() <= before * 1e-9 + 1e-9 {
            continue;
        }
        cuts.coords.insert(
            index,
            curved_line_coords(&rest, &Curves::of(&[&object.coords])),
        );
        // What the areas without an outline of their own hide: all of them where
        // the line is not stored beside one.
        let plain_cover = match &along {
            Some(_) => unary_union(plain.iter().map(|(_, _, _, s)| s)),
            None => cover.clone(),
        };
        if half > 0.0 {
            let taken = joined(plain_cover.clip(&lines, false));
            let style = BufferStyle::new(half).line_cap(LineCap::Butt);
            let pieces: Vec<MultiPolygon> = taken
                .0
                .iter()
                .map(|l| l.buffer_with_style(style.clone()))
                .collect();
            let footprint = unary_union(pieces.iter());
            // Into the area it is most under; one with its own outline would
            // outline it, and is left as it is.
            let into = hits
                .iter()
                .filter(|(a, _, _, _)| fills[*a].as_ref().is_some_and(|(_, outlined)| !outlined))
                .max_by(|x, y| {
                    let under = |s: &MultiPolygon| footprint.intersection(s).unsigned_area();
                    under(&x.3).total_cmp(&under(&y.3))
                });
            if let Some((_, area, _, _)) = into {
                added.entry(*area).or_default().push(footprint);
            }
        }
        if let (Some(along), Some((area, edge, body, edge_half))) = (&along, beside) {
            let pieces = joined(along.difference(&plain_cover).clip(&lines, false));
            let outlined_shape = unary_union(outlined.iter().map(|(_, _, _, s)| s));
            // The infill of the pieces, out of the areas.
            let style = BufferStyle::new(body).line_cap(LineCap::Butt);
            let footprints: Vec<MultiPolygon> = pieces
                .0
                .iter()
                .map(|p| p.buffer_with_style(style.clone()))
                .collect();
            let shape = unary_union(footprints.iter()).difference(&outlined_shape);
            // Their sides, where the line's outline was: off the areas and their
            // outlines, which the edge may overlap, black on black, but not stop
            // short of.
            let sides = MultiLineString::new(
                pieces
                    .0
                    .iter()
                    .flat_map(|p| [-1.0, 1.0].map(|s| aside(p, s * (body + edge_half))))
                    .collect(),
            );
            let off: Vec<MultiPolygon> = outlined
                .iter()
                .map(|(a, _, _, s)| {
                    if inner[*a] > 0.0 {
                        s.buffer(inner[*a])
                    } else {
                        s.clone()
                    }
                })
                .collect();
            let mut sides = joined(unary_union(off.iter()).clip(&sides, true));
            // Nor where the map hides the line's outline under an area over it.
            if let (Some(border), Some(box_)) = (bottoms[l].as_ref(), sides.bounding_rect()) {
                let over: Vec<MultiPolygon> = covering
                    .iter()
                    .filter(|(s, i, r)| {
                        *i != index
                            && covers[*s].is_some_and(|fill| fill < border.own)
                            && overlap(r, &box_)
                    })
                    .map(|(_, i, _)| area_shape(&map.objects[*i].coords))
                    .collect();
                let mut over = over;
                // And under the middle of a line over it: another path's infill
                // where the two meet.
                for (s, i, r) in &lined {
                    let half = drawn_above(&map.symbols[*s], map, border.own);
                    if *i == index || half <= 0.0 || !overlap(r, &box_) {
                        continue;
                    }
                    let style = BufferStyle::new(half).line_cap(LineCap::Butt);
                    for part in flatten(&map.objects[*i].coords) {
                        if part.points.len() < 2 {
                            continue;
                        }
                        let line = LineString::from(
                            part.points
                                .iter()
                                .map(|p| GeoCoord { x: p.x, y: p.y })
                                .collect::<Vec<_>>(),
                        );
                        over.push(line.buffer_with_style(style.clone()));
                    }
                }
                if !over.is_empty() {
                    sides = joined(unary_union(over.iter()).clip(&sides, true));
                }
            }
            sides
                .0
                .retain(|side| length(&MultiLineString::new(vec![side.clone()])) >= SHORTEST_EDGE);
            if shape.unsigned_area() > 1e-6 || !sides.0.is_empty() {
                cuts.beside.push(Beside {
                    object: index,
                    area,
                    edge,
                    shape,
                    sides,
                });
            }
        }
        let entry = cut_by.entry(l).or_default();
        entry.0 += 1;
        entry.1.extend(hits.iter().map(|(a, _, _, _)| *a));
    }
    for (l, (count, by)) in cut_by {
        let by: Vec<String> = by
            .iter()
            .map(|&a| format!("{} \"{}\"", map.symbols[a].code(), map.symbols[a].name()))
            .collect();
        cuts.warnings.push(format!(
            "lines of symbol {} \"{}\" cut where {} lie over them (drawn above them in the map, \
             below them in {}): {count} objects",
            map.symbols[l].code(),
            map.symbols[l].name(),
            by.join(", "),
            table.standard,
        ));
    }
    added
}

/// The pieces of a clipped line joined again where one ends where the next one
/// starts: clipping may hand a piece back segment by segment.
pub(crate) fn joined(pieces: MultiLineString) -> MultiLineString {
    const NEAR: f64 = 1e-9;
    let mut out: Vec<Vec<GeoCoord>> = Vec::new();
    for piece in pieces.0 {
        let points = piece.0;
        if points.len() < 2 {
            continue;
        }
        if let Some(last) = out.last_mut() {
            let end = last[last.len() - 1];
            if (end.x - points[0].x).abs() <= NEAR && (end.y - points[0].y).abs() <= NEAR {
                last.extend_from_slice(&points[1..]);
                continue;
            }
        }
        out.push(points);
    }
    MultiLineString::new(out.into_iter().map(LineString::from).collect())
}

/// Lines as a line's coordinates: one part each, ended by a hole point but the last.
pub(crate) fn line_coords(lines: &MultiLineString) -> CoordList {
    let parts: Vec<&LineString> = lines.0.iter().filter(|l| l.0.len() >= 2).collect();
    let mut coords = CoordList::new();
    for (i, part) in parts.iter().enumerate() {
        let last = part.0.len() - 1;
        for (j, c) in part.0.iter().enumerate() {
            let flags = if j == last && i + 1 < parts.len() {
                coord_flag::HOLE_POINT
            } else {
                0
            };
            coords.push(Coord::new(c.x, c.y, flags));
        }
    }
    coords
}

/// How the widest line of `symbol`, one of `map`'s, ends: a [`cap_style`].
fn line_cap(symbol: &Symbol, map: &Map) -> i32 {
    let mut leaves = Vec::new();
    symbol_leaves(symbol, map, &mut leaves);
    leaves
        .iter()
        .filter_map(|leaf| match leaf {
            Symbol::Line(l) => Some(l),
            _ => None,
        })
        .max_by(|a, b| a.line_width.total_cmp(&b.line_width))
        .map_or(cap_style::FLAT, |l| l.cap_style)
}

fn overlap(a: &geo::Rect, b: &geo::Rect) -> bool {
    a.min().x <= b.max().x
        && b.min().x <= a.max().x
        && a.min().y <= b.max().y
        && b.min().y <= a.max().y
}

/// An area's coordinates as a valid shape: its parts, curves flattened, filled
/// even-odd as Mapper fills them.
pub(crate) fn area_shape(coords: &CoordList) -> MultiPolygon {
    let rings: Vec<Polygon> = flatten(coords)
        .iter()
        .filter(|part| part.points.len() >= 3)
        .map(|part| {
            Polygon::new(
                LineString::from(
                    part.points
                        .iter()
                        .map(|p| GeoCoord { x: p.x, y: p.y })
                        .collect::<Vec<_>>(),
                ),
                vec![],
            )
        })
        .collect();
    MultiPolygon::new(rings).union_with_fill_rule(&MultiPolygon::new(vec![]), FillRule::EvenOdd)
}

/// A shape as an area's coordinates: each ring a closed part, the parts after the
/// first holes (filled even-odd, which a shape's rings are).
pub(crate) fn area_coords(shape: &MultiPolygon) -> CoordList {
    let rings: Vec<&LineString> = shape
        .0
        .iter()
        .flat_map(|p| std::iter::once(p.exterior()).chain(p.interiors()))
        .filter(|r| r.0.len() >= 4)
        .collect();
    let mut coords = CoordList::new();
    for (i, ring) in rings.iter().enumerate() {
        let last = ring.0.len() - 1;
        for (j, c) in ring.0.iter().enumerate() {
            let mut flags = 0;
            if j == last {
                flags |= coord_flag::CLOSE_POINT;
                if i + 1 < rings.len() {
                    flags |= coord_flag::HOLE_POINT;
                }
            }
            coords.push(Coord::new(c.x, c.y, flags));
        }
    }
    coords
}

/// How near, in mm, a corner of a shape worked out from flattened areas lies to
/// the polygon a curve was flattened into, to be on it: far less than the
/// flattening's own error ([`crate::geometry::BEZIER_ERROR`]), more than the
/// rounding of the boolean operations.
const ON_CURVE: f64 = 1e-4;

/// A flattened piece of a curve, by its box: the curve (index in
/// [`Curves::curves`]), the piece's ends, and the curve's parameter at each.
type CurvePiece = GeomWithData<Rectangle<[f64; 2]>, (usize, [f64; 2], [f64; 2], f64, f64)>;

/// A straight edge of an area, by its box: its ends.
type Edge = GeomWithData<Rectangle<[f64; 2]>, ([f64; 2], [f64; 2])>;

/// The curves of some areas' coordinates, with the pieces of the polygons they
/// were flattened into ([`flatten`], as [`area_shape`] does): what gives a shape
/// worked out from those areas its curves back ([`curved_area_coords`]).
pub(crate) struct Curves {
    /// Each curve's start, control points and end.
    curves: Vec<[[f64; 2]; 4]>,
    /// The flattened pieces of them.
    pieces: RTree<CurvePiece>,
    /// The areas' straight edges, by their boxes: each one's ends.
    edges: RTree<Edge>,
}

impl Curves {
    /// The curves of `sources`, each an area's coordinates.
    pub(crate) fn of(sources: &[&CoordList]) -> Curves {
        let mut curves = Vec::new();
        let mut pieces = Vec::new();
        let mut edges = Vec::new();
        let around = |a: [f64; 2], b: [f64; 2]| {
            let r = ON_CURVE;
            Rectangle::from_corners(
                [a[0].min(b[0]) - r, a[1].min(b[1]) - r],
                [a[0].max(b[0]) + r, a[1].max(b[1]) + r],
            )
        };
        for coords in sources {
            // The index in `curves` of the curve starting at each coordinate.
            let mut at = BTreeMap::new();
            for part in flatten(coords) {
                let point = |k: usize| [part.points[k].x, part.points[k].y];
                for i in 0..part.points.len() - 1 {
                    let j = i + 1;
                    // The curve this piece is of, from which parameter to which.
                    let (c, ta, tb) = if part.curve_points[j] {
                        let ta = if part.curve_points[i] {
                            part.params[i]
                        } else {
                            0.0
                        };
                        (
                            part.coord_index[j],
                            f64::from(ta),
                            f64::from(part.params[j]),
                        )
                    } else if part.curve_points[i] {
                        (part.coord_index[i], f64::from(part.params[i]), 1.0)
                    } else {
                        let c = part.coord_index[i];
                        if !(coords[c].is_curve_start() && part.coord_index[j] == c + 3) {
                            let (a, b) = (point(i), point(j));
                            edges.push(GeomWithData::new(around(a, b), (a, b)));
                            continue;
                        }
                        (c, 0.0, 1.0)
                    };
                    let curve = *at.entry(c).or_insert_with(|| {
                        curves.push([0, 1, 2, 3].map(|d| [coords[c + d].x, coords[c + d].y]));
                        curves.len() - 1
                    });
                    let (a, b) = (point(i), point(j));
                    pieces.push(GeomWithData::new(around(a, b), (curve, a, b, ta, tb)));
                }
            }
        }
        Curves {
            curves,
            pieces: RTree::bulk_load(pieces),
            edges: RTree::bulk_load(edges),
        }
    }

    /// Whether the straight edge `a`–`b` of a shape lies along one of the
    /// areas' own straight edges: one the cut did not make.
    fn kept(&self, a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) > ON_CURVE
            && self
                .edges
                .locate_in_envelope_intersecting(&AABB::from_point(a))
                .any(|hit| {
                    let (p, q) = hit.data;
                    [a, b].iter().all(|&c| {
                        let d = [q[0] - p[0], q[1] - p[1]];
                        let len2 = d[0] * d[0] + d[1] * d[1];
                        let f = if len2 > 0.0 {
                            (((c[0] - p[0]) * d[0] + (c[1] - p[1]) * d[1]) / len2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (c[0] - p[0] - f * d[0]).hypot(c[1] - p[1] - f * d[1]) <= ON_CURVE
                    })
                })
    }

    /// The curves `p` lies on, each once, with its parameter there.
    fn at(&self, p: [f64; 2]) -> Vec<(usize, f64)> {
        let mut found: Vec<(usize, f64)> = Vec::new();
        for hit in self
            .pieces
            .locate_in_envelope_intersecting(&AABB::from_point(p))
        {
            let (curve, a, b, ta, tb) = hit.data;
            let d = [b[0] - a[0], b[1] - a[1]];
            let len2 = d[0] * d[0] + d[1] * d[1];
            let f = if len2 > 0.0 {
                (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if (p[0] - a[0] - f * d[0]).hypot(p[1] - a[1] - f * d[1]) > ON_CURVE {
                continue;
            }
            // At a piece's end, the curve's parameter there exactly.
            let t = if (p[0] - a[0]).hypot(p[1] - a[1]) <= ON_CURVE {
                ta
            } else if (p[0] - b[0]).hypot(p[1] - b[1]) <= ON_CURVE {
                tb
            } else {
                ta + f * (tb - ta)
            };
            if !found.iter().any(|&(c, _)| c == curve) {
                found.push((curve, t));
            }
        }
        // In the order of the curves, whatever the tree's.
        found.sort_by_key(|&(c, _)| c);
        found
    }

    /// The curve the straight edge `a`–`b` of a shape follows, from which
    /// parameter to which: one its ends and its middle all lie on.
    fn along(&self, a: [f64; 2], b: [f64; 2]) -> Option<(usize, f64, f64)> {
        if (a[0] - b[0]).hypot(a[1] - b[1]) <= ON_CURVE {
            return None;
        }
        let ends = self.at(b);
        let middle = self.at([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]);
        self.at(a).into_iter().find_map(|(curve, ta)| {
            let &(_, tb) = ends.iter().find(|&&(c, _)| c == curve)?;
            ((ta - tb).abs() > 1e-9 && middle.iter().any(|&(c, _)| c == curve))
                .then_some((curve, ta, tb))
        })
    }

    /// The piece of curve `curve` from parameter `t0` to `t1` (backwards where
    /// `t1` is the lower), its ends moved to `a` and `b` and its control points
    /// with them: it meets the edges either side where they are.
    fn piece(&self, curve: usize, t0: f64, t1: f64, a: [f64; 2], b: [f64; 2]) -> [[f64; 2]; 4] {
        let p = self.curves[curve];
        let (lo, hi) = (t0.min(t1), t0.max(t1));
        let mut q = if lo <= 1e-9 && hi >= 1.0 - 1e-9 {
            p
        } else {
            // De Casteljau: the curve's two pieces either side of `t`.
            let split = |p: [[f64; 2]; 4], t: f64| {
                let lerp =
                    |u: [f64; 2], v: [f64; 2]| [u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])];
                let (ab, bc, cd) = (lerp(p[0], p[1]), lerp(p[1], p[2]), lerp(p[2], p[3]));
                let (abc, bcd) = (lerp(ab, bc), lerp(bc, cd));
                let m = lerp(abc, bcd);
                ([p[0], ab, abc, m], [m, bcd, cd, p[3]])
            };
            let (left, _) = split(p, hi);
            split(left, lo / hi).1
        };
        if t0 > t1 {
            q.reverse();
        }
        let da = [a[0] - q[0][0], a[1] - q[0][1]];
        let db = [b[0] - q[3][0], b[1] - q[3][1]];
        [
            a,
            [q[1][0] + da[0], q[1][1] + da[1]],
            [q[2][0] + db[0], q[2][1] + db[1]],
            b,
        ]
    }
}

/// What an edge of a shape, or of a line, worked out from some areas or lines is.
#[derive(Clone, Copy)]
enum EdgeOf {
    /// Along one of their curves: which, from which parameter to which.
    Curve(usize, f64, f64),
    /// Along one of their straight edges.
    Straight,
    /// Along neither: the cut made it.
    Cut,
}

impl EdgeOf {
    /// What each edge of the polyline `v` is, by `curves`.
    fn each(v: &[[f64; 2]], curves: &Curves) -> Vec<EdgeOf> {
        v.windows(2)
            .map(|w| match curves.along(w[0], w[1]) {
                Some((curve, t0, t1)) => EdgeOf::Curve(curve, t0, t1),
                None if curves.kept(w[0], w[1]) => EdgeOf::Straight,
                None => EdgeOf::Cut,
            })
            .collect()
    }

    /// Whether `next`, the edge after it, goes on along the curve it follows, or
    /// both are the cut's.
    fn goes_on(self, next: EdgeOf) -> bool {
        match (self, next) {
            (EdgeOf::Curve(c, a0, a1), EdgeOf::Curve(d, b0, b1)) => {
                c == d && (a1 - b0).abs() < 1e-6 && (a1 > a0) == (b1 > b0)
            }
            (EdgeOf::Cut, EdgeOf::Cut) => true,
            _ => false,
        }
    }
}

/// Pushes the polyline `v` to `coords`, `edges` being what each of its edges is
/// ([`EdgeOf::each`]): a curve, or the piece of it they follow, where they run
/// along one, the straight edges as they are, and those the cut made tidied
/// ([`curve_fit::tidy`]).
fn push_curved(coords: &mut CoordList, v: &[[f64; 2]], edges: &[EdgeOf], curves: &Curves) {
    let curve_to = |coords: &mut CoordList, c1: [f64; 2], c2: [f64; 2], b: [f64; 2]| {
        if let Some(last) = coords.last_mut() {
            last.flags |= coord_flag::CURVE_START;
        }
        coords.push(Coord::new(c1[0], c1[1], 0));
        coords.push(Coord::new(c2[0], c2[1], 0));
        coords.push(Coord::new(b[0], b[1], 0));
    };
    coords.push(Coord::new(v[0][0], v[0][1], 0));
    let mut k = 0;
    while k < edges.len() {
        let mut end = k + 1;
        while end < edges.len() && edges[end - 1].goes_on(edges[end]) {
            end += 1;
        }
        let b = v[end];
        match (edges[k], edges[end - 1]) {
            (EdgeOf::Curve(curve, t0, _), EdgeOf::Curve(_, _, t1)) => {
                let [_, c1, c2, _] = curves.piece(curve, t0, t1, v[k], b);
                curve_to(coords, c1, c2, b);
            }
            (EdgeOf::Cut, _) => {
                for step in curve_fit::tidy(&v[k..=end]) {
                    match step {
                        curve_fit::Step::Line(q) => coords.push(Coord::new(q[0], q[1], 0)),
                        curve_fit::Step::Curve(c1, c2, q) => curve_to(coords, c1, c2, q),
                    }
                }
            }
            _ => coords.push(Coord::new(b[0], b[1], 0)),
        }
        k = end;
    }
}

/// A shape as an area's coordinates, as [`area_coords`] has them, but where its
/// edges run along one of `curves`: there that curve, or the piece of it they
/// follow, instead of the points it was flattened into. A shape worked out from
/// curved areas (one cut by another) keeps their curves so. The edges the cut
/// made, along neither those curves nor the areas' straight edges (round a line
/// grown to the width it is drawn, along an outline grown so that it shows),
/// are tidied ([`curve_fit::tidy`]): fitted with curves where they bend, as
/// Mapper's are, not the hundreds of points the boolean operations leave there.
pub(crate) fn curved_area_coords(shape: &MultiPolygon, curves: &Curves) -> CoordList {
    let rings: Vec<&LineString> = shape
        .0
        .iter()
        .flat_map(|p| std::iter::once(p.exterior()).chain(p.interiors()))
        .filter(|r| r.0.len() >= 4)
        .collect();
    let mut coords = CoordList::new();
    for ring in rings {
        let mut v: Vec<[f64; 2]> = ring.0.iter().map(|c| [c.x, c.y]).collect();
        let mut edges = EdgeOf::each(&v, curves);
        // From a corner nothing goes on through, so that none is cut in two.
        let n = edges.len();
        let start = (0..n)
            .find(|&i| !edges[(i + n - 1) % n].goes_on(edges[i]))
            .unwrap_or(0);
        v.pop();
        v.rotate_left(start);
        v.push(v[0]);
        edges.rotate_left(start);
        let ring_len = coords.len();
        push_curved(&mut coords, &v, &edges, curves);
        // A ring tidied down to less than an area.
        if coords.len() - ring_len < 4 {
            coords.truncate(ring_len);
            continue;
        }
        if let Some(last) = coords.last_mut() {
            last.flags |= coord_flag::CLOSE_POINT | coord_flag::HOLE_POINT;
        }
    }
    // Each ring but the last followed by another.
    if let Some(last) = coords.last_mut() {
        last.flags &= !coord_flag::HOLE_POINT;
    }
    coords
}

/// Lines as a line's coordinates, as [`line_coords`] has them, but with the
/// curves of `curves` where they run along one, as [`curved_area_coords`] keeps
/// an area's: a contour the map hides under a building is the same curves
/// either side of it, each cut where the building's edge crosses it (Ori to-do
/// #95), not the points it was flattened into to be cut.
pub(crate) fn curved_line_coords(lines: &MultiLineString, curves: &Curves) -> CoordList {
    let mut coords = CoordList::new();
    for line in &lines.0 {
        // The points the clipping left in one place are one: an edge that
        // short follows no curve, and would break the one it is on.
        let mut v: Vec<[f64; 2]> = Vec::with_capacity(line.0.len());
        for c in &line.0 {
            let far = |p: &[f64; 2]| (c.x - p[0]).hypot(c.y - p[1]) > ON_CURVE;
            if v.last().is_none_or(far) {
                v.push([c.x, c.y]);
            }
        }
        if v.len() < 2 {
            continue;
        }
        if let Some(last) = coords.last_mut() {
            last.flags |= coord_flag::HOLE_POINT;
        }
        let edges = EdgeOf::each(&v, curves);
        push_curved(&mut coords, &v, &edges, curves);
    }
    coords
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xml_reader::read_xml_map_str;

    /// A map with three colours, `top` drawn above `mid` above `bottom`, and
    /// these symbols (code, kind and colour) and objects (symbol index and
    /// coordinates in mm, a closed ring for an area). A "dotted" area is filled
    /// with its colour and dotted with `mid`; a "hatched" one has no fill, only
    /// lines of its colour; an "outlined" one is filled with its colour and
    /// outlined in `top`, 0.1 mm wide (a building, a canopy).
    fn map(symbols: &[(&str, &str, &str)], objects: &[(usize, &[(f64, f64)])]) -> Map {
        let colors = r#"<colors count="3"><color priority="0" name="top" c="0.8" m="0" y="1" k="0" opacity="1"/><color priority="1" name="mid" c="0" m="0.5" y="0.5" k="0" opacity="1"/><color priority="2" name="bottom" c="0" m="0.17" y="0.3" k="0.05" opacity="1"/></colors>"#;
        let mut xml = format!("<map>{colors}<symbols count=\"{}\">", symbols.len());
        for (id, (code, kind, color)) in symbols.iter().enumerate() {
            let c = match *color {
                "top" => 0,
                "mid" => 1,
                _ => 2,
            };
            xml += &match *kind {
                "area" => format!(
                    r#"<symbol type="4" id="{id}" code="{code}" name="s{id}"><area_symbol inner_color="{c}" min_area="0" patterns="0"/></symbol>"#
                ),
                "hatched" => format!(
                    r#"<symbol type="4" id="{id}" code="{code}" name="s{id}"><area_symbol inner_color="-1" min_area="0" patterns="1"><pattern type="1" angle="0.785398" line_spacing="1200" line_offset="0" offset_along_line="0" color="{c}" line_width="200"/></area_symbol></symbol>"#
                ),
                "outlined" => format!(
                    r#"<symbol type="16" id="{id}" code="{code}" name="s{id}"><combined_symbol parts="2"><part private="true"><symbol type="4" code="" name="fill"><area_symbol inner_color="{c}" min_area="0" patterns="0"/></symbol></part><part private="true"><symbol type="2" code="" name="outline"><line_symbol color="0" line_width="100" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"/></symbol></part></combined_symbol></symbol>"#
                ),
                "dotted" => format!(
                    r#"<symbol type="4" id="{id}" code="{code}" name="s{id}"><area_symbol inner_color="{c}" min_area="0" patterns="1"><pattern type="2" angle="0" line_spacing="750" line_offset="0" offset_along_line="0" point_distance="750"><symbol type="1" code="" name="dot"><point_symbol inner_radius="300" inner_color="1" outer_width="0" outer_color="-1" elements="0"/></symbol></pattern></area_symbol></symbol>"#
                ),
                _ => format!(
                    r#"<symbol type="2" id="{id}" code="{code}" name="s{id}"><line_symbol color="{c}" line_width="400" minimum_length="0" join_style="1" cap_style="0" start_offset="0" end_offset="0" segment_length="4000" end_length="0" dash_length="4000" break_length="1000" dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" mid_symbol_distance="0"/></symbol>"#
                ),
            };
        }
        xml += &format!(
            r#"</symbols><parts count="1" current="0"><part name="default"><objects count="{}">"#,
            objects.len()
        );
        for (symbol, points) in objects {
            let n = points.len();
            let coords: Vec<String> = points
                .iter()
                .enumerate()
                .map(|(i, (x, y))| {
                    let (x, y) = ((x * 1000.0) as i64, (y * 1000.0) as i64);
                    let closed = symbols[*symbol].1 != "line" && i + 1 == n;
                    if closed {
                        format!("{x} {y} 18")
                    } else {
                        format!("{x} {y}")
                    }
                })
                .collect();
            xml += &format!(
                r#"<object type="1" symbol="{symbol}"><coords count="{n}">{};</coords></object>"#,
                coords.join(";")
            );
        }
        xml += "</objects></part></parts></map>";
        read_xml_map_str(&xml).unwrap().0
    }

    fn square(x: f64, y: f64, side: f64) -> Vec<(f64, f64)> {
        vec![
            (x, y),
            (x + side, y),
            (x + side, y + side),
            (x, y + side),
            (x, y),
        ]
    }

    fn area_of(coords: &CoordList) -> f64 {
        area_shape(coords).unsigned_area()
    }

    #[test]
    fn an_area_whose_dots_the_standard_draws_above_the_area_over_it_is_cut() {
        // ISSprOM's open land and open land with scattered trees are of one
        // yellow, its trees' green above it: the map hides the trees under the
        // open land, which the standard would not.
        let open = square(0.0, 0.0, 10.0);
        let trees = square(5.0, 0.0, 10.0);
        let m = map(
            &[("401", "area", "top"), ("402.1", "dotted", "bottom")],
            &[(0, &open), (1, &trees)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((area_of(&cuts.coords[&1]) - 50.0).abs() < 1e-6);
    }

    #[test]
    fn a_paved_area_is_cut_where_the_map_draws_green_over_it() {
        // ISSprOM draws the paved browns above the greens; this map, the greens
        // above.
        let paved = square(0.0, 0.0, 10.0);
        let planter = square(4.0, 4.0, 2.0);
        let hedge = [(0.0, 8.0), (10.0, 8.0)];
        let m = map(
            &[
                ("501.5", "area", "bottom"),
                ("410", "area", "top"),
                ("408.3", "line", "top"),
            ],
            &[(0, &paved), (1, &planter), (2, &hedge)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&0];
        // 100 less the planter (4) and the hedge, 10 long and 0.4 wide with flat ends.
        assert!(
            (area_of(cut) - (100.0 - 4.0 - 4.0)).abs() < 1e-6,
            "{}",
            area_of(cut)
        );
        assert_eq!(cuts.coords.len(), 1, "only the paved area is cut");
        assert_eq!(cuts.warnings.len(), 1);
        assert!(cuts.warnings[0].contains("501.5"), "{}", cuts.warnings[0]);
        // The planter is a hole of the paved area: two closed parts.
        let closes = cut.iter().filter(|c| c.is_close_point()).count();
        assert!(closes >= 2, "{closes}");
    }

    #[test]
    fn a_line_narrower_in_the_standard_cuts_only_as_wide_as_it_is_drawn() {
        // The map's hedge is 0.40 mm, ISSprOM's 410.1 0.25 mm: cut 0.40 wide,
        // the paved area would leave white along both sides of it.
        let paved = square(0.0, 0.0, 10.0);
        let hedge = [(0.0, 5.0), (10.0, 5.0)];
        let m = map(
            &[("501.5", "area", "bottom"), ("410.1", "line", "top")],
            &[(0, &paved), (1, &hedge)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&0];
        assert!(
            (area_of(cut) - (100.0 - 10.0 * 0.25)).abs() < 1e-6,
            "{}",
            area_of(cut)
        );
    }

    #[test]
    fn an_area_under_another_in_the_map_is_cut_in_the_standards_order_too() {
        // ISSprOM draws 501.5 above 410 as this map does: the 410 under it is
        // cut all the same, without a warning, as it changes nothing seen.
        let m = map(
            &[("501.5", "area", "top"), ("410", "area", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(8.0, 0.0, 4.0))],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((area_of(&cuts.coords[&1]) - 8.0).abs() < 1e-6);
        assert_eq!(cuts.coords.len(), 1, "the area above is left whole");
        assert!(cuts.warnings.is_empty(), "{:?}", cuts.warnings);
    }

    #[test]
    fn nothing_is_cut_by_an_area_of_patterns_only_or_of_a_translucent_colour() {
        // A marsh's lines over open land let it show, as does a colour seen
        // through.
        let open = square(0.0, 0.0, 10.0);
        let marsh = square(4.0, 4.0, 2.0);
        let m = map(
            &[("401", "area", "bottom"), ("308", "hatched", "top")],
            &[(0, &open), (1, &marsh)],
        );
        assert!(cut_hidden(&m, &SymbolTable::issprom()).coords.is_empty());
        let mut m = map(
            &[("401", "area", "bottom"), ("406", "area", "top")],
            &[(0, &open), (1, &marsh)],
        );
        m.colors[0].opacity = 0.5;
        assert!(cut_hidden(&m, &SymbolTable::issprom()).coords.is_empty());
    }

    #[test]
    fn an_area_of_patterns_only_is_cut_by_an_area_over_it() {
        let m = map(
            &[("308", "hatched", "bottom"), ("406", "area", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(4.0, 4.0, 2.0))],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((area_of(&cuts.coords[&0]) - 96.0).abs() < 1e-6);
    }

    #[test]
    fn an_area_away_from_what_it_would_hide_is_not_cut() {
        let m = map(
            &[("501.5", "area", "bottom"), ("410", "area", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(20.0, 20.0, 2.0))],
        );
        assert!(cut_hidden(&m, &SymbolTable::issprom()).coords.is_empty());
    }

    #[test]
    fn an_area_with_its_own_outline_is_cut_by_areas_only() {
        // 501 is a paved area with its border.
        let hedge = [(0.0, 8.0), (10.0, 8.0)];
        let m = map(
            &[
                ("501", "area", "bottom"),
                ("410", "area", "top"),
                ("408.3", "line", "top"),
            ],
            &[
                (0, &square(0.0, 0.0, 10.0)),
                (1, &square(4.0, 4.0, 2.0)),
                (2, &hedge),
            ],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((area_of(&cuts.coords[&0]) - 96.0).abs() < 1e-6);
    }

    #[test]
    fn a_dehor_under_a_building_is_cut_by_it_off_the_buildings_outline() {
        // A club's dehor (714) under its buildings, which ISSprOM draws below
        // its purple: cut where the building lies, as the map showed it, and
        // as far again as the building's outline and its own are drawn, so
        // that its purple lies beside the building's black, not over it.
        let m = map(
            &[("714", "area", "bottom"), ("521", "area", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(8.0, 0.0, 4.0))],
        );
        let table = SymbolTable::issprom();
        let half = |code: &str| table.get(table.id_of(code).unwrap()).unwrap().footprint;
        let by = half("521") + half("714");
        assert!(by > 0.1, "{by}");
        let cuts = cut_hidden(&m, &table);
        let left = 100.0 - (2.0 + by) * (4.0 + by);
        assert!(
            (area_of(&cuts.coords[&0]) - left).abs() < 1e-6,
            "{} {left}",
            area_of(&cuts.coords[&0])
        );
        assert_eq!(cuts.warnings.len(), 1, "the standard's order shows it");
        assert!(cuts.warnings[0].contains("714"), "{}", cuts.warnings[0]);
    }

    #[test]
    fn a_dehor_under_a_wall_is_cut_beside_it_but_not_by_a_contour() {
        // A wall the map draws over a club's dehor, which ISSprOM draws over
        // the wall: the dehor, though it draws its own outline, is cut where
        // the wall lies and as far again as its outline, which then runs
        // beside the wall's black. A contour, which runs on through every
        // symbol, cuts nothing.
        let table = SymbolTable::issprom();
        let half = |code: &str| table.get(table.id_of(code).unwrap()).unwrap().footprint;
        let across = [(-1.0, 5.0), (11.0, 5.0)];
        let wall = map(
            &[("714", "area", "bottom"), ("515", "line", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &across)],
        );
        let cuts = cut_hidden(&wall, &table);
        let by = half("515").min(0.2) + half("714");
        let left = 100.0 - 10.0 * 2.0 * by;
        assert!(
            (area_of(&cuts.coords[&0]) - left).abs() < 1e-6,
            "{} {left}",
            area_of(&cuts.coords[&0])
        );
        let contour = map(
            &[("714", "area", "bottom"), ("101", "line", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &across)],
        );
        assert!(cut_hidden(&contour, &table).coords.is_empty());
    }

    #[test]
    fn a_paved_area_under_a_building_is_cut_at_its_edge() {
        // ISSprOM draws the building's outline over the paved area: nothing
        // to keep off it.
        let m = map(
            &[("501", "area", "bottom"), ("521", "area", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(8.0, 0.0, 4.0))],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((area_of(&cuts.coords[&0]) - 92.0).abs() < 1e-6);
    }

    #[test]
    fn a_dehor_over_a_canopy_is_left_whole_and_the_canopy_cut() {
        // A club's dehor over the end of a canopy whose fill it covers, the
        // canopy's outline above it: the canopy cuts by its fill alone, so
        // it is cut where the dehor lies and the dehor is not (cut by the
        // whole canopy, as its outline is above it, the two would leave each
        // other a hole where they overlap).
        let m = map(
            &[("714", "area", "mid"), ("522", "outlined", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &square(-6.0, 2.0, 10.0))],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(!cuts.coords.contains_key(&0), "the dehor is cut");
        assert!((area_of(&cuts.coords[&1]) - 68.0).abs() < 1e-6);
    }

    /// A circle of four curves round (`x`, `y`), closed, from its east going
    /// round as y grows.
    fn circle(x: f64, y: f64, r: f64) -> CoordList {
        let k = r * 0.552_284_75;
        let pts = [
            (x + r, y, coord_flag::CURVE_START),
            (x + r, y + k, 0),
            (x + k, y + r, 0),
            (x, y + r, coord_flag::CURVE_START),
            (x - k, y + r, 0),
            (x - r, y + k, 0),
            (x - r, y, coord_flag::CURVE_START),
            (x - r, y - k, 0),
            (x - k, y - r, 0),
            (x, y - r, coord_flag::CURVE_START),
            (x + k, y - r, 0),
            (x + r, y - k, 0),
            (x + r, y, coord_flag::CLOSE_POINT),
        ];
        pts.iter().map(|&(x, y, f)| Coord::new(x, y, f)).collect()
    }

    /// The parts of `coords`: how many coordinates each has, and how many
    /// curves.
    fn parts_of(coords: &CoordList) -> Vec<(usize, usize)> {
        let mut out = vec![(0, 0)];
        for c in coords {
            let last = out.last_mut().unwrap();
            last.0 += 1;
            if c.is_curve_start() {
                last.1 += 1;
            }
            if c.is_close_point() && c.is_hole_point() {
                out.push((0, 0));
            }
        }
        out
    }

    #[test]
    fn a_lake_over_a_private_area_leaves_a_hole_of_its_curves() {
        // A lake drawn in the editor over a private area: the hole it makes is
        // the lake's four curves, not the hundred points they flatten into.
        let mut m = map(
            &[("520", "area", "bottom"), ("301.1", "area", "top")],
            &[(0, &square(0.0, 0.0, 20.0)), (1, &square(0.0, 0.0, 1.0))],
        );
        let lake = circle(10.0, 10.0, 4.0);
        m.objects[1].coords = lake.clone();
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&0];
        let mut parts = parts_of(cut);
        parts.sort();
        assert_eq!(parts, vec![(5, 0), (13, 4)], "{cut:?}");
        // The hole is the lake, its nodes and control points.
        for c in cut.iter().skip(5) {
            let near = lake
                .iter()
                .map(|l| (l.x - c.x).hypot(l.y - c.y))
                .fold(f64::MAX, f64::min);
            assert!(near < 1e-6, "{c:?} is not one of the lake's");
        }
        let flat = area_coords(&area_shape(&m.objects[0].coords).difference(&area_shape(&lake)));
        assert!((area_of(cut) - area_of(&flat)).abs() < 1e-6);
    }

    #[test]
    fn a_curved_area_cut_by_another_keeps_its_curves_where_it_is_not_cut() {
        // A round private area with a building over its eastern edge: the
        // building's straight sides where it is cut, the circle's curves (and
        // the pieces of the two the building cuts) elsewhere.
        let mut m = map(
            &[("520", "area", "bottom"), ("521", "area", "top")],
            &[(0, &square(0.0, 0.0, 1.0)), (1, &square(8.0, -2.0, 4.0))],
        );
        let round = circle(0.0, 0.0, 10.0);
        m.objects[0].coords = round.clone();
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&0];
        let parts = parts_of(cut);
        // Four curves (two whole, two cut), the building's three sides inside
        // the circle: 1 + 4 * 3 + 3 coordinates.
        assert_eq!(parts, vec![(16, 4)], "{cut:?}");
        let flat = area_coords(&area_shape(&round).difference(&area_shape(&m.objects[1].coords)));
        // As near as two flattenings of the same curves are: the circle's own
        // differs from the true one by 0.19 mm².
        assert!(
            (area_of(cut) - area_of(&flat)).abs() < 0.1,
            "{} {}",
            area_of(cut),
            area_of(&flat)
        );
        // Every point of the curved edge is on the circle.
        for part in flatten(cut) {
            for p in part.points {
                let r = p.x.hypot(p.y);
                assert!(r < 10.0 + 0.01 && (r > 10.0 - 0.01 || p.x > 7.9), "{p:?}");
            }
        }
    }

    #[test]
    fn an_area_covered_whole_is_left_empty() {
        let m = map(
            &[("501.5", "area", "bottom"), ("410", "area", "top")],
            &[(0, &square(4.0, 4.0, 2.0)), (1, &square(0.0, 0.0, 10.0))],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(cuts.coords[&0].is_empty());
    }

    fn line_length(coords: &CoordList) -> f64 {
        flatten(coords)
            .iter()
            .map(|part| {
                part.points
                    .windows(2)
                    .map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y))
                    .sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn a_curved_line_cut_under_an_area_keeps_its_curves() {
        // A road round a half circle, two curves and a straight end, with a
        // paved area over the middle of the first curve (Ori to-do #95).
        let mut m = map(
            &[("501.11", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &square(5.0, 5.0, 4.0)), (1, &[(0.0, 0.0), (1.0, 0.0)])],
        );
        let k = 10.0 * 0.552_284_75;
        let curve = coord_flag::CURVE_START;
        let road: CoordList = [
            (10.0, 0.0, curve),
            (10.0, k, 0),
            (k, 10.0, 0),
            (0.0, 10.0, curve),
            (-k, 10.0, 0),
            (-10.0, k, 0),
            (-10.0, 0.0, 0),
            (-10.0, -5.0, 0),
        ]
        .into_iter()
        .map(|(x, y, f)| Coord::new(x, y, f))
        .collect();
        m.objects[1].coords = road.clone();
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&1];
        // After the area a piece of the first curve, the second curve whole and
        // the straight end; before it another piece of the first curve.
        let parts: Vec<&[Coord]> = cut.split_inclusive(|c| c.is_hole_point()).collect();
        let curves = |part: &[Coord]| part.iter().filter(|c| c.is_curve_start()).count();
        let counts: Vec<_> = parts.iter().map(|p| (p.len(), curves(p))).collect();
        assert_eq!(counts, vec![(8, 2), (4, 1)], "{cut:?}");
        // The second curve and the straight end are the map's own.
        for (a, b) in parts[0][3..].iter().zip(&road[3..]) {
            assert!((a.x - b.x).hypot(a.y - b.y) < 1e-6, "{a:?} {b:?}");
        }
        // The cut's ends are on the area's edge, and all of it on the circle.
        assert!((parts[0][0].x - 5.0).abs() < 1e-3, "{cut:?}");
        assert!((parts[1][3].y - 5.0).abs() < 1e-3, "{cut:?}");
        for p in flatten(cut).iter().flat_map(|part| &part.points) {
            if p.y >= 0.0 {
                assert!((p.x.hypot(p.y) - 10.0).abs() < 0.02, "{p:?}");
            }
        }
    }

    #[test]
    fn a_road_the_map_hides_under_a_paved_area_is_cut_where_it_lies() {
        // The map covers a junction with a paved area above the road; ISSprOM
        // draws the road's infill (501.6, brown 30%) above a paved area of
        // heavy traffic (501.11, brown 50%), which would show it.
        let road = [(-10.0, 5.0), (0.0, 5.0), (20.0, 5.0)];
        let m = map(
            &[("501.11", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&1];
        // 30 long, 10 of it under the area: two pieces, 10 each side.
        assert!(
            (line_length(cut) - 20.0).abs() < 1e-6,
            "{}",
            line_length(cut)
        );
        assert_eq!(flatten(cut).len(), 2);
        // Across the area square to its edges: the piece taken away was all under
        // it, which is left as it is.
        assert_eq!(cuts.coords.len(), 1);
        assert!(cuts
            .warnings
            .iter()
            .any(|w| w.contains("lines of symbol 501.6")));
    }

    #[test]
    fn the_piece_of_a_road_taken_away_aslant_is_added_to_the_area() {
        // The road goes under the area's left edge at 45 degrees: cut where its
        // middle goes in, one side of its end would stick out of the area, which
        // grows by that much.
        let road = [(-10.0, -5.0), (5.0, 10.0)];
        let paved = square(0.0, 0.0, 10.0);
        let m = map(
            &[("501.11", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &paved), (1, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(cuts.coords.contains_key(&1));
        let grown = area_of(&cuts.coords[&0]);
        assert!(grown > 100.0 && grown < 100.2, "{grown}");
    }

    #[test]
    fn a_road_along_the_edge_of_the_area_hiding_it_goes_on_as_the_area() {
        // The road's middle runs just inside the area's top edge: it is taken
        // away, and the half of it out of the area, which the map drew, is added
        // to the area rather than left uncovered.
        let road = [(-10.0, 0.1), (20.0, 0.1)];
        let m = map(
            &[("501.11", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(cuts.coords.contains_key(&1));
        // The map's line is 0.4 wide: 0.1 of its 0.2 above the middle is out of
        // the area, along the 10 under it (the standard's 501.6 is as wide).
        let grown = area_of(&cuts.coords[&0]);
        assert!(grown > 101.0 - 1e-6, "{grown}");
    }

    #[test]
    fn what_a_road_goes_on_as_cuts_what_the_area_cuts() {
        // A white forest under all; the paved area over its left half, and a road
        // between them, hidden by the paved area along its edge. The forest is cut
        // where the paved area lies (ISSprOM draws it above), and where the road
        // lay, which now goes on as the paved area: else the forest would cover
        // the half of the road out of the paved area.
        let forest = square(0.0, 0.0, 10.0);
        let paved = [(0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (0.0, 10.0), (0.0, 0.0)];
        let road = [(4.9, -5.0), (4.9, 15.0)];
        let m = map(
            &[
                ("405", "area", "bottom"),
                ("501.11", "area", "top"),
                ("501.6", "line", "mid"),
            ],
            &[(0, &forest), (1, &paved), (2, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(cuts.coords.contains_key(&2), "the road is cut");
        let left = area_of(&cuts.coords[&0]);
        assert!(left < 49.0, "{left}");
        // And what the forest lost, the paved area has.
        let paved = area_of(&cuts.coords[&1]);
        assert!((paved + left - 100.0).abs() < 1e-3, "{paved} + {left}");
    }

    #[test]
    fn a_path_with_dashed_borders_the_map_hides_is_cut_too() {
        // ISSprOM's 505 has dashed borders, nothing laid out along its
        // middle: a piece of it is still the path.
        let path = [(-10.0, 5.0), (20.0, 5.0)];
        let m = map(
            &[("501.11", "area", "top"), ("505", "line", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &path)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!((line_length(&cuts.coords[&1]) - 20.0).abs() < 1e-6);
    }

    #[test]
    fn a_path_the_standard_outlines_under_the_paved_area_hiding_it_is_left_whole() {
        // ISSprOM's 501.6 on 501.5: its infill is the paved area's brown, its
        // outline under the paved area, so the paved area hides it as the map
        // does. Cut, a piece running along the area's edge would lose the
        // outline the map drew outside the area.
        let road = [(-10.0, 0.1), (20.0, 0.1)];
        let m = map(
            &[("501.5", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert!(cuts.coords.is_empty());
        assert!(cuts.warnings.is_empty(), "{:?}", cuts.warnings);
    }

    #[test]
    fn a_paved_area_under_a_path_is_cut_where_the_paths_outline_lies() {
        // A club's paved area under everything, its path drawn over it; ISSprOM
        // draws 501.6's outline under 501.5, which is cut where the path lies,
        // as wide as the standard draws the path: as wide as the map's 0.40 mm
        // line, with its borders 0.60 mm (Mapper's 501.7, a footprint of 2 m, was
        // 0.70 mm), or the path's outline would be under it.
        let road = [(0.0, 5.0), (10.0, 5.0)];
        let m = map(
            &[("501.5", "area", "bottom"), ("501.6", "line", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &road)],
        );
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let cut = &cuts.coords[&0];
        assert!(
            (area_of(cut) - (100.0 - 10.0 * 0.6)).abs() < 1e-6,
            "{}",
            area_of(cut)
        );
        assert!(!cuts.coords.contains_key(&1), "the path is left whole");
    }

    #[test]
    fn a_road_the_map_draws_over_a_paved_area_is_left_whole() {
        let road = [(-10.0, 5.0), (20.0, 5.0)];
        let m = map(
            &[("501.5", "area", "bottom"), ("501.6", "line", "top")],
            &[(0, &square(0.0, 0.0, 10.0)), (1, &road)],
        );
        assert!(!cut_hidden(&m, &SymbolTable::issprom())
            .coords
            .contains_key(&1));
    }

    #[test]
    fn an_area_grown_by_a_piece_of_road_keeps_its_holes() {
        // A paved area with a planter in it (a hole: two rings, filled even-odd),
        // and a road going under its edge aslant, far from the hole.
        let paved = [
            (0.0, 0.0),
            (20.0, 0.0),
            (20.0, 20.0),
            (0.0, 20.0),
            (0.0, 0.0),
        ];
        let road = [(-10.0, 5.0), (5.0, 20.0)];
        let mut m = map(
            &[("501.11", "area", "top"), ("501.6", "line", "bottom")],
            &[(0, &paved), (1, &road)],
        );
        // The hole, as a second closed part of the same area.
        let mut coords = m.objects[0].coords.clone();
        let last = coords.len() - 1;
        coords[last] = Coord::new(
            coords[last].x,
            coords[last].y,
            coord_flag::CLOSE_POINT | coord_flag::HOLE_POINT,
        );
        for (x, y) in square(14.0, 14.0, 4.0) {
            coords.push(Coord::new(x, y, 0));
        }
        let last = coords.len() - 1;
        coords[last] = Coord::new(coords[last].x, coords[last].y, coord_flag::CLOSE_POINT);
        m.objects[0].coords = coords;
        let before = area_of(&m.objects[0].coords);
        assert!((before - 384.0).abs() < 1e-6, "{before}");
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        let grown = area_of(&cuts.coords[&0]);
        assert!(grown > 384.0 && grown < 384.5, "{grown}");
    }

    /// A building (521, outlined) drawn over a path (505) along its top edge,
    /// the path's middle `off` mm out of it, 20 mm long: and, where given, an
    /// area (`cover`) drawn over both.
    fn along_a_building(off: f64, cover: Option<&[(f64, f64)]>) -> Map {
        let building = square(0.0, 0.0, 10.0);
        let path = [(-5.0, -off), (15.0, -off)];
        let mut symbols = vec![("521", "outlined", "mid"), ("505", "line", "bottom")];
        let mut objects: Vec<(usize, &[(f64, f64)])> = vec![(0, &building), (1, &path)];
        if let Some(cover) = cover {
            symbols.push(("501.5", "area", "top"));
            objects.push((2, cover));
        }
        map(&symbols, &objects)
    }

    /// Half the width ISSprOM draws 505's infill, as wide as the test map's line
    /// (0.40 mm: 505 is drawn at each path's own width), and how far into a
    /// building its outline reaches.
    fn body_and_inner(table: &SymbolTable) -> (f64, f64) {
        let width = |code| table.get(table.id_of(code).unwrap()).unwrap().width / 2.0;
        let m = along_a_building(0.0, None);
        let path = table.id_of("505").unwrap();
        let body = table.drawn_width(path, &m.symbols[1], &m) / 2.0;
        assert!((body - 0.2).abs() < 1e-9, "{body}");
        (body, width("521"))
    }

    #[test]
    fn a_path_along_a_building_showing_past_its_outline_is_stored_beside_it() {
        // Its middle 0.1 mm out of the building, its infill 0.2 mm wide each
        // side: it would show over the building past the outline's 0.07 mm.
        let table = SymbolTable::issprom();
        let (body, inner) = body_and_inner(&table);
        let off = 0.1;
        assert!(off < body - inner);
        let m = along_a_building(off, None);
        let cuts = cut_hidden(&m, &table);
        // Taken away where its middle is within the reach of the building (its
        // corners grown round, by arcs of a few segments).
        let along = (body - inner).powi(2) - off * off;
        let stretch = 10.0 + 2.0 * along.sqrt();
        let left = line_length(&cuts.coords[&1]);
        assert!((left - (20.0 - stretch)).abs() < 0.01, "{left}");
        assert_eq!(cuts.beside.len(), 1);
        let beside = &cuts.beside[0];
        assert_eq!(beside.object, 1);
        assert_eq!(table.get(beside.area).unwrap().code, "501.5");
        assert_eq!(table.get(beside.edge).unwrap().code, "501.1");
        // Its infill out of the building: from the building's edge to `body`
        // past its middle, and past the building's corners (`along` each side)
        // all of it, `body` on both sides of its middle.
        let area = beside.shape.unsigned_area();
        let expected = stretch * (body + off) + 2.0 * along.sqrt() * (body - off);
        assert!((area - expected).abs() < 0.01, "{area} {expected}");
        // One side, the outer one, along the stretch: the inner one is in the
        // building.
        let edge = table.get(beside.edge).unwrap().width / 2.0;
        assert_eq!(beside.sides.0.len(), 1, "{:?}", beside.sides);
        let side = &beside.sides.0[0];
        assert!(
            side.points()
                .all(|p| (p.y() - (-off - body - edge)).abs() < 1e-6),
            "{side:?}"
        );
        let length: f64 = side
            .lines()
            .map(|l| (l.end.x - l.start.x).hypot(l.end.y - l.start.y))
            .sum();
        assert!((length - stretch).abs() < 0.01, "{length}");
        // Stored as a paved area and its edge, with a warning saying so.
        let adapted = crate::mot_adapt::adapt(&m, &table);
        let codes: Vec<&str> = adapted
            .extras
            .iter()
            .map(|(_, id)| table.get(*id).unwrap().code.as_str())
            .collect();
        // First: the test map's line has no outline, so the rest of it is made
        // an area too (mot_adapt's "made an area").
        assert_eq!(codes[..2], ["501.5", "501.1"]);
        assert!(
            adapted
                .warnings
                .iter()
                .any(|w| w.contains("edged by 501.1")),
            "{:?}",
            adapted.warnings
        );
    }

    #[test]
    fn a_path_whose_infill_stops_under_a_buildings_outline_is_left_whole() {
        // Its infill reaches into the building no further than the outline
        // does: nothing of it shows over the building.
        let table = SymbolTable::issprom();
        let (body, inner) = body_and_inner(&table);
        let m = along_a_building(body - inner + 0.01, None);
        let cuts = cut_hidden(&m, &table);
        assert!(cuts.coords.is_empty());
        assert!(cuts.beside.is_empty());
    }

    #[test]
    fn a_path_beside_a_building_is_not_edged_where_the_map_hides_its_outline() {
        // A paved area over the outer side of the path (and not its middle):
        // the map shows no outline there, so the paved area put beside the
        // building gets no edge either.
        let cover = [
            (-5.0, -0.2),
            (15.0, -0.2),
            (15.0, -2.0),
            (-5.0, -2.0),
            (-5.0, -0.2),
        ];
        let m = along_a_building(0.1, Some(&cover));
        let cuts = cut_hidden(&m, &SymbolTable::issprom());
        assert_eq!(cuts.beside.len(), 1);
        assert!(cuts.beside[0].shape.unsigned_area() > 1.0);
        assert!(
            cuts.beside[0].sides.0.is_empty(),
            "{:?}",
            cuts.beside[0].sides
        );
    }
}
