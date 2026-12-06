//! The land a map maps, and the white of its forest it leaves blank.
//!
//! **The land** ([`land`]) is where the map's symbols are, as tight as they are
//! drawn: not the paper's box, not a grid. Every point a symbol reaches is taken
//! (a line's at its width, its ends too; an area's edge; a point symbol's
//! reach), the edges laid out with points no further apart than a quarter of
//! [`REACH_MM`], and the land is every triangle of their Delaunay triangulation
//! whose sides are all at most [`REACH_MM`] of paper long, with the areas
//! themselves, its holes filled. So two symbols closer than that are one land,
//! and the strip between them is in it; further apart, the land goes round
//! each. Along the line a map was cut by (its frame), where its lines and areas
//! end side by side, the land's edge is that line, drawn straight from one end
//! to the next. Texts and the technical symbols (6xx: the north lines run over
//! the whole sheet) are left out, and so is a piece of land smaller than a
//! circle [`REACH_MM`] wide where there is a larger one (a scale bar off the
//! map), unless the map is all such pieces. It is what the map covers in the
//! tiles ([`crate::mot_convert`]).
//!
//! **The white of the forest** ([`fill_forest`]): a map drawn to the standard
//! leaves its forest blank, the white of the paper, which the tiles do not have:
//! a renderer shows through it whatever is under the map. So the blank is filled
//! with the standard's 405 ("Forest"), real areas as a mapper would draw them:
//! the land of the symbols' middles (as the land, but of the lines and the
//! points where they are, not as wide as they are drawn: a path or a boulder on
//! its own encloses nothing), less every area with a plain fill and every symbol
//! showing a colour the forest's white would hide (the stripes of undergrowth,
//! the dots of open land with scattered trees: the standard draws its white
//! over them). Lines and point symbols of colours above the white lie over the
//! forest, and the patterns of areas such as a marsh's lines or stony ground's
//! dots too. A sliver between two areas that were drawn not quite touching is
//! left out (thinner than [`THINNEST_MM`]), and the forest follows the curves of
//! the areas round it, as an area cut by another does ([`crate::mot_cut`]). The
//! forest a map draws already is not of that land, and covers it: an extract
//! sent back with the forest an import made has the same land as then, and gets
//! none more (a piece thinner than [`SEAM_MM`] along it is the seam of its
//! curves).

use std::collections::HashSet;

use geo::algorithm::bool_ops::FillRule;
use geo::algorithm::buffer::{BufferStyle, LineCap};
use geo::orient::{Direction, Orient};
use geo::{Area, BooleanOps, Buffer, Coord as GeoCoord, LineString, MultiPolygon, Polygon};
use spade::{DelaunayTriangulation, Point2, Triangulation};

use crate::geometry::flatten;
use crate::map::{CoordList, Map, Object, ObjectKind, PathObject, PointSymbol, Symbol};
use crate::mot_adapt::Adapted;
use crate::mot_cut::{area_shape, curved_area_coords, Curves};
use crate::mot_symbols::{SymbolEntry, SymbolKind, SymbolTable};

/// How far apart, in mm of paper, two symbols can be and still be one land.
pub const REACH_MM: f64 = 10.0;
/// The code of the standard's symbol of the forest's white.
pub const FOREST: &str = "405";
/// How far apart the points laid out along an edge are, at most: an edge
/// longer than [`REACH_MM`] would leave the land at its middle.
const SPACING_MM: f64 = REACH_MM / 4.0;
/// The points are taken on a grid this fine (mm): two closer are one.
const SNAP_MM: f64 = 0.005;
/// The thinnest piece of forest kept, as twice its area over its perimeter
/// (mm): a sliver between two areas drawn not quite touching is not one.
pub const THINNEST_MM: f64 = 0.1;
/// How far from a line, in mm of paper, the points the land is made of may be
/// ([`thinned`]).
const THIN_MM: f64 = 0.05;
/// A piece thinner than this (as [`THINNEST_MM`]) along the forest a map draws
/// already is the seam between that forest's curves and what is next to it (an
/// extract sent back with the forest an import made), not forest left blank.
const SEAM_MM: f64 = 1.0;
/// The smallest piece of forest kept, in mm².
const LEAST_MM2: f64 = 0.01;

/// An object as it is stored: the object, its coordinates (adapted where they
/// were), and the id of its symbol in the table.
struct Stored<'a> {
    object: &'a Object,
    coords: &'a CoordList,
    entry: &'a SymbolEntry,
    /// The map's symbol it is drawn with.
    symbol: &'a Symbol,
}

/// The objects `map` stores in `table`'s symbols, adapted as `adapted` says,
/// with those made for them: what [`crate::mot_convert`] stores, texts aside.
fn stored<'a>(map: &'a Map, table: &'a SymbolTable, adapted: &'a Adapted) -> Vec<Stored<'a>> {
    let mapped: Vec<Option<u16>> = map
        .symbols
        .iter()
        .map(|s| {
            s.is_visible()
                .then(|| table.closest(s, map))
                .flatten()
                .map(|(id, _)| id)
        })
        .collect();
    let own = map.objects.iter().enumerate().filter_map(|(i, object)| {
        let s = object.symbol_index?;
        let id = mapped[s]?;
        Some((object, adapted.coords.get(&i).unwrap_or(&object.coords), id))
    });
    let made = adapted
        .extras
        .iter()
        .map(|(object, id)| (object, &object.coords, *id));
    own.chain(made)
        .filter_map(|(object, coords, id)| {
            if matches!(object.kind, ObjectKind::Text(_)) || coords.is_empty() {
                return None;
            }
            let symbol = map.symbols.get(object.symbol_index?)?;
            if !symbol.is_visible() {
                return None;
            }
            Some(Stored {
                object,
                coords,
                entry: table.get(id)?,
                symbol,
            })
        })
        .collect()
}

/// The land `map` maps, in mm of paper, stored in `table`'s symbols as
/// `adapted` has them: see the module's documentation. Its polygons have no
/// holes; empty for a map with nothing on it.
pub fn land(map: &Map, table: &SymbolTable, adapted: &Adapted) -> MultiPolygon {
    land_of(map, table, adapted, true)
}

/// The land of `map`'s symbols, as [`land`] works it out, with the width they are
/// drawn at (`drawn`), or of their middles only: the lines' and the points'
/// where they are, the areas whole. The forest is filled on the second: a path or
/// a boulder on its own leaves no blank, the white between two paths is one.
fn land_of(map: &Map, table: &SymbolTable, adapted: &Adapted, drawn: bool) -> MultiPolygon {
    let mut points = Vec::new();
    // The areas are land wholly: a field wider than the reach has no points
    // inside it.
    let mut areas = Vec::new();
    for s in stored(map, table, adapted) {
        if s.entry.code.starts_with('6') || s.entry.kind == SymbolKind::Text {
            continue;
        }
        // The forest's own land is of the other symbols: an extract sent back with
        // the forest an import made has the land it had then, not one its curves
        // reach past.
        if !drawn && s.entry.code == FOREST {
            continue;
        }
        reach_of(&s, drawn, &mut points);
        if s.entry.kind == SymbolKind::Area && matches!(s.object.kind, ObjectKind::Path(_)) {
            areas.extend(area_shape(s.coords).0);
        }
    }
    let mut pieces = triangles(points, REACH_MM);
    pieces.extend(areas);
    whole(pieces, REACH_MM)
}

/// The points `s` reaches on the paper, added to `out`: with its width where it
/// is `drawn`, else its middle only.
fn reach_of(s: &Stored, drawn: bool, out: &mut Vec<[f64; 2]>) {
    match s.object.kind {
        ObjectKind::Point => {
            let Some(c) = s.coords.first() else { return };
            out.push([c.x, c.y]);
            let r = match s.symbol {
                Symbol::Point(p) if drawn => point_radius(p),
                _ => 0.0,
            };
            if r > 0.0 {
                for k in 0..8 {
                    let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
                    out.push([c.x + r * a.cos(), c.y + r * a.sin()]);
                }
            }
        }
        ObjectKind::Path(_) => {
            // The standard's width: what the tiles are drawn with.
            let half = if drawn { s.entry.footprint } else { 0.0 };
            for part in flatten(s.coords) {
                let p = &thinned(&part.points, THIN_MM);
                if p.is_empty() {
                    continue;
                }
                out.push([p[0].x, p[0].y]);
                for w in p.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    let (dx, dy) = (b.x - a.x, b.y - a.y);
                    let len = dx.hypot(dy);
                    if len == 0.0 {
                        continue;
                    }
                    let (ux, uy) = (dx / len, dy / len);
                    let n = (len / SPACING_MM).ceil().max(1.0);
                    for k in 1..=(n as usize) {
                        let f = k as f64 / n;
                        let (x, y) = (a.x + dx * f, a.y + dy * f);
                        out.push([x, y]);
                        if half > 0.0 {
                            out.push([x - uy * half, y + ux * half]);
                            out.push([x + uy * half, y - ux * half]);
                            if k == 1 {
                                let (x0, y0) = (a.x, a.y);
                                out.push([x0 - uy * half, y0 + ux * half]);
                                out.push([x0 + uy * half, y0 - ux * half]);
                            }
                        }
                    }
                }
                // The ends of a line, as far as its width reaches past them.
                if half > 0.0 && !part.closed && p.len() >= 2 {
                    for (end, next) in [(p[0], p[1]), (p[p.len() - 1], p[p.len() - 2])] {
                        let (dx, dy) = (end.x - next.x, end.y - next.y);
                        let len = dx.hypot(dy);
                        if len > 0.0 {
                            out.push([end.x + dx / len * half, end.y + dy / len * half]);
                        }
                    }
                }
            }
        }
        ObjectKind::Text(_) => {}
    }
}

/// `points` followed to `t` (Douglas–Peucker): the ends kept, and every point
/// of the polyline within `t` of the one returned. A curve flattened into
/// hundreds of points is a few, as far as the land goes.
fn thinned(points: &[crate::map::Point], t: f64) -> Vec<crate::map::Point> {
    let n = points.len();
    if n <= 2 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (p, q) = (points[a], points[b]);
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let len2 = dx * dx + dy * dy;
        let mut far = (0.0, a);
        for (i, r) in points.iter().enumerate().take(b).skip(a + 1) {
            let k = if len2 == 0.0 {
                0.0
            } else {
                (((r.x - p.x) * dx + (r.y - p.y) * dy) / len2).clamp(0.0, 1.0)
            };
            let d = (r.x - p.x - k * dx).hypot(r.y - p.y - k * dy);
            if d > far.0 {
                far = (d, i);
            }
        }
        if far.0 > t {
            keep[far.1] = true;
            stack.push((a, far.1));
            stack.push((far.1, b));
        }
    }
    points
        .iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(*p))
        .collect()
}

/// How far a point symbol reaches from where it stands, in mm, whichever way it
/// is turned.
fn point_radius(point: &PointSymbol) -> f64 {
    let mut r: f64 = 0.0;
    if point.inner_color >= 0 || point.outer_color >= 0 {
        r = r.max(point.inner_radius + point.outer_width);
    }
    for element in &point.elements {
        let grow = match &element.symbol {
            Symbol::Line(l) => l.line_width / 2.0,
            Symbol::Point(p) => point_radius(p),
            _ => 0.0,
        };
        for c in element.object.coords.iter() {
            r = r.max(c.x.hypot(c.y) + grow);
        }
    }
    r
}

/// The land of `points` alone (see the module's documentation): every triangle
/// of their Delaunay triangulation with no side longer than `reach`, put
/// together, holes filled, the pieces smaller than a circle `reach` wide left
/// out where there is a larger one.
pub fn hull(points: &[[f64; 2]], reach: f64) -> MultiPolygon {
    whole(triangles(points.to_vec(), reach), reach)
}

/// The triangles of `points`' Delaunay triangulation with no side longer than
/// `reach`, put together: the outer rings of what they cover, its holes left
/// out. A map of millions of points is triangulated a tile at a time
/// ([`TILE_POINTS`]): a triangle kept is no wider than `reach`, so the points
/// within twice that of a tile are all its triangles need; each tile keeps
/// those whose middle is in it, and the rings of next tiles meet along the
/// sides of the same triangles. A triangle with a corner in a tile is that
/// tile's too: where two tiles split four points on a circle the other way
/// round, they overlap rather than leave a gap.
fn triangles(mut points: Vec<[f64; 2]>, reach: f64) -> Vec<Polygon> {
    points.retain(|p| p[0].is_finite() && p[1].is_finite());
    let Some(first) = points.first() else {
        return Vec::new();
    };
    let mut core = [first[0], first[1], first[0], first[1]];
    for p in &points {
        core = [
            core[0].min(p[0]),
            core[1].min(p[1]),
            core[2].max(p[0]),
            core[3].max(p[1]),
        ];
    }
    // Past the last point, as a tile holds its west and south sides only.
    core[2] += 1.0;
    core[3] += 1.0;
    let mut rings = Vec::new();
    tiled(points, core, reach, TILE_POINTS, &mut rings);
    rings
}

/// The points one triangulation takes at most ([`triangles`]).
const TILE_POINTS: usize = 400_000;

/// The rings of the triangles kept whose middle or a corner is in `core` (west, south,
/// east, north), of `points` (those within twice `reach` of it), added to
/// `out`: at once, or a quarter of `core` at a time where they are more than
/// `most`.
fn tiled(points: Vec<[f64; 2]>, core: [f64; 4], reach: f64, most: usize, out: &mut Vec<Polygon>) {
    let margin = 2.0 * reach;
    let [w, s, e, n] = core;
    if points.len() <= most || (e - w).min(n - s) < 4.0 * margin {
        out.extend(triangles_in(&points, reach, core));
        return;
    }
    let (mx, my) = ((w + e) / 2.0, (s + n) / 2.0);
    for q in [
        [w, s, mx, my],
        [mx, s, e, my],
        [w, my, mx, n],
        [mx, my, e, n],
    ] {
        let near = |p: &&[f64; 2]| {
            p[0] >= q[0] - margin
                && p[0] < q[2] + margin
                && p[1] >= q[1] - margin
                && p[1] < q[3] + margin
        };
        tiled(
            points.iter().filter(near).copied().collect(),
            q,
            reach,
            most,
            out,
        );
    }
}

/// [`triangles`] of `points`, those whose middle or a corner is in `core` only.
fn triangles_in(points: &[[f64; 2]], reach: f64, core: [f64; 4]) -> Vec<Polygon> {
    let mut seen = HashSet::new();
    let vertices: Vec<Point2<f64>> = points
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .filter(|p| {
            seen.insert((
                (p[0] / SNAP_MM).round() as i64,
                (p[1] / SNAP_MM).round() as i64,
            ))
        })
        .map(|p| Point2::new(p[0], p[1]))
        .collect();
    let Ok(t) = DelaunayTriangulation::<Point2<f64>>::bulk_load(vertices) else {
        return Vec::new();
    };
    let reach2 = reach * reach;
    let mut kept = vec![false; t.num_all_faces()];
    for face in t.inner_faces() {
        let inside =
            |c: Point2<f64>| c.x >= core[0] && c.y >= core[1] && c.x < core[2] && c.y < core[3];
        kept[face.fix().index()] = (inside(face.center())
            || face.positions().into_iter().any(inside))
            && face.adjacent_edges().iter().all(|e| e.length_2() <= reach2);
    }
    let is_kept = |f: Option<usize>| f.is_some_and(|i| kept[i]);
    // The edges with a kept triangle on their left and none on their right,
    // walked round: each ring has the land on its left, so an outer edge goes
    // counterclockwise and a hole's clockwise.
    let mut walked = vec![false; t.num_directed_edges()];
    let mut rings: Vec<Polygon> = Vec::new();
    for face in t.inner_faces() {
        if !kept[face.fix().index()] {
            continue;
        }
        for start in face.adjacent_edges() {
            if walked[start.fix().index()]
                || is_kept(start.rev().face().as_inner().map(|f| f.fix().index()))
            {
                continue;
            }
            let mut ring = Vec::new();
            let mut edge = start;
            loop {
                walked[edge.fix().index()] = true;
                let p = edge.from().position();
                ring.push((p.x, p.y));
                // The next edge out of where this one ends with the land on its
                // left only: round that point through the kept triangles.
                let mut next = edge.next();
                while is_kept(next.rev().face().as_inner().map(|f| f.fix().index())) {
                    next = next.rev().next();
                }
                edge = next;
                if edge.fix() == start.fix() || walked[edge.fix().index()] {
                    break;
                }
            }
            if ring.len() >= 3 {
                let polygon = Polygon::new(LineString::from(ring), vec![]);
                if polygon.signed_area() > 0.0 {
                    rings.push(polygon);
                }
            }
        }
    }
    rings
}

/// `pieces` put together, holes filled, the pieces smaller than a circle
/// `reach` wide left out where there is a larger one.
fn whole(pieces: Vec<Polygon>, reach: f64) -> MultiPolygon {
    let union = |pieces: Vec<Polygon>| {
        MultiPolygon::new(
            pieces
                .into_iter()
                .map(|p| p.orient(Direction::Default))
                .collect(),
        )
        .union_with_fill_rule(&MultiPolygon::new(vec![]), FillRule::NonZero)
    };
    // Twice: a piece inside another's hole is in it once the hole is filled.
    let filled = |shape: MultiPolygon| -> Vec<Polygon> {
        shape
            .0
            .into_iter()
            .map(|p| Polygon::new(p.exterior().clone(), vec![]))
            .collect()
    };
    let mut land = filled(union(filled(union(pieces))));
    let speck = std::f64::consts::PI * (reach / 2.0).powi(2);
    if land.iter().any(|p| p.unsigned_area() >= speck) {
        land.retain(|p| p.unsigned_area() >= speck);
    }
    MultiPolygon::new(land)
}

/// Whether `piece` touches any of `drawn` (within a hundredth of a mm).
fn touches(piece: &Polygon, drawn: &[Polygon]) -> bool {
    use geo::{BoundingRect, Distance, Euclidean};
    let Some(b) = piece.bounding_rect() else {
        return false;
    };
    let near = 0.01;
    drawn.iter().any(|f| {
        f.bounding_rect().is_some_and(|r| {
            r.min().x <= b.max().x + near
                && r.max().x >= b.min().x - near
                && r.min().y <= b.max().y + near
                && r.max().y >= b.min().y - near
        }) && Euclidean.distance(piece, f) <= near
    })
}

/// Adds to `adapted`'s objects the white of the forest `map` leaves blank (see
/// the module's documentation), as areas of the standard's [`FOREST`], and
/// returns how many. Nothing where the standard has no such symbol or the map no
/// plain area symbol to make them of.
pub fn fill_forest(map: &Map, table: &SymbolTable, adapted: &mut Adapted) -> usize {
    let Some(forest) = table.id_of(FOREST) else {
        return 0;
    };
    let Some(white) = table.get(forest).and_then(|e| e.fill) else {
        return 0;
    };
    // The map's symbol the areas are made for: its own forest, or any plain
    // area (they are stored as the standard's forest whatever it is).
    let plain = |s: &Symbol| matches!(s, Symbol::Area(a) if a.patterns.is_empty() && a.color >= 0);
    let own = map.symbols.iter().position(|s| {
        s.is_visible() && plain(s) && table.closest(s, map).is_some_and(|(id, _)| id == forest)
    });
    let Some(symbol) = own.or_else(|| map.symbols.iter().position(|s| s.is_visible() && plain(s)))
    else {
        return 0;
    };
    let land = land_of(map, table, adapted, false);
    if land.0.is_empty() {
        return 0;
    }

    let mut covered: Vec<Polygon> = Vec::new();
    let mut sources: Vec<&CoordList> = Vec::new();
    // The forest drawn already.
    let mut drawn: Vec<Polygon> = Vec::new();
    let all = stored(map, table, adapted);
    for s in &all {
        let ObjectKind::Path(_) = s.object.kind else {
            continue;
        };
        let hides = s.entry.bottom.is_some_and(|b| b > white);
        if s.entry.kind == SymbolKind::Area {
            if s.entry.code == FOREST {
                drawn.extend(area_shape(s.coords).0);
            }
            if s.entry.fill.is_some() || hides {
                covered.extend(
                    area_shape(s.coords)
                        .0
                        .into_iter()
                        .map(|p| p.orient(Direction::Default)),
                );
                sources.push(s.coords);
            }
        } else if hides && s.entry.footprint > 0.0 {
            let style = BufferStyle::new(s.entry.footprint).line_cap(LineCap::Butt);
            for part in flatten(s.coords) {
                if part.points.len() < 2 {
                    continue;
                }
                let line = LineString::from(
                    part.points
                        .iter()
                        .map(|p| GeoCoord { x: p.x, y: p.y })
                        .collect::<Vec<_>>(),
                );
                covered.extend(
                    line.buffer_with_style(style.clone())
                        .0
                        .into_iter()
                        .map(|p| p.orient(Direction::Default)),
                );
            }
        }
    }
    let covered = MultiPolygon::new(covered)
        .union_with_fill_rule(&MultiPolygon::new(vec![]), FillRule::NonZero);
    let blank = land.difference(&covered);
    let curves = Curves::of(&sources);
    let mut made = 0;
    for polygon in blank.0 {
        let area = polygon.unsigned_area();
        let perimeter: f64 = std::iter::once(polygon.exterior())
            .chain(polygon.interiors())
            .map(|r| {
                r.0.windows(2)
                    .map(|w| (w[1] - w[0]).x.hypot((w[1] - w[0]).y))
                    .sum::<f64>()
            })
            .sum();
        let thick = if perimeter > 0.0 {
            2.0 * area / perimeter
        } else {
            0.0
        };
        if area < LEAST_MM2 || thick < THINNEST_MM || (thick < SEAM_MM && touches(&polygon, &drawn))
        {
            continue;
        }
        let coords = curved_area_coords(&MultiPolygon::new(vec![polygon]), &curves);
        if coords.is_empty() {
            continue;
        }
        let mut object = Object::new(ObjectKind::Path(PathObject::default()));
        object.symbol_id = map.symbol_ids.get(symbol).copied().unwrap_or(-1);
        object.symbol_index = Some(symbol);
        object.coords = coords;
        adapted.extras.push((object, forest));
        made += 1;
    }
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points every `step` along the sides of a `w` by `h` box at `(x, y)`, and
    /// of the box 0.5 mm inside it: a frame drawn 0.5 mm wide.
    fn box_points(x: f64, y: f64, w: f64, h: f64, step: f64) -> Vec<[f64; 2]> {
        let mut out = sides(x, y, w, h, step);
        out.extend(sides(x + 0.5, y + 0.5, w - 1.0, h - 1.0, step));
        out
    }

    fn sides(x: f64, y: f64, w: f64, h: f64, step: f64) -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        let (nx, ny) = ((w / step) as usize, (h / step) as usize);
        for i in 0..=nx {
            let px = x + w * i as f64 / nx as f64;
            out.push([px, y]);
            out.push([px, y + h]);
        }
        for j in 0..=ny {
            let py = y + h * j as f64 / ny as f64;
            out.push([x, py]);
            out.push([x + w, py]);
        }
        out
    }

    #[test]
    fn a_land_triangulated_a_tile_at_a_time_is_the_land_at_once() {
        // Frames and lines 3 mm apart over 400 by 300 mm, with gaps wider and
        // narrower than the reach between them.
        let mut points = Vec::new();
        for i in 0..40 {
            for j in 0..12 {
                let (x, y) = (f64::from(i) * 10.0, f64::from(j) * 25.0);
                if (i + j) % 7 != 0 {
                    points.extend(box_points(
                        x,
                        y,
                        8.0 + f64::from(i % 3),
                        12.0 + f64::from(j % 4) * 3.0,
                        3.0,
                    ));
                }
            }
        }
        let core = [-1.0, -1.0, 500.0, 400.0];
        let rings = |most: usize| {
            let mut out = Vec::new();
            tiled(points.clone(), core, REACH_MM, most, &mut out);
            out
        };
        let (whole_once, tiles) = (
            whole(rings(usize::MAX), REACH_MM),
            whole(rings(500), REACH_MM),
        );
        let (a, b) = (whole_once.unsigned_area(), tiles.unsigned_area());
        assert!(a > 50_000.0, "{a}");
        assert!((a - b).abs() < 1e-6 * a, "{a} at once, {b} in tiles");
        assert!(whole_once.difference(&tiles).unsigned_area() < 1e-6 * a);
    }

    #[test]
    fn the_land_of_a_frame_is_the_frame_its_hole_filled() {
        let land = hull(&box_points(0.0, 0.0, 100.0, 60.0, 2.0), 10.0);
        assert_eq!(land.0.len(), 1);
        assert!(land.0[0].interiors().is_empty());
        assert!((land.unsigned_area() - 6000.0).abs() < 1e-6);
    }

    #[test]
    fn two_maps_further_apart_than_the_reach_are_two_lands() {
        let mut points = box_points(0.0, 0.0, 50.0, 50.0, 2.0);
        points.extend(box_points(70.0, 0.0, 50.0, 50.0, 2.0));
        let land = hull(&points, 10.0);
        assert_eq!(land.0.len(), 2);
        assert!((land.unsigned_area() - 5000.0).abs() < 1e-6);
    }

    #[test]
    fn a_gap_narrower_than_the_reach_is_bridged_straight() {
        let mut points = box_points(0.0, 0.0, 50.0, 50.0, 2.0);
        points.extend(box_points(58.0, 0.0, 50.0, 50.0, 2.0));
        let land = hull(&points, 10.0);
        assert_eq!(land.0.len(), 1);
        // The 8 mm between them, along all 50 mm.
        assert!((land.unsigned_area() - (108.0 * 50.0)).abs() < 1e-6);
    }

    #[test]
    fn a_speck_off_the_land_is_left_out_unless_all_are_specks() {
        let mut points = box_points(0.0, 0.0, 50.0, 50.0, 2.0);
        points.extend(box_points(80.0, 80.0, 2.0, 2.0, 1.0));
        assert_eq!(hull(&points, 10.0).0.len(), 1);
        let specks = hull(&box_points(80.0, 80.0, 2.0, 2.0, 1.0), 10.0);
        assert_eq!(specks.0.len(), 1);
    }
}

#[cfg(test)]
mod symbols {
    use crate::mot_symbols::SymbolTable;

    /// Whether the forest's white, drawn over an area of `code`, would hide some
    /// of it.
    fn hidden(table: &SymbolTable, code: &str) -> bool {
        let white = table
            .get(table.id_of(super::FOREST).unwrap())
            .unwrap()
            .fill
            .unwrap();
        let entry = table.get(table.id_of(code).unwrap()).unwrap();
        entry.bottom.is_some_and(|b| b > white)
    }

    #[test]
    fn the_forest_goes_under_a_marsh_and_stony_ground_and_not_under_undergrowth() {
        for table in [SymbolTable::isom(), SymbolTable::issprom()] {
            for code in ["407", "409"] {
                assert!(hidden(&table, code), "{} {code}", table.standard);
            }
            for code in ["308", "210", "113"] {
                assert!(!hidden(&table, code), "{} {code}", table.standard);
            }
        }
    }
}
