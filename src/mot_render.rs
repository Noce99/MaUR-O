//! Drawing MOT tiles with the crate's own renderer.
//!
//! A tile holds objects and the ids of their symbols; what a symbol looks like is
//! in the layer's symbol set, which this module takes from the reference map of the
//! layer's standard that the crate ships. A tile is turned back into a [`Map`] — its objects, in
//! millimetres on a paper at the scale asked for — and the renderer that draws
//! `.omap` files draws it, so a tile looks as Mapper draws the map.
//!
//! A tile has ground coordinates and a symbol set has paper millimetres, so
//! the scale joins them: the same tile at 1:4000 or 1:15000 is the same objects
//! with symbols a different size on the ground. A symbol set is drawn true to
//! the ground only at its own scale, the one its reference map is drawn at
//! ([`TileRenderer::symbol_scale`]: 1:10000 for ISOM, whose 1:15000 maps have
//! symbols two thirds that size on paper and so the same on the ground, and
//! 1:4000 for ISSprOM); [`TileRenderer::render`] takes the scale, so another
//! is possible but draws the symbols bigger or smaller than the maps did. A
//! Mercator meter is longer than a ground meter by about `1 / cos(latitude)`,
//! a little more north-south than east-west
//! ([`crate::mot::ground_per_mercator`]), taken at the
//! middle of the tile holding the data: every view of one tile is then on one
//! paper, and a fill pattern's elements (laid out on the paper) fall in the
//! same places in each, not a little apart across the edges between views.
//!
//! Every fill pattern is laid out on the world's lattice ([`crate::mot_lattice`]):
//! square to the UTM grid's north, or turned from it as far as the tile says the
//! mapper turned it, from the point of the lattice nearest the middle of the view
//! (within the object). Areas of one symbol from two maps side by side then
//! continue into each other. The north lines (601.x) are the exception: they are
//! laid out from the origin the tile keeps for them, turned as their map is, and
//! [`TileRenderer::hide_north_lines`] leaves them out. So is an area whose tile says
//! its pattern is its own ([`crate::mot::Pattern::own`]): laid out as its map laid
//! it out, or as a mapper moved and turned it.
//!
//! Any tile of the pyramid can be drawn from the tile of a coarser or finer level
//! that holds its ground: [`TileRenderer::render`] takes the tile with the data
//! and the tile to draw, which may be a part of it (a view finer than the finest
//! level is that level, overzoomed).
//!
//! A line whose symbol lays dashes or symbols out along the whole of it is in
//! the tile whole, not cut ([`crate::mot_symbols::SymbolEntry::whole`]), because
//! how Mapper spaces them depends on the length of the line: drawn from a piece
//! they would not meet the neighbouring tile's. A symbol which shows at least
//! one dot or tag along a line shows it once per line, not once per section
//! between dash points as Mapper does ([`Renderer::for_tiles`]): the dash
//! points a mapper put to keep a short piece of a line bare are kept.

use std::collections::HashMap;

use tiny_skia::{
    BlendMode, FillRule, Mask, Paint, PathBuilder, Pixmap, PixmapPaint, Stroke, Transform,
};

use crate::geometry::Rect;
use crate::map::{Coord, Map, Object, ObjectKind, PathObject, Point, Symbol, TextObject};
use crate::mot::{
    ground_per_mercator, lat_lon, node_flag, Shape, Tile, TileId, TileObject, COVERAGE_SYMBOL,
};
use crate::mot_convert::fill_patterns;
use crate::mot_lattice::{anchor, grid_turn, keeps_its_map};
use crate::mot_symbols::{SymbolTable, Widener};
use crate::renderer::Renderer;
use crate::xml_reader::read_xml_map_str;

/// How far past the window, in millimetres of paper, an object may reach and
/// still be drawn into it: the widest symbols are a few millimetres.
const REACH_MM: f64 = 10.0;

/// How the areas maps cover, which a tile holds as objects of the
/// [`COVERAGE_SYMBOL`], are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageStyle {
    /// Not drawn.
    None,
    /// As an outline only: the edge of what a map covers, over the map.
    Outline,
    /// As a tinted area with an outline: where there are no objects to draw,
    /// at the zooms too coarse for them, this is all that says a map is there.
    Filled,
}

/// Draws tiles. It keeps the symbol set and one map to put each tile's objects
/// in, so it is made once and used for as many tiles as there are; it is not
/// shared between threads, each of which makes its own.
pub struct TileRenderer {
    template: Map,
    /// For each id of the symbol table, its symbol's index in the template.
    symbol_index: Vec<Option<usize>>,
    /// The scale the symbol set is drawn at in its reference map.
    symbol_scale: f64,
    /// For each symbol of the template, whether its patterns keep their map's
    /// lattice (the north lines), not the world's.
    own_lattice: Vec<bool>,
    /// Whether the north lines are left out.
    hide_north_lines: bool,
    /// For each id of the symbol table drawn at each object's own width (a
    /// stairway), what draws it at another.
    wideners: Vec<Option<Widener>>,
    /// The symbols of the template drawn at an object's width, by the table's id
    /// and the width: added to the template the first time one is drawn.
    widened: HashMap<(u16, u32), Option<usize>>,
}

/// Where a tile is drawn: what [`TileRenderer::object`] needs to lay the patterns
/// out on the world's lattice.
struct Place {
    /// The data tile's west and north edges, in Mercator meters.
    west: f64,
    north: f64,
    /// Meters of Mercator per unit of the tile.
    grid_m: f64,
    /// Millimetres of paper per Mercator meter, east-west and north-south.
    per_meter: (f64, f64),
    /// The scale drawn at.
    scale: f64,
    /// The middle of the view, in Mercator meters.
    middle: (f64, f64),
}

impl TileRenderer {
    /// A renderer for the symbols of `table`, drawn as its reference map draws them.
    pub fn new(table: &SymbolTable) -> TileRenderer {
        let (mut template, _) =
            read_xml_map_str(table.reference()).expect("the shipped symbol sets are well-formed");
        template.objects.clear();
        // Every pattern turned with the map and laid out from the object's
        // pattern origin (see the module's doc).
        fn turn_with_the_map(symbols: &mut [Symbol]) {
            for symbol in symbols {
                match symbol {
                    Symbol::Area(a) => a.patterns.iter_mut().for_each(|p| p.rotatable = true),
                    Symbol::Combined(c) => turn_with_the_map(&mut c.owned_parts),
                    _ => {}
                }
            }
        }
        turn_with_the_map(&mut template.symbols);
        // And every point: a tile stores a point's rotation with its paper's
        // turn in it, and only that for a symbol which does not turn
        // (`mot_convert`), so drawn as stored it is up its paper, as on the map.
        for symbol in &mut template.symbols {
            if let Symbol::Point(p) = symbol {
                p.is_rotatable = true;
            }
        }
        let symbol_scale = f64::from(template.scale_denominator);
        let symbol_index = (0..table.len() as u16)
            .map(|id| {
                let code = &table.get(id)?.code;
                template
                    .symbols
                    .iter()
                    .position(|s| s.code() == code && !s.is_helper_symbol())
            })
            .collect();
        let own_lattice = template
            .symbols
            .iter()
            .map(|s| keeps_its_map(s.code()))
            .collect();
        let wideners = (0..table.len() as u16)
            .map(|id| table.widener(id))
            .collect();
        TileRenderer {
            template,
            symbol_index,
            symbol_scale,
            own_lattice,
            hide_north_lines: false,
            wideners,
            widened: HashMap::new(),
        }
    }

    /// Leaves the north lines (601.x) out, or draws them again: they are the
    /// map's own, turned to its magnetic north and spaced from its own origin, and
    /// where maps meet they do not continue into each other.
    pub fn hide_north_lines(&mut self, hide: bool) {
        self.hide_north_lines = hide;
    }

    /// The scale (its denominator) at which the symbols are as big on the ground
    /// as on the maps drawn to the standard: the one the symbol set's reference
    /// map is drawn at. What to give [`TileRenderer::render`] for a tile to look
    /// as the maps it came from.
    pub fn symbol_scale(&self) -> f64 {
        self.symbol_scale
    }

    /// `view`, drawn at 1:`scale` into a square of `pixels` pixels, from the
    /// objects of `tile`, which is the tile `data`. At a `scale` other than
    /// [`TileRenderer::symbol_scale`] the symbols are bigger or smaller on the
    /// ground than on the maps. `view` is `data` or a part of
    /// it, a tile of a finer zoom inside it. Transparent where nothing is drawn.
    ///
    /// An error where `view` is not inside `data` or the image cannot be made.
    pub fn render(
        &mut self,
        data: TileId,
        tile: &Tile,
        view: TileId,
        scale: f64,
        pixels: u32,
        coverage: CoverageStyle,
    ) -> Result<Pixmap, String> {
        self.render_with_margin(data, tile, view, scale, pixels, 0, coverage)
    }

    /// [`TileRenderer::render`] with a border of `margin` pixels of the map
    /// around the view on every side: a square of `pixels + 2 * margin`, the
    /// view's own `pixels` in the middle of it exactly as `render` draws them,
    /// the border what the neighbouring views draw along their edges, as far as
    /// the tile holds objects beyond its own box (its buffer). For the screen
    /// to filter a tile's edge with its neighbour's colours, not the end of a
    /// picture.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_margin(
        &mut self,
        data: TileId,
        tile: &Tile,
        view: TileId,
        scale: f64,
        pixels: u32,
        margin: u32,
        coverage: CoverageStyle,
    ) -> Result<Pixmap, String> {
        if view.z < data.z
            || view.z > 30
            || (view.x >> (view.z - data.z)) != data.x
            || (view.y >> (view.z - data.z)) != data.y
        {
            return Err(format!("tile {view:?} is not in {data:?}"));
        }
        if scale.is_nan() || scale < 1.0 || pixels == 0 {
            return Err("the scale and the size must be positive".into());
        }
        let (view_west, view_north) = view.origin();
        let (data_west, data_north) = data.origin();
        let view_size = TileId::size(view.z);
        // The data tile's latitude, not the view's: the same paper for every view
        // of the tile, or a pattern's elements would move from view to view.
        let data_size = TileId::size(data.z);
        let (lat, _) = lat_lon(data_west + data_size / 2.0, data_north - data_size / 2.0);
        // Millimetres of paper per Mercator meter, and per unit of this tile.
        // East-west and north-south: the paper is the ground's, and Mercator
        // stretches the two a little differently.
        let (gx, gy) = ground_per_mercator(lat);
        let per_meter = (gx * 1000.0 / scale, gy * 1000.0 / scale);
        let grid_m = f64::from(tile.grid_cm) / 100.0;
        let per_unit = (grid_m * per_meter.0, grid_m * per_meter.1);
        // The window to draw, in paper millimetres from the data tile's corner.
        let window = Rect::new(
            (view_west - data_west) * per_meter.0,
            (data_north - view_north) * per_meter.1,
            view_size * per_meter.0,
            view_size * per_meter.1,
        );
        // The border, in paper millimetres, at the view's own pixels per
        // millimetre: the view's pixels fall where they do without it.
        let ppm = (
            f64::from(pixels) / window.width(),
            f64::from(pixels) / window.height(),
        );
        let (mx, my) = (f64::from(margin) / ppm.0, f64::from(margin) / ppm.1);
        let window = window.adjusted(-mx, -my, mx, my);
        let near = window.adjusted(-REACH_MM, -REACH_MM, REACH_MM, REACH_MM);
        let place = Place {
            west: data_west,
            north: data_north,
            grid_m: f64::from(tile.grid_cm) / 100.0,
            per_meter,
            scale,
            middle: (view_west + view_size / 2.0, view_north - view_size / 2.0),
        };

        self.template.scale_denominator = scale.round().clamp(1.0, f64::from(i32::MAX)) as i32;
        let mut objects = Vec::new();
        // The same window in the tile's own units, to cull objects before the work
        // of building them: a view into a tile which holds thousands.
        let (u0, u1) = (near.left() / per_unit.0, near.right() / per_unit.0);
        let (v0, v1) = (near.top() / per_unit.1, near.bottom() / per_unit.1);
        for o in &tile.objects {
            let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
            for n in &o.nodes {
                (x0, x1) = (x0.min(n.x), x1.max(n.x));
                (y0, y1) = (y0.min(n.y), y1.max(n.y));
            }
            let outside = f64::from(x1) < u0
                || f64::from(x0) > u1
                || f64::from(y1) < v0
                || f64::from(y0) > v1;
            if !outside {
                objects.extend(self.object(o, per_unit, &place, [x0, y0, x1, y1]));
            }
        }
        self.template.objects = objects;

        let side = pixels
            .checked_add(margin.saturating_mul(2))
            .ok_or("cannot make an image that size")?;
        let mut pixmap = Pixmap::new(side, side).ok_or("cannot make an image that size")?;
        let transform = Transform::from_translate(-window.left() as f32, -window.top() as f32)
            .post_concat(Transform::from_scale(ppm.0 as f32, ppm.1 as f32));
        // Built for the window only: a large patterned area (stony ground,
        // say) is laid out where it is seen, not over the whole tile.
        Renderer::for_tiles(&self.template, window).paint_rect(
            &mut pixmap.as_mut(),
            transform,
            Some(window),
            &[],
        );
        self.template.objects.clear();
        if coverage != CoverageStyle::None {
            draw_coverage(
                &mut pixmap,
                tile,
                coverage,
                pixel_map(data, tile, view, pixels, margin),
            );
        }
        Ok(pixmap)
    }

    /// The map's object for a tile's, in paper millimetres; `None` where its
    /// symbol is not in the template, or is left out. `bounds` is the box of its
    /// nodes, in the tile's units (`[x0, y0, x1, y1]`).
    fn object(
        &mut self,
        o: &TileObject,
        per_unit: (f64, f64),
        place: &Place,
        bounds: [i32; 4],
    ) -> Option<Object> {
        let index = (*self.symbol_index.get(usize::from(o.symbol))?)?;
        // An object drawn at a width of its own: its symbol at that width, where
        // the symbol is drawn so (else as it is).
        let index = if o.width == 0 {
            index
        } else {
            self.widened_index(o.symbol, o.width).unwrap_or(index)
        };
        let own_lattice = self.own_lattice[index];
        if own_lattice && self.hide_north_lines {
            return None;
        }
        let point = |x: i32, y: i32| (f64::from(x) * per_unit.0, f64::from(y) * per_unit.1);
        let kind = match &o.shape {
            Shape::Point => ObjectKind::Point,
            Shape::Path(Some(p)) if own_lattice || p.own => {
                let (x, y) = point(p.origin.0, p.origin.1);
                ObjectKind::Path(PathObject {
                    pattern_rotation: p.rotation,
                    pattern_origin: Point::new(x, y),
                })
            }
            Shape::Path(pattern) => {
                let mut patterns = Vec::new();
                fill_patterns(&self.template, &self.template.symbols[index], &mut patterns);
                if patterns.is_empty() || own_lattice {
                    ObjectKind::Path(PathObject::default())
                } else {
                    // Laid out from the point of the world's lattice nearest the
                    // middle of the view, within the object: drawn from that
                    // near, the paper of the tile and the grid agree to far less
                    // than a pixel.
                    let rotation = pattern.as_ref().map_or(0.0, |p| p.rotation);
                    let [x0, y0, x1, y1] = bounds.map(f64::from);
                    let near = (
                        place.middle.0.clamp(
                            place.west + x0 * place.grid_m,
                            place.west + x1 * place.grid_m,
                        ),
                        place.middle.1.clamp(
                            place.north - y1 * place.grid_m,
                            place.north - y0 * place.grid_m,
                        ),
                    );
                    let at = anchor(&patterns, rotation, place.scale, near);
                    ObjectKind::Path(PathObject {
                        pattern_rotation: rotation + grid_turn(at),
                        pattern_origin: Point::new(
                            (at.0 - place.west) * place.per_meter.0,
                            (place.north - at.1) * place.per_meter.1,
                        ),
                    })
                }
            }
            Shape::Text(t) => ObjectKind::Text(TextObject {
                text: t.text.clone(),
                h_align: i32::from(t.h_align),
                v_align: i32::from(t.v_align),
                box_size: t
                    .box_size
                    .map(|(w, h)| (f64::from(w) * per_unit.0, f64::from(h) * per_unit.1)),
            }),
        };
        let mut object = Object::new(kind);
        object.symbol_id = self.template.symbol_ids[index];
        object.symbol_index = Some(index);
        object.rotation = o.rotation;
        let keep = !(node_flag::CLIPPED as u8);
        object.coords = o
            .nodes
            .iter()
            .map(|n| {
                let (x, y) = point(n.x, n.y);
                Coord::new(x, y, i32::from(n.flags & keep))
            })
            .collect();
        if matches!(o.shape, Shape::Path(_)) {
            object.coords = without_cut_borders(&o.nodes, std::mem::take(&mut object.coords));
        }
        Some(object)
    }
}

impl TileRenderer {
    /// The index in the template of the table's `symbol` drawn `width`
    /// micrometres wide, added to it the first time; `None` for a symbol not
    /// drawn at each object's width.
    fn widened_index(&mut self, symbol: u16, width: u32) -> Option<usize> {
        if let Some(&known) = self.widened.get(&(symbol, width)) {
            return known;
        }
        let made = self
            .wideners
            .get(usize::from(symbol))
            .and_then(Option::as_ref)
            .and_then(|w| w.symbol(width))
            .map(|widened| {
                let id = self.template.symbol_ids.iter().copied().max().unwrap_or(-1) + 1;
                self.template.symbols.push(widened);
                self.template.symbol_ids.push(id);
                self.own_lattice.push(false);
                self.template.symbols.len() - 1
            });
        self.widened.insert((symbol, width), made);
        made
    }
}

/// The coordinates `coords` of the tile's path `nodes` with gap points where its
/// closed parts are cut (along the edges leaving a node flagged
/// [`node_flag::CLIPPED`]): an area's border, or a closed line, is not drawn along
/// them, as Mapper leaves a line out between two gap points. A tile's own edges are
/// past what is drawn of it anyway; this is for the cuts made inside it, where two
/// maps meet.
///
/// A part whose cut runs on past its end into its start is begun again where that
/// cut begins: Mapper closes a part ended inside a gap with a straight line back to
/// its start, across it.
fn without_cut_borders(nodes: &[crate::mot::Node], coords: Vec<Coord>) -> Vec<Coord> {
    let ends = node_flag::CLOSE_POINT | node_flag::HOLE_POINT;
    let mut out = Vec::with_capacity(coords.len());
    let mut start = 0;
    for end in 0..nodes.len() {
        let flag = i32::from(nodes[end].flags);
        if flag & node_flag::HOLE_POINT == 0 && end + 1 != nodes.len() {
            continue;
        }
        // One part: start..=end, cut along the edges `cut` (by the node each leaves).
        let mut part: Vec<(Coord, bool)> = (start..=end)
            .map(|i| {
                (
                    coords[i],
                    i32::from(nodes[i].flags) & node_flag::CLIPPED != 0,
                )
            })
            .collect();
        start = end + 1;
        let closed = flag & node_flag::CLOSE_POINT != 0
            && part.len() > 2
            && part[0].0.pos() == part[part.len() - 1].0.pos();
        if !closed || !part.iter().any(|p| p.1) {
            out.extend(part.into_iter().map(|p| p.0));
            continue;
        }
        let edges = segments(&part);
        let cut = |k: usize| edges[k].1 && part[edges[k].0].1;
        // A cut beginning after an edge which is not: there is one unless the whole
        // part is cut.
        if let Some(k) =
            (0..edges.len()).find(|&k| cut(k) && !cut((k + edges.len() - 1) % edges.len()))
        {
            let at = edges[k].0;
            if at != 0 {
                let last = part.len() - 1;
                let close = part[last].0.flags & ends;
                let mut turned: Vec<(Coord, bool)> =
                    part[at..last].iter().chain(&part[..=at]).copied().collect();
                for p in &mut turned {
                    p.0.flags &= !ends;
                }
                turned.last_mut().unwrap().0.flags |= close;
                part = turned;
            }
        }
        let edges = segments(&part);
        let mut run: Option<usize> = None;
        for &(i, straight) in &edges {
            match (straight && part[i].1, run) {
                (true, None) => run = Some(i),
                (false, Some(a)) => {
                    part[a].0.flags |= node_flag::GAP_POINT;
                    part[i].0.flags |= node_flag::GAP_POINT;
                    run = None;
                }
                _ => {}
            }
        }
        if let Some(a) = run {
            let last = part.len() - 1;
            part[a].0.flags |= node_flag::GAP_POINT;
            part[last].0.flags |= node_flag::GAP_POINT;
        }
        out.extend(part.into_iter().map(|p| p.0));
    }
    out
}

/// The segments of a closed part, each as the node it leaves and whether it is
/// straight (a curve's control points are not where one begins).
fn segments(part: &[(Coord, bool)]) -> Vec<(usize, bool)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < part.len() {
        let curve = part[i].0.flags & node_flag::CURVE_START != 0;
        out.push((i, !curve));
        i += if curve { 3 } else { 1 };
    }
    out
}

/// How a node of the tile `data`, in its grid units, falls in the `pixels` square
/// `view` is drawn into, within a border of `margin` pixels.
fn pixel_map(
    data: TileId,
    tile: &Tile,
    view: TileId,
    pixels: u32,
    margin: u32,
) -> impl Fn(i32, i32) -> (f32, f32) {
    let (view_west, view_north) = view.origin();
    let (data_west, data_north) = data.origin();
    let grid_m = f64::from(tile.grid_cm) / 100.0;
    let per_meter = f64::from(pixels) / TileId::size(view.z);
    let (dx, dy) = (view_west - data_west, data_north - view_north);
    let m = f64::from(margin);
    move |x, y| {
        (
            ((f64::from(x) * grid_m - dx) * per_meter + m) as f32,
            ((f64::from(y) * grid_m - dy) * per_meter + m) as f32,
        )
    }
}

/// The area the maps of `tile` cover, as a mask over the `pixels` square `view`
/// is drawn into: what a layer above hides of the layers below it. `None` where
/// the tile has no coverage.
pub fn coverage_mask(data: TileId, tile: &Tile, view: TileId, pixels: u32) -> Option<Mask> {
    coverage_mask_with_margin(data, tile, view, pixels, 0)
}

/// [`coverage_mask`] over the square [`TileRenderer::render_with_margin`] draws
/// with the same `margin`.
pub fn coverage_mask_with_margin(
    data: TileId,
    tile: &Tile,
    view: TileId,
    pixels: u32,
    margin: u32,
) -> Option<Mask> {
    let to_pixel = pixel_map(data, tile, view, pixels, margin);
    let side = pixels.checked_add(margin.checked_mul(2)?)?;
    let mut mask = Mask::new(side, side)?;
    let mut any = false;
    for o in tile.objects.iter().filter(|o| o.symbol == COVERAGE_SYMBOL) {
        if o.nodes.len() < 3 {
            continue;
        }
        let mut path = PathBuilder::new();
        for (i, n) in o.nodes.iter().enumerate() {
            let (x, y) = to_pixel(n.x, n.y);
            if i == 0 {
                path.move_to(x, y);
            } else {
                path.line_to(x, y);
            }
        }
        path.close();
        if let Some(path) = path.finish() {
            mask.fill_path(&path, FillRule::Winding, true, Transform::identity());
            any = true;
        }
    }
    any.then_some(mask)
}

/// Puts the drawings of layers one over another, the one with the lowest
/// priority first: each hides, inside the coverage it comes with, what is below
/// it, and is drawn over the rest. Where a place is mapped in two symbol sets,
/// only the higher shows. `None` for no layers.
pub fn composite(layers: Vec<(Pixmap, Option<Mask>)>) -> Option<Pixmap> {
    let mut layers = layers.into_iter();
    // Nothing is below the lowest, so its coverage hides nothing.
    let (mut canvas, _) = layers.next()?;
    let clear = Paint {
        blend_mode: BlendMode::Clear,
        ..Paint::default()
    };
    for (pixmap, mask) in layers {
        if let (Some(mask), Some(rect)) = (
            mask,
            tiny_skia::Rect::from_xywh(0.0, 0.0, canvas.width() as f32, canvas.height() as f32),
        ) {
            canvas.fill_rect(rect, &clear, Transform::identity(), Some(&mask));
        }
        canvas.draw_pixmap(
            0,
            0,
            pixmap.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            None,
        );
    }
    Some(canvas)
}

/// Draws the coverage areas of `tile` on `pixmap`, `to_pixel` turning a node into
/// a pixel position. The edges a tile cut an area along (flagged
/// [`node_flag::CLIPPED`]) are not outlined, or the border of every tile would
/// show.
fn draw_coverage(
    pixmap: &mut Pixmap,
    tile: &Tile,
    style: CoverageStyle,
    to_pixel: impl Fn(i32, i32) -> (f32, f32),
) {
    let mut fill = Paint::default();
    fill.set_color_rgba8(30, 110, 230, 40);
    fill.anti_alias = true;
    let mut line = Paint::default();
    line.set_color_rgba8(30, 110, 230, 220);
    line.anti_alias = true;
    let stroke = Stroke {
        width: 2.0,
        ..Stroke::default()
    };
    let cut = node_flag::CLIPPED as u8;
    for o in tile.objects.iter().filter(|o| o.symbol == COVERAGE_SYMBOL) {
        let points: Vec<(f32, f32)> = o.nodes.iter().map(|n| to_pixel(n.x, n.y)).collect();
        if points.len() < 3 {
            continue;
        }
        if style == CoverageStyle::Filled {
            let mut path = PathBuilder::new();
            path.move_to(points[0].0, points[0].1);
            for p in &points[1..] {
                path.line_to(p.0, p.1);
            }
            path.close();
            if let Some(path) = path.finish() {
                pixmap.fill_path(&path, &fill, FillRule::Winding, Transform::identity(), None);
            }
        }
        for (i, pair) in points.windows(2).enumerate() {
            if o.nodes[i].flags & cut != 0 {
                continue;
            }
            let mut edge = PathBuilder::new();
            edge.move_to(pair[0].0, pair[0].1);
            edge.line_to(pair[1].0, pair[1].1);
            if let Some(edge) = edge.finish() {
                pixmap.stroke_path(&edge, &line, &stroke, Transform::identity(), None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mot::{Node, Tile};

    const SCALE: f64 = 10_000.0;

    fn node(x: i32, y: i32, flags: u8) -> Node {
        Node { x, y, flags }
    }

    /// A tile with a 40 m square building at 0.3 of the way across it each way.
    fn tile_with_a_building(table: &SymbolTable, id: TileId) -> Tile {
        let side = (TileId::size(id.z) * 100.0 / 5.0) as i32;
        let (x, y, size) = (side * 3 / 10, side * 3 / 10, 800);
        let mut tile = Tile::new(5);
        tile.objects.push(TileObject {
            id: 0,
            symbol: table.id_of("521").unwrap(),
            rotation: 0.0,
            shape: Shape::Path(None),
            nodes: vec![
                node(x, y, 0),
                node(x + size, y, 0),
                node(x + size, y + size, 0),
                node(x, y + size, 0),
                node(x, y, node_flag::CLOSE_POINT as u8),
            ],
            width: 0,
        });
        tile
    }

    fn pixel(pixmap: &Pixmap, fx: f64, fy: f64) -> [u8; 4] {
        let x = (fx * f64::from(pixmap.width())) as u32;
        let y = (fy * f64::from(pixmap.height())) as u32;
        let p = pixmap.pixel(x, y).unwrap();
        [p.red(), p.green(), p.blue(), p.alpha()]
    }

    #[test]
    fn a_stairway_is_drawn_as_wide_as_its_object_says() {
        let table = SymbolTable::issprom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 18,
            x: 139_200,
            y: 94_400,
        };
        let side = (TileId::size(id.z) * 100.0 / 5.0) as i32;
        let drawn = |renderer: &mut TileRenderer, width: u32| {
            let mut tile = Tile::new(5);
            tile.objects.push(TileObject {
                id: 0,
                symbol: table.id_of("532").unwrap(),
                rotation: 0.0,
                shape: Shape::Path(None),
                nodes: vec![
                    node(side / 10, side / 2, 0),
                    node(side * 9 / 10, side / 2, 0),
                ],
                width,
            });
            let scale = renderer.symbol_scale();
            let pixmap = renderer
                .render(id, &tile, id, scale, 512, CoverageStyle::None)
                .unwrap();
            // How far across the line something is drawn, in pixels: from the
            // outer edge of one border to the other's.
            let column = 256;
            let painted: Vec<u32> = (0..512u32)
                .filter(|&row| pixmap.pixel(column, row).is_some_and(|p| p.alpha() > 0))
                .collect();
            painted.last().map_or(0, |last| last - painted[0] + 1)
        };
        let own = drawn(&mut renderer, 0);
        let narrow = drawn(&mut renderer, 400);
        let wide = drawn(&mut renderer, 1400);
        // Its borders 1 mm farther apart: a mm at 1:4000 is 4 m, about 19 pixels
        // of a tile some 105 m across here.
        assert!(own > 0 && narrow == own, "{own} {narrow}");
        assert!(wide > own + 10, "{own} {wide}");
        // Drawn again, the same symbol at that width.
        assert_eq!(drawn(&mut renderer, 1400), wide);
        assert_eq!(renderer.widened.len(), 2);
    }

    #[test]
    fn a_building_is_drawn_black_where_it_is_and_nothing_elsewhere() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_a_building(&table, id);
        let pixmap = renderer
            .render(id, &tile, id, SCALE, 512, CoverageStyle::None)
            .unwrap();
        // The building's middle is at 0.3 + half its width, in a tile whose side
        // is about 2.4 km: 20 m is under 0.01 of it.
        let half = 20.0 / TileId::size(14);
        let [r, g, b, a] = pixel(&pixmap, 0.3 + half, 0.3 + half);
        assert!(a == 255 && r < 60 && g < 60 && b < 60, "{:?}", [r, g, b, a]);
        assert_eq!(
            pixel(&pixmap, 0.8, 0.8)[3],
            0,
            "empty ground is transparent"
        );
    }

    #[test]
    fn two_areas_meeting_along_an_edge_leave_no_seam_between_them() {
        // Open land and a paved area side by side, their common edge through
        // the middle of a column of pixels: each covers half of it, and the
        // paper would show through the quarter the two leave.
        let table = SymbolTable::issprom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let side = (TileId::size(id.z) * 100.0 / 5.0) as i32;
        let pixels = 512;
        let edge = side / 2 + side / (2 * pixels as i32);
        let (top, bottom) = (side * 3 / 10, side * 7 / 10);
        let mut tile = Tile::new(5);
        for (code, x0, x1) in [("401", side * 3 / 10, edge), ("501.5", edge, side * 7 / 10)] {
            tile.objects.push(TileObject {
                id: tile.objects.len() as u64,
                symbol: table.id_of(code).unwrap(),
                rotation: 0.0,
                shape: Shape::Path(None),
                nodes: vec![
                    node(x0, top, 0),
                    node(x1, top, 0),
                    node(x1, bottom, 0),
                    node(x0, bottom, 0),
                    node(x0, top, node_flag::CLOSE_POINT as u8),
                ],
                width: 0,
            });
        }
        let pixmap = renderer
            .render(id, &tile, id, SCALE, pixels, CoverageStyle::None)
            .unwrap();
        let p = pixmap.pixel(pixels / 2, pixels / 2).unwrap();
        // Unsealed, 191: a quarter of the paper.
        assert!(p.alpha() >= 250, "the edge is covered: {}", p.alpha());
        // Away from the two, the paper stays bare.
        assert_eq!(pixel(&pixmap, 0.2, 0.5)[3], 0);
    }

    #[test]
    fn a_building_cut_where_two_maps_meet_has_no_border_along_the_cut() {
        // ISSprOM's building: grey, with a black border.
        let table = SymbolTable::issprom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let side = (TileId::size(id.z) * 100.0 / 5.0) as i32;
        let (x, y, size) = (side * 3 / 10, side * 3 / 10, 800);
        let cut = node_flag::CLIPPED as u8;
        let building = |east: u8| {
            let mut tile = Tile::new(5);
            tile.objects.push(TileObject {
                id: 0,
                symbol: table.id_of("521").unwrap(),
                rotation: 0.0,
                shape: Shape::Path(None),
                nodes: vec![
                    node(x, y, 0),
                    node(x + size, y, east), // the east edge
                    node(x + size, y + size, 0),
                    node(x, y + size, 0),
                    node(x, y, node_flag::CLOSE_POINT as u8),
                ],
                width: 0,
            });
            tile
        };
        let draw = |renderer: &mut TileRenderer, tile: &Tile| {
            renderer
                .render(id, tile, id, SCALE, 4096, CoverageStyle::None)
                .unwrap()
        };
        let whole = draw(&mut renderer, &building(0));
        let halved = draw(&mut renderer, &building(cut));
        // The row across the building's middle, where it is drawn.
        let drawn: Vec<u32> = (0..whole.height())
            .filter(|&y| (0..whole.width()).any(|x| whole.pixel(x, y).unwrap().alpha() > 0))
            .collect();
        let row = (drawn[0] + drawn[drawn.len() - 1]) / 2;
        // Its dark pixels, west and east of its middle.
        let dark = |pixmap: &Pixmap| -> Vec<u32> {
            (0..pixmap.width())
                .filter(|&x| {
                    let p = pixmap.pixel(x, row).unwrap();
                    let paper = 3 * (255 - u32::from(p.alpha()));
                    let sum = u32::from(p.red()) + u32::from(p.green()) + u32::from(p.blue());
                    sum + paper < 100
                })
                .collect()
        };
        let all = dark(&whole);
        let middle = (all[0] + all[all.len() - 1]) / 2;
        let sides = |row: &[u32]| {
            let west = row.iter().filter(|&&x| x < middle).count();
            (west, row.len() - west)
        };
        let (west, east) = sides(&all);
        assert!(west > 1 && east > 1, "a border all round: {west} {east}");
        assert_eq!(sides(&dark(&halved)), (west, 0), "no border along the cut");
    }

    #[test]
    fn a_cut_running_on_to_the_end_of_a_ring_is_not_closed_across_it() {
        let table = SymbolTable::issprom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let side = (TileId::size(id.z) * 100.0 / 5.0) as i32;
        let (x, y, size) = (side * 3 / 10, side * 3 / 10, 800);
        let cut = node_flag::CLIPPED as u8;
        let hole = (node_flag::HOLE_POINT | node_flag::CLOSE_POINT) as u8;
        // Cut along its south and west edges, the last two of its outline, which a
        // hole follows: closed across, the outline would run from its south-east
        // corner to its north-west one.
        let mut tile = Tile::new(5);
        tile.objects.push(TileObject {
            id: 0,
            symbol: table.id_of("521").unwrap(),
            rotation: 0.0,
            shape: Shape::Path(None),
            nodes: vec![
                node(x, y, 0),
                node(x + size, y, 0),
                node(x + size, y + size, cut),
                node(x, y + size, cut),
                node(x, y, hole),
                node(x + 50, y + 50, 0),
                node(x + 100, y + 50, 0),
                node(x + 100, y + 100, 0),
                node(x + 50, y + 50, node_flag::CLOSE_POINT as u8),
            ],
            width: 0,
        });
        let pixmap = renderer
            .render(id, &tile, id, SCALE, 4096, CoverageStyle::None)
            .unwrap();
        let drawn: Vec<(u32, u32)> = (0..pixmap.height())
            .flat_map(|y| (0..pixmap.width()).map(move |x| (x, y)))
            .filter(|&(x, y)| pixmap.pixel(x, y).unwrap().alpha() > 0)
            .collect();
        let (x0, x1) = (
            drawn.iter().map(|p| p.0).min().unwrap(),
            drawn.iter().map(|p| p.0).max().unwrap(),
        );
        let (y0, y1) = (
            drawn.iter().map(|p| p.1).min().unwrap(),
            drawn.iter().map(|p| p.1).max().unwrap(),
        );
        // Along the diagonal between those corners, away from the hole: grey only.
        for k in 3..8 {
            let (fx, fy) = (f64::from(k) / 10.0, 1.0 - f64::from(k) / 10.0);
            let px = x0 + (f64::from(x1 - x0) * fx) as u32;
            let py = y0 + (f64::from(y1 - y0) * fy) as u32;
            let p = pixmap.pixel(px, py).unwrap();
            assert!(p.red() > 60, "dark at {k}/10 across: {p:?}");
        }
    }

    /// A tile with a coverage ring over the middle half of it, whose west edge
    /// lies on the tile's own border and is flagged as a cut.
    fn tile_with_coverage() -> Tile {
        let side = (TileId::size(14) * 100.0 / 5.0) as i32;
        let (a, b) = (side / 4, side * 3 / 4);
        let cut = node_flag::CLIPPED as u8;
        let mut tile = Tile::new(5);
        tile.objects.push(TileObject {
            id: 9,
            symbol: COVERAGE_SYMBOL,
            rotation: 0.0,
            shape: Shape::Path(None),
            nodes: vec![
                node(0, a, cut), // the west edge runs down the tile's border
                node(0, b, 0),
                node(b, b, 0),
                node(b, a, 0),
                node(0, a, node_flag::CLOSE_POINT as u8),
            ],
            width: 0,
        });
        tile
    }

    #[test]
    fn coverage_is_a_tint_below_the_symbols_and_an_outline_over_them() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_coverage();
        let draw = |renderer: &mut TileRenderer, style| {
            renderer.render(id, &tile, id, SCALE, 256, style).unwrap()
        };
        let none = draw(&mut renderer, CoverageStyle::None);
        assert!(none.pixels().iter().all(|p| p.alpha() == 0), "not drawn");
        // Filled: the inside is tinted, outside it is clear.
        let filled = draw(&mut renderer, CoverageStyle::Filled);
        let inside = pixel(&filled, 0.4, 0.5);
        assert!(inside[3] > 10 && inside[2] > inside[0], "{inside:?}");
        assert_eq!(pixel(&filled, 0.9, 0.5)[3], 0);
        // Outline: the inside is clear, and the edge is drawn, but not the one
        // that lies on the tile's border, which is a cut and not the map's.
        let outline = draw(&mut renderer, CoverageStyle::Outline);
        assert_eq!(pixel(&outline, 0.4, 0.5)[3], 0);
        assert!(pixel(&outline, 0.75, 0.5)[3] > 100, "the east edge");
        assert_eq!(pixel(&outline, 0.004, 0.5)[3], 0, "the cut edge");
    }

    #[test]
    fn a_layer_hides_the_ones_below_it_inside_its_coverage_only() {
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_coverage();
        // Coverage over the middle half, the west edge on the tile's border.
        let mask = coverage_mask(id, &tile, id, 64).expect("a tile with coverage has a mask");
        let size = |colour: tiny_skia::Color| {
            let mut p = Pixmap::new(64, 64).unwrap();
            p.fill(colour);
            p
        };
        let red = size(tiny_skia::Color::from_rgba8(255, 0, 0, 255));
        let mut clear = Pixmap::new(64, 64).unwrap();
        clear.fill(tiny_skia::Color::TRANSPARENT);
        // The upper layer draws nothing: inside its coverage the lower one is
        // hidden, outside it, it shows.
        let stacked = composite(vec![(red.clone(), None), (clear, Some(mask))]).unwrap();
        assert_eq!(
            pixel(&stacked, 0.4, 0.5)[3],
            0,
            "hidden inside the coverage"
        );
        assert_eq!(
            pixel(&stacked, 0.9, 0.5),
            [255, 0, 0, 255],
            "shows outside it"
        );
        // And one with something to draw is drawn over what it hides.
        let blue = size(tiny_skia::Color::from_rgba8(0, 0, 255, 255));
        let mask = coverage_mask(id, &tile, id, 64).unwrap();
        let stacked = composite(vec![(red, None), (blue, Some(mask))]).unwrap();
        assert_eq!(pixel(&stacked, 0.4, 0.5), [0, 0, 255, 255]);
        assert!(composite(Vec::new()).is_none());
        assert!(coverage_mask(id, &Tile::new(5), id, 64).is_none());
    }

    #[test]
    fn a_view_finer_than_the_data_is_the_data_overzoomed() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let data = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_a_building(&table, data);
        // The top left quarter of the tile, one level finer: the building is in it,
        // at 0.6 of the way across.
        let view = TileId {
            z: 15,
            x: 17400,
            y: 11800,
        };
        let pixmap = renderer
            .render(data, &tile, view, SCALE, 256, CoverageStyle::None)
            .unwrap();
        let half = 20.0 / TileId::size(15);
        let [r, _, _, a] = pixel(&pixmap, 0.6 + half, 0.6 + half);
        assert!(a == 255 && r < 60, "{a} {r}");
        // The bottom right quarter has none of it.
        let view = TileId {
            z: 15,
            x: 17401,
            y: 11801,
        };
        let pixmap = renderer
            .render(data, &tile, view, SCALE, 256, CoverageStyle::None)
            .unwrap();
        assert_eq!(pixel(&pixmap, 0.5, 0.5)[3], 0);
    }

    #[test]
    fn a_view_outside_the_data_is_an_error_and_an_unknown_symbol_is_skipped() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let data = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let mut tile = tile_with_a_building(&table, data);
        let elsewhere = TileId {
            z: 14,
            x: 8701,
            y: 5900,
        };
        assert!(renderer
            .render(data, &tile, elsewhere, SCALE, 64, CoverageStyle::None)
            .is_err());
        let coarser = TileId {
            z: 13,
            x: 4350,
            y: 2950,
        };
        assert!(renderer
            .render(data, &tile, coarser, SCALE, 64, CoverageStyle::None)
            .is_err());
        tile.objects[0].symbol = 60_000;
        let pixmap = renderer
            .render(data, &tile, data, SCALE, 64, CoverageStyle::None)
            .unwrap();
        assert!(pixmap.pixels().iter().all(|p| p.alpha() == 0));
    }

    /// A large area of a dot-pattern symbol (with a curved edge and a hole)
    /// drawn through a small window: laying the pattern out in the window
    /// only must not move a single dot.
    #[test]
    fn a_pattern_laid_out_in_the_window_only_draws_the_same_pixels() {
        use crate::map::coord_flag::{CLOSE_POINT, CURVE_START};
        let (mut map, _) = read_xml_map_str(SymbolTable::isom().reference()).unwrap();
        map.objects.clear();
        for (code, rotation) in [("211", 0.0), ("210", 0.4), ("212", 2.0)] {
            let index = map
                .symbols
                .iter()
                .position(|s| s.code() == code && !s.is_helper_symbol())
                .unwrap();
            let mut object = Object::new(ObjectKind::Path(PathObject {
                pattern_rotation: rotation,
                pattern_origin: Point::new(3.3, -7.1),
            }));
            object.symbol_id = map.symbol_ids[index];
            object.symbol_index = Some(index);
            object.coords = vec![
                Coord::new(-12.0, -10.0, 0),
                Coord::new(105.0, -9.0, CURVE_START),
                Coord::new(120.0, 25.0, 0),
                Coord::new(118.0, 75.0, 0),
                Coord::new(102.0, 108.0, 0),
                Coord::new(-8.0, 100.0, 0),
                Coord::new(-12.0, -10.0, CLOSE_POINT),
                Coord::new(38.0, 38.0, 0),
                Coord::new(50.0, 38.0, 0),
                Coord::new(50.0, 50.0, 0),
                Coord::new(38.0, 38.0, CLOSE_POINT),
            ];
            map.objects.clear();
            map.objects.push(object);
            for window in [
                Rect::new(30.9, 35.2, 20.0, 20.0),
                Rect::new(105.0, 60.0, 25.0, 25.0),
            ] {
                let transform =
                    Transform::from_translate(-window.left() as f32, -window.top() as f32)
                        .post_concat(Transform::from_scale(10.0, 10.0));
                let draw = |renderer: Renderer| {
                    let mut pixmap = Pixmap::new(256, 256).unwrap();
                    renderer.paint_rect(&mut pixmap.as_mut(), transform, Some(window), &[]);
                    pixmap
                };
                let whole = draw(Renderer::new(&map));
                let within = draw(Renderer::new_within(&map, window));
                assert!(
                    whole.pixels().iter().any(|p| p.alpha() > 0),
                    "{code}: drawn"
                );
                assert!(whole.data() == within.data(), "{code} at {window:?}");
            }
        }
    }

    #[test]
    fn each_symbol_set_is_drawn_at_the_scale_of_its_reference_map() {
        assert_eq!(
            TileRenderer::new(&SymbolTable::isom()).symbol_scale(),
            10_000.0
        );
        assert_eq!(
            TileRenderer::new(&SymbolTable::issprom()).symbol_scale(),
            4_000.0
        );
    }

    #[test]
    fn a_line_is_as_wide_on_the_ground_as_on_the_map_at_the_symbol_scale() {
        // A contour of ISOM is 0.14 mm on a 1:15000 map, 2.1 m on the ground; the
        // 1:10000 symbol set draws it 0.21 mm wide, the same 2.1 m at its scale.
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let size = TileId::size(id.z);
        let units = (size * 100.0 / 5.0) as i32;
        let mut tile = Tile::new(5);
        tile.objects.push(TileObject {
            id: 0,
            symbol: table.id_of("101").unwrap(),
            rotation: 0.0,
            shape: Shape::Path(None),
            nodes: vec![node(units / 2, 0, 0), node(units / 2, units, 0)],
            width: 0,
        });
        let scale = renderer.symbol_scale();
        let (lat, _) = lat_lon(id.origin().0 + size / 2.0, id.origin().1 - size / 2.0);
        // 2048 pixels for about 2.4 km of Mercator: a pixel about 0.85 m of ground.
        let pixels = 2048;
        let ground_per_pixel = size * lat.to_radians().cos() / f64::from(pixels);
        let pixmap = renderer
            .render(id, &tile, id, scale, pixels, CoverageStyle::None)
            .unwrap();
        let row = pixels as usize / 3 * pixels as usize;
        let wide = pixmap.pixels()[row..row + pixels as usize]
            .iter()
            .map(|p| f64::from(p.alpha()) / 255.0)
            .sum::<f64>();
        let meters = wide * ground_per_pixel;
        assert!((meters - 2.1).abs() < 0.3, "{meters} m");
    }

    /// The tile `data` with one square area of the symbol `code`, `side` Mercator
    /// meters across around the Mercator point `middle`, its pattern laid out
    /// from the Mercator point `origin`.
    fn tile_with_an_area(
        table: &SymbolTable,
        data: TileId,
        code: &str,
        middle: (f64, f64),
        side: f64,
        origin: (f64, f64),
    ) -> Tile {
        let (west, north) = data.origin();
        let unit = |(x, y): (f64, f64)| {
            (
                ((x - west) / 0.05).round() as i32,
                ((north - y) / 0.05).round() as i32,
            )
        };
        let (x0, y0) = unit((middle.0 - side / 2.0, middle.1 + side / 2.0));
        let (x1, y1) = unit((middle.0 + side / 2.0, middle.1 - side / 2.0));
        let mut tile = Tile::new(5);
        tile.objects.push(TileObject {
            id: 0,
            symbol: table.id_of(code).unwrap(),
            rotation: 0.0,
            shape: Shape::Path(Some(crate::mot::Pattern {
                rotation: 0.0246,
                origin: unit(origin),
                own: false,
            })),
            nodes: vec![
                node(x0, y0, 0),
                node(x1, y0, 0),
                node(x1, y1, 0),
                node(x0, y1, 0),
                node(x0, y0, node_flag::CLOSE_POINT as u8),
            ],
            width: 0,
        });
        tile
    }

    /// How many pixels of two images of one size differ by more than a shade
    /// of antialiasing: an edge a hundredth of a pixel away (the 5 cm grid
    /// rounds a point from each tile's own corner) is the same picture.
    fn differing(a: &Pixmap, b: &Pixmap) -> usize {
        a.pixels()
            .iter()
            .zip(b.pixels())
            .filter(|(p, q)| {
                let d = |x: u8, y: u8| x.abs_diff(y);
                d(p.red(), q.red())
                    .max(d(p.green(), q.green()))
                    .max(d(p.blue(), q.blue()))
                    .max(d(p.alpha(), q.alpha()))
                    > 32
            })
            .count()
    }

    fn middle(id: TileId) -> (f64, f64) {
        let (west, north) = id.origin();
        let size = TileId::size(id.z);
        (west + size / 2.0, north - size / 2.0)
    }

    /// Four views side by side are their parent view, dot for dot, though the
    /// pattern is laid out from 900 km away (a map whose paper origin is at a
    /// UTM easting of 0): every view of a data tile is drawn on one paper.
    #[test]
    fn the_views_of_a_tile_lay_a_pattern_out_alike() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let data = TileId {
            z: 14,
            x: 8683,
            y: 5931,
        };
        let parent = TileId {
            z: 18,
            x: 8683 * 16 + 7,
            y: 5931 * 16 + 7,
        };
        let (mx, my) = middle(parent);
        let tile = tile_with_an_area(
            &table,
            data,
            "211",
            (mx, my),
            400.0,
            (mx - 892_000.0, my - 74_000.0),
        );
        let whole = renderer
            .render(data, &tile, parent, SCALE, 512, CoverageStyle::None)
            .unwrap();
        let mut stitched = Pixmap::new(512, 512).unwrap();
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let view = TileId {
                z: 19,
                x: parent.x * 2 + dx,
                y: parent.y * 2 + dy,
            };
            let part = renderer
                .render(data, &tile, view, SCALE, 256, CoverageStyle::None)
                .unwrap();
            stitched.draw_pixmap(
                (256 * dx) as i32,
                (256 * dy) as i32,
                part.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                None,
            );
        }
        let dots = whole
            .pixels()
            .iter()
            .filter(|p| p.alpha() > 0 && p.red() < 128)
            .count();
        assert!(dots > 2000, "the view is dotted: {dots}");
        let off = differing(&whole, &stitched);
        assert!(off < 100, "{off} pixels differ");
    }

    /// A view drawn with a margin is the view drawn without it, inside, and
    /// its border is what the views beside it draw along their edges, dot for
    /// dot: the screen filtering an edge reads the neighbour's own colours.
    #[test]
    fn a_margin_is_the_neighbours_own_pixels() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let data = TileId {
            z: 14,
            x: 8683,
            y: 5931,
        };
        let view = TileId {
            z: 17,
            x: 8683 * 8 + 3,
            y: 5931 * 8 + 3,
        };
        let (west, north) = view.origin();
        let size = TileId::size(view.z);
        // Over the corner the view shares with its east, south and south-east
        // neighbours.
        let corner = (west + size, north - size);
        let tile = tile_with_an_area(&table, data, "211", corner, size, corner);
        let (pixels, margin) = (256, 8);
        let side = (pixels + 2 * margin) as usize;
        let bordered = renderer
            .render_with_margin(
                data,
                &tile,
                view,
                SCALE,
                pixels,
                margin,
                CoverageStyle::None,
            )
            .unwrap();
        assert_eq!(
            (bordered.width(), bordered.height()),
            (side as u32, side as u32)
        );
        // The square of `bordered` from (x, y), as large as `of`, against `of`
        // from (ox, oy): how many pixels differ beyond antialiasing.
        let off = |x: usize, y: usize, w: usize, h: usize, of: &Pixmap, ox: usize, oy: usize| {
            let (a, b) = (bordered.pixels(), of.pixels());
            let (aw, bw) = (side, of.width() as usize);
            let d = |p: u8, q: u8| p.abs_diff(q);
            (0..h)
                .flat_map(|j| (0..w).map(move |i| (i, j)))
                .filter(|&(i, j)| {
                    let (p, q) = (a[(y + j) * aw + x + i], b[(oy + j) * bw + ox + i]);
                    d(p.red(), q.red())
                        .max(d(p.alpha(), q.alpha()))
                        .max(d(p.blue(), q.blue()))
                        > 32
                })
                .count()
        };
        let m = margin as usize;
        let p = pixels as usize;
        let plain = renderer
            .render(data, &tile, view, SCALE, pixels, CoverageStyle::None)
            .unwrap();
        let dots = plain.pixels().iter().filter(|q| q.alpha() > 0).count();
        assert!(dots > 1000, "the corner is dotted: {dots}");
        assert_eq!(off(m, m, p, p, &plain, 0, 0), 0);
        let beside = |dx: u32, dy: u32| {
            let id = TileId {
                z: view.z,
                x: view.x + dx,
                y: view.y + dy,
            };
            TileRenderer::new(&table)
                .render(data, &tile, id, SCALE, pixels, CoverageStyle::None)
                .unwrap()
        };
        let (east, south, south_east) = (beside(1, 0), beside(0, 1), beside(1, 1));
        for (name, n) in [
            ("east", off(m + p, m, m, p, &east, 0, 0)),
            ("south", off(m, m + p, p, m, &south, 0, 0)),
            ("south-east", off(m + p, m + p, m, m, &south_east, 0, 0)),
        ] {
            assert_eq!(n, 0, "{name}");
        }
        let lit = (0..m)
            .flat_map(|j| (0..m).map(move |i| (i, j)))
            .filter(|&(i, j)| bordered.pixels()[(m + p + j) * side + m + p + i].alpha() > 0)
            .count();
        assert!(lit > 0, "the corner's border holds dots");
    }

    /// The coverage mask with a margin is the one without it, inside the border.
    #[test]
    fn a_coverage_mask_with_a_margin_lines_up() {
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_coverage();
        let plain = coverage_mask(id, &tile, id, 64).unwrap();
        let bordered = coverage_mask_with_margin(id, &tile, id, 64, 4).unwrap();
        assert_eq!((bordered.width(), bordered.height()), (72, 72));
        for y in 0..64 {
            for x in 0..64 {
                assert_eq!(
                    plain.data()[y * 64 + x],
                    bordered.data()[(y + 4) * 72 + x + 4],
                    "{x} {y}"
                );
            }
        }
        assert!(coverage_mask_with_margin(id, &Tile::new(5), id, 64, 4).is_none());
    }

    /// The same area, with the pattern origin near it that `tiles build` stores,
    /// in a tile of zoom 14 and in one of zoom 15 (another corner, another
    /// latitude) draws the same dots: a rotatable pattern (stony ground) and one
    /// that Mapper lays out square to the paper (cultivated land) alike.
    #[test]
    fn a_pattern_is_drawn_alike_from_any_tile_holding_it() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let coarse = TileId {
            z: 14,
            x: 8683,
            y: 5931,
        };
        let fine = TileId {
            z: 15,
            x: 8683 * 2 + 1,
            y: 5931 * 2 + 1,
        };
        let view = TileId {
            z: 17,
            x: fine.x * 4 + 1,
            y: fine.y * 4 + 2,
        };
        let (mx, my) = middle(view);
        for code in ["211", "412"] {
            let origin = (mx + 37.3, my - 81.9);
            let drawn = |renderer: &mut TileRenderer, data: TileId| {
                let tile = tile_with_an_area(&table, data, code, (mx, my), 600.0, origin);
                renderer
                    .render(data, &tile, view, SCALE, 512, CoverageStyle::None)
                    .unwrap()
            };
            let (a, b) = (drawn(&mut renderer, coarse), drawn(&mut renderer, fine));
            let off = differing(&a, &b);
            assert!(off < 100, "{code}: {off} pixels differ");
        }
    }

    /// Two areas of one symbol side by side, as two maps meeting store them (each
    /// with the origin and the turn of its own paper), draw the dots one area
    /// over both would: the patterns are laid out on the world's lattice, not on
    /// the maps' papers. Only along the edge between them (where the two fills'
    /// antialiasing meets) may pixels differ.
    #[test]
    fn two_areas_side_by_side_continue_each_others_pattern() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let data = TileId {
            z: 14,
            x: 8683,
            y: 5931,
        };
        let view = TileId {
            z: 17,
            x: data.x * 8 + 3,
            y: data.y * 8 + 4,
        };
        let (mx, my) = middle(view);
        let side = TileId::size(view.z);
        // Square to the grid, and turned (by a little more in one half: as the tiles
        // of one area turned by its mapper have it, each worked out on its own).
        for (code, turn) in [("211", 0.0), ("402", 0.0), ("412", 0.0), ("211", 0.3)] {
            let whole = tile_with_an_area(&table, data, code, (mx, my), 4.0 * side, (mx, my));
            let mut halves = Tile::new(5);
            for (dx, origin) in [(-1.0, (mx + 37.3, my - 81.9)), (1.0, (mx - 3.1, my + 5.7))] {
                let half =
                    tile_with_an_area(&table, data, code, (mx + dx * side, my), 2.0 * side, origin);
                halves.objects.extend(half.objects);
            }
            // Each laid out from its own origin.
            for (k, o) in halves.objects.iter_mut().enumerate() {
                if let Shape::Path(Some(p)) = &mut o.shape {
                    p.rotation = turn + if turn == 0.0 { 0.0 } else { k as f64 * 1e-6 };
                }
            }
            let mut whole = whole;
            whole.objects[0].shape = Shape::Path(Some(crate::mot::Pattern {
                rotation: turn,
                origin: (0, 0),
                own: false,
            }));
            let draw = |renderer: &mut TileRenderer, tile: &Tile| {
                renderer
                    .render(data, tile, view, SCALE, 512, CoverageStyle::None)
                    .unwrap()
            };
            let (a, b) = (draw(&mut renderer, &whole), draw(&mut renderer, &halves));
            let off = a
                .pixels()
                .iter()
                .zip(b.pixels())
                .enumerate()
                .filter(|(i, (p, q))| {
                    let x = (i % 512) as i32;
                    let d = |x: u8, y: u8| x.abs_diff(y);
                    (x - 256).abs() > 2
                        && d(p.red(), q.red())
                            .max(d(p.green(), q.green()))
                            .max(d(p.blue(), q.blue()))
                            .max(d(p.alpha(), q.alpha()))
                            > 32
                })
                .count();
            assert!(off < 50, "{code} turned {turn}: {off} pixels differ");
        }
    }

    #[test]
    fn a_fill_covers_the_same_ground_at_any_scale() {
        let table = SymbolTable::isom();
        let mut renderer = TileRenderer::new(&table);
        let id = TileId {
            z: 14,
            x: 8700,
            y: 5900,
        };
        let tile = tile_with_a_building(&table, id);
        let mut drawn = |scale: f64| -> usize {
            renderer
                .render(id, &tile, id, scale, 512, CoverageStyle::None)
                .unwrap()
                .pixels()
                .iter()
                .filter(|p| p.alpha() > 0)
                .count()
        };
        // A building is a fill of the same ground at any scale, so the pixels
        // it covers do not depend on it; a symbol drawn in paper millimetres
        // would. The area is 40 m by 40 m at 4.8 m a pixel, about 70 pixels.
        let a = drawn(4_000.0);
        let b = drawn(15_000.0);
        assert!((40..120).contains(&a) && (40..120).contains(&b), "{a} {b}");
    }

    #[test]
    fn a_dash_point_keeps_a_short_piece_of_a_line_bare_and_a_short_line_shows_its_tag() {
        // A 518 fence, whose set shows at least one tag: Mapper puts one in each
        // section between dash points, a tile one in the line.
        let (mut map, _) =
            read_xml_map_str(crate::osm_orienteering::Standard::Issprom.reference()).unwrap();
        map.objects.clear();
        let index = map.symbols.iter().position(|s| s.code() == "518").unwrap();
        let symbol_id = map.symbol_ids[index];
        let window = Rect::new(-10.0, -10.0, 40.0, 40.0);
        // How much is drawn of a line through `points` (mm, flags).
        let mut drawn = |points: &[(f64, f64, i32)], tiles: bool| -> usize {
            let mut object = Object::new(ObjectKind::Path(PathObject::default()));
            object.symbol_id = symbol_id;
            object.symbol_index = Some(index);
            object.coords = points
                .iter()
                .map(|&(x, y, f)| Coord::new(x, y, f))
                .collect();
            map.objects = vec![object];
            let renderer = if tiles {
                Renderer::for_tiles(&map, window)
            } else {
                Renderer::new_within(&map, window)
            };
            renderer.renderables.len()
        };
        let dash = crate::map::coord_flag::DASH_POINT;

        // 20 mm with tags, then a 1.4 mm return the mapper kept bare.
        let long = [(0.0, 0.0, 0), (20.0, 0.0, 0)];
        let with_return = [(0.0, 0.0, 0), (20.0, 0.0, dash), (20.0, 1.4, 0)];
        assert_eq!(drawn(&with_return, true), drawn(&long, true));
        assert!(drawn(&with_return, false) > drawn(&long, false));

        // A 2 mm fence split by a dash point: one tag, as without the dash
        // point, where Mapper puts one in each half.
        let short = [(0.0, 0.0, 0), (2.0, 0.0, 0)];
        let split = [(0.0, 0.0, 0), (1.0, 0.0, dash), (2.0, 0.0, 0)];
        assert_eq!(drawn(&split, true), drawn(&short, false));
        assert!(drawn(&split, false) > drawn(&split, true));
    }
}
