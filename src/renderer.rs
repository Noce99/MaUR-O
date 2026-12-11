//! Turns the objects of a map into painter paths, and draws them.
//!
//! A renderable is one path, either filled or stroked, in a single map
//! colour. Everything a map contains comes apart into these: a line symbol
//! with a border and dash symbols yields a renderable for the line, one per
//! border, and one per point symbol along it.
//!
//! Building them all up front is not an optimisation but a requirement, and
//! it is the rule the whole module is arranged around. A map's drawing order
//! is defined by its colour priorities, not by its objects — every stroke in
//! the colour "black" is drawn after every stroke in the colour under it, no
//! matter which object each belongs to, which is how a road drawn across a
//! forest comes out looking like one map rather than a stack of them. Nothing
//! can be put on the pixel buffer, then, until the last object has been taken
//! apart, because the last object may well own a renderable that belongs
//! underneath the first one's.
//!
//! So [`Renderer::new`] does the taking apart, and [`Renderer::paint`] does
//! the drawing, in colour order. All coordinates here are in mm on the paper;
//! the transform that turns those into pixels is applied at paint time and
//! chosen by [`crate::render`].

use tiny_skia::{FillRule, Mask, Paint, PixmapMut, Stroke, Transform};

use crate::geometry::*;
use crate::map::*;
use crate::text;

/// Mapper's own `LineSymbol::miterLimit()`, in units of half the pen width.
const MITER_LIMIT: f64 = 1.0;

/// Qt's `QPen` miter join, which Mapper's own renderer uses, does not fall
/// back to a bevel past the miter limit: it keeps the miter direction but
/// clips its tip at a fixed distance -- `2 * half_width * MITER_LIMIT` --
/// beyond the vertex, along the tangent (see `extent_include_join` in
/// geometry.rs, which measures the same join and is checked against Mapper
/// pixel-for-pixel down to 1-degree corners). That is tiny_skia's
/// `LineJoin::MiterClip`, not `LineJoin::Miter` (which clips by switching to
/// a bevel, a visibly different shape for sharp angles -- confirmed to
/// collapse small, thick-stroked shapes like a five-pointed star into a
/// round blob). `MiterClip`'s `miter_limit` uses the same
/// ratio-to-full-pen-width convention as the clip distance above.
pub(crate) const TINY_SKIA_MITER_LIMIT: f64 = 2.0 * MITER_LIMIT;

fn pen_cap(style: i32) -> PenCap {
    match style {
        cap_style::ROUND => PenCap::Round,
        cap_style::SQUARE => PenCap::Square,
        // A pointed cap tapers to zero width; it is approximated by a flat cap.
        _ => PenCap::Flat,
    }
}

fn pen_join(style: i32) -> PenJoin {
    match style {
        join_style::BEVEL => PenJoin::Bevel,
        join_style::ROUND => PenJoin::Round,
        _ => PenJoin::Miter,
    }
}

/// The rotation angle matching a tangent vector, in the raw coordinate
/// system, whose y axis points down, so that it can be applied by
/// [`Renderer::add_point`] directly.
fn tangent_rotation(tangent: Point) -> f64 {
    tangent.y.atan2(tangent.x)
}

fn unit(v: Point) -> Point {
    v.normalized()
}

/// The incoming and outgoing direction at a vertex of a polyline.
struct VertexTangents {
    incoming: Option<Point>,
    outgoing: Option<Point>,
}

fn vertex_tangents(part: &PathPart, i: usize) -> VertexTangents {
    const EPS2: f64 = 0.000625;
    let points = &part.points;
    let last = points.len() - 1;

    let mut incoming = None;
    let mut k = i;
    while k > 0 && incoming.is_none() {
        k -= 1;
        let tangent = points[i] - points[k];
        if tangent.dot(tangent) > EPS2 {
            incoming = Some(tangent);
        }
    }
    if incoming.is_none() && part.closed && last > i + 1 {
        let mut k = last;
        while k > i && incoming.is_none() {
            let tangent = points[i] - points[k];
            if tangent.dot(tangent) > EPS2 {
                incoming = Some(tangent);
            }
            k -= 1;
        }
    }

    let mut outgoing = None;
    let mut k = i + 1;
    while k <= last && outgoing.is_none() {
        let tangent = points[k] - points[i];
        if tangent.dot(tangent) > EPS2 {
            outgoing = Some(tangent);
        }
        k += 1;
    }
    if outgoing.is_none() && part.closed {
        let mut k = 0;
        while k < i && outgoing.is_none() {
            let tangent = points[k] - points[i];
            if tangent.dot(tangent) > EPS2 {
                outgoing = Some(tangent);
            }
            k += 1;
        }
    }

    VertexTangents { incoming, outgoing }
}

/// Converts our path IR to a `tiny_skia::Path`, casting mm coordinates
/// (f64) to tiny-skia's f32. Returns `None` for an empty or degenerate
/// path, matching `QPainterPath::isEmpty()` guards at the call sites.
pub(crate) fn to_skia_path(path: &Path) -> Option<tiny_skia::Path> {
    let mut builder = tiny_skia::PathBuilder::new();
    for cmd in &path.commands {
        match *cmd {
            PathCommand::MoveTo(p) => builder.move_to(p.x as f32, p.y as f32),
            PathCommand::LineTo(p) => builder.line_to(p.x as f32, p.y as f32),
            PathCommand::CubicTo(c1, c2, end) => builder.cubic_to(
                c1.x as f32,
                c1.y as f32,
                c2.x as f32,
                c2.y as f32,
                end.x as f32,
                end.y as f32,
            ),
            PathCommand::Close => builder.close(),
        }
    }
    builder.finish()
}

/// How a line is stroked: the four properties a `QPen` carries here.
#[derive(Clone, Copy)]
pub(crate) struct Pen {
    /// Index into the map's colours; a negative one is registration black,
    /// which Mapper measures with a zero pen width.
    pub color: i32,
    /// Stroke width in mm. A pen no wider than zero draws nothing.
    pub width: f64,
    pub cap: PenCap,
    pub join: PenJoin,
}

pub(crate) struct Renderable {
    pub(crate) path: Path,
    pub(crate) color: i32,
    /// The bounding box in mm on the paper, as measured when this renderable
    /// was built — the same rectangle `include` folds into the map extent,
    /// kept per renderable so that `paint_rect` can reject one without
    /// touching its geometry. Always in paper mm, even where `path` is not
    /// (a transformed text path is pushed with its mapped extent).
    pub(crate) bbox: Rect,
    /// The `id` of the symbol whose object produced this renderable, so that
    /// `paint_rect` can leave a symbol out. -1 for a renderable built outside
    /// `add_object`, which no caller can name and none hides.
    pub(crate) symbol_id: i32,
    pub(crate) clip: Option<usize>,
    /// Stroke width in mm, 0 for a filled path.
    pub(crate) pen_width: f64,
    pub(crate) cap: PenCap,
    pub(crate) join: PenJoin,
    /// Whether a `PenJoin::Miter` join is realized as tiny_skia's
    /// `LineJoin::MiterClip` (`true`, matching Mapper's own miter join --
    /// see `TINY_SKIA_MITER_LIMIT`) or its plain `LineJoin::Miter` (`false`).
    /// Set to `false` only where `fold_kind` (in geometry.rs) finds a
    /// `Dangerous` cusp: a near-but-not-exact reversal, or a border shifted
    /// off its main line by more than the local radius of curvature on a
    /// tight curve, folding the shifted path onto itself. `MiterClip`
    /// reacts to either with a wildly overlong spike where plain `Miter`
    /// cleanly falls back to a bevel. An `ExactReversal` cusp keeps
    /// `MiterClip`, which -- unlike a plain miter -- renders it the way
    /// Mapper does.
    pub(crate) miter_clip: bool,
    /// `QPainterPath` defaults to `Qt::OddEvenFill` (which is how a hole
    /// punched by a `HolePoint`-flagged inner loop works); text explicitly
    /// opts into `Qt::WindingFill` so that overlapping glyph contours don't
    /// punch accidental holes. Irrelevant for stroked renderables.
    pub(crate) fill_rule: FillRule,
    /// Applied at paint time, for text: the glyph outlines stay in font
    /// units, so that they are flattened at the size at which they are
    /// drawn, as in Mapper.
    pub(crate) transform: Option<Transform>,
    /// An area's plain fill, drawn in tiles: sealed at paint time, its edge
    /// stroked with a hairline of its own colour as well (see
    /// [`Renderer::for_tiles`]).
    pub(crate) seal: bool,
}

/// Creates the renderables for all objects of the map, and draws them.
pub struct Renderer<'m> {
    pub(crate) map: &'m Map,
    pub(crate) renderables: Vec<Renderable>,
    pub(crate) clips: Vec<Path>,
    extent: Rect,
    /// The clip path applying to new renderables; set while filling an area.
    current_clip: Option<usize>,
    /// The symbol whose object is being added, stamped onto every renderable
    /// it produces. -1 outside `add_object`.
    current_symbol_id: i32,
    /// Where the map will be drawn, in mm on the paper, where only a part of it
    /// will: area fill patterns are laid out there and not over the rest of
    /// their area (see [`Renderer::new_within`]).
    window: Option<Rect>,
    /// Whether a line symbol's "show at least one symbol" holds for each part of
    /// a line as a whole rather than for each of its sections between dash
    /// points (see [`Renderer::for_tiles`]).
    at_least_one_per_line: bool,
    /// Whether the plain fills of areas are sealed (see [`Renderer::for_tiles`]).
    seal_areas: bool,
    /// Set while an object's own areas are added: not the areas of a point
    /// symbol's elements, nor those of a fill pattern.
    seal_object: bool,
    /// Set while an area's plain fill is added, to mark its renderable sealed.
    sealing: bool,
    /// Where the elements of point patterns are collected instead of drawn
    /// ([`pattern_elements`]); line patterns are then left out.
    capture: Option<Vec<PatternElement>>,
}

impl<'m> Renderer<'m> {
    /// Creates the renderables for all objects of the map.
    pub fn new(map: &'m Map) -> Renderer<'m> {
        Renderer::build(map, None, false)
    }

    /// Creates the renderables for drawing only `window` (mm on the paper) of
    /// the map: as [`new`](Self::new), but an area's fill pattern is laid out
    /// only where it can reach into the window, not over the whole area. A
    /// pattern's lines and the elements along them sit on a grid fixed by the
    /// pattern and the area's origin, not by where the layout starts, so what
    /// falls in the window is the same as with `new`; a large patterned area
    /// seen through a small window (a tile of a big map) no longer costs every
    /// element of the whole area. The extent, being of what is drawn, is then
    /// that of the window's part of the patterns.
    pub fn new_within(map: &'m Map, window: Rect) -> Renderer<'m> {
        Renderer::build(map, Some(window), false)
    }

    /// As [`new_within`](Self::new_within), for drawing a tile in a standard's
    /// symbol set: a line symbol which shows at least one mid symbol does so once
    /// per line, not once per section between dash points as Mapper does.
    ///
    /// The standards ask for the shortest line to show its dot or tag (a 518
    /// fence too short for its tags is drawn as a 515 wall); where the marks fall
    /// along a longer one is the mapper's, who leaves a short piece of a line
    /// without them by putting a dash point at its start. Mapper's rule would
    /// put one there all the same, wherever a standard's set has the option on
    /// and the map's own set had it off.
    ///
    /// And an area's plain fill of an opaque colour is sealed: its edge is
    /// stroked as well, with a hairline (one pixel wide) of its own colour. Two
    /// areas meeting along one edge, one cut by the other (a dehor cut by a
    /// building; two maps meeting along the border one was added with), are
    /// each drawn antialiased there, the lower half covering the edge's pixels
    /// and the upper half covering them over it: a quarter of each pixel stays
    /// as white as the paper, and the edge shows as a light seam. Sealed, the
    /// lower area reaches half a pixel under the upper one, and the seam is
    /// gone. Every area is half a pixel larger for it, which no one sees.
    pub fn for_tiles(map: &'m Map, window: Rect) -> Renderer<'m> {
        Renderer::build(map, Some(window), true)
    }

    fn build(map: &'m Map, window: Option<Rect>, for_tiles: bool) -> Renderer<'m> {
        let mut renderer = Renderer::empty(map, window, for_tiles);
        for object in &map.objects {
            renderer.add_object(object);
        }
        renderer
    }

    /// A renderer of `map` which has added none of its objects yet.
    fn empty(map: &'m Map, window: Option<Rect>, for_tiles: bool) -> Renderer<'m> {
        Renderer {
            map,
            renderables: Vec::new(),
            clips: Vec::new(),
            extent: Rect::default(),
            current_clip: None,
            current_symbol_id: -1,
            window,
            at_least_one_per_line: for_tiles,
            seal_areas: for_tiles,
            seal_object: false,
            sealing: false,
            capture: None,
        }
    }

    /// The bounding box of everything which will be drawn. Null for a map
    /// without visible objects.
    pub fn extent(&self) -> Rect {
        self.extent
    }

    /// The bounding box of one object of `map`: the union of the object's
    /// renderables, leaving out the ones inside a clip path, which contribute
    /// nothing beyond the shape clipping them (see `include`).
    ///
    /// The renderables are built and thrown away again, which is what makes
    /// this the extent of that object rather than of the map so far. A
    /// generated map is laid out by these — a column is as wide as its widest
    /// object — so this is arithmetic, not drawing.
    ///
    /// A hidden symbol is measured like any other, as `Object::update()`
    /// measures it: what it draws is decided when the map is drawn, not when
    /// its objects are measured, and a hidden symbol's objects have an extent
    /// there all the same. (This renderer folds the two together, since a
    /// hidden symbol contributes nothing to an image either way.)
    pub fn object_extent(map: &'m Map, object: &Object) -> Rect {
        let mut renderer = Renderer::empty(map, None, false);
        if let Some(index) = object.symbol_index {
            let symbol = &map.symbols[index];
            renderer.add_symbol(symbol, object, &object.coords);
        }
        renderer.extent
    }

    fn include(&mut self, bounds: Rect) {
        // A clipped renderable is a fill pattern, which cannot reach beyond
        // the area carrying it. Mapper leaves it out of the extent for that
        // reason, and the size of the image depends on it.
        if self.current_clip.is_some() {
            return;
        }
        self.extent = self.extent.united(&bounds);
    }

    /// Fills with `Qt::OddEvenFill`, `QPainterPath`'s default -- correct
    /// for every filled shape except text (see `fill_winding`).
    pub(crate) fn fill(
        &mut self,
        path: Path,
        color: i32,
        bounds: Option<Rect>,
        transform: Option<Transform>,
    ) {
        self.fill_impl(path, color, bounds, transform, FillRule::EvenOdd);
    }

    /// Fills with `Qt::WindingFill`, as Mapper explicitly sets for text
    /// paths so overlapping glyph contours don't punch accidental holes.
    pub(crate) fn fill_winding(
        &mut self,
        path: Path,
        color: i32,
        bounds: Option<Rect>,
        transform: Option<Transform>,
    ) {
        self.fill_impl(path, color, bounds, transform, FillRule::Winding);
    }

    fn fill_impl(
        &mut self,
        path: Path,
        color: i32,
        bounds: Option<Rect>,
        transform: Option<Transform>,
        fill_rule: FillRule,
    ) {
        if self.map.color(color).is_none() || path.is_empty() {
            return;
        }
        let b = bounds.unwrap_or_else(|| path.control_point_rect());
        self.include(b);
        self.renderables.push(Renderable {
            path,
            color,
            bbox: b,
            symbol_id: self.current_symbol_id,
            clip: self.current_clip,
            pen_width: 0.0,
            cap: PenCap::Flat,
            join: PenJoin::Miter,
            miter_clip: true,
            fill_rule,
            transform,
            seal: self.sealing,
        });
    }

    pub(crate) fn stroke(
        &mut self,
        path: Path,
        pen: Pen,
        bounds: Option<Rect>,
        transform: Option<Transform>,
    ) {
        self.stroke_impl(path, pen, true, bounds, transform);
    }

    /// Like [`Self::stroke`], but for a border line shifted off a main line
    /// (see the `miter_clip` field doc on [`Renderable`]).
    fn stroke_no_miter_clip(
        &mut self,
        path: Path,
        pen: Pen,
        bounds: Option<Rect>,
        transform: Option<Transform>,
    ) {
        self.stroke_impl(path, pen, false, bounds, transform);
    }

    fn stroke_impl(
        &mut self,
        path: Path,
        pen: Pen,
        miter_clip: bool,
        bounds: Option<Rect>,
        transform: Option<Transform>,
    ) {
        let Pen {
            color,
            width,
            cap,
            join,
        } = pen;
        if self.map.color(color).is_none() || width <= 0.0 || path.is_empty() {
            return;
        }
        let bbox = if let Some(b) = bounds {
            self.include(b);
            b
        } else {
            // Mapper measures a line of a negative color -- registration
            // black -- with a zero pen width.
            let half_width = if color >= 0 { width / 2.0 } else { 0.0 };
            let mut extent = Rect::default();
            for polygon in path.to_subpath_polygons() {
                let rect = stroked_polyline_extent(&polygon, half_width, cap, join);
                extent = if extent.is_null() {
                    rect
                } else {
                    extent.united(&rect)
                };
            }
            self.include(extent);
            extent
        };
        // What the stroke covers, which is not what it was measured by. The
        // extent above follows Mapper: a caller may hand one in which was
        // measured for the layout it wanted, and a line of a negative color
        // -- registration black -- is measured with no pen width at all
        // though it is still drawn with one. Culling by that would drop a
        // line whose ink reaches into the region but whose measurement does
        // not, so the box kept for culling grows by the pen the stroke is
        // actually drawn with, and by the length a miter join can spike
        // past the vertex.
        let reach = (width / 2.0)
            * if join == PenJoin::Miter {
                TINY_SKIA_MITER_LIMIT
            } else {
                1.0
            };
        let bbox = bbox.adjusted(-reach, -reach, reach, reach);
        self.renderables.push(Renderable {
            path,
            color,
            bbox,
            symbol_id: self.current_symbol_id,
            clip: self.current_clip,
            pen_width: width,
            cap,
            join,
            miter_clip,
            fill_rule: FillRule::EvenOdd,
            transform,
            seal: false,
        });
    }

    fn add_object(&mut self, object: &Object) {
        if let Some(idx) = object.symbol_index {
            let symbol = &self.map.symbols[idx];
            if symbol.is_visible() {
                self.current_symbol_id = object.symbol_id;
                self.seal_object = self.seal_areas;
                self.add_symbol(symbol, object, &object.coords);
                self.seal_object = false;
                self.current_symbol_id = -1;
            }
        }
    }

    fn add_symbol(&mut self, symbol: &Symbol, object: &Object, coords: &CoordList) {
        match symbol {
            Symbol::Point(point) => {
                if let Some(first) = coords.first() {
                    // The rotation of an object turns the symbol clockwise
                    // on the paper, where the y axis points down, hence the
                    // negative sign.
                    let rotation = if point.is_rotatable {
                        -object.rotation
                    } else {
                        0.0
                    };
                    self.add_point(point, first.pos(), rotation, 1.0);
                }
            }
            Symbol::Line(line) => self.add_line(line, coords),
            Symbol::Area(area) => self.add_area(area, coords, object),
            Symbol::Text(text_symbol) => {
                if let ObjectKind::Text(text_object) = &object.kind {
                    self.add_text(text_symbol, object, text_object);
                }
            }
            Symbol::Combined(combined) => {
                for part_ref in &combined.parts {
                    let part = match part_ref {
                        PartRef::Shared(i) => Some(&self.map.symbols[*i]),
                        PartRef::Private(i) => Some(&combined.owned_parts[*i]),
                        PartRef::None => None,
                    };
                    if let Some(part) = part {
                        if part.is_visible() {
                            self.add_symbol(part, object, coords);
                        }
                    }
                }
            }
        }
    }

    fn add_point(&mut self, symbol: &PointSymbol, position: Point, rotation: f64, scale: f64) {
        if is_color(symbol.inner_color) && symbol.inner_radius > 0.0 {
            let mut path = Path::new();
            add_ellipse(
                &mut path,
                position,
                symbol.inner_radius,
                symbol.inner_radius,
            );
            self.fill(path, symbol.inner_color, None, None);
        }

        if is_color(symbol.outer_color) && symbol.outer_width > 0.0 {
            let radius = symbol.inner_radius + symbol.outer_width / 2.0;
            let mut path = Path::new();
            add_ellipse(&mut path, position, radius, radius);
            // Mapper's extent of a circle is inflated by the full line
            // width, not by half of it.
            let reach = symbol.inner_radius + symbol.outer_width;
            let bounds = Rect::new(
                position.x - reach,
                position.y - reach,
                2.0 * reach,
                2.0 * reach,
            );
            self.stroke(
                path,
                Pen {
                    color: symbol.outer_color,
                    width: symbol.outer_width,
                    cap: PenCap::Flat,
                    join: PenJoin::Miter,
                },
                Some(bounds),
                None,
            );
        }

        if symbol.elements.is_empty() {
            return;
        }

        // The scale enlarges the element coordinates, but not the widths
        // and radii of their symbols. It is used for dash symbols at
        // corners of a line.
        let cos_r = rotation.cos();
        let sin_r = rotation.sin();
        let seal = std::mem::replace(&mut self.seal_object, false);
        for element in &symbol.elements {
            let mut coords = element.object.coords.clone();
            for coord in &mut coords {
                let x = coord.x * scale;
                let y = coord.y * scale;
                coord.x = x * cos_r - y * sin_r + position.x;
                coord.y = y * cos_r + x * sin_r + position.y;
            }
            self.add_symbol(&element.symbol, &element.object, &coords);
        }
        self.seal_object = seal;
    }

    /// Adds a point symbol of an unclipped fill pattern, part by part,
    /// checking each part against the outline of the area. Port of
    /// Mapper's `PointSymbol::createRenderablesIf*Inside()` family; `mode`
    /// is the `no_clipping` value of the pattern.
    fn add_point_checked(
        &mut self,
        symbol: &PointSymbol,
        position: Point,
        rotation: f64,
        outline: &EvenOdd,
        mode: i32,
    ) {
        let contains = |p: Point| -> bool { outline.contains(p) };
        let completely = |center: Point, r: f64| {
            contains(Point::new(center.x - r, center.y))
                && contains(Point::new(center.x, center.y - r))
                && contains(Point::new(center.x + r, center.y))
                && contains(Point::new(center.x, center.y + r))
        };
        let partially = |center: Point, r: f64| {
            contains(Point::new(center.x - r, center.y))
                || contains(Point::new(center.x, center.y - r))
                || contains(Point::new(center.x + r, center.y))
                || contains(Point::new(center.x, center.y + r))
        };
        let primitives = |center: Point| match mode {
            1 => completely(center, symbol.inner_radius),
            3 => partially(center, symbol.inner_radius),
            _ => contains(center),
        };
        let circle_ok = |center: Point| {
            let r = symbol.inner_radius + symbol.outer_width / 2.0;
            match mode {
                1 => completely(center, r),
                3 => partially(center, r),
                _ => contains(center),
            }
        };

        if is_color(symbol.inner_color) && symbol.inner_radius > 0.0 && primitives(position) {
            let mut path = Path::new();
            add_ellipse(
                &mut path,
                position,
                symbol.inner_radius,
                symbol.inner_radius,
            );
            self.fill(path, symbol.inner_color, None, None);
        }
        if is_color(symbol.outer_color) && symbol.outer_width > 0.0 && circle_ok(position) {
            let radius = symbol.inner_radius + symbol.outer_width / 2.0;
            let mut path = Path::new();
            add_ellipse(&mut path, position, radius, radius);
            let reach = symbol.inner_radius + symbol.outer_width;
            let bounds = Rect::new(
                position.x - reach,
                position.y - reach,
                2.0 * reach,
                2.0 * reach,
            );
            self.stroke(
                path,
                Pen {
                    color: symbol.outer_color,
                    width: symbol.outer_width,
                    cap: PenCap::Flat,
                    join: PenJoin::Miter,
                },
                Some(bounds),
                None,
            );
        }

        let cos_r = rotation.cos();
        let sin_r = rotation.sin();
        for element in &symbol.elements {
            let mut coords = element.object.coords.clone();
            let mut center = Point::ZERO;
            let mut inside = mode != 3;
            let mut broke = false;
            for coord in &mut coords {
                let x = coord.x;
                let y = coord.y;
                coord.x = x * cos_r - y * sin_r + position.x;
                coord.y = y * cos_r + x * sin_r + position.y;
                center += Point::new(coord.x, coord.y);
                if mode == 1 && !contains(Point::new(coord.x, coord.y)) {
                    inside = false;
                    broke = true;
                    break;
                }
                if mode == 3 && contains(Point::new(coord.x, coord.y)) {
                    inside = true;
                }
            }
            let _ = broke;
            if mode == 2 {
                inside = !coords.is_empty() && contains(center / coords.len() as f64);
            }
            if inside {
                self.add_symbol(&element.symbol, &element.object, &coords);
            }
        }
    }

    /// Collects the elements of a point of a fill pattern as
    /// [`add_point_checked`](Self::add_point_checked) would draw them, each kept
    /// or left out by the same test of the outline, whatever `mode`: a clipped
    /// pattern's element (`mode` 0) is kept where its middle is inside, as its
    /// part inside is drawn.
    fn capture_point(
        &mut self,
        symbol: &PointSymbol,
        position: Point,
        rotation: f64,
        outline: &EvenOdd,
        mode: i32,
    ) {
        let contains = |p: Point| -> bool { outline.contains(p) };
        let inside = |points: &[Point]| -> bool {
            match mode {
                _ if points.is_empty() => false,
                1 => points.iter().all(|&p| contains(p)),
                3 => points.iter().any(|&p| contains(p)),
                _ => {
                    let sum = points.iter().fold(Point::ZERO, |a, &p| a + p);
                    contains(sum / points.len() as f64)
                }
            }
        };
        let around = |center: Point, r: f64| {
            [
                Point::new(center.x - r, center.y),
                Point::new(center.x, center.y - r),
                Point::new(center.x + r, center.y),
                Point::new(center.x, center.y + r),
            ]
        };
        let mut found = Vec::new();
        if is_color(symbol.inner_color) && symbol.inner_radius > 0.0 {
            let kept = match mode {
                1 | 3 => inside(&around(position, symbol.inner_radius)),
                _ => contains(position),
            };
            if kept {
                found.push(PatternElement::Dot {
                    middle: position,
                    radius: symbol.inner_radius,
                    color: symbol.inner_color,
                });
            }
        }
        if is_color(symbol.outer_color) && symbol.outer_width > 0.0 && contains(position) {
            found.push(PatternElement::Other { at: position });
        }
        let (cos_r, sin_r) = (rotation.cos(), rotation.sin());
        for element in &symbol.elements {
            let mut points: Vec<Point> = element
                .object
                .coords
                .iter()
                .map(|c| {
                    Point::new(
                        c.x * cos_r - c.y * sin_r + position.x,
                        c.y * cos_r + c.x * sin_r + position.y,
                    )
                })
                .collect();
            if !inside(&points) {
                continue;
            }
            let curved = element
                .object
                .coords
                .iter()
                .any(|c| c.flags & coord_flag::CURVE_START != 0);
            match &element.symbol {
                Symbol::Area(a) if a.patterns.is_empty() && !curved => {
                    if !is_color(a.color) {
                        continue;
                    }
                    // A polygon closed by its first corner again: once.
                    if points.len() > 1 && points.first() == points.last() {
                        points.pop();
                    }
                    found.push(PatternElement::Polygon {
                        corners: points,
                        color: a.color,
                    });
                }
                Symbol::Point(p)
                    if p.elements.is_empty()
                        && !(is_color(p.outer_color) && p.outer_width > 0.0) =>
                {
                    if !is_color(p.inner_color) || p.inner_radius <= 0.0 {
                        continue;
                    }
                    found.push(PatternElement::Dot {
                        middle: points[0],
                        radius: p.inner_radius,
                        color: p.inner_color,
                    });
                }
                _ => {
                    let sum = points.iter().fold(Point::ZERO, |a, &p| a + p);
                    found.push(PatternElement::Other {
                        at: sum / points.len() as f64,
                    });
                }
            }
        }
        if let Some(capture) = self.capture.as_mut() {
            capture.extend(found);
        }
    }

    fn add_text(&mut self, symbol: &TextSymbol, object: &Object, text_object: &TextObject) {
        text::add_text(self, symbol, object, text_object);
    }
}

/// An element of an area's fill pattern, as Mapper draws it
/// ([`pattern_elements`]), in mm on the paper.
#[derive(Clone, Debug, PartialEq)]
pub enum PatternElement {
    /// A filled polygon of straight edges (a boulder field's triangle).
    Polygon {
        /// Its corners, each once.
        corners: Vec<Point>,
        /// The index of its colour.
        color: i32,
    },
    /// A filled dot (stony ground's).
    Dot {
        /// Its middle.
        middle: Point,
        /// Its radius, in mm.
        radius: f64,
        /// The index of its colour.
        color: i32,
    },
    /// Anything else an element draws (a line, a ring, a curved shape).
    Other {
        /// Where it is.
        at: Point,
    },
}

impl PatternElement {
    /// Where the element is: a polygon's corners' mean, a dot's middle.
    pub fn middle(&self) -> Point {
        match self {
            PatternElement::Polygon { corners, .. } => {
                let sum = corners.iter().fold(Point::ZERO, |a, &p| a + p);
                sum / corners.len().max(1) as f64
            }
            PatternElement::Dot { middle, .. } => *middle,
            PatternElement::Other { at } => *at,
        }
    }
}

/// The elements of the point patterns of `object`, an area of one of `map`'s
/// symbols, as Mapper lays them out and draws them: each where the pattern puts
/// it, turned as it turns it, and only those it draws for the area (by the
/// pattern's test of the outline, or, where it clips them, those whose middle
/// is inside). Line patterns are left out; a symbol with none drawn, or an
/// object of no area, has none.
pub fn pattern_elements(map: &Map, object: &Object) -> Vec<PatternElement> {
    let mut renderer = Renderer::empty(map, None, false);
    renderer.capture = Some(Vec::new());
    renderer.add_object(object);
    renderer.capture.take().unwrap_or_default()
}

/// Returns the section boundaries of a path part.
///
/// A section is delimited by the ends of the part and by its dash points.
/// Both the dash pattern and the mid symbols of a line are laid out per
/// section.
fn section_boundaries(part: &PathPart) -> Vec<f64> {
    let mut boundaries = vec![0.0];
    for i in 1..part.dash_points.len().saturating_sub(1) {
        if part.dash_points[i] {
            boundaries.push(part.lengths[i]);
        }
    }
    boundaries.push(part.length());
    boundaries
}

/// Distributes the mid symbols of a solid line along one section.
///
/// Follows Mapper's `LineSymbol::createMidSymbolRenderables()`: the number
/// of segments which fits the length best is determined first, and the
/// segment and end lengths are then adjusted so that the symbols are
/// distributed evenly. `at_least_one` stands for the symbol's
/// `show_at_least_one_symbol` (see [`mid_symbol_positions`]).
fn mid_symbol_positions_section(
    offset: f64,
    length: f64,
    symbol: &LineSymbol,
    at_least_one: bool,
    positions: &mut Vec<f64>,
) {
    let num_gaps = symbol.mid_symbols_per_spot - 1;
    let symbols_length = num_gaps as f64 * symbol.mid_symbol_distance;
    let segment_length = symbol.segment_length;
    let end_length = symbol.end_length;

    let spot = |positions: &mut Vec<f64>, position: f64| {
        for i in 0..symbol.mid_symbols_per_spot {
            positions.push(offset + position + i as f64 * symbol.mid_symbol_distance);
        }
    };

    let segmented_length = (length - 2.0 * end_length).max(0.0) - symbols_length;
    let count_raw = (segmented_length / (segment_length + symbols_length))
        .max(if end_length <= 0.0 { 1.0 } else { 0.0 });
    let lower_count = count_raw.floor() as i32;
    let higher_count = count_raw.ceil() as i32;

    if end_length > 0.0 {
        if length <= symbols_length {
            if at_least_one {
                positions.push(offset);
                positions.push(offset + length);
            }
            return;
        }

        let deviation_of = |count: i32| -> f64 {
            (length
                - count as f64 * segment_length
                - (count + 1) as f64 * symbols_length
                - 2.0 * end_length)
                .abs()
        };
        let lower_deviation = deviation_of(lower_count);
        let higher_deviation = deviation_of(higher_count);
        let count = if lower_deviation >= higher_deviation {
            higher_count
        } else {
            lower_count
        };
        let deviation = if lower_deviation >= higher_deviation {
            -higher_deviation
        } else {
            lower_deviation
        };

        let ideal_length = count as f64 * segment_length + 2.0 * end_length;
        if ideal_length <= 0.0 {
            return;
        }

        let adjusted_end = end_length + deviation * (end_length / ideal_length);
        let mut adjusted_segment = segment_length + deviation * (segment_length / ideal_length);
        if adjusted_segment < 0.0 {
            return;
        }
        if !at_least_one
            && higher_count <= 0
            && length <= 2.0 * end_length - (segment_length + symbols_length) / 2.0
        {
            return;
        }

        adjusted_segment += symbols_length;
        for i in 0..=count {
            spot(positions, adjusted_end + i as f64 * adjusted_segment);
        }
    } else {
        if length > symbols_length && lower_count > 0 && higher_count > 0 {
            let deviation_of = |count: i32| -> f64 {
                (length - count as f64 * segment_length - (count + 1) as f64 * symbols_length).abs()
                    / count as f64
            };
            let count = if deviation_of(lower_count) > deviation_of(higher_count) {
                higher_count
            } else {
                lower_count
            };
            let adapted_segment =
                (length - (count + 1) as f64 * symbols_length) / count as f64 + symbols_length;
            if adapted_segment >= symbols_length {
                for i in 0..=count {
                    for s in 0..symbol.mid_symbols_per_spot {
                        // The outermost symbols are added outside of this loop.
                        if i == 0 && s == 0 {
                            continue;
                        }
                        if i == count && s == num_gaps {
                            break;
                        }
                        positions.push(
                            offset
                                + i as f64 * adapted_segment
                                + s as f64 * symbol.mid_symbol_distance,
                        );
                    }
                }
            }
        }
        positions.push(offset + length);
    }
}

/// Distributes the mid symbols of a solid line along a whole path part.
///
/// Mapper shows at least one symbol in each section between dash points when
/// the symbol asks for it. With `per_line`, it is the part as a whole that
/// shows at least one: its sections are laid out without the option, and only
/// where none of them has a symbol is the part laid out as one section with it.
fn mid_symbol_positions(part: &PathPart, symbol: &LineSymbol, per_line: bool) -> Vec<f64> {
    let mut positions = Vec::new();

    // The symbol at the very start of an open part is added only once.
    if symbol.end_length <= 0.0 && !part.closed {
        positions.push(0.0);
    }

    let boundaries = section_boundaries(part);
    let sections = boundaries.len().saturating_sub(1);
    let at_least_one = symbol.show_at_least_one_symbol && !(per_line && sections > 1);
    for i in 0..sections {
        mid_symbol_positions_section(
            boundaries[i],
            boundaries[i + 1] - boundaries[i],
            symbol,
            at_least_one,
            &mut positions,
        );
    }
    if positions.is_empty() && symbol.show_at_least_one_symbol && !at_least_one {
        mid_symbol_positions_section(0.0, part.length(), symbol, true, &mut positions);
    }
    positions
}

/// Finds the flattened index of the next dash point at or behind the given
/// length. Returns the last index of the part when there is none.
fn split_index_at(part: &PathPart, length: f64) -> usize {
    if length <= 0.0 || part.lengths.is_empty() {
        return 0;
    }
    part.lengths.partition_point(|&x| x < length)
}

fn find_next_dash_point(part: &PathPart, first: usize) -> usize {
    let last = part.points.len() - 1;
    for i in first + 1..last {
        if !part.curve_points[i] && part.dash_points[i] {
            return i;
        }
    }
    last
}

/// A line being cut into dashes: the object's coordinates, the part they
/// were flattened into, and the symbol whose dash pattern is followed.
#[derive(Clone, Copy)]
struct DashedLine<'a> {
    coords: &'a CoordList,
    part: &'a PathPart,
    symbol: &'a LineSymbol,
}

/// One section of a dashed line -- the stretch between two dash points --
/// and whether either of its ends is an end of the part itself, which is
/// what decides whether the outer dashes are halved.
#[derive(Clone, Copy)]
struct DashSection {
    start: f64,
    end: f64,
    is_part_start: bool,
    is_part_end: bool,
}

impl<'m> Renderer<'m> {
    fn place_mid_symbol(&mut self, symbol: &PointSymbol, line: DashedLine, position: f64) {
        let (coords, part) = (line.coords, line.part);
        let location = locate_on_path(coords, part, position);
        let rotation = if symbol.is_rotatable {
            tangent_rotation(location.tangent)
        } else {
            0.0
        };
        self.add_point(symbol, location.pos, rotation, 1.0);
    }

    /// Copies a continuous piece of the path, ending it with a gap flag,
    /// and places the mid symbols centered on the piece. Port of Mapper's
    /// `LineSymbol::processContinuousLine()`.
    fn dashed_continuous_line(
        &mut self,
        line: DashedLine,
        start: f64,
        end: f64,
        set_mid_symbols: bool,
        out: &mut CoordList,
    ) {
        let DashedLine {
            coords,
            part,
            symbol,
        } = line;
        copy_path_slice(coords, part, start, end, out);
        if let Some(last) = out.last_mut() {
            last.flags |= coord_flag::GAP_POINT;
        }

        let mid_symbol = match symbol.mid_symbol.as_deref() {
            Some(m) if set_mid_symbols && !m.is_empty() && symbol.mid_symbols_per_spot > 0 => m,
            _ => return,
        };

        let distance = symbol.mid_symbol_distance;
        let mid_symbols_length = (symbol.mid_symbols_per_spot.max(1) - 1) as f64 * distance;
        if mid_symbols_length > end - start {
            return;
        }

        let mut position = (start + end - mid_symbols_length) / 2.0;
        self.place_mid_symbol(mid_symbol, line, position);
        for _ in 2..=symbol.mid_symbols_per_spot {
            position += distance;
            self.place_mid_symbol(mid_symbol, line, position);
        }
    }

    /// Lays out the dash groups of one section of a dashed line. Port of
    /// Mapper's `LineSymbol::createDashGroups()`. The group and dash counts
    /// are computed in single precision, as Mapper measures paths in
    /// floats, and this decides which side of a tie the layout falls on.
    ///
    /// Returns where the next section has to take over: a section too
    /// short for dashes, and the last dash before a dash point, are handed
    /// over so that a dash can run continuously across a corner.
    fn create_dash_groups(
        &mut self,
        line: DashedLine,
        out: &mut CoordList,
        line_start: f64,
        section: DashSection,
    ) -> f64 {
        let DashedLine {
            coords,
            part,
            symbol,
        } = line;
        let DashSection {
            start,
            end,
            is_part_start,
            is_part_end,
        } = section;
        let mid_symbol = symbol.mid_symbol.as_deref();
        let mid_symbols =
            if symbol.mid_symbols_per_spot > 0 && mid_symbol.is_some_and(|m| !m.is_empty()) {
                symbol.mid_symbol_placement
            } else {
                mid_symbol_placement::NO_MID_SYMBOLS
            };
        let mid_symbol_distance_f = symbol.mid_symbol_distance as f32;
        let per_spot = symbol.mid_symbols_per_spot;

        let dashes_in_group = symbol.dashes_in_group;
        let start_is_dash_point = !is_part_start;

        let half_first_group = if is_part_start {
            symbol.half_outer_dashes || part.closed
        } else {
            start_is_dash_point && dashes_in_group == 1
        };
        let ends_with_dashpoint = if is_part_end { part.closed } else { true };
        let half_last_group = if is_part_end {
            symbol.half_outer_dashes || part.closed
        } else {
            ends_with_dashpoint && dashes_in_group == 1
        };

        let dash_length_f = symbol.dash_length as f32;
        let break_length_f = symbol.break_length as f32;
        let in_group_break_length_f = symbol.in_group_break_length as f32;

        let total_in_group_dash_length = dashes_in_group as f32 * dash_length_f;
        let total_in_group_break_length = (dashes_in_group - 1) as f32 * in_group_break_length_f;
        let total_group_length = total_in_group_dash_length + total_in_group_break_length;
        let total_group_and_break_length = total_group_length + break_length_f;

        let length = (end - start) as f32;
        let length_plus_break = length + break_length_f;

        let num_half_groups = (half_first_group as i32) + (half_last_group as i32);
        let num_dashgroups_f = num_half_groups as f32
            + (length_plus_break - num_half_groups as f32 * dash_length_f / 2.0)
                / total_group_and_break_length;
        let lower_dashgroup_count = num_dashgroups_f.floor() as i32;

        let minimum_optimum_num_dashes = dashes_in_group * 2 - num_half_groups / 2;
        let minimum_optimum_length = 2.0 * total_group_and_break_length;
        let switch_deviation = 0.2 * total_group_and_break_length / dashes_in_group as f32;

        let mut set_mid_symbols = mid_symbols != mid_symbol_placement::NO_MID_SYMBOLS
            && (length >= dash_length_f - switch_deviation || symbol.show_at_least_one_symbol);
        if mid_symbols == mid_symbol_placement::CENTER_OF_DASH {
            if let Some(mid_symbol) = mid_symbol {
                if line_start < start || start_is_dash_point {
                    set_mid_symbols = false;
                    // Mid symbols at the begin, for explicit dash points.
                    let mut position =
                        start - (per_spot - 1) as f64 * mid_symbol_distance_f as f64 / 2.0;
                    let mut s = 0;
                    while s < per_spot {
                        if position >= 0.0 {
                            self.place_mid_symbol(mid_symbol, line, position);
                        }
                        position += mid_symbol_distance_f as f64;
                        s += 2;
                    }
                }
                if half_first_group {
                    // Mid symbols at the start, for the closing point or dash points.
                    let mut position =
                        start + (per_spot % 2 + 1) as f64 * mid_symbol_distance_f as f64 / 2.0;
                    let mut s = 1;
                    while s < per_spot && position <= part.length() {
                        self.place_mid_symbol(mid_symbol, line, position);
                        position += mid_symbol_distance_f as f64;
                        s += 2;
                    }
                }
            }
        }

        if length <= 0.0
            || (lower_dashgroup_count <= 1
                && length
                    < minimum_optimum_length - minimum_optimum_num_dashes as f32 * switch_deviation)
        {
            // Too short for dashes.
            if is_part_end {
                self.dashed_continuous_line(line, line_start, end, set_mid_symbols, out);
                return end;
            }
            return line_start;
        }

        let higher_dashgroup_count = num_dashgroups_f.ceil() as i32;
        let lower_dashgroup_deviation = (length_plus_break
            - lower_dashgroup_count as f32 * total_group_and_break_length)
            / lower_dashgroup_count as f32;
        let higher_dashgroup_deviation =
            (higher_dashgroup_count as f32 * total_group_and_break_length - length_plus_break)
                / higher_dashgroup_count as f32;
        let num_dashgroups = if lower_dashgroup_deviation > higher_dashgroup_deviation {
            higher_dashgroup_count
        } else {
            lower_dashgroup_count
        };

        let num_half_dashes = 2 * num_dashgroups * dashes_in_group - num_half_groups;
        let mut adjusted_dash_length = (length
            - (num_dashgroups - 1) as f32 * break_length_f
            - num_dashgroups as f32 * total_in_group_break_length)
            * 2.0
            / num_half_dashes as f32;
        adjusted_dash_length = adjusted_dash_length.max(0.0);

        let mut cur_length = start as f32;
        let mut dash_start = line_start;

        for dashgroup in 1..=num_dashgroups {
            let is_first_dashgroup = dashgroup == 1;
            let is_last_dashgroup = dashgroup == num_dashgroups;

            if mid_symbols == mid_symbol_placement::CENTER_OF_DASH_GROUP {
                if let Some(mid_symbol) = mid_symbol {
                    let mut position = cur_length;
                    if is_last_dashgroup && half_last_group {
                        position = end as f32;
                    } else if !(is_first_dashgroup && half_first_group) {
                        position += (adjusted_dash_length * dashes_in_group as f32
                            + in_group_break_length_f * (dashes_in_group - 1) as f32)
                            / 2.0;
                    }
                    position -= (mid_symbol_distance_f * (per_spot - 1) as f32) / 2.0;
                    let mut i = 0;
                    while i < per_spot && position as f64 <= end {
                        if position as f64 > start {
                            self.place_mid_symbol(mid_symbol, line, position as f64);
                        }
                        i += 1;
                        position += mid_symbol_distance_f;
                    }
                }
            }

            for dash in 1..=dashes_in_group {
                let is_first_dash = is_first_dashgroup && dash == 1;
                let is_last_dash = is_last_dashgroup && dash == dashes_in_group;

                // A group at the outside or at a dash point loses the outer
                // half of its outer dash.
                let has_start = !(is_first_dash && half_first_group);
                let has_end = !(is_last_dash && half_last_group);
                let is_half_dash = has_start != has_end;
                let cur_dash_length = if is_half_dash {
                    adjusted_dash_length / 2.0
                } else {
                    adjusted_dash_length
                };
                let dash_mid_symbols =
                    mid_symbols == mid_symbol_placement::CENTER_OF_DASH && !is_half_dash;

                if !is_first_dash {
                    // The gap before this dash.
                    copy_path_slice(coords, part, dash_start, cur_length as f64, out);
                    if let Some(last) = out.last_mut() {
                        last.flags |= coord_flag::GAP_POINT;
                    }
                    dash_start = cur_length as f64;
                }
                if is_last_dash && !is_part_end {
                    // The final half dash continues across the dash point;
                    // the next section draws it.
                    return dash_start;
                }

                let dash_end = (cur_length + cur_dash_length) as f64;
                self.dashed_continuous_line(line, dash_start, dash_end, dash_mid_symbols, out);
                cur_length += cur_dash_length;
                dash_start = dash_end;

                if dash < dashes_in_group {
                    cur_length += in_group_break_length_f;
                }
            }

            if dashgroup < num_dashgroups {
                if mid_symbols == mid_symbol_placement::CENTER_OF_GAP {
                    if let Some(mid_symbol) = mid_symbol {
                        let mut position = cur_length
                            + (break_length_f - mid_symbol_distance_f * (per_spot - 1) as f32)
                                / 2.0;
                        for _ in 0..per_spot {
                            if (position as f64) < start {
                                position += mid_symbol_distance_f;
                                continue;
                            }
                            if position as f64 > end {
                                break;
                            }
                            self.place_mid_symbol(mid_symbol, line, position as f64);
                            position += mid_symbol_distance_f;
                        }
                    }
                }
                cur_length += break_length_f;
            }
        }

        if half_last_group && mid_symbols == mid_symbol_placement::CENTER_OF_DASH {
            if let Some(mid_symbol) = mid_symbol {
                // Mid symbols at the end, for the closing point or dash points.
                let mut position = end as f32 - (per_spot - 1) as f32 * mid_symbol_distance_f / 2.0;
                let mut s = 0;
                while s < per_spot {
                    self.place_mid_symbol(mid_symbol, line, position as f64);
                    position += mid_symbol_distance_f;
                    s += 2;
                }
            }
        }

        end
    }

    /// Builds the dashed version of one part: the same geometry, cut into
    /// dashes by gap flags. Port of Mapper's
    /// `LineSymbol::processDashedLine()`.
    fn dashed_path(&mut self, line: DashedLine, start_length: f64, end_length: f64) -> CoordList {
        let part = line.part;
        let mut out = CoordList::new();
        let mut groups_start_index = split_index_at(part, start_length).max(1) - 1;
        let mut groups_start = start_length;
        let mut line_start = start_length;
        let mut is_part_start = true;
        let mut is_part_end = false;
        while !is_part_end {
            let next_index = find_next_dash_point(part, groups_start_index);
            let mut groups_end = part.lengths[next_index];
            is_part_end = next_index >= part.points.len() - 1 || groups_end >= end_length;
            if is_part_end {
                groups_end = end_length;
            }

            line_start = self.create_dash_groups(
                line,
                &mut out,
                line_start,
                DashSection {
                    start: groups_start,
                    end: groups_end,
                    is_part_start,
                    is_part_end,
                },
            );

            groups_start_index = next_index;
            groups_start = groups_end;
            is_part_start = false;
        }
        out
    }

    fn add_line(&mut self, symbol: &LineSymbol, coords: &CoordList) {
        let parts = flatten(coords);
        if parts.is_empty() {
            return;
        }

        let cap = pen_cap(symbol.cap_style);
        let join = pen_join(symbol.join_style);

        let create_line = is_color(symbol.color) && symbol.line_width > 0.0;
        let create_border = symbol.border.is_visible() || symbol.right_border.is_visible();
        let is_dashed = symbol.dashed;

        for part in &parts {
            // Start and end offsets shorten the line; a pointed cap fills
            // the offset with a wedge tapering to zero width.
            let mut start_length = 0.0;
            let mut end_length = part.length();
            let mut line_fits = true;
            if !part.closed && (symbol.start_offset > 0.0 || symbol.end_offset > 0.0) {
                let mut start_offset = symbol.start_offset.max(0.0);
                let mut end_offset = symbol.end_offset.max(0.0);
                let total = start_offset + end_offset;
                let available = end_length.max(0.0);
                if total > available {
                    line_fits = false;
                    start_offset *= available / total;
                    end_offset *= available / total;
                }
                start_length += start_offset;
                end_length = start_length.max(end_length - end_offset);

                if symbol.cap_style == cap_style::POINTED && is_color(symbol.color) {
                    let cap_fn =
                        |renderer: &mut Self, from: f64, to: f64, is_end: bool, cap_len: f64| {
                            let outline = pointed_cap_outline(
                                coords,
                                part,
                                from,
                                to,
                                is_end,
                                symbol.line_width / 2.0,
                                cap_len,
                            );
                            let path = to_painter_path(&outline, false);
                            if path.is_empty() {
                                return;
                            }
                            let bounds = flattened_extent(&flatten(&outline));
                            renderer.include(bounds);
                            renderer.fill(path, symbol.color, Some(bounds), None);
                        };
                    // The taper is computed from the offset as configured,
                    // even where the offsets had to be shrunk to fit the
                    // line, so that a very short line keeps a pointed shape.
                    if symbol.start_offset > 0.0 {
                        cap_fn(self, 0.0, start_length, false, symbol.start_offset);
                    }
                    if symbol.end_offset > 0.0 {
                        cap_fn(self, end_length, part.length(), true, symbol.end_offset);
                    }
                }

                if !line_fits {
                    continue;
                }
            }

            let part_coords: CoordList;
            if is_dashed {
                // A dashed line is one path with gaps cut into it: the dash
                // layout -- with its mid symbols -- follows Mapper's rules,
                // worked out in dashed_path().
                if symbol.dash_length > 0.0 && (create_line || create_border) {
                    part_coords = self.dashed_path(
                        DashedLine {
                            coords,
                            part,
                            symbol,
                        },
                        start_length,
                        end_length,
                    );
                } else {
                    continue;
                }
            } else if start_length > 0.0 || end_length < part.length() {
                let mut sliced = CoordList::new();
                copy_path_slice(coords, part, start_length, end_length, &mut sliced);
                part_coords = sliced;
            } else {
                part_coords = coords[part.first_coord..=part.last_coord].to_vec();
            }
            self.render_line_part(symbol, &part_coords, cap, join, create_line, create_border);
        }

        // The point symbols along the line.
        let place =
            |renderer: &mut Self, point: Option<&PointSymbol>, part: &PathPart, position: f64| {
                let point = match point {
                    Some(p) if !p.is_empty() => p,
                    _ => return,
                };
                let location = locate_on_path(coords, part, position);
                let rotation = if point.is_rotatable {
                    tangent_rotation(location.tangent)
                } else {
                    0.0
                };
                renderer.add_point(point, location.pos, rotation, 1.0);
            };

        // Mid symbols of a dashed line are laid out with the dashes, above.
        if !is_dashed {
            if let Some(mid_symbol) = symbol.mid_symbol.as_deref() {
                if !mid_symbol.is_empty()
                    && symbol.segment_length > 0.0
                    && symbol.mid_symbols_per_spot > 0
                {
                    for part in &parts {
                        let per_line = self.at_least_one_per_line;
                        for position in mid_symbol_positions(part, symbol, per_line) {
                            place(self, Some(mid_symbol), part, position);
                        }
                    }
                }
            }
        }

        // The symbols at explicit dash points. The symbol turns with the
        // average of the two tangents at the vertex, and is stretched to
        // span a miter corner, exactly as Mapper lays it out.
        if let Some(dash_point_symbol) = symbol.dash_symbol.as_deref() {
            if !dash_point_symbol.is_empty() {
                for part in &parts {
                    for i in 0..part.dash_points.len() {
                        if !part.dash_points[i] {
                            continue;
                        }
                        let is_end = i == 0 || i + 1 == part.dash_points.len();
                        if symbol.suppress_dash_symbol_at_ends {
                            if is_end {
                                continue;
                            }
                        } else if part.closed && i == 0 {
                            continue;
                        }

                        let tangents = vertex_tangents(part, i);
                        #[allow(unused_assignments)]
                        let mut direction = Point::ZERO;
                        let mut scaling = 1.0f64;
                        match (tangents.incoming, tangents.outgoing) {
                            (inc, None) => {
                                direction = inc.unwrap_or(Point::ZERO);
                            }
                            (None, Some(out)) => {
                                direction = out;
                            }
                            (Some(inc), Some(out)) => {
                                let to_coord = unit(inc);
                                let to_next = unit(out);
                                if to_next == -to_coord {
                                    direction = Point::new(-to_next.y, to_next.x);
                                    scaling = f64::INFINITY;
                                } else {
                                    direction = unit(to_coord + to_next);
                                    scaling =
                                        1.0 / (direction.x * to_coord.x + direction.y * to_coord.y);
                                }
                            }
                        }

                        let rotation = if dash_point_symbol.is_rotatable {
                            tangent_rotation(direction)
                        } else {
                            0.0
                        };
                        let scale = if symbol.scale_dash_symbol {
                            scaling.min(2.0 * MITER_LIMIT)
                        } else {
                            1.0
                        };
                        self.add_point(dash_point_symbol, part.points[i], rotation, scale);
                    }
                }
            }
        }

        // Start and end symbols turn with the one-sided tangent, unlike the
        // symbols along the line.
        if let Some(start_symbol) = symbol.start_symbol.as_deref() {
            if !start_symbol.is_empty() {
                let part = &parts[0];
                let mut rotation = 0.0;
                if start_symbol.is_rotatable {
                    if let Some(tangent) = coord_outgoing_tangent(
                        coords,
                        part.first_coord,
                        part.last_coord,
                        part.closed,
                        part.first_coord,
                    ) {
                        rotation = tangent_rotation(tangent);
                    }
                }
                self.add_point(start_symbol, coords[part.first_coord].pos(), rotation, 1.0);
            }
        }
        if let Some(end_symbol) = symbol.end_symbol.as_deref() {
            if !end_symbol.is_empty() {
                let part = &parts[parts.len() - 1];
                let mut rotation = 0.0;
                if end_symbol.is_rotatable {
                    if let Some(tangent) = coord_incoming_tangent(
                        coords,
                        part.first_coord,
                        part.last_coord,
                        part.closed,
                        part.last_coord,
                    ) {
                        rotation = tangent_rotation(tangent);
                    }
                }
                self.add_point(end_symbol, coords[part.last_coord].pos(), rotation, 1.0);
            }
        }
    }

    /// Renders one part (or its dashed version) with its border lines.
    fn render_line_part(
        &mut self,
        symbol: &LineSymbol,
        part_coords: &CoordList,
        cap: PenCap,
        join: PenJoin,
        create_line: bool,
        create_border: bool,
    ) {
        if part_coords.len() < 2 {
            return;
        }

        let render_parts = flatten(part_coords);

        if create_line {
            // Bezier curves are kept, so that the painter can flatten them
            // at the resolution of the output. The extent, however,
            // follows the flattening and tangents of Mapper, which decide
            // the image size.
            let half_width = if symbol.color >= 0 {
                symbol.line_width / 2.0
            } else {
                0.0
            };
            let bounds = stroked_path_extent(part_coords, &render_parts, half_width, cap, join);
            match fold_kind(part_coords, &render_parts, half_width) {
                FoldKind::Dangerous => {
                    let path = to_flattened_painter_path(part_coords, true);
                    self.stroke_no_miter_clip(
                        path,
                        Pen {
                            color: symbol.color,
                            width: symbol.line_width,
                            cap,
                            join,
                        },
                        Some(bounds),
                        None,
                    );
                }
                FoldKind::ExactReversal => {
                    let path = to_flattened_painter_path(part_coords, true);
                    self.stroke(
                        path,
                        Pen {
                            color: symbol.color,
                            width: symbol.line_width,
                            cap,
                            join,
                        },
                        Some(bounds),
                        None,
                    );
                }
                FoldKind::None => {
                    let path = to_painter_path(part_coords, true);
                    self.stroke(
                        path,
                        Pen {
                            color: symbol.color,
                            width: symbol.line_width,
                            cap,
                            join,
                        },
                        Some(bounds),
                        None,
                    );
                }
            }
        }

        if !create_border {
            return;
        }

        self.add_border(symbol, part_coords, &render_parts, &symbol.border, -1.0);
        self.add_border(
            symbol,
            part_coords,
            &render_parts,
            &symbol.right_border,
            1.0,
        );
    }

    fn stroke_border(&mut self, border: &Border, border_join: PenJoin, border_coords: &CoordList) {
        if border_coords.len() < 2 {
            return;
        }
        let half_width = if border.color >= 0 {
            border.width / 2.0
        } else {
            0.0
        };
        let flattened = flatten(border_coords);
        let bounds = stroked_path_extent(
            border_coords,
            &flattened,
            half_width,
            PenCap::Flat,
            border_join,
        );
        match fold_kind(border_coords, &flattened, half_width) {
            FoldKind::Dangerous => {
                let path = to_flattened_painter_path(border_coords, true);
                self.stroke_no_miter_clip(
                    path,
                    Pen {
                        color: border.color,
                        width: border.width,
                        cap: PenCap::Flat,
                        join: border_join,
                    },
                    Some(bounds),
                    None,
                );
            }
            FoldKind::ExactReversal => {
                let path = to_flattened_painter_path(border_coords, true);
                self.stroke(
                    path,
                    Pen {
                        color: border.color,
                        width: border.width,
                        cap: PenCap::Flat,
                        join: border_join,
                    },
                    Some(bounds),
                    None,
                );
            }
            FoldKind::None => {
                let path = to_painter_path(border_coords, true);
                self.stroke(
                    path,
                    Pen {
                        color: border.color,
                        width: border.width,
                        cap: PenCap::Flat,
                        join: border_join,
                    },
                    Some(bounds),
                    None,
                );
            }
        }
    }

    fn add_border(
        &mut self,
        symbol: &LineSymbol,
        part_coords: &CoordList,
        render_parts: &[PathPart],
        border: &Border,
        sign: f64,
    ) {
        if !border.is_visible() {
            return;
        }
        let border_join = if symbol.join_style == join_style::ROUND {
            PenJoin::Round
        } else {
            PenJoin::Miter
        };
        let main_shift = sign * symbol.line_width / 2.0;
        let border_shift = sign * border.shift;

        if border.dashed && border.dash_length > 0.0 && border.break_length > 0.0 {
            // A dashed border: the dashes are laid out along the carrying
            // line, and the result is shifted sideways.
            let border_symbol = LineSymbol {
                dash_length: border.dash_length,
                break_length: border.break_length,
                ..LineSymbol::default()
            };
            for render_part in render_parts {
                let dashed = self.dashed_path(
                    DashedLine {
                        coords: part_coords,
                        part: render_part,
                        symbol: &border_symbol,
                    },
                    0.0,
                    render_part.length(),
                );
                for dashed_part in flatten(&dashed) {
                    let shifted = shift_coordinates(
                        &dashed,
                        dashed_part.first_coord,
                        dashed_part.last_coord,
                        dashed_part.closed,
                        main_shift,
                        border_shift,
                        symbol.join_style,
                    );
                    self.stroke_border(border, border_join, &shifted);
                }
            }
        } else {
            for render_part in render_parts {
                let shifted = shift_coordinates(
                    part_coords,
                    render_part.first_coord,
                    render_part.last_coord,
                    render_part.closed,
                    main_shift,
                    border_shift,
                    symbol.join_style,
                );
                self.stroke_border(border, border_join, &shifted);
            }
        }
    }

    fn add_area(&mut self, symbol: &AreaSymbol, coords: &CoordList, object: &Object) {
        if coords.len() < 3 {
            return;
        }
        let path = to_painter_path(coords, false);
        if path.is_empty() {
            return;
        }
        // Mapper measures an area by its flattened outline, not by the
        // exact bezier bounds, and it counts the shape towards the extent
        // even when the area has no color: it is the clip path of the
        // fill patterns.
        let bounds = flattened_extent(&flatten(coords));
        self.include(bounds);
        self.sealing = self.seal_object;
        self.fill(path.clone(), symbol.color, Some(bounds), None);
        self.sealing = false;

        if symbol.patterns.is_empty() {
            return;
        }

        let (delta_rotation, origin) = match &object.kind {
            ObjectKind::Path(p) => (p.pattern_rotation, p.pattern_origin),
            _ => (0.0, Point::ZERO),
        };
        let canvas = bounds;

        self.clips.push(path);
        let clip = self.clips.len() - 1;
        let outer_clip = self.current_clip;
        let seal = std::mem::replace(&mut self.seal_object, false);
        for pattern in &symbol.patterns {
            self.current_clip = if pattern.no_clipping != 0 {
                outer_clip
            } else {
                Some(clip)
            };
            self.add_pattern(pattern, canvas, clip, delta_rotation, origin);
        }
        self.seal_object = seal;
        self.current_clip = outer_clip;
    }

    /// The extent of a point symbol: the extent of its renderables,
    /// measured by creating them and throwing them away again.
    fn point_extent(&mut self, symbol: &PointSymbol, rotation: f64) -> Rect {
        let saved_extent = self.extent;
        let saved_clip = self.current_clip;
        let saved_renderables = self.renderables.len();
        let saved_clips = self.clips.len();

        self.extent = Rect::default();
        self.current_clip = None;
        self.add_point(symbol, Point::ZERO, rotation, 1.0);
        let result = self.extent;

        self.renderables.truncate(saved_renderables);
        self.clips.truncate(saved_clips);
        self.extent = saved_extent;
        self.current_clip = saved_clip;
        result
    }

    fn add_pattern_line(
        &mut self,
        pattern: &FillPattern,
        first: Point,
        second: Point,
        delta_offset: f64,
        delta_rotation: f64,
        outline: &EvenOdd,
    ) {
        if pattern.pattern_type == fill_pattern_type::LINE {
            if self.capture.is_some() {
                return;
            }
            let mut line = Path::new();
            line.move_to(first);
            line.line_to(second);
            self.stroke(
                line,
                Pen {
                    color: pattern.line_color,
                    width: pattern.line_width,
                    cap: PenCap::Flat,
                    join: PenJoin::Miter,
                },
                None,
                None,
            );
            return;
        }

        let direction_raw = second - first;
        let length = direction_raw.length();
        if length <= 0.0 {
            return;
        }
        let direction = direction_raw / length;

        let step = pattern.point_distance;
        let along = direction.dot(first) - pattern.offset_along_line - delta_offset;
        let start = (along / step).ceil() * step - along;
        // A pattern with a tiny distance on a huge area could produce a
        // practically unbounded number of renderables.
        if (length - start) / step > 100000.0 {
            return;
        }

        let point_symbol = match pattern.point.as_deref() {
            Some(p) => p,
            None => return,
        };
        let mut coord = first + direction * start;
        let mut current = start;
        while current < length {
            if self.capture.is_some() {
                self.capture_point(
                    point_symbol,
                    coord,
                    -delta_rotation,
                    outline,
                    pattern.no_clipping,
                );
            } else if pattern.no_clipping != 0 {
                self.add_point_checked(
                    point_symbol,
                    coord,
                    -delta_rotation,
                    outline,
                    pattern.no_clipping,
                );
            } else {
                self.add_point(point_symbol, coord, -delta_rotation, 1.0);
            }
            current += step;
            coord += direction * step;
        }
    }

    fn add_pattern(
        &mut self,
        pattern: &FillPattern,
        mut canvas: Rect,
        clip: usize,
        delta_rotation_in: f64,
        origin: Point,
    ) {
        // Flattened once up front for the elements' inside tests (placing
        // symbols may grow the clip vector, so it is not borrowed from it);
        // only a pattern that tests its elements needs it.
        let outline = match self.clips.get(clip) {
            Some(path) if pattern.no_clipping != 0 || self.capture.is_some() => EvenOdd::new(path),
            _ => EvenOdd::default(),
        };
        if pattern.line_spacing <= 0.0 {
            return;
        }
        if pattern.pattern_type == fill_pattern_type::POINT
            && (pattern.point.is_none() || pattern.point_distance <= 0.0)
        {
            return;
        }
        if pattern.pattern_type == fill_pattern_type::LINE
            && (!is_color(pattern.line_color) || pattern.line_width <= 0.0)
        {
            return;
        }

        let delta_rotation = if pattern.rotatable {
            delta_rotation_in
        } else {
            0.0
        };

        // The pattern is symmetric with a period of pi.
        let mut rotation = (pattern.angle + delta_rotation) % std::f64::consts::PI;
        if rotation < 0.0 {
            rotation += std::f64::consts::PI;
        }

        // Enlarge the canvas so that symbols reaching into the area are not lost.
        let point_extent = if pattern.pattern_type == fill_pattern_type::POINT {
            let point = pattern.point.as_deref().unwrap();
            self.point_extent(point, -delta_rotation)
        } else {
            let margin = pattern.line_width / 2.0;
            Rect::new(-margin, -margin, pattern.line_width, pattern.line_width)
        };
        canvas = canvas.adjusted(
            -point_extent.right(),
            -point_extent.bottom(),
            -point_extent.left(),
            -point_extent.top(),
        );
        // Only where an element can reach into the window being drawn: the
        // window grown by the same extent. The grid the elements sit on does
        // not depend on the canvas, so those kept are where they would be.
        if let Some(window) = self.window {
            let reach = window.adjusted(
                -point_extent.right(),
                -point_extent.bottom(),
                -point_extent.left(),
                -point_extent.top(),
            );
            let (left, top) = (
                canvas.left().max(reach.left()),
                canvas.top().max(reach.top()),
            );
            let (right, bottom) = (
                canvas.right().min(reach.right()),
                canvas.bottom().min(reach.bottom()),
            );
            if left >= right || top >= bottom {
                return;
            }
            canvas = Rect::from_ltrb(left, top, right, bottom);
        }

        // The origin of the object moves the pattern, across the lines and
        // along them. The y axis points down, hence the reflections.
        let dot = |a: Point, b: Point| a.x * b.x + a.y * b.y;
        let mut delta_line_offset = 0.0;
        let mut delta_along_line_offset = 0.0;
        if pattern.rotatable {
            let line_normal = Point::new(rotation.sin(), rotation.cos());
            let line_tangent = Point::new(rotation.cos(), -rotation.sin());
            delta_line_offset = dot(line_normal, origin);
            delta_along_line_offset = dot(line_tangent, origin);
        }
        let offset = pattern.line_offset + delta_line_offset;

        // The lines are laid out along the edges of the canvas, which
        // keeps their start points -- and with them the phase of a point
        // pattern -- the same as in Mapper.
        if (rotation - std::f64::consts::FRAC_PI_2).abs() < 0.0001 {
            // Special case: vertical lines.
            let signed_offset = -delta_along_line_offset;
            let first_offset = offset
                + ((canvas.left() - offset) / pattern.line_spacing).ceil() * pattern.line_spacing;
            let mut current = first_offset;
            while current < canvas.right() {
                self.add_pattern_line(
                    pattern,
                    Point::new(current, canvas.top()),
                    Point::new(current, canvas.bottom()),
                    signed_offset,
                    delta_rotation,
                    &outline,
                );
                current += pattern.line_spacing;
            }
        } else if rotation.abs() < 0.0001 {
            // Special case: horizontal lines.
            let first_offset = offset
                + ((canvas.top() - offset) / pattern.line_spacing).ceil() * pattern.line_spacing;
            let mut current = first_offset;
            while current < canvas.bottom() {
                self.add_pattern_line(
                    pattern,
                    Point::new(canvas.left(), current),
                    Point::new(canvas.right(), current),
                    delta_along_line_offset,
                    delta_rotation,
                    &outline,
                );
                current += pattern.line_spacing;
            }
        } else {
            let signed_offset = if rotation < std::f64::consts::FRAC_PI_2 {
                -delta_along_line_offset
            } else {
                delta_along_line_offset
            };

            let xfactor = 1.0 / rotation.sin();
            let yfactor = 1.0 / rotation.cos();
            let dist_x = xfactor * pattern.line_spacing;
            let dist_y = yfactor * pattern.line_spacing;
            let mut offset_x = xfactor * offset;
            let mut offset_y = yfactor * offset;

            let upwards = rotation < std::f64::consts::FRAC_PI_2;
            let corner_y = if upwards {
                canvas.top()
            } else {
                canvas.bottom()
            };
            offset_x += -corner_y / rotation.tan();
            offset_y -= canvas.left() * rotation.tan();

            let mut start_x = offset_x + ((canvas.left() - offset_x) / dist_x).ceil() * dist_x;
            let mut start_y = corner_y;
            let mut end_x = canvas.left();
            let mut end_y = offset_y + ((corner_y - offset_y) / dist_y).ceil() * dist_y;

            for _guard in 0..1_000_000 {
                if start_x > canvas.right() {
                    start_y += ((start_x - canvas.right()) / dist_x) * dist_y;
                    start_x = canvas.right();
                }
                if if upwards {
                    end_y > canvas.bottom()
                } else {
                    end_y < canvas.top()
                } {
                    let limit = if upwards {
                        canvas.bottom()
                    } else {
                        canvas.top()
                    };
                    end_x += ((end_y - limit) / dist_y) * dist_x;
                    end_y = limit;
                }

                if if upwards {
                    start_y > canvas.bottom()
                } else {
                    start_y < canvas.top()
                } {
                    break;
                }

                self.add_pattern_line(
                    pattern,
                    Point::new(start_x, start_y),
                    Point::new(end_x, end_y),
                    signed_offset,
                    delta_rotation,
                    &outline,
                );

                start_x += dist_x;
                end_y += dist_y;
            }
        }
    }

    /// Draws the map, in the order given by the color priorities: the
    /// color with the highest priority value is drawn first, color 0 comes
    /// last. `page_transform` maps mm-on-paper coordinates to pixels.
    pub fn paint(&self, pixmap: &mut PixmapMut, page_transform: Transform) {
        self.paint_rect(pixmap, page_transform, None, &[]);
    }

    /// Which renderables to draw, in the order to draw them.
    ///
    /// A colour's place in the map's colour table is the order it is printed
    /// in, and index 0 goes on top -- so the list runs from the last colour
    /// to the first. `clip_mm` leaves out what falls outside a rectangle and
    /// `hidden_symbol_ids` what is drawn with a symbol the caller is hiding.
    pub(crate) fn draw_order(
        &self,
        clip_mm: Option<Rect>,
        hidden_symbol_ids: &[i32],
    ) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.renderables.len())
            .filter(|&i| {
                let renderable = &self.renderables[i];
                let visible = match clip_mm {
                    Some(rect) => renderable.bbox.intersects(&rect),
                    None => true,
                };
                // Linear in the number of hidden symbols, which is a handful:
                // the caller names the ones it is hiding, not the ones it is
                // not.
                visible && !hidden_symbol_ids.contains(&renderable.symbol_id)
            })
            .collect();
        order.sort_by(|&a, &b| self.renderables[b].color.cmp(&self.renderables[a].color));
        order
    }

    /// Draws part of the map: as [`paint`](Self::paint), but skipping whatever
    /// cannot be seen or is not wanted.
    ///
    /// `clip_mm` is the region being drawn, in mm on the paper. Renderables
    /// whose bounding box misses it are left out, which is what makes drawing
    /// a viewport of a large map cost something close to what is in the
    /// viewport: `tiny-skia` would clip them at the edge of the pixmap anyway,
    /// but only after walking the geometry of every one. Pass `None` to draw
    /// everything, as `paint` does.
    ///
    /// `hidden_symbol_ids` holds the `id`s of symbols to leave undrawn — a
    /// per-call filter rather than a property of the map, so that toggling a
    /// symbol's visibility is a repaint and not a rebuild.
    ///
    /// Note that `page_transform` still maps mm to pixels; it is not derived
    /// from `clip_mm`. To draw `clip_mm` into a `width` x `height` pixmap:
    ///
    /// ```no_run
    /// # use maur_o::{geometry::Rect, renderer::Renderer};
    /// # use tiny_skia::Transform;
    /// # fn f(renderer: &Renderer, pixmap: &mut tiny_skia::PixmapMut, rect: Rect, width: u32, height: u32) {
    /// let page_transform = Transform::from_translate(-rect.left() as f32, -rect.top() as f32)
    ///     .post_concat(Transform::from_scale(
    ///         width as f32 / rect.width() as f32,
    ///         height as f32 / rect.height() as f32,
    ///     ));
    /// renderer.paint_rect(pixmap, page_transform, Some(rect), &[]);
    /// # }
    /// ```
    pub fn paint_rect(
        &self,
        pixmap: &mut PixmapMut,
        page_transform: Transform,
        clip_mm: Option<Rect>,
        hidden_symbol_ids: &[i32],
    ) {
        let order = self.draw_order(clip_mm, hidden_symbol_ids);

        let mut active_clip: Option<usize> = None;
        let mut has_active_clip = false;
        let mut mask: Option<Mask> = None;

        for &index in &order {
            let renderable = &self.renderables[index];
            let map_color = match self.map.color(renderable.color) {
                Some(c) => c,
                None => continue,
            };

            if renderable.clip != active_clip || !has_active_clip {
                active_clip = renderable.clip;
                has_active_clip = true;
                mask = active_clip.and_then(|clip_idx| {
                    let mut m = Mask::new(pixmap.width(), pixmap.height())?;
                    if let Some(skia_path) = to_skia_path(&self.clips[clip_idx]) {
                        // The clip path is an area outline (from
                        // to_painter_path()), which -- like all area fills
                        // -- uses Qt's default OddEvenFill, not Winding.
                        m.fill_path(&skia_path, FillRule::EvenOdd, true, page_transform);
                    }
                    Some(m)
                });
            }

            let (r, g, b) = map_color.rgb;
            let a = if map_color.opacity < 1.0 {
                map_color.opacity as f32
            } else {
                1.0
            };
            let color = tiny_skia::Color::from_rgba(
                r.clamp(0.0, 1.0),
                g.clamp(0.0, 1.0),
                b.clamp(0.0, 1.0),
                a.clamp(0.0, 1.0),
            )
            .unwrap_or(tiny_skia::Color::from_rgba(0.0, 0.0, 0.0, 1.0).unwrap());

            let mut paint = Paint::default();
            paint.set_color(color);
            paint.anti_alias = true;

            let final_transform = match renderable.transform {
                Some(t) => t.post_concat(page_transform),
                None => page_transform,
            };

            let skia_path = match to_skia_path(&renderable.path) {
                Some(p) => p,
                None => continue,
            };

            if renderable.pen_width > 0.0 {
                let stroke = Stroke {
                    width: renderable.pen_width as f32,
                    miter_limit: TINY_SKIA_MITER_LIMIT as f32,
                    line_cap: match renderable.cap {
                        PenCap::Flat => tiny_skia::LineCap::Butt,
                        PenCap::Round => tiny_skia::LineCap::Round,
                        PenCap::Square => tiny_skia::LineCap::Square,
                    },
                    line_join: match renderable.join {
                        PenJoin::Miter if renderable.miter_clip => tiny_skia::LineJoin::MiterClip,
                        PenJoin::Miter => tiny_skia::LineJoin::Miter,
                        PenJoin::Bevel => tiny_skia::LineJoin::Bevel,
                        PenJoin::Round => tiny_skia::LineJoin::Round,
                    },
                    dash: None,
                };
                pixmap.stroke_path(&skia_path, &paint, &stroke, final_transform, mask.as_ref());
            } else {
                pixmap.fill_path(
                    &skia_path,
                    &paint,
                    renderable.fill_rule,
                    final_transform,
                    mask.as_ref(),
                );
                // A translucent colour would be darker where the two overlap.
                if renderable.seal && a >= 1.0 {
                    // Zero wide: a hairline, one pixel at any scale.
                    let hairline = Stroke {
                        width: 0.0,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(
                        &skia_path,
                        &paint,
                        &hairline,
                        final_transform,
                        mask.as_ref(),
                    );
                }
            }
        }
    }
}
