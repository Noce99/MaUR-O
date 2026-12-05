//! Cutting paths to the box of a tile, for [`crate::mot_convert`].
//!
//! Pure geometry on points in a tile's own grid units, as `f64`: no maps, no
//! tiles, no symbols. A tile does not store an object whole once it leaves the
//! tile's box (grown by a buffer, so a stroke or a symbol at the edge is not cut
//! short): it stores the part of it inside, and says where the cuts are.
//!
//! * A **line** (an open path) is cut into pieces by [`clip_line`]. Each piece
//!   says whether its first and last vertex are real ends of the line or cuts.
//! * An **area** (a closed path) is cut by [`clip_ring`], which keeps it closed
//!   along the edge of the box. Those new edges are not in the map, so the
//!   vertex an edge of that kind leaves from carries
//!   [`node_flag::CLIPPED`]: a renderer fills
//!   them and strokes everything else.
//!
//! Neither handles curves: [`flatten`] turns them into straight segments first.
//! [`clip_curved_line`] and [`clip_curved_ring`] cut the same way with the curves
//! kept ([`Segment`]): each curve cut where it crosses the edge is the same curve
//! inside, so the pieces of a path in neighbouring tiles put back together are the
//! path as drawn.

use crate::mot::node_flag;

/// A point of a path and what the path does there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Grid units east.
    pub x: f64,
    /// Grid units south.
    pub y: f64,
    /// A set of [`node_flag`] bits.
    pub flags: u8,
}

impl Vertex {
    fn at(x: f64, y: f64) -> Vertex {
        Vertex { x, y, flags: 0 }
    }
}

/// The box paths are cut to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    /// West edge.
    pub x0: f64,
    /// North edge.
    pub y0: f64,
    /// East edge.
    pub x1: f64,
    /// South edge.
    pub y1: f64,
}

impl Rect {
    /// Whether the point is in the box, its edges included.
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }
}

/// A part of a line, inside the box.
#[derive(Clone, Debug, PartialEq)]
pub struct LinePiece {
    /// The vertices, at least two.
    pub vertices: Vec<Vertex>,
    /// Whether the first vertex is a cut (the line starts outside the box,
    /// or is cut by it) rather than the line's own start.
    pub start_cut: bool,
    /// Whether the last vertex is a cut rather than the line's own end.
    pub end_cut: bool,
}

/// The parameters `[t0, t1]` of the part of the segment `p -> q` inside the
/// box (Liang and Barsky), or `None` where it is all outside.
fn segment_interval(p: &Vertex, q: &Vertex, r: &Rect) -> Option<(f64, f64)> {
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (pp, qq) in [
        (-dx, p.x - r.x0),
        (dx, r.x1 - p.x),
        (-dy, p.y - r.y0),
        (dy, r.y1 - p.y),
    ] {
        if pp == 0.0 {
            if qq < 0.0 {
                return None;
            }
        } else {
            let t = qq / pp;
            if pp < 0.0 {
                if t > t1 {
                    return None;
                }
                t0 = t0.max(t);
            } else {
                if t < t0 {
                    return None;
                }
                t1 = t1.min(t);
            }
        }
    }
    Some((t0, t1))
}

/// The parts of the polyline inside `rect`, in order.
///
/// A piece of a single point (the line only touches the box) is dropped.
pub fn clip_line(vertices: &[Vertex], rect: &Rect) -> Vec<LinePiece> {
    let mut pieces: Vec<LinePiece> = Vec::new();
    let Some(first) = vertices.first() else {
        return pieces;
    };
    let mut current: Option<LinePiece> = rect.contains(first.x, first.y).then(|| LinePiece {
        vertices: vec![*first],
        start_cut: false,
        end_cut: false,
    });
    for (i, pair) in vertices.windows(2).enumerate() {
        let (p, q) = (&pair[0], &pair[1]);
        match segment_interval(p, q, rect) {
            None => {
                if let Some(mut piece) = current.take() {
                    piece.end_cut = true;
                    pieces.push(piece);
                }
            }
            Some((t0, t1)) => {
                if current.is_none() {
                    let entry = if t0 == 0.0 {
                        *p
                    } else {
                        Vertex::at(p.x + t0 * (q.x - p.x), p.y + t0 * (q.y - p.y))
                    };
                    current = Some(LinePiece {
                        vertices: vec![entry],
                        start_cut: i > 0 || t0 > 0.0,
                        end_cut: false,
                    });
                }
                let piece = current.as_mut().expect("a piece was just started");
                if t1 < 1.0 {
                    piece
                        .vertices
                        .push(Vertex::at(p.x + t1 * (q.x - p.x), p.y + t1 * (q.y - p.y)));
                    piece.end_cut = true;
                    pieces.push(current.take().expect("there is a piece"));
                } else {
                    piece.vertices.push(*q);
                }
            }
        }
    }
    if let Some(piece) = current {
        pieces.push(piece);
    }
    pieces.retain(|p| p.vertices.len() >= 2);
    pieces
}

/// A ring cut to the box (Sutherland and Hodgman), as its vertices without
/// the repeat of the first at the end; empty where nothing of it is inside.
///
/// Where the ring leaves the box and comes back, the cut ring runs along the
/// edge of the box between the two, so one ring can come out as several shapes
/// joined by edges on the border. They are not in the map: the vertex each
/// leaves from has [`node_flag::CLIPPED`]. The fill is right, being the same
/// area inside the box.
pub fn clip_ring(ring: &[Vertex], rect: &Rect) -> Vec<Vertex> {
    let mut out: Vec<Vertex> = ring.to_vec();
    if out.len() > 1 {
        let (a, b) = (out[0], out[out.len() - 1]);
        if a.x == b.x && a.y == b.y {
            out.pop();
        }
    }
    for side in 0..4 {
        if out.is_empty() {
            break;
        }
        let input = std::mem::take(&mut out);
        let inside = |v: &Vertex| match side {
            0 => v.x >= rect.x0,
            1 => v.x <= rect.x1,
            2 => v.y >= rect.y0,
            _ => v.y <= rect.y1,
        };
        // Where the edge `a -> b` crosses the side, on it exactly.
        let cross = |a: &Vertex, b: &Vertex| match side {
            0 | 1 => {
                let x = if side == 0 { rect.x0 } else { rect.x1 };
                Vertex::at(x, a.y + (x - a.x) / (b.x - a.x) * (b.y - a.y))
            }
            _ => {
                let y = if side == 2 { rect.y0 } else { rect.y1 };
                Vertex::at(a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x), y)
            }
        };
        for (i, cur) in input.iter().enumerate() {
            let prev = &input[(i + input.len() - 1) % input.len()];
            match (inside(cur), inside(prev)) {
                (true, true) => out.push(*cur),
                (true, false) => {
                    out.push(cross(prev, cur));
                    out.push(*cur);
                }
                (false, true) => out.push(cross(prev, cur)),
                (false, false) => {}
            }
        }
    }
    out.dedup_by(|b, a| a.x == b.x && a.y == b.y);
    if out.len() > 1 && out[0].x == out[out.len() - 1].x && out[0].y == out[out.len() - 1].y {
        out.pop();
    }
    if out.len() < 3 {
        return Vec::new();
    }
    let n = out.len();
    for i in 0..n {
        let (a, b) = (out[i], out[(i + 1) % n]);
        let on_a_side = (a.x == rect.x0 && b.x == rect.x0)
            || (a.x == rect.x1 && b.x == rect.x1)
            || (a.y == rect.y0 && b.y == rect.y0)
            || (a.y == rect.y1 && b.y == rect.y1);
        if on_a_side {
            out[i].flags |= node_flag::CLIPPED as u8;
        }
    }
    out
}

/// The vertices of one part of a path, curves turned into straight segments.
///
/// `coords` are `(x, y, flags)` as a map stores them: a curve is a vertex
/// flagged [`node_flag::CURVE_START`], then its two control points and its end.
/// Each curve becomes enough segments to be within `tolerance` grid units of
/// it; the vertices that were in the path keep their flags (minus the curve
/// flag), the new ones have none.
pub fn flatten(coords: &[(f64, f64, i32)], tolerance: f64) -> Vec<Vertex> {
    let mut out: Vec<Vertex> = Vec::with_capacity(coords.len());
    let mut i = 0;
    while i < coords.len() {
        let (x, y, flags) = coords[i];
        out.push(Vertex {
            x,
            y,
            flags: (flags & !node_flag::CURVE_START) as u8,
        });
        if flags & node_flag::CURVE_START != 0 && i + 3 < coords.len() {
            let [p0, p1, p2, p3] = [0, 1, 2, 3].map(|k| (coords[i + k].0, coords[i + k].1));
            // |B''| <= 6 * the larger second difference, and the distance
            // between a curve and its chords is at most |B''| / (8 n^2).
            let second = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
                (a.0 - 2.0 * b.0 + c.0).hypot(a.1 - 2.0 * b.1 + c.1)
            };
            let bound = 6.0 * second(p0, p1, p2).max(second(p1, p2, p3));
            let n = ((bound / (8.0 * tolerance.max(1e-9))).sqrt().ceil() as usize).clamp(1, 256);
            for k in 1..n {
                let t = k as f64 / n as f64;
                let s = 1.0 - t;
                let (a, b, c, d) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
                out.push(Vertex::at(
                    a * p0.0 + b * p1.0 + c * p2.0 + d * p3.0,
                    a * p0.1 + b * p1.1 + c * p2.1 + d * p3.1,
                ));
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    out
}

/// Fewer vertices for a path, none of them more than `tolerance` from it
/// (Douglas and Peucker). A vertex with any flag is kept, as are the first
/// and the last: a dash point, a gap, the end of a hole or a close point is
/// what the path means there, not just a bend.
pub fn simplify(vertices: &[Vertex], tolerance: f64) -> Vec<Vertex> {
    let n = vertices.len();
    if n < 3 {
        return vertices.to_vec();
    }
    let anchors: Vec<usize> = (0..n)
        .filter(|&i| i == 0 || i == n - 1 || vertices[i].flags != 0)
        .collect();
    let mut keep = vec![false; n];
    for &a in &anchors {
        keep[a] = true;
    }
    let mut stack: Vec<(usize, usize)> = anchors.windows(2).map(|w| (w[0], w[1])).collect();
    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo + 1 {
            continue;
        }
        let (p, q) = (&vertices[lo], &vertices[hi]);
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let l2 = dx * dx + dy * dy;
        let (mut worst, mut at) = (0.0f64, lo);
        for (i, v) in vertices.iter().enumerate().take(hi).skip(lo + 1) {
            let t = if l2 > 0.0 {
                (((v.x - p.x) * dx + (v.y - p.y) * dy) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = (v.x - (p.x + t * dx)).hypot(v.y - (p.y + t * dy));
            if d > worst {
                (worst, at) = (d, i);
            }
        }
        if worst > tolerance {
            keep[at] = true;
            stack.push((lo, at));
            stack.push((at, hi));
        }
    }
    vertices
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(v, _)| *v)
        .collect()
}

/// A segment of a path, curves kept: straight, or a cubic Bézier curve.
///
/// What [`clip_curved_line`] and [`clip_curved_ring`] cut, where a path is cut to a
/// box without its curves turned into straight segments: a piece of a curve is the
/// same curve there (de Casteljau), and a path cut so and put back together (where a
/// tile's piece meets its neighbour's) is the path it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// Start, first and second control points, end; of a straight one, the start
    /// twice and the end twice.
    pub p: [(f64, f64); 4],
    /// Whether it is a curve.
    pub curved: bool,
    /// The [`node_flag`] bits of the node it leaves from, but those of where parts
    /// and curves begin and end ([`node_flag::CURVE_START`],
    /// [`node_flag::CLOSE_POINT`], [`node_flag::HOLE_POINT`]), which the segments
    /// say.
    pub flags: u8,
    /// Those of the node it ends at.
    pub end_flags: u8,
    /// Made by a cut, along the edge of the box ([`clip_curved_ring`]): not an edge
    /// of the map.
    pub cut: bool,
}

impl Segment {
    /// A straight segment from `a` to `b`.
    pub fn line(a: (f64, f64), b: (f64, f64)) -> Segment {
        Segment {
            p: [a, a, b, b],
            curved: false,
            flags: 0,
            end_flags: 0,
            cut: false,
        }
    }

    /// Where it starts.
    pub fn start(&self) -> (f64, f64) {
        self.p[0]
    }

    /// Where it ends.
    pub fn end(&self) -> (f64, f64) {
        self.p[3]
    }

    /// Its point at `t` (0 its start, 1 its end).
    pub fn at(&self, t: f64) -> (f64, f64) {
        let [p0, p1, p2, p3] = self.p;
        if !self.curved {
            return (p0.0 + t * (p3.0 - p0.0), p0.1 + t * (p3.1 - p0.1));
        }
        let s = 1.0 - t;
        let (a, b, c, d) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
        (
            a * p0.0 + b * p1.0 + c * p2.0 + d * p3.0,
            a * p0.1 + b * p1.1 + c * p2.1 + d * p3.1,
        )
    }

    /// The two pieces of it either side of `t`, the same curve (de Casteljau). The
    /// new node between them has no flags; a cut's pieces are cuts.
    pub fn split(&self, t: f64) -> (Segment, Segment) {
        let lerp = |a: (f64, f64), b: (f64, f64)| (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
        let [p0, p1, p2, p3] = self.p;
        let (left, right) = if self.curved {
            let (a, b, c) = (lerp(p0, p1), lerp(p1, p2), lerp(p2, p3));
            let (d, e) = (lerp(a, b), lerp(b, c));
            let m = lerp(d, e);
            ([p0, a, d, m], [m, e, c, p3])
        } else {
            let m = lerp(p0, p3);
            ([p0, p0, m, m], [m, m, p3, p3])
        };
        (
            Segment {
                p: left,
                end_flags: 0,
                ..*self
            },
            Segment {
                p: right,
                flags: 0,
                ..*self
            },
        )
    }

    /// Its coordinate `axis` (0 x, 1 y) at its start, two control points and end.
    fn on(&self, axis: usize) -> [f64; 4] {
        self.p.map(|p| if axis == 0 { p.0 } else { p.1 })
    }

    /// The parameters strictly between 0 and 1 where its coordinate `axis` crosses
    /// `c` (a tangent touching it is not a crossing), in order.
    fn crossings(&self, axis: usize, c: f64) -> Vec<f64> {
        const EDGE: f64 = 1e-12;
        let q = self.on(axis);
        let (lo, hi) = q
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        if lo > c || hi < c {
            return Vec::new();
        }
        if !self.curved {
            let d = q[3] - q[0];
            if d == 0.0 {
                return Vec::new();
            }
            let t = (c - q[0]) / d;
            return if t > EDGE && t < 1.0 - EDGE {
                vec![t]
            } else {
                Vec::new()
            };
        }
        // f(t) = a t³ + b t² + k t + d, cut where it is monotone (between the roots
        // of its derivative), each piece with a change of sign halved to its root.
        let a = -q[0] + 3.0 * q[1] - 3.0 * q[2] + q[3];
        let b = 3.0 * q[0] - 6.0 * q[1] + 3.0 * q[2];
        let k = -3.0 * q[0] + 3.0 * q[1];
        let d = q[0] - c;
        let f = |t: f64| ((a * t + b) * t + k) * t + d;
        let mut bounds = vec![0.0, 1.0];
        let (qa, qb, qc) = (3.0 * a, 2.0 * b, k);
        let scale = qa.abs().max(qb.abs()).max(qc.abs());
        if scale > 0.0 {
            if qa.abs() <= 1e-12 * scale {
                if qb != 0.0 {
                    bounds.push(-qc / qb);
                }
            } else {
                let disc = qb * qb - 4.0 * qa * qc;
                if disc >= 0.0 {
                    let s = disc.sqrt();
                    bounds.push((-qb - s) / (2.0 * qa));
                    bounds.push((-qb + s) / (2.0 * qa));
                }
            }
        }
        bounds.retain(|t| (0.0..=1.0).contains(t));
        bounds.sort_by(f64::total_cmp);
        let mut out = Vec::new();
        for w in bounds.windows(2) {
            let (mut l, mut r) = (w[0], w[1]);
            let (fl, fr) = (f(l), f(r));
            if fl == 0.0 || fr == 0.0 || (fl < 0.0) == (fr < 0.0) {
                continue;
            }
            for _ in 0..64 {
                let m = 0.5 * (l + r);
                if (f(m) < 0.0) == (fl < 0.0) {
                    l = m;
                } else {
                    r = m;
                }
            }
            let t = 0.5 * (l + r);
            if t > EDGE && t < 1.0 - EDGE {
                out.push(t);
            }
        }
        // A crossing at a bound itself (f exactly 0 there), between two signs.
        for w in bounds.windows(3) {
            let t = w[1];
            if f(t) == 0.0 && (f(w[0]) < 0.0) != (f(w[2]) < 0.0) && t > EDGE && t < 1.0 - EDGE {
                out.push(t);
            }
        }
        out.sort_by(f64::total_cmp);
        out
    }

    /// Itself cut at each crossing of `axis` with `c` (several, along the box's
    /// edges), the new nodes on the edge exactly.
    fn cut_at(&self, cuts: &mut Vec<(f64, usize, f64)>) -> Vec<Segment> {
        cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
        cuts.dedup_by(|b, a| b.0 - a.0 < 1e-12);
        let mut out = Vec::with_capacity(cuts.len() + 1);
        let mut rest = *self;
        let mut done = 0.0;
        for &(t, axis, c) in cuts.iter() {
            let (mut left, mut right) = rest.split((t - done) / (1.0 - done));
            let snap = |p: &mut (f64, f64)| {
                if axis == 0 {
                    p.0 = c;
                } else {
                    p.1 = c;
                }
            };
            snap(&mut left.p[3]);
            snap(&mut right.p[0]);
            if !left.curved {
                left.p[2] = left.p[3];
                right.p[1] = right.p[0];
            }
            out.push(left);
            rest = right;
            done = t;
        }
        out.push(rest);
        out
    }

    fn length(&self) -> f64 {
        let [p0, p1, p2, p3] = self.p;
        let d = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0).hypot(b.1 - a.1);
        if self.curved {
            d(p0, p1) + d(p1, p2) + d(p2, p3)
        } else {
            d(p0, p3)
        }
    }
}

/// The segments of one part of a path: `coords` as a map stores them (a curve is a
/// node flagged [`node_flag::CURVE_START`], its two control points and its end).
/// `closed`: a ring, which goes back to its first node (straight, where its last is
/// not there).
pub fn segments(coords: &[(f64, f64, i32)], closed: bool) -> Vec<Segment> {
    let structure = node_flag::CURVE_START | node_flag::CLOSE_POINT | node_flag::HOLE_POINT;
    let kept = |f: i32| (f & !structure) as u8;
    let mut out = Vec::with_capacity(coords.len());
    let mut i = 0;
    while i + 1 < coords.len() {
        let (x, y, f) = coords[i];
        let curved = f & node_flag::CURVE_START != 0 && i + 3 < coords.len();
        let n = if curved { 3 } else { 1 };
        let end = coords[i + n];
        let p = if curved {
            [
                (x, y),
                (coords[i + 1].0, coords[i + 1].1),
                (coords[i + 2].0, coords[i + 2].1),
                (end.0, end.1),
            ]
        } else {
            [(x, y), (x, y), (end.0, end.1), (end.0, end.1)]
        };
        out.push(Segment {
            p,
            curved,
            flags: kept(f),
            end_flags: kept(end.2),
            cut: false,
        });
        i += n;
    }
    if let (true, Some(first), Some(last)) = (closed, coords.first(), coords.last()) {
        if (first.0, first.1) != (last.0, last.1) {
            out.push(Segment {
                flags: kept(last.2),
                end_flags: kept(first.2),
                ..Segment::line((last.0, last.1), (first.0, first.1))
            });
        }
    }
    out.retain(|s| s.length() > 0.0);
    out
}

/// The nodes of `segments`, one after the other, as a map stores them: a curve's
/// start flagged [`node_flag::CURVE_START`], a cut's start [`node_flag::CLIPPED`],
/// and the last segment's end at the end.
pub fn coords_of(segments: &[Segment]) -> Vec<(f64, f64, i32)> {
    let mut out = Vec::with_capacity(segments.len() * 2 + 1);
    for s in segments {
        let mut f = i32::from(s.flags);
        if s.curved {
            f |= node_flag::CURVE_START;
        }
        if s.cut {
            f |= node_flag::CLIPPED;
        }
        out.push((s.p[0].0, s.p[0].1, f));
        if s.curved {
            out.push((s.p[1].0, s.p[1].1, 0));
            out.push((s.p[2].0, s.p[2].1, 0));
        }
    }
    if let Some(s) = segments.last() {
        out.push((s.p[3].0, s.p[3].1, i32::from(s.end_flags)));
    }
    out
}

/// The edges of the box: the axis (0 x, 1 y), where, and whether inside is above it.
fn sides(rect: &Rect) -> [(usize, f64, bool); 4] {
    [
        (0, rect.x0, true),
        (0, rect.x1, false),
        (1, rect.y0, true),
        (1, rect.y1, false),
    ]
}

/// A part of a line inside the box, its curves kept.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvedPiece {
    /// At least one.
    pub segments: Vec<Segment>,
    /// Whether its start is a cut (the line comes into the box there) rather than
    /// the line's own start.
    pub start_cut: bool,
    /// Whether its end is a cut rather than the line's own end.
    pub end_cut: bool,
}

/// The parts of the line `segments` (one after the other, no gap) inside `rect`, in
/// order, as [`clip_line`] cuts a polyline but with its curves kept: each cut where
/// it crosses the edge.
pub fn clip_curved_line(segments: &[Segment], rect: &Rect) -> Vec<CurvedPiece> {
    let grown = Rect {
        x0: rect.x0 - 1e-7,
        y0: rect.y0 - 1e-7,
        x1: rect.x1 + 1e-7,
        y1: rect.y1 + 1e-7,
    };
    let mut pieces = Vec::new();
    let mut current: Option<CurvedPiece> = None;
    let mut first = true;
    for s in segments {
        let mut cuts: Vec<(f64, usize, f64)> = sides(rect)
            .iter()
            .flat_map(|&(axis, c, _)| s.crossings(axis, c).into_iter().map(move |t| (t, axis, c)))
            .collect();
        for sub in s.cut_at(&mut cuts) {
            let mid = sub.at(0.5);
            if grown.contains(mid.0, mid.1) {
                current
                    .get_or_insert_with(|| CurvedPiece {
                        segments: Vec::new(),
                        start_cut: !first,
                        end_cut: false,
                    })
                    .segments
                    .push(sub);
            } else if let Some(mut piece) = current.take() {
                piece.end_cut = true;
                pieces.push(piece);
            }
            first = false;
        }
    }
    pieces.extend(current);
    pieces
}

/// The ring `segments` (its last ending where its first starts) cut to `rect`, as
/// [`clip_ring`] cuts a polygon (one side of the box after the other), its curves
/// kept: each cut where it crosses the edge, and the ring closed along the edge
/// between where it leaves the box and where it comes back, those segments
/// [`Segment::cut`]. Empty where nothing of it is inside.
pub fn clip_curved_ring(segments: &[Segment], rect: &Rect) -> Vec<Segment> {
    let mut ring: Vec<Segment> = segments.to_vec();
    for (axis, c, above) in sides(rect) {
        if ring.is_empty() {
            break;
        }
        let inside = |p: (f64, f64)| {
            let v = if axis == 0 { p.0 } else { p.1 };
            if above {
                v >= c - 1e-7
            } else {
                v <= c + 1e-7
            }
        };
        let mut sub: Vec<(Segment, bool)> = Vec::new();
        for s in &ring {
            let mut cuts: Vec<(f64, usize, f64)> = s
                .crossings(axis, c)
                .into_iter()
                .map(|t| (t, axis, c))
                .collect();
            for piece in s.cut_at(&mut cuts) {
                let mid = piece.at(0.5);
                sub.push((piece, inside(mid)));
            }
        }
        let kept: Vec<usize> = (0..sub.len()).filter(|&i| sub[i].1).collect();
        if kept.len() == sub.len() {
            continue;
        }
        let mut out = Vec::with_capacity(kept.len() + 2);
        for (k, &i) in kept.iter().enumerate() {
            out.push(sub[i].0);
            let j = kept[(k + 1) % kept.len()];
            if j != (i + 1) % sub.len() {
                // Out of the box and back: along its edge.
                let (a, b) = (sub[i].0.end(), sub[j].0.start());
                if a != b {
                    out.push(Segment {
                        cut: true,
                        ..Segment::line(a, b)
                    });
                }
            }
        }
        ring = out;
    }
    ring.retain(|s| s.length() > 1e-9);
    // An edge of the ring along the box's edge is not the map's either.
    for s in &mut ring {
        if !s.curved {
            let (a, b) = (s.start(), s.end());
            if (a.0 == rect.x0 && b.0 == rect.x0)
                || (a.0 == rect.x1 && b.0 == rect.x1)
                || (a.1 == rect.y0 && b.1 == rect.y0)
                || (a.1 == rect.y1 && b.1 == rect.y1)
            {
                s.cut = true;
            }
        }
    }
    let straight = ring.iter().filter(|s| !s.curved).count();
    if ring.len() < 2 || (straight == ring.len() && ring.len() < 3) {
        return Vec::new();
    }
    ring
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64) -> Vertex {
        Vertex::at(x, y)
    }

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
        Rect { x0, y0, x1, y1 }
    }

    fn length(vs: &[Vertex]) -> f64 {
        vs.windows(2)
            .map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y))
            .sum()
    }

    fn area(ring: &[Vertex]) -> f64 {
        let n = ring.len();
        (0..n)
            .map(|i| ring[i].x * ring[(i + 1) % n].y - ring[(i + 1) % n].x * ring[i].y)
            .sum::<f64>()
            / 2.0
    }

    /// A deterministic stream of numbers in `[0, 1)`.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn a_line_across_the_box_is_one_piece_cut_at_both_ends() {
        let pieces = clip_line(&[v(-10.0, 5.0), v(30.0, 5.0)], &rect(0.0, 0.0, 20.0, 10.0));
        assert_eq!(pieces.len(), 1);
        let p = &pieces[0];
        assert!(p.start_cut && p.end_cut);
        assert_eq!((p.vertices[0].x, p.vertices[1].x), (0.0, 20.0));
    }

    #[test]
    fn a_line_inside_is_whole_and_has_real_ends() {
        let line = [v(1.0, 1.0), v(5.0, 5.0), v(9.0, 1.0)];
        let pieces = clip_line(&line, &rect(0.0, 0.0, 20.0, 10.0));
        assert_eq!(pieces.len(), 1);
        assert!(!pieces[0].start_cut && !pieces[0].end_cut);
        assert_eq!(pieces[0].vertices.len(), 3);
    }

    #[test]
    fn a_line_outside_is_nothing() {
        assert!(clip_line(&[v(30.0, 0.0), v(40.0, 9.0)], &rect(0.0, 0.0, 20.0, 10.0)).is_empty());
    }

    #[test]
    fn a_line_that_leaves_and_returns_is_two_pieces_cut_at_the_right_ends() {
        // In at the left, out at the top, back in at the top, out at the right.
        let line = [v(5.0, 5.0), v(5.0, 15.0), v(15.0, 15.0), v(15.0, 5.0)];
        let pieces = clip_line(&line, &rect(0.0, 0.0, 20.0, 10.0));
        assert_eq!(pieces.len(), 2);
        assert!(!pieces[0].start_cut && pieces[0].end_cut);
        assert!(pieces[1].start_cut && !pieces[1].end_cut);
    }

    #[test]
    fn the_pieces_over_a_partition_add_up_to_the_line() {
        let mut rng = Lcg(7);
        let tiles = [
            rect(0.0, 0.0, 50.0, 50.0),
            rect(50.0, 0.0, 100.0, 50.0),
            rect(0.0, 50.0, 50.0, 100.0),
            rect(50.0, 50.0, 100.0, 100.0),
        ];
        let world = rect(0.0, 0.0, 100.0, 100.0);
        for _ in 0..200 {
            let line: Vec<Vertex> = (0..12)
                .map(|_| v(rng.next() * 160.0 - 30.0, rng.next() * 160.0 - 30.0))
                .collect();
            let inside: f64 = clip_line(&line, &world)
                .iter()
                .map(|p| length(&p.vertices))
                .sum();
            let parts: f64 = tiles
                .iter()
                .flat_map(|t| clip_line(&line, t))
                .map(|p| length(&p.vertices))
                .sum();
            assert!((inside - parts).abs() < 1e-6, "{inside} vs {parts}");
        }
    }

    #[test]
    fn a_ring_inside_is_untouched_and_has_no_cut_edges() {
        let ring = [v(1.0, 1.0), v(9.0, 1.0), v(9.0, 9.0), v(1.0, 9.0)];
        let clipped = clip_ring(&ring, &rect(0.0, 0.0, 20.0, 20.0));
        assert_eq!(clipped.len(), 4);
        assert!(clipped.iter().all(|c| c.flags == 0));
    }

    #[test]
    fn a_ring_across_the_edge_has_one_cut_edge_on_it() {
        let ring = [v(5.0, 2.0), v(15.0, 2.0), v(15.0, 8.0), v(5.0, 8.0)];
        let clipped = clip_ring(&ring, &rect(0.0, 0.0, 10.0, 10.0));
        assert!((area(&clipped).abs() - 5.0 * 6.0).abs() < 1e-9);
        let cut: Vec<&Vertex> = clipped
            .iter()
            .filter(|c| c.flags & node_flag::CLIPPED as u8 != 0)
            .collect();
        assert_eq!(cut.len(), 1);
        assert_eq!(cut[0].x, 10.0);
    }

    #[test]
    fn a_ring_around_the_box_fills_it_and_a_ring_beside_it_is_nothing() {
        let around = [v(-5.0, -5.0), v(25.0, -5.0), v(25.0, 25.0), v(-5.0, 25.0)];
        let clipped = clip_ring(&around, &rect(0.0, 0.0, 10.0, 10.0));
        assert!((area(&clipped).abs() - 100.0).abs() < 1e-9);
        assert!(clipped
            .iter()
            .all(|c| c.flags & node_flag::CLIPPED as u8 != 0));
        let beside = [v(20.0, 0.0), v(30.0, 0.0), v(30.0, 10.0)];
        assert!(clip_ring(&beside, &rect(0.0, 0.0, 10.0, 10.0)).is_empty());
    }

    #[test]
    fn the_rings_over_a_partition_add_up_to_the_area() {
        let mut rng = Lcg(11);
        let tiles = [
            rect(0.0, 0.0, 50.0, 50.0),
            rect(50.0, 0.0, 100.0, 50.0),
            rect(0.0, 50.0, 50.0, 100.0),
            rect(50.0, 50.0, 100.0, 100.0),
        ];
        for _ in 0..200 {
            // A star-shaped polygon around a random centre, with concave dents.
            let (cx, cy) = (30.0 + rng.next() * 40.0, 30.0 + rng.next() * 40.0);
            let n = 5 + (rng.next() * 12.0) as usize;
            let ring: Vec<Vertex> = (0..n)
                .map(|k| {
                    let angle = k as f64 / n as f64 * std::f64::consts::TAU;
                    let radius = 5.0 + rng.next() * 40.0;
                    v(cx + radius * angle.cos(), cy + radius * angle.sin())
                })
                .collect();
            let whole = area(&ring).abs();
            let world = rect(-1000.0, -1000.0, 1000.0, 1000.0);
            let in_world: f64 = area(&clip_ring(&ring, &world)).abs();
            assert!((whole - in_world).abs() < 1e-6);
            let parts: f64 = tiles
                .iter()
                .map(|t| area(&clip_ring(&ring, t)))
                .sum::<f64>()
                .abs();
            let clipped_to_all = area(&clip_ring(&ring, &rect(0.0, 0.0, 100.0, 100.0))).abs();
            assert!(
                (clipped_to_all - parts).abs() < 1e-6,
                "{clipped_to_all} vs {parts}"
            );
        }
    }

    #[test]
    fn a_curve_becomes_segments_and_keeps_its_ends_and_flags() {
        let coords = [
            (0.0, 0.0, node_flag::CURVE_START | node_flag::DASH_POINT),
            (0.0, 100.0, 0),
            (100.0, 100.0, 0),
            (100.0, 0.0, node_flag::DASH_POINT),
            (200.0, 0.0, 0),
        ];
        let flat = flatten(&coords, 0.5);
        assert!(flat.len() > 5);
        assert_eq!((flat[0].x, flat[0].y), (0.0, 0.0));
        assert_eq!(flat[0].flags, node_flag::DASH_POINT as u8);
        let end = flat
            .iter()
            .position(|f| f.x == 100.0 && f.y == 0.0)
            .unwrap();
        assert_eq!(flat[end].flags, node_flag::DASH_POINT as u8);
        assert_eq!(flat.last().unwrap().x, 200.0);
        // Every vertex is on the curve to within the tolerance: x(t), y(t).
        for f in &flat[1..end] {
            let near = (0..=2000).any(|k| {
                let t = f64::from(k) / 2000.0;
                let s = 1.0 - t;
                let x = 3.0 * s * t * t * 100.0 + t * t * t * 100.0;
                let y = 3.0 * s * s * t * 100.0 + 3.0 * s * t * t * 100.0;
                (x - f.x).hypot(y - f.y) < 0.2
            });
            assert!(near, "{f:?}");
        }
    }

    #[test]
    fn simplifying_drops_what_is_within_the_tolerance_and_keeps_the_flagged() {
        let mut line: Vec<Vertex> = (0..11).map(|i| v(f64::from(i), 0.0)).collect();
        line[5].y = 0.4; // a small bump
        line[7].flags = node_flag::DASH_POINT as u8; // on the line, but meaningful
        let out = simplify(&line, 0.5);
        assert_eq!(out.len(), 3, "{out:?}");
        assert_eq!((out[0].x, out[1].x, out[2].x), (0.0, 7.0, 10.0));
        let out = simplify(&line, 0.1);
        assert!(out.iter().any(|p| p.x == 5.0), "the bump is kept at 0.1");
    }

    #[test]
    fn nothing_is_further_from_the_simplified_line_than_the_tolerance() {
        let mut rng = Lcg(5);
        for _ in 0..100 {
            let line: Vec<Vertex> = (0..60)
                .map(|i| v(f64::from(i) * 3.0, rng.next() * 8.0))
                .collect();
            let out = simplify(&line, 2.0);
            assert!(out.len() < line.len());
            assert_eq!((out[0], out[out.len() - 1]), (line[0], line[59]));
            for p in &line {
                let near = out.windows(2).any(|w| {
                    let (dx, dy) = (w[1].x - w[0].x, w[1].y - w[0].y);
                    let t = (((p.x - w[0].x) * dx + (p.y - w[0].y) * dy) / (dx * dx + dy * dy))
                        .clamp(0.0, 1.0);
                    (p.x - (w[0].x + t * dx)).hypot(p.y - (w[0].y + t * dy)) <= 2.0 + 1e-9
                });
                assert!(near, "{p:?}");
            }
        }
    }

    #[test]
    fn a_straight_path_is_not_changed_by_flattening() {
        let coords = [(0.0, 0.0, 0), (5.0, 5.0, 0), (9.0, 1.0, 0)];
        assert_eq!(flatten(&coords, 0.5).len(), 3);
    }

    /// The area of a ring of segments, its curves followed closely.
    fn curved_area(ring: &[Segment]) -> f64 {
        let pts: Vec<(f64, f64)> = ring
            .iter()
            .flat_map(|s| (0..64).map(move |k| s.at(f64::from(k) / 64.0)))
            .collect();
        let n = pts.len();
        (0..n)
            .map(|i| pts[i].0 * pts[(i + 1) % n].1 - pts[(i + 1) % n].0 * pts[i].1)
            .sum::<f64>()
            .abs()
            / 2.0
    }

    #[test]
    fn a_curve_cut_by_the_box_is_the_same_curve_inside() {
        let coords = [
            (-50.0, 50.0, node_flag::CURVE_START | node_flag::DASH_POINT),
            (0.0, -40.0, 0),
            (100.0, 140.0, 0),
            (150.0, 50.0, 0),
        ];
        let rect = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        let segs = segments(&coords, false);
        let pieces = clip_curved_line(&segs, &rect);
        assert_eq!(pieces.len(), 1, "{pieces:?}");
        let p = &pieces[0];
        assert!(p.start_cut && p.end_cut);
        assert!(p.segments.iter().all(|s| s.curved));
        // Its ends on the box's edges, and every point of it on the curve.
        assert_eq!(p.segments[0].start().0, 0.0);
        assert_eq!(p.segments.last().unwrap().end().0, 100.0);
        for s in &p.segments {
            for k in 0..=20 {
                let q = s.at(f64::from(k) / 20.0);
                let on = (0..=4000).any(|j| {
                    let r = segs[0].at(f64::from(j) / 4000.0);
                    (r.0 - q.0).hypot(r.1 - q.1) < 0.1
                });
                assert!(on, "{q:?}");
                assert!(rect.contains(q.0, q.1) || q.0.abs() < 1e-6 || (q.0 - 100.0).abs() < 1e-6);
            }
        }
        // The nodes: a curve's start, its two control points and its end.
        let c = coords_of(&p.segments);
        assert_eq!(c.len(), 4);
        assert_eq!(c[0].2, node_flag::CURVE_START);
    }

    #[test]
    fn a_curved_ring_cut_by_the_box_keeps_its_curves_and_its_area_inside() {
        // A circle of four curves round (50, 0), half of it above the box's top.
        let k = 0.552_284_75 * 60.0;
        let (cx, cy, r) = (50.0, 0.0, 60.0);
        let coords = [
            (cx + r, cy, node_flag::CURVE_START),
            (cx + r, cy + k, 0),
            (cx + k, cy + r, 0),
            (cx, cy + r, node_flag::CURVE_START),
            (cx - k, cy + r, 0),
            (cx - r, cy + k, 0),
            (cx - r, cy, node_flag::CURVE_START),
            (cx - r, cy - k, 0),
            (cx - k, cy - r, 0),
            (cx, cy - r, node_flag::CURVE_START),
            (cx + k, cy - r, 0),
            (cx + r, cy - k, 0),
            (cx + r, cy, node_flag::CLOSE_POINT),
        ];
        let rect = Rect {
            x0: -100.0,
            y0: 0.0,
            x1: 200.0,
            y1: 200.0,
        };
        let ring = clip_curved_ring(&segments(&coords, true), &rect);
        assert_eq!(ring.iter().filter(|s| s.curved).count(), 2, "{ring:?}");
        assert_eq!(ring.iter().filter(|s| s.cut).count(), 1, "{ring:?}");
        let half = std::f64::consts::PI * r * r / 2.0;
        assert!(
            (curved_area(&ring) - half).abs() < half * 0.002,
            "{}",
            curved_area(&ring)
        );
        // As the flattened ring cut so.
        let flat = clip_ring(&flatten(&coords, 0.01), &rect);
        let n = flat.len();
        let flat_area = (0..n)
            .map(|i| flat[i].x * flat[(i + 1) % n].y - flat[(i + 1) % n].x * flat[i].y)
            .sum::<f64>()
            .abs()
            / 2.0;
        assert!((curved_area(&ring) - flat_area).abs() < 1.0, "{flat_area}");
    }

    #[test]
    fn a_ring_cut_with_its_curves_has_the_area_the_flattened_one_has() {
        let mut rng = Lcg(11);
        let rect = Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        for _ in 0..200 {
            // A wobbly ring of curves round a random middle, often across the box.
            let (cx, cy) = (rng.next() * 160.0 - 30.0, rng.next() * 160.0 - 30.0);
            let n = 5;
            let mut coords = Vec::new();
            for i in 0..n {
                let a = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                let r = 20.0 + rng.next() * 40.0;
                let p = (cx + r * a.cos(), cy + r * a.sin());
                coords.push((p.0, p.1, node_flag::CURVE_START));
                coords.push((
                    p.0 + rng.next() * 30.0 - 15.0,
                    p.1 + rng.next() * 30.0 - 15.0,
                    0,
                ));
                coords.push((
                    p.0 + rng.next() * 30.0 - 15.0,
                    p.1 + rng.next() * 30.0 - 15.0,
                    0,
                ));
            }
            let first = coords[0];
            coords.push((first.0, first.1, node_flag::CLOSE_POINT));
            let ring = clip_curved_ring(&segments(&coords, true), &rect);
            let flat = clip_ring(&flatten(&coords, 0.005), &rect);
            let m = flat.len();
            let flat_area = (0..m)
                .map(|i| flat[i].x * flat[(i + 1) % m].y - flat[(i + 1) % m].x * flat[i].y)
                .sum::<f64>()
                .abs()
                / 2.0;
            let area = if ring.is_empty() {
                0.0
            } else {
                curved_area(&ring)
            };
            assert!((area - flat_area).abs() < 2.0, "{area} vs {flat_area}");
            for s in &ring {
                for k in 0..=8 {
                    let q = s.at(f64::from(k) / 8.0);
                    assert!(
                        q.0 > -1e-6 && q.0 < 100.0 + 1e-6 && q.1 > -1e-6 && q.1 < 100.0 + 1e-6,
                        "{q:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_straight_ring_is_cut_as_clip_ring_cuts_it() {
        let ring = [
            v(-10.0, 20.0),
            v(50.0, 20.0),
            v(50.0, 120.0),
            v(-10.0, 120.0),
        ];
        let rect = rect(0.0, 0.0, 100.0, 100.0);
        let coords: Vec<(f64, f64, i32)> = ring.iter().map(|p| (p.x, p.y, 0)).collect();
        let curved = clip_curved_ring(&segments(&coords, true), &rect);
        let flat = clip_ring(&ring, &rect);
        assert_eq!(curved.len(), flat.len());
        assert_eq!(
            curved.iter().filter(|s| s.cut).count(),
            flat.iter().filter(|p| p.flags != 0).count()
        );
    }
}
