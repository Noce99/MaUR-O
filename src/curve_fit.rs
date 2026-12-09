//! Tidying a polyline worked out by boolean operations: its runs of short,
//! gently turning edges (an arc a buffer was rounded with, the offset of a
//! curve that was flattened first) fitted with cubic beziers, the rest thinned.
//!
//! A shape cut from another, or off a line grown to the width it is drawn,
//! comes out of the boolean operations as straight edges only: where it follows
//! a rounded end or a curve, as hundreds of points a few thousandths of a mm
//! apart, some of them in the same place. Stored so, they are many times the
//! nodes the map had, and a renderer that joins a line's edges mitred (an
//! area's outline) turns a corner at each, some of them on an edge of no length.
//! [`tidy`] gives them back as Mapper's own curves would be: a few beziers, and
//! straight edges where the shape is straight.
//!
//! The fitting is Schneider's ("An algorithm for automatically fitting digitized
//! curves", Graphics Gems, 1990), as `examples/curve_fit.rs` measured it.

/// A point, in mm of paper as a map's coordinates are.
pub(crate) type P = [f64; 2];

/// What follows a run's first point: a straight edge to a point, or a curve
/// through two control points to one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Step {
    Line(P),
    Curve(P, P, P),
}

/// How far, in mm, the tidied run may lie from the points it was given: Mapper's
/// own error flattening a curve ([`crate::geometry::BEZIER_ERROR`]).
pub(crate) const ERROR: f64 = crate::geometry::BEZIER_ERROR;

/// Points nearer than this (mm) to the last one kept are one.
const SAME: f64 = 1e-3;

/// A turn sharper than this (radians) is a corner, which no curve goes round: a
/// buffer rounds in steps of 0.2.
const CORNER: f64 = 0.5;

/// An edge longer than this (mm) is a straight edge of its own, not a piece of
/// a curve: one flattened within [`ERROR`] is under 2 mm unless the curve's
/// radius is over 100 mm.
const LONG: f64 = 2.0;

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn mul(a: P, s: f64) -> P {
    [a[0] * s, a[1] * s]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn len(a: P) -> f64 {
    dot(a, a).sqrt()
}
fn norm(a: P) -> P {
    let l = len(a);
    if l > 0.0 {
        mul(a, 1.0 / l)
    } else {
        a
    }
}

/// The run from `points[0]` to its last point, tidied: the points nearer than
/// [`SAME`] made one, its smooth stretches fitted with beziers where that takes
/// fewer coordinates, and the rest thinned (Douglas and Peucker), all within
/// [`ERROR`]. Its ends are kept where they are, so that it meets what is either
/// side; so is every corner.
pub(crate) fn tidy(points: &[P]) -> Vec<Step> {
    let Some((&end, inner)) = points.split_last() else {
        return Vec::new();
    };
    let mut p = vec![points[0]];
    for &q in inner.iter().skip(1) {
        if len(sub(q, p[p.len() - 1])) > SAME {
            p.push(q);
        }
    }
    while p.len() > 1 && len(sub(end, p[p.len() - 1])) <= SAME {
        p.pop();
    }
    p.push(end);

    // Where a curve cannot go on through: a corner, or either side of a long edge.
    let long = |k: usize| len(sub(p[k + 1], p[k])) > LONG;
    let breaks = |k: usize| {
        let (a, b) = (sub(p[k], p[k - 1]), sub(p[k + 1], p[k]));
        let turn = (a[0] * b[1] - a[1] * b[0]).atan2(dot(a, b)).abs();
        long(k - 1) || long(k) || turn > CORNER
    };
    let mut steps = Vec::new();
    let mut s = 0;
    for k in 1..p.len() {
        if k + 1 < p.len() && !breaks(k) {
            continue;
        }
        let piece = &p[s..=k];
        let lines = thin(piece, ERROR);
        match fit(piece, ERROR) {
            Some(curves) if curves.len() * 3 < lines.len() - 1 => {
                steps.extend(curves.into_iter().map(|c| Step::Curve(c[1], c[2], c[3])));
            }
            _ => steps.extend(lines[1..].iter().map(|&q| Step::Line(q))),
        }
        s = k;
    }
    steps
}

/// The points of `points` Douglas and Peucker keep within `error`: its ends
/// always.
pub(crate) fn thin(points: &[P], error: f64) -> Vec<P> {
    let n = points.len();
    if n <= 2 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0, n - 1)];
    while let Some((a, b)) = stack.pop() {
        let (mut far, mut at) = (0.0, 0);
        for i in a + 1..b {
            let d = to_segment(points[i], points[a], points[b]);
            if d > far {
                (far, at) = (d, i);
            }
        }
        if far > error {
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
    (0..n).filter(|&i| keep[i]).map(|i| points[i]).collect()
}

/// How far `p` is from the segment `a`–`b`.
fn to_segment(p: P, a: P, b: P) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 {
        (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    len(sub(p, add(a, mul(ab, t))))
}

/// Beziers through `points`' ends that stay within `error` of the polyline,
/// each one's start, control points and end; `None` where the points are too
/// few to be a curve (four edges at least) or the beziers would wander off it.
pub(crate) fn fit(points: &[P], error: f64) -> Option<Vec<[P; 4]>> {
    let n = points.len();
    if n < 5 {
        return None;
    }
    let t1 = norm(sub(points[1], points[0]));
    let t2 = norm(sub(points[n - 2], points[n - 1]));
    let mut out = Vec::new();
    fit_cubics(points, t1, t2, error, &mut out);
    // Near the polyline between the points it was fitted at too.
    out.iter()
        .all(|b| strays(b, points) <= error * 1.5)
        .then_some(out)
}

fn at(b: &[P; 4], t: f64) -> P {
    let s = 1.0 - t;
    let (b0, b1, b2, b3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
    [
        b0 * b[0][0] + b1 * b[1][0] + b2 * b[2][0] + b3 * b[3][0],
        b0 * b[0][1] + b1 * b[1][1] + b2 * b[2][1] + b3 * b[3][1],
    ]
}

fn d1(b: &[P; 4], t: f64) -> P {
    let s = 1.0 - t;
    let q = [sub(b[1], b[0]), sub(b[2], b[1]), sub(b[3], b[2])];
    [
        3.0 * (s * s * q[0][0] + 2.0 * s * t * q[1][0] + t * t * q[2][0]),
        3.0 * (s * s * q[0][1] + 2.0 * s * t * q[1][1] + t * t * q[2][1]),
    ]
}

fn d2(b: &[P; 4], t: f64) -> P {
    let s = 1.0 - t;
    let q = [
        add(sub(b[2], mul(b[1], 2.0)), b[0]),
        add(sub(b[3], mul(b[2], 2.0)), b[1]),
    ];
    [
        6.0 * (s * q[0][0] + t * q[1][0]),
        6.0 * (s * q[0][1] + t * q[1][1]),
    ]
}

/// Each point's parameter by its distance along the polyline.
fn chord_params(points: &[P]) -> Vec<f64> {
    let mut u = vec![0.0];
    for i in 1..points.len() {
        u.push(u[i - 1] + len(sub(points[i], points[i - 1])));
    }
    let total = u[u.len() - 1].max(1e-12);
    u.iter().map(|v| v / total).collect()
}

/// The bezier from the first point to the last, leaving along `t1` and arriving
/// along `t2`, nearest the points at parameters `u` (least squares).
fn generate(points: &[P], u: &[f64], t1: P, t2: P) -> [P; 4] {
    let (first, last) = (points[0], points[points.len() - 1]);
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&p, &t) in points.iter().zip(u) {
        let s = 1.0 - t;
        let a1 = mul(t1, 3.0 * s * s * t);
        let a2 = mul(t2, 3.0 * s * t * t);
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);
        let base = add(
            mul(first, s * s * s + 3.0 * s * s * t),
            mul(last, 3.0 * s * t * t + t * t * t),
        );
        let rest = sub(p, base);
        x0 += dot(a1, rest);
        x1 += dot(a2, rest);
    }
    let det = c00 * c11 - c01 * c01;
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    let chord = len(sub(last, first));
    if al < 1e-6 * chord || ar < 1e-6 * chord {
        (al, ar) = (chord / 3.0, chord / 3.0);
    }
    [first, add(first, mul(t1, al)), add(last, mul(t2, ar)), last]
}

/// A better parameter for `p` on `b` than `u` (one Newton step).
fn newton(b: &[P; 4], p: P, u: f64) -> f64 {
    let d = sub(at(b, u), p);
    let (first, second) = (d1(b, u), d2(b, u));
    let den = dot(first, first) + dot(d, second);
    if den.abs() < 1e-12 {
        u
    } else {
        (u - dot(d, first) / den).clamp(0.0, 1.0)
    }
}

/// The square of the farthest a point lies from its place on `b`, and which.
fn worst(points: &[P], b: &[P; 4], u: &[f64]) -> (f64, usize) {
    let mut far = (0.0, points.len() / 2);
    for i in 1..points.len() - 1 {
        let d = sub(at(b, u[i]), points[i]);
        if dot(d, d) >= far.0 {
            far = (dot(d, d), i);
        }
    }
    far
}

/// How far `b` strays from the polyline `points` between them: what fitting
/// at the points alone does not see.
fn strays(b: &[P; 4], points: &[P]) -> f64 {
    (1..16)
        .map(|k| {
            let q = at(b, f64::from(k) / 16.0);
            points
                .windows(2)
                .map(|w| to_segment(q, w[0], w[1]))
                .fold(f64::MAX, f64::min)
        })
        .fold(0.0, f64::max)
}

fn fit_cubics(points: &[P], t1: P, t2: P, error: f64, out: &mut Vec<[P; 4]>) {
    let n = points.len();
    if n == 2 {
        // An edge of its own: straight, as it was.
        let d = sub(points[1], points[0]);
        out.push([
            points[0],
            add(points[0], mul(d, 1.0 / 3.0)),
            add(points[0], mul(d, 2.0 / 3.0)),
            points[1],
        ]);
        return;
    }
    let mut u = chord_params(points);
    let mut b = generate(points, &u, t1, t2);
    let (mut e, mut split) = worst(points, &b, &u);
    let good = |b: &[P; 4], e: f64| e < error * error && strays(b, points) <= error;
    if good(&b, e) {
        out.push(b);
        return;
    }
    if e < error * error * 16.0 {
        for _ in 0..6 {
            for i in 0..n {
                u[i] = newton(&b, points[i], u[i]);
            }
            b = generate(points, &u, t1, t2);
            (e, split) = worst(points, &b, &u);
            if good(&b, e) {
                out.push(b);
                return;
            }
        }
    }
    // Near at the points but straying between them: halved.
    if e < error * error {
        split = n / 2;
    }
    let centre = norm(sub(points[split - 1], points[split + 1]));
    fit_cubics(&points[..=split], t1, centre, error, out);
    fit_cubics(&points[split..], mul(centre, -1.0), t2, error, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter of a circle of radius `r` round the origin, in `n` edges.
    fn arc(r: f64, n: usize) -> Vec<P> {
        (0..=n)
            .map(|i| {
                let a = std::f64::consts::FRAC_PI_2 * i as f64 / n as f64;
                [r * a.cos(), r * a.sin()]
            })
            .collect()
    }

    #[test]
    fn an_arc_of_many_points_is_one_curve() {
        let points = arc(1.0, 40);
        let steps = tidy(&points);
        assert_eq!(steps.len(), 1, "{steps:?}");
        let Step::Curve(_, _, end) = steps[0] else {
            panic!("{steps:?}")
        };
        assert_eq!(end, points[40]);
    }

    #[test]
    fn points_in_the_same_place_are_one_and_a_straight_run_is_one_edge() {
        let points = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0005, 0.0],
            [2.0, 1e-4],
            [3.0, 0.0],
        ];
        assert_eq!(tidy(&points), vec![Step::Line([3.0, 0.0])]);
    }

    #[test]
    fn a_corner_is_kept_and_an_edge_stays_straight() {
        // A line grown round its end: along, round a quarter, along again.
        let mut points = vec![[-5.0, -0.5]];
        points.extend(arc(0.5, 12).into_iter().map(|[x, y]| [y, -x]));
        points.push([0.5, 5.0]);
        let steps = tidy(&points);
        assert_eq!(steps.len(), 3, "{steps:?}");
        assert_eq!(steps[0], Step::Line(points[1]));
        assert!(
            matches!(steps[1], Step::Curve(_, _, end) if end == points[13]),
            "{steps:?}"
        );
        assert_eq!(steps[2], Step::Line([0.5, 5.0]));
    }

    #[test]
    fn a_square_corner_is_never_rounded() {
        let points = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0]];
        assert_eq!(
            tidy(&points),
            vec![Step::Line([1.0, 0.0]), Step::Line([1.0, 1.0])]
        );
    }
}
