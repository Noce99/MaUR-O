//! A terrain mask as the shapes OrMaI's `/label/mask` draws masks with, so
//! that a network's answer can be proposed there and corrected by hand.
//!
//! OrMaI keeps a mask as `base` (`all` or `none`) and then `ops`, each a
//! polygon (filled even-odd) which adds terrain or cuts it away, the last
//! over a point deciding (`shapes/<key>.json` in the dataset). A mask's
//! outlines are traced along the pixels' edges, simplified, and nested:
//! the outermost outlines add terrain, the holes in them cut it away, the
//! islands in those add it back, and so on, outermost first.

use image::GrayImage;
use serde::Serialize;

use super::augment::TERRAIN;

/// What a mask starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Base {
    /// The whole image is terrain.
    All,
    /// Nothing is.
    None,
}

/// Whether an op adds terrain or cuts it away.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OpKind {
    /// Adds.
    Add,
    /// Cuts.
    Cut,
}

/// One polygon of a mask.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Op {
    /// Adds or cuts.
    pub op: OpKind,
    /// Its corners, in pixels of the image (x right, y down).
    pub pts: Vec<[f64; 2]>,
}

/// A mask as OrMaI keeps it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Shapes {
    /// What it starts from.
    pub base: Base,
    /// The polygons, in order.
    pub ops: Vec<Op>,
}

/// How a mask is turned into shapes.
#[derive(Clone, Copy, Debug)]
pub struct ShapeSettings {
    /// How far a simplified outline may stray from the pixels' edges, in
    /// pixels of the mask.
    pub tolerance: f64,
    /// Outlines enclosing less than this many pixels of the mask are left
    /// out: specks of terrain dropped, small holes filled.
    pub min_area: f64,
}

impl Default for ShapeSettings {
    fn default() -> ShapeSettings {
        ShapeSettings {
            tolerance: 1.0,
            min_area: 64.0,
        }
    }
}

/// The outlines of the terrain of `mask`, each a closed loop of pixel
/// corners with the terrain on its right (x right, y down): outer outlines
/// clockwise on the screen, holes the other way. Where two terrain pixels
/// touch only at a corner, the outline keeps them apart.
pub fn outlines(mask: &GrayImage) -> Vec<Vec<(i64, i64)>> {
    let (w, h) = (mask.width() as i64, mask.height() as i64);
    let terrain = |x: i64, y: i64| {
        x >= 0 && y >= 0 && x < w && y < h && mask.get_pixel(x as u32, y as u32).0[0] == TERRAIN
    };
    // Each edge of a terrain pixel facing no terrain, as (from, to), going
    // round the pixel clockwise on the screen.
    let corners = (w as usize + 1) * (h as usize + 1);
    let id = |x: i64, y: i64| (y * (w + 1) + x) as usize;
    let mut out_of: Vec<Vec<usize>> = vec![Vec::new(); corners];
    let mut edges: Vec<((i64, i64), (i64, i64))> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if !terrain(x, y) {
                continue;
            }
            let mut push = |from: (i64, i64), to: (i64, i64)| {
                out_of[id(from.0, from.1)].push(edges.len());
                edges.push((from, to));
            };
            if !terrain(x, y - 1) {
                push((x, y), (x + 1, y));
            }
            if !terrain(x + 1, y) {
                push((x + 1, y), (x + 1, y + 1));
            }
            if !terrain(x, y + 1) {
                push((x + 1, y + 1), (x, y + 1));
            }
            if !terrain(x - 1, y) {
                push((x, y + 1), (x, y));
            }
        }
    }
    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        let mut ring = Vec::new();
        let mut edge = start;
        loop {
            used[edge] = true;
            let (from, to) = edges[edge];
            ring.push(from);
            let heading = (to.0 - from.0, to.1 - from.1);
            // Where two ways go on, the sharper right turn: the terrain is
            // on the right, so a corner touching other terrain is not
            // crossed into it. The ring is closed when that way is the
            // edge it started with.
            let next = out_of[id(to.0, to.1)]
                .iter()
                .copied()
                .filter(|&e| !used[e] || e == start)
                .max_by_key(|&e| {
                    let (a, b) = edges[e];
                    let turn = (b.0 - a.0, b.1 - a.1);
                    // Right of the heading on the screen (y down) is a
                    // positive cross product.
                    heading.0 * turn.1 - heading.1 * turn.0
                });
            match next {
                Some(e) if e != start => edge = e,
                _ => break,
            }
        }
        loops.push(ring);
    }
    loops
}

/// Twice the signed area of a ring; positive clockwise on the screen.
fn twice_area(ring: &[(f64, f64)]) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum()
}

/// Whether `point` is inside `ring`, by the even-odd rule.
fn inside(point: (f64, f64), ring: &[(i64, i64)]) -> bool {
    let mut odd = false;
    let n = ring.len();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (ax, ay, bx, by) = (a.0 as f64, a.1 as f64, b.0 as f64, b.1 as f64);
        if (ay > point.1) != (by > point.1) {
            let x = ax + (point.1 - ay) * (bx - ax) / (by - ay);
            if point.0 < x {
                odd = !odd;
            }
        }
    }
    odd
}

/// The distance of `p` from the segment `a`–`b`.
fn off_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = dx * dx + dy * dy;
    if length == 0.0 {
        return ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt();
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / length).clamp(0.0, 1.0);
    let (x, y) = (a.0 + t * dx, a.1 + t * dy);
    ((p.0 - x).powi(2) + (p.1 - y).powi(2)).sqrt()
}

fn peucker(points: &[(f64, f64)], from: usize, to: usize, tolerance: f64, keep: &mut [bool]) {
    if to <= from + 1 {
        return;
    }
    let (mut far, mut at) = (0.0, from);
    for (i, &p) in points.iter().enumerate().take(to).skip(from + 1) {
        let d = off_segment(p, points[from], points[to]);
        if d > far {
            far = d;
            at = i;
        }
    }
    if far > tolerance {
        keep[at] = true;
        peucker(points, from, at, tolerance, keep);
        peucker(points, at, to, tolerance, keep);
    }
}

/// A closed ring simplified by Douglas–Peucker within `tolerance`, cut at
/// its first corner and the corner farthest from it.
pub fn simplify(ring: &[(f64, f64)], tolerance: f64) -> Vec<(f64, f64)> {
    let n = ring.len();
    if n <= 4 {
        return ring.to_vec();
    }
    let far = (1..n)
        .max_by(|&i, &j| {
            let d = |k: usize| (ring[k].0 - ring[0].0).powi(2) + (ring[k].1 - ring[0].1).powi(2);
            d(i).total_cmp(&d(j))
        })
        .unwrap_or(n / 2);
    let mut closed = ring.to_vec();
    closed.push(ring[0]);
    let mut keep = vec![false; closed.len()];
    keep[0] = true;
    keep[far] = true;
    keep[n] = true;
    peucker(&closed, 0, far, tolerance, &mut keep);
    peucker(&closed, far, n, tolerance, &mut keep);
    let mut out: Vec<(f64, f64)> = closed[..n]
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(&p, _)| p)
        .collect();
    // The first corner was kept only for being first: it goes too where it
    // lies on the line between its neighbours.
    if out.len() > 3 && off_segment(out[0], out[out.len() - 1], out[1]) <= tolerance {
        out.remove(0);
    }
    if out.len() >= 3 {
        out
    } else {
        ring.to_vec()
    }
}

/// `mask` as shapes, its corners multiplied by `scale` (x, y): from the
/// mask's pixels to those of the image the shapes are for.
pub fn shapes_of(mask: &GrayImage, scale: (f64, f64), settings: &ShapeSettings) -> Shapes {
    let rings: Vec<Vec<(i64, i64)>> = outlines(mask)
        .into_iter()
        .filter(|ring| {
            let points: Vec<(f64, f64)> = ring.iter().map(|&(x, y)| (x as f64, y as f64)).collect();
            twice_area(&points).abs() / 2.0 >= settings.min_area
        })
        .collect();
    // How deep each ring is: how many of the others hold it. A pixel's
    // centre beside a ring's first edge is inside a ring or not as a whole,
    // since no ring runs through a pixel.
    let probe = |ring: &[(i64, i64)]| {
        let (a, b) = (ring[0], ring[1 % ring.len()]);
        // The terrain is on the right of the first edge.
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let (mx, my) = (
            (a.0 + b.0) as f64 / 2.0 - dy as f64 * 0.5,
            (a.1 + b.1) as f64 / 2.0 + dx as f64 * 0.5,
        );
        (mx, my)
    };
    let mut ordered: Vec<(usize, &Vec<(i64, i64)>)> = rings
        .iter()
        .map(|ring| {
            let p = probe(ring);
            let depth = rings
                .iter()
                .filter(|other| !std::ptr::eq(*other, ring) && inside(p, other))
                .count();
            (depth, ring)
        })
        .collect();
    ordered.sort_by_key(|(depth, _)| *depth);
    let ops = ordered
        .into_iter()
        .map(|(depth, ring)| {
            let points: Vec<(f64, f64)> = ring.iter().map(|&(x, y)| (x as f64, y as f64)).collect();
            let simple = simplify(&points, settings.tolerance);
            Op {
                op: if depth % 2 == 0 {
                    OpKind::Add
                } else {
                    OpKind::Cut
                },
                pts: simple
                    .into_iter()
                    .map(|(x, y)| [round(x * scale.0), round(y * scale.1)])
                    .collect(),
            }
        })
        .collect();
    Shapes {
        base: Base::None,
        ops,
    }
}

/// Two decimals are plenty for a pixel.
fn round(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// The shapes drawn back into a mask of `width` by `height`, each pixel
/// decided at its centre: what OrMaI makes of them.
pub fn draw(shapes: &Shapes, width: u32, height: u32) -> GrayImage {
    let base = if shapes.base == Base::All { TERRAIN } else { 0 };
    let mut mask = GrayImage::from_pixel(width, height, image::Luma([base]));
    for op in &shapes.ops {
        let value = if op.op == OpKind::Add { TERRAIN } else { 0 };
        let n = op.pts.len();
        for y in 0..height {
            let cy = y as f64 + 0.5;
            let mut crossings: Vec<f64> = (0..n)
                .filter_map(|i| {
                    let (a, b) = (op.pts[i], op.pts[(i + 1) % n]);
                    ((a[1] > cy) != (b[1] > cy))
                        .then(|| a[0] + (cy - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
                })
                .collect();
            crossings.sort_by(f64::total_cmp);
            for pair in crossings.chunks(2) {
                if let [from, to] = pair {
                    let x0 = (from - 0.5).ceil().max(0.0) as u32;
                    let x1 = (to - 0.5).ceil().min(width as f64).max(0.0) as u32;
                    for x in x0..x1 {
                        mask.put_pixel(x, y, image::Luma([value]));
                    }
                }
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn mask_of(rows: &[&str]) -> GrayImage {
        GrayImage::from_fn(rows[0].len() as u32, rows.len() as u32, |x, y| {
            let c = rows[y as usize].as_bytes()[x as usize];
            Luma([if c == b'#' { TERRAIN } else { 0 }])
        })
    }

    #[test]
    fn a_square_with_a_hole_is_an_add_and_a_cut() {
        let mask = mask_of(&[
            "..........",
            ".########.",
            ".########.",
            ".##....##.",
            ".##....##.",
            ".##....##.",
            ".##....##.",
            ".########.",
            ".########.",
            "..........",
        ]);
        let settings = ShapeSettings {
            tolerance: 0.1,
            min_area: 1.0,
        };
        let shapes = shapes_of(&mask, (1.0, 1.0), &settings);
        assert_eq!(shapes.base, Base::None);
        let kinds: Vec<OpKind> = shapes.ops.iter().map(|o| o.op).collect();
        assert_eq!(kinds, vec![OpKind::Add, OpKind::Cut]);
        assert_eq!(shapes.ops[0].pts.len(), 4);
        assert_eq!(shapes.ops[1].pts.len(), 4);
        assert_eq!(draw(&shapes, 10, 10), mask);
    }

    #[test]
    fn an_island_in_a_hole_is_added_back_and_specks_are_dropped() {
        let mask = mask_of(&[
            "###########",
            "#.........#",
            "#.###.....#",
            "#.###...#.#",
            "#.###.....#",
            "#.........#",
            "###########",
        ]);
        let settings = ShapeSettings {
            tolerance: 0.1,
            min_area: 4.0,
        };
        let shapes = shapes_of(&mask, (1.0, 1.0), &settings);
        let kinds: Vec<OpKind> = shapes.ops.iter().map(|o| o.op).collect();
        assert_eq!(kinds, vec![OpKind::Add, OpKind::Cut, OpKind::Add]);
        // The one-pixel speck is gone, everything else is as it was.
        let mut without_speck = mask.clone();
        without_speck.put_pixel(8, 3, Luma([0]));
        assert_eq!(draw(&shapes, 11, 7), without_speck);
    }

    #[test]
    fn pixels_touching_at_a_corner_stay_apart() {
        let mask = mask_of(&["##..", "##..", "..##", "..##"]);
        let rings = outlines(&mask);
        assert_eq!(rings.len(), 2);
        assert!(rings.iter().all(|r| r.len() == 8));
    }

    #[test]
    fn shapes_are_scaled_to_the_image() {
        let mask = mask_of(&["....", ".##.", ".##.", "...."]);
        let settings = ShapeSettings {
            tolerance: 0.1,
            min_area: 1.0,
        };
        let shapes = shapes_of(&mask, (10.0, 5.0), &settings);
        let xs: Vec<f64> = shapes.ops[0].pts.iter().map(|p| p[0]).collect();
        let ys: Vec<f64> = shapes.ops[0].pts.iter().map(|p| p[1]).collect();
        assert_eq!(xs.iter().cloned().fold(f64::MAX, f64::min), 10.0);
        assert_eq!(xs.iter().cloned().fold(f64::MIN, f64::max), 30.0);
        assert_eq!(ys.iter().cloned().fold(f64::MAX, f64::min), 5.0);
        assert_eq!(ys.iter().cloned().fold(f64::MIN, f64::max), 15.0);
        let json = serde_json::to_string(&shapes).unwrap();
        assert!(json.starts_with("{\"base\":\"none\",\"ops\":[{\"op\":\"add\",\"pts\":[["));
    }
}
