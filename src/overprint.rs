//! Drawing a course onto a picture of a map, in a different look each time.
//!
//! A course printed on a map is a few purple circles and lines — but every
//! event prints its own: bigger or smaller circles, thicker or thinner lines,
//! magenta or violet or black, faded or bright, numbers in any font, a
//! control description table in a corner, hatched forbidden areas, all of it
//! then printed and scanned. A network which is to find courses on maps must
//! have seen all of that, and there are not enough maps with a course on to
//! show it; so courses are drawn onto maps without one, and drawn as
//! differently as maps show them. [`Look::random`] picks a look; [`draw`]
//! draws a course in it, and says which pixels it drew on ([`Drawn::mask`]).
//!
//! Where the circles, legs and numbers go is [`crate::course::layout`]'s
//! business; this adds the look. Everything is sized in mm of paper and
//! drawn at the image's own pixels per mm, so a 5 mm circle is 30 pixels on a
//! map scanned at 150 dpi, whatever the map's scale.
//!
//! The map itself is left as it was outside what is drawn (save JPEG's
//! blocks right around it, where the look asks for JPEG): a course is to be
//! taken off a map again one day, and what is under it must be the map.
//!
//! ```no_run
//! use maur_o::course::{Control, Kind};
//! use maur_o::overprint::{draw, Look};
//! use maur_o::random::Random;
//!
//! let map = image::RgbImage::from_pixel(1000, 800, image::Rgb([255, 255, 255]));
//! let controls = vec![
//!     Control::new(100.0, 100.0, Kind::Start, "S1"),
//!     Control::new(400.0, 300.0, Kind::Control, "31"),
//!     Control::new(700.0, 200.0, Kind::Finish, "F1"),
//! ];
//! let mut random = Random::from_seed(1);
//! let look = Look::random(&mut random);
//! let drawn = draw(&map, &controls, 5.9, &look, &mut random);
//! drawn.image.save("course.png").unwrap();
//! ```

use image::{GrayImage, Luma, RgbImage};
use serde::Serialize;
use tiny_skia::{FillRule, LineCap, LineJoin, Mask, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::course::{self, size, Control, Kind};
use crate::geometry::{Path as MmPath, PathCommand};
use crate::random::Random;
use crate::renderer::to_skia_path;

/// The families a control number is set in, tried as a map's fonts are.
pub const FONTS: &[&str] = &[
    "Sans Serif",
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "Liberation Sans",
    "Noto Sans",
    "Serif",
    "Liberation Serif",
    "DejaVu Sans Condensed",
    "Monospace",
];

/// How the course's ink goes onto the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Blend {
    /// Printed over it, hiding what is under it as far as it is opaque.
    Over,
    /// Multiplied with it, as ink printed onto a printed map is: the map
    /// shows through.
    Multiply,
}

/// What is printed beside a control circle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Numbering {
    /// Nothing.
    None,
    /// The control's place in the course: 1, 2, 3…
    Sequence,
    /// The control's code: 31, 145…
    Code,
    /// Both: 1-31, 2-145…
    SequenceAndCode,
}

/// How a course looks: everything [`draw`] varies, picked by
/// [`Look::random`]. Lengths are in mm of paper unless they say pixels.
#[derive(Clone, Debug, Serialize)]
pub struct Look {
    /// The ink's colour.
    pub color: [u8; 3],
    /// How much of the map the ink hides, 0 to 1.
    pub opacity: f64,
    /// How it goes onto the map.
    pub blend: Blend,
    /// The circles, the start triangle and the gaps of the course, as a
    /// multiple of the standard's (a 5.35 mm control circle at 1).
    pub size: f64,
    /// The start triangle, as a multiple of the standard's.
    pub start_size: f64,
    /// The finish's inner circle, as a multiple of the standard's.
    pub finish_inner: f64,
    /// The finish's outer circle, as a multiple of the standard's.
    pub finish_outer: f64,
    /// How thick the circles, the triangle and the finish are drawn.
    pub circle_width: f64,
    /// How thick the legs are drawn.
    pub leg_width: f64,
    /// Whether the course is drawn at all: without it only the extras are
    /// (a control description table alone, say).
    pub circles: bool,
    /// Whether the legs are drawn (not for a score course).
    pub legs: bool,
    /// The chance that a leg is broken somewhere, over a detail it should not
    /// hide.
    pub leg_break_chance: f64,
    /// What the numbers say.
    pub numbering: Numbering,
    /// How tall a number's digits are.
    pub number_height: f64,
    /// Which family the numbers are set in.
    pub font: String,
    /// Bold numbers.
    pub bold: bool,
    /// Italic numbers.
    pub italic: bool,
    /// A white outline around the numbers, this wide, where there is one.
    pub halo: Option<f64>,
    /// The print's blur, as a standard deviation in pixels.
    pub blur: f64,
    /// Where each of the ink's red, green and blue lands, in pixels off the
    /// others: a print a little off register.
    pub misregister: [(i32, i32); 3],
    /// The halftone screen's period in pixels, where the ink is printed as
    /// dots: its opacity is then how big the dots are.
    pub halftone: Option<f64>,
    /// A JPEG quality the drawn parts end up at, where they do.
    pub jpeg: Option<u8>,
    /// Whether a control description table is printed.
    pub description_table: bool,
    /// How many hatched forbidden areas are printed.
    pub forbidden_areas: usize,
    /// How many words ("Start", the class's name…) are printed.
    pub words: usize,
}

fn hsv(h: f64, s: f64, v: f64) -> [u8; 3] {
    let h = (h.rem_euclid(360.0)) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    let byte = |f: f64| ((f + m) * 255.0).round().clamp(0.0, 255.0) as u8;
    [byte(r), byte(g), byte(b)]
}

impl Look {
    /// A look at random, over everything maps were seen to print: mostly
    /// near the standard, now and then far from it.
    pub fn random(random: &mut Random) -> Look {
        let color = if random.chance(0.12) {
            let v = random.between(0.0, 60.0);
            let tint = |random: &mut Random| (v + random.symmetric(8.0)).clamp(0.0, 255.0) as u8;
            [tint(random), tint(random), tint(random)]
        } else {
            // Magenta to violet, redder or bluer, bright or dull.
            hsv(
                random.between(280.0, 345.0),
                random.between(0.6, 1.0),
                random.between(0.5, 0.95),
            )
        };
        // Faint now and then, never so faint as to be hardly there: a course
        // nobody could see is a label nobody could learn.
        let opacity = if random.chance(0.35) {
            1.0
        } else if random.chance(0.85) {
            random.between(0.55, 1.0)
        } else {
            random.between(0.4, 0.55)
        };
        let blend = if random.chance(0.5) {
            Blend::Multiply
        } else {
            Blend::Over
        };
        // Control circles of 3.5 to 9 mm, mostly 4.5 to 6.5.
        let size = if random.chance(0.6) {
            random.between(0.85, 1.2)
        } else {
            random.between(3.5, 9.0) / (2.0 * size::CONTROL_CIRCLE_RADIUS)
        };
        // A triangle side of 4.5 to 11 mm (the standard's is 6).
        let start_size = (size * random.between(0.8, 1.25)).clamp(0.75, 1.83);
        let finish_inner = random.between(0.85, 1.15);
        let finish_outer = random
            .between(0.85, 1.15)
            .max(finish_inner * size::FINISH_INNER_RADIUS / size::FINISH_OUTER_RADIUS * 1.15);
        let leg_width = if random.chance(0.7) {
            random.between(0.25, 0.45)
        } else {
            random.between(0.15, 0.8)
        };
        let circle_width = if random.chance(0.3) {
            (leg_width * random.between(0.7, 1.5)).clamp(0.15, 0.8)
        } else {
            leg_width
        };
        let circles = !random.chance(0.05);
        let legs = random.chance(0.85);
        let leg_break_chance = if random.chance(0.2) {
            random.between(0.1, 0.5)
        } else {
            0.0
        };
        let numbering = match random.below(20) {
            0..=2 => Numbering::None,
            3..=13 => Numbering::Sequence,
            14..=16 => Numbering::Code,
            _ => Numbering::SequenceAndCode,
        };
        let number_height = if random.chance(0.6) {
            random.between(3.5, 4.5)
        } else {
            random.between(2.5, 7.0)
        };
        let font = random
            .pick(FONTS)
            .copied()
            .unwrap_or("Sans Serif")
            .to_string();
        let bold = random.chance(0.3);
        let italic = random.chance(0.1);
        let halo = random.chance(0.25).then(|| random.between(0.15, 0.6));
        let blur = if random.chance(0.5) {
            0.0
        } else {
            random.between(0.3, 1.2)
        };
        let mut misregister = [(0, 0); 3];
        if random.chance(0.15) {
            for shift in &mut misregister {
                *shift = (
                    random.in_range(0, 5) as i32 - 2,
                    random.in_range(0, 5) as i32 - 2,
                );
            }
        }
        let halftone = random.chance(0.1).then(|| random.between(3.0, 6.0));
        let jpeg = random.chance(0.25).then(|| random.in_range(40, 91) as u8);
        let description_table = !circles || random.chance(0.25);
        let forbidden_areas = if random.chance(0.15) {
            random.in_range(1, 4)
        } else {
            0
        };
        let words = if random.chance(0.25) {
            random.in_range(1, 3)
        } else {
            0
        };
        Look {
            color,
            opacity,
            blend,
            size,
            start_size,
            finish_inner,
            finish_outer,
            circle_width,
            leg_width,
            circles,
            legs,
            leg_break_chance,
            numbering,
            number_height,
            font,
            bold,
            italic,
            halo,
            blur,
            misregister,
            halftone,
            jpeg,
            description_table,
            forbidden_areas,
            words,
        }
    }
}

/// A course drawn onto a map.
pub struct Drawn {
    /// The map with the course on it.
    pub image: RgbImage,
    /// How much of each pixel the course covers, 0 (the map as it was) to
    /// 255, whatever its opacity: a course printed faint is no less there.
    pub mask: GrayImage,
}

/// Puts a course given in mm of paper (x east, y south) somewhere on a
/// `width` by `height` image of `px_per_mm` pixels per mm: turned to any
/// angle, mirrored half the time, scaled by ±20%, its middle somewhere in the
/// middle 70% of the image. The controls come back in pixels.
pub fn place(
    controls: &[Control],
    width: u32,
    height: u32,
    px_per_mm: f64,
    random: &mut Random,
) -> Vec<Control> {
    if controls.is_empty() {
        return Vec::new();
    }
    let angle = random.between(0.0, std::f64::consts::TAU);
    let (sin, cos) = angle.sin_cos();
    let mirror = if random.chance(0.5) { -1.0 } else { 1.0 };
    let scale = random.between(0.8, 1.2) * px_per_mm;
    let (min_x, max_x, min_y, max_y) = controls.iter().fold(
        (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        |(a, b, c, d), p| (a.min(p.x), b.max(p.x), c.min(p.y), d.max(p.y)),
    );
    let (mid_x, mid_y) = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0);
    let to_x = random.between(0.15, 0.85) * width as f64;
    let to_y = random.between(0.15, 0.85) * height as f64;
    controls
        .iter()
        .map(|c| {
            let x = (c.x - mid_x) * mirror;
            let y = c.y - mid_y;
            Control::new(
                to_x + scale * (x * cos - y * sin),
                to_y + scale * (x * sin + y * cos),
                c.kind,
                &c.label,
            )
        })
        .collect()
}

/// What the ink is drawn into before it meets the map: a coverage, and the
/// white halo's beside it.
struct Layers {
    ink: Pixmap,
    halo: Pixmap,
    px_per_mm: f64,
}

fn black() -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(0, 0, 0, 255);
    paint.anti_alias = true;
    paint
}

fn stroke(width: f64) -> Stroke {
    Stroke {
        width: width.max(0.5) as f32,
        line_cap: LineCap::Butt,
        line_join: LineJoin::Miter,
        ..Stroke::default()
    }
}

fn circle(x: f64, y: f64, r: f64) -> Option<tiny_skia::Path> {
    PathBuilder::from_circle(x as f32, y as f32, r.max(0.5) as f32)
}

fn polygon(points: &[(f64, f64)]) -> Option<tiny_skia::Path> {
    let mut builder = PathBuilder::new();
    let (first, rest) = points.split_first()?;
    builder.move_to(first.0 as f32, first.1 as f32);
    for p in rest {
        builder.line_to(p.0 as f32, p.1 as f32);
    }
    builder.close();
    builder.finish()
}

fn line(x1: f64, y1: f64, x2: f64, y2: f64) -> Option<tiny_skia::Path> {
    let mut builder = PathBuilder::new();
    builder.move_to(x1 as f32, y1 as f32);
    builder.line_to(x2 as f32, y2 as f32);
    builder.finish()
}

/// The bounding box of an outline's points, control points included.
fn bounds(path: &MmPath) -> Option<(f64, f64, f64, f64)> {
    let mut b: Option<(f64, f64, f64, f64)> = None;
    let mut add = |x: f64, y: f64| {
        b = Some(match b {
            None => (x, y, x, y),
            Some((a, c, d, e)) => (a.min(x), c.min(y), d.max(x), e.max(y)),
        });
    };
    for command in &path.commands {
        match *command {
            PathCommand::MoveTo(p) | PathCommand::LineTo(p) => add(p.x, p.y),
            PathCommand::CubicTo(a, c, p) => {
                add(a.x, a.y);
                add(c.x, c.y);
                add(p.x, p.y);
            }
            PathCommand::Close => {}
        }
    }
    b
}

/// A word set in `look`'s font, `height` mm from the baseline to the top of
/// its digits, and its size in pixels.
struct Word {
    path: tiny_skia::Path,
    width: f64,
    height: f64,
    middle: (f64, f64),
}

fn word(text: &str, look: &Look, height: f64, px_per_mm: f64) -> Option<Word> {
    // A digit is about 0.72 of an em in the usual faces.
    let outline =
        crate::text::line_outline(text, &look.font, look.bold, look.italic, height / 0.72)?;
    let (x0, y0, x1, y1) = bounds(&outline)?;
    let path = to_skia_path(&outline)?;
    Some(Word {
        path,
        width: (x1 - x0) * px_per_mm,
        height: (y1 - y0) * px_per_mm,
        middle: ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
    })
}

impl Layers {
    fn new(width: u32, height: u32, px_per_mm: f64) -> Option<Layers> {
        Some(Layers {
            ink: Pixmap::new(width, height)?,
            halo: Pixmap::new(width, height)?,
            px_per_mm,
        })
    }

    fn stroke(&mut self, path: Option<tiny_skia::Path>, width_mm: f64, mask: Option<&Mask>) {
        if let Some(path) = path {
            let s = stroke(width_mm * self.px_per_mm);
            self.ink
                .stroke_path(&path, &black(), &s, Transform::identity(), mask);
        }
    }

    fn fill(&mut self, path: Option<tiny_skia::Path>) {
        if let Some(path) = path {
            self.ink.fill_path(
                &path,
                &black(),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    /// Sets `word` with its middle at (`x`, `y`) pixels, with a halo when
    /// the look has one.
    fn text(&mut self, word: &Word, x: f64, y: f64, halo: Option<f64>) {
        let scale = self.px_per_mm as f32;
        let transform = Transform::from_translate(x as f32, y as f32)
            .pre_scale(scale, scale)
            .pre_translate(-word.middle.0 as f32, -word.middle.1 as f32);
        if let Some(halo) = halo {
            let s = Stroke {
                width: (2.0 * halo) as f32,
                line_join: LineJoin::Round,
                ..Stroke::default()
            };
            self.halo
                .stroke_path(&word.path, &black(), &s, transform, None);
            self.halo
                .fill_path(&word.path, &black(), FillRule::Winding, transform, None);
        }
        self.ink
            .fill_path(&word.path, &black(), FillRule::Winding, transform, None);
    }
}

/// The text beside the `index`-th control circle.
fn number_text(numbering: Numbering, sequence: usize, code: &str) -> Option<String> {
    let code = if code.is_empty() {
        sequence.to_string()
    } else {
        code.to_string()
    };
    match numbering {
        Numbering::None => None,
        Numbering::Sequence => Some(sequence.to_string()),
        Numbering::Code => Some(code),
        Numbering::SequenceAndCode => Some(format!("{sequence}-{code}")),
    }
}

/// Draws the course itself: legs, start, circles, finish and numbers.
fn draw_course(layers: &mut Layers, controls: &[Control], look: &Look, random: &mut Random) {
    // `course::layout` works at the standard's sizes, in mm; laying the
    // course out shrunk by the look's size and growing the result back gives
    // circles, trims and gaps all of that size.
    let unit = layers.px_per_mm * look.size;
    let shrunk: Vec<Control> = controls
        .iter()
        .map(|c| Control::new(c.x / unit, c.y / unit, c.kind, &c.label))
        .collect();
    let layout = course::layout(
        &shrunk,
        &course::Options {
            legs: look.legs && controls.len() > 1,
        },
    );

    for leg in &layout.legs {
        let broken = random.chance(look.leg_break_chance);
        for s in &leg.segments {
            let (x1, y1, x2, y2) = (s.x1 * unit, s.y1 * unit, s.x2 * unit, s.y2 * unit);
            let length = (x2 - x1).hypot(y2 - y1);
            let gap = random.between(1.0, 4.0) * layers.px_per_mm;
            if broken && length > 3.0 * gap {
                let at = random.between(gap, length - 2.0 * gap) / length;
                let till = at + gap / length;
                let lerp = |t: f64| (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t);
                let (ax, ay) = lerp(at);
                let (bx, by) = lerp(till);
                layers.stroke(line(x1, y1, ax, ay), look.leg_width, None);
                layers.stroke(line(bx, by, x2, y2), look.leg_width, None);
            } else {
                layers.stroke(line(x1, y1, x2, y2), look.leg_width, None);
            }
        }
    }

    for triangle in &layout.start_triangles {
        let c = &controls[triangle.control_index];
        let corners: Vec<(f64, f64)> = triangle
            .points
            .iter()
            .map(|p| {
                (
                    c.x + (p.x * unit - c.x) * look.start_size / look.size,
                    c.y + (p.y * unit - c.y) * look.start_size / look.size,
                )
            })
            .collect();
        layers.stroke(polygon(&corners), look.circle_width, None);
    }

    let radius = size::CONTROL_CIRCLE_RADIUS * unit;
    for c in &layout.control_circles {
        layers.stroke(
            circle(c.x * unit, c.y * unit, radius),
            look.circle_width,
            None,
        );
    }
    for f in &layout.finish_circles {
        for r in [
            size::FINISH_INNER_RADIUS * look.finish_inner,
            size::FINISH_OUTER_RADIUS * look.finish_outer,
        ] {
            layers.stroke(
                circle(f.x * unit, f.y * unit, r * unit),
                look.circle_width,
                None,
            );
        }
    }

    // The numbers go where the layout put them, moved out or in along the
    // same direction so that a number of the look's own size just clears its
    // circle.
    let sequence_of = |index: usize| {
        controls[..index]
            .iter()
            .filter(|c| c.kind == Kind::Control)
            .count()
            + 1
    };
    for number in &layout.numbers {
        let c = &controls[number.control_index];
        let Some(text) = number_text(look.numbering, sequence_of(number.control_index), &c.label)
        else {
            continue;
        };
        let Some(word) = word(&text, look, look.number_height, layers.px_per_mm) else {
            continue;
        };
        let (dx, dy) = (number.x * unit - c.x, number.y * unit - c.y);
        let distance = dx.hypot(dy).max(1e-9);
        let (ux, uy) = (dx / distance, dy / distance);
        let reach = radius
            + (look.circle_width / 2.0 + random.between(0.6, 2.0)) * layers.px_per_mm
            + (ux.abs() * word.width + uy.abs() * word.height) / 2.0;
        layers.text(&word, c.x + ux * reach, c.y + uy * reach, look.halo);
    }
}

/// A grid of the control descriptions — whose symbols nobody knows, so made
/// up — in a corner of the map, at its edge, or anywhere on it.
fn draw_description_table(
    layers: &mut Layers,
    controls: &[Control],
    look: &Look,
    random: &mut Random,
    name: &str,
) {
    let (width, height) = (layers.ink.width() as f64, layers.ink.height() as f64);
    let cell = random.between(5.0, 7.5) * layers.px_per_mm;
    let columns = 8;
    let codes: Vec<&Control> = controls
        .iter()
        .filter(|c| c.kind == Kind::Control)
        .take(30)
        .collect();
    let rows = codes.len().max(random.in_range(4, 16)) + 3;
    let (table_w, table_h) = (cell * columns as f64, cell * rows as f64);
    let (x0, y0) = match random.below(5) {
        // Somewhere on the map.
        0 => (
            random.between(0.0, (width - table_w).max(0.0)),
            random.between(0.0, (height - table_h).max(0.0)),
        ),
        // A corner, at most 10 mm in from it.
        corner => {
            let inset = |random: &mut Random| random.between(0.0, 10.0) * layers.px_per_mm;
            let x = if corner % 2 == 0 {
                inset(random)
            } else {
                width - table_w - inset(random)
            };
            let y = if corner <= 2 {
                inset(random)
            } else {
                height - table_h - inset(random)
            };
            (x, y)
        }
    };
    let thin = random.between(0.08, 0.25);
    let thick = thin * random.between(1.5, 3.0);
    for row in 0..=rows {
        let y = y0 + row as f64 * cell;
        let w = if row <= 1 || row % 3 == 2 {
            thick
        } else {
            thin
        };
        layers.stroke(line(x0, y, x0 + table_w, y), w, None);
    }
    for column in 0..=columns {
        let x = x0 + column as f64 * cell;
        let w = if column == 0 || column == columns {
            thick
        } else {
            thin
        };
        // The header row is one cell across.
        let top = if column == 0 || column == columns {
            y0
        } else {
            y0 + cell
        };
        layers.stroke(line(x, top, x, y0 + table_h), w, None);
    }
    let text_height = cell * random.between(0.35, 0.6) / layers.px_per_mm;
    let put = |layers: &mut Layers, text: &str, x: f64, y: f64| {
        if let Some(word) = word(text, look, text_height, layers.px_per_mm) {
            layers.text(&word, x, y, None);
        }
    };
    put(layers, name, x0 + table_w / 2.0, y0 + cell / 2.0);
    for (row, control) in codes.iter().enumerate() {
        let y = y0 + (row as f64 + 2.5) * cell;
        put(layers, &(row + 1).to_string(), x0 + cell / 2.0, y);
        put(layers, &control.label, x0 + 1.5 * cell, y);
        for column in 2..columns {
            if random.chance(0.45) {
                let cx = x0 + (column as f64 + 0.5) * cell;
                made_up_symbol(layers, cx, y, cell, look, random);
            }
        }
    }
}

/// A shape such as a description symbol is made of, in a cell.
fn made_up_symbol(
    layers: &mut Layers,
    x: f64,
    y: f64,
    cell: f64,
    look: &Look,
    random: &mut Random,
) {
    let r = cell * random.between(0.15, 0.35);
    let w = look.leg_width.min(0.3);
    match random.below(6) {
        0 => layers.stroke(circle(x, y, r), w, None),
        1 => layers.fill(circle(x, y, r * 0.6)),
        2 => layers.stroke(
            polygon(&[(x, y - r), (x + r, y + r), (x - r, y + r)]),
            w,
            None,
        ),
        3 => {
            layers.stroke(line(x - r, y, x + r, y), w, None);
            layers.stroke(line(x, y - r, x, y + r), w, None);
        }
        4 => layers.fill(polygon(&[
            (x - r, y - r),
            (x + r, y - r),
            (x + r, y + r),
            (x - r, y + r),
        ])),
        _ => {
            layers.stroke(line(x - r, y + r, x + r, y - r), w, None);
            layers.stroke(line(x - r, y - r * 0.3, x + r * 0.3, y + r), w, None);
        }
    }
}

/// A hatched area the runners may not enter, outlined.
fn draw_forbidden_area(layers: &mut Layers, look: &Look, random: &mut Random) {
    let (width, height) = (layers.ink.width(), layers.ink.height());
    let (cx, cy) = (
        random.between(0.0, width as f64),
        random.between(0.0, height as f64),
    );
    let radius = random.between(3.0, 15.0) * layers.px_per_mm;
    let corners = random.in_range(4, 9);
    let points: Vec<(f64, f64)> = (0..corners)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 + random.between(-0.3, 0.3)) / corners as f64;
            let r = radius * random.between(0.5, 1.0);
            (cx + r * a.cos(), cy + r * a.sin())
        })
        .collect();
    let Some(outline) = polygon(&points) else {
        return;
    };
    let Some(mut clip) = Mask::new(width, height) else {
        return;
    };
    clip.fill_path(&outline, FillRule::Winding, true, Transform::identity());
    let spacing = random.between(0.7, 1.6) * layers.px_per_mm;
    let angle = random.between(0.0, std::f64::consts::PI);
    let (ux, uy) = (angle.cos(), angle.sin());
    let hatch = random.between(0.15, 0.35);
    let mut offset = -radius;
    while offset <= radius {
        let (px, py) = (cx - uy * offset, cy + ux * offset);
        layers.stroke(
            line(
                px - ux * radius,
                py - uy * radius,
                px + ux * radius,
                py + uy * radius,
            ),
            hatch,
            Some(&clip),
        );
        offset += spacing;
    }
    if random.chance(0.7) {
        layers.stroke(Some(outline), look.circle_width, None);
    }
}

/// The words printed beside a course.
const WORDS: &[&str] = &[
    "Start", "Finish", "Ziel", "Mål", "Maali", "Arrivée", "Arrivo", "Partenza", "Cíl", "Meta",
];

fn draw_word(layers: &mut Layers, look: &Look, random: &mut Random, name: &str) {
    let text = if !name.is_empty() && random.chance(0.5) {
        name.to_string()
    } else {
        random.pick(WORDS).copied().unwrap_or("Start").to_string()
    };
    let height = random.between(3.0, 9.0);
    if let Some(word) = word(&text, look, height, layers.px_per_mm) {
        let x = random.between(0.0, layers.ink.width() as f64);
        let y = random.between(0.0, layers.ink.height() as f64);
        layers.text(&word, x, y, look.halo);
    }
}

/// A separable blur by repeated `[1, 2, 1] / 4` passes: `passes` of them
/// have a variance of `passes / 2` pixels squared.
fn blur(values: &mut [f32], width: usize, height: usize, passes: usize) {
    let mut scratch = vec![0f32; values.len()];
    for _ in 0..passes {
        for y in 0..height {
            let row = &values[y * width..(y + 1) * width];
            for x in 0..width {
                let left = row[x.saturating_sub(1)];
                let right = row[(x + 1).min(width - 1)];
                scratch[y * width + x] = 0.25 * left + 0.5 * row[x] + 0.25 * right;
            }
        }
        for y in 0..height {
            let up = y.saturating_sub(1) * width;
            let down = (y + 1).min(height - 1) * width;
            for x in 0..width {
                values[y * width + x] = 0.25 * scratch[up + x]
                    + 0.5 * scratch[y * width + x]
                    + 0.25 * scratch[down + x];
            }
        }
    }
}

/// The largest value within `radius` pixels (a square), in place.
fn dilate(values: &mut [u8], width: usize, height: usize, radius: usize) {
    let mut scratch = vec![0u8; values.len()];
    for y in 0..height {
        for x in 0..width {
            let (a, b) = (x.saturating_sub(radius), (x + radius).min(width - 1));
            scratch[y * width + x] = values[y * width + a..=y * width + b]
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
        }
    }
    for y in 0..height {
        let (a, b) = (y.saturating_sub(radius), (y + radius).min(height - 1));
        for x in 0..width {
            values[y * width + x] = (a..=b).map(|r| scratch[r * width + x]).max().unwrap_or(0);
        }
    }
}

/// Draws `controls` (in pixels of `map`, in running order) onto `map` in
/// `look`, at `px_per_mm` pixels per mm of paper, with whatever extras the
/// look asks for. `random` places the extras and breaks the legs.
pub fn draw(
    map: &RgbImage,
    controls: &[Control],
    px_per_mm: f64,
    look: &Look,
    random: &mut Random,
) -> Drawn {
    draw_named(map, controls, "", px_per_mm, look, random)
}

/// [`draw`], with the course's name to print in its description table and
/// among its words.
pub fn draw_named(
    map: &RgbImage,
    controls: &[Control],
    name: &str,
    px_per_mm: f64,
    look: &Look,
    random: &mut Random,
) -> Drawn {
    let (width, height) = map.dimensions();
    let Some(mut layers) = Layers::new(width, height, px_per_mm) else {
        return Drawn {
            image: map.clone(),
            mask: GrayImage::new(width, height),
        };
    };

    if look.circles {
        draw_course(&mut layers, controls, look, random);
    }
    let name = if name.is_empty() {
        format!(
            "{}{}",
            random
                .pick(&["H", "D", "M", "W", "", "Course "])
                .unwrap_or(&""),
            random.in_range(10, 80)
        )
    } else {
        name.to_string()
    };
    if look.description_table {
        draw_description_table(&mut layers, controls, look, random, &name);
    }
    for _ in 0..look.forbidden_areas {
        draw_forbidden_area(&mut layers, look, random);
    }
    for _ in 0..look.words {
        draw_word(&mut layers, look, random, &name);
    }

    let (w, h) = (width as usize, height as usize);
    let mut ink: Vec<f32> = layers
        .ink
        .pixels()
        .iter()
        .map(|p| p.alpha() as f32 / 255.0)
        .collect();
    let mut halo: Vec<f32> = layers
        .halo
        .pixels()
        .iter()
        .map(|p| p.alpha() as f32 / 255.0)
        .collect();
    drop(layers);
    let passes = (2.0 * look.blur * look.blur).round() as usize;
    if passes > 0 {
        blur(&mut ink, w, h, passes);
        blur(&mut halo, w, h, passes);
    }

    let opacity = look.opacity as f32;
    // A halftone prints the ink's tone as dots of full ink on a screen
    // turned 45 degrees.
    let screen = look.halftone.map(|period| {
        let k = std::f32::consts::TAU / period as f32;
        move |x: usize, y: usize| {
            let (u, v) = (
                (x + y) as f32 * k * std::f32::consts::FRAC_1_SQRT_2,
                (x as f32 - y as f32) * k * std::f32::consts::FRAC_1_SQRT_2,
            );
            0.5 + 0.25 * (u.cos() + v.cos())
        }
    });
    let alpha = |x: usize, y: usize| -> f32 {
        let a = ink[y * w + x];
        match &screen {
            Some(screen) => a * ((opacity - screen(x, y)) / 0.2 + 0.5).clamp(0.0, 1.0),
            None => a * opacity,
        }
    };
    let color = look.color.map(|c| c as f32 / 255.0);
    let mut image = map.clone();
    let mut mask = GrayImage::new(width, height);
    for y in 0..h {
        for x in 0..w {
            let halo_alpha = halo[y * w + x];
            let pixel = image.get_pixel_mut(x as u32, y as u32);
            let mut drawn = halo_alpha;
            for (channel, (&ink_color, &(dx, dy))) in
                color.iter().zip(&look.misregister).enumerate()
            {
                let sx = x as i64 - dx as i64;
                let sy = y as i64 - dy as i64;
                let inside = sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h;
                let a = if inside {
                    alpha(sx as usize, sy as usize)
                } else {
                    0.0
                };
                // The mask says where the course is, not how strongly it
                // shows: a course printed faint is no less there.
                if inside {
                    drawn = drawn.max(ink[sy as usize * w + sx as usize]);
                }
                if a == 0.0 && halo_alpha == 0.0 {
                    continue;
                }
                let mut m = pixel.0[channel] as f32 / 255.0;
                m = m * (1.0 - halo_alpha) + halo_alpha;
                m = match look.blend {
                    Blend::Over => m * (1.0 - a) + ink_color * a,
                    Blend::Multiply => m * (1.0 - a * (1.0 - ink_color)),
                };
                pixel.0[channel] = (m * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            mask.put_pixel(
                x as u32,
                y as u32,
                Luma([(drawn * 255.0).round().clamp(0.0, 255.0) as u8]),
            );
        }
    }

    if let Some(quality) = look.jpeg {
        let mut near = mask.as_raw().clone();
        for v in &mut near {
            *v = if *v > 0 { 255 } else { 0 };
        }
        // JPEG's blocks are 8 (or 16) pixels: what it changes reaches that
        // far from what was drawn, and no further.
        dilate(&mut near, w, h, 8);
        let mut bytes = Vec::new();
        let encoded = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
            .encode_image(&image)
            .ok()
            .and_then(|_| image::load_from_memory(&bytes).ok())
            .map(|i| i.into_rgb8());
        if let Some(jpeg) = encoded {
            for (i, (pixel, compressed)) in image.pixels_mut().zip(jpeg.pixels()).enumerate() {
                if near[i] > 0 {
                    *pixel = *compressed;
                }
            }
        }
    }

    Drawn { image, mask }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white(width: u32, height: u32) -> RgbImage {
        RgbImage::from_pixel(width, height, image::Rgb([255, 255, 255]))
    }

    fn course() -> Vec<Control> {
        vec![
            Control::new(60.0, 60.0, Kind::Start, "S1"),
            Control::new(200.0, 80.0, Kind::Control, "31"),
            Control::new(240.0, 220.0, Kind::Control, "45"),
            Control::new(80.0, 240.0, Kind::Finish, "F1"),
        ]
    }

    fn plain() -> Look {
        let mut look = Look::random(&mut Random::from_seed(0));
        look.color = [200, 0, 120];
        look.opacity = 1.0;
        look.blend = Blend::Over;
        look.size = 1.0;
        look.start_size = 1.0;
        look.circles = true;
        look.legs = true;
        look.leg_break_chance = 0.0;
        look.numbering = Numbering::None;
        look.halo = None;
        look.blur = 0.0;
        look.misregister = [(0, 0); 3];
        look.halftone = None;
        look.jpeg = None;
        look.description_table = false;
        look.forbidden_areas = 0;
        look.words = 0;
        look
    }

    #[test]
    fn a_circle_is_drawn_at_the_standard_size_and_the_mask_covers_it() {
        let look = plain();
        let drawn = draw(
            &white(300, 300),
            &course(),
            6.0,
            &look,
            &mut Random::from_seed(1),
        );
        // The control at (200, 80), radius 5.35 / 2 mm = 16 px: its line is
        // there, its middle is not.
        let on_line = drawn.image.get_pixel(200 + 16, 80);
        assert!(on_line.0[1] < 100, "{on_line:?}");
        assert_eq!(drawn.image.get_pixel(200, 80).0, [255, 255, 255]);
        assert!(drawn.mask.get_pixel(200 + 16, 80).0[0] > 128);
        assert_eq!(drawn.mask.get_pixel(200, 80).0[0], 0);
    }

    #[test]
    fn nothing_changes_where_nothing_is_drawn() {
        let mut map = white(300, 300);
        for (x, y, p) in map.enumerate_pixels_mut() {
            *p = image::Rgb([(x % 256) as u8, (y % 256) as u8, 77]);
        }
        let mut random = Random::from_seed(3);
        for seed in 0..20 {
            let mut look = Look::random(&mut Random::from_seed(seed));
            look.jpeg = None;
            let drawn = draw(&map, &course(), 4.0, &look, &mut random);
            for (x, y, m) in drawn.mask.enumerate_pixels() {
                if m.0[0] == 0 {
                    assert_eq!(drawn.image.get_pixel(x, y), map.get_pixel(x, y));
                }
            }
        }
    }

    #[test]
    fn every_look_draws_something() {
        for seed in 0..40 {
            let look = Look::random(&mut Random::from_seed(seed));
            let drawn = draw(
                &white(400, 400),
                &course(),
                5.0,
                &look,
                &mut Random::from_seed(seed),
            );
            let drawn_on = drawn.mask.pixels().filter(|p| p.0[0] > 64).count();
            assert!(drawn_on > 100, "seed {seed}: {drawn_on} pixels, {look:?}");
        }
    }

    #[test]
    fn a_placed_course_keeps_its_shape_within_the_scale() {
        let mm = vec![
            Control::new(-50.0, 0.0, Kind::Start, ""),
            Control::new(50.0, 0.0, Kind::Finish, ""),
        ];
        let px = place(&mm, 2000, 1500, 6.0, &mut Random::from_seed(5));
        let length = (px[1].x - px[0].x).hypot(px[1].y - px[0].y);
        assert!((480.0..=720.0).contains(&length), "{length}");
        let (mx, my) = ((px[0].x + px[1].x) / 2.0, (px[0].y + px[1].y) / 2.0);
        assert!((300.0..=1700.0).contains(&mx) && (225.0..=1275.0).contains(&my));
    }

    #[test]
    fn numbers_say_what_the_look_asks() {
        assert_eq!(number_text(Numbering::Sequence, 3, "131").unwrap(), "3");
        assert_eq!(number_text(Numbering::Code, 3, "131").unwrap(), "131");
        assert_eq!(
            number_text(Numbering::SequenceAndCode, 3, "131").unwrap(),
            "3-131"
        );
        assert_eq!(number_text(Numbering::Code, 3, "").unwrap(), "3");
        assert!(number_text(Numbering::None, 3, "131").is_none());
    }
}
