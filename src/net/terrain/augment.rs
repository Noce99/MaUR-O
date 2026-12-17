//! New training samples made out of the few masks drawn by hand: a map and
//! its terrain mask changed together, so the mask is still right.
//!
//! A [`Recipe`] says what is done to a sample; [`Recipe::random`] picks one,
//! [`augment`] carries it out. Everything a recipe does keeps the rule the
//! masks were drawn by (`mds/Terrain.md`): what the map draws of the ground
//! is terrain, and so is whatever is printed straight onto it (the course,
//! control numbers, a title written over the forest); margins, and titles,
//! legends, logos and the control description table on a background of
//! their own, are not, nor is any box printed over the map.
//!
//! In the order they are done:
//!
//! 1. **A new sheet** ([`Sheet`]): the map's terrain cut out and laid on fresh
//!    paper with new margins, sometimes beside a second map (two maps on one
//!    sheet, the gap between them not terrain), the margins dotted with
//!    pieces of other maps' margins (titles, legends, logos).
//! 2. **Boxes over the terrain**: pieces of other maps' margins pasted onto
//!    the terrain, each a hole in the mask, as a legend or a sponsor's box
//!    printed over a map is.
//! 3. **A course** drawn onto the terrain by [`crate::overprint`]: the mask
//!    does not change, since a printed course is terrain.
//! 4. **A control description table** drawn by the same renderer: on white,
//!    a hole in the mask; straight onto the map, terrain, as a course is.
//! 5. **Geometry**: quarter turns and a mirror, a slight tilt (a scan, a
//!    photo) with the background showing around the sheet, a crop (a map
//!    without margins is all terrain, as some are).
//! 6. **The size** the network reads: the long side [`Recipe::long_side`].
//! 7. **Print** ([`Print`]): brightness, contrast, gamma, saturation, a little
//!    hue, yellowed paper, a shadow across a photo, grey, blur, noise, JPEG.
//!    The hue moves little: the colours of the standard are what tell a map
//!    from the paper around it.
//!
//! Pieces of other maps come from a *donor*, a function the caller gives:
//! for training, maps of the training split only, so a test map never lends
//! its margins to a training sample.

use image::imageops::{self, FilterType};
use image::{GrayImage, Luma, Rgb, RgbImage};
use serde::Serialize;

use crate::course::{Control, Kind};
use crate::overprint::{draw_named, Look};
use crate::random::Random;

/// A mask's value for terrain; anything else is not.
pub const TERRAIN: u8 = 255;

/// A map, its mask (the same size: [`TERRAIN`] where there is terrain, 0
/// where there is none) and how many pixels a millimetre of paper is.
#[derive(Clone, Debug)]
pub struct Sample {
    /// The map.
    pub image: RgbImage,
    /// Where its terrain is.
    pub mask: GrayImage,
    /// Pixels per mm of paper.
    pub px_per_mm: f64,
}

/// A mask resized: a pixel is terrain where at least half of what it covers
/// was.
fn resize_mask(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    if mask.dimensions() == (width, height) {
        return mask.clone();
    }
    let mut out = imageops::resize(mask, width, height, FilterType::Triangle);
    for p in out.pixels_mut() {
        p.0[0] = if p.0[0] >= 128 { TERRAIN } else { 0 };
    }
    out
}

fn resize_image(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let filter = if width < image.width() {
        FilterType::Triangle
    } else {
        FilterType::CatmullRom
    };
    imageops::resize(image, width, height, filter)
}

impl Sample {
    /// A sample; the mask is made binary (at least 128 is terrain).
    ///
    /// # Panics
    ///
    /// If the image and the mask are not the same size.
    pub fn new(image: RgbImage, mut mask: GrayImage, px_per_mm: f64) -> Sample {
        assert_eq!(image.dimensions(), mask.dimensions());
        for p in mask.pixels_mut() {
            p.0[0] = if p.0[0] >= 128 { TERRAIN } else { 0 };
        }
        Sample {
            image,
            mask,
            px_per_mm,
        }
    }

    /// The sample at `factor` times its size.
    pub fn scaled(&self, factor: f64) -> Sample {
        let (w, h) = self.image.dimensions();
        let width = ((w as f64 * factor).round() as u32).max(1);
        let height = ((h as f64 * factor).round() as u32).max(1);
        Sample {
            image: resize_image(&self.image, width, height),
            mask: resize_mask(&self.mask, width, height),
            px_per_mm: self.px_per_mm * width as f64 / w as f64,
        }
    }

    /// The sample with its long side at `long_side` pixels.
    pub fn with_long_side(&self, long_side: u32) -> Sample {
        let long = self.image.width().max(self.image.height()).max(1);
        self.scaled(long_side.max(1) as f64 / long as f64)
    }

    /// The sample brought down so that its long side is at most `long_side`;
    /// never enlarged.
    pub fn shrunk(self, long_side: u32) -> Sample {
        if self.image.width().max(self.image.height()) <= long_side {
            self
        } else {
            self.with_long_side(long_side)
        }
    }

    /// The share of its pixels that are terrain, 0 to 1.
    pub fn terrain_share(&self) -> f64 {
        let (w, h) = self.mask.dimensions();
        let n = self.mask.pixels().filter(|p| p.0[0] == TERRAIN).count();
        n as f64 / (w as f64 * h as f64).max(1.0)
    }

    fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Sample {
        Sample {
            image: imageops::crop_imm(&self.image, x, y, width, height).to_image(),
            mask: imageops::crop_imm(&self.mask, x, y, width, height).to_image(),
            px_per_mm: self.px_per_mm,
        }
    }

    /// The smallest box holding all its terrain: x, y, width, height.
    fn terrain_box(&self) -> Option<(u32, u32, u32, u32)> {
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for (x, y, p) in self.mask.enumerate_pixels() {
            if p.0[0] == TERRAIN {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        (x0 <= x1).then(|| (x0, y0, x1 - x0 + 1, y1 - y0 + 1))
    }

    /// A random pixel of terrain, where one is found in a few tries.
    fn terrain_point(&self, random: &mut Random) -> Option<(u32, u32)> {
        let (w, h) = self.mask.dimensions();
        (0..200)
            .map(|_| {
                (
                    random.below(w as usize) as u32,
                    random.below(h as usize) as u32,
                )
            })
            .find(|&(x, y)| self.mask.get_pixel(x, y).0[0] == TERRAIN)
    }
}

/// A new sheet for a map: see the module's documentation.
#[derive(Clone, Debug, Serialize)]
pub struct Sheet {
    /// The margins, in mm of paper: left, top, right, bottom.
    pub margins: [f64; 4],
    /// The paper's colour.
    pub paper: [u8; 3],
    /// Whether a second map is laid beside the first.
    pub second_map: bool,
    /// Whether the second map goes beside the first (or under it).
    pub side_by_side: bool,
    /// The gap between the two maps, in mm.
    pub gap: f64,
    /// How many pieces of other maps' margins go into the margins.
    pub pieces: usize,
}

/// How the sample is printed and scanned: see the module's documentation.
/// Every value at its neutral one changes nothing.
#[derive(Clone, Debug, Serialize)]
pub struct Print {
    /// Added to every channel, -1 to 1 (0 is none).
    pub brightness: f64,
    /// Around the middle grey (1 is none).
    pub contrast: f64,
    /// The power each channel is raised to (1 is none).
    pub gamma: f64,
    /// The colours' strength (1 is none, 0 grey).
    pub saturation: f64,
    /// The hue turned by this many degrees.
    pub hue: f64,
    /// Each channel multiplied by this: yellowed or tinted paper.
    pub tint: Option<[f64; 3]>,
    /// A shadow across the sheet: the direction it darkens to (radians) and
    /// how dark it gets there (0 to 1).
    pub shade: Option<(f64, f64)>,
    /// Blur, a standard deviation in pixels (0 is none).
    pub blur: f64,
    /// Noise, a standard deviation in levels of 255 (0 is none).
    pub noise: f64,
    /// A JPEG quality the sample ends up at.
    pub jpeg: Option<u8>,
}

impl Print {
    /// Nothing changed.
    pub fn none() -> Print {
        Print {
            brightness: 0.0,
            contrast: 1.0,
            gamma: 1.0,
            saturation: 1.0,
            hue: 0.0,
            tint: None,
            shade: None,
            blur: 0.0,
            noise: 0.0,
            jpeg: None,
        }
    }

    /// A print at random, mostly mild.
    pub fn random(random: &mut Random) -> Print {
        let mut p = Print::none();
        if random.chance(0.6) {
            p.brightness = random.symmetric(0.1);
        }
        if random.chance(0.6) {
            p.contrast = random.between(0.8, 1.2);
        }
        if random.chance(0.4) {
            p.gamma = random.between(0.8, 1.25);
        }
        if random.chance(0.4) {
            p.saturation = random.between(0.6, 1.25);
        }
        if random.chance(0.05) {
            p.saturation = 0.0;
        }
        if random.chance(0.25) {
            p.hue = random.symmetric(8.0);
        }
        if random.chance(0.25) {
            p.tint = Some([1.0, random.between(0.96, 1.0), random.between(0.82, 0.98)]);
        }
        if random.chance(0.15) {
            p.shade = Some((
                random.between(0.0, std::f64::consts::TAU),
                random.between(0.1, 0.35),
            ));
        }
        if random.chance(0.25) {
            p.blur = random.between(0.3, 1.2);
        }
        if random.chance(0.25) {
            p.noise = random.between(2.0, 8.0);
        }
        if random.chance(0.3) {
            p.jpeg = Some(random.in_range(35, 90) as u8);
        }
        p
    }
}

/// What [`augment`] does to a sample. Lengths are in mm of paper unless they
/// say pixels.
#[derive(Clone, Debug, Serialize)]
pub struct Recipe {
    /// A new sheet, where there is one.
    pub sheet: Option<Sheet>,
    /// How many boxes are pasted over the terrain.
    pub boxes: usize,
    /// Whether a course is drawn onto the terrain.
    pub course: bool,
    /// Whether a control description table is drawn: on white (`true`, a
    /// hole in the mask) or straight onto the map (terrain).
    pub description_table: Option<bool>,
    /// Quarter turns clockwise, 0 to 3.
    pub quarter_turns: u8,
    /// Mirrored left to right (after the turns).
    pub mirror: bool,
    /// Turned by this many degrees more, the background showing around it.
    pub tilt: f64,
    /// What shows around a tilted sheet: the scanner's lid, a table.
    pub background: [u8; 3],
    /// The part kept, as shares of the width and height: left, top, right,
    /// bottom.
    pub crop: Option<[f64; 4]>,
    /// The sample's long side at the end, in pixels.
    pub long_side: u32,
    /// How it is printed and scanned.
    pub print: Print,
}

impl Recipe {
    /// Nothing but the size: what a validation or test map is read at.
    pub fn plain(long_side: u32) -> Recipe {
        Recipe {
            sheet: None,
            boxes: 0,
            course: false,
            description_table: None,
            quarter_turns: 0,
            mirror: false,
            tilt: 0.0,
            background: [255, 255, 255],
            crop: None,
            long_side,
            print: Print::none(),
        }
    }

    /// A recipe at random, around a long side of `long_side` pixels (0.8 to
    /// 1.25 times it).
    pub fn random(long_side: u32, random: &mut Random) -> Recipe {
        let sheet = random.chance(0.25).then(|| {
            let margin = |random: &mut Random| {
                if random.chance(0.3) {
                    random.between(2.0, 8.0)
                } else {
                    random.between(8.0, 45.0)
                }
            };
            let tone = random.between(0.0, 12.0);
            Sheet {
                margins: [
                    margin(random),
                    margin(random),
                    margin(random),
                    margin(random),
                ],
                paper: [
                    (255.0 - tone) as u8,
                    (255.0 - tone * random.between(0.8, 1.2)).clamp(0.0, 255.0) as u8,
                    (255.0 - tone * random.between(1.0, 2.0)).clamp(0.0, 255.0) as u8,
                ],
                second_map: random.chance(0.3),
                side_by_side: random.chance(0.5),
                gap: random.between(3.0, 25.0),
                pieces: random.in_range(1, 5),
            }
        });
        let boxes = if random.chance(0.4) {
            random.in_range(1, 3)
        } else {
            0
        };
        let course = random.chance(0.35);
        let description_table = random.chance(0.2).then(|| random.chance(0.7));
        let quarter_turns = if random.chance(0.5) {
            0
        } else {
            random.in_range(1, 3) as u8
        };
        let mirror = random.chance(0.3);
        let tilt = if random.chance(0.3) {
            random.symmetric(8.0)
        } else {
            0.0
        };
        let background = match random.below(10) {
            0..=4 => {
                let v = random.between(225.0, 255.0) as u8;
                [v, v, v]
            }
            5..=7 => {
                let v = random.between(110.0, 200.0) as u8;
                [
                    v,
                    v,
                    (v as f64 * random.between(0.9, 1.05)).min(255.0) as u8,
                ]
            }
            _ => {
                let v = random.between(0.0, 60.0) as u8;
                [v, v, v]
            }
        };
        let crop = random.chance(0.35).then(|| {
            let (w, h) = (random.between(0.55, 1.0), random.between(0.55, 1.0));
            let (x, y) = (random.between(0.0, 1.0 - w), random.between(0.0, 1.0 - h));
            [x, y, x + w, y + h]
        });
        let long_side = (long_side as f64 * random.between(0.8, 1.25)).round() as u32;
        Recipe {
            sheet,
            boxes,
            course,
            description_table,
            quarter_turns,
            mirror,
            tilt,
            background,
            crop,
            long_side,
            print: Print::random(random),
        }
    }
}

/// Another map to take pieces from: its key and its sample, at any size.
/// `None` when there is none.
pub type Donor<'a> = dyn FnMut(&mut Random) -> Option<(String, Sample)> + 'a;

/// A sample [`augment`] made.
#[derive(Clone, Debug)]
pub struct Augmented {
    /// The map and its mask.
    pub sample: Sample,
    /// What was done.
    pub recipe: Recipe,
    /// The maps pieces were taken from.
    pub donors: Vec<String>,
}

/// Carries `recipe` out on `sample`, taking pieces of other maps from
/// `donor`. Best made from a sample at about twice the recipe's long side
/// ([`Sample::shrunk`]): everything before the last resize is done at the
/// sample's own size.
pub fn augment(
    sample: &Sample,
    recipe: &Recipe,
    donor: &mut Donor,
    random: &mut Random,
) -> Augmented {
    let mut donors = Vec::new();
    // Another map at this one's paper resolution.
    let mut other = |random: &mut Random, donors: &mut Vec<String>, px_per_mm: f64| {
        let (key, d) = donor(random)?;
        donors.push(key);
        let factor = (px_per_mm / d.px_per_mm).clamp(0.2, 5.0);
        Some(if (factor - 1.0).abs() < 0.02 {
            d
        } else {
            d.scaled(factor)
        })
    };

    let mut s = sample.clone();
    if let Some(sheet) = &recipe.sheet {
        let second = if sheet.second_map {
            other(random, &mut donors, s.px_per_mm)
        } else {
            None
        };
        if let Some(new) = new_sheet(&s, second.as_ref(), sheet) {
            s = new;
            for _ in 0..sheet.pieces {
                if let Some(d) = other(random, &mut donors, s.px_per_mm) {
                    paste_in_margin(&mut s, &d, random);
                }
            }
        }
    }
    for _ in 0..recipe.boxes {
        if let Some(d) = other(random, &mut donors, s.px_per_mm) {
            paste_over_terrain(&mut s, &d, random);
        }
    }
    if recipe.course {
        draw_course(&mut s, random);
    }
    if let Some(white) = recipe.description_table {
        draw_description_table(&mut s, white, random);
    }

    for _ in 0..recipe.quarter_turns % 4 {
        s.image = imageops::rotate90(&s.image);
        s.mask = imageops::rotate90(&s.mask);
    }
    if recipe.mirror {
        imageops::flip_horizontal_in_place(&mut s.image);
        imageops::flip_horizontal_in_place(&mut s.mask);
    }
    if recipe.tilt.abs() > 0.05 {
        s = tilt(&s, recipe.tilt, recipe.background);
    }
    if let Some([x0, y0, x1, y1]) = recipe.crop {
        let (w, h) = (s.image.width() as f64, s.image.height() as f64);
        let (x, y) = ((x0 * w) as u32, (y0 * h) as u32);
        let width = (((x1 - x0) * w) as u32).clamp(1, s.image.width() - x);
        let height = (((y1 - y0) * h) as u32).clamp(1, s.image.height() - y);
        s = s.crop(x, y, width, height);
    }
    let mut s = s.with_long_side(recipe.long_side);
    print(&mut s.image, &recipe.print, random);
    Augmented {
        sample: s,
        recipe: recipe.clone(),
        donors,
    }
}

// ---------- pieces of other maps ----------

/// Sums over boxes of a grid of counts, each in constant time.
struct Integral {
    width: usize,
    sums: Vec<u32>,
}

impl Integral {
    fn new(width: u32, height: u32, mut counts: impl FnMut(u32, u32) -> bool) -> Integral {
        let (w, h) = (width as usize, height as usize);
        let mut sums = vec![0u32; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0;
            for x in 0..w {
                row += counts(x as u32, y as u32) as u32;
                sums[(y + 1) * (w + 1) + x + 1] = sums[y * (w + 1) + x + 1] + row;
            }
        }
        Integral { width: w, sums }
    }

    /// How many count in the box `x..x + w`, `y..y + h`.
    fn sum(&self, x: u32, y: u32, w: u32, h: u32) -> u32 {
        let stride = self.width + 1;
        let (x0, y0, x1, y1) = (x as usize, y as usize, (x + w) as usize, (y + h) as usize);
        self.sums[y1 * stride + x1] + self.sums[y0 * stride + x0]
            - self.sums[y0 * stride + x1]
            - self.sums[y1 * stride + x0]
    }
}

/// Whether a pixel has ink on it rather than bare paper.
fn inked(p: &Rgb<u8>) -> bool {
    let [r, g, b] = p.0;
    let (lo, hi) = (r.min(g).min(b), r.max(g).max(b));
    lo < 190 || hi - lo > 60
}

/// A piece of `d` where it has no terrain and some ink: a title, a legend, a
/// logo. Between 12 and 70 mm wide.
fn margin_piece(d: &Sample, random: &mut Random) -> Option<RgbImage> {
    let (w, h) = d.image.dimensions();
    let terrain = Integral::new(w, h, |x, y| d.mask.get_pixel(x, y).0[0] == TERRAIN);
    let ink = Integral::new(w, h, |x, y| inked(d.image.get_pixel(x, y)));
    for _ in 0..80 {
        let pw = ((random.between(12.0, 70.0) * d.px_per_mm) as u32).clamp(8, w);
        let ph = ((pw as f64 * random.between(0.2, 1.4)) as u32).clamp(8, h);
        if pw > w || ph > h {
            continue;
        }
        let x = random.below((w - pw + 1) as usize) as u32;
        let y = random.below((h - ph + 1) as usize) as u32;
        if terrain.sum(x, y, pw, ph) > 0 {
            continue;
        }
        let share = ink.sum(x, y, pw, ph) as f64 / (pw as f64 * ph as f64);
        if (0.04..0.85).contains(&share) {
            return Some(imageops::crop_imm(&d.image, x, y, pw, ph).to_image());
        }
    }
    None
}

/// The map's terrain cut out (with what lies in its box) and laid on new
/// paper, beside `second`'s where there is one.
fn new_sheet(s: &Sample, second: Option<&Sample>, sheet: &Sheet) -> Option<Sample> {
    let cut = |s: &Sample| s.terrain_box().map(|(x, y, w, h)| s.crop(x, y, w, h));
    let first = cut(s)?;
    let second = second.and_then(cut);
    let mm = |v: f64| (v * s.px_per_mm).round().max(0.0) as u32;
    let [left, top, right, bottom] = sheet.margins.map(mm);
    let gap = mm(sheet.gap);
    let (fw, fh) = first.image.dimensions();
    let (content_w, content_h, second_at) = match &second {
        None => (fw, fh, (0, 0)),
        Some(b) => {
            let (bw, bh) = b.image.dimensions();
            if sheet.side_by_side {
                (fw + gap + bw, fh.max(bh), (fw + gap, 0))
            } else {
                (fw.max(bw), fh + gap + bh, (0, fh + gap))
            }
        }
    };
    let (width, height) = (left + content_w + right, top + content_h + bottom);
    let mut out = Sample {
        image: RgbImage::from_pixel(width, height, Rgb(sheet.paper)),
        mask: GrayImage::new(width, height),
        px_per_mm: s.px_per_mm,
    };
    let mut lay = |piece: &Sample, x: u32, y: u32| {
        imageops::replace(&mut out.image, &piece.image, x as i64, y as i64);
        imageops::replace(&mut out.mask, &piece.mask, x as i64, y as i64);
    };
    lay(&first, left, top);
    if let Some(b) = &second {
        lay(b, left + second_at.0, top + second_at.1);
    }
    Some(out)
}

/// A piece of `d`'s margin pasted where `s` has no terrain.
fn paste_in_margin(s: &mut Sample, d: &Sample, random: &mut Random) {
    let Some(piece) = margin_piece(d, random) else {
        return;
    };
    let (w, h) = s.image.dimensions();
    let (pw, ph) = piece.dimensions();
    if pw >= w || ph >= h {
        return;
    }
    let terrain = Integral::new(w, h, |x, y| s.mask.get_pixel(x, y).0[0] == TERRAIN);
    for _ in 0..40 {
        let x = random.below((w - pw) as usize) as u32;
        let y = random.below((h - ph) as usize) as u32;
        if terrain.sum(x, y, pw, ph) == 0 {
            imageops::replace(&mut s.image, &piece, x as i64, y as i64);
            return;
        }
    }
}

/// A piece of `d`'s margin pasted over `s`'s terrain, sometimes framed: a
/// hole in the mask.
fn paste_over_terrain(s: &mut Sample, d: &Sample, random: &mut Random) {
    let Some(piece) = margin_piece(d, random) else {
        return;
    };
    let Some((cx, cy)) = s.terrain_point(random) else {
        return;
    };
    let (w, h) = s.image.dimensions();
    let (pw, ph) = piece.dimensions();
    if pw >= w || ph >= h {
        return;
    }
    let x = (cx as i64 - pw as i64 / 2).clamp(0, (w - pw) as i64) as u32;
    let y = (cy as i64 - ph as i64 / 2).clamp(0, (h - ph) as i64) as u32;
    imageops::replace(&mut s.image, &piece, x as i64, y as i64);
    if random.chance(0.5) {
        let v = random.between(0.0, 90.0) as u8;
        let t = ((random.between(0.15, 0.6) * s.px_per_mm).round() as u32).max(1);
        for yy in y..y + ph {
            for xx in x..x + pw {
                if xx < x + t || xx >= x + pw - t || yy < y + t || yy >= y + ph - t {
                    s.image.put_pixel(xx, yy, Rgb([v, v, v]));
                }
            }
        }
    }
    for yy in y..y + ph {
        for xx in x..x + pw {
            s.mask.put_pixel(xx, yy, Luma([0]));
        }
    }
}

// ---------- the course and its table ----------

/// A made-up course over the terrain: 5 to 20 controls on terrain pixels, in
/// the order a short walk from one to the nearest next goes.
fn course_controls(s: &Sample, random: &mut Random) -> Vec<Control> {
    let n = random.in_range(5, 20);
    let mut left: Vec<(f64, f64)> = (0..n)
        .filter_map(|_| s.terrain_point(random))
        .map(|(x, y)| (x as f64 + 0.5, y as f64 + 0.5))
        .collect();
    if left.len() < 3 {
        return Vec::new();
    }
    let mut order = vec![left.swap_remove(random.below(left.len()))];
    while !left.is_empty() {
        let (lx, ly) = *order.last().unwrap();
        let nearest = (0..left.len())
            .min_by(|&a, &b| {
                let da = (left[a].0 - lx).hypot(left[a].1 - ly);
                let db = (left[b].0 - lx).hypot(left[b].1 - ly);
                da.total_cmp(&db)
            })
            .unwrap();
        // now and then a longer leg than the nearest
        let next = if random.chance(0.3) {
            random.below(left.len())
        } else {
            nearest
        };
        order.push(left.swap_remove(next));
    }
    let last = order.len() - 1;
    order
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| {
            let (kind, code) = match i {
                0 => (Kind::Start, "S1".to_string()),
                i if i == last => (Kind::Finish, "F1".to_string()),
                i => (Kind::Control, (30 + i * random.in_range(1, 7)).to_string()),
            };
            Control::new(x, y, kind, &code)
        })
        .collect()
}

/// A course drawn onto the terrain, in a random look without its
/// description table: the mask stays as it is.
fn draw_course(s: &mut Sample, random: &mut Random) {
    let controls = course_controls(s, random);
    if controls.is_empty() {
        return;
    }
    let mut look = Look::random(random);
    look.circles = true;
    look.description_table = false;
    let drawn = draw_named(&s.image, &controls, "", s.px_per_mm, &look, random);
    s.image = drawn.image;
}

/// A control description table, on white paper (its box a hole in the
/// mask) or straight onto the map (the map shows through it: terrain, the
/// mask unchanged).
fn draw_description_table(s: &mut Sample, white: bool, random: &mut Random) {
    let mut controls = course_controls(s, random);
    if controls.is_empty() {
        controls = (0..random.in_range(5, 20))
            .map(|i| Control::new(0.0, 0.0, Kind::Control, &(31 + i).to_string()))
            .collect();
    }
    let mut look = Look::random(random);
    look.circles = false;
    look.legs = false;
    look.forbidden_areas = 0;
    look.words = 0;
    look.description_table = true;
    let drawn = draw_named(&s.image, &controls, "", s.px_per_mm, &look, random);
    if !white {
        s.image = drawn.image;
        return;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, p) in drawn.mask.enumerate_pixels() {
        if p.0[0] > 0 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    if x0 > x1 {
        return;
    }
    let paper = Rgb([255, 255, 255]);
    for y in y0..=y1 {
        for x in x0..=x1 {
            if drawn.mask.get_pixel(x, y).0[0] < 128 {
                s.image.put_pixel(x, y, paper);
            } else {
                s.image.put_pixel(x, y, *drawn.image.get_pixel(x, y));
            }
            s.mask.put_pixel(x, y, Luma([0]));
        }
    }
}

// ---------- geometry ----------

/// The sample turned by `degrees` (clockwise), on a canvas holding all of
/// it, `background` around it (not terrain).
fn tilt(s: &Sample, degrees: f64, background: [u8; 3]) -> Sample {
    let (w, h) = (s.image.width() as f64, s.image.height() as f64);
    let (sin, cos) = degrees.to_radians().sin_cos();
    let width = (w * cos.abs() + h * sin.abs()).ceil() as u32;
    let height = (w * sin.abs() + h * cos.abs()).ceil() as u32;
    let (cx, cy) = (w / 2.0, h / 2.0);
    let (ox, oy) = (width as f64 / 2.0, height as f64 / 2.0);
    let mut image = RgbImage::from_pixel(width, height, Rgb(background));
    let mut mask = GrayImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            // where this pixel's centre comes from
            let (dx, dy) = (x as f64 + 0.5 - ox, y as f64 + 0.5 - oy);
            let sx = cos * dx + sin * dy + cx - 0.5;
            let sy = -sin * dx + cos * dy + cy - 0.5;
            if sx < -0.5 || sy < -0.5 || sx > w - 0.5 || sy > h - 0.5 {
                continue;
            }
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let at = |xx: f64, yy: f64| {
                let xi = xx.clamp(0.0, w - 1.0) as u32;
                let yi = yy.clamp(0.0, h - 1.0) as u32;
                s.image.get_pixel(xi, yi).0
            };
            let (a, b, c, d) = (
                at(x0, y0),
                at(x0 + 1.0, y0),
                at(x0, y0 + 1.0),
                at(x0 + 1.0, y0 + 1.0),
            );
            let mut p = [0u8; 3];
            for (i, v) in p.iter_mut().enumerate() {
                let top = a[i] as f64 * (1.0 - fx) + b[i] as f64 * fx;
                let low = c[i] as f64 * (1.0 - fx) + d[i] as f64 * fx;
                *v = (top * (1.0 - fy) + low * fy).round() as u8;
            }
            image.put_pixel(x, y, Rgb(p));
            let (nx, ny) = (
                sx.round().clamp(0.0, w - 1.0),
                sy.round().clamp(0.0, h - 1.0),
            );
            mask.put_pixel(x, y, *s.mask.get_pixel(nx as u32, ny as u32));
        }
    }
    Sample {
        image,
        mask,
        px_per_mm: s.px_per_mm,
    }
}

// ---------- print ----------

/// A normal number of mean 0 and deviation 1 (Box–Muller).
fn normal(random: &mut Random) -> f64 {
    let u = random.unit().max(1e-12);
    let v = random.unit();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A Gaussian blur of deviation `sigma` pixels, one axis then the other.
fn gaussian_blur(image: &mut RgbImage, sigma: f64) {
    let r = (sigma * 3.0).ceil() as i64;
    let kernel: Vec<f64> = (-r..=r)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f64 = kernel.iter().sum();
    let (w, h) = (image.width() as i64, image.height() as i64);
    for horizontal in [true, false] {
        let src = image.clone();
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f64; 3];
                for (k, wk) in kernel.iter().enumerate() {
                    let o = k as i64 - r;
                    let (sx, sy) = if horizontal {
                        ((x + o).clamp(0, w - 1), y)
                    } else {
                        (x, (y + o).clamp(0, h - 1))
                    };
                    let p = src.get_pixel(sx as u32, sy as u32).0;
                    for c in 0..3 {
                        acc[c] += p[c] as f64 * wk;
                    }
                }
                image.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb(acc.map(|v| (v / total).round().clamp(0.0, 255.0) as u8)),
                );
            }
        }
    }
}

/// The image printed and scanned as `print` says.
pub fn print(image: &mut RgbImage, print: &Print, random: &mut Random) {
    let (w, h) = (image.width() as f64, image.height() as f64);
    // The hue turned in YIQ, where it is a rotation of the two colour axes.
    let (hs, hc) = print.hue.to_radians().sin_cos();
    let shade = print.shade.map(|(angle, strength)| {
        let (dy, dx) = angle.sin_cos();
        // the projection of the corners on the direction, to put 0..1 on it
        let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|(x, y)| x * dx + y * dy);
        let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (dx, dy, lo, (hi - lo).max(1.0), strength)
    });
    let neutral = print.brightness == 0.0
        && print.contrast == 1.0
        && print.gamma == 1.0
        && print.saturation == 1.0
        && print.hue == 0.0
        && print.tint.is_none()
        && shade.is_none();
    if !neutral {
        for (x, y, p) in image.enumerate_pixels_mut() {
            let mut v = p.0.map(|c| c as f64 / 255.0);
            if let Some(t) = print.tint {
                for c in 0..3 {
                    v[c] *= t[c];
                }
            }
            if let Some((dx, dy, lo, span, strength)) = shade {
                let along = ((x as f64 * dx + y as f64 * dy) - lo) / span;
                let f = 1.0 - strength * along * along;
                v = v.map(|c| c * f);
            }
            for c in &mut v {
                *c = ((*c - 0.5) * print.contrast + 0.5 + print.brightness).clamp(0.0, 1.0);
                *c = c.powf(print.gamma);
            }
            if print.saturation != 1.0 || print.hue != 0.0 {
                let yy = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2];
                let i = 0.596 * v[0] - 0.274 * v[1] - 0.322 * v[2];
                let q = 0.211 * v[0] - 0.523 * v[1] + 0.312 * v[2];
                let (i, q) = (
                    (i * hc - q * hs) * print.saturation,
                    (i * hs + q * hc) * print.saturation,
                );
                v = [
                    yy + 0.956 * i + 0.621 * q,
                    yy - 0.272 * i - 0.647 * q,
                    yy - 1.106 * i + 1.703 * q,
                ];
            }
            p.0 = v.map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    if print.blur > 0.0 {
        gaussian_blur(image, print.blur);
    }
    if print.noise > 0.0 {
        for p in image.pixels_mut() {
            let n = normal(random) * print.noise;
            p.0 = p.0.map(|c| (c as f64 + n).round().clamp(0.0, 255.0) as u8);
        }
    }
    if let Some(quality) = print.jpeg {
        let mut bytes = Vec::new();
        let encoded = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
            .encode_image(&*image);
        if encoded.is_ok() {
            if let Ok(back) = image::load_from_memory(&bytes) {
                *image = back.into_rgb8();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet of white paper, a grey map in the middle (terrain) with a
    /// black title above it (not).
    fn sheet() -> Sample {
        let (w, h) = (300, 200);
        let mut image = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(w, h);
        for y in 40..180 {
            for x in 30..270 {
                image.put_pixel(x, y, Rgb([120, 180, 90]));
                mask.put_pixel(x, y, Luma([TERRAIN]));
            }
        }
        for y in 10..30 {
            for x in 60..240 {
                if (x / 4 + y / 4) % 2 == 0 {
                    image.put_pixel(x, y, Rgb([0, 0, 0]));
                }
            }
        }
        Sample::new(image, mask, 2.0)
    }

    fn donor(random: &mut Random) -> Option<(String, Sample)> {
        let _ = random;
        Some(("d".to_string(), sheet()))
    }

    #[test]
    fn a_plain_recipe_only_resizes() {
        let s = sheet();
        let mut random = Random::from_seed(1);
        let a = augment(&s, &Recipe::plain(150), &mut donor, &mut random);
        assert_eq!(a.sample.image.dimensions(), (150, 100));
        assert_eq!(a.sample.mask.dimensions(), (150, 100));
        assert!((a.sample.px_per_mm - 1.0).abs() < 1e-9);
        assert!((a.sample.terrain_share() - s.terrain_share()).abs() < 0.02);
        assert!(a.donors.is_empty());
    }

    #[test]
    fn every_recipe_keeps_image_and_mask_together() {
        let s = sheet();
        let mut random = Random::from_seed(7);
        for _ in 0..60 {
            let recipe = Recipe::random(200, &mut random);
            let a = augment(&s, &recipe, &mut donor, &mut random);
            assert_eq!(a.sample.image.dimensions(), a.sample.mask.dimensions());
            let long = a.sample.image.width().max(a.sample.image.height());
            assert_eq!(long, recipe.long_side, "{recipe:?}");
            assert!(a
                .sample
                .mask
                .pixels()
                .all(|p| p.0[0] == 0 || p.0[0] == TERRAIN));
        }
    }

    #[test]
    fn a_new_sheet_keeps_the_terrain_and_adds_margins() {
        let s = sheet();
        let sheet = Sheet {
            margins: [10.0, 5.0, 10.0, 5.0],
            paper: [250, 250, 240],
            second_map: false,
            side_by_side: true,
            gap: 5.0,
            pieces: 0,
        };
        let out = new_sheet(&s, None, &sheet).unwrap();
        // the map's 240 by 140 pixels, 20 and 10 pixels of margin round it
        assert_eq!(out.image.dimensions(), (240 + 40, 140 + 20));
        assert_eq!(out.mask.get_pixel(20, 10).0[0], TERRAIN);
        assert_eq!(out.mask.get_pixel(19, 10).0[0], 0);
        assert_eq!(*out.image.get_pixel(5, 5), Rgb([250, 250, 240]));
        let two = new_sheet(
            &s,
            Some(&s),
            &Sheet {
                second_map: true,
                ..sheet
            },
        )
        .unwrap();
        assert_eq!(two.image.dimensions(), (240 * 2 + 10 + 40, 140 + 20));
        // the gap between the two maps is not terrain
        assert_eq!(two.mask.get_pixel(20 + 240 + 5, 50).0[0], 0);
        assert_eq!(two.mask.get_pixel(20 + 240 + 10, 50).0[0], TERRAIN);
    }

    #[test]
    fn a_box_over_the_terrain_is_a_hole_and_a_course_is_not() {
        let mut random = Random::from_seed(3);
        let mut s = sheet();
        let before = s.terrain_share();
        draw_course(&mut s, &mut random);
        assert_eq!(s.terrain_share(), before);
        assert_ne!(s.image, sheet().image);
        let mut holed = false;
        for _ in 0..10 {
            let mut t = sheet();
            paste_over_terrain(&mut t, &sheet(), &mut random);
            holed |= t.terrain_share() < before;
        }
        assert!(holed);
    }

    #[test]
    fn a_description_table_on_white_is_a_hole_and_one_straight_on_the_map_is_not() {
        let mut random = Random::from_seed(7);
        let before = sheet().terrain_share();
        let mut holed = false;
        for _ in 0..10 {
            let mut straight = sheet();
            draw_description_table(&mut straight, false, &mut random);
            assert_eq!(straight.terrain_share(), before);
            assert_ne!(straight.image, sheet().image);
            let mut white = sheet();
            draw_description_table(&mut white, true, &mut random);
            holed |= white.terrain_share() < before;
        }
        assert!(holed);
    }

    #[test]
    fn the_title_is_found_as_a_margin_piece() {
        let mut random = Random::from_seed(5);
        let s = sheet();
        let piece = (0..20).find_map(|_| margin_piece(&s, &mut random)).unwrap();
        assert!(piece.pixels().any(|p| p.0 == [0, 0, 0]));
        assert!(!piece.pixels().any(|p| p.0 == [120, 180, 90]));
    }

    #[test]
    fn a_tilt_keeps_the_middle_and_shows_the_background_in_the_corners() {
        let s = sheet();
        let t = tilt(&s, 10.0, [10, 20, 30]);
        assert!(t.image.width() > 300 && t.image.height() > 200);
        assert_eq!(*t.image.get_pixel(0, 0), Rgb([10, 20, 30]));
        assert_eq!(t.mask.get_pixel(0, 0).0[0], 0);
        let (cx, cy) = (t.image.width() / 2, t.image.height() / 2);
        assert_eq!(t.mask.get_pixel(cx, cy).0[0], TERRAIN);
    }

    #[test]
    fn a_neutral_print_changes_nothing() {
        let mut image = sheet().image;
        let before = image.clone();
        print(&mut image, &Print::none(), &mut Random::from_seed(1));
        assert_eq!(image, before);
        let mut grey = before.clone();
        print(
            &mut grey,
            &Print {
                saturation: 0.0,
                ..Print::none()
            },
            &mut Random::from_seed(1),
        );
        let p = grey.get_pixel(100, 100).0;
        assert!(
            p[0].abs_diff(p[1]) <= 1 && p[1].abs_diff(p[2]) <= 1,
            "{p:?}"
        );
    }
}
