//! What the training half does to OpenStreetMap's classes so that the
//! network does not learn to copy them: switching an input off, and
//! spoiling OpenStreetMap where it is kept.
//!
//! OpenStreetMap is there almost everywhere, and where it is it is often
//! right — the buildings, the water — so a network given it beside the
//! photo can get far by copying it and stop looking at the photo. Two
//! things keep it looking (see `mds/PhotoOsm.md`):
//!
//! * **switching an input off** ([`OsmAugment::draw`]): a sample has
//!   OpenStreetMap off now and then, and, of those which keep it, the
//!   photo off now and then. Never both. The network so learns to read
//!   each alone, which is also what it will be asked to do where either is
//!   missing;
//! * **spoiling what is kept** ([`OsmAugment::corrupt`]): a whole class
//!   left out, holes cut, a class's edge eaten into or grown, the whole
//!   grid moved a pixel or two. The first three are how missing data looks
//!   in OpenStreetMap — nothing, the background — and the last two how
//!   data drawn a little off looks. The move stays very small on purpose:
//!   OpenStreetMap is rarely further off than a metre, and a larger one
//!   would only be noise.
//!
//! OpenStreetMap's own mistakes — landuse drawn over the buildings and
//! streets in it, vegetation mapped as open land or not at all — are in
//! every sample already, and need nothing here.

use crate::net::photo::data::{Inputs, BACKGROUND, IGNORE};
use crate::random::Random;

/// How often the inputs are switched off and OpenStreetMap is spoilt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OsmAugment {
    /// The chance a sample has OpenStreetMap off.
    pub osm_dropout: f64,
    /// The chance a sample which keeps OpenStreetMap has its photo off.
    pub photo_dropout: f64,
    /// The chance a sample which keeps OpenStreetMap has it spoilt.
    pub corruption: f64,
    /// The most OpenStreetMap is moved by, pixels on each axis: nought
    /// never moves it.
    pub max_shift: usize,
}

impl Default for OsmAugment {
    fn default() -> OsmAugment {
        OsmAugment {
            osm_dropout: 0.30,
            photo_dropout: 0.15,
            corruption: 0.5,
            max_shift: 2,
        }
    }
}

/// The ways [`OsmAugment::corrupt`] spoils OpenStreetMap, each chosen half
/// the time, at least one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corruption {
    /// Every pixel of one class there becomes the background.
    Erase,
    /// A few rectangles become the background.
    Cutout,
    /// One class's edge eaten into (to the background) or grown (over its
    /// neighbours) by one or two pixels.
    Morph,
    /// The whole grid moved, the pixels it uncovers the background.
    Shift,
}

impl OsmAugment {
    /// Nothing switched off and nothing spoilt: what a validation half has.
    pub fn none() -> OsmAugment {
        OsmAugment {
            osm_dropout: 0.0,
            photo_dropout: 0.0,
            corruption: 0.0,
            max_shift: 0,
        }
    }

    /// Which inputs a training sample has, `osm` saying whether its frame
    /// has OpenStreetMap to read at all: OpenStreetMap off with
    /// [`osm_dropout`](Self::osm_dropout), otherwise the photo off with
    /// [`photo_dropout`](Self::photo_dropout). Never neither.
    pub fn draw(&self, osm: bool, random: &mut Random) -> Inputs {
        if !osm || random.chance(self.osm_dropout) {
            Inputs::Photo
        } else if random.chance(self.photo_dropout) {
            Inputs::Osm
        } else {
            Inputs::Both
        }
    }

    /// Spoils `osm`, `[side, side]`, with chance
    /// [`corruption`](Self::corruption), and says how.
    pub fn corrupt(&self, osm: &mut [u8], side: usize, random: &mut Random) -> Vec<Corruption> {
        if self.corruption <= 0.0 || !random.chance(self.corruption) {
            return Vec::new();
        }
        let mut ways: Vec<Corruption> = [
            Corruption::Erase,
            Corruption::Cutout,
            Corruption::Morph,
            Corruption::Shift,
        ]
        .into_iter()
        .filter(|&way| way != Corruption::Shift || self.max_shift > 0)
        .collect();
        let all = ways.clone();
        ways.retain(|_| random.chance(0.5));
        if ways.is_empty() {
            ways.push(all[random.below(all.len())]);
        }
        for &way in &ways {
            match way {
                Corruption::Erase => erase_class(osm, random),
                Corruption::Cutout => cutout(osm, side, random),
                Corruption::Morph => morph(osm, side, random),
                Corruption::Shift => {
                    let max = self.max_shift as isize;
                    let (mut dx, mut dy) = (0, 0);
                    while dx == 0 && dy == 0 {
                        dx = random.in_range(0, 2 * self.max_shift) as isize - max;
                        dy = random.in_range(0, 2 * self.max_shift) as isize - max;
                    }
                    shift(osm, side, dx, dy);
                }
            }
        }
        ways
    }
}

/// The classes `osm` has, the background left out.
fn classes_in(osm: &[u8]) -> Vec<u8> {
    let mut seen = [false; 256];
    for &value in osm {
        seen[usize::from(value)] = true;
    }
    (0..=255u8)
        .filter(|&c| seen[usize::from(c)] && c != BACKGROUND && c != IGNORE)
        .collect()
}

/// Every pixel of one class `osm` has becomes the background.
fn erase_class(osm: &mut [u8], random: &mut Random) {
    if let Some(&class) = random.pick(&classes_in(osm)) {
        for value in osm.iter_mut().filter(|v| **v == class) {
            *value = BACKGROUND;
        }
    }
}

/// One to three rectangles, an eighth to a third of the side across each
/// way, become the background.
fn cutout(osm: &mut [u8], side: usize, random: &mut Random) {
    if side == 0 {
        return;
    }
    let (least, most) = ((side / 8).max(1), (side / 3).max(1));
    for _ in 0..random.in_range(1, 3) {
        let (w, h) = (random.in_range(least, most), random.in_range(least, most));
        let (left, top) = (random.below(side - w + 1), random.below(side - h + 1));
        for y in top..top + h {
            osm[y * side + left..y * side + left + w].fill(BACKGROUND);
        }
    }
}

/// One class `osm` has, its edge eaten into or grown by one or two pixels.
fn morph(osm: &mut [u8], side: usize, random: &mut Random) {
    if let Some(&class) = random.pick(&classes_in(osm)) {
        let radius = random.in_range(1, 2);
        if random.chance(0.5) {
            erode(osm, side, class, radius);
        } else {
            dilate(osm, side, class, radius);
        }
    }
}

/// Whether any pixel within `radius` of (`x`, `y`) (a square of them, inside
/// the grid) passes `test`.
fn any_near(
    osm: &[u8],
    side: usize,
    x: usize,
    y: usize,
    radius: usize,
    test: impl Fn(u8) -> bool,
) -> bool {
    let (x0, x1) = (x.saturating_sub(radius), (x + radius).min(side - 1));
    let (y0, y1) = (y.saturating_sub(radius), (y + radius).min(side - 1));
    (y0..=y1).any(|ny| (x0..=x1).any(|nx| test(osm[ny * side + nx])))
}

/// Each pixel of `class` within `radius` of one of another class becomes
/// the background. The edge of the grid is not an edge of the class.
fn erode(osm: &mut [u8], side: usize, class: u8, radius: usize) {
    let before = osm.to_vec();
    for y in 0..side {
        for x in 0..side {
            if before[y * side + x] == class
                && any_near(&before, side, x, y, radius, |v| v != class)
            {
                osm[y * side + x] = BACKGROUND;
            }
        }
    }
}

/// Each pixel within `radius` of one of `class` becomes `class`.
fn dilate(osm: &mut [u8], side: usize, class: u8, radius: usize) {
    let before = osm.to_vec();
    for y in 0..side {
        for x in 0..side {
            if before[y * side + x] != class
                && any_near(&before, side, x, y, radius, |v| v == class)
            {
                osm[y * side + x] = class;
            }
        }
    }
}

/// The whole grid moved `dx` right and `dy` down, the pixels it uncovers
/// the background.
fn shift(osm: &mut [u8], side: usize, dx: isize, dy: isize) {
    let before = osm.to_vec();
    for y in 0..side {
        for x in 0..side {
            let (from_x, from_y) = (x as isize - dx, y as isize - dy);
            let inside =
                (0..side as isize).contains(&from_x) && (0..side as isize).contains(&from_y);
            osm[y * side + x] = if inside {
                before[from_y as usize * side + from_x as usize]
            } else {
                BACKGROUND
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of four quarters, of classes 1 to 4.
    fn quarters(side: usize) -> Vec<u8> {
        (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                1 + u8::from(x >= side / 2) + 2 * u8::from(y >= side / 2)
            })
            .collect()
    }

    #[test]
    fn a_sample_never_loses_both_inputs() {
        let all_off = OsmAugment {
            osm_dropout: 0.5,
            photo_dropout: 1.0,
            ..OsmAugment::default()
        };
        let mut random = Random::from_seed(1);
        let mut seen = std::collections::BTreeMap::new();
        for _ in 0..10_000 {
            *seen.entry(all_off.draw(true, &mut random)).or_insert(0) += 1;
        }
        assert_eq!(seen.get(&Inputs::Both), None);
        assert!((4500..5500).contains(&seen[&Inputs::Osm]), "{seen:?}");
        // Without OpenStreetMap there is the photo alone, whatever the chances.
        assert!((0..100).all(|_| all_off.draw(false, &mut random) == Inputs::Photo));

        // The default chances: 0.3 photo alone, 0.7 × 0.15 OSM alone.
        let mut random = Random::from_seed(2);
        let osm_alone = (0..10_000)
            .filter(|_| OsmAugment::default().draw(true, &mut random) == Inputs::Osm)
            .count();
        assert!((900..1200).contains(&osm_alone), "{osm_alone}");
    }

    /// Erasing, cutting out and eroding only ever write the background.
    #[test]
    fn erase_cutout_and_erosion_only_write_the_background() {
        let side = 16;
        let original = quarters(side);
        for seed in 0..50 {
            let mut random = Random::from_seed(seed);
            for op in 0..3 {
                let mut osm = original.clone();
                match op {
                    0 => erase_class(&mut osm, &mut random),
                    1 => cutout(&mut osm, side, &mut random),
                    _ => erode(&mut osm, side, 1 + random.below(4) as u8, 2),
                }
                assert_eq!(osm.len(), original.len());
                assert!(osm != original, "op {op} changed nothing");
                for (now, was) in osm.iter().zip(&original) {
                    assert!(
                        now == was || *now == BACKGROUND,
                        "op {op}: {was} became {now}"
                    );
                }
            }
        }
        // An erased class is gone, and the others are all still there.
        let mut osm = original.clone();
        erase_class(&mut osm, &mut Random::from_seed(4));
        assert_eq!(classes_in(&osm).len(), 3);
    }

    /// An erosion eats `radius` pixels into a class at its edge with
    /// another, and a dilation grows it as far, over its neighbours only.
    #[test]
    fn erosion_and_dilation_move_the_edge_by_the_radius() {
        let side = 8;
        let original = quarters(side);
        let mut eroded = original.clone();
        erode(&mut eroded, side, 1, 2);
        // Class 1 is the top left 4×4: two pixels off its right and bottom.
        assert_eq!(eroded.iter().filter(|&&v| v == 1).count(), 4);
        let mut grown = original.clone();
        dilate(&mut grown, side, 1, 1);
        assert_eq!(grown.iter().filter(|&&v| v == 1).count(), 25);
        for (now, was) in grown.iter().zip(&original) {
            assert!(now == was || *now == 1);
        }
    }

    /// A shift moves the grid by its offset, and no further than the most
    /// it is allowed.
    #[test]
    fn a_shift_moves_by_at_most_the_largest_shift() {
        let side = 8;
        let original: Vec<u8> = (0..side * side).map(|i| (i % 250 + 1) as u8).collect();
        let mut moved = original.clone();
        shift(&mut moved, side, 2, -1);
        assert_eq!(moved[0], BACKGROUND);
        assert_eq!(moved[2], original[side]);
        assert_eq!(moved[(side - 1) * side + 5], BACKGROUND);

        let augment = OsmAugment {
            corruption: 1.0,
            max_shift: 2,
            ..OsmAugment::none()
        };
        let mut shifted = 0;
        for seed in 0..200 {
            let mut osm = original.clone();
            let ways = augment.corrupt(&mut osm, side, &mut Random::from_seed(seed));
            assert!(!ways.is_empty());
            if ways == [Corruption::Shift] {
                shifted += 1;
                // Every value still there sits at most two pixels from home.
                for (i, &v) in osm.iter().enumerate() {
                    if v != BACKGROUND {
                        let home = usize::from(v - 1);
                        let (dx, dy) = (
                            (i % side) as isize - (home % side) as isize,
                            (i / side) as isize - (home / side) as isize,
                        );
                        assert!(dx.abs() <= 2 && dy.abs() <= 2, "{dx} {dy}");
                        assert!(dx != 0 || dy != 0);
                    }
                }
            }
        }
        assert!(shifted > 0);
        // With no shift allowed, the grid is never moved.
        let still = OsmAugment {
            max_shift: 0,
            ..augment
        };
        for seed in 0..200 {
            let mut osm = original.clone();
            let ways = still.corrupt(&mut osm, side, &mut Random::from_seed(seed));
            assert!(!ways.contains(&Corruption::Shift));
        }
        // And at a chance of nought, nothing is spoilt at all.
        let mut osm = original.clone();
        assert!(OsmAugment::none()
            .corrupt(&mut osm, side, &mut Random::from_seed(1))
            .is_empty());
        assert_eq!(osm, original);
    }
}
