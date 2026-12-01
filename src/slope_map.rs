//! A slope map of a terrain model: a grey picture of how steep the ground is,
//! white where it is flat, black where it is [`BLACK_AT_PERCENT`] or steeper,
//! to go with the contour lines [`crate::contour_lines`] draws from the same
//! model, as a template behind the map (a PNG and its world file, which
//! Mapper reads beside it: [`crate::image_template`]).
//!
//! The steps, in the order [`slope_map`] takes them:
//!
//! - the model blurred ([`crate::contour_lines::smooth`], [`SMOOTH_M`]),
//!   so a LiDAR model's every stone does not show as a speck: less than the
//!   contour lines blur it (2 m), so the grey keeps shapes of a few meters
//!   the lines leave out;
//! - the slope of each pixel by Horn's method (the 3 × 3 weighted
//!   differences GDAL's `gdaldem slope` takes), in percent (100 % is 45°).
//!   A neighbour
//!   without an elevation, or past the raster's edge, counts as the pixel
//!   itself; a pixel without one has no slope;
//! - the slopes of each block of pixels about [`PIXEL_M`] wide averaged into
//!   one: a 0.5 m LiDAR model gives a 1 m picture, a quarter of the pixels,
//!   which shows the same at a map's scales; a coarser model keeps its own;
//! - each mapped to a grey, linearly, on the same scale for every model and
//!   map ([`grey`]); a pixel without a slope transparent.
//!
//! Only a north-up raster is read (as `mauro terrain` writes it): a turned
//! one is refused.

use crate::contour_lines::smooth;
use crate::dem_geo_tiff_evaluator::GeoRaster;

/// The slope drawn black, in percent (about 56°): anything steeper is black
/// too.
pub const BLACK_AT_PERCENT: f64 = 150.0;
/// How much the model is blurred first: a Gaussian's standard deviation, in
/// meters on the ground.
pub const SMOOTH_M: f64 = 0.75;
/// About how wide a pixel of the picture is, in meters on the ground.
pub const PIXEL_M: f64 = 1.0;

/// A slope map: the picture and where it is.
#[derive(Clone, Debug)]
pub struct SlopeMap {
    /// The picture: an 8-bit grey PNG with transparency.
    pub png: Vec<u8>,
    /// Where it is on the earth, in the model's CRS, as Mapper reads it beside
    /// the picture (`.pgw`): the pixel's width, two rotation terms (0), its
    /// height (negative, rows go south), the centre of the top-left pixel.
    pub world_file: String,
    /// Its pixel, in meters on the ground.
    pub pixel_m: f64,
    /// Its width, in pixels.
    pub width: u32,
    /// Its height, in pixels.
    pub height: u32,
}

/// The grey of a slope of `percent`: 255 (white) flat, 0 (black) at
/// [`BLACK_AT_PERCENT`] and steeper, linearly between.
pub fn grey(percent: f64) -> u8 {
    (255.0 * (1.0 - (percent / BLACK_AT_PERCENT).clamp(0.0, 1.0))).round() as u8
}

/// The slope map of `raster` (a terrain model in a projected CRS, in
/// meters): see the module. An error where it is turned, smaller than 3 × 3
/// pixels, or has no elevations.
pub fn slope_map(raster: &GeoRaster) -> Result<SlopeMap, String> {
    let t = &raster.transform;
    if t.row_x != 0.0 || t.col_y != 0.0 {
        return Err("the terrain model is turned: only a north-up one is read".to_string());
    }
    let (dx, dy) = (t.col_x.abs(), t.row_y.abs());
    if !(dx.is_finite() && dy.is_finite() && dx > 0.0 && dy > 0.0) {
        return Err("the terrain model's pixel has no size".to_string());
    }
    let (w, h) = (raster.width, raster.height);
    if w < 3 || h < 3 {
        return Err(format!("the terrain model is too small: {w} × {h} pixels"));
    }
    if raster.values.iter().all(|v| v.is_nan()) {
        return Err("the terrain model has no elevations".to_string());
    }
    let pixel = (dx * dy).sqrt();
    let z = smooth(&raster.values, w, h, SMOOTH_M / pixel);
    // Whole pixels of the model to a pixel of the picture: k × k of them.
    let k = ((PIXEL_M / pixel).round() as usize).clamp(1, 255);
    let (ow, oh) = (w.div_ceil(k), h.div_ceil(k));
    let mut sum = vec![0f32; ow * oh];
    let mut count = vec![0u16; ow * oh];
    for r in 0..h {
        for c in 0..w {
            if let Some(s) = slope_at(&z, w, h, c, r, dx, dy) {
                let o = (r / k) * ow + c / k;
                sum[o] += s as f32;
                count[o] += 1;
            }
        }
    }
    drop(z);
    let mut pixels = Vec::with_capacity(ow * oh * 2);
    for (s, n) in sum.iter().zip(&count) {
        if *n == 0 {
            pixels.extend_from_slice(&[255, 0]);
        } else {
            pixels.extend_from_slice(&[grey(f64::from(*s / f32::from(*n))), 255]);
        }
    }
    let (width, height) = (ow as u32, oh as u32);
    let png = encode(&pixels, width, height)?;
    let half = k as f64 / 2.0;
    let (cx, cy) = t.pixel_to_world(half, half);
    let world_file = format!(
        "{}\n0\n0\n{}\n{cx}\n{cy}\n",
        t.col_x * k as f64,
        t.row_y * k as f64
    );
    Ok(SlopeMap {
        png,
        world_file,
        pixel_m: pixel * k as f64,
        width,
        height,
    })
}

/// The slope at pixel `(c, r)` of `z` (`w` × `h`, pixels `dx` × `dy` meters),
/// in percent, by Horn's method; `None` where it has no elevation.
fn slope_at(z: &[f64], w: usize, h: usize, c: usize, r: usize, dx: f64, dy: f64) -> Option<f64> {
    let centre = z[r * w + c];
    if centre.is_nan() {
        return None;
    }
    let at = |dc: isize, dr: isize| {
        let (cc, rr) = (c as isize + dc, r as isize + dr);
        if cc < 0 || rr < 0 || cc >= w as isize || rr >= h as isize {
            return centre;
        }
        let v = z[rr as usize * w + cc as usize];
        if v.is_nan() {
            centre
        } else {
            v
        }
    };
    let (a, b, cn) = (at(-1, -1), at(0, -1), at(1, -1));
    let (d, f) = (at(-1, 0), at(1, 0));
    let (g, hh, i) = (at(-1, 1), at(0, 1), at(1, 1));
    let east = ((cn + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx);
    let south = ((g + 2.0 * hh + i) - (a + 2.0 * b + cn)) / (8.0 * dy);
    Some(100.0 * east.hypot(south))
}

/// `pixels` (grey and alpha, row by row) as a PNG.
fn encode(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::GrayscaleAlpha);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(pixels).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dem_geo_tiff_evaluator::{AffineTransform, CrsKey};

    /// A `w` × `h` raster of `pixel` m pixels, its top-left corner at (1000,
    /// 2000), of elevations `z(x, y)` in meters from that corner (y south).
    fn raster(w: usize, h: usize, pixel: f64, z: impl Fn(f64, f64) -> f64) -> GeoRaster {
        let mut values = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                values.push(z((c as f64 + 0.5) * pixel, (r as f64 + 0.5) * pixel));
            }
        }
        GeoRaster {
            width: w,
            height: h,
            values,
            transform: AffineTransform {
                origin_x: 1000.0,
                origin_y: 2000.0,
                col_x: pixel,
                row_x: 0.0,
                col_y: 0.0,
                row_y: -pixel,
            },
            crs: CrsKey::Projected(32632),
        }
    }

    fn decoded(map: &SlopeMap) -> image::GrayAlphaImage {
        image::load_from_memory(&map.png).unwrap().to_luma_alpha8()
    }

    #[test]
    fn greys_run_from_white_flat_to_black_at_150_percent() {
        assert_eq!(grey(0.0), 255);
        assert_eq!(grey(75.0), 128);
        assert_eq!(grey(150.0), 0);
        assert_eq!(grey(275.0), 0);
    }

    /// Whether every pixel at least 7 from the picture's edges and from
    /// columns `gap` has the grey and alpha `want`: the blur (3 sigmas, 3
    /// pixels) reaches no further, so the plane is still a plane there.
    fn inside_is(img: &image::GrayAlphaImage, gap: u32, want: [u8; 2]) -> bool {
        img.enumerate_pixels()
            .filter(|(c, r, _)| {
                *c >= gap + 7 && *r >= 7 && *c + 7 < img.width() && *r + 7 < img.height()
            })
            .all(|(_, _, p)| p.0 == want)
    }

    #[test]
    fn a_plane_has_its_own_slope() {
        // 30° up to the east, 57.7 %: 157.
        let rise = 30f64.to_radians().tan();
        let map = slope_map(&raster(30, 24, 1.0, |x, _| x * rise)).unwrap();
        let img = decoded(&map);
        assert_eq!((img.width(), img.height()), (30, 24));
        assert!(inside_is(&img, 0, [157, 255]));
        // At the edges the blur leans inward, but the plane still slopes.
        assert!(img.pixels().all(|p| p.0[0] < 255 && p.0[1] == 255));
        // Flat: white, everywhere.
        let flat = decoded(&slope_map(&raster(5, 5, 1.0, |_, _| 120.0)).unwrap());
        assert!(flat.pixels().all(|p| p.0 == [255, 255]));
    }

    #[test]
    fn a_slope_down_to_the_south_is_as_steep() {
        let rise = 30f64.to_radians().tan();
        let img = decoded(&slope_map(&raster(20, 20, 1.0, |_, y| -y * rise)).unwrap());
        assert!(inside_is(&img, 0, [157, 255]));
    }

    #[test]
    fn half_meter_lidar_makes_a_one_meter_picture() {
        let map = slope_map(&raster(11, 8, 0.5, |x, y| x + y)).unwrap();
        assert_eq!((map.width, map.height), (6, 4));
        assert_eq!(map.pixel_m, 1.0);
        // The centre of the first 1 m pixel, half a meter in from the corner.
        assert_eq!(map.world_file, "1\n0\n0\n-1\n1000.5\n1999.5\n");
        // A coarser model keeps its pixel.
        let coarse = slope_map(&raster(4, 4, 5.0, |x, _| x)).unwrap();
        assert_eq!((coarse.width, coarse.height, coarse.pixel_m), (4, 4, 5.0));
        assert_eq!(coarse.world_file, "5\n0\n0\n-5\n1002.5\n1997.5\n");
    }

    #[test]
    fn where_there_are_no_elevations_it_is_transparent() {
        let rise = 30f64.to_radians().tan();
        let mut r = raster(30, 20, 1.0, |x, _| x * rise);
        for row in 0..20 {
            for c in 0..3 {
                r.values[row * 30 + c] = f64::NAN;
            }
        }
        let img = decoded(&slope_map(&r).unwrap());
        assert!(img
            .enumerate_pixels()
            .filter(|(c, _, _)| *c < 3)
            .all(|(_, _, p)| p.0[1] == 0));
        assert!(img
            .enumerate_pixels()
            .filter(|(c, _, _)| *c >= 3)
            .all(|(_, _, p)| p.0[1] == 255));
        assert!(inside_is(&img, 3, [157, 255]));
    }

    #[test]
    fn a_turned_empty_or_tiny_model_is_refused() {
        let mut turned = raster(5, 5, 1.0, |x, _| x);
        turned.transform.row_x = 0.1;
        assert!(slope_map(&turned).unwrap_err().contains("turned"));
        assert!(slope_map(&raster(5, 5, 1.0, |_, _| f64::NAN))
            .unwrap_err()
            .contains("no elevations"));
        assert!(slope_map(&raster(2, 5, 1.0, |x, _| x))
            .unwrap_err()
            .contains("too small"));
    }
}
